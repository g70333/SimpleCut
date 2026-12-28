"""Lecture de la timeline : un thread décode les images en avance, le son donne l'heure."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import fields
from operator import attrgetter

import numpy as np

from ..core.model import Clip, Project
from ..media.source import SAMPLE_RATE
from ..media.surround import SUB, fold, headphones
from ..media.timeline import Layer, TimelineAudio, TimelineVideo, frame_to_sample
from .audio import AudioOutput, AudioPlayback
from .listen import Take

_AHEAD = 12
_PATIENCE = 0.05  # au-delà, on montre une image voisine en attendant la bonne


class Player:
    def __init__(self, project: Project):
        self.errors: set[str] = set()
        self._project = project
        self._frame = 0
        self._audio_source = TimelineAudio(self.errors.add)
        self._video = TimelineVideo(self.errors.add)
        self._audio: AudioPlayback | None = None
        self._last_audio: AudioPlayback | None = None
        self._output = AudioOutput()
        self._take: Take | None = None  # son écouté seul
        self._listening = "auto"
        self._asked_at = 0.0
        self.dropped = 0

        self._condition = threading.Condition()
        self._queue: deque[tuple[int, list[Layer]]] = deque()
        self._generation = 0
        self._wanted: int | None = 0  # prochaine image à décoder, None s'il n'y a rien à faire
        self._draft: list[Layer] | None = None  # image voisine, en attendant la bonne
        self._montage = 0  # change avec la structure du projet
        self._shown = -1  # dernière image donnée à l'aperçu
        self._closing = False
        self._worker = threading.Thread(target=self._decode, daemon=True)
        self._worker.start()

    @property
    def playing(self) -> bool:
        return self._audio is not None

    @property
    def frame(self) -> int:
        return self._frame

    @property
    def settled(self) -> bool:
        """Vrai si l'image montrée est bien celle de la tête de lecture, et pas une voisine."""
        return self._shown == self._frame

    @property
    def level(self) -> tuple[float, ...]:
        """Crête de chaque voie de la sortie."""
        return self.levels.get(0) or (0.0,) * self._project.speakers

    @property
    def levels(self) -> dict[int, tuple[float, ...]]:
        """Niveau de chaque piste son, et de la sortie sous le numéro 0."""
        return self._audio.levels() if self._audio else {}

    @property
    def listening(self) -> str:
        """Comment écouter un montage surround : "auto" sur toutes les enceintes du périphérique,
        "headphones" pour les faire entendre au casque, ou "stereo"."""
        return self._listening

    @listening.setter
    def listening(self, mode: str) -> None:
        if mode == self._listening:
            return
        playing = self.playing
        self.pause()
        self._listening = mode
        if playing:
            self.play()

    @property
    def output(self) -> str:
        """Nom de la sortie choisie, vide pour suivre celle du système."""
        return self._output.device

    @output.setter
    def output(self, name: str) -> None:
        self._output.use(name)

    @property
    def played(self) -> int:
        """Voies que fait entendre le périphérique pour ce montage."""
        speakers = self._project.speakers
        if self._listening != "auto":
            return 2
        return next(n for n in (8, 6, 2) if n <= max(2, min(speakers, self._output.most)))

    def try_speaker(self, channel: int) -> None:
        """Fait entendre un bruit dans une seule enceinte, comme le montage s'y ferait entendre."""
        count = SAMPLE_RATE
        spectrum = np.fft.rfft(np.random.default_rng(1).standard_normal(count))
        bins = np.maximum(np.fft.rfftfreq(count, 1 / SAMPLE_RATE), 1)
        low, high = (25, 110) if channel == SUB else (150, 6000)
        spectrum *= (bins > low) * (bins < high) / np.sqrt(bins)
        noise = np.fft.irfft(spectrum, count)
        rise = np.clip(np.arange(count) / 2400, 0, 1)
        data = np.zeros((count, self._project.speakers), np.float32)
        data[:, channel] = 0.35 * noise / np.abs(noise).max() * rise * rise[::-1]
        if self._listening == "headphones":

            def around(start: int, number: int) -> np.ndarray:
                return np.pad(data, ((max(0, -start), 0), (0, 0)))[max(0, start) :][:number]

            self.listen(headphones(around, 0, count))
        else:
            self.listen(fold(data, self.played))

    @property
    def heard(self) -> tuple[np.ndarray, tuple[float, float]] | None:
        """Ce qu'on entend : un morceau du son de la piste `tap`, et le volume perçu de la sortie,
        sur trois secondes puis depuis le début de la lecture."""
        return self._audio.heard() if self._audio else None

    def tap(self, track: int) -> None:
        """Choisit la piste que donne `heard`, 0 pour la sortie."""
        self._audio_source.tap = track

    @property
    def began(self) -> float | None:
        """Instant où le départ de la lecture en cours s'est entendu."""
        return self._audio.began if self._audio and self._audio.begun else None

    def mute(self, on: bool) -> None:
        """Le montage défile sans se faire entendre, jusqu'à la prochaine pause."""
        if self._audio:
            self._audio.muted = on

    def set_project(self, project: Project) -> None:
        if _structure(project) == _structure(self._project):
            # Seuls des réglages ont changé : la lecture continue, l'aperçu les applique en direct.
            self._project = project
            if self._audio:
                self._audio.set_project(project)
            return
        playing = self.playing
        self.pause()
        self._project = project
        self._frame = min(self._frame, project.duration)
        with self._condition:
            self._montage += 1
            self._draft = None
        self._request(self._frame)  # les images d'avance montraient l'ancien montage
        if playing:
            self.play()

    def set_proxies(self, proxies: dict[str, str]) -> None:
        """Copies légères à lire à la place des fichiers d'origine."""
        if proxies == self._video.proxies:
            return
        playing = self.playing
        self.pause()
        self._video.proxies = proxies
        self._video.forget_prepared()
        self._request(self._frame)
        if playing:
            self.play()

    def seek(self, frame: int) -> None:
        playing = self.playing
        self.pause()
        self._frame = max(0, min(frame, self._project.duration))
        if not self._ready(self._frame):
            self._request(self._frame)
        if playing:
            self.play()

    def listen(self, data: np.ndarray) -> None:
        """Fait entendre un son seul, à la place de ce qui joue."""
        self.pause()
        self._take = Take(data)
        self._output.play(self._take)

    def hush(self) -> bool:
        """Arrête le son écouté seul. Faux s'il n'y en avait pas."""
        if self._take is None:
            return False
        self._take = None
        if not self._audio:
            self._output.stop()
        return True

    @property
    def listened(self) -> float:
        """Ce qui est joué du son écouté seul, de 0 à 1. 0 s'il n'y en a pas."""
        return self._take.part if self._take else 0.0

    def play(self) -> None:
        if self.playing or not self._project.clips:
            return
        if self._frame >= self._project.duration:
            self._frame = 0
            self._request(0)
        self.hush()
        self.dropped = 0
        start = frame_to_sample(self._frame, self._project.fps)
        self._audio = AudioPlayback(self._project, start, self._audio_source, self._last_audio,
                                    self.played, self._binaural)  # fmt: skip
        self._asked_at = time.perf_counter()
        self._begin_when_ready()
        with self._condition:
            self._condition.notify_all()

    @property
    def _binaural(self) -> bool:
        return self._listening == "headphones" and self._project.speakers > 2

    def _begin_when_ready(self) -> None:
        """Lance l'horloge dès que l'image de départ est là. N'attend jamais sur place."""
        with self._condition:
            ready = self._queue or self._wanted is None or self._shown == self._frame
        if ready or time.perf_counter() - self._asked_at > 1.0:
            self._audio.begin()
            self._output.play(self._audio)

    def pause(self) -> None:
        if self._audio:
            self._output.stop()
            self._audio.stop()
            # Les images déjà décodées restent là : la reprise est immédiate.
            self._last_audio, self._audio = self._audio, None

    def _ready(self, frame: int) -> bool:
        """L'image est-elle déjà décodée ? Oublie alors celles qui la précèdent."""
        with self._condition:
            if frame not in (f for f, _ in self._queue):
                return False
            while self._queue[0][0] < frame:
                self._queue.popleft()
            self._condition.notify_all()
            return True

    def update(self) -> tuple[bool, list[Layer]]:
        """À appeler à chaque rafraîchissement. Renvoie (nouvelle image ?, calques)."""
        if self._take and self._take.done:
            self.hush()
        if self._audio and not self._audio.begun:
            self._begin_when_ready()
        if self._audio:
            # +1 échantillon : compense l'arrondi vers le bas de frame_to_sample.
            frame = int((self._audio.position() + 1) * self._project.fps / SAMPLE_RATE)
            if frame >= self._project.duration:
                self._frame = self._project.duration
                self.pause()
            else:
                self._frame = max(self._frame, frame)
        latest = None
        with self._condition:
            while self._queue and self._queue[0][0] <= self._frame:
                self.dropped += latest is not None
                latest = self._queue.popleft()
            if latest:
                self._shown = latest[0]
                self._condition.notify_all()
                self._draft = None
            elif self._draft is not None:
                draft, self._draft = self._draft, None
                return True, draft
        return (latest is not None, latest[1] if latest else [])

    def close(self) -> None:
        self.pause()
        self.hush()
        with self._condition:
            self._closing = True
            self._condition.notify_all()
        self._worker.join()
        self._output.close()
        if self._last_audio:
            self._last_audio.join()
        self._video.close()
        self._audio_source.close()

    def _request(self, frame: int) -> None:
        with self._condition:
            self._generation += 1
            self._queue.clear()
            self._shown = -1
            self._wanted = frame
            self._condition.notify_all()

    def _decode(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: (
                        self._closing or (self._wanted is not None and len(self._queue) < _AHEAD)
                    )
                )
                if self._closing:
                    return
                generation, project, playing = self._generation, self._project, self.playing
                montage, searching = self._montage, self._shown < 0 and not self._queue
                if playing and self._wanted < self._frame:
                    self.dropped += self._frame - self._wanted
                    self._wanted = self._frame  # en retard : on saute à l'image utile
                frame = self._wanted
            # À la toute fin, on garde la dernière image à l'écran plutôt que du noir.
            shown = min(frame, max(0, project.duration - 1))
            until = time.perf_counter() + _PATIENCE if searching else None
            layers = self._video.layers(project, shown, until)
            if not self._video.arrived:
                # Montrée même si la tête a encore bougé : l'aperçu suit ainsi la souris.
                with self._condition:
                    if montage == self._montage:
                        self._draft = layers
                continue
            if playing:
                self._video.prepare_next(project, frame, int(project.fps * 3))
            else:
                self._video.forget_prepared()
            with self._condition:
                if generation != self._generation:
                    if searching and montage == self._montage:
                        self._draft = layers
                    continue
                self._queue.append((frame, layers))
                # À l'arrêt aussi, on prend de l'avance : la lecture partira aussitôt.
                more = frame + 1 < project.duration
                self._wanted = frame + 1 if more else None
                self._condition.notify_all()


def _structure(project: Project) -> tuple:
    """Tout sauf les réglages des clips et de la console. Le masque d'un sujet et les images
    intermédiaires se lisent avec l'image : ils comptent."""
    clips = tuple(map(_PLACED, project.clips))
    tracks = tuple((t.id, t.enabled, t.solo) for t in project.tracks)
    return (project.fps, project.height, project.speakers, project.media, tracks, clips,
            project.others)  # fmt: skip


_PLACED = attrgetter(
    *(f.name for f in fields(Clip) if f.name not in ("look", "animations")),
    "look.subject",
    "look.between",
)
