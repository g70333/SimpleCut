"""Sortie son et horloge de lecture.

L'horloge part à l'instant où l'on demande la lecture. Le son la rejoint dès qu'il est prêt, puis
c'est lui qui donne le temps, et l'image suit.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from functools import partial

import numpy as np

from ..core.model import Project
from ..media.loudness import Loudness
from ..media.source import SAMPLE_RATE
from ..media.surround import fold, headphones
from ..media.timeline import TimelineAudio
from ..media.treatment import Ahead
from . import devices

_BLOCK = 1024
_QUEUE_BLOCKS = 16  # environ 340 ms d'avance
_LATENCY = 0.1
_WATCH = 1.0  # secondes entre deux regards sur les périphériques branchés
_ALSA = [0, 1, 4, 5, 2, 3, 6, 7]  # sous Linux, les enceintes arrière passent avant le centre


class AudioOutput:
    """La carte son, ouverte une fois pour toutes.

    Ouvrir un périphérique prend parfois une demi-seconde sous Windows. Il reste donc ouvert,
    arrêté pendant les pauses, et tout ce qui le touche se fait dans un thread à part. Ce thread
    surveille aussi les branchements : le son passe de lui-même au nouveau périphérique.
    """

    def __init__(self):
        self._playback: AudioPlayback | None = None
        self._stream = None
        self.device = ""  # nom de la sortie choisie, vide pour suivre celle du système
        # Voies que le périphérique sait jouer. Avant de le savoir, mieux vaut en préparer trop :
        # elles se replient, alors qu'une lecture lancée en stéréo y resterait.
        self.most = 8
        self._order: list[int] | None = None  # les nôtres, dans l'ordre du périphérique
        self._channels = 2  # voies ouvertes
        self._heard_at = 0.0  # dernier appel du périphérique, pour repérer sa disparition
        self._orders: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._obey, daemon=True)
        self._thread.start()
        self._orders.put("open")

    def play(self, playback: AudioPlayback) -> None:
        self._playback = playback
        self._orders.put("start")

    def stop(self) -> None:
        self._playback = None
        self._orders.put("stop")

    def use(self, device: str) -> None:
        """Change de sortie, même en pleine lecture. Vide : celle du système."""
        if device != self.device:
            self.device = device
            self._orders.put("move")

    def close(self) -> None:
        self._playback = None
        self._orders.put("close")
        self._thread.join(3.0)

    def _obey(self) -> None:
        while True:
            try:
                order = self._orders.get(timeout=_WATCH)
            except queue.Empty:
                order = "look"
            try:
                if order == "look":
                    self._look()
                    continue
                if order == "move":
                    self._reopen()
                    continue
                if order == "close":
                    self._release()
                    return
                if order == "stop":
                    if self._stream is not None:
                        self._stream.abort()  # coupe aussi ce qui attendait d'être joué
                    continue
                wanted = self._playback.channels if self._playback else 2
                if self._stream is not None and self._channels < wanted <= self.most:
                    self._release()
                if self._stream is None:
                    self._stream = self._open(wanted)
                if order == "start" and self._playback is not None:
                    self._start()
            except Exception:  # PortAudio absent, aucun périphérique, périphérique occupé...
                self._release()  # l'horloge continue sans le son ; on réessaiera ensuite
                if playback := self._playback:
                    playback.unlock()

    def _look(self) -> None:
        """Rien n'est demandé : un périphérique a-t-il bougé, ou cessé de répondre ?"""
        playing = self._stream is not None and self._playback is not None
        silent = playing and time.perf_counter() - self._heard_at > _WATCH
        if devices.changed() or silent:
            self._reopen()

    def _reopen(self) -> None:
        """Ouvre le périphérique qui convient maintenant, et reprend la lecture où elle en est."""
        self._release()
        if devices.stale:
            devices.renew()  # sans effet tant qu'un micro est ouvert : on y reviendra
        playback = self._playback
        self._stream = self._open(playback.channels if playback else 2)
        if self._playback is not None:
            self._stream.start()
            self._heard_at = time.perf_counter()

    def _start(self) -> None:
        self._stream.abort()
        began = time.perf_counter()
        self._stream.start()
        while self._heard_at < began:  # débranché, un périphérique accepte tout mais se tait
            if self._playback is None or not self._orders.empty():
                return
            if time.perf_counter() - began > 1.0:
                devices.stale = True  # la liste de PortAudio donne encore un absent
                self._reopen()
                return
            time.sleep(0.01)

    def _open(self, wanted: int):
        devices.watch()
        import sounddevice

        alsa = False
        chosen = None  # celle du système, aussi quand la sortie choisie est débranchée
        if self.device:
            chosen = next((d.number for d in devices.outputs() if d.name == self.device), None)
        try:
            device = (
                sounddevice.query_devices(kind="output")
                if chosen is None
                else sounddevice.query_devices(chosen)
            )
            self.most = int(device["max_output_channels"])
            alsa = "ALSA" in sounddevice.query_hostapis(device["hostapi"])["name"]
        except Exception:  # aucun renseignement : la stéréo marche partout
            self.most = 2
        for channels in (wanted, 2) if 2 < wanted <= self.most else (2,):
            try:
                stream = self._stream_of(sounddevice, channels, chosen)
            except Exception:
                if channels == 2:
                    raise
                self.most = 2  # il se vantait
                continue
            self._channels = channels
            self._order = _ALSA[:channels] if alsa and channels > 2 else None
            return stream

    def _stream_of(self, sounddevice, channels: int, device: int | None):
        return sounddevice.OutputStream(
            samplerate=SAMPLE_RATE,
            device=device,
            channels=channels,
            dtype="float32",
            blocksize=_BLOCK,
            latency=_LATENCY,
            callback=self._callback,
        )

    def _release(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.abort()
                stream.close()
            except Exception:  # le périphérique a pu disparaître entre-temps
                pass

    def _callback(self, output: np.ndarray, count: int, timing, _status) -> None:
        now = self._heard_at = time.perf_counter()
        playback = self._playback
        if playback is None:
            output.fill(0)
            return
        delay = timing.outputBufferDacTime - timing.currentTime
        if delay <= 0:
            stream = self._stream
            delay = stream.latency if stream is not None else _LATENCY
        playback.fill(output, count, now + max(0.0, delay))
        if self._order:
            output[:] = output[:, self._order]


class AudioPlayback:
    """Une lecture, du départ à l'arrêt. On en crée une nouvelle à chaque reprise."""

    def __init__(
        self,
        project: Project,
        start: int,
        source: TimelineAudio,
        previous: AudioPlayback | None = None,
        channels: int = 2,
        binaural: bool = False,
    ):
        """`channels` : voies jouées. `binaural` : deux, qui font entendre toutes les autres."""
        self._project = project
        self._source = source
        self._start = self._last = self._next = start
        self._condition = threading.Condition()
        self._blocks: deque[tuple[int, np.ndarray]] = deque()
        self._stopped = False
        # (échantillon entendu, instant où il l'est) ; remplacé d'un bloc par le thread audio.
        self._mark: tuple[int, float] | None = None
        self.channels, self._binaural = channels, binaural
        self._ahead = Ahead()
        self.locked = False  # vrai quand c'est le son qui donne l'heure
        self.muted = False  # l'horloge avance, mais rien ne s'entend
        self._levels: deque[tuple[int, dict[int, tuple[float, ...]]]] = deque(maxlen=64)
        self._loudness = Loudness()
        self._volume = self._loudness.now
        self._recent: deque[np.ndarray] = deque(maxlen=4)  # déjà entendus
        self._blocks_heard: deque[tuple[int, np.ndarray, tuple[float, float]]] = deque(maxlen=64)
        self._previous = previous
        self._thread = threading.Thread(target=self._prepare, daemon=True)
        self._thread.start()

    def set_project(self, project: Project) -> None:
        """Change volumes et fondus en cours de lecture. La structure doit rester la même."""
        self._project = project

    @property
    def begun(self) -> bool:
        return self._mark is not None

    def begin(self) -> None:
        """Lance l'horloge, sans attendre le son."""
        self._mark = (self._start, time.perf_counter())

    def unlock(self) -> None:
        """Le son a disparu : l'horloge continue seule, jusqu'à ce qu'il revienne."""
        with self._condition:
            if self.locked:
                self._mark = (self.position(), time.perf_counter())
                self.locked = False

    def position(self) -> int:
        """Échantillon de la timeline que l'on entend en ce moment. Ne recule jamais."""
        mark = self._mark
        if mark is None:
            return self._start
        sample, heard_at = mark
        elapsed = time.perf_counter() - heard_at
        if self.locked:
            elapsed = min(elapsed, 0.5)  # périphérique débranché : l'horloge se fige
        self._last = max(self._last, sample + int(elapsed * SAMPLE_RATE))
        return self._last

    def levels(self) -> dict[int, tuple[float, ...]]:
        """Crêtes de chaque voie de chaque piste, et de la sortie sous le numéro 0, dans ce que l'on
        entend en ce moment."""
        now, levels = self.position(), self._levels
        while len(levels) > 1 and levels[1][0] <= now:
            levels.popleft()
        return levels[0][1] if levels and levels[0][0] <= now else {}

    @property
    def began(self) -> float:
        """Instant où le départ de cette lecture s'est entendu, ou aurait dû l'être."""
        sample, heard_at = self._mark or (self._start, time.perf_counter())
        return heard_at - (sample - self._start) / SAMPLE_RATE

    def heard(self) -> tuple[np.ndarray, tuple[float, float]] | None:
        """Les derniers instants du son écouté de près, et le volume perçu de la sortie."""
        now, blocks = self.position(), self._blocks_heard
        while blocks and blocks[0][0] <= now:
            _start, data, self._volume = blocks.popleft()
            self._recent.append(data)
        return (np.concatenate(self._recent), self._volume) if self._recent else None

    def stop(self) -> None:
        """N'attend pas la fin du thread : la lecture suivante s'en charge."""
        with self._condition:
            self._stopped = True
            self._condition.notify_all()

    def join(self) -> None:
        self._thread.join()

    def _prepare(self) -> None:
        if self._previous is not None:  # deux lectures ne partagent pas les décodeurs
            self._previous.join()
            self._previous = None
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._stopped or len(self._blocks) < _QUEUE_BLOCKS)
                if self._stopped:
                    return
                start = self._next
            block, played = self._read(start)
            peaks = tuple(np.abs(block).max(axis=0).tolist())
            self._levels.append((start, self._source.levels | {0: peaks}))
            close = self._source.tapped if self._source.tap else block
            if close is None:  # cette piste ne joue pas
                close = np.zeros_like(block)
            self._blocks_heard.append((start, close, self._loudness.hear(block)))
            with self._condition:
                if start == self._next:  # sinon, le son a dû sauter plus loin entre-temps
                    self._blocks.append((start, played))
                    self._next = start + _BLOCK

    def _read(self, start: int) -> tuple[np.ndarray, np.ndarray]:
        """Un bloc du montage, et ce qu'en jouent les enceintes ou le casque."""
        read = partial(self._source.read, self._project)
        if not self._binaural:
            block = read(start, _BLOCK)
            return block, fold(block, self.channels)
        around = partial(self._ahead.read, read)
        played = headphones(around, start, _BLOCK)
        return around(start, _BLOCK), played

    def fill(self, output: np.ndarray, count: int, heard_at: float) -> None:
        """Appelé par la carte son : `count` échantillons, qui s'entendront à `heard_at`."""
        output.fill(0)
        mark = self._mark
        if mark is None:
            return
        with self._condition:
            if not self.locked:
                # Le son prend l'horloge en marche, à l'échantillon exact qu'elle attend.
                wanted = mark[0] + round((heard_at - mark[1]) * SAMPLE_RATE)
                skipped = max(0, -(wanted - self._start))
                wanted = max(wanted, self._start)
                while self._blocks and self._blocks[0][0] + _BLOCK <= wanted:
                    self._blocks.popleft()
                if not self._blocks or skipped >= count:
                    if not self._blocks and self._next < wanted:
                        self._next = wanted + 2 * _BLOCK  # trop en retard : on vise plus loin
                    self._condition.notify_all()
                    return
                first, block = self._blocks[0]
                if first > wanted:  # le début du bloc tombe au milieu de cet appel, ou après
                    skipped += first - wanted
                    if skipped >= count:
                        return
                else:
                    self._blocks[0] = (wanted, block[wanted - first :])
                self.locked = True
            else:
                skipped = 0
            done, sample = skipped, None
            while done < count and self._blocks:
                first, block = self._blocks.popleft()
                sample = first - done if sample is None else sample
                part = block[: count - done]
                output[done : done + len(part)] = fold(part, output.shape[1])
                done += len(part)
                if len(part) < len(block):
                    self._blocks.appendleft((first + len(part), block[len(part) :]))
            self._condition.notify_all()
        if sample is None:
            return  # le temps n'avance pas : l'image attend le son
        self._mark = (sample, heard_at)
        if self.muted:
            output.fill(0)
