"""Taille et durée d'un export avant de le lancer, mesurées sur de courts extraits du montage.

Un calcul à partir du seul format serait faux : à qualité constante, un plan fixe pèse parfois
vingt fois moins qu'une scène d'action.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import av

from ..core.model import ProjectError, from_dict
from ..media.source import SAMPLE_RATE
from ..media.surround import NAMES
from ..render.compositor import Compositor
from .formats import output_size
from .job import _AUDIO_BLOCK, JOB_VERSION, Settings, _Painter, _Render, check, create_context

_EXTRACTS = 6
_LENGTH = 40  # images par extrait
_TAIL = 10  # la fin d'un extrait est moins soignée par l'encodeur que le cœur d'un vrai export
_KEY_INTERVAL = 250  # écart habituel entre deux images complètes en H.264 et H.265
_MOST_PIXELS = 2560 * 1440  # au-delà, chaque extrait n'encode qu'un morceau de l'image

# Extraits du milieu d'abord : les premiers résultats provisoires sont déjà représentatifs.
_ORDER = (2, 4, 0, 5, 1, 3)
# Place du morceau encodé dans chaque extrait : six colonnes et six rangées différentes.
_PLACES = ((0.4, 0.4), (0.8, 0.8), (0.0, 0.6), (1.0, 0.2), (0.2, 0.0), (0.6, 1.0))
_START = 1.5  # secondes pour lancer le processus d'export et ouvrir les fichiers
_LOSS = 1.12  # mesuré : ce que les étapes perdent à s'attendre


@dataclass(frozen=True, slots=True)
class Guess:
    size: int  # octets
    seconds: float
    encoder: str
    oversized: bool = False  # la carte graphique saurait encoder ce format, mais en plus petit


def estimate(
    job: dict,
    report: Callable[[Guess | None], None] = lambda guess: None,
    compositor: Compositor | None = None,
) -> Guess:
    """Ce que devrait donner une tâche d'export.

    `report` reçoit une première idée, puis chaque affinage, et None entre deux images. Il peut
    lever une exception pour abandonner le calcul. `compositor` évite d'en préparer un à chaque
    fois.
    """
    if job.get("version") != JOB_VERSION:
        raise ProjectError("Version de tâche d'export inconnue")
    project = from_dict(job["project"])
    settings = Settings(**job["settings"])
    check(project, Path(job["output"]), settings.kind)
    # L'encodeur est choisi à la vraie taille : la carte graphique refuse les très grandes images.
    work = _Estimate(project, settings, lambda done, total: report(None))
    work.report = report
    own = None
    if compositor is None and settings.kind.encoders:
        own = create_context()
        compositor = Compositor(own)
    work.compositor = compositor
    try:
        return work.result()
    finally:
        if own:
            own.release()


class _Estimate(_Render):
    report: Callable[[Guess | None], None]
    compositor: Compositor | None

    def result(self) -> Guess:
        self._open_sources()
        self._pace, self._sound_size = _Pace(), 0.0
        self._oversized = self._too_large_for_the_card()
        try:
            if self._sounding:
                self._sounds()
            guess = self._pictures() if self._kind.encoders else self._guess(0.0)
        except av.error.FFmpegError as error:
            raise ProjectError(f"L'encodage a échoué : {error.strerror or error}") from error
        finally:
            self._video.close()
            self._audio.close()
        self._check_sources()
        return guess

    def _too_large_for_the_card(self) -> bool:
        cards = self._kind.cards
        if not cards or self.encoder in cards or not self._settings.hardware or self._alpha:
            return False
        size, self._size = self._size, (1280, 720)
        try:
            return any(map(self._works, cards))
        finally:
            self._size = size

    def _guess(self, pictures: float) -> Guess:
        """`pictures` : poids de toutes les images, en octets."""
        pace = self._pace
        if self._kind.encoders:
            seconds = _START + self.total * pace.picture() * _LOSS
        else:
            seconds = _START + self._samples * pace.sound
        size = round(pictures + self._sound_size)
        return Guess(size, seconds, self.encoder, self._oversized)

    def _pictures(self) -> Guess:
        full, pixels = self._size, self._size[0] * self._size[1]
        if pixels > _MOST_PIXELS:
            # Réduire toute l'image fausserait le résultat : agrandie, une source HD devient
            # lisse, et l'encodeur ne la traite plus du tout pareil.
            share = math.sqrt(_MOST_PIXELS / pixels)
            self._size = output_size(*full, round(min(full) * share))
        zoom = self._pace.zoom = pixels / (self._size[0] * self._size[1])
        crew = self._crew(self.encoder, full)
        self._pace.crew = max(1, crew)
        painter = _Painter(self.compositor, self._kind, full, self._alpha, crew, self._size)

        ratio = self._fps / self._project.fps
        cuts = sorted({round(c.start * ratio) for c in self._project.clips})
        length = 1 if self._kind.images else _LENGTH
        spread = _spread(self.total, length, zoom > 1)
        extracts = [_avoid(e, cuts, self.total) for e in spread]
        if len(extracts) == len(_ORDER):
            extracts = [extracts[i] for i in _ORDER]
        found = _Found(self.total, cuts, extracts)
        for index, (start, count) in enumerate(extracts):
            painter.corner = tuple(
                round(place * (whole - part) / 2) * 2
                for place, whole, part in zip(_PLACES[index], full, self._size, strict=True)
            )
            found.add(*self._extract(painter, start, count, not found.everything))
            if index in (1, 3):
                self.report(self._guess(found.total() * zoom))
        return self._guess(found.total() * zoom)

    def _extract(self, painter: _Painter, start: int, count: int, short: bool) -> tuple[list, int]:
        """Paquets d'un extrait et nombre d'images. `short` : s'arrête tôt si c'est suffisant."""
        pace = self._pace
        if self._is_outside(self.encoder):
            codec = _Weighed(self)
        else:
            codec = av.CodecContext.create(self.encoder, "w")
            self._configure(codec, self.encoder)
            codec.time_base, codec.framerate = 1 / self._fps, self._fps
            codec.open()
        self._last = image = None
        packets, frames = [], 0
        try:
            for position in range(start, start + count):
                self._progress(0, 0)  # laisse abandonner entre deux images
                before = perf_counter()
                scene = self._scene(position)
                read = perf_counter()
                if not frames:  # l'ouverture des fichiers n'a lieu qu'une fois dans un export
                    before, busy = read, process_time()
                image = painter.paint(scene) if scene else image
                painted = perf_counter()
                image.pts, image.time_base = position - start, 1 / self._fps
                packets += codec.encode(image)
                pace.add(read - before, painted - read, perf_counter() - painted)
                frames += 1
                if short and len(packets) == 4 and all(p.is_keyframe for p in packets):
                    break  # chaque image est complète : inutile d'en encoder plus
            painted = perf_counter()
            packets += codec.encode(None)
            pace.encode += perf_counter() - painted
            pace.busy += process_time() - busy
        finally:
            if isinstance(codec, _Weighed):
                codec.close()
        return packets, frames

    def _sounds(self) -> None:
        """Mesure le poids et la durée du son."""
        size = heard = spent = timed = 0
        for start, count in _spread(self._samples, SAMPLE_RATE):
            codec = av.CodecContext.create(self._kind.audio, "w")
            codec.sample_rate, codec.layout = SAMPLE_RATE, NAMES[self._channels]
            codec.format = codec.codec.audio_formats[0]
            if self._kind.audio_rate:
                codec.bit_rate = self._kind.audio_rate_for(self._channels)
            for first in range(start, start + count, _AUDIO_BLOCK):
                self._progress(0, 0)
                before = perf_counter()
                block = self._sound(first, min(_AUDIO_BLOCK, start + count - first))
                block.pts = first - start
                size += sum(p.size for p in codec.encode(block))
                if first > start:
                    spent, timed = spent + perf_counter() - before, timed + block.samples
            size += sum(p.size for p in codec.encode(None))
            heard += count
        self._sound_size = size * self._samples / heard
        self._pace.sound = spent / max(1, timed)
        self._pace.per_picture = self._pace.sound * self._samples / self.total


class _Weighed:
    """L'encodeur du programme à part, qui rend tous ses paquets à la fin."""

    def __init__(self, work: _Estimate):
        self._fps = work._fps
        self._writer = work._send_outside(["-f", "nut", "pipe:1"])
        self.close = self._writer.close

    def encode(self, image: av.VideoFrame | None) -> list:
        if image:
            self._writer.put(image)
            return []
        self._writer.finish()
        with av.open(BytesIO(self._writer.data), format="nut") as container:
            return [
                SimpleNamespace(
                    size=p.size,
                    is_keyframe=p.is_keyframe,
                    pts=round(p.pts * p.time_base * self._fps),
                )
                for p in container.demux(video=0)
                if p.size
            ]


class _Pace:
    """Temps passé dans chaque étape des extraits, pour prévoir celui de l'export."""

    def __init__(self):
        self.read = self.paint = self.encode = 0.0
        self.busy = 0.0  # temps de calcul, tous cœurs confondus
        self.images = 0
        self.zoom = 1.0  # taille de l'export sur celle des extraits
        self.crew = 1  # images encodées en même temps, ce qu'un extrait très court ne montre pas
        self.sound = self.per_picture = 0.0  # secondes par échantillon, puis par image

    def add(self, read: float, paint: float, encode: float) -> None:
        self.read += read
        self.paint += paint
        self.encode += encode
        self.images += 1

    def picture(self) -> float:
        """Secondes par image. Tout se fait en même temps, au rythme de l'étape la plus lente."""
        encode = self.encode * self.zoom / self.crew + self.per_picture * self.images
        busy = self.busy * self.zoom / (os.cpu_count() or 1)
        return max(self.read, self.paint * self.zoom, encode, busy) / self.images


class _Found:
    """Paquets encodés jusqu'ici, et ce qu'ils laissent prévoir."""

    def __init__(self, length: int, cuts: list[int], extracts: list[tuple[int, int]]):
        self._length, self._cuts = length, cuts
        self.everything = extracts[0][1] == length
        self._keys: list[int] = []
        self._others: list[int] = []
        self._size = self._frames = self._usual = self._count = 0

    def add(self, packets: list, frames: int) -> None:
        self._count += 1
        self._frames += frames
        self._size += sum(p.size for p in packets)
        self._keys += [p.size for p in packets if p.is_keyframe]
        if len(packets) > 2:
            kept = [p for p in packets if not p.is_keyframe and p.pts < _LENGTH - _TAIL]
            self._others += [p.size for p in kept]
            self._usual += _LENGTH - _TAIL - 1

    def total(self) -> float:
        keys, others, length = self._keys, self._others, self._length
        if self.everything or len(keys) >= 3 * self._count or not others:
            return self._size / self._frames * length
        # Une image complète à chaque coupe, puis à intervalle régulier dans les longs plans.
        edges = [*self._cuts, length]
        shots = [end - start for start, end in zip(edges, edges[1:], strict=False)]
        whole = min(length, sum(max(1, shot / _KEY_INTERVAL) for shot in shots))
        return whole * sum(keys) / len(keys) + (length - whole) * sum(others) / self._usual


def _spread(total: int, length: int, several: bool = False) -> list[tuple[int, int]]:
    """Extraits (début, longueur) répartis sur toute la durée, ou tout si c'est court.

    `several` : il en faut plusieurs dans tous les cas, quitte à ce qu'ils se recouvrent.
    """
    if total <= _EXTRACTS * length and not several:
        return [(0, total)]
    length = min(length, total)
    step = total / _EXTRACTS
    starts = (int((i + 0.5) * step - length / 2) for i in range(_EXTRACTS))
    return [(min(total - length, max(0, start)), length) for start in starts]


def _avoid(extract: tuple[int, int], cuts: list[int], total: int) -> tuple[int, int]:
    """Décale un extrait qui chevauche une coupe : le poids des coupes est compté à part."""
    start, length = extract
    crossed = [c for c in cuts if start < c < start + length]
    if not crossed:
        return extract
    edges = [0, *cuts, total]
    for moved in (crossed[-1], crossed[0] - length):
        inside = not any(moved < edge < moved + length for edge in edges)
        if inside and 0 <= moved <= total - length:
            return moved, length
    return extract
