"""Lecture des fichiers source avec FFmpeg (PyAV).

Les temps demandés sont relatifs au début du fichier. Image et son partagent la même origine,
ce qui conserve leur synchronisation d'origine.
"""

from __future__ import annotations

import os
import threading
import time as clock
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain
from pathlib import Path

import av
import numpy as np

from ..core.made import is_made
from ..core.model import IMAGE_SECONDS, MODELS, ProjectError
from . import heic
from .hdr import TRANSFERS, to_sdr
from .surround import NAMES, arranged

SAMPLE_RATE = 48000
# Certains conteneurs arrondissent les temps à la milliseconde.
_TOLERANCE = Fraction(1, 1000)
_COMMON_RATES = [
    *(Fraction(n) for n in (24, 25, 30, 48, 50, 60, 90, 100, 120, 144, 240)),
    *(Fraction(n * 1000, 1001) for n in (24, 30, 48, 60, 120)),
]
_FULL_RANGE = 2
_BT2020 = (9, 10)
_BT601 = (5, 6)


def _open(path: str) -> av.container.InputContainer:
    if is_made(path):
        from .made import stored

        path = stored(path)
    elif heic.is_heic(path):
        path = heic.stored(path)
    # `file:` et la liste blanche empêchent un projet piégé de faire ouvrir une URL.
    return av.open("file:" + path, options={"protocol_whitelist": "file"})


@dataclass(frozen=True, slots=True, eq=False)  # comparer des millions de pixels coûterait trop
class Picture:
    """Une image décodée, prête à être envoyée au GPU.

    Trois plans en 4:2:0, sur 8 bits, ou sur 10 pour une image HDR. Un seul plan RGBA si l'image a
    de la transparence.
    """

    planes: tuple[np.ndarray, ...]
    matrix: str = "bt709"  # bt601, bt709 ou bt2020
    full_range: bool = False
    transfer: str = ""  # pq ou hlg si l'image est HDR
    rotation: int = 0  # degrés, sens antihoraire, multiple de 90
    pixel_aspect: float = 1.0
    # Pixels du projet par pixel d'image. 0 : l'image s'ajuste au cadre, comme une vidéo.
    natural: float = 0.0
    # Part du sujet, sur 8 bits, étendue à toute l'image. Rien si le clip n'est pas détouré.
    mask: np.ndarray | None = None

    @property
    def size(self) -> tuple[int, int]:
        height, width = self.planes[0].shape[:2]
        return width, height

    def clear_at(self, x: float, y: float) -> bool:
        """Vrai si l'image est transparente à cet endroit, donné de 0 à 1."""
        if len(self.planes) != 1 or self.rotation or self.planes[0].shape[-1] != 4:
            return False
        width, height = self.size
        row, column = (min(n - 1, max(0, int(v * n))) for v, n in ((y, height), (x, width)))
        return bool(self.planes[0][row, column, 3] < 25)


def probe(path: str) -> dict:
    """Décrit un fichier, sous la forme attendue par la commande `add_media`."""
    path = os.path.abspath(path)
    if path.lower().endswith(MODELS):
        return _probe_model(path)
    try:
        with _open(path) as container:
            video = next(iter(container.streams.video), None)
            if video and video.disposition & av.stream.Disposition.attached_pic:
                video = None  # pochette d'un fichier audio
            audio = next(iter(container.streams.audio), None)
            if not video and not audio:
                raise ProjectError("Ce fichier ne contient ni image ni son")
            stream = video or audio
            is_image = bool(video) and not audio and _is_image(container, video)
            if is_image:
                duration = Fraction(IMAGE_SECONDS)
            elif stream.duration:
                duration = stream.duration * stream.time_base
            elif container.duration:
                duration = Fraction(container.duration, av.time_base)
            else:
                raise ProjectError("Durée inconnue")
            if video and not is_image:
                duration = _whole_frames(duration, _nominal_rate(video))
            info = {
                "path": path,
                "name": Path(path).name,
                "duration": str(duration),
                "has_video": bool(video),
                "has_audio": bool(audio),
                "is_image": is_image,
            }
            if video:
                frame = next(container.decode(video), None)
                if frame is None:
                    raise ProjectError("Aucune image lisible dans ce fichier")
                width = round(frame.width * _pixel_aspect(frame, video))
                height = frame.height
                if turned(frame) % 180:
                    width, height = height, width
                info |= {"width": width, "height": height}
                if not is_image:
                    info["fps"] = str(_nominal_rate(video))
            return info
    except (av.error.FFmpegError, OSError) as error:
        raise ProjectError(f"Lecture impossible : {error.strerror or error}") from error


def _probe_model(path: str) -> dict:
    from .gltf import load

    width, height = load(path).size
    return {
        "path": path,
        "name": Path(path).name,
        "duration": str(IMAGE_SECONDS),
        "has_video": True,
        "has_audio": False,
        "is_image": True,
        # Il n'a pas de pixels : ces nombres ne donnent que ses proportions.
        "width": max(1, round(width * 1000)),
        "height": max(1, round(height * 1000)),
    }


def _is_image(container, stream) -> bool:
    name = container.format.name
    if name.endswith("_pipe") or name == "image2":
        return True
    # Un GIF ou un WebP d'une seule image est une photo comme une autre.
    return name in ("gif", "webp", "apng") and stream.frames <= 1 and not stream.duration


def _nominal_rate(stream) -> Fraction:
    rate = stream.average_rate or stream.guessed_rate or Fraction(30)
    nearest = min(_COMMON_RATES, key=lambda r: abs(r - rate))
    if abs(nearest - rate) / rate < Fraction(1, 2000):
        return nearest
    if rate.denominator == 1 and rate == stream.guessed_rate == stream.base_rate:
        return Fraction(rate.numerator, rate.denominator)  # fixe mais rare : 12, 15, 360 i/s
    # Cadence variable (téléphone, capture d'écran) : on prend la cadence courante la plus proche.
    return min(_COMMON_RATES[:7], key=lambda r: abs(r - rate))


def _whole_frames(duration: Fraction, rate: Fraction) -> Fraction:
    """Beaucoup de MP4 arrondissent leur durée à la milliseconde, ce qui ferait perdre une image."""
    exact = round(duration * rate) / rate
    return exact if exact and abs(exact - duration) <= _TOLERANCE else duration


def turned(frame) -> int:
    return round(frame.rotation / 90) * 90 % 360


def _pixel_aspect(frame, stream) -> float:
    ratio = stream.sample_aspect_ratio
    return float(ratio) if ratio else 1.0


_RECENT_BYTES = 100_000_000


class _Reader:
    def __init__(self, path: str, kind: str):
        self._path, self._kind = path, kind
        self._open()
        start = self._container.start_time
        self._origin = Fraction(start, av.time_base) if start else Fraction(0)
        self._frames: Iterator = iter(())

    def _open(self) -> None:
        self._container = _open(self._path)
        self._stream = getattr(self._container.streams, self._kind)[0]
        self._stream.codec_context.thread_type = "AUTO"

    def close(self) -> None:
        self._container.close()

    def _restart(self, time: Fraction) -> None:
        """Reprend le décodage au plus tard à `time` (temps absolu du conteneur)."""
        # Un temps négatif est voulu : l'AAC a une trame d'amorce avant zéro, utile au décodeur.
        targets = (time, max(time, self._origin))
        if self._container.format.name == "image2":
            targets = ()  # une grande photo JPEG : s'y déplacer mène après son unique image
        for target in targets:
            try:
                offset = int(target / self._stream.time_base)
                self._container.seek(offset, stream=self._stream, backward=True)
                break
            except av.error.FFmpegError:
                continue  # MP3, AVI et FLV refusent les temps négatifs
        else:  # fichier où l'on ne peut pas se déplacer : on le relit depuis le début
            self._container.close()
            self._open()
        self._frames = self._decode()

    def _decode(self) -> Iterator:
        for packet in self._container.demux(self._stream):
            try:
                frames = packet.decode()
            except av.error.InvalidDataError:
                continue  # paquet abîmé : on continue avec le suivant
            for frame in frames:
                if frame.pts is not None:
                    yield frame


class VideoReader(_Reader):
    """Donne l'image visible à un instant donné. Rapide en lecture continue."""

    def __init__(self, path: str):
        super().__init__(path, "video")
        self._lock = threading.Lock()
        self._current = None
        self._following = None
        # Images juste passées, pour reculer sans tout redécoder depuis la dernière image complète.
        self._recent: deque = deque()
        self._ahead: deque = deque()  # après un recul, celles qui suivent `_following`
        context = self._stream.codec_context
        weight = max(1, context.width * context.height * 3 // 2)
        self._kept = max(4, min(30, _RECENT_BYTES // weight))
        self._ended = False
        self.arrived = True  # faux si la dernière image donnée n'est qu'une étape
        self.limit = 0  # plus grand côté des images rendues, en pixels ; 0 : tel quel
        self._goal: Fraction | None = None
        self._picture: Picture | None = None

    def close(self) -> None:
        with self._lock:
            super().close()

    def picture_at(self, time: Fraction, until: float | None = None) -> Picture | None:
        """`until` : heure à laquelle donner l'image où l'on en est, même si ce n'est pas la bonne.

        `arrived` le dit alors, et le même appel reprend là où le décodage s'est arrêté.
        """
        with self._lock:
            before = self._current
            self._advance(time + self._origin + _TOLERANCE, until)
            if self._current is None:
                return None
            if self._current is not before or self._picture is None:
                self._picture = self._convert(self._current)
            return self._picture

    def pixel_aspect(self, frame) -> float:
        return _pixel_aspect(frame, self._stream)

    def _time(self, frame) -> Fraction:
        return frame.pts * frame.time_base

    def thumbnail(self, time: Fraction, height: int, exact: bool) -> np.ndarray | None:
        """Petite image RGB. Sans `exact`, on prend l'image clé voisine, bien plus vite."""
        with self._lock:
            if exact:
                self._advance(time + self._origin + _TOLERANCE)
            else:
                self._restart(time + self._origin)
                self._current, self._following = next(self._frames, None), None
                self._ended = False
            frame = self._current
            if frame is None:
                return None
            ratio = frame.width * _pixel_aspect(frame, self._stream) / frame.height
            turns = turned(frame) // 90
            tall = height if turns % 2 == 0 else max(2, round(height / ratio))
            wide = max(2, round(tall * ratio))
            return np.rot90(small_rgb(frame, wide, tall), turns).copy()

    def frames(self, first: Fraction, last: Fraction) -> Iterator[tuple[Fraction, object]]:
        """Chaque image visible entre deux instants, avec le sien. Suit l'instant de la première
        image d'après, seul, s'il y en a une."""
        with self._lock:
            self._advance(first + self._origin + _TOLERANCE)
            frame, rest = self._current, self._frames
            following = [*filter(None, [self._following]), *self._ahead]
            self._current, self._following = None, None  # ces images ne sont plus à lire
            self._recent.clear()
            self._ahead.clear()
            for after in chain(following, rest, [None]):
                if frame is not None:
                    time = self._time(frame) - self._origin
                    if time > last:
                        yield time, None
                        return
                    yield time, frame
                frame = after

    def _advance(self, target: Fraction, until: float | None = None) -> None:
        underway = not self.arrived and target == self._goal
        self._goal, self.arrived = target, True
        while self._recent and self._current and target < self._time(self._current):
            if self._following is not None:
                self._ahead.appendleft(self._following)
            self._following, self._current = self._current, self._recent.pop()
        position = self._time(self._current) if self._current else None
        if position is None or target < position:
            self._seek(target)
        elif not underway and not self._ended and target - position > Fraction(3, 2):
            self._seek(target)
        while True:
            if self._following is None and self._ahead:
                self._following = self._ahead.popleft()
            elif self._following is None and not self._ended:
                self._following = next(self._frames, None)
                self._ended = self._following is None
            if self._following is None:
                return
            if self._current is not None and self._time(self._following) > target:
                return
            if self._current is not None:
                self._recent.append(self._current)
                if len(self._recent) > self._kept:
                    self._recent.popleft()
            self._current, self._following = self._following, None
            if until is not None and clock.perf_counter() > until:
                self.arrived = False
                return

    def _restart(self, time: Fraction) -> None:
        self._recent.clear()
        self._ahead.clear()
        super()._restart(time)

    def _seek(self, target: Fraction) -> None:
        # Quelques fichiers se positionnent après l'instant demandé : on recule alors davantage.
        for margin in (0, 2, 10, None):
            start = self._origin if margin is None else target - margin
            self._restart(start)
            self._current = None
            self._following = next(self._frames, None)
            self._ended = self._following is None
            if self._following is not None and self._time(self._following) <= target:
                return
            if start <= self._origin:
                return

    def _convert(self, frame) -> Picture:
        size, largest = {}, max(frame.width, frame.height)
        if 0 < self.limit < largest:
            sides = {"width": frame.width, "height": frame.height}
            size = {k: max(2, round(v * self.limit / largest / 2) * 2) for k, v in sides.items()}
        if has_alpha(frame):
            rgba = frame.reformat(format="rgba", **size)
            height, width = rgba.height, rgba.width
            data = np.frombuffer(rgba.planes[0], np.uint8).reshape(height, -1)
            return Picture(
                planes=(data[:, : width * 4].reshape(height, width, 4).copy(),),
                rotation=turned(frame),
                pixel_aspect=_pixel_aspect(frame, self._stream),
            )
        origin = frame
        frame, colors = small_yuv(frame, **size)
        dtype = np.uint16 if colors["transfer"] else np.uint8
        return Picture(
            planes=tuple(_plane(p, dtype) for p in frame.planes),
            **colors,
            rotation=turned(origin),
            pixel_aspect=self.pixel_aspect(origin),
        )


def has_alpha(frame) -> bool:
    return any(c.is_alpha for c in frame.format.components)


def hdr_transfer(frame) -> str:
    """pq, hlg, ou rien pour une image ordinaire."""
    return "" if frame.format.is_rgb else TRANSFERS.get(frame.color_trc, "")


def small_yuv(frame, width: int | None = None, height: int | None = None) -> tuple:
    """Image en 4:2:0, réduite au besoin, et de quoi lire ses couleurs, comme dans `Picture`."""
    transfer = hdr_transfer(frame)
    # Sur 8 bits, les dégradés d'une image HDR feraient des marches.
    formats = ("yuv420p10le",) if transfer else ("yuv420p", "yuvj420p")
    full_range = frame.color_range == _FULL_RANGE or frame.format.name.startswith("yuvj")
    space, tall = frame.colorspace, frame.height
    size = {"width": width, "height": height, "interpolation": "AREA"} if width else {}
    if frame.format.is_rgb:
        frame = frame.reformat(
            format="yuv420p", dst_colorspace="ITU709", dst_color_range="MPEG", **size
        )
        space, full_range = 1, False
    elif size or frame.format.name not in formats:
        level = "JPEG" if full_range else "MPEG"
        frame = frame.reformat(
            format=formats[0], src_color_range=level, dst_color_range=level, **size
        )
    if space in _BT2020:
        matrix = "bt2020"
    elif space in _BT601 or (space != 1 and tall < 720):
        matrix = "bt601"
    else:
        matrix = "bt709"
    return frame, {"matrix": matrix, "full_range": full_range, "transfer": transfer}


def small_rgb(frame, width: int, height: int, **options) -> np.ndarray:
    """Image RVB sur 8 bits, aux couleurs d'un écran ordinaire."""
    transfer = hdr_transfer(frame)
    kind, dtype = ("rgb48le", np.uint16) if transfer else ("rgb24", np.uint8)
    small = frame.reformat(width=width, height=height, format=kind, **options)
    data = np.frombuffer(small.planes[0], dtype).reshape(height, -1)[:, : width * 3]
    data = data.reshape(height, width, 3)
    if not transfer:
        return data
    return (to_sdr(data / np.float32(65535), transfer) * 255 + 0.5).astype(np.uint8)


class ImageReader:
    """Une photo : la même image à tout instant."""

    def __init__(self, path: str, limit: int = 0):
        """`limit` : plus grand côté utile, en pixels. 0 garde la photo entière."""
        reader = VideoReader(path)
        reader.limit = limit
        self._picture = reader.picture_at(Fraction(0))
        reader.close()

    def picture_at(self, _time) -> Picture | None:
        return self._picture

    def close(self) -> None:
        pass


def _plane(plane, dtype) -> np.ndarray:
    data = np.frombuffer(plane, dtype).reshape(-1, plane.line_size // np.dtype(dtype).itemsize)
    return data[: plane.height, : plane.width].copy()


class AudioReader(_Reader):
    """Donne des échantillons à 48 kHz, à une position exacte.

    `channels` : voies du montage, voir `surround`. Un fichier surround les remplit toutes, les
    autres en donnent deux.
    """

    def __init__(self, path: str, channels: int = 2):
        super().__init__(path, "audio")
        layout = self._stream.codec_context.layout
        wide = channels > 2 and layout.nb_channels > 2
        self.channels = channels if wide else 2
        self._layout, self._names = "stereo", ()
        if wide:
            names = tuple(c.name for c in layout.channels)
            if "NONE" in names:  # le fichier ne dit pas à quelles enceintes vont ses voies
                likely = NAMES.get(layout.nb_channels, "7.1" if layout.nb_channels > 6 else "5.1")
                layout = av.AudioLayout(likely)
                names = tuple(c.name for c in layout.channels)
            self._layout, self._names = layout.name, names
        self._position: int | None = None  # échantillon du début du tampon
        self._chunks: list[np.ndarray] = []
        self._buffered = 0

    @property
    def finished(self) -> bool:
        """Vrai quand tout le fichier a été lu et rendu."""
        return self._finished and not self._buffered

    def read(self, start: int, count: int) -> np.ndarray:
        behind = self._position is not None and start < self._position
        if self._position is None or behind or start - self._position > SAMPLE_RATE:
            self._seek(start)
        while self._position + self._buffered < start + count:
            if not self._fill():
                break
        data = np.concatenate(self._chunks) if self._chunks else self._silence(0)
        wanted = data[start - self._position :][:count]
        rest = data[start - self._position + count :]
        self._chunks = [rest] if len(rest) else []
        self._position = start + count if len(rest) else self._position + len(data)
        self._buffered = len(rest)
        if len(wanted) < count:
            wanted = np.concatenate([wanted, self._silence(count - len(wanted))])
        return wanted

    def _silence(self, count: int) -> np.ndarray:
        return np.zeros((count, self.channels), np.float32)

    def _new_resampler(self) -> av.AudioResampler:
        return av.AudioResampler(format="flt", layout=self._layout, rate=SAMPLE_RATE)

    def _seek(self, start: int) -> None:
        # On part un peu avant : les premières trames après un saut sont souvent incomplètes.
        self._restart(self._origin + Fraction(start, SAMPLE_RATE) - Fraction(1, 5))
        self._resampler = self._new_resampler()
        self._fed = Fraction(0)
        self._chunks, self._buffered = [], 0
        self._position = None
        self._finished = False
        if not self._fill():
            self._position = start
        elif self._position > start:
            self._push_silence(self._position - start, front=True)

    def _push_silence(self, count: int, front: bool = False) -> None:
        silence = self._silence(count)
        if front:
            self._chunks.insert(0, silence)
            self._position -= count
        else:
            self._chunks.append(silence)
        self._buffered += count

    def _fill(self) -> bool:
        if self._finished:
            return False
        frame = next(self._frames, None)
        if frame is None:
            self._finished = True
            self._append(self._resampler.resample(None))
            return bool(self._buffered)
        expected = (frame.pts * frame.time_base - self._origin) * SAMPLE_RATE
        if self._position is None:
            self._position, self._fed = round(expected), expected
        # Un trou dans le fichier devient du silence, sinon tout le son qui suit serait en avance.
        # On compte ce qui entre dans le rééchantillonneur, car il garde des échantillons en stock.
        gap = round(expected - self._fed)
        if gap > SAMPLE_RATE // 50:
            self._append(self._resampler.resample(None))
            self._resampler = self._new_resampler()
            self._push_silence(gap)
            self._fed += gap
        self._fed += Fraction(frame.samples * SAMPLE_RATE, frame.sample_rate)
        self._append(self._resampler.resample(frame))
        return True

    def _append(self, frames) -> None:
        for frame in frames:
            voices = len(self._names) or 2
            data = np.frombuffer(frame.planes[0], np.float32)[: frame.samples * voices]
            data = data.reshape(-1, voices)
            data = arranged(data, self._names, self.channels) if self._names else data.copy()
            self._chunks.append(data)
            self._buffered += frame.samples


def count_voices(path: str) -> int:
    """Voies du son d'un fichier, 0 s'il est muet."""
    with _open(path) as container:
        audio = next(iter(container.streams.audio), None)
        return audio.codec_context.layout.nb_channels if audio else 0


PEAKS_PER_SECOND = 100


def read_peaks(path: str, stopped=lambda: False) -> np.ndarray:
    """Niveau maximal de chaque centième de seconde, de 0 à 255, pour dessiner la forme d'onde."""
    reader = AudioReader(path)
    size = SAMPLE_RATE // PEAKS_PER_SECOND
    parts, position = [], 0
    try:
        while not stopped():
            block = reader.read(position, SAMPLE_RATE)
            peaks = np.abs(block).max(axis=1).reshape(-1, size).max(axis=1)
            parts.append((np.minimum(peaks, 1.0) * 255).astype(np.uint8))
            position += SAMPLE_RATE
            if reader.finished:
                break
    finally:
        reader.close()
    return np.concatenate(parts) if parts else np.zeros(0, np.uint8)
