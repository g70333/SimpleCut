"""Traitement du son d'un clip : graves coupés, bruit réduit, égaliseur, compresseur.

Rien ne dépend de ce qui a été lu avant : le même instant donne toujours le même son, que la lecture
parte du début ou du milieu. Les gains se calculent sur une grille fixe, avec un peu de son d'avant
et d'après.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..core.model import Clip, Look
from .source import SAMPLE_RATE

Get = Callable[[int, int], np.ndarray]  # premier échantillon, nombre

_SIZE, _HOP = 2048, 512
_WINDOW = np.sqrt(np.hanning(_SIZE + 1)[:-1]).astype(np.float32)[:, None]
_NEAR = 2  # images voisines dont on moyenne le spectre, pour un bruit retiré sans gazouillis
_BINS = np.fft.rfftfreq(_SIZE, 1 / SAMPLE_RATE)
_SPOTS, _SPAN = 40, 6  # endroits écoutés pour connaître le bruit, et images dans chacun
_QUIETEST = 0.2
_BIAS = 0.65  # niveau moyen d'un bruit, comparé à ses moments les plus calmes

_CHUNK = 16 * _HOP  # traité d'un coup : bien plus rapide que par petits morceaux

_STEP = 240  # 5 ms : le compresseur mesure et règle le niveau à ce rythme
_LEVEL = 12  # sur 60 ms
_RIDE = np.hanning(26)[1:-1] / np.hanning(26)[1:-1].sum()  # 120 ms, pour ne pas pomper


class Treated:
    """Le son d'un clip, traité s'il le faut. `source.read` donne celui d'avant."""

    def __init__(self, source):
        self.source = source
        self._ahead = Ahead()
        self._key: tuple = ()  # de quel passage viennent les données gardées
        self._noise: np.ndarray | None = None
        self._chunk: tuple | None = None  # le dernier morceau traité

    @property
    def channels(self) -> int:
        return self.source.channels

    def close(self) -> None:
        self.source.close()

    def read(
        self, clip: Clip, start: int, count: int, length: int, content: object = None
    ) -> np.ndarray:
        """`content` change quand la source elle-même a changé."""
        look = clip.look

        def raw(first: int, number: int) -> np.ndarray:
            return self.source.read(clip, first, number, length)

        if not look.treated:
            return raw(start, count)
        key = (
            clip.source_in,
            clip.speed,
            clip.speed_end,
            clip.ramp,
            clip.keep_pitch,
            length,
            content,
        )
        if key != self._key:
            self._key, self._ahead, self._noise, self._chunk = key, Ahead(), None, None
        parts = []
        for index in range(start // _CHUNK, (start + count - 1) // _CHUNK + 1):
            if self._chunk is None or self._chunk[:2] != (index, look):
                self._chunk = index, look, self._treat(look, raw, index * _CHUNK, _CHUNK, length)
            first = index * _CHUNK
            parts.append(self._chunk[2][max(0, start - first) : start + count - first])
        return np.concatenate(parts)

    def _treat(self, look: Look, raw: Get, start: int, count: int, length: int) -> np.ndarray:
        spectral = look.low_cut or look.denoise or look.bass or look.middle or look.treble
        if look.denoise and self._noise is None:
            self._noise = _listen(raw, length)
        noise = self._noise if look.denoise else None
        before = lambda a, n: self._ahead.read(raw, a, n)  # noqa: E731
        shaped = (lambda a, n: _shape(before, look, noise, a, n)) if spectral else before
        return _compress(shaped, look.compress, start, count) if look.compress else (
            shaped(start, count)
        )  # fmt: skip


def _listen(raw: Get, length: int) -> np.ndarray:
    """Spectre du bruit de fond : ce qui reste dans les moments les plus calmes du clip."""
    count = _SIZE + (_SPAN + 2 * _NEAR - 1) * _HOP
    starts = np.unique(np.linspace(0, max(0, length - count), _SPOTS).astype(int) // _HOP)
    found = [_calm(_power(_spectra(raw, s, s + _SPAN + 2 * _NEAR))) for s in starts]
    found = [power for power in np.concatenate(found) if power.sum() > 1e-9]
    quiet = np.quantile(found, _QUIETEST, axis=0) if found else np.zeros(len(_BINS))
    return _wide(quiet[None])[0] / _BIAS


class Ahead:
    """Lit une source dans l'ordre, en gardant ce qui vient de passer : on peut y revenir un peu."""

    def __init__(self):
        self._start = 0
        self._data: np.ndarray | None = None

    def read(self, raw: Get, start: int, count: int) -> np.ndarray:
        if self._data is None:
            self._start, self._data = start, raw(start, count)
        end = self._start + len(self._data)
        if start < self._start or start > end:
            self._start = end = start
            self._data = self._data[:0]
        if start + count > end:
            more = raw(end, start + count - end)
            kept = max(0, start - self._start - 16 * _HOP)
            self._data = np.concatenate([self._data[kept:], more])
            self._start += kept
        return self._data[start - self._start :][:count]


def _spectra(get: Get, first: int, last: int) -> np.ndarray:
    """Spectre de chaque image de la grille, de `first` à `last` exclu."""
    data = get(first * _HOP, (last - first - 1) * _HOP + _SIZE)
    rows = np.arange(last - first)[:, None] * _HOP + np.arange(_SIZE)
    return np.fft.rfft(data[rows] * _WINDOW, axis=1)


def _power(spectra: np.ndarray) -> np.ndarray:
    return (spectra.real**2 + spectra.imag**2).mean(axis=2)


def _calm(power: np.ndarray) -> np.ndarray:
    """Moyenne de chaque image avec ses voisines. Il en reste `2 × _NEAR` de moins."""
    total = np.cumsum(np.concatenate([np.zeros((1, power.shape[1])), power]), axis=0)
    width = 2 * _NEAR + 1
    return (total[width:] - total[:-width]) / width


def _wide(values: np.ndarray) -> np.ndarray:
    """Moyenne de chaque fréquence avec ses voisines."""
    sides = np.pad(values, ((0, 0), (2, 2)), mode="edge")
    return sum(sides[:, i : i + values.shape[1]] for i in range(5)) / 5


def _shape(get: Get, look: Look, noise, start: int, count: int) -> np.ndarray:
    first, last = (start - _SIZE) // _HOP + 1, (start + count - 1) // _HOP + 1
    near = _NEAR if noise is not None else 0
    spectra = _spectra(get, first - near, last + near)
    gain = _equal(look)[None]
    if noise is not None:
        power = _calm(_power(spectra))
        floor = 10 ** (-1.5 * look.denoise)  # jusqu'à 30 dB de moins
        excess = 1 + 2.5 * look.denoise
        gain = gain * _wide(np.maximum(1 - excess * noise / np.maximum(power, 1e-12), floor))
        spectra = spectra[near:-near]
    pieces = np.fft.irfft(spectra * gain[..., None], _SIZE, axis=1) * (_WINDOW / 2)
    output = np.zeros(((last - first - 1) * _HOP + _SIZE, spectra.shape[2]), np.float32)
    for index, piece in enumerate(pieces):
        output[index * _HOP : index * _HOP + _SIZE] += piece
    return output[start - first * _HOP :][:count]


def _equal(look: Look) -> np.ndarray:
    """Gain de chaque fréquence : trois bandes larges, et les graves coupés."""
    octaves = np.log2(np.maximum(_BINS, 10) / 1000)
    low = 1 / (1 + 4 ** (octaves + 2))  # moitié à 250 Hz
    high = 1 / (1 + 4 ** (2 - octaves))  # moitié à 4 kHz
    middle = np.exp(-(octaves**2) / 2.5)
    gain = 10 ** ((look.bass * low + look.middle * middle + look.treble * high) / 20)
    if look.low_cut:
        gain = gain / np.sqrt(1 + (look.low_cut / np.maximum(_BINS, 1)) ** 8)
    return gain


def _compress(get: Get, amount: float, start: int, count: int) -> np.ndarray:
    """Rapproche le fort du faible : baisse ce qui dépasse, puis remonte le tout."""
    reach = len(_RIDE) // 2 + 1
    first, last = start // _STEP - reach, (start + count) // _STEP + reach + 1
    begin = (first - _LEVEL // 2) * _STEP
    data = get(begin, (last - first + _LEVEL) * _STEP)
    blocks = (data**2).mean(axis=1).reshape(-1, _STEP).mean(axis=1)
    total = np.cumsum(np.concatenate([[0], blocks]))
    level = 10 * np.log10((total[_LEVEL:] - total[:-_LEVEL]) / _LEVEL + 1e-9)
    threshold, slope = -20 - 12 * amount, 1 - 1 / (1 + 4 * amount)
    # Genou de 10 dB : la baisse commence en douceur.
    over = level - threshold
    bend = np.clip(over + 5, 0, 10) ** 2 / 20
    cut = slope * np.where(over > 5, over, bend)
    raised = -0.55 * threshold * slope
    curve = np.convolve(raised - cut, _RIDE, "valid")
    places = (np.arange(len(curve)) + first + (len(_RIDE) - 1) / 2) * _STEP
    gain = 10 ** (np.interp(np.arange(start, start + count), places, curve) / 20)
    return data[start - begin :][:count] * gain[:, None].astype(np.float32)
