"""Son à une autre vitesse, avec ou sans changement de hauteur."""

from __future__ import annotations

import numpy as np

from ..core.model import Clip
from ..core.pace import travelled_all
from .source import SAMPLE_RATE

_HOP = 960  # 20 ms : un grain sur deux se recouvre à moitié
_SEARCH = 480
_COARSE = 4  # la recherche du meilleur raccord se fait sur un signal allégé
_FADE = np.hanning(2 * _HOP + 1)[:-1].astype(np.float32)[:, None]


class Path:
    """Relie un échantillon du clip, sur la timeline, à une position dans la source."""

    def __init__(self, clip: Clip, length: int):
        self._first = float(clip.source_in * SAMPLE_RATE)
        self._speed, self._end = float(clip.speed), float(clip.speed_end)
        self._length, self._ramp = length, clip.ramp
        self._unit = length / clip.length  # échantillons par image

    def __call__(self, position):
        inside = np.clip(position, 0, self._length)
        if self._ramp:
            spot = self._first + travelled_all(self._ramp, inside, self._unit)
            spot = spot if np.ndim(position) else spot[0]
        else:
            slope = (self._end - self._speed) / (2 * self._length)
            spot = self._first + self._speed * inside + slope * inside * inside
        # Une transition déborde du clip : la vitesse du bord se prolonge.
        before, after = np.minimum(position, 0), np.maximum(position - self._length, 0)
        return spot + self._speed * before + self._end * after


class _Window:
    """Lecture d'une source par morceaux qui se recouvrent, sans jamais revenir en arrière."""

    def __init__(self, reader):
        self._reader = reader
        self._start = 0
        self._data = np.zeros((0, reader.channels), np.float32)

    def get(self, start: int, count: int) -> np.ndarray:
        end = self._start + len(self._data)
        if start < self._start or start > end + SAMPLE_RATE:
            self._start = end = start
            self._data = self._data[:0]
        if start + count > end:
            more = _read(self._reader, end, start + count - end)
            kept = max(0, start - self._start - 2 * _HOP)
            self._data = np.concatenate([self._data[kept:], more])
            self._start += kept
        return self._data[start - self._start :][:count]


def _read(reader, start: int, count: int) -> np.ndarray:
    silence = min(count, max(0, -start))
    data = reader.read(start + silence, count - silence) if count > silence else None
    if not silence:
        return data
    blank = np.zeros((silence, reader.channels), np.float32)
    return blank if data is None else np.concatenate([blank, data])


class Stretcher:
    """Lit le son d'un clip à sa vitesse."""

    def __init__(self, reader):
        self.reader = reader
        self._window = _Window(reader)
        self._key = None

    @property
    def channels(self) -> int:
        return self.reader.channels

    def close(self) -> None:
        self.reader.close()

    def read(self, clip: Clip, start: int, count: int, length: int) -> np.ndarray:
        if not clip.paced:
            return _read(self.reader, round(clip.source_in * SAMPLE_RATE) + start, count)
        path = Path(clip, length)
        if not clip.keep_pitch:
            return self._resample(path, start, count)
        key = clip.source_in, clip.speed, clip.speed_end, clip.ramp, length
        if key != self._key or start != self._next:
            self._key, self._next = key, start
            self._grain = start // _HOP
            self._tail = None
            self._ready = np.zeros((0, self.channels), np.float32)
            self._add_grain(path)
            self._ready = self._ready[start - (self._grain - 1) * _HOP :]
        parts, found = [self._ready], len(self._ready)
        while found < count:
            self._ready = np.zeros((0, self.channels), np.float32)
            self._add_grain(path)
            parts.append(self._ready)
            found += _HOP
        data = np.concatenate(parts)
        self._ready = data[count:]
        self._next = start + count
        return data[:count]

    def _resample(self, path: Path, start: int, count: int) -> np.ndarray:
        spots = path(np.arange(start, start + count, dtype=np.float64))
        first = int(np.floor(spots[0]))
        data = self._window.get(first, int(np.ceil(spots[-1])) - first + 2)
        spots -= first
        places = np.arange(len(data))
        sides = [np.interp(spots, places, side) for side in data.T]
        return np.stack(sides, axis=1).astype(np.float32)

    def _add_grain(self, path: Path) -> None:
        """Pose un grain de source, calé pour prolonger le précédent sans claquement."""
        wanted = round(float(path(float(self._grain * _HOP))))
        if self._tail is None:
            grain = self._window.get(wanted, 2 * _HOP).copy()
            self._ready = grain[:_HOP]
        else:
            area = self._window.get(wanted - _SEARCH, 2 * _HOP + 2 * _SEARCH)
            best = _match(area[: _HOP + 2 * _SEARCH], self._tail)
            grain = area[best : best + 2 * _HOP].copy()
            self._ready = self._tail * _FADE[_HOP:] + grain[:_HOP] * _FADE[:_HOP]
        self._tail = grain[_HOP:]
        self._grain += 1


def _match(area: np.ndarray, tail: np.ndarray) -> int:
    """Décalage où `area` ressemble le plus à `tail`."""
    signal = area.sum(axis=1)[::_COARSE]
    model = tail.sum(axis=1)[::_COARSE]
    score = np.correlate(signal, model, "valid")
    energy = np.convolve(signal * signal, np.ones(len(model), np.float32), "valid")
    return int(np.argmax(score / np.sqrt(energy + 1e-6))) * _COARSE
