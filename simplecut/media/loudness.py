"""Volume d'un montage entier, mesuré comme YouTube et la télévision (BS.1770), et réglé."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .source import SAMPLE_RATE
from .surround import SUB, angles

Get = Callable[[int, int], np.ndarray]  # premier échantillon, nombre
CEILING = 10 ** (-1 / 20)  # crête permise : −1 dB, pour que la compression n'écrête pas
MOST = 24.0  # décibels ajoutés au plus à un montage trop faible

_BLOCK = SAMPLE_RATE // 10
_STEP = 48  # le limiteur règle le niveau chaque milliseconde
_EARLY = 10  # et commence à baisser 10 ms avant une crête


def _weights() -> np.ndarray:
    """Ce que l'oreille entend de chaque fréquence : les deux filtres de BS.1770."""
    z = np.exp(-2j * np.pi * np.fft.rfftfreq(_BLOCK))
    shelf = (1.53512485958697 - 2.69169618940638 * z + 1.19839281085285 * z**2) / (
        1 - 1.69065929318241 * z + 0.73248077421585 * z**2
    )
    cut = (1 - 2 * z + z**2) / (1 - 1.99004745483398 * z + 0.99007225036621 * z**2)
    weights = np.abs(shelf * cut) ** 2 * 2 / _BLOCK**2
    weights[0] = 0
    return weights


def _heard(channels: int) -> np.ndarray:
    """Part de chaque voie : celles des côtés comptent plus, le caisson ne compte pas."""
    away = np.abs(angles(channels))
    parts = np.where((away >= 60) & (away <= 120), 1.41, 1.0)
    if channels > SUB:
        parts[SUB] = 0
    return parts


def measure(get: Get, total: int) -> float | None:
    """Volume en LUFS, ou None pour un montage muet."""
    weights, energy = _weights(), []
    for start in range(0, total, _BLOCK * 10):
        data = get(start, _BLOCK * 10).reshape(10, _BLOCK, -1)
        spectrum = np.fft.rfft(data, axis=1)
        power = (spectrum.real**2 + spectrum.imag**2) @ _heard(data.shape[2])
        energy.append(power @ weights)
    energy = np.concatenate(energy)[: max(4, -(-total // _BLOCK))]
    blocks = np.convolve(energy, np.full(4, 0.25), "valid")
    blocks = blocks[blocks > _energy(-70)]  # les silences ne comptent pas
    if not len(blocks):
        return None
    return _loudness(blocks[blocks > blocks.mean() / 10].mean())


class Loudness:
    """Volume perçu d'un son qui défile, comme l'affiche une console."""

    def __init__(self):
        self._weights = _weights()
        self._waiting: list[np.ndarray] = []
        self._energy: list[float] = []  # tous les dixièmes de seconde
        self._sums: list[float] = []  # la somme de quatre d'entre eux, s'ils ne sont pas du silence
        self.now = (-np.inf, -np.inf)

    def hear(self, data: np.ndarray) -> tuple[float, float]:
        """Ajoute un morceau. Renvoie le volume des trois dernières secondes, puis celui de tout ce
        qui est entendu depuis le début, silences exclus. En LUFS."""
        self._waiting.append(data)
        if sum(map(len, self._waiting)) >= _BLOCK:
            waiting = np.concatenate(self._waiting)
            count = len(waiting) // _BLOCK
            self._waiting = [waiting[count * _BLOCK :]]
            blocks = waiting[: count * _BLOCK].reshape(count, _BLOCK, -1)
            spectrum = np.fft.rfft(blocks, axis=1)
            power = (spectrum.real**2 + spectrum.imag**2) @ _heard(blocks.shape[2]) @ self._weights
            for value in power.tolist():
                self._energy = [*self._energy[-29:], value]
                last = sum(self._energy[-4:]) / 4
                if len(self._energy) >= 4 and last > _energy(-70):
                    self._sums.append(last)
            self.now = self._short(), self._whole()
        return self.now

    def _short(self) -> float:
        energy = sum(self._energy) / len(self._energy)
        return _loudness(energy) if energy > _energy(-70) else -np.inf

    def _whole(self) -> float:
        if not self._sums:
            return -np.inf
        sums = np.array(self._sums)
        return _loudness(sums[sums > sums.mean() / 10].mean())


def _loudness(energy: float) -> float:
    return float(-0.691 + 10 * np.log10(energy))


def _energy(loudness: float) -> float:
    return 10 ** ((loudness + 0.691) / 10)


def limited(get: Get, start: int, count: int, gain: float, ceiling: float = CEILING) -> np.ndarray:
    """Le son multiplié par `gain`, dont les crêtes sont retenues sans être coupées."""
    first = start // _STEP - 2 * _EARLY - 1
    last = (start + count) // _STEP + 2 * _EARLY + 2
    data = get(first * _STEP, (last - first) * _STEP) * np.float32(gain)
    peaks = np.abs(data).max(axis=1).reshape(-1, _STEP).max(axis=1)
    if peaks.max() > ceiling:
        need = np.minimum(1, ceiling / np.maximum(peaks, 1e-9))
        width = 2 * _EARLY + 1
        lowest = np.lib.stride_tricks.sliding_window_view(need, width).min(axis=1)
        # Une moyenne de creux tous assez profonds l'est assez aussi : rien ne dépasse.
        soft = np.hanning(width + 1)[1:-1]
        ride = np.convolve(lowest, soft / soft.sum(), "valid")
        places = (np.arange(len(ride)) + first + 2 * _EARLY) * _STEP
        samples = np.interp(np.arange(start, start + count), places, ride)
        part = data[start - first * _STEP :][:count] * samples[:, None].astype(np.float32)
        return np.clip(part, -ceiling, ceiling)
    return data[start - first * _STEP :][:count]
