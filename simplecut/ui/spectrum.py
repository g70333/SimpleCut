"""Spectre du son que l'on entend, montré derrière la courbe de l'égaliseur."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QObject, QTimer

from ..media.source import SAMPLE_RATE
from ..playback.player import Player

POINTS = 72
_LOW, _HIGH = 20, 20000
_FLOOR = -78.0  # décibels
_TILT = 3.0  # par octave : un son équilibré paraît plat, comme à l'oreille
_FALL = 0.035  # par image : le spectre redescend doucement


def spectrum(data: np.ndarray) -> np.ndarray:
    """Force de chaque fréquence, de 0 à 1, à intervalles égaux pour l'oreille."""
    count = len(data)
    window = np.hanning(count)
    power = np.abs(np.fft.rfft(data * window[:, None], axis=0)) ** 2
    power = power.sum(axis=1) * 2 / (window.sum() ** 2)
    summed = np.concatenate([[0.0], power.cumsum()])
    edges = np.geomspace(_LOW, _HIGH, POINTS + 1) * count / SAMPLE_RATE
    # Dans les graves, un point est plus étroit qu'une mesure : on lit entre les deux.
    amount = np.diff(np.interp(edges, np.arange(len(summed)) - 0.5, summed))
    centers = np.sqrt(edges[1:] * edges[:-1]) * SAMPLE_RATE / count
    decibels = 10 * np.log10(np.maximum(amount, 1e-12)) + _TILT * np.log2(centers / 1000)
    return np.clip(1 - decibels / _FLOOR, 0, 1)


class SpectrumFeed(QObject):
    """Dessine le spectre derrière les égaliseurs que l'on voit, pendant la lecture."""

    def __init__(self, player: Player, seen: Callable[[], tuple[list, int]]):
        """`seen` donne les courbes visibles et leur piste, 0 pour la sortie."""
        super().__init__()
        self._player, self._seen = player, seen
        self._values = np.zeros(POINTS)
        self._track = 0
        timer = QTimer(self, interval=33)
        timer.timeout.connect(self._tick)
        timer.start()

    def _tick(self) -> None:
        if not self._player.playing and not self._values.any():
            return
        curves, track = self._seen()
        if track != self._track:
            self._track = track
            self._values = np.zeros(POINTS)
            self._player.tap(track)
        heard = self._player.heard if curves else None
        now = spectrum(heard[0]) if heard else np.zeros(POINTS)
        self._values = np.maximum(now, self._values - _FALL).clip(0, 1)
        for curve in curves:
            curve.show_spectrum(self._values)
