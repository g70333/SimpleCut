"""Écoute d'un son seul, sans toucher à la lecture du montage."""

from __future__ import annotations

import numpy as np

from ..media.surround import fold


class Take:
    """Un son joué une fois, du début à la fin. La carte son l'appelle comme une lecture."""

    def __init__(self, data: np.ndarray):
        self._data, self._at = data, 0
        self.channels = data.shape[1]

    @property
    def done(self) -> bool:
        return self._at >= len(self._data)

    @property
    def part(self) -> float:
        """Ce qui est déjà joué, de 0 à 1."""
        return min(1.0, self._at / max(1, len(self._data)))

    def unlock(self) -> None:
        """Aucun périphérique ne peut le jouer : il attend qu'il y en ait un."""

    def fill(self, output: np.ndarray, count: int, _heard_at: float) -> None:
        block = self._data[self._at : self._at + count]
        output[: len(block)] = fold(block, output.shape[1])
        output[len(block) :] = 0
        self._at += count
