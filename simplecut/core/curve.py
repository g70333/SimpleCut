"""Courbe lisse qui passe par des points : étalonnage et égaliseur s'en servent."""

from __future__ import annotations

import numpy as np

from .model import Points


def curve(points: Points, at: np.ndarray, around: bool = False) -> np.ndarray:
    """Valeurs, aux entrées `at`, d'une courbe lisse qui passe par ces points sans les dépasser.

    Avant le premier point et après le dernier, elle reste à plat. `around` la referme : l'entrée 1
    rejoint l'entrée 0.
    """
    x, y = np.array(points, float).T
    if around:
        if x[-1] - x[0] >= 1:  # le même point, donné aux deux bouts
            x, y = x[:-1], y[:-1]
        x = np.concatenate([x[-2:] - 1, x, x[:2] + 1]) if len(x) > 1 else x + [-1, 0, 1]
        y = np.concatenate([y[-2:], y, y[:2]]) if len(y) > 1 else y.repeat(3)
    if len(x) == 1:
        return np.full(len(at), y[0])
    width = np.diff(x)
    slope = np.diff(y) / width
    # Pente à chaque point (Fritsch et Carlson) : nulle aux sommets, sinon entre ses voisines.
    before, after = slope[:-1], slope[1:]
    one, two = 2 * width[1:] + width[:-1], width[1:] + 2 * width[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        inner = np.where(before * after > 0, (one + two) / (one / before + two / after), 0.0)
    steep = np.concatenate([slope[:1], inner, slope[-1:]])
    at = np.clip(at, x[0], x[-1])
    index = np.clip(np.searchsorted(x, at, "right") - 1, 0, len(width) - 1)
    t, w = (at - x[index]) / width[index], width[index]
    return (
        y[index] * (1 + 2 * t) * (1 - t) ** 2
        + steep[index] * w * t * (1 - t) ** 2
        + y[index + 1] * t * t * (3 - 2 * t)
        + steep[index + 1] * w * t * t * (t - 1)
    )
