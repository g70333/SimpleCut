"""Ordre de dessin des calques de l'espace, du plus loin au plus près.

Deux calques qui se croisent n'ont pas d'ordre : l'un des deux est alors coupé le long de l'autre,
et chaque morceau se range de son côté. Comme les calques peuvent être transparents, un tampon de
profondeur ne suffirait pas.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

Cut = tuple[float, float, float]  # garde a·x + b·y + c ≥ 0, x et y de 0 à 1 sur le calque
MOST_CUTS = 8
_MOST_PIECES = 400  # au-delà, l'ordre des centres suffit
_CORNERS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)


@dataclass(frozen=True, eq=False)
class Piece:
    index: int  # calque, dans l'ordre des pistes
    points: np.ndarray  # contour, par rapport à l'œil
    frame: np.ndarray  # colonnes : demi-largeur, demi-hauteur et centre du calque
    normal: np.ndarray
    whole: bool  # ne se coupe pas : objet en volume, ou effet qui déborde
    cuts: tuple[Cut, ...] = ()

    @property
    def center(self) -> np.ndarray:
        return self.frame[:, 2]


def piece(index: int, rows: np.ndarray, half: tuple[float, float], whole: bool) -> Piece:
    """`rows` : du centre du calque à l'espace, vu de l'œil."""
    frame = rows * [half[0], half[1], 1]
    normal = np.cross(rows[:, 0], rows[:, 1])
    points = _CORNERS @ frame[:, :2].T + frame[:, 2]
    return Piece(index, points, frame, normal / max(np.linalg.norm(normal), 1e-9), whole)


def ordered(pieces: list[Piece], unit: float) -> list[Piece]:
    """`unit` : hauteur du cadre, qui donne la finesse des comparaisons."""
    budget = [_MOST_PIECES]
    found = _sorted(pieces, unit * 1e-4, budget)
    return found if budget[0] > 0 else _by_center(pieces)


def _by_center(pieces: list[Piece]) -> list[Piece]:
    return sorted(pieces, key=lambda p: -round(float(p.center[2]), 3))


def _sorted(pieces: list[Piece], close: float, budget: list[int]) -> list[Piece]:
    if len(pieces) < 2 or budget[0] <= 0:
        return pieces
    flat = [p for p in pieces if not p.whole]
    if not flat:
        return _by_center(pieces)
    # Celui du milieu partage les calques parallèles en deux moitiés.
    root = _by_center(flat)[len(flat) // 2]
    normal, away = root.normal, float(root.normal @ root.center)
    ahead, behind, level = [], [], []
    for one in pieces:
        sides = one.points @ normal - away
        if one is root or np.abs(sides).max() <= close:
            level.append(one)
        elif sides.min() >= -close:
            ahead.append(one)
        elif sides.max() <= close:
            behind.append(one)
        elif one.whole or len(one.cuts) == MOST_CUTS:
            (ahead if one.center @ normal > away else behind).append(one)
        else:
            budget[0] -= 1
            a, b, c = (float(v) for v in normal @ one.frame)
            line = np.array([2 * a, 2 * b, c - away - a - b])
            for sign, side in ((1, ahead), (-1, behind)):
                cut = tuple(float(v) for v in sign * line)
                points = _clipped(one.points, sign * sides)
                side.append(replace(one, points=points, cuts=(*one.cuts, cut)))
    if away < 0:  # l'œil, à l'origine, est du côté de la normale
        ahead, behind = behind, ahead
    # `ahead` est maintenant le côté où l'œil n'est pas.
    return [*_sorted(ahead, close, budget), *level, *_sorted(behind, close, budget)]


def _clipped(points: np.ndarray, sides: np.ndarray) -> np.ndarray:
    """Partie d'un contour où `sides` est positif."""
    kept = []
    for i in range(len(points)):
        j = (i + 1) % len(points)
        if sides[i] >= 0:
            kept.append(points[i])
        if (sides[i] > 0) != (sides[j] > 0) and sides[i] != sides[j]:
            part = sides[i] / (sides[i] - sides[j])
            kept.append(points[i] + part * (points[j] - points[i]))
    return np.array(kept)
