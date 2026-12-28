"""Vitesse d'un clip qui passe par plusieurs points.

Chaque point donne une vitesse à un instant de la timeline. La source avance de l'aire sous cette
courbe : elle se calcule exactement, sans quoi une coupe décalerait l'image d'un rien à chaque fois.
"""

from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
from typing import NamedTuple

import numpy as np


class Pace(NamedTuple):
    at: Fraction  # images depuis le début du clip ; peut en sortir après une coupe
    speed: Fraction
    smooth: bool = True  # va au suivant en douceur, sinon en ligne droite


Ramp = tuple[Pace, ...]
MOST_PACES = 40


def speed_at(ramp: Ramp, x: Fraction) -> Fraction:
    """Avant le premier point et après le dernier, la vitesse ne change plus."""
    if x <= ramp[0].at:
        return ramp[0].speed
    for a, b in zip(ramp, ramp[1:], strict=False):
        if x < b.at:
            u = (x - a.at) / (b.at - a.at)
            return a.speed + (b.speed - a.speed) * (u * u * (3 - 2 * u) if a.smooth else u)
    return ramp[-1].speed


def travelled(ramp: Ramp, x: Fraction) -> Fraction:
    """Images de la source parcourues entre le début du clip et `x`."""
    return _area(ramp, Fraction(x)) - _area(ramp, Fraction(0))


def _area(ramp: Ramp, x: Fraction) -> Fraction:
    """L'aire depuis le premier point."""
    if x <= ramp[0].at:
        return ramp[0].speed * (x - ramp[0].at)
    total = Fraction(0)
    for a, b in zip(ramp, ramp[1:], strict=False):
        width, rise = b.at - a.at, b.speed - a.speed
        if x < b.at:
            u = (x - a.at) / width
            bent = u**3 - u**4 / 2 if a.smooth else u * u / 2
            return total + width * (a.speed * u + rise * bent)
        total += width * (a.speed + b.speed) / 2
    return total + ramp[-1].speed * (x - ramp[-1].at)


def travelled_all(ramp: Ramp, places: np.ndarray, unit: float = 1.0) -> np.ndarray:
    """`travelled` pour beaucoup d'instants. `unit` : ce que vaut une image dans leur unité."""
    at = np.array([float(p.at) for p in ramp]) * unit
    speeds, smooth = np.array([float(p.speed) for p in ramp]), np.array([p.smooth for p in ramp])
    widths = np.diff(at)
    before = np.concatenate([[0], np.cumsum(widths * (speeds[:-1] + speeds[1:]) / 2)])

    def area(x: np.ndarray) -> np.ndarray:
        i = np.clip(np.searchsorted(at, x, "right") - 1, 0, len(widths) - 1)
        u = np.clip((x - at[i]) / widths[i], 0, 1)
        bent = np.where(smooth[i], u**3 - u**4 / 2, u * u / 2)
        inside = before[i] + widths[i] * (speeds[i] * u + (speeds[i + 1] - speeds[i]) * bent)
        early, late = np.minimum(x - at[0], 0), np.maximum(x - at[-1], 0)
        return inside + speeds[0] * early + speeds[-1] * late

    return area(np.asarray(places, float)) - area(np.zeros(1))


def shifted(ramp: Ramp, by: Fraction | int) -> Ramp:
    return tuple(p._replace(at=p.at + by) for p in ramp)


def laid(points: Iterable[tuple[Fraction, Fraction]], used: Fraction, smooth: bool) -> Ramp:
    """Les points donnés le long de la source, posés sur la timeline.

    `points` : part du passage joué, de 0 à 1, et vitesse. `used` : images de source à jouer."""
    points = sorted(dict(points).items())
    if points[0][0] > 0:
        points.insert(0, (Fraction(0), points[0][1]))
    if points[-1][0] < 1:
        points.append((Fraction(1), points[-1][1]))
    at, ramp = Fraction(0), [Pace(Fraction(0), points[0][1], smooth)]
    for (start, slow), (end, fast) in zip(points, points[1:], strict=False):
        at += used * (end - start) / ((slow + fast) / 2)
        # Un millième d'image près : les calculs exacts gardent des nombres courts.
        place = max(Fraction(round(at * 1000), 1000), ramp[-1].at + Fraction(1, 1000))
        ramp.append(Pace(place, fast, smooth))
    return tuple(ramp)


def ending(ramp: Ramp, length: int) -> Fraction:
    """Où finit vraiment le passage. La durée d'un clip s'arrondit à l'image : sans cela, chaque
    retouche de la courbe en rognerait un peu."""
    last = ramp[-1].at
    return last if abs(last - length) < 1 else Fraction(length)


def along(ramp: Ramp, length: int) -> list[tuple[float, float]]:
    """Le contraire de `laid` : les points du clip, en part de la source jouée."""
    end = ending(ramp, length)
    total = float(travelled(ramp, end))
    inside = [Fraction(0), *(p.at for p in ramp if 0 < p.at < end), end]
    return [(float(travelled(ramp, x)) / total, float(speed_at(ramp, x))) for x in inside]
