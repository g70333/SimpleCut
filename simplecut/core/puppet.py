"""Pose d'une marionnette : où vont ses points, et comment un geste les fait bouger.

Un point relié à un autre forme un os. `turn` le tourne autour du point auquel il est relié, et tout
ce qui suit tourne avec lui : un bras garde sa longueur entre deux images clés, au lieu de rétrécir
comme le ferait un point qui va tout droit. Les places sont en hauteurs d'image.
"""

from __future__ import annotations

import math
from dataclasses import replace

from .model import Pin, limits_of_pin

Spot = tuple[float, float]
Pose = dict[int, tuple[float, float, float]]  # place, et angle en degrés, de chaque point

# Nom, point auquel il est relié, et place dans le cadre du personnage, de 0 à 1.
_SKELETON = (
    ("Bassin", "", 0.5, 0.52),
    ("Torse", "Bassin", 0.5, 0.3),
    ("Cou", "Torse", 0.5, 0.18),
    ("Tête", "Cou", 0.5, 0.06),
    ("Épaule gauche", "Torse", 0.3, 0.22),
    ("Coude gauche", "Épaule gauche", 0.18, 0.37),
    ("Main gauche", "Coude gauche", 0.1, 0.52),
    ("Épaule droite", "Torse", 0.7, 0.22),
    ("Coude droit", "Épaule droite", 0.82, 0.37),
    ("Main droite", "Coude droit", 0.9, 0.52),
    ("Hanche gauche", "Bassin", 0.4, 0.55),
    ("Genou gauche", "Hanche gauche", 0.38, 0.76),
    ("Pied gauche", "Genou gauche", 0.36, 0.96),
    ("Hanche droite", "Bassin", 0.6, 0.55),
    ("Genou droit", "Hanche droite", 0.62, 0.76),
    ("Pied droit", "Genou droit", 0.64, 0.96),
)


NAMES = tuple(name for name, *_rest in _SKELETON)


def skeleton(left: float, top: float, right: float, bottom: float) -> tuple[Pin, ...]:
    numbers = {name: i for i, (name, *_rest) in enumerate(_SKELETON, 1)} | {"": 0}
    return tuple(
        Pin(numbers[name], numbers[parent], name,
            round(left + x * (right - left), 5), round(top + y * (bottom - top), 5))
        for name, parent, x, y in _SKELETON
    )  # fmt: skip


def standing(joints: dict[str, Spot]) -> tuple[Pin, ...]:
    """Le squelette dont on connaît ces articulations, en fractions de l'image. Un point absent est
    remplacé par le précédent."""
    parents = {name: parent for name, parent, _x, _y in _SKELETON}
    names = [name for name in parents if name in joints]
    numbers = {name: i for i, name in enumerate(names, 1)} | {"": 0}

    def above(name: str) -> int:
        while (name := parents[name]) and name not in numbers:
            pass
        return numbers[name]

    return tuple(
        Pin(numbers[name], above(name), name, *(round(float(v), 5) for v in joints[name]))
        for name in names
    )


def turned(way: Spot, degrees: float) -> Spot:
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return c * way[0] - s * way[1], s * way[0] + c * way[1]


def home(pin: Pin, aspect: float) -> Spot:
    return pin.home_x * aspect, pin.home_y


def ordered(pins: tuple[Pin, ...]) -> list[Pin]:
    """Chaque point après celui auquel il est relié."""
    known, done, found = {p.id: p for p in pins}, set(), []

    def visit(pin: Pin) -> None:
        if pin.id in done:
            return
        if pin.parent:
            visit(known[pin.parent])
        done.add(pin.id)
        found.append(pin)

    for pin in pins:
        visit(pin)
    return found


def pose(pins: tuple[Pin, ...], aspect: float) -> Pose:
    """`aspect` : largeur de l'image pour une hauteur de 1."""
    known, found = {p.id: p for p in pins}, {}
    for pin in ordered(pins):
        x, y = home(pin, aspect)
        if pin.parent:
            from_x, from_y = home(known[pin.parent], aspect)
            left, top, angle = found[pin.parent]
            angle += pin.turn
            way = turned((x - from_x, y - from_y), angle)
            found[pin.id] = left + way[0] * pin.stretch, top + way[1] * pin.stretch, angle
        else:
            found[pin.id] = x + pin.x, y + pin.y, pin.turn
    return found


def posed(pins: tuple[Pin, ...], values: dict[int, dict]) -> tuple[Pin, ...]:
    return tuple(replace(pin, **values.get(pin.id, {})) for pin in pins)


def moved(pins: tuple[Pin, ...], aspect: float, number: int, to: Spot) -> dict[int, dict]:
    """Ce qui amène un point à cet endroit : un point libre s'y déplace, et un bout de membre y va
    en pliant les deux os qui le tiennent. Au milieu d'un membre, seul son os tourne."""
    known, now = {p.id: p for p in pins}, pose(pins, aspect)
    pin = known[number]
    if not pin.parent:
        x, y = home(pin, aspect)
        return {number: _within({"x": to[0] - x, "y": to[1] - y})}
    joint = known[pin.parent]
    last = not any(p.parent == number for p in pins)
    alone = sum(p.parent == joint.id for p in pins) == 1  # un tronc à plusieurs branches reste là
    if last and alone and joint.parent:
        return _bent(pin, joint, now, to)
    return {number: _within({"turn": pin.turn + _angle(now[joint.id], now[number], to)})}


def _bent(pin: Pin, joint: Pin, now: Pose, to: Spot) -> dict[int, dict]:
    """Plie un membre de deux os, du même côté qu'avant."""
    top, middle, end = (now[i][:2] for i in (joint.parent, joint.id, pin.id))
    upper, lower = math.dist(top, middle), math.dist(middle, end)
    if min(upper, lower) < 1e-6:
        return {pin.id: _within({"turn": pin.turn + _angle(middle, end, to)})}
    away = min(upper + lower, max(abs(upper - lower), math.dist(top, to), 1e-6))
    part = (upper**2 + away**2 - lower**2) / (2 * upper * away)
    open_by = math.degrees(math.acos(min(1.0, max(-1.0, part))))
    side = (middle[0] - top[0]) * (end[1] - top[1]) - (middle[1] - top[1]) * (end[0] - top[0])
    straight = _direction(top, to) if math.dist(top, to) > 1e-6 else _direction(top, end)
    wanted = straight + (-open_by if side > 0 else open_by)
    first = _short(wanted - _direction(top, middle))
    elbow = turned((upper, 0.0), wanted)
    elbow = top[0] + elbow[0], top[1] + elbow[1]
    reached = turned((away, 0.0), straight)
    reached = top[0] + reached[0], top[1] + reached[1]
    second = _short(_direction(elbow, reached) - _direction(middle, end) - first)
    return {
        joint.id: _within({"turn": joint.turn + first}),
        pin.id: _within({"turn": pin.turn + second}),
    }


def _direction(start: Spot, end: Spot) -> float:
    return math.degrees(math.atan2(end[1] - start[1], end[0] - start[0]))


def _short(angle: float) -> float:
    return (angle + 180) % 360 - 180


def _angle(center: tuple, now: tuple, to: Spot) -> float:
    if math.dist(center[:2], to) < 1e-6:
        return 0.0
    return _short(_direction(center, to) - _direction(center, now))


def _within(values: dict[str, float]) -> dict[str, float]:
    found = {}
    for name, value in values.items():
        low, high = limits_of_pin(name)
        found[name] = round(min(high, max(low, value)), 4)
    return found
