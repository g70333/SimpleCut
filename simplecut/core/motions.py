"""Mouvements de marionnette, indépendants du personnage : ceux fournis, et ceux qu'on enregistre.

Un mouvement se donne par le nom des points. Un bras ou une jambe prend la même direction que chez
le modèle, même si les deux personnages ne se tiennent pas pareil au repos. Le reste du corps tourne
seulement du même angle, pour garder ses proportions.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

from .model import (
    PIN_ANIMATED,
    PIN_PART,
    SMOOTH,
    Clip,
    Key,
    Pin,
    ProjectError,
    in_zone,
    limits_of_pin,
)
from .puppet import home

Motion = dict[str, Any]  # `length` en secondes, `size` et `bones`, prêt pour un fichier JSON
_LIMBS = ("Coude", "Main", "Genou", "Pied")
MOST_KEYS = 20000


def _bone(rest: float | None = None, **moves: list) -> dict:
    return {"rest": rest} | {name: [list(key) for key in keys] for name, keys in moves.items()}


def _waved(*values: float, length: float) -> list:
    """Ces valeurs à intervalles réguliers, et retour à la première."""
    values = (*values, values[0])
    return [(length * i / (len(values) - 1), value) for i, value in enumerate(values)]


def _built(length: float, **bones: dict) -> Motion:
    named = {name.replace("_", " "): bone for name, bone in bones.items()}
    return {"length": length, "size": 1.0, "bones": named}


# Directions en degrés : 0 vers la droite, 90 vers le bas, -90 vers le haut.
BUILT: dict[str, Motion] = {
    "Respirer": _built(
        3.0,
        Torse=_bone(stretch=_waved(1.0, 1.035, length=3.0)),
        Tête=_bone(turn=_waved(-1.0, 1.0, length=3.0)),
        Coude_gauche=_bone(turn=_waved(0.0, 3.0, length=3.0)),
        Coude_droit=_bone(turn=_waved(0.0, -3.0, length=3.0)),
    ),
    "Balancer la tête": _built(
        1.0,
        Cou=_bone(turn=_waved(-4.0, 4.0, length=1.0)),
        Tête=_bone(turn=_waved(-10.0, 10.0, length=1.0)),
    ),
    "Saluer de la main": _built(
        3.0,
        Coude_droit=_bone(75.0, turn=[(0, 0), (0.5, -105), (2.5, -105), (3, 0)]),
        Main_droite=_bone(75.0, turn=[(0, 0), (0.5, -60), (0.9, -30), (1.3, -75), (1.7, -30),
                                      (2.1, -75), (2.5, -60), (3, 0)]),
        Tête=_bone(turn=[(0, 0), (0.5, 6), (2.5, 6), (3, 0)]),
    ),
    "Danser": _built(
        1.6,
        Bassin=_bone(x=_waved(-0.015, 0.015, length=1.6)),
        Torse=_bone(turn=_waved(6.0, -6.0, length=1.6)),
        Tête=_bone(turn=_waved(8.0, -8.0, length=1.6)),
        Coude_gauche=_bone(105.0, turn=_waved(85.0, 105.0, length=1.6)),
        Main_gauche=_bone(105.0, turn=_waved(60.0, 35.0, length=1.6)),
        Coude_droit=_bone(75.0, turn=_waved(-105.0, -85.0, length=1.6)),
        Main_droite=_bone(75.0, turn=_waved(-35.0, -60.0, length=1.6)),
        Genou_gauche=_bone(turn=_waved(22.0, 0.0, length=1.6)),
        Pied_gauche=_bone(turn=_waved(-22.0, 0.0, length=1.6)),
        Genou_droit=_bone(turn=_waved(0.0, -22.0, length=1.6)),
        Pied_droit=_bone(turn=_waved(0.0, 22.0, length=1.6)),
    ),
    "Sauter": _built(
        1.2,
        Bassin=_bone(y=[(0, 0), (0.3, 0.03), (0.6, -0.14), (0.9, 0.03), (1.2, 0)]),
        Torse=_bone(stretch=[(0, 1), (0.3, 0.92), (0.6, 1.05), (0.9, 0.92), (1.2, 1)]),
        Coude_gauche=_bone(105.0, turn=[(0, 0), (0.3, -10), (0.6, 90), (0.9, 20), (1.2, 0)]),
        Coude_droit=_bone(75.0, turn=[(0, 0), (0.3, 10), (0.6, -90), (0.9, -20), (1.2, 0)]),
        Genou_gauche=_bone(turn=[(0, 0), (0.3, 24), (0.6, 0), (0.9, 24), (1.2, 0)]),
        Pied_gauche=_bone(turn=[(0, 0), (0.3, -48), (0.6, 0), (0.9, -48), (1.2, 0)]),
        Genou_droit=_bone(turn=[(0, 0), (0.3, -24), (0.6, 0), (0.9, -24), (1.2, 0)]),
        Pied_droit=_bone(turn=[(0, 0), (0.3, 48), (0.6, 0), (0.9, 48), (1.2, 0)]),
    ),
}  # fmt: skip


def label(pin: Pin) -> str:
    return pin.name or f"Point {pin.id}"


def _rests(pins: tuple[Pin, ...], aspect: float) -> dict[str, float]:
    """Direction de chaque os au repos."""
    known, found = {p.id: p for p in pins}, {}
    for pin in pins:
        if pin.parent:
            (x, y), (to_x, to_y) = home(known[pin.parent], aspect), home(pin, aspect)
            found[label(pin)] = math.degrees(math.atan2(to_y - y, to_x - x))
    return found


def _size(pins: tuple[Pin, ...]) -> float:
    tall = [pin.home_y for pin in pins]
    return max(max(tall) - min(tall), 0.05)


def record(clip: Clip, aspect: float, fps: Fraction) -> Motion:
    """Le mouvement de la marionnette de ce clip."""
    pins, bones = clip.look.pins, {}
    moves = {a.name: a.keys for a in clip.animations}
    times = [k.at for pin in pins for f in PIN_ANIMATED
             for k in moves.get(in_zone(PIN_PART + pin.id, f), ())]  # fmt: skip
    first, rests = min(times, default=0), _rests(pins, aspect)
    for pin in pins:
        bone: dict[str, Any] = {}
        for field in PIN_ANIMATED:
            still = getattr(pin, field)
            if keys := moves.get(in_zone(PIN_PART + pin.id, field)):
                bone[field] = [[float((k.at - first) / fps), k.value, list(k.ease)] for k in keys]
            elif still != getattr(Pin(1), field):
                bone[field] = [[0.0, still]]
        if bone:
            bones[label(pin)] = {"rest": rests.get(label(pin))} | bone
    if not bones:
        raise ProjectError("Ce personnage ne bouge pas encore : il n'y a rien à enregistrer")
    length = float((max(times, default=0) - first) / fps)
    return {"length": length, "size": _size(pins), "bones": bones}


def fitted(
    motion: Motion, pins: tuple[Pin, ...], aspect: float, fps: Fraction, room: int, repeat: bool
) -> tuple[dict[str, tuple[Key, ...]], int]:
    """Images clés qui donnent ce mouvement à ces points, à partir de l'image 0, et sa durée en
    images. `repeat` le répète pendant `room` images."""
    try:
        return _fitted(motion, pins, aspect, fps, room, repeat)
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as error:
        raise ProjectError("Ce mouvement est illisible") from error


def _fitted(motion, pins, aspect, fps, room, repeat):
    span = max(0, round(float(motion["length"]) * fps))
    times = max(1, math.ceil(room / span)) if repeat and span else 1
    bones, rests = motion["bones"], _rests(pins, aspect)
    known = {p.id: p for p in pins}
    grown = _size(pins) / float(motion["size"])

    def offset(pin: Pin | None) -> float:
        """Ce que ce membre tourne en plus pour partir de la même direction que le modèle."""
        name = label(pin) if pin else ""
        if not name.startswith(_LIMBS) or name not in bones or name not in rests:
            return 0.0
        rest = bones[name].get("rest")
        return 0.0 if rest is None else (float(rest) - rests[name] + 180) % 360 - 180

    found: dict[str, tuple[Key, ...]] = {}
    for pin in pins:
        bone = bones.get(label(pin))
        if not bone:
            continue
        shift = offset(pin) - offset(known.get(pin.parent))
        for field in PIN_ANIMATED:
            if field not in bone or (field in "xy" and pin.parent):
                continue
            keys = {}
            by, more = (grown, 0.0) if field in "xy" else (1.0, shift if field == "turn" else 0.0)
            low, high = limits_of_pin(field)
            if len(bone[field]) * times > MOST_KEYS:
                raise ProjectError("Ce mouvement est trop court pour être répété si longtemps")
            for turn in range(times):
                for moment, value, *ease in bone[field]:
                    at = turn * span + round(float(moment) * fps)
                    curve = tuple(map(_unit, ease[0])) if ease else SMOOTH
                    if len(curve) not in (0, 4):
                        raise ValueError(curve)
                    keys[at] = Key(at, min(high, max(low, float(value) * by + more)), curve)
            found[in_zone(PIN_PART + pin.id, field)] = tuple(keys[at] for at in sorted(keys))
    if not found:
        raise ProjectError("Aucun point de ce personnage n'a le nom de ceux du mouvement")
    return found, times * span


def _unit(value: Any) -> float:
    if not math.isfinite(value := float(value)):
        raise ValueError(value)
    return value
