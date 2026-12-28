"""Son posé dans l'espace : force, direction et effet Doppler, tels que la caméra les entend.

L'unité est la hauteur du cadre, comme dans `render.space`. Tout le trajet se calcule d'un coup, une
valeur par image : le même instant donne toujours le même son, d'où que parte la lecture.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..core.model import LINEAR, Animation, Clip, Look, Project, limits
from ..render.space import LENS
from .source import SAMPLE_RATE
from .surround import SUB, full, toward

Get = Callable[[int, int], np.ndarray]  # premier échantillon, nombre

SPEED = 343 / 2.0  # du son, en hauteurs de cadre par seconde : un cadre haut de 2 mètres
_CLOSE = 0.25  # plus près de l'oreille, un son vient peu à peu de partout
_FASTEST, _SLOWEST = 1.0, 0.5  # au plus une octave plus haut, et une plus bas
_SIDES = 2  # échantillons lus de chaque côté pour en trouver un entre deux
_END = 240  # 5 ms : ce qui n'est pas encore arrivé à la fin du clip s'éteint sans claquer


@dataclass(frozen=True)
class Path:
    """Ce qu'entend la caméra d'une source, à chaque image du clip."""

    levels: np.ndarray  # force, selon la distance
    gains: np.ndarray  # part de chaque enceinte : (image, voie)
    delays: np.ndarray | None  # retard en échantillons, ou rien si aucun Doppler ne s'entend
    per_frame: float  # échantillons par image
    length: int  # du clip, en échantillons

    def _along(self, values: np.ndarray, start: int, count: int) -> np.ndarray:
        if len(values) == 1:
            return np.full(count, values[0])
        spots = np.arange(start, start + count) / self.per_frame
        return np.interp(spots, np.arange(len(values)), values)

    def level(self, start: int, count: int) -> np.ndarray:
        return self._along(self.levels, start, count)

    def heard(self, data: np.ndarray, start: int) -> np.ndarray:
        """Le son sur ses enceintes. La source est un seul point : ses voies se réunissent."""
        sources, channels = data.shape[1], self.gains.shape[1]
        point = data[:, full(sources)].sum(axis=1) * np.sqrt(0.5)
        output = np.zeros((len(data), channels), np.float32)
        for channel in full(channels):
            output[:, channel] = point * self._along(self.gains[:, channel], start, len(data))
        if sources > SUB:
            output[:, SUB] = data[:, SUB] * self.level(start, len(data))
        return output

    def late(self, get: Get, start: int, count: int) -> np.ndarray:
        """Le son lu avec le retard de chaque instant."""
        places = np.arange(start, start + count)
        spots = places - self._along(self.delays, start, count)
        first = int(np.floor(spots.min())) - _SIDES
        data = get(first, int(np.ceil(spots.max())) + 2 * _SIDES - first)
        spots -= first
        whole = np.floor(spots).astype(int)
        t = (spots - whole)[:, None].astype(np.float32)
        a, b, c, d = (data[whole + i] for i in (-1, 0, 1, 2))
        # Courbe de Catmull-Rom entre `b` et `c` : les aigus passent mieux qu'en ligne droite.
        output = b + t / 2 * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)))
        return output * np.clip((self.length - places) / _END, 0, 1)[:, None].astype(np.float32)


def path_key(project: Project, clip: Clip) -> tuple:
    """Tout ce dont dépend un trajet."""
    look = clip.look
    own = look.x, look.y, look.z, look.earshot, look.doppler
    moves = tuple(a for a in clip.animations if a.name in ("x", "y", "z"))
    shape = project.fps, project.width / project.height, project.speakers
    others = tuple(project.bearers(clip)), tuple(_cameras(project, clip))
    return own, moves, clip.start, clip.length, shape, others


def path_of(project: Project, clip: Clip) -> Path:
    frames = np.arange(clip.start, clip.end + 1)
    ratio = project.width / project.height
    spot, bearer = _source(project, clip, frames)
    eye, ears, camera = _listener(project, clip, frames)
    apart = (spot - eye) * [ratio, 1, 1]
    right, _down, ahead = np.einsum("fij,fi->jf", ears, apart)
    away = np.sqrt((apart**2).sum(axis=1))
    around = np.degrees(np.arctan2(right, ahead))
    reach = np.hypot(right, ahead) / np.maximum(away, _CLOSE)
    levels = clip.look.earshot / np.maximum(away, clip.look.earshot)
    gains = _shared(around, reach, project.speakers) * levels[:, None]
    per_frame = SAMPLE_RATE / float(project.fps)
    # Un changement de caméra ou d'objet n'est pas un mouvement.
    steps = np.diff(away) / SPEED * SAMPLE_RATE
    steps[(np.diff(camera) != 0) | (np.diff(bearer) != 0)] = 0
    steps = np.clip(steps * clip.look.doppler, -_FASTEST * per_frame, _SLOWEST * per_frame)
    delays = None
    if np.abs(steps).max(initial=0) > 1e-3:
        delays = np.concatenate([[0], np.cumsum(steps)])
        delays -= delays.min()  # au plus près, le son tombe juste sur l'image
    if (np.ptp(gains, axis=0) < 1e-9).all():
        levels, gains = levels[:1], gains[:1]
    return Path(levels, gains, delays, per_frame, round(clip.length * per_frame))


def _shared(around: np.ndarray, reach: np.ndarray, channels: int) -> np.ndarray:
    """Part de chaque enceinte, à puissance égale."""
    if channels > 2:
        return toward(around, channels, np.minimum(1, reach))
    side = np.sin(np.radians(around)) * np.minimum(1, reach)
    angle = (1 + side) * np.pi / 4
    return np.stack([np.cos(angle), np.sin(angle)], axis=1)


def _source(project: Project, clip: Clip, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Comme `Project.place_of`, à chaque image, et le numéro de ce que suit la source."""
    names, bearer = ("x", "y", "z"), np.zeros(len(frames), int)
    spot = np.stack([_values(clip, name, frames) for name in names], axis=1)
    base = np.zeros_like(spot)
    for number, held in enumerate(project.bearers(clip)):
        here = frames >= held.start if number else np.full(len(frames), True)
        inside = np.clip(frames[here], held.start, held.end - 1)
        base[here] = np.stack([_values(held, name, inside) for name in names], axis=1)
        bearer[here] = held.id
    return spot + base, bearer


def _cameras(project: Project, clip: Clip) -> list[Clip]:
    """Les caméras en service pendant ce clip, celle du dessus à la fin."""
    order = {t.id: i for i, t in enumerate(project.tracks) if t.enabled}
    found = [c for c in project.clips if c.rig == "camera" and c.track_id in order]
    found = [c for c in found if c.start <= clip.end and clip.start < c.end]
    return sorted(found, key=lambda c: order[c.track_id])


def _listener(project: Project, clip: Clip, frames: np.ndarray) -> tuple:
    """L'œil, ses axes (droite, bas, devant) en colonnes, et la caméra en service, à chaque
    image. Voir `render.space.eye`."""
    names = "x", "y", "z", "turn_x", "turn_y", "rotation", "lens"
    still = Look()
    values = {name: np.full(len(frames), getattr(still, name), float) for name in names}
    values["lens"][:] = LENS
    used = np.zeros(len(frames), int)
    for camera in _cameras(project, clip):
        here = (frames >= camera.start) & (frames < camera.end)
        used[here] = camera.id
        for name in names:
            values[name][here] = _values(camera, name, frames[here])
    if len(frames) > 1:  # la dernière valeur ne sert qu'à relier les points jusqu'au bout
        for kept in (*values.values(), used):
            kept[-1] = kept[-2] if used[-1] != used[-2] else kept[-1]
    x, y, roll = (np.radians(values[name]) for name in ("turn_x", "turn_y", "rotation"))
    zero, one = np.zeros(len(frames)), np.ones(len(frames))
    pivot = _rows((np.cos(y), zero, -np.sin(y)), (zero, one, zero), (np.sin(y), zero, np.cos(y)))
    tip = _rows((one, zero, zero), (zero, np.cos(x), np.sin(x)), (zero, -np.sin(x), np.cos(x)))
    spin = _rows(
        (np.cos(roll), -np.sin(roll), zero), (np.sin(roll), np.cos(roll), zero), (zero, zero, one)
    )
    ears = pivot @ tip @ spin
    ratio = project.width / project.height
    back = 0.5 / np.tan(np.radians(values["lens"]) / 2)
    eye = np.stack([values[name] for name in ("x", "y", "z")], axis=1)
    return eye - ears[:, :, 2] * back[:, None] / [ratio, 1, 1], ears, used


def _rows(*rows: tuple) -> np.ndarray:
    return np.stack([np.stack(row, axis=1) for row in rows], axis=1)


def _values(clip: Clip, name: str, frames: np.ndarray) -> np.ndarray:
    """Un réglage à chacune de ces images. Comme `Clip.look_at`, mais d'un seul calcul."""
    animation = clip.animation(name)
    if animation is None:
        return np.full(len(frames), float(getattr(clip.look, name)))
    return _curve(animation, frames - clip.start)


def _curve(animation: Animation, places: np.ndarray) -> np.ndarray:
    keys = animation.keys
    at = np.array([k.at for k in keys])
    index = np.searchsorted(at, places, "right") - 1
    values = np.array([k.value for k in keys])[np.maximum(index, 0)]
    moving = [i for i, k in enumerate(keys[:-1]) if k.ease]
    for i in moving:
        inside = index == i
        if not inside.any():
            continue
        part = (places[inside] - at[i]) / (at[i + 1] - at[i])
        if keys[i].ease != LINEAR:
            part = _eased(keys[i].ease, part)
        values[inside] += (keys[i + 1].value - keys[i].value) * part
    return np.clip(values, *limits(animation.name))


def _eased(ease: tuple[float, ...], x: np.ndarray) -> np.ndarray:
    """Comme `model.ease_at`, pour beaucoup d'instants."""
    x1, y1, x2, y2 = ease
    low, high = np.zeros(len(x)), np.ones(len(x))
    for _ in range(24):
        t = (low + high) / 2
        early = 3 * (1 - t) ** 2 * t * x1 + 3 * (1 - t) * t * t * x2 + t**3 < x
        low, high = np.where(early, t, low), np.where(early, high, t)
    return 3 * (1 - t) ** 2 * t * y1 + 3 * (1 - t) * t * t * y2 + t**3
