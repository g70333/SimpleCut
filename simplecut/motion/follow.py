"""Accroche un titre, un clip ou une zone à ce qui bouge dans l'image d'un autre clip.

L'élément est suivi sur chaque image du montage, puis ce qui suit reçoit des images clés, comme s'il
avait été placé à la main. Elles restent donc modifiables.

Les places dans l'image du clip suivi se comptent en hauteurs d'image à partir de son centre, comme
celles des zones.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from itertools import pairwise

import numpy as np

from ..core.model import Clip, Project, ProjectError, from_dict, in_zone, limits
from ..media.source import Picture, VideoReader
from .tracker import SIDE, Spot, Tracker

_BATCH = 90  # images gardées en mémoire pour suivre à reculons
_PATIENCE = 5  # secondes d'absence au bout desquelles on cesse de chercher
# Écart permis entre le mouvement et ses images clés : hauteurs d'image, tailles, radians
_SLACK = 0.0004, 0.002, 0.003


@dataclass(frozen=True, slots=True)
class Request:
    """Ce qu'il faut suivre : un rectangle de l'image d'un clip, vu à l'instant `frame`."""

    clip: int
    frame: int
    x: float  # centre
    y: float
    width: float
    height: float
    first: int  # images du montage où le suivre, la dernière non comprise
    last: int


# --- Suivre


def check(project: Project, wanted: Request) -> None:
    clip = project.get_clip(wanted.clip)
    media = None if clip.made else project.source(clip)
    if media is None or not media.has_video or media.is_image or media.is_sequence:
        raise ProjectError("Seul un clip vidéo peut être suivi")
    if not clip.start <= wanted.first <= wanted.frame < wanted.last <= clip.end:
        raise ProjectError("Le passage à suivre sort du clip")
    if min(wanted.width, wanted.height) <= 0:
        raise ProjectError("Le cadre est vide")


def trace(project: Project, wanted: Request, progress: Callable[[float], None]) -> list[Spot]:
    """Place de l'élément sur chaque image, de `first` à `last`."""
    check(project, wanted)
    clip = project.get_clip(wanted.clip)
    reader = VideoReader(project.source(clip).path)
    count, done = wanted.last - wanted.first, 0

    def picture(frame: int) -> Picture:
        seen = reader.picture_at(clip.seen_time(frame, project.fps))
        if seen is None:
            raise ProjectError("Image illisible")
        return seen

    def gone(spot: Spot, since: int) -> bool:
        return not spot.seen and since > _PATIENCE * project.fps

    def step() -> None:
        nonlocal done
        done += 1
        progress(done / count)

    try:
        start = luminance(picture(wanted.frame))
        height, width = start.shape
        place = (width / 2 + wanted.x * height - 0.5, height / 2 + wanted.y * height - 0.5)

        def tracker() -> Tracker:
            return Tracker(start, *place, wanted.width * height, wanted.height * height)

        found = {wanted.frame: Spot(*place)}
        forward, last, spot = tracker(), None, found[wanted.frame]
        if not forward.usable:
            raise ProjectError("Rien ne se distingue dans ce cadre. Entourer un détail plus net.")
        step()
        alone = 0  # images de suite sans l'élément
        for frame in range(wanted.frame + 1, wanted.last):
            alone = 0 if spot.seen else alone + 1
            if gone(spot, alone):
                found |= dict.fromkeys(range(frame, wanted.last), spot)
                break
            seen = picture(frame)
            if seen is not last:  # une image de la vidéo peut durer plusieurs images du montage
                last, spot = seen, forward.follow(luminance(seen))
            found[frame] = spot
            step()
        backward, last, spot, alone = tracker(), None, found[wanted.frame], 0
        for stop in range(wanted.frame, wanted.first, -_BATCH):
            batch: list[tuple[Picture, np.ndarray]] = []
            begin = max(wanted.first, stop - _BATCH)
            if gone(spot, alone):
                found |= dict.fromkeys(range(wanted.first, stop), spot)
                break
            for frame in range(begin, stop):
                seen = picture(frame)
                same = batch and batch[-1][0] is seen
                batch.append(batch[-1] if same else (seen, luminance(seen)))
            for frame, (seen, image) in zip(
                range(stop - 1, begin - 1, -1), reversed(batch), strict=True
            ):
                if seen is not last:
                    last, spot = seen, backward.follow(image)
                alone = 0 if spot.seen else alone + 1
                found[frame] = spot
                step()
    finally:
        reader.close()
    spots = [found[frame] for frame in range(wanted.first, wanted.last)]
    return _bridged(
        [
            Spot(
                (s.x + 0.5 - width / 2) / height, (s.y + 0.5 - height / 2) / height,
                s.size, s.turn, s.seen,
            )
            for s in spots
        ]
    )  # fmt: skip


def luminance(picture: Picture) -> np.ndarray:
    """Luminosité d'une image, à l'endroit, en pixels carrés et à taille raisonnable."""
    image = picture.planes[0]
    factor = max(1, math.ceil(max(image.shape[:2]) / SIDE))
    if image.dtype == np.uint16:
        image = (image >> 2).astype(np.uint8)  # 10 bits
    if image.ndim == 3:
        rgba = image[::factor, ::factor].astype(np.float32)
        image = (rgba[..., :3] @ np.float32([0.2126, 0.7152, 0.0722])) * rgba[..., 3] / 255
    elif factor > 1:
        rows, columns = (n // factor for n in image.shape)
        image = image[: rows * factor, : columns * factor]
        image = image.reshape(rows, factor, columns, factor)
        image = image.sum(axis=(1, 3), dtype=np.uint32).astype(np.float32) / factor**2
    if abs(picture.pixel_aspect - 1) > 0.01:
        wide = max(16, round(image.shape[1] * picture.pixel_aspect))
        at = np.clip((np.arange(wide) + 0.5) / picture.pixel_aspect - 0.5, 0, image.shape[1] - 1.01)
        left, part = at.astype(int), (at % 1).astype(np.float32)
        image = image.astype(np.float32)
        image = image[:, left] * (1 - part) + image[:, left + 1] * part
    return np.rot90(image, picture.rotation // 90).copy()


def _bridged(spots: list[Spot]) -> list[Spot]:
    """Là où l'élément était caché, passe tout droit d'une vue à la suivante."""
    seen = [i for i, spot in enumerate(spots) if spot.seen]
    result = list(spots)
    for before, after in pairwise(seen):
        a, b = spots[before], spots[after]
        for i in range(before + 1, after):
            part = (i - before) / (after - before)
            values = (
                u + (v - u) * part
                for u, v in ((a.x, b.x), (a.y, b.y), (a.size, b.size), (a.turn, b.turn))
            )
            result[i] = Spot(*values, seen=False)
    return result


# --- Accrocher


@dataclass(frozen=True, slots=True)
class _Pose:
    """Passage de l'image d'un clip au cadre : miroirs, puis taille, rotation et déplacement."""

    center: complex
    unit: complex  # une hauteur d'image vers la droite
    flips: tuple[bool, bool]

    def point(self, x: float, y: float) -> complex:
        return self.center + self.unit * complex(
            -x if self.flips[0] else x, -y if self.flips[1] else y
        )

    @property
    def sense(self) -> int:
        """-1 quand un miroir inverse le sens des rotations."""
        return -1 if self.flips[0] != self.flips[1] else 1

    def inside(self, point: complex) -> tuple[float, float]:
        away = (point - self.center) / self.unit
        return (-away.real if self.flips[0] else away.real), (
            -away.imag if self.flips[1] else away.imag
        )


def _pose(project: Project, clip: Clip, frame: int) -> _Pose:
    from ..render.compositor import place  # charge OpenGL

    media, look = project.source(clip), clip.look_at(frame)
    spot = place((media.width or 16, media.height or 9), look, project.width, project.height)
    turn = math.radians(spot.rotation)
    unit = 2 * spot.half_size[1] * complex(math.cos(turn), math.sin(turn))
    return _Pose(complex(*spot.center), unit, (look.flip_h, look.flip_v))


def framed(
    project: Project, clip: Clip, frame: int, first: tuple[float, float], last: tuple[float, float]
) -> tuple[float, float, float, float]:
    """Centre et taille, dans l'image d'un clip, d'un rectangle du cadre donné par deux coins, en
    pixels du projet."""
    pose = _pose(project, clip, frame)
    a, b = complex(*first), complex(*last)
    corners = (a, complex(b.real, a.imag), b, complex(a.real, b.imag))
    x, y = zip(*(pose.inside(corner) for corner in corners), strict=True)
    media = project.source(clip)
    half = (media.width or 16) / (media.height or 9) / 2
    x, y = [min(half, max(-half, n)) for n in x], [min(0.5, max(-0.5, n)) for n in y]
    return (min(x) + max(x)) / 2, (min(y) + max(y)) / 2, max(x) - min(x), max(y) - min(y)


def span(project: Project, clip: Clip, followers: Iterable[Clip]) -> tuple[int, int]:
    """Images à suivre : celles où l'on voit `clip` et au moins un de ceux qui le suivent."""
    followers = list(followers)
    first = max(clip.start, min(f.start for f in followers))
    return first, min(clip.end, max(f.end for f in followers))


def around(project: Project, clip: Clip, zone: int, frame: int) -> Request:
    """Demande de suivre ce qu'entoure une zone d'un clip, tout au long de ce clip."""
    shape, media = clip.look_at(frame).zone(zone), project.source(clip)
    ratio = (media.width or 16) / (media.height or 9)
    if shape.shape not in ("ellipse", "rectangle"):
        raise ProjectError("Cette zone n'entoure rien : donner l'élément à suivre")
    return Request(
        clip.id, frame, shape.x * ratio, shape.y, shape.width * ratio, shape.height,
        clip.start, clip.end,
    )  # fmt: skip


def attached(
    project: Project,
    follower: Clip,
    zone: int,
    wanted: Request,
    path: list[Spot],
    size: bool = True,
    turn: bool = True,
) -> list[list]:
    """Images clés à donner à `follower`, ou à une de ses zones, pour la commande `follow`.

    Il garde la place qu'il a par rapport à l'élément à l'instant `wanted.frame`. Sans `size` ou
    `turn`, il garde sa taille ou son inclinaison."""
    clip = project.get_clip(wanted.clip)
    base = path[wanted.frame - wanted.first]
    look = follower.look_at(wanted.frame)
    frames = range(max(wanted.first, follower.start), min(wanted.last, follower.end))
    if not frames:
        raise ProjectError("Ce clip n'est pas à l'image en même temps que l'élément suivi")
    if zone:
        media, shape = project.source(clip), look.zone(zone)
        ratio = (media.width or 16) / (media.height or 9)
        start = complex(shape.x * ratio, shape.y)
        origin, sense = complex(base.x, base.y), 1
        unit = 1.0
    else:
        start = complex(project.width * (0.5 + look.x), project.height * (0.5 + look.y))
        pose = _pose(project, clip, wanted.frame)
        origin, sense, unit = pose.point(base.x, base.y), pose.sense, abs(pose.unit)
        lean = math.atan2(pose.unit.imag, pose.unit.real)
    rows, before = [], 0.0
    for frame in frames:
        spot = path[frame - wanted.first]
        here, grown, turned = complex(spot.x, spot.y), spot.size, sense * spot.turn
        if not zone:
            pose = _pose(project, clip, frame)
            here, grown = pose.point(spot.x, spot.y), grown * abs(pose.unit) / unit
            turned += math.atan2(pose.unit.imag, pose.unit.real) - lean
        turned = before + (turned - before + math.pi) % (2 * math.pi) - math.pi  # sans saut
        before = turned
        grown, angle = grown if size else 1.0, turned if turn else 0.0
        put = here + (start - origin) * grown * complex(math.cos(angle), math.sin(angle))
        rows.append((put.real, put.imag, grown, angle))
    table = np.array(rows)
    height = 1.0 if zone else project.height
    kept = simplified(table / (height * _SLACK[0], height * _SLACK[0], _SLACK[1], _SLACK[2]))
    if zone:
        values = {"x": table[:, 0] / ratio, "y": table[:, 1]}
        if size:
            values |= {n: getattr(shape, n) * table[:, 2] for n in ("width", "height")}
        turned = shape.rotation
    else:
        values = {"x": table[:, 0] / project.width - 0.5, "y": table[:, 1] / project.height - 0.5}
        if size:
            values["scale"] = look.scale * table[:, 2]
        turned = look.rotation
    if turn:
        values["rotation"] = turned + np.degrees(table[:, 3])
    result, first = [], frames[0] - follower.start
    for name, column in values.items():
        name = in_zone(zone, name)
        column = np.clip(column, *limits(name))
        result.append([follower.id, name, [[first + int(i), float(column[i])] for i in kept]])
    return result


def simplified(table: np.ndarray) -> list[int]:
    """Lignes à garder pour que la droite d'une ligne gardée à la suivante passe à moins de 1 de
    toutes les autres."""
    kept, waiting = {0, len(table) - 1}, [(0, len(table) - 1)]
    while waiting:
        first, last = waiting.pop()
        if last - first < 2:
            continue
        part = (np.arange(first, last + 1) - first)[:, None] / (last - first)
        gap = np.abs(table[first : last + 1] - table[first] - part * (table[last] - table[first]))
        worst = gap.max(axis=1)
        middle = first + int(worst.argmax())
        if worst.max() > 1:
            kept.add(middle)
            waiting += [(first, middle), (middle, last)]
    return sorted(kept)


# --- Dans un autre processus


def job(project: dict, wanted: Request) -> dict:
    return {"project": project, "wanted": asdict(wanted)}


def run_task(path: str) -> int:
    """Suit ce que décrit un fichier, et écrit un message JSON par ligne."""

    def send(**message) -> None:
        sys.stdout.write(json.dumps(message) + "\n")
        sys.stdout.flush()

    told = -1

    def progress(part: float) -> None:
        nonlocal told
        if int(100 * part) != told:
            told = int(100 * part)
            send(percent=told)

    try:
        with open(path, encoding="utf-8") as file:
            task = json.load(file)
        spots = trace(from_dict(task["project"]), Request(**task["wanted"]), progress)
    except (ProjectError, OSError) as error:
        send(error=str(error))
        return 1
    send(path=[[s.x, s.y, s.size, s.turn, s.seen] for s in spots])
    return 0
