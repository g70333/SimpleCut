"""Titres en relief : le contour des lettres, épaissi et biseauté."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QPainterPath, QPainterPathStroker

from ..core.model import Title
from . import fonts
from .solid import Material, Mesh, Skin, Volume, vertices
from .title import REFERENCE, draw_title, layout_of, title_size

_DRAWN = 200  # taille des lettres dont on suit le contour, en pixels
_SMOOTH = np.cos(np.radians(38))  # un angle plus fermé reste une arête
_WIDEST_BEVEL = 0.12  # en part de la taille des lettres
_AHEAD = 0.012  # avance des lettres sur leur contour

Rings = tuple[np.ndarray, ...]  # le bord d'une forme, puis ses trous
Shape = tuple[np.ndarray, Rings]  # où elle est, et ses contours autour de ce point


@lru_cache(maxsize=32)
def solid_title(title: Title, height: int) -> Volume:
    """Le titre en relief, en pixels du projet."""
    unit = _DRAWN / title.size
    layout = layout_of(title, unit)
    to_project = height / REFERENCE / unit
    middle = np.array([layout.width, layout.height]) / 2
    half = title.depth * _DRAWN / 2
    shapes = _shapes(layout.path())
    side = title.side_color or title.color
    meshes = _raised(shapes, half, title.bevel, title.color, side, title.metal)
    if title.outline:
        around = _around(shapes, 2 * title.outline * unit)
        thin, color = max(half - _AHEAD * _DRAWN, half * 0.5), title.outline_color
        meshes += _raised(around, thin, title.bevel, color, color, title.metal)
    for mesh in meshes:
        mesh.vertices[:, :2] -= middle
        mesh.vertices[:, :3] *= to_project
    if title.box or title.shadow:
        meshes.insert(0, _ground(title, height, half * to_project))
    size = title_size(title, height)
    return Volume(tuple(meshes), size, 1.0, (size[0] / 2, size[1] / 2, half * to_project))


def _raised(shapes: list[Shape], half, bevel, color, side, metal) -> list[Mesh]:
    front, sides = [], []
    for spot, rings in shapes:
        for made, into in zip(_solid(rings, half, bevel * _WIDEST_BEVEL * _DRAWN),
                              (front, sides), strict=True):  # fmt: skip
            points, order = made
            points = points.copy()
            points[:, :2] += spot
            into.append((points, order))
    meshes = []
    for parts, tint in ((front, color), (sides, side)):
        if not parts:
            continue
        starts = np.cumsum([0] + [len(points) for points, _order in parts])
        order = np.concatenate([o + s for (_p, o), s in zip(parts, starts, strict=False)])
        # Mat, il garde exactement sa couleur vu de face.
        material = Material((*_linear(tint), 1.0), metal, 0.9 - 0.7 * metal, gloss=metal)
        points = np.concatenate([p for p, _order in parts])
        meshes.append(Mesh(points, order.astype(np.uint32), material))
    return meshes


def _linear(color: str) -> tuple[float, ...]:
    return tuple((int(color[i : i + 2], 16) / 255) ** 2.4 for i in (1, 3, 5))


def _ground(title: Title, height: int, back: float) -> Mesh:
    """Le fond et l'ombre, posés derrière les lettres."""
    picture = draw_title(title, height, 2.0, letters=False)
    w, h = (n / 2 for n in title_size(title, height))
    corners = np.array([[-w, -h, back], [w, -h, back], [-w, h, back], [w, h, back]])
    data = vertices(corners, [0, 0, -1], np.array([[0, 0], [1, 0], [0, 1], [1, 1]]))
    skin = Skin(picture.planes[0], repeats=(False, False))
    order = np.array([[0, 1, 2], [1, 3, 2]], np.uint32)
    return Mesh(data, order, Material(skin=skin, see_through=True, gloss=0.0))


# --- Contours


def _shapes(path: QPainterPath) -> list[Shape]:
    """Formes séparées d'un dessin : où elles sont, et leurs contours autour de ce point.

    La même lettre donne deux fois les mêmes contours, qui ne sont donc travaillés qu'une fois.
    """
    return [
        (spot + inner, rings)
        for spot, key in _groups([_array(p) for p in path.toSubpathPolygons()])
        for inner, rings in _cleaned(key)
    ]


def _around(shapes: list[Shape], width: float) -> list[Shape]:
    """Contour d'épaisseur `width` de ces formes. Son bord intérieur est caché dans les lettres."""
    return [
        (spot + inner, thick)
        for spot, rings in shapes
        for inner, thick in _outlined(tuple(r.tobytes() for r in rings), width)
    ]


def _array(polygon) -> np.ndarray:
    return np.array([(p.x(), p.y()) for p in polygon]).reshape(-1, 2)


def _drawing(key: tuple[bytes, ...]) -> QPainterPath:
    path = QPainterPath()
    path.setFillRule(Qt.FillRule.WindingFill)  # les polices superposent parfois des morceaux
    for ring in key:
        path.addPolygon([QPointF(*p) for p in np.frombuffer(ring).reshape(-1, 2).tolist()])
        path.closeSubpath()
    return path


def _groups(rings: list[np.ndarray]) -> list[tuple[np.ndarray, tuple[bytes, ...]]]:
    """Réunit les contours qui se touchent peut-être : en pratique, ceux d'une lettre."""
    groups: list[tuple[np.ndarray, np.ndarray, list[np.ndarray]]] = []
    for ring in rings:
        if len(ring) < 3:
            continue
        low, high, held = ring.min(axis=0), ring.max(axis=0), [ring]
        apart = []
        for group in groups:
            if (group[0] <= high).all() and (low <= group[1]).all():
                low, high = np.minimum(low, group[0]), np.maximum(high, group[1])
                held = group[2] + held
            else:
                apart.append(group)
        groups = [*apart, (low, high, held)]
    return [(low, tuple(np.round(r - low, 2).tobytes() for r in held)) for low, _h, held in groups]


@lru_cache(maxsize=1024)
def _cleaned(key: tuple[bytes, ...]) -> list[Shape]:
    return _sorted_out(_drawing(key))


@lru_cache(maxsize=1024)
def _outlined(key: tuple[bytes, ...], width: float) -> list[Shape]:
    stroker = QPainterPathStroker()
    stroker.setWidth(width)
    stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    return _sorted_out(stroker.createStroke(_drawing(key)))


def _sorted_out(path: QPainterPath) -> list[Shape]:
    """Sépare les formes d'un dessin, chacune avec ses trous."""
    rings = []
    for polygon in path.simplified().toSubpathPolygons():
        ring = _array(polygon)
        if len(ring) > 1:
            ring = _simpler(ring[np.abs(ring - np.roll(ring, -1, axis=0)).max(axis=1) > 0.05])
        if len(ring) > 2 and abs(_area(ring)) > 0.5:
            rings.append(ring)
    rings.sort(key=lambda r: -abs(_area(r)))
    outer: list[tuple[np.ndarray, list[np.ndarray]]] = []
    for index, ring in enumerate(rings):
        within = _middle(ring)
        around = [other for other in rings[:index] if _inside(within, other)]
        if len(around) % 2 == 0:
            outer.append((ring, []))
        else:  # un trou, dans la plus petite forme pleine qui l'entoure
            next(o for o in reversed(outer) if any(o[0] is a for a in around))[1].append(ring)
    result = []
    for ring, holes in outer:
        spot = ring.min(axis=0)
        # Le bord tourne dans un sens, les trous dans l'autre : la matière est du même côté.
        found = [ring if _area(ring) > 0 else ring[::-1]]
        found += [hole if _area(hole) < 0 else hole[::-1] for hole in holes]
        result.append((spot, tuple(np.round(r - spot, 2) for r in _parted(found))))
    return result


def _simpler(ring: np.ndarray) -> np.ndarray:
    """Retire les points qui ne changent rien au contour : une courbe en a beaucoup trop."""
    for _turn in range(5):
        if len(ring) < 8:
            break
        before, after = np.roll(ring, 1, axis=0), np.roll(ring, -1, axis=0)
        chord = after - before
        length = np.linalg.norm(chord, axis=1)
        away = np.abs(_cross(before.T, after.T, ring.T)) / np.maximum(length, 1e-9)
        useless = (away < 0.07) & (length < 40)
        useless[1::2] = useless[-1] = False  # jamais deux voisins à la fois
        if not useless.any():
            ring = np.roll(ring, 1, axis=0)
            continue
        ring = np.roll(ring[~useless], 1, axis=0)
    return ring


def _parted(rings: list[np.ndarray]) -> list[np.ndarray]:
    """Écarte à peine les coins qui se touchent, comme ceux de deux carrés en diagonale."""
    points = np.concatenate(rings)
    _spots, which, count = np.unique(
        np.round(points, 2), axis=0, return_inverse=True, return_counts=True
    )
    if count.max() == 1:
        return rings
    touching = np.split(count[which.ravel()] > 1, np.cumsum([len(r) for r in rings])[:-1])
    return [r - 0.05 * _edges(r)[2] * t[:, None] for r, t in zip(rings, touching, strict=True)]


def _area(ring: np.ndarray) -> float:
    x, y = ring.T
    return float(x @ np.roll(y, -1) - np.roll(x, -1) @ y) / 2


def _middle(ring: np.ndarray) -> np.ndarray:
    """Un point à peine à l'intérieur : un sommet peut toucher une autre forme."""
    along = np.roll(ring, -1, axis=0) - ring
    longest = int((along**2).sum(axis=1).argmax())
    x, y = along[longest] / np.linalg.norm(along[longest])
    inward = np.array([-y, x]) * np.sign(_area(ring))
    return ring[longest] + along[longest] / 2 + 0.1 * inward


def _inside(point: np.ndarray, ring: np.ndarray) -> bool:
    a, b = ring, np.roll(ring, -1, axis=0)
    crossed = (a[:, 1] > point[1]) != (b[:, 1] > point[1])
    a, b = a[crossed], b[crossed]
    x = a[:, 0] + (point[1] - a[:, 1]) / (b[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0])
    return bool(np.count_nonzero(x > point[0]) % 2)


# --- Volumes


def _solid(rings: Rings, half: float, bevel: float):
    key = tuple(ring.tobytes() for ring in rings)
    return _made(key, round(half, 3), round(bevel, 3))


@lru_cache(maxsize=1024)
def _made(key: tuple[bytes, ...], half: float, bevel: float):
    """Une forme épaissie : ses faces et ses biseaux, puis ses côtés. Chacun donne ses sommets et
    ses triangles."""
    rings = [np.frombuffer(ring).reshape(-1, 2) for ring in key]
    around = sum(np.linalg.norm(r - np.roll(r, -1, axis=0), axis=1).sum() for r in rings)
    area = sum(_area(r) for r in rings)
    # Un trait de largeur l a un contour de 2 L et une aire de l L : ses biseaux y tiennent.
    bevel = min(bevel, half * 0.9, 0.7 * area / around)
    order = _triangulated(key)
    faces, sides, count = [], [], [0, 0]

    def add(kind: int, into: list, points, z, normal, triangles) -> None:
        place = np.column_stack([points, np.broadcast_to(z, len(points))])
        into.append((vertices(place, normal), triangles + count[kind]))
        count[kind] += len(points)

    edges = [_edges(ring) for ring in rings]
    pulled = np.concatenate([r - bevel * e[2] for r, e in zip(rings, edges, strict=True)])
    for way in (-1, 1):
        add(0, faces, pulled, way * half, [0, 0, way], order)
    for ring, (before, after, miter) in zip(rings, edges, strict=True):
        near = ring - bevel * miter
        following = np.roll(np.arange(len(ring)), -1)
        # Une bande par arête : son début a la normale d'après le sommet, sa fin celle d'avant.
        normal = np.concatenate([after, before[following]])
        for low, z_low, high, z_high, tilt, kind, into in (
            (near, -half, ring, bevel - half, -1, 0, faces),
            (ring, bevel - half, ring, half - bevel, 0, 1, sides),
            (ring, half - bevel, near, half, 1, 0, faces),
        ):
            if tilt and not bevel:
                continue
            n = len(ring)
            points = np.concatenate([low, low[following], high, high[following]])
            z = np.repeat([z_low, z_high], 2 * n)
            leaning = np.column_stack([normal, np.full(2 * n, float(tilt))])
            leaning /= np.linalg.norm(leaning, axis=1, keepdims=True)
            i = np.arange(n)
            one, two = [i, i + n, i + 2 * n], [i + n, i + 3 * n, i + 2 * n]
            strip = np.concatenate([np.column_stack(one), np.column_stack(two)])
            add(kind, into, points, z, np.tile(leaning, (2, 1)), strip)
    return tuple(
        (np.concatenate([p for p, _o in parts]), np.concatenate([o for _p, o in parts]))
        for parts in (faces, sides)
    )


def _edges(ring: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pour chaque sommet : normale de la face d'avant, de celle d'après, et de quoi l'écarter."""
    along = np.roll(ring, -1, axis=0) - ring
    along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
    after = np.column_stack([along[:, 1], -along[:, 0]])
    before = np.roll(after, 1, axis=0)
    close = (before * after).sum(axis=1, keepdims=True)
    miter = (before + after) / np.maximum(1 + close, 0.35)
    mean = before + after
    mean /= np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-9)
    round_ = close > _SMOOTH
    return np.where(round_, mean, before), np.where(round_, mean, after), miter


# --- Découpe en triangles


@lru_cache(maxsize=1024)
def _triangulated(key: tuple[bytes, ...]) -> np.ndarray:
    """Triangles d'une forme trouée : des oreilles, coupées l'une après l'autre."""
    rings = [np.frombuffer(ring).reshape(-1, 2) for ring in key]
    points = np.concatenate(rings)
    starts = np.cumsum([0] + [len(r) for r in rings])
    ring = list(range(starts[1]))
    holes = [list(range(a, b)) for a, b in zip(starts[1:-1], starts[2:], strict=True)]
    # Un pont relie chaque trou au bord, le plus à droite d'abord.
    for hole in sorted(holes, key=lambda h: -points[h, 0].max()):
        first = int(points[hole, 0].argmax())
        at = _bridge(points, ring, points[hole[first]])
        ring[at + 1 : at + 1] = [*hole[first:], *hole[: first + 1], ring[at]]
    return np.array(_ears(points, ring), np.uint32).reshape(-1, 3)


def _bridge(points: np.ndarray, ring: list[int], spot: np.ndarray) -> int:
    """Rang, sur le bord, d'un sommet que ce point voit."""
    a = points[ring]
    b = np.roll(a, -1, axis=0)
    y = spot[1]
    crossed = ((a[:, 1] <= y) & (b[:, 1] >= y) | (a[:, 1] >= y) & (b[:, 1] <= y)) & (
        a[:, 1] != b[:, 1]
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(crossed, a[:, 0] + (y - a[:, 1]) / (b[:, 1] - a[:, 1]) * (b - a)[:, 0], np.inf)
    x[x < spot[0]] = np.inf
    edge = int(x.argmin())
    if not np.isfinite(x[edge]):  # contour abîmé : le plus proche
        return int(((a - spot) ** 2).sum(axis=1).argmin())
    end = (edge + 1) % len(ring)
    chosen = edge if a[edge, 0] > a[end, 0] else end
    hit = np.array([x[edge], y])
    # Un sommet dans ce triangle cacherait l'autre : on prend celui le plus en face.
    within = _within(a, spot, hit, a[chosen]) & (a[:, 0] >= spot[0])
    within[chosen] = True
    away = a - spot
    flat = np.where(within, np.abs(away[:, 1]) / np.maximum(away[:, 0], 1e-9), np.inf)
    best = np.flatnonzero(flat <= flat.min() + 1e-9)
    same = best[(away[best] ** 2).sum(axis=1).argsort(kind="stable")]
    # Un sommet déjà relié est là deux fois : il faut le côté tourné vers le trou.
    for at in same:
        if _sees(points, ring, int(at), spot):
            return int(at)
    return int(same[0])


def _sees(points: np.ndarray, ring: list[int], at: int, spot: np.ndarray) -> bool:
    before, here, after = (points[ring[(at + i) % len(ring)]] for i in (-1, 0, 1))
    left, right = _cross(before, here, spot) > 0, _cross(here, after, spot) > 0
    return (left and right) if _cross(before, here, after) > 0 else (left or right)


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _within(p: np.ndarray, a, b, c) -> np.ndarray:
    """Points dans un triangle, bords compris, sauf ceux qui en sont les sommets."""
    p = p.T
    one, two, three = _cross(a, b, p), _cross(b, c, p), _cross(c, a, p)
    inside = (one >= 0) & (two >= 0) & (three >= 0) | (one <= 0) & (two <= 0) & (three <= 0)
    for corner in (a, b, c):
        inside &= (p[0] != corner[0]) | (p[1] != corner[1])
    return inside


def _ears(points: np.ndarray, ring: list[int]) -> list[tuple[int, int, int]]:
    found, at, tried = [], 0, 0
    spots = [tuple(p) for p in points.tolist()]

    def bend(i: int) -> float:
        n = len(ring)
        return _cross(spots[ring[i - 1]], spots[ring[i % n]], spots[ring[(i + 1) % n]])

    bends = [bend(i) for i in range(len(ring))]
    while len(ring) > 3:
        n, at = len(ring), at % len(ring)
        a, b, c = ring[at - 1], ring[at], ring[(at + 1) % n]
        ear = bends[at] >= 0
        if ear and bends[at] > 0 and tried < 2 * n:
            hollow = [ring[i] for i in range(n) if bends[i] <= 0]
            ear = not (hollow and _within(points[hollow], spots[a], spots[b], spots[c]).any())
        if not ear and tried < 3 * n:
            at, tried = at + 1, tried + 1
            continue
        if bends[at]:
            found.append((a, b, c))
        del ring[at], bends[at]
        n, tried = n - 1, 0
        for i in ((at - 1) % n, at % n):
            bends[i] = bend(i)
        at += 1  # en alterner un sur deux évite les triangles en éventail
    return [*found, tuple(ring)]


fonts.watchers.append(solid_title.cache_clear)
