"""Image tordue par une marionnette.

L'image est découpée en petits carreaux, là où elle n'est pas transparente. Les os emmènent les
carreaux qu'ils traversent, et les autres suivent en gardant leur forme autant que possible (méthode
« as rigid as possible » de Sorkine et Alexa, 2007). Le même calcul sert à l'aperçu et à l'export.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import moderngl
import numpy as np
from PIL import Image, ImageDraw

from ..core.model import Pin, Points
from ..core.puppet import home, pose, turned
from . import common

_CELLS = 56  # carreaux sur le grand côté
_ROUNDS = 8
_HOLD = 60.0  # force des os, face à celle qui garde la forme
_REST = 1e-5  # ce qu'aucun os ne tient reste en place
_MASK = 1024  # grand côté du contour d'un morceau
_FILLED = 256  # et de l'image rebouchée dessous
# Le torse garde sa largeur quand un bras se lève.
_FLANKS = ("Épaule gauche", "Hanche gauche"), ("Épaule droite", "Hanche droite")
_RING = 0.03  # autour d'un point seul, de quoi le faire tourner

# Remplace la fin de `_PLACE` : chaque sommet a sa place dans l'image, et celle où il est emmené.
BENT = """
in vec2 rest, bent;
out vec2 upright;
void main() {
    upright = rest;
    local = mix(rest, 1.0 - rest, flip);
    place = mix(bent, 1.0 - bent, flip);
    vec2 seen = rest;
"""

Grid = np.ndarray  # carreaux occupés : lignes, colonnes


@dataclass(eq=False)
class Puppet:
    """Ce que garde un calque entre deux images."""

    shape: tuple | None = None  # ce qui décide du maillage
    now: tuple | None = None  # et de la pose
    cells: Grid | None = None  # opacité de l'image, ou None si elle a changé
    meshes: list[Mesh] = field(default_factory=list)
    buffers: list = field(default_factory=list)  # sommets et ordre de tracé de chaque maillage
    masks: list[moderngl.Texture] = field(default_factory=list)  # tous les morceaux, puis chacun
    filled: moderngl.Texture | None = None

    def forget(self) -> None:
        """L'image a changé."""
        self.cells = None


class Mesh:
    """Un maillage au repos, prêt à prendre n'importe quelle pose."""

    def __init__(self, cells: Grid, aspect: float, pins: tuple[Pin, ...], bones: list[Pin]):
        rows, columns = cells.shape
        self._size = np.array([aspect / columns, 1 / rows])
        self._aspect = aspect
        spots, self._bones, self._along = _held(pins, bones, aspect, float(self._size.min()))
        cells = cells.copy()
        places = np.floor(spots / self._size).astype(int)
        places = np.clip(places, 0, (columns - 1, rows - 1))
        cells[places[:, 1], places[:, 0]] = True  # un os tient toujours l'image

        found = np.argwhere(cells)
        corner = found[:, 0] * (columns + 1) + found[:, 1]
        square = np.stack([corner, corner + 1, corner + columns + 1, corner + columns + 2], axis=1)
        used, square = np.unique(square, return_inverse=True)
        square = square.reshape(-1, 4)
        self.rest = np.stack([used % (columns + 1), used // (columns + 1)], axis=1) * self._size
        self.triangles = square[:, [0, 1, 2, 2, 1, 3]].astype("i4")

        count = len(used)
        pairs = np.concatenate([square[:, p] for p in ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3),
                                                       (1, 2))])  # fmt: skip
        pairs = np.unique(np.sort(pairs, axis=1), axis=0)
        self._from, self._to = pairs.T
        self._edges = self.rest[self._from] - self.rest[self._to]
        # Chaque point tenu s'exprime par les quatre coins de son carreau.
        index = np.full(cells.shape, -1)
        index[found[:, 0], found[:, 1]] = np.arange(len(found))
        held = square[index[places[:, 1], places[:, 0]]]
        u, v = (spots / self._size - places).T
        share = np.stack([(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v], axis=1)
        grip = np.zeros((len(spots), count))
        np.put_along_axis(grip, held, share, axis=1)
        system = _HOLD * grip.T @ grip
        system[np.arange(count), np.arange(count)] += _REST
        np.add.at(system, (self._from, self._from), 1.0)
        np.add.at(system, (self._to, self._to), 1.0)
        system[self._from, self._to] -= 1.0
        system[self._to, self._from] -= 1.0
        self._solved = np.linalg.inv(system)
        self._pull = self._solved @ (_HOLD * grip.T)

    def bend(self, pins: tuple[Pin, ...]) -> np.ndarray:
        """Place de chaque sommet pour cette pose, en hauteurs d'image."""
        now, known = pose(pins, self._aspect), {p.id: p for p in pins}
        goals, angles = np.empty((len(self._bones), 2)), np.empty(len(self._bones))
        for i, (number, along) in enumerate(zip(self._bones, self._along, strict=True)):
            if isinstance(number, tuple):  # un flanc, entre ses deux points
                ends = [np.array(now[end]) for end in number]
                x, y, angle = ends[0] + (ends[1] - ends[0]) * along[0]
                goals[i], angles[i] = (x, y), math.radians(angle)
                continue
            pin = known[number]
            x, y, angle = now[number]
            angles[i] = math.radians(angle)
            if pin.parent:
                left, top, _angle = now[pin.parent]
                goals[i] = left + (x - left) * along[0], top + (y - top) * along[0]
            else:
                way = turned((along[0], along[1]), angle)
                goals[i] = x + way[0], y + way[1]
        # D'abord les angles des os, étendus à toute l'image : un tour complet reste un tour.
        turns = self._pull @ angles
        count = len(self.rest)
        held = self._pull @ goals + self._solved @ (_REST * self.rest)
        for step in range(_ROUNDS):
            c, s = np.cos(turns), np.sin(turns)
            c = 0.5 * (c[self._from] + c[self._to])
            s = 0.5 * (s[self._from] + s[self._to])
            x, y = self._edges.T
            pulls = np.stack([c * x - s * y, s * x + c * y], axis=1)
            sums = _gather(self._from, pulls, count) - _gather(self._to, pulls, count)
            places = held + self._solved @ sums
            if step == _ROUNDS - 1:
                break
            ways = places[self._from] - places[self._to]
            cross = x * ways[:, 1] - y * ways[:, 0]
            dot = x * ways[:, 0] + y * ways[:, 1]
            both = np.stack([cross, dot], axis=1)
            both = _gather(self._from, both, count) + _gather(self._to, both, count)
            turns = np.arctan2(both[:, 0], both[:, 1])
        return places


def _gather(index: np.ndarray, values: np.ndarray, count: int) -> np.ndarray:
    return np.stack([np.bincount(index, column, count) for column in values.T], axis=1)


def _held(pins: tuple[Pin, ...], bones: list[Pin], aspect: float, step: float):
    """Points tenus : leur place au repos, l'os de chacun, et où ils sont le long de cet os."""
    known, spots, owners, along = {p.id: p for p in pins}, [], [], []
    linked = {p.parent for p in pins}
    for pin in bones:
        end = home(pin, aspect)
        if pin.parent:
            start = home(known[pin.parent], aspect)
            count = max(1, round(math.dist(start, end) / step))
            for part in np.linspace(0, 1, count + 1):
                spots.append([a + (b - a) * part for a, b in zip(start, end, strict=True)])
                owners.append(pin.id)
                along.append((float(part), 0.0))
        elif pin.id not in linked:
            for way in ((0.0, 0.0), (_RING, 0.0), (0.0, _RING), (-_RING, 0.0), (0.0, -_RING)):
                spots.append([end[0] + way[0], end[1] + way[1]])
                owners.append(pin.id)
                along.append(way)
    named = {pin.name: pin for pin in bones}
    for side in _FLANKS:
        if all(name in named for name in side):
            ends = [home(named[name], aspect) for name in side]
            count = max(1, round(math.dist(*ends) / step))
            for part in np.linspace(0, 1, count + 1)[1:-1]:
                spots.append([a + (b - a) * part for a, b in zip(*ends, strict=True)])
                owners.append((named[side[0]].id, named[side[1]].id))
                along.append((float(part), 0.0))
    return np.array(spots, float).reshape(-1, 2), owners, along


def inside(piece: Points, x: float, y: float) -> bool:
    found = False
    for (ax, ay), (bx, by) in zip(piece, (*piece[1:], piece[0]), strict=True):
        if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
            found = not found
    return found


def _drawn(pieces: tuple[Points, ...], size: tuple[int, int]) -> np.ndarray:
    """Ces contours, pleins, aux bords adoucis."""
    picture = Image.new("L", (size[0] * 2, size[1] * 2))
    for piece in pieces:
        spots = [(x * size[0] * 2, y * size[1] * 2) for x, y in piece]
        ImageDraw.Draw(picture).polygon(spots, fill=255)
    return np.asarray(picture.resize(size, Image.Resampling.BOX))


def refilled(picture: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    """`picture`, prémultipliée, où ce qui est `hidden` prend les couleurs d'à côté : on réduit
    l'image sans lui, puis on l'agrandit dans les trous."""
    weight = (hidden < 1).astype("f4")[..., None]
    levels = [(picture * weight, weight)]
    while max(levels[-1][0].shape[:2]) > 1:
        halves = []
        for values in levels[-1]:
            h, w, _depth = values.shape
            values = np.pad(values, ((0, h % 2), (0, w % 2), (0, 0)))
            halves.append(values[::2, ::2] + values[1::2, ::2] + values[::2, 1::2]
                          + values[1::2, 1::2])  # fmt: skip
        full = np.maximum(halves[1], 1e-6)
        kept = np.minimum(halves[1], 1.0)
        levels.append((halves[0] / full * kept, kept))
    color = levels[-1][0] / np.maximum(levels[-1][1], 1e-6)
    for values, part in reversed(levels[:-1]):
        h, w, _depth = values.shape
        wide = _doubled(_doubled(color, h, 0), w, 1)
        color = values + wide * (1 - part)
    return color


def _doubled(values: np.ndarray, size: int, axis: int) -> np.ndarray:
    """Agrandit deux fois, en passant doucement d'une valeur à la suivante."""
    at = np.clip((np.arange(size) + 0.5) / 2 - 0.5, 0, values.shape[axis] - 1)
    low = np.floor(at).astype(int)
    high = np.minimum(low + 1, values.shape[axis] - 1)
    part = (at - low).astype("f4").reshape([-1 if i == axis else 1 for i in range(3)])
    return np.take(values, low, axis) * (1 - part) + np.take(values, high, axis) * part


class Bender:
    """Prépare et dessine les images tordues. Un seul pour tout le montage."""

    def __init__(self, ctx: moderngl.Context, fragment: str, vertex: str, copy: common.Shader):
        self._ctx, self._copy = ctx, copy
        self.program = ctx.program(vertex_shader=vertex, fragment_shader=fragment)
        self.program["image"], self.program["part"], self.program["filled"] = 0, 1, 2
        self._small: moderngl.Framebuffer | None = None

    def _read(self, image: moderngl.Texture, size: tuple[int, int]) -> np.ndarray:
        """Petite version de cette image, qui a déjà ses réductions."""
        self._small = common.target(self._ctx, self._small, size, "f2")
        self._ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self._copy[0]["flip"] = False
        image.use(0)
        common.draw(self._copy, self._small)
        data = np.frombuffer(self._small.read(components=4, dtype="f2"), "f2")
        return data.reshape(size[1], size[0], 4).astype("f4")

    def prepare(
        self,
        puppet: Puppet,
        image: moderngl.Texture,
        pins: tuple[Pin, ...],
        pieces: tuple[Points, ...],
        size: tuple[float, float],
        still: bool,
    ) -> None:
        """`size` : celle de l'image à l'endroit. Une vidéo garde un maillage entier, sinon il
        changerait à chaque image."""
        aspect, longest = size[0] / size[1], max(size)
        columns, rows = (max(2, round(_CELLS * side / longest)) for side in size)
        fresh = puppet.cells is None
        if fresh:
            seen = self._read(image, (columns, rows))[..., 3] > 1e-3 if still else None
            if seen is None or not seen.any():
                seen = np.ones((rows, columns), bool)
            puppet.cells = seen
        homes = tuple((p.id, p.parent, p.name, p.home_x, p.home_y) for p in pins)
        shape = homes, pieces, aspect, puppet.cells.tobytes()
        if shape != puppet.shape:
            puppet.meshes = self._meshes(puppet.cells, aspect, pins, pieces)
            if puppet.shape is None or puppet.shape[1:3] != shape[1:3]:
                self._outline(puppet, pieces, size)
                fresh = True
            puppet.shape, puppet.now = shape, None
            self._release(puppet)
            for mesh in puppet.meshes:
                corners = self._ctx.buffer(reserve=len(mesh.rest) * 16)
                order = self._ctx.buffer(mesh.triangles.tobytes())
                array = self._ctx.vertex_array(
                    self.program, [(corners, "2f4 2f4", "rest", "bent")], order
                )
                puppet.buffers.append((corners, order, array))
        if pieces and fresh:
            self._fill(puppet, image, pieces, size)
        if pins != puppet.now:
            unit = np.array([aspect, 1.0])
            for mesh, (corners, _order, _array) in zip(puppet.meshes, puppet.buffers, strict=True):
                both = np.hstack([mesh.rest / unit, mesh.bend(pins) / unit])
                corners.write(both.astype("f4").tobytes())
            puppet.now = pins

    @staticmethod
    def _meshes(cells, aspect, pins, pieces) -> list[Mesh]:
        """Le corps, puis chaque morceau détaché, avec les os qui s'y terminent."""
        owner = {
            p.id: next((i for i, piece in enumerate(pieces) if inside(piece, p.home_x, p.home_y)),
                       -1)
            for p in pins
        }  # fmt: skip
        found = [Mesh(cells, aspect, pins, [p for p in pins if owner[p.id] < 0])]
        rows, columns = cells.shape
        for i, piece in enumerate(pieces):
            touched = _drawn((piece,), (columns * 4, rows * 4)).reshape(rows, 4, columns, 4)
            touched = touched.max(axis=(1, 3)) > 0
            bones = [p for p in pins if owner[p.id] == i]
            found.append(Mesh(touched & cells if (touched & cells).any() else touched, aspect,
                              pins, bones))  # fmt: skip
        return found

    def _outline(self, puppet: Puppet, pieces: tuple[Points, ...], size) -> None:
        for texture in puppet.masks:
            texture.release()
        puppet.masks = []
        if not pieces:
            return
        zoom = _MASK / max(size)
        shape = tuple(max(1, round(side * zoom)) for side in size)
        for group in (pieces, *((piece,) for piece in pieces)):
            texture = self._ctx.texture(shape, 1, _drawn(group, shape).tobytes(), alignment=1)
            texture.repeat_x = texture.repeat_y = False
            puppet.masks.append(texture)

    def _fill(self, puppet: Puppet, image: moderngl.Texture, pieces, size) -> None:
        zoom = _FILLED / max(size)
        shape = tuple(max(1, round(side * zoom)) for side in size)
        # Un peu plus large que le contour : le bord du morceau garde de sa couleur.
        hidden = _drawn(pieces, shape) > 0
        for axis in (0, 1):
            hidden = hidden | np.roll(hidden, 1, axis) | np.roll(hidden, -1, axis)
        done = refilled(self._read(image, shape), hidden.astype("f4")).astype("f2")
        if puppet.filled is None or puppet.filled.size != shape:
            if puppet.filled is not None:
                puppet.filled.release()
            puppet.filled = self._ctx.texture(shape, 4, dtype="f2", alignment=1)
            puppet.filled.repeat_x = puppet.filled.repeat_y = False
        puppet.filled.write(done.tobytes(), alignment=1)

    def draw(self, puppet: Puppet) -> None:
        """Le corps d'abord, puis les morceaux devant lui."""
        for i, (_corners, _order, array) in enumerate(puppet.buffers):
            self.program["kind"] = 0 if not puppet.masks else 1 if i == 0 else 2
            if puppet.masks:
                puppet.masks[i].use(1)
                puppet.filled.use(2)
            array.render(moderngl.TRIANGLES)

    @staticmethod
    def _release(puppet: Puppet) -> None:
        for corners, order, array in puppet.buffers:
            array.release()
            corners.release()
            order.release()
        puppet.buffers = []


def release(puppet: Puppet) -> None:
    Bender._release(puppet)
    for texture in (*puppet.masks, *([puppet.filled] if puppet.filled else [])):
        texture.release()
