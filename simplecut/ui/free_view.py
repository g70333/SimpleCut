"""Vue libre d'une scène : tourner autour, déplacer les éléments, voir le trajet de la caméra."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF

from ..core.model import VIDEO, Clip, Look, Project, limits
from ..render import space

if TYPE_CHECKING:
    from .preview import Preview

_TURN = 0.3  # degrés par pixel
_REACH = 14
_LENS = 40.0
_SAMPLES = 80  # points du trajet de la caméra
_FLOOR = 0.5  # hauteur du sol, au bas du cadre


class FreeView:
    """Regarde un point, à une certaine distance. L'unité est la hauteur du cadre."""

    def __init__(self, project: Project):
        self.turn_x, self.turn_y = 20.0, 38.0
        self.fit(project)

    def fit(self, project: Project) -> None:
        """Recule jusqu'à voir toute la scène, sous le même angle."""
        ratio, videos = project.width / project.height, {t.id for t in project.tracks_of(VIDEO)}
        spots = [np.zeros(3)]
        for clip in project.clips:
            if clip.look.placed and clip.track_id not in videos:
                for frame in {clip.start, clip.end - 1}:
                    spots.append(np.array(project.place_of(clip, frame)) * [ratio, 1, 1])
            elif clip.track_id in videos and (clip.rig or clip.look.space):
                for frame in {clip.start, clip.end - 1}:
                    look = clip.look_at(frame)
                    if clip.rig == "camera":
                        spots.append(space.eye((ratio, 1), look))
                    spots.append(space.where(look, (ratio, 1)))
        low, high = np.min(spots, axis=0), np.max(spots, axis=0)
        self.target = (low + high) / 2
        self.away = 1.6 + 0.95 * float(np.linalg.norm(high - low))
        self.ratio = ratio

    def _way(self) -> np.ndarray:
        return space.turned(Look(turn_x=self.turn_x, turn_y=self.turn_y))

    def look(self) -> Look:
        """La vue, sous la forme d'une caméra."""
        ahead = self._way()[:, 2]
        x, y, z = self.target - ahead * (self.away - space.distance(_LENS))
        angles = {"turn_x": self.turn_x, "turn_y": self.turn_y}
        return Look(x=float(x) / self.ratio, y=float(y), z=float(z), lens=_LENS, **angles)

    def turn(self, across: float, down: float) -> None:
        self.turn_y = (self.turn_y + _TURN * across + 180) % 360 - 180
        self.turn_x = min(89.0, max(-89.0, self.turn_x + _TURN * down))

    def slide(self, across: float, down: float) -> None:
        """Déplace la vue, en hauteurs d'image."""
        size = self.away / space.distance(_LENS)
        way = self._way()
        self.target = self.target - (way[:, 0] * across + way[:, 1] * down) * size

    def zoom(self, notches: float) -> None:
        self.away = min(300.0, max(0.05, self.away * 0.88**notches))

    def rig_at(self, preview: Preview, position: QPointF) -> int | None:
        """Caméra, lumière ou son dessiné à cet endroit."""
        view = _Projection(preview)
        for clip in _rigs(preview.project, preview.frame):
            spot = view.point(_anchor(clip, preview))
            if spot is not None and (spot - position).manhattanLength() < _REACH:
                return clip.id
        return None


def _rigs(project: Project, frame: int) -> list[Clip]:
    camera, lights = project.rigs_at(frame)
    return [*([camera] if camera else []), *lights, *project.sources_at(frame)]


def _anchor(clip: Clip, preview: Preview) -> np.ndarray:
    """Le point par lequel un élément se prend : son centre, ou l'œil d'une caméra."""
    size = preview.project.width, preview.project.height
    if clip.look.placed:
        return _heard_from(clip, preview.project, preview.frame)
    look = clip.look_at(preview.frame)
    return space.eye(size, look) if clip.rig == "camera" else space.where(look, size)


def _heard_from(clip: Clip, project: Project, frame) -> np.ndarray:
    """Place d'un son, en pixels du projet."""
    return np.array(project.place_of(clip, frame)) * [project.width, project.height, project.height]


class _Projection:
    """De l'espace, en pixels du projet, à l'écran."""

    def __init__(self, preview: Preview):
        project = preview.project
        self.size, self.area = (project.width, project.height), preview.picture_area()
        self.look = preview.free.look()
        self._matrix = space.view(self.size, self.look)

    def _seen(self, spot: np.ndarray) -> np.ndarray:
        return self._matrix @ np.append(spot, 1.0)

    def _screen(self, seen: np.ndarray) -> QPointF:
        x, y = (seen[:2] / seen[3] + 1) / 2
        area = self.area
        return QPointF(area.left() + x * area.width(), area.top() + y * area.height())

    def point(self, spot: np.ndarray) -> QPointF | None:
        seen = self._seen(spot)
        return self._screen(seen) if seen[3] > space.NEAR else None

    def line(self, start: np.ndarray, end: np.ndarray) -> tuple[QPointF, QPointF] | None:
        """Le segment, sans ce qui passe derrière la vue."""
        a, b, near = self._seen(start), self._seen(end), 0.02
        if a[3] < near and b[3] < near:
            return None
        if a[3] < near:
            a = b + (a - b) * (b[3] - near) / (b[3] - a[3])
        elif b[3] < near:
            b = a + (b - a) * (a[3] - near) / (a[3] - b[3])
        return self._screen(a), self._screen(b)

    def ray(self, position: QPointF) -> tuple[np.ndarray, np.ndarray]:
        """L'œil, et la direction de ce point de l'écran."""
        width, height = self.size
        x = (position.x() - self.area.left()) / self.area.width() - 0.5
        y = (position.y() - self.area.top()) / self.area.height() - 0.5
        way = np.array([x * width, y * height, height * space.distance(self.look.lens)])
        return space.eye(self.size, self.look), space.turned(self.look) @ way


class Hand:
    """Un geste : déplacer l'élément tenu, sinon tourner autour de la scène, ou glisser la vue."""

    def __init__(self, preview: Preview, event, clip: Clip | None):
        left = event.button() == Qt.MouseButton.LeftButton
        slides = not left or event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        self.clip = None if slides else clip
        self.values: dict[str, float] = {}
        self.moved, self._slides, self._preview = False, bool(slides), preview
        self._origin = self._last = event.position()
        if self.clip:
            self._look = clip.look_at(preview.frame)
            self._view, self._spot = _Projection(preview), _anchor(clip, preview)
            # L'élément glisse sur le plan le plus en face de la vue : de côté, il change de
            # profondeur, d'en haut, il reste à la même hauteur.
            self._axis = int(np.argmax(np.abs(space.turned(self._view.look)[:, 2])))
            self._start = self._hit(self._origin)

    def _hit(self, position: QPointF) -> np.ndarray | None:
        eye, way = self._view.ray(position)
        if abs(way[self._axis]) < 1e-6:
            return None
        along = (self._spot - eye)[self._axis] / way[self._axis]
        return eye + along * way if along > 0 else None

    def move(self, event) -> None:
        position, view = event.position(), self._preview.free
        if not self.moved and (position - self._origin).manhattanLength() < 3:
            return
        self.moved = True
        if self.clip:
            here = self._hit(position)
            if here is not None and self._start is not None:
                self._drag(here - self._start)
            return
        across, down = (position - self._last).toTuple()
        self._last = position
        if self._slides:
            height = self._preview.picture_area().height()
            view.slide(across / height, down / height)
        else:
            view.turn(across, down)
        self._preview.refresh()

    def _drag(self, step: np.ndarray) -> None:
        width, height = self._view.size
        for axis, (name, unit) in enumerate((("x", width), ("y", height), ("z", height))):
            if axis != self._axis:
                low, high = limits(name)
                value = getattr(self._look, name) + step[axis] / unit
                self.values[name] = min(high, max(low, round(float(value), 5)))


def paint_space(
    painter: QPainter,
    preview: Preview,
    chosen: set[int],
    corners: Callable[[Clip], list[QPointF]],
) -> None:
    """Le sol, le contour des couches, la caméra avec son trajet, les lumières et les
    sons."""
    view, project, frame = _Projection(preview), preview.project, preview.frame
    inset = preview.inset()
    painter.save()
    seen, hidden = QPainterPath(), QPainterPath()
    seen.addRect(view.area)
    hidden.addRect(inset)
    painter.setClipPath(seen - hidden)
    _paint_floor(painter, view, project)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(QColor(255, 255, 255, 70), 1))
    slots = []
    for clip_id, _picture in preview.layers:
        clip = project.find_clip(clip_id)
        if clip and clip.look.space and (spots := corners(clip)):
            painter.drawPolygon(QPolygonF(spots))
            if clip.rig == "slot":
                slots.append(spots)
    for spots in slots:
        _name(painter, (spots[0] + spots[1]) / 2 - QPointF(0, 8), "Emplacement vidéo")
    for clip in _rigs(project, frame):
        strong = clip.id in chosen
        color = QColor(255, 255, 255, 255 if strong else 170)
        if clip.rig == "camera":
            _paint_path(painter, view, clip, lambda at, c=clip: space.eye(view.size, c.look_at(at)))
            _paint_camera(painter, view, clip.look_at(frame), color, preview.free.away)
        elif clip.look.placed:
            _paint_path(painter, view, clip, lambda at, c=clip: _heard_from(c, project, at))
            if (spot := view.point(_anchor(clip, preview))) is not None:
                _paint_sound(painter, spot, color)
                _name(painter, spot + QPointF(0, 26), _short(project.source(clip).name))
        elif (spot := view.point(_anchor(clip, preview))) is not None:
            painter.setPen(QPen(color, 2))
            painter.setBrush(QColor(clip.look.light_color))
            painter.drawEllipse(spot, 7, 7)
            _name(painter, spot + QPointF(0, 24), "Lumière")
    painter.restore()
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(QColor(255, 255, 255, 150), 1))
    painter.drawRect(inset)
    _name(painter, QPointF(inset.center().x(), inset.bottom() + 16), "Vue de la caméra")


def _name(painter: QPainter, spot: QPointF, text: str) -> None:
    box = QRectF(spot.x() - 100, spot.y() - 14, 200, 18)
    for shift, color in ((1, QColor(0, 0, 0, 190)), (0, QColor(255, 255, 255, 210))):
        painter.setPen(color)
        painter.drawText(box.translated(shift, shift), Qt.AlignmentFlag.AlignCenter, text)


def _paint_floor(painter: QPainter, view: _Projection, project: Project) -> None:
    height = view.size[1]
    depths = [c.look.z for c in project.clips if c.look.space]
    low, high = math.floor(min(depths, default=0)) - 2, math.ceil(max(depths, default=0)) + 1
    step = max(1, math.ceil((high - low) / 40))
    painter.setPen(QPen(QColor(255, 255, 255, 34), 1))
    lines = [((x, low), (x, high)) for x in range(-3, 4)]
    lines += [((-3, z), (3, z)) for z in range(low, high + 1, step)]
    for ends in lines:
        ends = [np.array([x, _FLOOR, z]) * height for x, z in ends]
        if line := view.line(*ends):
            painter.drawLine(*line)


def _short(name: str) -> str:
    return name if len(name) < 25 else name[:23] + "…"


def _paint_sound(painter: QPainter, spot: QPointF, color: QColor) -> None:
    """Un haut-parleur, sur un fond sombre pour se voir partout."""
    painter.setPen(QPen(color, 1.5))
    painter.setBrush(QColor(20, 20, 20, 210))
    painter.drawEllipse(spot, 12, 12)
    horn = [(-6, -2.5), (-3, -2.5), (1, -6), (1, 6), (-3, 2.5), (-6, 2.5)]
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(color)
    painter.drawPolygon(QPolygonF([spot + QPointF(x, y) for x, y in horn]))
    painter.setPen(QPen(color, 1.5))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    for size in (3, 6):
        box = QRectF(spot.x() + 1 - size, spot.y() - size, 2 * size, 2 * size)
        painter.drawArc(box, -50 * 16, 100 * 16)


def _paint_path(
    painter: QPainter, view: _Projection, clip: Clip, place: Callable[[float], np.ndarray]
) -> None:
    """Où passe une caméra ou un son animé, avec un point à chaque image clé."""
    names = ("x", "y", "z") if clip.look.placed else ("x", "y", "z", "turn_x", "turn_y", "rotation")
    keys = {k.at for a in clip.animations if a.name in names for k in a.keys}
    if len(keys) < 2:
        return

    def eye(at: float) -> np.ndarray:
        return place(clip.start + at)

    first, last = max(0, min(keys)), min(clip.length - 1, max(keys))
    painter.setPen(QPen(QColor(255, 255, 255, 170), 1.3, Qt.PenStyle.DashLine))
    spots = [eye(at) for at in np.linspace(first, last, _SAMPLES)]
    for ends in zip(spots, spots[1:], strict=False):
        if line := view.line(*ends):
            painter.drawLine(*line)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(255, 255, 255, 210))
    for at in keys:
        if first <= at <= last and (spot := view.point(eye(at))) is not None:
            painter.drawEllipse(spot, 3, 3)


def _paint_camera(
    painter: QPainter, view: _Projection, look: Look, color: QColor, away: float
) -> None:
    """L'œil, et le début de son champ, assez grand pour se voir de loin."""
    width, height = view.size
    eye = space.eye(view.size, look)
    turn = space.turned(look) @ space.spun(look.rotation)
    part = max(0.35, 0.06 * away) / space.distance(look.lens)
    frame = [
        eye + turn @ (part * np.array([x * width, y * height, height * space.distance(look.lens)]))
        for x, y in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))
    ]
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(color, 1.5))
    for i, corner in enumerate(frame):
        for ends in ((eye, corner), (corner, frame[(i + 1) % 4])):
            if line := view.line(*ends):
                painter.drawLine(*line)
    if (spot := view.point(eye)) is not None:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawRoundedRect(QRectF(spot.x() - 9, spot.y() - 6, 18, 12), 3, 3)
        _name(painter, spot + QPointF(0, 24), "Caméra")
