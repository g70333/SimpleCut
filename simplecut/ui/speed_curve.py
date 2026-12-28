"""Courbe de vitesse d'un clip : de gauche à droite, sa source ; de bas en haut, la vitesse.

L'horizontale suit la source, pas la timeline : un ralenti reste posé sur le même geste quand la
durée du clip change.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from fractions import Fraction

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from ..core import pace
from ..core.model import SPEEDS, Clip
from . import theme

Points = list[tuple[float, float]]
PRESETS: dict[str, Points] = {
    "Ralenti au milieu": [(0, 1), (0.35, 1), (0.45, 0.25), (0.55, 0.25), (0.65, 1), (1, 1)],
    "Rapide, puis lent": [(0, 4), (0.45, 4), (0.55, 0.35), (1, 0.35)],
    "Lent, puis rapide": [(0, 0.35), (0.45, 0.35), (0.55, 4), (1, 4)],
    "Coup de frein au milieu": [(0, 3), (0.44, 3), (0.49, 0.2), (0.53, 0.2), (0.58, 3), (1, 3)],
    "De plus en plus vite": [(0, 0.4), (1, 3)],
    "De plus en plus lent": [(0, 3), (1, 0.4)],
}
_LOW, _HIGH = 0.1, 10.0  # vitesses en bas et en haut ; au-delà, le point reste au bord
_MARKS = 0.25, 0.5, 1, 2, 4
_REACH = 10
_ROOM = 0.004  # écart entre deux points voisins


def points_of(clip: Clip) -> Points:
    """Les points d'un clip. Une vitesse fixe en a deux, égaux."""
    ramp = clip.ramp or _straight(clip)
    return [(min(1.0, max(0.0, at)), speed) for at, speed in pace.along(ramp, clip.length)]


def _straight(clip: Clip) -> pace.Ramp:
    return pace.Pace(Fraction(0), clip.speed, False), pace.Pace(
        Fraction(clip.length), clip.speed_end, False
    )


def slowed(points: Points, at: float, reach: float, speed: float = 0.25) -> Points:
    """La même courbe, avec un ralenti autour de `at`. `reach` : part du clip de chaque côté."""
    low, high = max(0.0, at - reach), min(1.0, at + reach)
    kept = [p for p in points if not low < p[0] < high]
    edges = [(low, _between(points, low)), (high, _between(points, high))]
    kept += [edge for edge in edges if 0 < edge[0] < 1]
    return sorted(dict([*kept, (min(1.0, max(0.0, at)), speed)]).items())


def _between(points: Points, at: float) -> float:
    for (a, v), (b, w) in zip(points, points[1:], strict=False):
        if a <= at <= b and b > a:
            return v + (w - v) * (at - a) / (b - a)
    return points[-1][1]


class SpeedCurve(QWidget):
    changing = Signal(list)  # les points, pendant le geste
    changed = Signal(list)
    sought = Signal(int)  # image du clip, pour y mener la tête de lecture
    selected = Signal()

    def __init__(self):
        super().__init__()
        self.setFixedHeight(150)
        self.setMouseTracking(True)
        self.setAccessibleName("Courbe de vitesse")
        self.setToolTip(
            "Tirer un point règle la vitesse à cet instant. Un double-clic l'ajoute ou le retire"
        )
        self.points: Points = [(0.0, 1.0), (1.0, 1.0)]
        self.smooth = True
        self.head = -1.0  # part de la source sous la tête de lecture
        self._used, self._id = Fraction(1), 0
        self._clip: Clip | None = None
        self._held: int | None = None
        self._moved = False
        self.chosen = -1

    def show_clip(self, clip: Clip, smooth: bool) -> None:
        if self._held is not None:
            return
        points = points_of(clip)
        if clip.id != self._id or len(points) != len(self.points):
            self.chosen = -1
        self._clip, self._id, self.points, self.smooth = clip, clip.id, points, smooth
        self._used = clip.source_time(clip.end, Fraction(1)) - clip.source_in
        self.update()

    def show_head(self, frame: int) -> None:
        clip = self._clip
        if clip is None:
            return
        inside = clip.start <= frame <= clip.end
        done = clip.source_time(frame, Fraction(1)) - clip.source_in if inside else 0
        self.head = float(done / self._used) if inside else -1.0
        self.update()

    # --- Coordonnées

    def _area(self) -> QRectF:
        return QRectF(self.rect()).adjusted(40, 12, -12, -12)

    def _spot(self, at: float, speed: float) -> QPointF:
        area = self._area()
        speed = min(_HIGH, max(_LOW, speed))
        up = math.log(speed / _LOW) / math.log(_HIGH / _LOW)
        return QPointF(area.left() + area.width() * at, area.bottom() - area.height() * up)

    def _value(self, position: QPointF) -> tuple[float, float]:
        area = self._area()
        at = min(1.0, max(0.0, (position.x() - area.left()) / area.width()))
        up = min(1.0, max(0.0, (area.bottom() - position.y()) / area.height()))
        speed = _LOW * (_HIGH / _LOW) ** up
        if abs(math.log(speed)) < 0.06:  # la vitesse normale s'attrape facilement
            speed = 1.0
        return at, min(float(SPEEDS[1]), max(float(SPEEDS[0]), round(speed, 3)))

    def _hit(self, position: QPointF) -> int | None:
        near = [
            ((self._spot(*point) - position).manhattanLength(), i)
            for i, point in enumerate(self.points)
        ]
        distance, index = min(near)
        return index if distance < _REACH else None

    # --- Souris

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self._held, self._moved = self._hit(event.position()), False
        if self._held is None:
            self._seek(self._value(event.position())[0])
        else:
            self.chosen = self._held
            self.selected.emit()
        self.update()

    def _seek(self, at: float) -> None:
        clip = self._clip
        if clip is None:
            return
        wanted = clip.source_in + self._used * Fraction(at)
        frames = range(clip.start, clip.end)
        found = bisect_left(frames, wanted, key=lambda f: clip.source_time(f, Fraction(1)))
        self.sought.emit(min(clip.length - 1, found))

    def mouseMoveEvent(self, event) -> None:
        if self._held is None:
            over = self._hit(event.position()) is not None
            shape = Qt.CursorShape.PointingHandCursor if over else Qt.CursorShape.ArrowCursor
            self.setCursor(shape)
            return
        index, points = self._held, self.points
        at, speed = self._value(event.position())
        if index in (0, len(points) - 1):  # le début et la fin restent au bord
            at = points[index][0]
        else:
            at = min(points[index + 1][0] - _ROOM, max(points[index - 1][0] + _ROOM, at))
        if (at, speed) != points[index]:
            self._moved = True
            self.points = [*points[:index], (at, speed), *points[index + 1 :]]
            self.changing.emit(self.points)
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        held, self._held = self._held, None
        if held is not None and self._moved:
            self.changed.emit(self.points)
        self.update()

    def mouseDoubleClickEvent(self, event) -> None:
        index = self._hit(event.position())
        if index is None:
            self.add(self._value(event.position())[0], self._value(event.position())[1])
        else:
            self.remove(index)

    def add(self, at: float, speed: float | None = None) -> None:
        """Pose un point. Sans vitesse, sur la courbe, qui ne change presque pas."""
        if any(abs(at - place) < _ROOM for place, _speed in self.points):
            return
        if len(self.points) >= pace.MOST_PACES:
            return
        point = at, _between(self.points, at) if speed is None else speed
        points = sorted([*self.points, point])
        self.points, self.chosen = points, points.index(point)
        self.changed.emit(points)
        self.selected.emit()

    def remove(self, index: int) -> None:
        if 0 < index < len(self.points) - 1:
            self.points = [*self.points[:index], *self.points[index + 1 :]]
            self.chosen = -1
            self.changed.emit(self.points)
            self.selected.emit()

    # --- Dessin

    def _line(self) -> QPolygonF:
        """La vitesse le long de la source, telle qu'elle sera jouée."""
        exact = [(Fraction(a).limit_denominator(1000), Fraction(s).limit_denominator(1000))
                 for a, s in self.points]  # fmt: skip
        ramp = pace.laid(exact, max(Fraction(1), self._used), self.smooth)
        spots = []
        for a, b in zip(ramp, ramp[1:], strict=False):
            for step in range(17):
                x = a.at + (b.at - a.at) * Fraction(step, 16)
                part = float(pace.travelled(ramp, x) / max(Fraction(1), self._used))
                spots.append(self._spot(min(1.0, part), float(pace.speed_at(ramp, x))))
        return QPolygonF(spots)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        colors, area = theme.current, self._area()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(colors.lane))
        painter.drawRoundedRect(QRectF(self.rect()), 7, 7)
        font = painter.font()
        font.setPixelSize(10)
        painter.setFont(font)
        for mark in _MARKS:
            y = self._spot(0, mark).y()
            painter.setPen(QPen(QColor(colors.border), 1.6 if mark == 1 else 0.8))
            painter.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
            painter.setPen(QColor(colors.quiet))
            right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            painter.drawText(QRectF(0, y - 8, area.left() - 6, 16), right, f"{mark * 100:.0f} %")
        if 0 <= self.head <= 1:
            x = area.left() + area.width() * self.head
            painter.setPen(QPen(QColor(colors.quiet), 1, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(x, 4), QPointF(x, self.height() - 4))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(colors.text), 1.6))
        painter.drawPolyline(self._line())
        for index, point in enumerate(self.points):
            painter.setPen(QPen(QColor(colors.text), 1.5))
            painter.setBrush(QColor(colors.text if index == self.chosen else colors.lane))
            painter.drawEllipse(self._spot(*point), 5, 5)
