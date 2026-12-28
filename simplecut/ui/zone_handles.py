"""Contour et poignées d'une zone d'étalonnage, posés sur l'image de son clip."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF, QTransform

from ..core.model import Zone

_REACH = 11
_KNOB = 24  # distance de la poignée de rotation, en pixels
_FAR = 20.0  # de quoi traverser l'image, en hauteurs d'image


class ZoneShape:
    """`place` : du centre de l'image à l'écran. `half` : sa demi-taille, avant recadrage.
    `flips` : miroirs horizontal et vertical."""

    def __init__(self, zone: Zone, place: QTransform, half: tuple, flips: tuple):
        self._zone, self._ratio = zone, half[0] / half[1]
        # Du centre de l'image, en hauteurs d'image, à l'écran.
        self._picture = QTransform(place)
        unit = 2 * half[1]
        self._picture.scale(-unit if flips[0] else unit, -unit if flips[1] else unit)
        # Du centre de la forme, dans son propre sens, à l'écran.
        self._shape = QTransform(self._picture)
        self._shape.translate(zone.x * self._ratio, zone.y)
        self._shape.rotate(zone.rotation)
        self._reach = zone.width * self._ratio / 2, zone.height / 2

    def _inner(self) -> tuple[float, float]:
        """Demi-tailles de la partie où l'effet est entier."""
        x, y = self._reach
        if self._zone.shape == "ellipse":
            return x * (1 - self._zone.soft), y * (1 - self._zone.soft)
        band = self._zone.soft * min(x, y)
        return x - band, y - band

    def handles(self) -> dict[str, QPointF]:
        """Poignées, à l'écran."""
        x, y = self._reach
        spots = {"top": (0.0, -y), "bottom": (0.0, y)}
        if self._zone.shape != "gradient":
            part = 1.0 if self._zone.shape == "rectangle" else math.sqrt(0.5)
            spots |= {"left": (-x, 0.0), "right": (x, 0.0)}
            for index, (across, down) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
                spots[f"size{index}"] = part * across * x, part * down * y
            spots["soft"] = tuple(part * side for side in self._inner())
        found = {name: self._shape.map(QPointF(*spot)) for name, spot in spots.items()}
        center = self._shape.map(QPointF(0, 0))
        away = found["top"] - center
        length = math.hypot(away.x(), away.y()) or 1.0
        found["turn"] = found["top"] + away * (_KNOB / length)
        return found

    def part_at(self, position: QPointF) -> str:
        """Ce que la souris tient : une poignée, l'intérieur (« move »), ou rien."""
        gaps = {n: (spot - position).manhattanLength() for n, spot in self.handles().items()}
        # À égalité, la douceur passe après : sans douceur, sa poignée est sous une autre.
        nearest = min(gaps, key=lambda name: (round(gaps[name]), name == "soft"))
        if gaps[nearest] < _REACH:
            return nearest
        spot, (x, y) = self._shape.inverted()[0].map(position), self._reach
        if self._zone.shape == "ellipse":
            inside = math.hypot(spot.x() / x, spot.y() / y) <= 1
        else:
            inside = abs(spot.y()) <= y and (self._zone.shape == "gradient" or abs(spot.x()) <= x)
        return "move" if inside else ""

    def dragged(
        self, part: str, origin: QPointF, position: QPointF, free: bool, both: bool
    ) -> dict[str, float]:
        """Réglages quand la souris tire `part` de `origin` à `position`. La forme garde son
        centre. `free` : sans s'arrêter aux angles ronds. `both` : sans changer de proportions."""
        zone, (x, y) = self._zone, self._reach
        if part in ("move", "turn"):
            back = self._picture.inverted()[0]
            if part == "move":
                step = back.map(position) - back.map(origin)
                return {"x": zone.x + step.x() / self._ratio, "y": zone.y + step.y()}
            away = back.map(position) - QPointF(zone.x * self._ratio, zone.y)
            angle = math.degrees(math.atan2(away.y(), away.x())) + 90
            nearest = round(angle / 45) * 45
            angle = nearest if not free and abs(angle - nearest) < 4 else angle
            return {"rotation": (angle + 180) % 360 - 180}
        back = self._shape.inverted()[0]
        first, last = back.map(origin), back.map(position)
        if part == "soft":
            if zone.shape == "ellipse":
                near, far = (math.hypot(spot.x() / x, spot.y() / y) for spot in (first, last))
                return {"soft": zone.soft + near - far}
            far, near = (min(x - abs(s.x()), y - abs(s.y())) / min(x, y) for s in (last, first))
            return {"soft": zone.soft + far - near}
        if part.startswith("size"):
            before, after = (math.hypot(s.x() / x, s.y() / y) for s in (first, last))
            across = down = after / max(before, 1e-6)
        else:
            across = 1 + (abs(last.x()) - abs(first.x())) / x
            down = 1 + (abs(last.y()) - abs(first.y())) / y
            sideways = part in ("left", "right")
            if both:
                across = down = across if sideways else down
            elif sideways:
                down = 1.0
            else:
                across = 1.0
        values = {"width": zone.width * across, "height": zone.height * down}
        return {name: value for name, value in values.items() if value != getattr(zone, name)}

    def paint(self, painter: QPainter, frame: list[QPointF]) -> None:
        """`frame` : coins de l'image à l'écran, pour ne pas en sortir."""
        light, dark = QColor("#ffffff"), QColor(0, 0, 0, 140)
        whole, part = QPainterPath(), QPainterPath()  # bord extérieur, et fin de l'effet entier
        x, y = self._reach
        if self._zone.shape == "gradient":
            whole.moveTo(-_FAR, -y)
            whole.lineTo(_FAR, -y)
            part.moveTo(-_FAR, y)
            part.lineTo(_FAR, y)
        else:
            across, down = self._inner()
            add = whole.addEllipse if self._zone.shape == "ellipse" else whole.addRect
            add(QRectF(-x, -y, 2 * x, 2 * y))
            add = part.addEllipse if self._zone.shape == "ellipse" else part.addRect
            if self._zone.soft > 0.01:
                add(QRectF(-across, -down, 2 * across, 2 * down))
        spots = self.handles()
        painter.save()
        if self._zone.shape == "gradient":
            inside = QPainterPath()
            inside.addPolygon(QPolygonF(frame))
            painter.setClipPath(inside)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for color, width in ((dark, 3.0), (light, 1.5)):  # lisible sur fond clair comme sombre
            painter.setPen(QPen(color, width))
            painter.drawPath(self._shape.map(whole))
            painter.setPen(QPen(color, width - 0.3, Qt.PenStyle.DashLine))
            painter.drawPath(self._shape.map(part))
        painter.restore()
        for color, width in ((dark, 3.0), (light, 1.5)):
            painter.setPen(QPen(color, width))
            painter.drawLine(spots["top"], spots["turn"])
        painter.setPen(QPen(dark, 1))
        for name, spot in spots.items():
            painter.setBrush(QColor(0, 0, 0, 170) if name == "soft" else light)
            if name == "soft":
                painter.setPen(QPen(light, 1.5))
            size = 3.5 if name.startswith(("size", "soft")) else 5
            painter.drawEllipse(spot, size, size)
            painter.setPen(QPen(dark, 1))
