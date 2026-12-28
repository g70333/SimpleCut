"""Vue de dessus de l'auditeur et de ses enceintes : on y pose un son à la souris."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QVBoxLayout, QWidget

from ..core.model import LIMITS, Look, Strip
from ..media.surround import LAYOUTS, SUB, matrix
from . import theme
from .rows import Field, Row

FIELDS = (
    Field("around", "Direction", 1, "°", 0, -180, 180),
    Field("reach", "Éloignement", low=0, high=1),
    Field("spread", "Ouverture", low=0, high=3),
    Field("center", "Voie centrale"),
    Field("sub", "Caisson"),
)
# Déplacements tout prêts : valeurs au début et à la fin du clip. `turn` part de la direction
# actuelle du son.
MOVES: dict[str, dict[str, tuple[float, float]]] = {
    "Un tour par la droite": {"turn": (0, 360)},
    "Un tour par la gauche": {"turn": (0, -360)},
    "De l'arrière vers l'avant": {"around": (0, 0), "reach": (-1, 1)},
    "De l'avant vers l'arrière": {"around": (0, 0), "reach": (1, -1)},
    "De gauche à droite": {"around": (90, 90), "reach": (-1, 1)},
    "De droite à gauche": {"around": (90, 90), "reach": (1, -1)},
}
_SNAP = 5  # degrés : le son s'arrête sur une enceinte proche


def _mixed(low: str, high: str, part: float) -> QColor:
    a, b = QColor(low), QColor(high)
    ends = zip(a.getRgb()[:3], b.getRgb()[:3], strict=True)
    return QColor(*(round(x + (y - x) * min(1.0, part)) for x, y in ends))


# Façons d'écouter un montage surround.
LISTENING = {"Enceintes": "auto", "Casque, tout autour": "headphones", "Stéréo": "stereo"}


class Room(QWidget):
    changing = Signal(dict)
    changed = Signal(dict)
    tried = Signal(int)  # enceinte à faire entendre

    def __init__(self, testing: bool = False):
        """`testing` : un clic fait entendre une enceinte, au lieu de déplacer un son."""
        super().__init__()
        self._testing = testing
        self._look: Look | Strip = Look()
        self._speakers = 8
        self._held: dict[str, float] | None = None
        self._over: int | None = None
        self.setFixedHeight(216)
        self.setMouseTracking(testing)
        self.setAccessibleName("Enceintes" if testing else "Place du son autour de l'auditeur")
        if not testing:
            self.setToolTip(
                "Glisser le son autour de l'auditeur. Au centre, il vient de partout.\n"
                "Maj : sans s'arrêter sur les enceintes. Double-clic : devant"
            )

    def show_look(self, look: Look | Strip, speakers: int) -> None:
        if self._held is None and (look, speakers) != (self._look, self._speakers):
            self._look, self._speakers = look, speakers
            self.update()

    # --- Géométrie

    @property
    def _radius(self) -> float:
        return min(self.width(), self.height()) / 2 - 14

    def spot(self, angle: float, reach: float = 1.0) -> QPointF:
        """Place d'un son dans le dessin."""
        turn, far = math.radians(angle), reach * (self._radius - 20)
        center = QRectF(self.rect()).center()
        return center + QPointF(math.sin(turn), -math.cos(turn)) * far

    def speaker(self, channel: int) -> QPointF:
        angle = LAYOUTS[self._speakers][channel].angle
        if angle is None:  # le caisson se pose n'importe où : dans un coin
            side = QRectF(self.rect()).center().x() - self._radius
            return QPointF(max(14.0, side), self.height() - 14)
        far = self._radius / max(1.0, self._radius - 20)
        return self.spot(angle, far)

    def _at(self, spot: QPointF) -> int | None:
        for channel in range(self._speakers):
            away = self.speaker(channel) - spot
            if math.hypot(away.x(), away.y()) < 14:
                return channel
        return None

    # --- Gestes

    def _place(self, spot: QPointF, free: bool) -> dict[str, float]:
        away = spot - QRectF(self.rect()).center()
        reach = math.hypot(away.x(), away.y()) / (self._radius - 20)
        now = self._held["around"] if self._held else self._look.around
        if reach < 0.08 and not free:
            return {"around": now, "reach": 0.0}
        angle = math.degrees(math.atan2(away.x(), -away.y()))
        if not free:
            stops = [s.angle for s in LAYOUTS[self._speakers] if s.angle is not None] + [180]
            near = min(stops, key=lambda a: abs((a - angle + 180) % 360 - 180))
            if abs((near - angle + 180) % 360 - 180) < _SNAP:
                angle = near
            reach = 1.0 if reach > 0.92 else reach
        # Le tour continue dans le même sens : une image clé à 350° ne revient pas à -10°.
        angle += 360 * round((now - angle) / 360)
        low, high = LIMITS["around"]
        if not low <= angle <= high:
            angle -= 360 * math.copysign(1, angle)
        return {"around": round(angle, 1), "reach": round(min(1.0, reach), 3)}

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self._testing:
            if (channel := self._at(event.position())) is not None:
                self.tried.emit(channel)
            return
        self._held = {"around": self._look.around, "reach": self._look.reach}
        self.mouseMoveEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._testing:
            over = self._at(event.position())
            if over != self._over:
                self._over = over
                known = LAYOUTS[self._speakers]
                self.setToolTip(f"Écouter : {known[over].label}" if over is not None else "")
                shape = Qt.CursorShape.PointingHandCursor if over is not None else None
                self.setCursor(shape) if shape else self.unsetCursor()
                self.update()
        elif self._held is not None:
            free = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self._held = self._place(event.position(), free)
            self.update()
            self.changing.emit(dict(self._held))

    def mouseReleaseEvent(self, event) -> None:
        if self._held is not None and event.button() == Qt.MouseButton.LeftButton:
            held, self._held = self._held, None
            self.changed.emit(held)

    def mouseDoubleClickEvent(self, event) -> None:
        if self._testing:
            self.mousePressEvent(event)
        else:
            self._held = None
            self.changed.emit({"around": 0.0, "reach": 1.0})

    # --- Dessin

    def _forces(self, values: dict[str, float]) -> list[float]:
        """Ce que joue chaque enceinte, de 0 à 1."""
        if self._testing:
            return [float(channel == self._over) for channel in range(self._speakers)]
        look = Look(**values)
        gains = matrix([look], 2, self._speakers)[0]
        forces = ((gains**2).sum(axis=0) ** 0.5).tolist()
        forces[SUB] = look.sub
        return forces

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        colors = theme.current
        center = QRectF(self.rect()).center()
        names = "around", "reach", "spread", "center", "sub"
        values = {name: getattr(self._look, name) for name in names} | (self._held or {})
        far = self._radius - 20
        painter.setBrush(QColor(colors.lane))
        painter.setPen(QPen(QColor(colors.border), 1))
        painter.drawEllipse(center, far, far)
        # L'auditeur, qui regarde vers le haut
        painter.setBrush(QColor(colors.hover))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawPolygon(
            [center + QPointF(-4, -8), center + QPointF(4, -8), center + QPointF(0, -14)]
        )
        for x in (-10, 10):
            painter.drawEllipse(center + QPointF(x, 0), 2.5, 4)
        painter.drawEllipse(center, 9, 10)

        font = painter.font()
        font.setPixelSize(10)
        painter.setFont(font)
        forces = self._forces(values)
        for channel, speaker in enumerate(LAYOUTS[self._speakers]):
            box = QRectF(0, 0, 25, 19)
            box.moveCenter(self.speaker(channel))
            painter.setPen(QPen(QColor(colors.border), 1))
            painter.setBrush(_mixed(colors.raised, colors.text, forces[channel]))
            painter.drawRoundedRect(box, 5, 5)
            painter.setPen(QColor(colors.panel if forces[channel] > 0.45 else colors.text))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, speaker.short)
        if self._testing:
            return
        # Les deux voies du son, puis sa poignée entre les deux
        around, reach = values["around"], values["reach"]
        half = min(180.0, 30 * values["spread"])
        ends = [self.spot(around + side * half, reach) for side in (-1, 1)]
        painter.setPen(QPen(QColor(colors.quiet), 2))
        steps = [self.spot(around - half + half * step / 12, reach) for step in range(25)]
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPolyline(steps)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(colors.quiet))
        for end in ends:
            painter.drawEllipse(end, 4, 4)
        painter.setPen(QPen(QColor(colors.panel), 2))
        painter.setBrush(QColor(colors.text))
        painter.drawEllipse(self.spot(around, reach), 8, 8)


class SurroundBox(QWidget):
    """Place du son d'une piste de la console, sans images clés."""

    changing = Signal(dict)
    changed = Signal(dict)

    def __init__(self):
        super().__init__()
        self.room = Room()
        self.room.changing.connect(self.changing)
        self.room.changed.connect(self.changed)
        self.rows: dict[str, Row] = {}
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 6)
        column.setSpacing(2)
        column.addWidget(self.room)
        for field in FIELDS:
            row = Row(field, LIMITS[field.name], float(getattr(Look(), field.name)))
            row.changing.connect(lambda name, value: self.changing.emit({name: value}))
            row.changed.connect(lambda name, value: self.changed.emit({name: value}))
            self.rows[field.name] = row
            column.addWidget(row)

    def show_strip(self, strip: Strip, speakers: int) -> None:
        self.room.show_look(strip, speakers)
        for name, row in self.rows.items():
            row.show_value(getattr(strip, name))
