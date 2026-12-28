"""Éditeur de courbes : les images clés d'un réglage et la façon d'aller de l'une à l'autre."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from ..core.model import HOLD, LINEAR, Clip, Key, limits
from . import theme

_REACH = 9


def diamond(center: QPointF, size: float) -> QPolygonF:
    x, y = center.x(), center.y()
    return QPolygonF(
        [QPointF(x, y - size), QPointF(x + size, y), QPointF(x, y + size), QPointF(x - size, y)]
    )


class CurveEditor(QWidget):
    changing = Signal(dict)  # arguments de la commande `set_key`, pendant le geste
    changed = Signal(dict)
    key_selected = Signal()
    sought = Signal(int)  # position dans le clip

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(170)
        self.setMouseTracking(True)
        self._clip: Clip | None = None
        self._name = ""
        self._head = 0
        self._bounds: tuple = None, 0.0, 0.0  # images clés, et leurs valeurs extrêmes
        self.selected: int | None = None  # position de l'image clé choisie
        self._drag: tuple[str, Key] | None = None
        self._values: dict = {}

    def show_curve(self, clip: Clip | None, name: str, head: int) -> None:
        if clip is None or self._clip is None or (clip.id, name) != (self._clip.id, self._name):
            self.selected, self._drag = None, None
        self._clip, self._name, self._head = clip, name, head
        places = [k.at for k in self._keys()]
        if self.selected not in places and not self._drag:
            before = [p for p in places if p <= head]
            self.selected = before[-1] if before else places[0] if places else None
            self.key_selected.emit()
        self.update()

    def current(self) -> Key | None:
        return next((k for k in self._keys() if k.at == self.selected), None)

    def _keys(self) -> tuple[Key, ...]:
        animation = self._clip.animation(self._name) if self._clip else None
        return animation.keys if animation else ()

    # --- Coordonnées

    def _area(self) -> QRectF:
        return QRectF(self.rect()).adjusted(10, 14, -10, -14)

    def _span(self) -> tuple[float, float]:
        """Valeurs en bas et en haut, avec un peu d'air."""
        keys = self._keys()
        if self._bounds[0] is not keys:  # demandé pour chaque point dessiné
            values = [k.value for k in keys]
            self._bounds = keys, min(values), max(values)
        _keys, low, high = self._bounds
        lowest, highest = limits(self._name)
        full = highest - lowest
        room = max((high - low) * 0.25, min(full * 0.05, 0.5) if high == low else 0)
        return low - room, high + room

    def _spot(self, at: float, value: float) -> QPointF:
        area, (low, high) = self._area(), self._span()
        x = area.left() + area.width() * at / max(1, self._clip.length - 1)
        return QPointF(x, area.bottom() - area.height() * (value - low) / (high - low))

    def _segment(self) -> tuple[Key, Key] | None:
        keys = self._keys()
        pairs = zip(keys, keys[1:], strict=False)
        return next(((a, b) for a, b in pairs if a.at == self.selected), None)

    def _handles(self) -> list[QPointF]:
        """Poignées de la courbe qui part de l'image clé choisie."""
        segment = self._segment()
        if segment is None or not segment[0].ease:
            return []
        a, b = segment
        x1, y1, x2, y2 = a.ease
        return [
            self._spot(a.at + (b.at - a.at) * x, a.value + (b.value - a.value) * y)
            for x, y in ((x1, y1), (x2, y2))
        ]

    # --- Souris

    def _hit(self, position: QPointF) -> tuple[str, Key] | None:
        near = lambda spot: (spot - position).manhattanLength() < _REACH  # noqa: E731
        segment = self._segment()
        for index, spot in enumerate(self._handles()):
            if near(spot):
                return f"handle{index}", segment[0]
        for key in self._keys():
            if near(self._spot(key.at, key.value)):
                return "key", key
        return None

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or not self._keys():
            return
        self._drag, self._values = self._hit(event.position()), {}
        self._scale = self._span()  # l'échelle ne doit pas bouger pendant le geste
        if self._drag is None:
            area = self._area()
            part = (event.position().x() - area.left()) / area.width()
            self.sought.emit(round(min(1, max(0, part)) * (self._clip.length - 1)))
        elif self._drag[0] == "key":
            self.selected = self._drag[1].at
            self.key_selected.emit()
        self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._drag is None:
            over = self._keys() and self._hit(event.position())
            shape = Qt.CursorShape.PointingHandCursor if over else Qt.CursorShape.ArrowCursor
            self.setCursor(shape)
            return
        part, key = self._drag
        area, (low, high) = self._area(), self._scale
        across = min(1, max(0, (event.position().x() - area.left()) / area.width()))
        at = across * (self._clip.length - 1)
        value = low + (high - low) * (area.bottom() - event.position().y()) / area.height()
        values = {"name": self._name, "at": key.at}
        if part == "key":
            others = {k.at for k in self._keys()} - {self.selected}
            to = round(at)
            values["to"] = self.selected if to in others else to
            lowest, highest = limits(self._name)
            values["value"] = min(highest, max(lowest, value))
        else:
            _, after = self._segment()
            x = min(1.0, max(0.0, (at - key.at) / (after.at - key.at)))
            rise = after.value - key.value
            y = min(2.0, max(-1.0, (value - key.value) / rise)) if rise else x
            ease = list(key.ease)
            ease[slice(0, 2) if part == "handle0" else slice(2, 4)] = [x, y]
            values["ease"] = ease
        self._values = values
        if part == "key":
            self.selected = values["to"]
        self.changing.emit(values)

    def mouseReleaseEvent(self, event) -> None:
        values, self._drag, self._values = self._values, None, {}
        if values:
            self.changed.emit(values)
        self.update()

    # --- Dessin

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        colors = theme.current
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(colors.lane))
        painter.drawRoundedRect(QRectF(self.rect()), 7, 7)
        if not self._keys():
            painter.setPen(QColor(colors.quiet))
            flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap
            text = "Aucune image clé. Le losange à droite de chaque réglage permet d'en poser une."
            painter.drawText(self.rect().adjusted(16, 0, -16, 0), flags, text)
            return
        area = self._area()
        head = self._spot(self._head, 0).x()
        if area.left() <= head <= area.right():
            painter.setPen(QPen(QColor(colors.quiet), 1, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(head, 4), QPointF(head, self.height() - 4))
        animation = self._clip.animation(self._name)
        steps = max(2, int(area.width() / 2))
        places = [i * (self._clip.length - 1) / steps for i in range(steps + 1)]
        painter.setPen(QPen(QColor(colors.text), 1.6))
        painter.drawPolyline(QPolygonF([self._spot(p, animation.value_at(p)) for p in places]))
        handles = self._handles()
        if handles:
            a, b = self._segment()
            painter.setPen(QPen(QColor(colors.quiet), 1))
            painter.drawLine(self._spot(a.at, a.value), handles[0])
            painter.drawLine(self._spot(b.at, b.value), handles[1])
            painter.setBrush(QColor(colors.quiet))
            for spot in handles:
                painter.drawEllipse(spot, 4, 4)
        crowded = 5 * len(self._keys()) > area.width()  # la courbe se verrait mal dessous
        for key in self._keys():
            chosen = key.at == self.selected
            if crowded and not chosen:
                continue
            painter.setPen(QPen(QColor(colors.text), 1.5))
            painter.setBrush(QColor(colors.text if chosen else colors.lane))
            painter.drawPolygon(diamond(self._spot(key.at, key.value), 6))


def ease_name(ease: tuple[float, ...], eases: dict) -> str | None:
    if ease in (HOLD, LINEAR):
        return next(name for name, value in eases.items() if value == ease)
    same = (n for n, v in eases.items() if len(v) == 4 and max(
        abs(a - b) for a, b in zip(v, ease, strict=True)) < 0.005)  # fmt: skip
    return next(same, None)
