"""Lignes de réglage de l'inspecteur : curseur, case de saisie, image clé, titres repliables."""

from __future__ import annotations

import math
from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, QSettings, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractButton,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..core.model import ANIMATED, LIMITS, Look
from . import theme
from .curves import diamond
from .widgets import line_through

_STEPS = 1000
LABEL = 94  # largeur des noms, pour aligner les curseurs


@dataclass(frozen=True)
class Field:
    name: str
    label: str
    factor: float = 100  # valeur affichée = valeur × facteur
    suffix: str = " %"
    decimals: int = 0
    low: float | None = None  # course du curseur, plus courte que les limites de la case
    high: float | None = None
    log: bool = False  # la course du curseur suit les octaves, comme l'oreille


class Fold(QPushButton):
    """Titre qui replie `body`. Ce choix est gardé d'une fois sur l'autre, sous le nom `key`."""

    def __init__(self, title: str, body: QWidget, key: str, opened: bool = True):
        key = f"folded/{key}"
        opened = not QSettings().value(key, not opened, bool)
        super().__init__(title, objectName="section", checkable=True, checked=opened)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        if not opened:
            body.hide()
        self.toggled.connect(body.setVisible)
        self.toggled.connect(lambda on: QSettings().setValue(key, not on))

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        x, y = self.fontMetrics().horizontalAdvance(self.text()) + 15, self.height() / 2
        points = (
            [(-3, -1.5), (0, 1.5), (3, -1.5)] if self.isChecked() else [(-1, -3), (2, 0), (-1, 3)]
        )
        line_through(self, [(x + dx, y + dy) for dx, dy in points], theme.current.quiet)


class KeyButton(QAbstractButton):
    """Losange : vide sans animation, cerclé si le réglage est animé, plein sur une image clé."""

    def __init__(self):
        super().__init__()
        self.setFixedSize(22, 22)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.show_state(False, False)

    def show_state(self, animated: bool, here: bool) -> None:
        self._animated, self._here = animated, here
        tip = "Retirer cette image clé" if here else "Poser une image clé"
        self.setToolTip(tip)
        self.setAccessibleName(tip)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        colors = theme.current
        bright = self._animated or self.underMouse()
        if self.underMouse():
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(colors.lane))
            painter.drawRoundedRect(QRectF(self.rect()), 5, 5)
        painter.setPen(QPen(QColor(colors.text if bright else colors.quiet), 1.6))
        painter.setBrush(QColor(colors.text) if self._here else Qt.BrushStyle.NoBrush)
        painter.drawPolygon(diamond(QPointF(11, 11), 6))


class Row(QWidget):
    """Nom, curseur et case de saisie. Un double-clic sur le nom rétablit la valeur d'origine."""

    changing = Signal(str, float)
    changed = Signal(str, float)

    def __init__(
        self,
        field: Field,
        limits=None,
        default: float | None = None,
        compact: bool = False,
        keyed: bool = False,
    ):
        """`compact` ne garde que le curseur et la case. `keyed` ajoute le losange des images clés,
        que les réglages de `Look` ont déjà s'ils s'animent."""
        super().__init__()
        self.field = field
        self._limits = low, high = limits or LIMITS[field.name]
        self._low = low if field.low is None else field.low
        self._high = high if field.high is None else field.high
        self._default = float(getattr(Look(), field.name)) if default is None else default
        self._label = QLabel(field.label, objectName="quiet")
        self._label.setToolTip("Double-clic : rétablir")
        self._label.setMinimumWidth(LABEL)
        self._label.mouseDoubleClickEvent = lambda _event: self._reset()
        self.slider = QSlider(Qt.Orientation.Horizontal, minimum=0, maximum=_STEPS)
        self.slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.slider.wheelEvent = lambda event: event.ignore()  # la molette fait défiler le panneau
        self.box = QDoubleSpinBox(decimals=field.decimals, suffix=field.suffix)
        self.box.setRange(low * field.factor, high * field.factor)
        self.box.setAccessibleName(field.label)
        self.box.setKeyboardTracking(False)
        self.box.setFixedWidth(44 if compact else 74)
        self.box.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.box.wheelEvent = lambda event: event.ignore()
        self.slider.valueChanged.connect(self._slid)
        self.slider.sliderReleased.connect(lambda: self._finish(self._from_slider()))
        self.box.valueChanged.connect(lambda shown: self._finish(shown / field.factor))
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 1, 0, 1)
        if not compact:
            layout.addWidget(self._label)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.box)
        self.key: KeyButton | None = None
        if keyed or (field.name in ANIMATED and limits is None and not compact):
            self.key = KeyButton()
            layout.addWidget(self.key)

    def reach(self, value: float) -> None:
        """Allonge la course du curseur si cette valeur n'y tient pas."""
        high = self._limits[1] if self.field.high is None else self.field.high
        self._high = max(high, value)

    def rename(self, label: str) -> None:
        self._label.setText(label)
        self.box.setAccessibleName(label)

    def show_value(self, value: float) -> None:
        with QSignalBlocker(self.slider), QSignalBlocker(self.box):
            if not self.slider.isSliderDown():
                part = self._part(value)
                self.slider.setValue(round(min(1, max(0, part)) * _STEPS))
            self.box.setValue(value * self.field.factor)

    def _part(self, value: float) -> float:
        """Place d'une valeur sur la course du curseur, de 0 à 1."""
        if self.field.log:
            return math.log(max(value, self._low) / self._low) / math.log(self._high / self._low)
        return (value - self._low) / (self._high - self._low)

    def _from_slider(self) -> float:
        part = self.slider.value() / _STEPS
        if self.field.log:
            value = self._low * (self._high / self._low) ** part
        else:
            value = self._low + (self._high - self._low) * part
        # Le curseur s'arrête sur la valeur neutre, sinon elle serait impossible à retrouver.
        near = abs(part - self._part(self._default)) < 0.012
        return self._default if near else round(value, 4)

    def _slid(self, _position: int) -> None:
        value = self._from_slider()
        if self.slider.isSliderDown():
            with QSignalBlocker(self.box):
                self.box.setValue(value * self.field.factor)
            self.changing.emit(self.field.name, value)
        else:  # clic dans la glissière
            self._finish(value)

    def _finish(self, value: float) -> None:
        low, high = self._limits
        self.changed.emit(self.field.name, min(high, max(low, value)))

    def _reset(self) -> None:
        self._finish(self._default)


class Section(QWidget):
    """Titre repliable et son contenu. `tools` se place à droite du titre."""

    def __init__(self, title: str, page: str, *tools: QWidget, opened: bool = True):
        super().__init__()
        self.body = QWidget()
        self.rows = QVBoxLayout(self.body)
        self.rows.setContentsMargins(0, 0, 0, 6)
        self.rows.setSpacing(4)
        header = QHBoxLayout()
        self.fold = Fold(title, self.body, f"{page}/{title}", opened)
        header.addWidget(self.fold, 1)
        for tool in tools:
            header.addWidget(tool)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.addLayout(header)
        column.addWidget(self.body)

    def add_line(self, label: str, *widgets: QWidget) -> None:
        row = QHBoxLayout()
        name = QLabel(label, objectName="quiet")
        name.setMinimumWidth(LABEL)
        row.addWidget(name)
        for index, widget in enumerate(widgets):
            row.addWidget(widget, 0 if index else 1)
        self.rows.addLayout(row)
