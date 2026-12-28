"""Petits contrôles communs aux panneaux."""

from __future__ import annotations

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QPushButton,
    QStyle,
    QStyleOptionButton,
)

from . import theme


def line_through(widget, points: list[tuple[float, float]], color: str) -> None:
    painter = QPainter(widget)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(color), 1.7)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.drawPolyline(QPolygonF([QPointF(x, y) for x, y in points]))


class Choice(QComboBox):
    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        x, y = self.width() - 15, self.height() / 2 + 1
        color = theme.current.quiet if self.isEnabled() else theme.current.hover
        line_through(self, [(x - 4, y - 2), (x, y + 2), (x + 4, y - 2)], color)

    def wheelEvent(self, event) -> None:
        event.ignore()  # faire défiler le panneau ne doit pas changer un réglage


class Check(QCheckBox):
    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self.isChecked():
            option = QStyleOptionButton()
            self.initStyleOption(option)
            part = QStyle.SubElement.SE_CheckBoxIndicator
            box = self.style().subElementRect(part, option, self)
            x, y = box.center().x() + 0.5, box.center().y() + 0.5
            line_through(self, [(x - 4, y), (x - 1, y + 3), (x + 4, y - 3)], theme.current.panel)


class Segments(QFrame):
    """Quelques choix côte à côte, dont un seul est en service."""

    def __init__(self, *choices: tuple[str, str]):
        super().__init__(objectName="segments")
        line = QHBoxLayout(self)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(0)
        self.buttons: list[QPushButton] = []
        for text, tip in choices:
            button = QPushButton(text, objectName="segment", checkable=True, toolTip=tip)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setAutoExclusive(True)
            line.addWidget(button, 1)
            self.buttons.append(button)
        self.buttons[0].setChecked(True)


class Swatch(QPushButton):
    """Pastille d'une couleur. Un clic permet d'en choisir une autre."""

    picked = Signal(str)

    def __init__(self, tip: str):
        super().__init__()
        self.setFixedSize(28, 24)
        self.setToolTip(tip)
        self.setAccessibleName(tip)
        self.color = "#ffffff"
        self.clicked.connect(self._pick)

    def show_color(self, color: str) -> None:
        self.color = color
        self.setStyleSheet(
            f"background: {color}; border: 1px solid {theme.current.quiet}; border-radius: 5px;"
        )

    def _pick(self) -> None:
        color = QColorDialog.getColor(QColor(self.color), self.window(), self.toolTip())
        if color.isValid():
            self.picked.emit(color.name())


def number(value: float) -> str:
    """Nombre court à la française : 23,976."""
    return f"{value:.5g}".replace(".", ",")
