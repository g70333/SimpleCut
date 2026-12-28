"""Oscilloscope, vecteurscope et histogramme de l'image affichée."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSettings, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QScrollArea, QVBoxLayout, QWidget

from ..render.scopes import chroma
from .rows import Fold
from .widgets import Choice

# Le fond reste noir dans tous les thèmes : les tracés sont faits de lumière.
_BACK, _LINE, _TEXT = QColor("#0e0e0e"), QColor(255, 255, 255, 42), QColor("#a8a8a8")
_SKIN = math.radians(123)  # teinte de toutes les peaux, claires ou foncées
_CORNERS = {"R": (1, 0, 0), "M": (1, 0, 1), "B": (0, 0, 1), "C": (0, 1, 1), "V": (0, 1, 0),
            "J": (1, 1, 0)}  # fmt: skip


class _Scope(QWidget):
    def __init__(self, name: str, height: int):
        super().__init__()
        self.setAccessibleName(name)
        self.setMinimumHeight(height)
        self._image: QImage | None = None

    def show_result(self, data: np.ndarray) -> None:
        height, width = data.shape[:2]
        kind = QImage.Format.Format_RGBX8888
        self._image = QImage(data.tobytes(), width, height, 4 * width, kind)
        self.update()

    def _start(self) -> QPainter:
        painter = QPainter(self)
        painter.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        font = QFont(self.font())
        font.setPixelSize(10)
        painter.setFont(font)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_BACK)
        painter.drawRoundedRect(QRectF(self.rect()), 7, 7)
        return painter


class Waveform(_Scope):
    """Niveaux de l'image, du noir en bas au blanc en haut. La gauche du tracé est celle de
    l'image."""

    def paintEvent(self, event) -> None:
        painter = self._start()
        area = QRectF(self.rect()).adjusted(28, 8, -8, -8)
        if self._image:
            painter.drawImage(area, self._image)
        for level in (0, 25, 50, 75, 100):
            y = area.bottom() - area.height() * level / 100
            painter.setPen(QPen(_LINE, 1))
            painter.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
            painter.setPen(_TEXT)
            spot = QRectF(0, y - 7, 23, 14)
            painter.drawText(spot, Qt.AlignmentFlag.AlignRight, str(level))


class Vectorscope(_Scope):
    """Couleurs de l'image : la teinte est la direction, la saturation est la distance."""

    zoom = 1.0

    def paintEvent(self, event) -> None:
        painter = self._start()
        side = min(self.width(), self.height()) - 16
        center, radius = QRectF(self.rect()).center(), side / 2
        area = QRectF(center.x() - radius, center.y() - radius, side, side)
        if self._image:
            painter.drawImage(area, self._image)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(_LINE, 1))
        painter.drawEllipse(center, radius, radius)
        for way in (QPointF(radius, 0), QPointF(0, radius)):
            painter.drawLine(center - way, center + way)
        skin = QPointF(math.cos(_SKIN), -math.sin(_SKIN)) * radius
        painter.setPen(QPen(QColor("#d9a066"), 1))
        painter.drawLine(center, center + skin)
        painter.drawText(center + skin * 0.86 + QPointF(-32, 0), "Peau")
        for name, color in _CORNERS.items():
            x, y = (2 * radius * self.zoom * v for v in chroma(*(0.75 * c for c in color)))
            if math.hypot(x, y) > radius:
                continue
            spot = center + QPointF(x, -y)
            painter.setPen(QPen(_TEXT, 1))
            painter.drawRect(QRectF(spot.x() - 4, spot.y() - 4, 8, 8))
            painter.drawText(spot + QPointF(8, 4), name)


class Histogram(_Scope):
    """Nombre de pixels à chaque niveau, du noir à gauche au blanc à droite."""

    def __init__(self, name: str, height: int):
        super().__init__(name, height)
        self._counts: np.ndarray | None = None

    def show_result(self, data: np.ndarray) -> None:
        self._counts = data
        self.update()

    def paintEvent(self, event) -> None:
        painter = self._start()
        area = QRectF(self.rect()).adjusted(8, 18, -8, -6)
        if self._counts is None:
            return
        # Un aplat ou un bord écrêté ne doit pas écraser tout le reste.
        top = np.sort(self._counts[1:-1].ravel())[-8] * 1.15 + 1
        heights = np.minimum(self._counts / top, 1.0)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        painter.setPen(Qt.PenStyle.NoPen)
        for channel, color in enumerate(("#b03a34", "#2f8f45", "#3558b8")):
            line = [
                QPointF(area.left() + area.width() * i / 255, area.bottom() - area.height() * h)
                for i, h in enumerate(heights[:, channel])
            ]
            painter.setBrush(QColor(color))
            painter.drawPolygon(QPolygonF([area.bottomLeft(), *line, area.bottomRight()]))
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        painter.setPen(_TEXT)
        lost = 100 * self._counts[[0, -1]].min(axis=1) / self._counts[:, 0].sum()
        spot = area.adjusted(0, -15, 0, 0)
        for part, text, side in zip(
            lost, ("noirs bouchés", "blancs brûlés"), ("AlignLeft", "AlignRight"), strict=True
        ):
            if part >= 0.5:
                painter.drawText(spot, Qt.AlignmentFlag[side], f"{part:.0f} % de {text}")


class ScopePanel(QScrollArea):
    wanted = Signal(object, float)  # mesures à faire, et zoom du vecteurscope

    def __init__(self):
        super().__init__(widgetResizable=True, frameShape=QScrollArea.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.kind = Choice()
        for name, key in (
            ("Couleurs superposées", "rgb"),
            ("Couleurs côte à côte", "parade"),
            ("Luminosité", "luma"),
        ):
            self.kind.addItem(name, key)
        kept = self.kind.findData(QSettings().value("waveform", "rgb", str))
        self.kind.setCurrentIndex(max(0, kept))
        self.kind.activated.connect(self._ask)
        self.near = QPushButton("× 2", objectName="small", checkable=True)
        self.near.setToolTip("Agrandir le centre, là où sont les couleurs peu saturées")
        self.near.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.near.clicked.connect(self._ask)
        self.wave = Waveform("Oscilloscope", 130)
        self.vector = Vectorscope("Vecteurscope", 190)
        self.histogram = Histogram("Histogramme", 84)
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(10, 4, 8, 8)
        column.setSpacing(2)
        for scope, tool, stretch in (
            (self.wave, self.kind, 3),
            (self.vector, self.near, 4),
            (self.histogram, None, 2),
        ):
            fold = Fold(scope.accessibleName(), scope, f"Scopes/{scope.accessibleName()}")
            fold.toggled.connect(self._ask)
            line = QHBoxLayout()
            line.addWidget(fold, 1)
            if tool:
                line.addWidget(tool)
            column.addLayout(line)
            column.addWidget(scope, stretch)
        column.addStretch()
        self.setWidget(page)

    def _ask(self) -> None:
        QSettings().setValue("waveform", self.kind.currentData())
        shown = (self.wave, self.kind.currentData()), (self.vector, "vector"), (
            self.histogram, "histogram")  # fmt: skip
        self.vector.zoom = 2.0 if self.near.isChecked() else 1.0
        kinds = {kind for scope, kind in shown if self.isVisible() and not scope.isHidden()}
        self.wanted.emit(kinds, self.vector.zoom)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._ask()

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self._ask()

    def show_results(self, results: dict[str, np.ndarray]) -> None:
        for kind, data in results.items():
            scope = {"vector": self.vector, "histogram": self.histogram}.get(kind, self.wave)
            scope.show_result(data)
