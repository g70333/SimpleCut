"""Dessin des titres avec Qt, qui connaît les polices du système et toutes les écritures."""

from __future__ import annotations

import os
import sys
from functools import lru_cache

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QGuiApplication,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
)

from ..core.model import Title
from . import fonts
from .source import Picture

REFERENCE = 1080  # hauteur de cadre pour laquelle les tailles sont données
_LARGEST = 8192
_application = None


def prepare() -> None:
    """Les polices ont besoin d'une application Qt. À appeler depuis le thread principal."""
    global _application
    if QGuiApplication.instance() is None:
        if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
            os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        _application = QGuiApplication(sys.argv[:1])
    fonts.load()


def title_size(title: Title, height: int) -> tuple[float, float]:
    """Encombrement du titre dans un cadre de cette hauteur, en pixels du projet."""
    layout = layout_of(title, height / REFERENCE)
    return layout.width, layout.height


@lru_cache(maxsize=32)
def draw_title(title: Title, height: int, sharpness: float, letters: bool = True) -> Picture:
    """Image du titre. `sharpness` est le nombre de pixels dessinés par pixel du projet. Sans
    `letters`, il ne reste que le fond et l'ombre."""
    unit = height / REFERENCE
    size = title_size(title, height)
    sharpness = min(sharpness, _LARGEST / max(size))
    layout = layout_of(title, unit * sharpness)
    image = _blank(layout)
    painter = _painter(image)
    if title.box:
        color = QColor(title.box_color)
        color.setAlphaF(title.box)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        area = QRectF(image.rect()).adjusted(*[layout.margin * s for s in (1, 1, -1, -1)])
        painter.drawRoundedRect(area, layout.pad * 0.4, layout.pad * 0.4)
    if title.shadow:
        painter.setOpacity(title.shadow)
        painter.drawImage(0, 0, _shadow(title, layout))
        painter.setOpacity(1)
    if title.outline and letters:
        path = layout.path()
        width = 2 * title.outline * unit * sharpness
        pen = QPen(QColor(title.outline_color), width)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.strokePath(path, pen)
    if letters:
        _write(painter, layout, QColor(title.color))
    painter.end()
    image = image.convertToFormat(QImage.Format.Format_RGBA8888)
    data = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), -1)
    plane = data[:, : image.width() * 4].reshape(image.height(), image.width(), 4).copy()
    return Picture(planes=(plane,), natural=1 / sharpness)


class _Layout:
    def __init__(self, title: Title, unit: float):
        self.font = QFont(title.font) if title.font else QFont()
        self.font.setPixelSize(max(1, round(title.size * unit)))
        weight = title.weight or (700 if title.bold else 400)
        self.font.setWeight(QFont.Weight(round(weight / 100) * 100 or 100))
        self.font.setLetterSpacing(
            QFont.SpacingType.AbsoluteSpacing, title.spacing * title.size * unit
        )
        self.font.setItalic(title.italic)
        self.font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
        metrics = QFontMetricsF(self.font)
        lines = (title.text.upper() if title.upper else title.text).split("\n")
        step = metrics.lineSpacing() * title.leading
        after = title.spacing * title.size * unit  # l'écart après la dernière lettre ne compte pas
        widths = [metrics.horizontalAdvance(line) - after for line in lines]
        self.pad = title.size * unit * 0.3 if title.box else 0.0
        reach = title.size * unit * 0.25 if title.shadow else 0.0
        # Une italique dépasse un peu de sa largeur annoncée.
        self.margin = title.outline * unit + reach + title.size * unit * 0.12
        edge = self.margin + self.pad
        room = max(widths)
        self.width = max(2.0, room + 2 * edge)
        self.height = max(2.0, metrics.lineSpacing() + step * (len(lines) - 1) + 2 * edge)
        part = {"left": 0.0, "center": 0.5, "right": 1.0}[title.align]
        self.lines = [
            (line, QPointF(edge + (room - width) * part,
                           edge + metrics.ascent() + step * index))
            for index, (line, width) in enumerate(zip(lines, widths, strict=True))
        ]  # fmt: skip

    def path(self) -> QPainterPath:
        path = QPainterPath()
        for line, spot in self.lines:
            path.addText(spot, self.font, line)
        return path


@lru_cache(maxsize=64)
def layout_of(title: Title, unit: float) -> _Layout:
    return _Layout(title, unit)


def _blank(layout: _Layout) -> QImage:
    image = QImage(
        round(layout.width), round(layout.height), QImage.Format.Format_ARGB32_Premultiplied
    )
    image.fill(Qt.GlobalColor.transparent)
    return image


def _painter(image: QImage) -> QPainter:
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    return painter


def _write(painter: QPainter, layout: _Layout, color: QColor) -> None:
    painter.setFont(layout.font)
    painter.setPen(color)
    for line, spot in layout.lines:
        painter.drawText(spot, line)


def _shadow(title: Title, layout: _Layout) -> QImage:
    image = _blank(layout)
    painter = _painter(image)
    drop = layout.font.pixelSize() * 0.05
    painter.translate(drop, drop)
    _write(painter, layout, QColor("#000000"))
    painter.end()
    # Réduire puis agrandir revient à flouter, sans parcourir les pixels en Python.
    smooth = Qt.TransformationMode.SmoothTransformation
    ratio = max(1.0, layout.font.pixelSize() * 0.05)
    small = image.scaled(
        max(1, round(image.width() / ratio)),
        max(1, round(image.height() / ratio)),
        mode=smooth,
    )
    return small.scaled(image.size(), mode=smooth)


fonts.watchers += [draw_title.cache_clear, layout_of.cache_clear]
