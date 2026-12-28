"""Vumètre de la sortie, en décibels : une barre par voie."""

from __future__ import annotations

import math

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QWidget

from ..media.surround import LAYOUTS
from ..playback.player import Player
from . import theme

_FLOOR = -54.0


class Meter(QWidget):
    def __init__(self, player: Player):
        super().__init__()
        self._player = player
        self._levels: list[float] = []
        self._resize(2)
        timer = QTimer(self, interval=33)
        timer.timeout.connect(self._tick)
        timer.start()

    def _resize(self, count: int) -> None:
        self._levels = [_FLOOR] * count
        self._step = 7 if count == 2 else 5
        self.setFixedWidth(10 + count * self._step - 2)
        tip = "Niveau du son. Le haut s'allume en rouge si ça sature."
        if count > 2:
            tip += "\n" + ", ".join(speaker.label.lower() for speaker in LAYOUTS[count])
        self.setToolTip(tip)

    def _tick(self) -> None:
        peaks, levels = self._player.level, []
        if len(peaks) != len(self._levels):
            self._resize(len(peaks))
        for old, peak in zip(self._levels, peaks, strict=True):
            level = 20 * math.log10(peak) if peak > 1e-4 else _FLOOR
            levels.append(max(_FLOOR, level, old - 1.5))  # redescend doucement, se lit mieux
        if levels != self._levels:
            self._levels = levels
            self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setPen(Qt.PenStyle.NoPen)
        colors = theme.current
        height = self.height() - 8
        for index, level in enumerate(self._levels):
            x, width = 5 + index * self._step, self._step - 2
            painter.setBrush(QColor(colors.lane))
            painter.drawRect(QRectF(x, 4, width, height))
            part = min(1.0, (level - _FLOOR) / -_FLOOR)
            painter.setBrush(QColor(colors.text))
            painter.drawRect(QRectF(x, 4 + height * (1 - part), width, height * part))
            if level >= -0.1:
                painter.setBrush(QColor("#e5484d"))
                painter.drawRect(QRectF(x, 4, width, 5))
