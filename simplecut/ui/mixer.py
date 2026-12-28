"""Console de mixage : une tranche par piste son, celle de la sortie, et leurs effets."""

from __future__ import annotations

import math

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..core.model import AUDIO, STRIP_LIMITS, Project, Strip, Track
from ..playback.player import Player
from . import theme
from .icons import IconButton
from .rack import RackBox
from .room import SurroundBox

_LOW, _HIGH = STRIP_LIMITS["volume"]
_FRESH = {name: getattr(Strip(), name) for name in STRIP_LIMITS}
_MARKS = 12, 6, 0, -6, -12, -20, -30, -40


def _height(level: float) -> float:
    """Place d'un niveau, de 0 à 1 : serrée en bas, large autour de 0 dB."""
    return ((min(_HIGH, max(_LOW, level)) - _LOW) / (_HIGH - _LOW)) ** 1.8


class Fader(QWidget):
    """Curseur de volume, avec le niveau du son à côté. Double-clic : 0 dB."""

    changing = Signal(float)
    changed = Signal(float)

    def __init__(self, name: str):
        super().__init__(toolTip="Maj : plus fin. Double-clic : 0 dB")
        self.setAccessibleName(f"Volume : {name}")
        self.setMinimumSize(64, 90)
        self.value = 0.0
        self._levels = [_LOW, _LOW]
        self._held: tuple[float, float] | None = None  # souris et place au début du geste

    def show_value(self, value: float) -> None:
        if self._held is None and value != self.value:
            self.value = value
            self.update()

    def show_levels(self, peaks: tuple[float, ...]) -> None:
        levels = []
        if len(peaks) != len(self._levels):
            self._levels = [_LOW] * len(peaks)
        for old, peak in zip(self._levels, peaks, strict=True):
            level = 20 * math.log10(peak) if peak > 1e-4 else _LOW
            levels.append(max(_LOW, level, old - 1.5))
        if levels != self._levels:
            self._levels = levels
            self.update()

    def _area(self) -> QRectF:
        return QRectF(self.rect()).adjusted(0, 9, 0, -9)

    def _y(self, level: float) -> float:
        area = self._area()
        return area.bottom() - area.height() * _height(level)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._held = event.position().y(), _height(self.value)

    def mouseMoveEvent(self, event) -> None:
        if self._held is None:
            return
        fine = 0.2 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1
        y, place = self._held
        place += (y - event.position().y()) / self._area().height() * fine
        self._held = event.position().y(), place
        value = _LOW + (_HIGH - _LOW) * min(1, max(0, place)) ** (1 / 1.8)
        self.value = 0.0 if abs(value) < 0.25 and fine == 1 else round(value, 1)
        self.update()
        self.changing.emit(self.value)

    def mouseReleaseEvent(self, event) -> None:
        if self._held and event.button() == Qt.MouseButton.LeftButton:
            self._held = None
            self.changed.emit(self.value)

    def mouseDoubleClickEvent(self, event) -> None:
        self._held, self.value = None, 0.0
        self.update()
        self.changed.emit(0.0)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        colors, area = theme.current, self._area()
        font = painter.font()
        font.setPixelSize(9)
        painter.setFont(font)
        middle = self.width() / 2 - 6
        for mark in _MARKS:
            y = self._y(mark)
            painter.setPen(QPen(QColor(colors.border), 1))
            painter.drawLine(int(middle - 9), int(y), int(middle + 9), int(y))
            if area.height() > 130 or mark in (0, -12, -30):
                painter.setPen(QColor(colors.quiet))
                side = QRectF(0, y - 6, middle - 11, 12)
                painter.drawText(side, Qt.AlignmentFlag.AlignRight, f"{abs(mark)}")
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(colors.hover))
        painter.drawRoundedRect(QRectF(middle - 1.5, area.top(), 3, area.height()), 1.5, 1.5)
        for index, level in enumerate(self._levels):
            step, width = (7, 5) if len(self._levels) == 2 else (4, 3)
            x = middle + 15 + index * step
            painter.setBrush(QColor(colors.lane))
            painter.drawRect(QRectF(x, area.top(), width, area.height()))
            painter.setBrush(QColor(colors.text))
            top = self._y(min(0.0, level))
            painter.drawRect(QRectF(x, top, width, area.bottom() - top))
            if level > 0:
                painter.setBrush(QColor("#e5484d"))
                painter.drawRect(QRectF(x, self._y(level), width, self._y(0) - self._y(level)))
        knob = QRectF(middle - 10, self._y(self.value) - 6, 20, 12)
        painter.setBrush(QColor(colors.text))
        painter.setPen(QPen(QColor(colors.panel), 2))
        painter.drawRoundedRect(knob, 4, 4)
        painter.drawLine(knob.left() + 4, knob.center().y(), knob.right() - 4, knob.center().y())


class Pan(QWidget):
    """Balance entre la gauche et la droite. Double-clic : au centre."""

    changing = Signal(float)
    changed = Signal(float)

    def __init__(self, name: str):
        super().__init__()
        self.setAccessibleName(f"Gauche, droite : {name}")
        self.setFixedHeight(18)
        self.value, self._held = 0.0, False
        self._tell()

    def _tell(self) -> None:
        side = "à droite" if self.value > 0 else "à gauche"
        where = f"{abs(self.value) * 100:.0f} % {side}" if self.value else "au centre"
        self.setToolTip(f"Balance : {where}. Double-clic : au centre")

    def show_value(self, value: float) -> None:
        if not self._held and value != self.value:
            self.value = value
            self._tell()
            self.update()

    def _reach(self) -> float:
        return self.width() / 2 - 12

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._held = True
            self.mouseMoveEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._held:
            value = (event.position().x() - self.width() / 2) / self._reach()
            self.value = 0.0 if abs(value) < 0.07 else round(min(1, max(-1, value)), 2)
            self.update()
            self.changing.emit(self.value)

    def mouseReleaseEvent(self, event) -> None:
        if self._held:
            self._held = False
            self._tell()
            self.changed.emit(self.value)

    def mouseDoubleClickEvent(self, event) -> None:
        self._held, self.value = False, 0.0
        self.update()
        self.changed.emit(0.0)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        colors, center = theme.current, QRectF(self.rect()).center()
        reach = self._reach()
        painter.setPen(QPen(QColor(colors.hover), 3))
        painter.drawLine(center.x() - reach, center.y(), center.x() + reach, center.y())
        painter.setPen(QPen(QColor(colors.quiet), 3))
        painter.drawLine(center.x(), center.y(), center.x() + self.value * reach, center.y())
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(colors.text))
        painter.drawEllipse(QRectF(center.x() + self.value * reach - 5, center.y() - 5, 10, 10))


class StripView(QFrame):
    """Une tranche. `number` est celui de la piste, 0 pour la sortie."""

    changing = Signal(dict)
    changed = Signal(dict)
    tracked = Signal(dict)  # arguments de `set_track`
    chosen = Signal()

    def __init__(self, number: int, name: str):
        super().__init__(objectName="strip")
        self.number = number
        self.setFixedWidth(92)
        self.title = QLabel(name)
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.rack = QPushButton("Effets", objectName="small", checkable=True)
        self.rack.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.rack.setToolTip("Montrer les effets de cette tranche")
        self.rack.clicked.connect(self.chosen)
        self.pan, self.fader = Pan(name), Fader(name)
        self.box = QDoubleSpinBox(decimals=1, suffix=" dB")
        self.box.setRange(_LOW, _HIGH)
        self.box.setKeyboardTracking(False)
        self.box.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.box.setAccessibleName(f"Volume : {name}")
        self.box.valueChanged.connect(lambda value: self.changed.emit({"volume": value}))
        self.box.wheelEvent = lambda event: event.ignore()
        self.fader.changing.connect(self._sliding)
        self.fader.changed.connect(lambda value: self.changed.emit({"volume": value}))
        self.pan.changing.connect(lambda value: self.changing.emit({"pan": value}))
        self.pan.changed.connect(lambda value: self.changed.emit({"pan": value}))
        column = QVBoxLayout(self)
        column.setContentsMargins(6, 6, 6, 6)
        column.setSpacing(4)
        column.addWidget(self.title)
        column.addWidget(self.rack)
        column.addWidget(self.pan)
        column.addWidget(self.fader, 1)
        column.addWidget(self.box)
        self.mute = self.solo = None
        if number:
            self.title.setToolTip("Double-clic : renommer")
            self.title.mouseDoubleClickEvent = lambda _event: self._rename()
            self.mute = self._switch("M", "Couper la piste")
            self.solo = self._switch("S", "N'écouter que cette piste. L'export suit ce choix")
            self.mute.clicked.connect(lambda on: self.tracked.emit({"enabled": not on}))
            self.solo.clicked.connect(lambda on: self.tracked.emit({"solo": on}))
            line = QHBoxLayout()
            line.setSpacing(4)
            line.addWidget(self.mute)
            line.addWidget(self.solo)
            column.addLayout(line)
        else:  # à la place des boutons, pour que les curseurs restent à la même hauteur
            self.loudness = QLabel("– LUFS", objectName="quiet")
            self.loudness.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.loudness.setFixedHeight(self._switch("M", "").sizeHint().height())
            self.show_loudness(-math.inf, -math.inf)
            column.addWidget(self.loudness)

    def show_loudness(self, now: float, whole: float) -> None:
        def shown(value: float) -> str:
            return f"{value:.1f}".replace(".", ",").replace("-", "−") if value > -70 else "–"

        self.loudness.setText(f"{shown(now)} LUFS")
        self.loudness.setToolTip(
            f"Volume perçu des 3 dernières secondes. Depuis le début de la lecture : "
            f"{shown(whole)} LUFS. YouTube ramène les vidéos à −14"
        )

    @staticmethod
    def _switch(text: str, tip: str) -> QPushButton:
        button = QPushButton(text, objectName="switch", checkable=True, toolTip=tip)
        button.setAccessibleName(tip)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        return button

    def _sliding(self, value: float) -> None:
        self.box.blockSignals(True)
        self.box.setValue(value)
        self.box.blockSignals(False)
        self.changing.emit({"volume": value})

    def _rename(self) -> None:
        name, given = QInputDialog.getText(self, "Piste", "Nom :", text=self.title.text())
        if given:
            self.tracked.emit({"name": name})

    def mousePressEvent(self, event) -> None:
        self.chosen.emit()

    def show_strip(self, strip: Strip, name: str, track: Track | None, heard: bool) -> None:
        elide = Qt.TextElideMode.ElideRight
        self.title.setText(self.title.fontMetrics().elidedText(name, elide, 78))
        self.title.setEnabled(heard)
        self.fader.show_value(strip.volume)
        self.pan.show_value(strip.pan)
        self.box.blockSignals(True)
        self.box.setValue(strip.volume)
        self.box.blockSignals(False)
        count = sum(sound.on for sound in strip.sounds)
        self.rack.setText(f"{count} effet{'s' * (count > 1)}" if count else "Effets")
        if track:
            self.mute.setChecked(not track.enabled)
            self.solo.setChecked(track.solo)


def track_name(project: Project, track: Track) -> str:
    return track.name or f"Son {project.tracks_of(AUDIO).index(track) + 1}"


class Mixer(QWidget):
    changing = Signal(int, dict)  # piste, ou 0 pour la sortie, et réglages
    changed = Signal(int, dict)
    tracked = Signal(int, dict)
    added = Signal(int, str)
    chained = Signal(int, list)
    removed = Signal(int, int)
    moved = Signal(int, int, int)

    def __init__(self, player: Player):
        super().__init__()
        self._player = player
        self.chosen = 0
        self.strips: dict[int, StripView] = {}
        self._project: Project | None = None
        inside = QWidget()
        self._line = QHBoxLayout(inside)
        self._line.setContentsMargins(0, 0, 0, 0)
        self._line.setSpacing(6)
        self._line.addStretch()
        scroll = QScrollArea(widgetResizable=True, frameShape=QScrollArea.Shape.NoFrame)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(inside)
        self.rack = RackBox(keyed=False)
        self.rack.changing.connect(lambda values: self.changing.emit(self.chosen, values))
        self.rack.changed.connect(lambda values: self.changed.emit(self.chosen, values))
        self.rack.added.connect(lambda kind: self.added.emit(self.chosen, kind))
        self.rack.chained.connect(lambda chain: self.chained.emit(self.chosen, chain))
        self.rack.removed.connect(lambda sound: self.removed.emit(self.chosen, sound))
        self.rack.moved.connect(lambda sound, to: self.moved.emit(self.chosen, sound, to))
        self.around = SurroundBox()
        self.around.changing.connect(lambda values: self.changing.emit(self.chosen, values))
        self.around.changed.connect(lambda values: self.changed.emit(self.chosen, values))
        self._title = QLabel(objectName="title")
        reset = IconButton("reset", "Rétablir cette tranche, effets compris")
        reset.clicked.connect(lambda: self.changed.emit(self.chosen, _FRESH | {"sounds": []}))
        holder = QWidget()
        column = QVBoxLayout(holder)
        column.setContentsMargins(0, 0, 8, 0)
        column.addWidget(self.around)
        column.addWidget(self.rack)
        column.addStretch()
        effects = QScrollArea(widgetResizable=True, frameShape=QScrollArea.Shape.NoFrame)
        effects.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        effects.setWidget(holder)
        side = QWidget()
        side.setFixedWidth(300)
        column = QVBoxLayout(side)
        column.setContentsMargins(6, 0, 0, 0)
        head = QHBoxLayout()
        head.addWidget(self._title, 1)
        head.addWidget(reset)
        column.addLayout(head)
        column.addWidget(effects, 1)
        line = QHBoxLayout(self)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(scroll, 1)
        line.addWidget(side)
        self.setMinimumWidth(500)
        self._timer = QTimer(self, interval=33)
        self._timer.timeout.connect(self._tick)

    def showEvent(self, event) -> None:
        self._timer.start()

    def hideEvent(self, event) -> None:
        self._timer.stop()

    def _tick(self) -> None:
        levels = self._player.levels
        silent = (0.0,) * (self._project.speakers if self._project else 2)
        for number, strip in self.strips.items():
            strip.fader.show_levels(levels.get(number, silent))
        if heard := self._player.heard:  # à l'arrêt, le dernier volume reste affiché
            self.strips[0].show_loudness(*heard[1])

    def show_project(self, project: Project) -> None:
        self._project = project
        tracks = {t.id: t for t in project.tracks_of(AUDIO)}
        wanted = [*tracks, 0]
        if wanted != list(self.strips):
            for strip in self.strips.values():
                self._line.removeWidget(strip)
                strip.hide()
                strip.deleteLater()
            self.strips = {number: self._strip(number) for number in wanted}
            for place, strip in enumerate(self.strips.values()):
                self._line.insertWidget(place, strip)
        if self.chosen not in self.strips:
            self.chosen = 0
        for number, strip in self.strips.items():
            track = tracks.get(number)
            name = track_name(project, track) if track else "Sortie"
            heard = not track or number in project.playing
            strip.show_strip(track.strip if track else project.master, name, track, heard)
            strip.rack.setChecked(number == self.chosen)
            strip.setProperty("chosen", number == self.chosen)
            strip.style().unpolish(strip)
            strip.style().polish(strip)
            if number == self.chosen:
                self._title.setText(name)
        track = tracks.get(self.chosen)
        self.rack.show_strip(track.strip if track else project.master, self.chosen)
        self.around.setVisible(track is not None and project.speakers > 2)
        if track:
            self.around.show_strip(track.strip, project.speakers)

    def choose(self, number: int) -> None:
        self.chosen = number
        self.show_project(self._project)

    def _strip(self, number: int) -> StripView:
        strip = StripView(number, "Piste" if number else "Sortie")
        strip.changing.connect(lambda values: self.changing.emit(number, values))
        strip.changed.connect(lambda values: self.changed.emit(number, values))
        strip.tracked.connect(lambda values: self.tracked.emit(number, values))
        strip.chosen.connect(lambda: self.choose(number))
        return strip
