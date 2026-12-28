"""Enregistrement d'une voix par-dessus le montage."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QRectF, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..core.commands import Engine
from ..core.model import ProjectError
from ..playback import devices
from ..playback.devices import Device
from ..playback.player import Player
from ..playback.record import Recorder, microphones
from . import theme
from .timeline import timecode
from .widgets import Check, Choice

_FLOOR = -54.0
_COUNT = 3  # secondes de compte à rebours


class LevelBar(QWidget):
    """Niveau du micro. Les derniers décibels sont rouges : la voix y serait coupée."""

    def __init__(self):
        super().__init__(toolTip="Niveau du micro. Une voix normale arrive aux deux tiers")
        self.setFixedHeight(8)
        self._level = self._top = _FLOOR

    def show_level(self, peak: float) -> None:
        level = 20 * math.log10(peak) if peak > 1e-4 else _FLOOR
        self._level = max(_FLOOR, level, self._level - 1.5)
        self._top = max(self._level, self._top - 0.25)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        colors, area = theme.current, QRectF(self.rect())
        painter.setBrush(QColor(colors.raised))
        painter.drawRoundedRect(area, 4, 4)
        hot = self._level > -1
        painter.setBrush(QColor("#e5484d" if hot else colors.text))
        width = area.width() * (self._level - _FLOOR) / -_FLOOR
        painter.drawRoundedRect(QRectF(0, 0, width, area.height()), 4, 4)
        if self._top > _FLOOR + 1:
            painter.setBrush(QColor(colors.quiet))
            x = area.width() * (self._top - _FLOOR) / -_FLOOR
            painter.drawRect(QRectF(x - 2, 0, 2, area.height()))


class RecordWindow(QDialog):
    """Le montage défile à partir de la tête de lecture, et la voix se pose dessus."""

    marked = Signal(list)  # passage enregistré, en images
    _opened = Signal(object, str)  # micro prêt, ou raison

    def __init__(self, parent, engine: Engine, player: Player, folder: Callable[[], Path]):
        super().__init__(parent)
        self.setWindowTitle("Enregistrer une voix")
        self.setMinimumWidth(380)
        self._engine, self._player, self._folder = engine, player, folder
        self._recorder: Recorder | None = None
        self._path: Path | None = None
        self._start = 0  # image où la voix commence
        self._origin: float | None = None  # instant où le montage est parti
        self._rolling = False  # le montage défile avec la voix
        self._left = 0
        self.recording = False

        self.source = Choice()
        self.source.activated.connect(lambda _index: self._choose())
        self.level = LevelBar()
        self.hear = Check("Entendre le montage")
        self.hear.setToolTip("Avec un casque, sinon le micro l'enregistre aussi")
        self.count = Check("Compte à rebours")
        for check, name, usual in (
            (self.hear, "record/hear", True),
            (self.count, "record/count", True),
        ):
            check.setChecked(QSettings().value(name, usual, bool))
            check.toggled.connect(lambda on, name=name: QSettings().setValue(name, on))
        form = QFormLayout()
        form.setVerticalSpacing(10)
        form.addRow(QLabel("Micro", objectName="quiet"), self.source)
        form.addRow(QLabel("Niveau", objectName="quiet"), self.level)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignVCenter)
        self.status = QLabel(wordWrap=True)
        self.go = QPushButton("Enregistrer", objectName="strong", clicked=self.toggle)
        self.go.setAutoDefault(True)
        close = QPushButton("Fermer", clicked=self.reject)
        close.setAutoDefault(False)
        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(close)
        buttons.addWidget(self.go)
        column = QVBoxLayout(self)
        column.setContentsMargins(18, 18, 18, 14)
        column.setSpacing(12)
        column.addLayout(form)
        column.addWidget(self.hear)
        column.addWidget(self.count)
        column.addWidget(self.status)
        column.addStretch()
        column.addLayout(buttons)
        self._opened.connect(self._ready)
        self._timer = QTimer(self, interval=33)
        self._timer.timeout.connect(self._tick)
        self._counting = QTimer(self, interval=1000)
        self._counting.timeout.connect(self._count_down)
        self._generation = devices.generation
        self._watch = QTimer(self, interval=500)
        self._watch.timeout.connect(self._look)
        self._refresh()

    # --- Micro

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._list()
        self._watch.start()

    def _list(self) -> None:
        self._generation = devices.generation
        chosen = QSettings().value("record/microphone", "", str)
        self.source.clear()
        for microphone in microphones():
            self.source.addItem(microphone.name, microphone)
        self.source.setCurrentIndex(max(0, self.source.findText(chosen)))
        self.source.setEnabled(self.source.count() > 0)
        self._open()

    def _look(self) -> None:
        """Un micro branché ou débranché se voit aussitôt, sauf pendant un enregistrement."""
        if self.recording or self._counting.isActive():
            return
        if self._generation != devices.generation:
            self._list()
        elif devices.stale:
            self._release()  # la liste ne se refait que si aucun micro n'est ouvert

    def _choose(self) -> None:
        QSettings().setValue("record/microphone", self.source.currentText())
        self._open()

    def _open(self) -> None:
        """Ouvrir un micro prend du temps : cela se fait dans un thread."""
        self._release()
        microphone: Device | None = self.source.currentData()
        if microphone is None:
            self._refresh("Aucun micro branché")
            return
        self._refresh("Ouverture du micro…")

        def work() -> None:
            try:
                found, reason = Recorder(microphone), ""
            except ProjectError as error:
                found, reason = None, str(error)
            self._opened.emit((microphone, found), reason)

        threading.Thread(target=work, daemon=True).start()

    def _ready(self, found: tuple, reason: str) -> None:
        microphone, recorder = found
        if not self.isVisible() or self.source.currentData() != microphone or self._recorder:
            if recorder:
                recorder.close()  # la fenêtre s'est fermée, ou un autre micro a été choisi
            return
        self._recorder = recorder
        if recorder:
            self._timer.start()
        self._refresh(reason)

    def _release(self) -> None:
        self._timer.stop()
        recorder, self._recorder = self._recorder, None
        if recorder:
            recorder.close()
        self.level.show_level(0)

    def hideEvent(self, event) -> None:
        self._watch.stop()
        self.stop()
        self._release()
        super().hideEvent(event)

    # --- Enregistrement

    def toggle(self) -> None:
        if self.recording or self._counting.isActive():
            self.stop()
        elif self._recorder:
            self._player.pause()
            if self.count.isChecked():
                self._left = _COUNT + 1
                self._counting.start()
                self._count_down()
            else:
                self._begin()

    def _count_down(self) -> None:
        self._left -= 1
        if self._left:
            self._refresh(str(self._left))
        else:
            self._counting.stop()
            self._begin()

    def _begin(self) -> None:
        folder = self._folder()
        number = 1
        while (path := folder / f"Voix {number}.wav").exists():
            number += 1
        try:
            self._recorder.start(path)
        except ProjectError as error:
            self._refresh(str(error))
            return
        project = self._engine.project
        self._path, self._start, self._origin = path, self._player.frame, None
        self._rolling = self._start < project.duration
        if self._rolling:  # au-delà de la fin, la voix s'enregistre seule
            self._player.play()
            self._player.mute(not self.hear.isChecked())
        self.recording = True
        self._refresh()

    def _tick(self) -> None:
        recorder, player = self._recorder, self._player
        self.level.show_level(recorder.take_level())
        if not self.recording:
            if recorder.lost:
                self._release()
                self._refresh("Le micro ne répond plus")
            return
        if self._rolling:
            if player.playing:
                # Le son rejoint l'horloge en route : on retient l'heure donnée une fois calé.
                if self._origin is None or recorder.count < recorder.rate:
                    self._origin = player.began or self._origin
            elif player.frame < self._engine.project.duration:
                self.stop()  # mis en pause
                return
        if recorder.lost:
            self.stop()
            return
        passed = recorder.count / recorder.rate
        frames = round(passed * self._engine.project.fps)
        self.marked.emit([(self._start, self._start + frames)])
        self.status.setText(f"Enregistrement : {timecode(frames, self._engine.project.fps)}")

    def stop(self) -> None:
        """Finit l'enregistrement, et le pose sur la timeline."""
        self._counting.stop()
        if not self.recording:
            self._refresh()
            return
        self.recording = False
        recorder, player = self._recorder, self._player
        lost = recorder.failed or ("Le micro ne répond plus" if recorder.lost else "")
        if self._rolling and player.playing:
            player.pause()
        length, began = recorder.stop(), recorder.began
        self.marked.emit([])
        project = self._engine.project
        # Le micro a démarré un peu avant le montage : ce début ne se voit pas.
        early = self._origin - began if self._origin is not None and began is not None else 0.0
        start = self._start + max(0, round(-early * project.fps))
        early = min(max(0.0, early), length)
        frames = int((length - early) * project.fps)
        if frames < 1:
            self._path.unlink(missing_ok=True)
            self._refresh(lost or "Rien n'a été enregistré")
            return
        try:
            self._engine.run(
                "add_take",
                path=str(self._path),
                name=self._path.name,
                duration=str(round(length, 6)),
                start=start,
                source_in=str(round(early, 6)),
                length=frames,
            )
        except ProjectError as error:
            lost = str(error)
        player.seek(self._start)
        self._refresh(lost or f"{self._path.stem} est sur la timeline. Annuler la retire.")

    def _refresh(self, message: str = "") -> None:
        busy = self.recording or self._counting.isActive()
        self.go.setText("Arrêter" if busy else "Enregistrer")
        self.go.setEnabled(busy or self._recorder is not None)
        for widget in (self.source, self.hear, self.count):
            widget.setEnabled(not busy and (widget is not self.source or self.source.count() > 0))
        self.status.setText(message or "La voix se pose à la tête de lecture, sur la piste Voix.")
