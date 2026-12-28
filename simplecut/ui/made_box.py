"""Réglages d'un son fabriqué, dans l'inspecteur, et lecture d'un son à écouter seul."""

from __future__ import annotations

import random
import threading
from collections import deque
from contextlib import closing
from fractions import Fraction

import av
import numpy as np
from PySide6.QtCore import QObject, QSignalBlocker, Signal
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from ..core.made import MADE, MADE_LIMITS, defaults, is_made
from ..core.model import ProjectError
from ..media.made import stored
from ..media.source import SAMPLE_RATE, AudioReader, probe
from .icons import IconButton
from .rows import Field, Row
from .widgets import Choice

_LONGEST = 180  # secondes écoutées d'un long fichier
_FIELDS = {
    "length": Field("length", "", 1, " s", 2, 0.05, 60, log=True),
    "pitch": Field("pitch", "", 1, "", 1),
}


def samples(path: str) -> np.ndarray:
    """Le son en stéréo à 48 kHz. D'un long fichier, le début seulement."""
    if is_made(path):
        return np.fromfile(stored(path), np.float32, offset=44).reshape(-1, 2)
    length = min(_LONGEST, float(Fraction(probe(path)["duration"])))
    with closing(AudioReader(path)) as reader:
        return reader.read(0, max(1, round(length * SAMPLE_RATE)))


class SoundMaker(QObject):
    """Lit ou fabrique les sons dans un thread. Seul le dernier demandé est donné."""

    ready = Signal(str, object)  # fichier ou recette, échantillons
    failed = Signal(str)

    def __init__(self):
        super().__init__()
        self._asked: deque[str] = deque(maxlen=1)
        self._condition = threading.Condition()
        self._closing = False
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def ask(self, path: str) -> None:
        with self._condition:
            self._asked.append(path)
            self._condition.notify()

    def close(self) -> None:
        with self._condition:
            self._closing = True
            self._condition.notify()
        self._thread.join(5)

    def _work(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._asked or self._closing)
                if self._closing:
                    return
                path = self._asked.popleft()
            try:
                data = samples(path)
            except (OSError, ValueError, MemoryError, ProjectError, av.FFmpegError) as error:
                self.failed.emit(f"Son illisible : {error}")
                continue
            if not self._asked and not self._closing:
                self.ready.emit(path, data)


class MadeBox(QWidget):
    """La sorte du son, ses curseurs, et le hasard."""

    changed = Signal(dict)  # réglages, ou `kind`
    listened = Signal()

    def __init__(self):
        super().__init__()
        self.kind, self.settings = "", {}
        self.choice = Choice()
        for name, kind in MADE.items():
            self.choice.addItem(kind.label, name)
        self.choice.activated.connect(
            lambda _index: self.changed.emit({"kind": self.choice.currentData()})
        )
        self.play = IconButton("play", "Écouter")
        self.play.clicked.connect(self.listened)
        self.dice = IconButton("dice", "Tirer une autre variation")
        self.dice.clicked.connect(
            lambda: self.changed.emit({"variation": random.randint(1, MADE_LIMITS["variation"][1])})
        )
        self.reset = IconButton("reset", "Rétablir les réglages d'origine")
        self.reset.clicked.connect(lambda: self.changed.emit(defaults(self.kind)))
        head = QHBoxLayout()
        head.setSpacing(2)
        head.addWidget(self.choice, 1)
        for button in (self.play, self.dice, self.reset):  # `reset` peut être rangé ailleurs
            head.addWidget(button)
        self._column = QVBoxLayout(self)
        self._column.setContentsMargins(0, 0, 0, 0)
        self._column.setSpacing(2)
        self._column.addLayout(head)
        self.rows: dict[str, Row] = {}

    def show_made(self, kind: str, settings: dict) -> None:
        if kind != self.kind:
            self.kind = kind
            for row in self.rows.values():
                self._column.removeWidget(row)
                row.hide()
                row.deleteLater()
            start = defaults(kind)
            self.rows = {
                name: self._row(name, label, start[name])
                for name, label in MADE[kind].settings.items()
            }
            with QSignalBlocker(self.choice):
                self.choice.setCurrentIndex(self.choice.findData(kind))
            self.choice.setToolTip(MADE[kind].about)
        self.settings = dict(settings)
        for name, row in self.rows.items():
            row.show_value(settings[name])

    def _row(self, name: str, label: str, start: float) -> Row:
        row = Row(_FIELDS.get(name, Field(name, "")), MADE_LIMITS[name], start)
        row.rename(label)
        row.changed.connect(lambda name, value: self.changed.emit({name: value}))
        self._column.addWidget(row)
        return row
