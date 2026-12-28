"""Répartition des tâches entre ce PC, quand il est prêté, et ceux qui s'en servent."""

from __future__ import annotations

from PySide6.QtWidgets import QDialog, QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from ..server.duties import CLIENT, DUTIES, SERVER, Duties
from ..speech.transcript import data_folder
from .servers import FOLDER
from .widgets import Choice


class DutiesWindow(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Répartition des tâches")
        self._duties = Duties(data_folder() / FOLDER)
        self.choices: dict[str, Choice] = {}
        note = QLabel(
            "Ces réglages valent pour tous les PC qui calculent sur celui-ci, dès leur prochaine "
            "tâche.",
            objectName="quiet",
            wordWrap=True,
        )
        grid = QGridLayout()
        grid.setColumnStretch(0, 1)
        grid.setHorizontalSpacing(24)
        grid.setVerticalSpacing(2)
        for row, (name, duty) in enumerate(DUTIES.items()):
            choice = Choice()
            choice.addItem("Serveur", SERVER)
            choice.addItem("Client", CLIENT)
            choice.activated.connect(lambda _i, n=name: self._give(n))
            self.choices[name] = choice
            grid.addWidget(QLabel(duty.label), 3 * row, 0)
            grid.addWidget(choice, 3 * row, 1)
            grid.addWidget(QLabel(duty.advice, objectName="quiet", wordWrap=True), 3 * row + 1, 0)
            grid.setRowMinimumHeight(3 * row + 2, 12)
        self.reset = QPushButton("Tout confier au serveur", clicked=self._reset, autoDefault=False)
        close = QPushButton("Fermer", clicked=self.reject, autoDefault=False)
        buttons = QHBoxLayout()
        buttons.addWidget(self.reset)
        buttons.addStretch()
        buttons.addWidget(close)
        column = QVBoxLayout(self)
        column.setContentsMargins(18, 18, 18, 14)
        column.setSpacing(12)
        column.addWidget(note)
        column.addLayout(grid)
        column.addStretch()
        column.addLayout(buttons)
        self.setMinimumWidth(560)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh()
        self.resize(self.width(), self.layout().totalHeightForWidth(self.width()))

    def refresh(self) -> None:
        sides = self._duties.all()
        for name, choice in self.choices.items():
            choice.setCurrentIndex(choice.findData(sides[name]))
        self.reset.setEnabled(CLIENT in sides.values())

    def _give(self, name: str) -> None:
        self._duties.give(name, self.choices[name].currentData())
        self.refresh()

    def _reset(self) -> None:
        for name in DUTIES:
            self._duties.give(name, SERVER)
        self.refresh()
