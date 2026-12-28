"""Sous la vitesse : ajoute à un ralenti les images qui lui manquent, ou les retire."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget

from ..core.model import Clip, Project
from ..matting.engine import missing
from ..media import between
from .servers import chosen
from .widgets import number


class BetweenBox(QWidget):
    wanted = Signal()
    dropped = Signal()
    stopped = Signal()

    def __init__(self):
        super().__init__()
        self._text = ""  # avancement du calcul en cours
        self._useful = self._made = self._fresh = False
        self._known: tuple = ()
        self.note = QLabel(objectName="quiet", wordWrap=True)
        self.make = _button("Calculer des images intermédiaires", self.wanted)
        self.make.setToolTip(
            "Au lieu de répéter ses images, le ralenti en montre de nouvelles, calculées par IA "
            "entre les vraies"
        )
        self.stop = _button("Arrêter le calcul", self.stopped)
        self.drop = _button("Retirer les images intermédiaires", self.dropped)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 4, 0, 0)
        column.setSpacing(6)
        for widget in (self.note, self.make, self.stop, self.drop):
            column.addWidget(widget)

    def show_clip(self, project: Project, clip: Clip) -> None:
        known = clip, project.neighbours(clip), project.fps
        if known != self._known:
            self._known = known
            self._useful = between.suits(project, clip)
            self._made = bool(clip.look.between)
            self._fresh = self._made and between.current(project, clip)
        self.refresh()

    def show_progress(self, text: str) -> None:
        """L'avancement du calcul, ou rien s'il n'y en a pas en cours."""
        self._text = text
        self.refresh()

    def refresh(self) -> None:
        busy = bool(self._text)
        if busy:
            note = self._text
        elif self._made and self._useful and not self._fresh:
            note = "La vitesse, la durée ou le détourage ont changé depuis le calcul des images."
        elif self._made:
            note = "Images intermédiaires en place."
        else:
            size = 0 if chosen() or not self._useful else missing("between")
            note = "Ce ralenti répète des images."
            if size:
                note += f" {number(round(size, 2))} Go à télécharger la première fois."
        self.note.setText(note)
        again = "Recalculer les images intermédiaires"
        self.make.setText(again if self._made else "Calculer des images intermédiaires")
        self.make.setVisible(self._useful and not self._fresh and not busy)
        self.stop.setVisible(busy)
        self.drop.setVisible(self._made and not busy)
        self.setVisible(busy or self._useful or self._made)


def _button(text: str, wanted: Signal) -> QPushButton:
    button = QPushButton(text)
    button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    button.clicked.connect(lambda: wanted.emit())
    return button
