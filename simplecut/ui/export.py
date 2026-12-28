"""Fenêtre d'export. Le rendu lui-même passe par la file d'attente."""

from __future__ import annotations

import os

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from ..core.model import Project, ProjectError
from ..export import outside
from ..export.estimate import Guess
from ..export.formats import CARDS, FORMATS, output_size
from ..export.job import describe
from .estimator import Estimator, about_text, free_space, size_text
from .queue import JobQueue
from .servers import chosen
from .settings_form import SettingsForm


class ExportDialog(QDialog):
    def __init__(self, parent, project: Project, suggestion: str, queue: JobQueue):
        super().__init__(parent)
        self.setWindowTitle("Exporter")
        self.resize(800, 580)
        self._project, self._queue = project, queue
        self.settings = SettingsForm("Comme le projet")
        self._path = QLineEdit(suggestion)
        browse = QPushButton("Parcourir…", clicked=self._browse)
        row = QHBoxLayout()
        row.addWidget(self._path)
        row.addWidget(browse)
        self._guess: Guess | None = None
        self._estimator = Estimator(self)
        self._estimator.changed.connect(self._show_guess)
        self.settings.form.insertRow(0, "Fichier", row)
        self._weight, self._time = map(self.settings.add_text, ("Taille", "Durée"))

        self._status = QLabel(wordWrap=True)
        start = QPushButton("Exporter", objectName="strong", clicked=self._begin)
        start.setDefault(True)
        close = QPushButton("Fermer", clicked=self.reject)
        for button in (browse, close):
            button.setAutoDefault(False)
        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(close)
        buttons.addWidget(start)
        self.settings.side.addStretch()
        self.settings.side.addWidget(self._status)
        self.settings.side.addLayout(buttons)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.addWidget(self.settings)

        self.settings.changed.connect(self._refresh)
        self.settings.set_source(project.width, project.height, str(project.fps), project.speakers)

    def _refresh(self) -> None:
        kind = self.settings.kind
        path = self._path.text()
        known = {f".{f.extension}" for f in FORMATS.values()}
        base, extension = os.path.splitext(path)
        if extension.lower() in known:
            path = base
        self._path.setText(f"{path}.{kind.extension}")
        self._status.clear()
        if self.isVisible():
            self._estimate()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._estimate()

    def hideEvent(self, event) -> None:
        self._estimator.stop()
        super().hideEvent(event)

    def _estimate(self) -> None:
        try:
            job = describe(self._project, self._path.text(), self.settings.settings())
        except ProjectError as error:
            self._estimator.stop()
            self._weight.setText(str(error))
            self._time.setText("–")
            return
        self._estimator.ask(job)

    def _show_guess(self, guess: Guess | None, error: str, final: bool) -> None:
        self._guess = guess if final else None
        self.settings.encoded_by(guess.encoder if guess else "", outside.NEEDED in error)
        if guess is None:
            self._weight.setText(f"Impossible à estimer : {error}" if error else "Calcul en cours…")
            self._time.setText("–")
            return
        text = f"Environ {size_text(guess.size)}" + ("" if final else " (calcul en cours)")
        free = free_space(self._path.text())
        if free is not None and guess.size > free:
            text += f", mais il ne reste que {size_text(free)} sur ce disque"
        self._weight.setText(text)
        self._time.setText(self._pace_text(guess))

    def _pace_text(self, guess: Guess) -> str:
        if server := chosen():
            return f"Celle du calcul sur {server.name}"
        text, kind = about_text(guess.seconds).capitalize(), self.settings.kind
        if not any(e in CARDS for e in kind.encoders):
            return text
        if guess.encoder in CARDS:
            return f"{text}, par la carte graphique"
        text += ", par le processeur"
        if guess.oversized:
            name, limit = next(CARDS[e] for e in kind.encoders if e in CARDS)
            text += f" : en {name}, la carte graphique s'arrête à {limit} pixels de côté"
            other, larger = CARDS["hevc_nvenc"]
            project, short_side = self._project, self.settings.settings().short_side
            if limit < max(output_size(project.width, project.height, short_side)) <= larger:
                text += f", contre {larger} en {other}"
        return text

    def _browse(self) -> None:
        kind = self.settings.kind
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Exporter vers",
            self._path.text(),
            f"{kind.label} (*.{kind.extension})",
            options=QFileDialog.Option.DontConfirmOverwrite,  # demandé au lancement
        )
        if path:
            self._path.setText(path)
            self._refresh()

    def _begin(self) -> None:
        if not self._path.text().strip():
            return
        self._refresh()
        path = os.path.abspath(self._path.text().strip())
        self._path.setText(path)
        if not os.path.isdir(os.path.dirname(path)):
            self._status.setText("Ce dossier n'existe pas.")
            return
        if path in self._queue.promised():
            self._status.setText("Un export vers ce fichier est déjà dans la file.")
            return
        kind = self.settings.kind
        if not kind.images and os.path.exists(path) and not self._confirm(path):
            return
        try:
            job = describe(self._project, path, self.settings.settings())
        except ProjectError as error:
            self._status.setText(str(error))
            return
        QSettings().setValue("export/format", kind.key)
        guess = self._guess
        self.hide()  # arrête aussi l'estimation : la machine est toute à l'export
        self._queue.add([job], [guess])
        self.accept()

    def _confirm(self, path: str) -> bool:
        question = f"« {os.path.basename(path)} » existe déjà. Le remplacer ?"
        return QMessageBox.question(self, "Exporter", question) == QMessageBox.StandardButton.Yes
