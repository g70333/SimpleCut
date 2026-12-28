"""Convertisseur : des fichiers, un format, et tout part dans la file d'attente."""

from __future__ import annotations

import os

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
)

from ..core.model import Media, ProjectError
from ..export.convert import conversion, output_for, read, refusal
from ..export.estimate import Guess
from .estimator import Estimator, about_text, free_space, rate_text, size_text
from .queue import JobQueue
from .servers import chosen
from .settings_form import SettingsForm


class Converter(QDialog):
    def __init__(self, parent, queue: JobQueue):
        super().__init__(parent)
        self.setWindowTitle("Convertir des fichiers")
        self.resize(1080, 600)
        self.setAcceptDrops(True)
        self._queue = queue
        self._files: list[Media] = []
        self._guesses: dict[str, Guess | str] = {}  # par chemin, ou raison d'un échec
        self._asked = ""

        add = QPushButton("Ajouter des fichiers", clicked=self._browse)
        self._remove = QPushButton("Retirer", clicked=self._remove_selected)
        self._list = QListWidget(objectName="formats")
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._list.itemSelectionChanged.connect(self._refresh_buttons)
        delete = QShortcut(QKeySequence(Qt.Key.Key_Delete), self._list)
        delete.setContext(Qt.ShortcutContext.WidgetShortcut)
        delete.activated.connect(self._remove_selected)
        self._hint = QLabel("Déposer ici des vidéos, des sons ou des photos.", objectName="quiet")
        self._hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        top = QHBoxLayout()
        top.addWidget(add, 1)
        top.addWidget(self._remove)
        left = QVBoxLayout()
        left.addLayout(top)
        left.addWidget(self._hint, 1)
        left.addWidget(self._list, 1)

        self.settings = SettingsForm("Comme l'original")
        self._folder = QLineEdit(placeholderText="À côté des originaux", clearButtonEnabled=True)
        choose = QPushButton("Parcourir…", clicked=self._choose_folder)
        row = QHBoxLayout()
        row.addWidget(self._folder)
        row.addWidget(choose)
        self._estimator = Estimator(self)
        self._estimator.changed.connect(self._guessed)
        self.settings.form.insertRow(0, "Dossier", row)
        self._weight, self._time = map(self.settings.add_text, ("Taille", "Durée"))
        self._status = QLabel(wordWrap=True)
        close = QPushButton("Fermer", clicked=self.reject)
        self._start = QPushButton(objectName="strong", clicked=self._begin)
        self._start.setDefault(True)
        for button in (add, self._remove, choose, close):
            button.setAutoDefault(False)
        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(close)
        buttons.addWidget(self._start)
        self.settings.side.addStretch()
        self.settings.side.addWidget(self._status)
        self.settings.side.addLayout(buttons)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(18)
        layout.addLayout(left, 2)
        layout.addWidget(self.settings, 5)
        self.settings.changed.connect(self._refresh)
        self._refresh()

    # --- Fichiers

    def clear(self) -> None:
        self._files = []
        self._refresh()

    def add_files(self, paths: list[str]) -> None:
        known, failed = {m.path for m in self._files}, []
        for path in paths:
            path = os.path.abspath(path)
            if path in known:
                continue
            try:
                self._files.append(read(path))
                known.add(path)
            except ProjectError:
                failed.append(os.path.basename(path))
        self._refresh()
        if failed:
            self._status.setText(f"Impossible à lire : {', '.join(failed)}")

    def _browse(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Ajouter des fichiers")
        self.add_files(paths)

    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Dossier de sortie", self._folder.text())
        if folder:
            self._folder.setText(folder)

    def _remove_selected(self) -> None:
        gone = {item.data(Qt.ItemDataRole.UserRole) for item in self._list.selectedItems()}
        self._files = [m for m in self._files if m.path not in gone]
        self._refresh()

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        self.add_files([u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()])

    # --- Affichage

    def _ready(self) -> list[Media]:
        return [m for m in self._files if not refusal(m, self.settings.kind)]

    def _refresh(self) -> None:
        self._status.clear()
        self._guesses = {}
        self._show_files()
        if self.isVisible():
            self._estimate()

    def _show_files(self) -> None:
        chosen = {item.data(Qt.ItemDataRole.UserRole) for item in self._list.selectedItems()}
        self._list.clear()
        for media in self._files:
            item = QListWidgetItem(f"{media.name}\n{self._describe(media)}")
            item.setData(Qt.ItemDataRole.UserRole, media.path)
            item.setToolTip(media.path)
            self._list.addItem(item)
            item.setSelected(media.path in chosen)
        self._list.setVisible(bool(self._files))
        self._hint.setVisible(not self._files)
        self._refresh_buttons()

    def _describe(self, media: Media) -> str:
        if reason := refusal(media, self.settings.kind):
            return f"Ignoré : {reason}"
        parts = []
        if media.has_video:
            parts.append(f"{media.width}×{media.height}")
        if media.fps:
            parts.append(rate_text(str(media.fps)))
        try:
            weight = size_text(os.path.getsize(media.path))
        except OSError:
            return "Fichier introuvable"
        guess = self._guesses.get(media.path)
        if isinstance(guess, str):
            return guess
        parts.append(f"{weight} → environ {size_text(guess.size)}" if guess else weight)
        return ", ".join(parts)

    def _refresh_buttons(self) -> None:
        count = len(self._ready())
        self._remove.setEnabled(bool(self._list.selectedItems()))
        self._start.setEnabled(count > 0)
        self._start.setText(f"Convertir {count} fichiers" if count > 1 else "Convertir")

    # --- Estimations, un fichier après l'autre

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._estimate()

    def hideEvent(self, event) -> None:
        self._estimator.stop()
        super().hideEvent(event)

    def _estimate(self) -> None:
        ready = self._ready()
        media = next((m for m in ready if m.path not in self._guesses), None)
        if media is None:
            self._estimator.stop()
            self._show_total()
            return
        self._weight.setText(f"Calcul en cours, {len(self._guesses)} sur {len(ready)}…")
        self._time.setText("–")
        self._asked = media.path
        try:
            output = f"{media.path}.{self.settings.kind.extension}"
            job = conversion(media, output, self.settings.settings())
        except ProjectError as error:
            self._guessed(None, str(error), True)
            return
        self._estimator.ask(job)

    def _guessed(self, guess: Guess | None, error: str, final: bool) -> None:
        if not final:
            return
        self._guesses[self._asked] = guess or f"Impossible : {error}"
        self._show_files()
        self._estimate()

    def _show_total(self) -> None:
        guesses = [g for g in self._guesses.values() if isinstance(g, Guess)]
        self._weight.setText("–")
        self._time.setText("–")
        if not guesses:
            return
        size = sum(g.size for g in guesses)
        text = f"Environ {size_text(size)} en tout"
        folder = self._folder.text().strip() or os.path.dirname(self._files[0].path)
        free = free_space(os.path.join(folder, "x"))
        if free is not None and size > free:
            text += f", mais il ne reste que {size_text(free)} sur ce disque"
        self._weight.setText(text)
        seconds = about_text(sum(g.seconds for g in guesses))
        server = chosen()
        self._time.setText(
            f"Celle du calcul sur {server.name}" if server else f"{seconds.capitalize()} en tout"
        )

    # --- Lancement

    def _begin(self) -> None:
        folder = self._folder.text().strip()
        if folder and not os.path.isdir(folder):
            self._status.setText("Ce dossier n'existe pas.")
            return
        kind, taken = self.settings.kind, self._queue.promised()
        jobs, guesses = [], []
        try:
            for media in self._ready():
                output = output_for(media.path, folder, kind, taken, media.is_image)
                taken.add(output)
                jobs.append(conversion(media, output, self.settings.settings()))
                guess = self._guesses.get(media.path)
                guesses.append(guess if isinstance(guess, Guess) else None)
        except (ProjectError, OSError) as error:
            self._status.setText(str(error))
            return
        QSettings().setValue("export/format", kind.key)
        self.hide()
        self._queue.add(jobs, guesses)
        self.accept()
