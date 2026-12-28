"""Annonce d'une nouvelle version, et fenêtre pour l'installer."""

from __future__ import annotations

import threading
from collections.abc import Callable

from PySide6.QtCore import QObject, QSettings, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
)

from .. import __version__, update
from ..core.model import ProjectError
from .widgets import Check

_LOOKS = "updates/at_start"
_DAY = 24 * 3600 * 1000


def looks_at_start() -> bool:
    return str(QSettings().value(_LOOKS, "true")).lower() != "false"


def look_at_start(on: bool) -> None:
    QSettings().setValue(_LOOKS, "true" if on else "false")


class Updates(QObject):
    """Cherche et prépare les versions en arrière-plan."""

    changed = Signal()
    _told = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.release: update.Release | None = None
        self.busy = ""  # « look » ou « fetch »
        self.error = ""
        self.done = 0.0  # part déjà téléchargée
        self.after: Callable[[], None] | None = None  # à faire une fois l'application fermée
        self._stopped = False
        self._told.connect(self._take, Qt.ConnectionType.QueuedConnection)
        self._again = QTimer(self, interval=_DAY)
        self._again.timeout.connect(self.look)

    def start(self) -> None:
        """Au lancement, si le réglage le permet, puis chaque jour."""
        if looks_at_start():
            QTimer.singleShot(2000, self.look)
            self._again.start()

    def look(self) -> None:
        self._begin("look", lambda: {"release": update.look()})

    def install(self) -> None:
        release = self.release
        if release and release.url:
            self._begin("fetch", lambda: {"after": self._prepare(release)})

    def stop(self) -> None:
        self._stopped = True
        self._again.stop()

    def _prepare(self, release: update.Release) -> Callable[[], None] | None:
        last = 0.0

        def progress(part: float) -> None:
            nonlocal last
            if part - last >= 0.01 or part == 1:
                last = part
                self._tell({"done": part})

        file = update.fetch(release, progress, lambda: self._stopped)
        if file is None:
            return None
        if update.way() == update.SETUP:
            return lambda: update.launch_setup(file)
        fresh = update.prepare_folder(file, release.version)

        def finish() -> None:
            try:
                update.replace_folder(fresh)
            finally:
                update.relaunch()

        return finish

    def _begin(self, kind: str, work: Callable[[], dict]) -> None:
        if self.busy or self.after:
            return
        self.busy, self.error, self.done = kind, "", 0.0
        self.changed.emit()

        def run() -> None:
            try:
                self._tell({"busy": "", **work()})
            except ProjectError as error:
                self._tell({"busy": "", "error": str(error)})
            except Exception as error:  # la fenêtre ne doit pas attendre pour toujours
                self._tell({"busy": "", "error": f"Mise à jour impossible : {error}"})

        threading.Thread(target=run, daemon=True).start()

    def _tell(self, news: dict) -> None:
        try:
            self._told.emit(news)
        except RuntimeError:
            pass  # l'application vient de se fermer

    def _take(self, news: dict) -> None:
        for name, value in news.items():
            setattr(self, name, value)
        self.changed.emit()


class UpdateWindow(QDialog):
    def __init__(self, parent, updates: Updates, leave: Callable[[], bool]):
        """`leave` ferme l'application, ou renvoie False si l'utilisateur y renonce."""
        super().__init__(parent)
        self.setWindowTitle("Mises à jour")
        self.resize(520, 420)
        self._updates, self._leave = updates, leave
        self.title = QLabel(objectName="title", wordWrap=True)
        self.detail = QLabel(objectName="quiet", wordWrap=True)
        self.notes = QTextBrowser(openExternalLinks=True)
        self.bar = QProgressBar(maximum=100, textVisible=False)
        self.auto = Check("Chercher les mises à jour à chaque lancement de SimpleCut")
        self.auto.setChecked(looks_at_start())
        self.auto.toggled.connect(look_at_start)
        self.later = QPushButton("Fermer", clicked=self.reject)
        self.act = QPushButton(objectName="strong", clicked=self._act)
        for button in (self.later, self.act):
            button.setAutoDefault(False)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(self.later)
        row.addWidget(self.act)
        column = QVBoxLayout(self)
        column.setContentsMargins(18, 16, 18, 14)
        column.setSpacing(10)
        column.addWidget(self.title)
        column.addWidget(self.detail)
        column.addWidget(self.notes, 1)
        column.addStretch()
        column.addWidget(self.bar)
        column.addWidget(self.auto)
        column.addLayout(row)
        updates.changed.connect(self.refresh)
        self.refresh()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.auto.setChecked(looks_at_start())
        if not self._updates.release:
            self._updates.look()

    def refresh(self) -> None:
        state, release = self._updates, self._updates.release
        self.title.setText(
            f"SimpleCut {release.version} est disponible" if release else f"SimpleCut {__version__}"
        )
        self.notes.setVisible(bool(release))
        if release and self.notes.property("version") != release.version:
            self.notes.setProperty("version", release.version)
            self.notes.setMarkdown(release.notes)
        self.bar.setVisible(state.busy == "fetch")
        # Une fois tout reçu, les fichiers se mettent en place : durée inconnue.
        self.bar.setMaximum(100 if state.done < 1 else 0)
        self.bar.setValue(round(state.done * 100))
        if state.after:
            detail = "La mise à jour est prête. SimpleCut va se fermer puis se rouvrir."
        elif state.busy == "fetch":
            whole = release.size / 1e6
            detail = f"Téléchargement : {state.done * whole:.0f} sur {whole:.0f} Mo"
            detail = detail if state.done < 1 else "Préparation de la nouvelle version…"
        elif state.busy == "look":
            detail = "Recherche d'une nouvelle version…"
        elif state.error:
            detail = state.error
        elif release:
            detail = f"Version installée : {__version__}. Les projets et les réglages sont gardés."
        else:
            detail = "SimpleCut est à jour."
        self.detail.setText(detail)
        if state.after:
            text = "Redémarrer maintenant"
        elif release:
            text = "Installer et redémarrer" if release.url else "Ouvrir la page de téléchargement"
        else:
            text = "Chercher à nouveau"
        self.act.setText(text)
        self.act.setEnabled(not state.busy)

    def _act(self) -> None:
        state = self._updates
        if state.after:
            self._leave()
        elif not state.release:
            state.look()
        elif not state.release.url:
            QDesktopServices.openUrl(QUrl(update.PAGE))
        else:
            state.changed.connect(self._ready)
            state.install()

    def _ready(self) -> None:
        """Le téléchargement est fini : on redémarre, sauf si la fenêtre a été fermée."""
        state = self._updates
        if state.busy:
            return
        state.changed.disconnect(self._ready)
        if state.after and self.isVisible():
            self._leave()
