"""Serveurs de calcul : où se font les tâches lourdes, et prêt de ce PC aux autres."""

from __future__ import annotations

import json
import sys
import threading

from PySide6.QtCore import QObject, QProcess, QSettings, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..core.model import ProjectError
from ..server.known import OWN, Server, find, forget, servers
from ..speech.transcript import data_folder
from .icons import IconButton
from .widgets import Check, Choice

STEPS = {
    "read": "Lecture des fichiers…",
    "send": "Envoi au serveur",
    "check": "Vérification sur le serveur",
    "queue": "En attente sur le serveur",
    "fetch": "Réception du résultat",
    "lost": "Serveur injoignable, nouvel essai…",
}
_CHOSEN = "server/chosen"
FOLDER = "server"
MISSING = "Module de chiffrement absent : relancer l'installation de SimpleCut"
_LOOK = 8000  # millisecondes entre deux recherches des serveurs connus
_GRACE = 15000  # millisecondes laissées à une tâche distante pour prévenir le serveur


def chosen() -> Server | None:
    """Le serveur qui fait les tâches lourdes, ou None pour ce PC."""
    return find(str(QSettings().value(_CHOSEN, "") or ""))


class _Chooser(QObject):
    changed = Signal()


_chooser = _Chooser()


def chooser() -> _Chooser:
    """Prévient quand un autre serveur est choisi."""
    return _chooser


def choose(seen: str) -> None:
    QSettings().setValue(_CHOSEN, seen)
    _chooser.changed.emit()
    for widget in QApplication.allWidgets():  # tous les menus montrent le même choix
        if isinstance(widget, ServerChoice):
            widget.refresh()


def arguments(kind: str, path: str, server: Server | None) -> list[str]:
    """Commande qui fait cette tâche, ici ou sur un serveur."""
    if server is None:
        return ["-m", "simplecut", f"{kind}-job", path]
    return ["-m", "simplecut", "server-job", kind, server.seen, path]


_leaving: set[QProcess] = set()


def halt(process: QProcess, server: Server | None) -> None:
    """Arrête une tâche. Distante, elle a un moment pour s'arrêter aussi là-bas."""
    if server is None or process.state() != QProcess.ProcessState.Running:
        process.kill()
        process.waitForFinished(5000)
        process.deleteLater()
        return
    process.setParent(None)
    _leaving.add(process)

    def gone(*_args) -> None:
        if process in _leaving:
            _leaving.discard(process)
            process.deleteLater()

    process.finished.connect(gone)
    process.closeWriteChannel()
    QTimer.singleShot(_GRACE, process, process.kill)


def settle() -> None:
    """Avant de quitter : attend un peu les tâches distantes que l'on vient d'arrêter."""
    for process in list(_leaving):
        if not process.waitForFinished(4000):
            process.kill()
            process.waitForFinished(1000)


def authority():
    """L'identité de ce PC quand il se prête."""
    from ..server.identity import Authority

    return Authority(data_folder() / FOLDER)


class ServerChoice(Choice):
    """Ce PC ou un serveur. Le même choix vaut pour toutes les tâches lourdes."""

    changed = Signal()

    def __init__(self):
        super().__init__()
        self.setToolTip("Où se font les calculs lourds")
        self.activated.connect(self._pick)
        self.refresh()

    @property
    def useful(self) -> bool:
        return self.count() > 1

    def refresh(self) -> None:
        now = chosen()
        self.clear()
        self.addItem("Ce PC", "")
        for server in servers():
            self.addItem(server.name, server.seen)
        self.setCurrentIndex(max(0, self.findData(now.seen if now else "")))

    def _pick(self, _index: int) -> None:
        choose(self.currentData())
        self.changed.emit()


class Lending(QObject):
    """Le serveur de ce PC, dans un autre processus, tant que l'application est ouverte."""

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._process: QProcess | None = None
        self.addresses: list[str] = []
        self.error = ""

    @property
    def on(self) -> bool:
        return self._process is not None

    def resume(self) -> None:
        if QSettings().value("server/lent", "") == "yes":
            self.start()

    def turn(self, on: bool) -> None:
        QSettings().setValue("server/lent", "yes" if on else "")
        self.start() if on else self.stop()

    def start(self) -> None:
        if self.on:
            return
        self.addresses, self.error = [], ""
        self._process = QProcess(self)
        self._process.readyReadStandardOutput.connect(self._read)
        self._process.finished.connect(self._ended)
        self._process.errorOccurred.connect(self._crashed)
        folder = str(data_folder() / FOLDER)
        self._process.start(sys.executable, ["-m", "simplecut", "serve", "--app", "--data", folder])
        self.changed.emit()

    def stop(self) -> None:
        if self.on:
            process, self._process = self._process, None
            process.closeWriteChannel()
            if not process.waitForFinished(4000):
                process.kill()
                process.waitForFinished(1000)
            process.deleteLater()
            self.addresses = []
            self.changed.emit()

    def _read(self) -> None:
        while self._process and self._process.canReadLine():
            try:
                message = json.loads(bytes(self._process.readLine()))
            except ValueError:
                continue
            self.addresses = message.get("addresses", [])
            self.error = message.get("error", "")
            self.changed.emit()

    def _crashed(self, error) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._ended()

    def _ended(self, *_args) -> None:
        if self._process is None:
            return
        self._read()
        details = bytes(self._process.readAllStandardError()).decode(errors="replace").strip()
        if "cryptography" in details:
            self.error = MISSING
        lines = details.splitlines()[-1:] or ["le serveur s'est arrêté"]
        self.error = self.error or f"Serveur arrêté : {lines[0]}"
        self._process.deleteLater()
        self._process, self.addresses = None, []
        self.changed.emit()


class ServersWindow(QDialog):
    changed = Signal()  # la liste ou le choix
    _paired = Signal(object, str)
    _seen = Signal(str, bool, str)  # serveur, s'il est là, et ce qu'il faut en dire

    def __init__(self, parent, lending: Lending):
        super().__init__(parent)
        self.setWindowTitle("Serveurs")
        self.setMinimumWidth(460)
        self._lending = lending
        self._busy = False

        self.choice = ServerChoice()
        self.choice.changed.connect(self.changed)
        self._known = QVBoxLayout()
        self._known.setSpacing(2)
        self.address = QLineEdit(placeholderText="192.168.1.20:7420")
        self.code = QLineEdit(placeholderText="Au premier ajout seulement")
        self.add = QPushButton("Ajouter", clicked=self._pair)
        self.status = QLabel(objectName="quiet", wordWrap=True)
        for field in (self.address, self.code):
            field.returnPressed.connect(self._pair)
            field.textChanged.connect(self._refresh_add)
        form = QFormLayout()
        form.setVerticalSpacing(10)
        form.addRow(QLabel("Calculer sur", objectName="quiet"), self.choice)
        form.addRow(self._known)
        form.addRow(QLabel("Adresse", objectName="quiet"), self.address)
        line = QHBoxLayout()
        line.addWidget(self.code, 1)
        line.addWidget(self.add)
        form.addRow(QLabel("Code", objectName="quiet"), line)

        self.lend = Check("Prêter ce PC aux autres tant que SimpleCut est ouvert")
        self.lend.clicked.connect(lending.turn)
        self.duties = QPushButton("Répartition des tâches…", clicked=self._open_duties)
        self.duties.setToolTip("Ce que ce PC calcule pour les autres, et ce qu'il leur laisse")
        self._duties = None
        self.where = QLabel(objectName="quiet", wordWrap=True)
        self.where.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.new_code = QPushButton("Afficher un code", clicked=self._show_code)
        self.shown_code = QLabel(objectName="time")
        self.shown_code.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        codes = QHBoxLayout()
        codes.addWidget(self.new_code)
        codes.addWidget(self.shown_code, 1)
        self.code_note = QLabel("Valable une fois, pendant dix minutes.", objectName="quiet")
        self._guests = QVBoxLayout()
        self._guests.setSpacing(2)

        close = QPushButton("Fermer", clicked=self.reject)
        for button in (self.add, self.new_code, self.duties, close):
            button.setAutoDefault(False)
        buttons = QHBoxLayout()
        buttons.addWidget(self.duties)
        buttons.addStretch()
        buttons.addWidget(close)
        column = QVBoxLayout(self)
        column.setContentsMargins(18, 18, 18, 14)
        column.setSpacing(12)
        column.addLayout(form)
        column.addWidget(self.status)
        column.addSpacing(8)
        column.addWidget(self.lend)
        column.addWidget(self.where)
        column.addLayout(codes)
        column.addWidget(self.code_note)
        column.addLayout(self._guests)
        column.addStretch()
        column.addLayout(buttons)
        self._paired.connect(self._pairing_over)
        lending.changed.connect(self.refresh)
        # Un PC peut être accepté pendant que la fenêtre est ouverte.
        self._watch = QTimer(self, interval=1500)
        self._watch.timeout.connect(self._refresh_guests)
        self._shown_guests: dict[str, str] | None = None
        self._states: dict[str, tuple[bool, str]] = {}
        self._looking: set[str] = set()
        self._rows: dict[str, _ServerRow] = {}
        self._seen.connect(self._state_found)
        self._look = QTimer(self, interval=_LOOK)
        self._look.timeout.connect(self._look_around)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.status.clear()
        self._hide_code()
        self.refresh()
        self._watch.start()
        self._look.start()
        self._look_around()

    def hideEvent(self, event) -> None:
        self._watch.stop()
        self._look.stop()
        super().hideEvent(event)

    def refresh(self) -> None:
        self.choice.refresh()
        now = chosen()
        self._rows = {
            s.seen: _ServerRow(s, s == now, self._states.get(s.seen), self._use, self._forget)
            for s in servers()
        }
        _fill(self._known, list(self._rows.values()))
        lending = self._lending
        self.lend.setChecked(lending.on)
        if lending.addresses:
            self.where.setText(f"Adresse de ce PC : {' ou '.join(lending.addresses)}")
        else:
            self.where.setText("Démarrage…" if lending.on else lending.error)
        self.where.setVisible(bool(self.where.text()))
        self.new_code.setVisible(bool(lending.addresses))
        self.duties.setVisible(lending.on)
        if not lending.addresses:
            self._hide_code()
        self._refresh_add()
        self._refresh_guests()

    def _refresh_add(self) -> None:
        typed = self.address.text().strip() and (self.code.text().strip() or servers())
        self.add.setEnabled(bool(typed) and not self._busy)

    # --- Serveurs dont ce PC se sert

    def _pair(self) -> None:
        if not self.add.isEnabled():
            return
        self._busy = True
        self.status.setText("Connexion…")
        self._refresh_add()
        address, code = self.address.text(), self.code.text()

        def work() -> None:
            try:
                from ..server.link import move, pair

                server, error = (pair(address, code) if code.strip() else move(address)), ""
            except ImportError:
                server, error = None, MISSING
            except Exception as problem:
                server, error = None, str(problem) or type(problem).__name__
            try:
                self._paired.emit(server, error)
            except RuntimeError:
                pass  # fenêtre détruite entre-temps

        threading.Thread(target=work, daemon=True).start()

    def _pairing_over(self, server: Server | None, error: str) -> None:
        self._busy = False
        self.status.setText(error or f"{server.name} est dans la liste.")
        if server:
            choose(server.seen)
            self.address.clear()
            self.code.clear()
            self.changed.emit()
        self.refresh()
        self._look_around()

    def _use(self, server: Server) -> None:
        choose(server.seen)
        self.refresh()
        self.changed.emit()

    def _look_around(self) -> None:
        """Demande à chaque serveur s'il est là, sans faire attendre la fenêtre."""

        def work(server: Server) -> None:
            try:
                from ..server.link import state

                found = state(server)
            except Exception:
                found = False, MISSING
            try:
                self._seen.emit(server.seen, *found)
            except RuntimeError:
                pass  # fenêtre détruite entre-temps

        for server in servers():
            if server.seen not in self._looking:
                self._looking.add(server.seen)
                threading.Thread(target=work, args=(server,), daemon=True).start()

    def _state_found(self, seen: str, there: bool, text: str) -> None:
        self._looking.discard(seen)
        self._states[seen] = there, text
        if row := self._rows.get(seen):
            row.show_state(there, text)

    def _forget(self, server: Server) -> None:
        forget(server)
        choose("")
        self.refresh()
        self.changed.emit()

    # --- PC qui se servent de celui-ci

    def _open_duties(self) -> None:
        from .duties import DutiesWindow

        self._duties = self._duties or DutiesWindow(self)
        self._duties.show()
        self._duties.raise_()

    def _show_code(self) -> None:
        try:
            self.shown_code.setText(authority().new_code())
            self.code_note.show()
        except (ImportError, OSError, ProjectError) as error:
            self.status.setText(str(error))

    def _hide_code(self) -> None:
        self.shown_code.clear()
        self.code_note.hide()

    def _refresh_guests(self) -> None:
        guests = {}
        if self._lending.addresses:
            found = authority().clients().items()
            guests = {number: name for number, name in found if name != OWN}
        if guests == self._shown_guests:
            return
        if self._shown_guests is not None and len(guests) > len(self._shown_guests):
            self._hide_code()  # il vient de servir
        self._shown_guests = guests
        _fill(self._guests, [
            _Entry(f"Accepté : {name}", "Ne plus accepter ce PC", lambda n=n: self._refuse(n))
            for n, name in guests.items()
        ])  # fmt: skip

    def _refuse(self, serial: str) -> None:
        authority().forget(serial)
        self._refresh_guests()


class _ServerRow(QWidget):
    """Un serveur connu : un clic le choisit pour calculer."""

    def __init__(self, server: Server, chosen: bool, state, use, forget):
        super().__init__()
        self.name = QPushButton(server.name, checkable=True, checked=chosen, autoDefault=False)
        self.name.setToolTip("Calculer sur ce serveur")
        self.name.clicked.connect(lambda: use(server))
        self.state = QLabel(objectName="quiet")
        remove = IconButton("close", "Oublier ce serveur")
        remove.clicked.connect(lambda: forget(server))
        line = QHBoxLayout(self)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(self.name)
        line.addWidget(QLabel(server.address, objectName="quiet"))
        line.addStretch()
        line.addWidget(self.state)
        line.addWidget(remove)
        self.show_state(*(state or (True, "Recherche…")))

    def show_state(self, there: bool, text: str) -> None:
        self.state.setText(text)
        self.name.setEnabled(there or self.name.isChecked())


class _Entry(QWidget):
    def __init__(self, text: str, tip: str, remove):
        super().__init__()
        line = QHBoxLayout(self)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(QLabel(text), 1)
        button = IconButton("close", tip)
        button.clicked.connect(remove)
        line.addWidget(button)


def _fill(column: QVBoxLayout, entries: list[QWidget]) -> None:
    while item := column.takeAt(0):
        item.widget().hide()
        item.widget().deleteLater()
    for entry in entries:
        column.addWidget(entry)
