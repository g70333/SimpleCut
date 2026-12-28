"""Montage à plusieurs : rejoindre ou partager un montage, et voir qui y travaille."""

from __future__ import annotations

import threading

from PySide6.QtCore import QObject, QSettings, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..core.commands import Engine
from ..core.model import ProjectError
from ..server.known import Server, servers
from .servers import MISSING, Lending, authority
from .widgets import Choice

_PACE = 150  # millisecondes entre deux positions envoyées aux autres
_CHOSEN = "server/cowork"


class Cowork(QObject):
    """Le montage partagé en cours, s'il y en a un. Le réseau reste dans d'autres fils."""

    changed = Signal()
    joined = Signal(object, bool)  # session, et vrai si c'est le montage déjà ouvert ici
    ended = Signal(str)  # pourquoi, ou rien si on l'a quitté
    failed = Signal(str)
    listed = Signal(list)
    _told = Signal(object, str, object)  # session, sujet, valeur
    _done = Signal(object, object, str)  # suite, résultat, erreur

    def __init__(self, engine: Engine, position, parent=None):
        """`position` donne l'image montrée."""
        super().__init__(parent)
        self._engine, self._position = engine, position
        self.session = None
        self.people: list[dict] = []
        self.state = ""
        self.busy = False
        self._told.connect(self._hear)
        self._done.connect(self._continue)
        self._pace = QTimer(self, interval=_PACE)
        self._pace.timeout.connect(self._show_position)
        engine.subscribe(self._follow)

    def places(self) -> list[tuple[str, int]]:
        """Têtes de lecture des autres, dans la séquence ouverte ici."""
        view = self._engine.project.current
        return [(p["name"], p["frame"]) for p in self.people if p.get("view") == view]

    # --- Demandes

    def _work(self, action, then) -> None:
        self.busy = True
        self.changed.emit()

        def run() -> None:
            result, error = None, ""
            try:
                result = action()
            except ImportError:
                error = MISSING
            except Exception as problem:
                error = str(problem) or type(problem).__name__
            try:
                self._done.emit(then, result, error)
            except RuntimeError:
                pass  # application fermée entre-temps

        threading.Thread(target=run, daemon=True).start()

    def _continue(self, then, result, error: str) -> None:
        self.busy = False
        if error:
            self.failed.emit(error)
        else:
            then(result)
        self.changed.emit()

    def ask_list(self, server: Server) -> None:
        def action():
            from ..server.session import listed

            return listed(server)

        self._work(action, self.listed.emit)

    def share(self, server: Server, name: str) -> None:
        project = self._engine.project

        def action():
            from ..server.session import share

            return self._enter(server, share(server, name, project))

        def then(session) -> None:
            if self._engine.project is project:
                self._start(session, True)
            else:  # il a changé pendant la lecture des médias
                session.close()
                self.failed.emit("Le montage a changé pendant le partage : le rejoindre")

        self._work(action, then)

    def join(self, server: Server, number: str) -> None:
        self._work(lambda: self._enter(server, number), self._start)

    def withdraw(self, server: Server, number: str) -> None:
        def action():
            from ..server.session import withdraw

            withdraw(server, number)

        self._work(action, lambda _none: self.ask_list(server))

    def _enter(self, server: Server, number: str):
        from ..server.session import Session

        def tell(kind: str, value) -> None:
            try:
                self._told.emit(session, kind, value)
            except RuntimeError:
                pass

        session = Session(server, number, tell)
        session.enter()
        return session

    def _start(self, session, mine: bool = False) -> None:
        self.leave()
        self.joined.emit(session, mine)
        self.session, self.people, self.state = session, [], ""
        self._engine.join(session.room)
        session.start()
        self._pace.start()
        self._show_position()

    def leave(self, reason: str = "") -> None:
        if self.session:
            session, self.session = self.session, None
            session.close()
            self._pace.stop()
            self.people, self.state = [], ""
            if self._engine.room is session.room:
                self._engine.leave()
            self.ended.emit(reason)
            self.changed.emit()

    # --- Nouvelles

    def _follow(self, _project) -> None:
        if self.session and self._engine.room is not self.session.room:
            self.leave()  # un autre projet vient d'être ouvert

    def _show_position(self) -> None:
        if self.session:
            self.session.show(self._position(), self._engine.project.current)

    def _hear(self, session, kind: str, value) -> None:
        if session is not self.session:
            return
        if kind == "ops":
            if session.receive(value):
                self._engine.refresh()
            return
        if kind == "again":
            session.receive_all(value)
            self._engine.refresh()
        elif kind == "arrived":
            session.arrived(value)
            self._engine.refresh()
        elif kind == "people":
            self.people = value
        elif kind == "over":
            self.leave(value)
        else:
            self.state = value
        self.changed.emit()


class CoworkWindow(QDialog):
    def __init__(self, parent, cowork: Cowork, lending: Lending, open_servers, name, may_leave):
        """`name` donne celui du projet ouvert, et `may_leave` propose de l'enregistrer."""
        super().__init__(parent)
        self.setWindowTitle("Montage à plusieurs")
        self.setMinimumSize(430, 340)
        self._cowork, self._lending = cowork, lending
        self._name, self._may_leave = name, may_leave

        self.server = Choice()
        self.server.activated.connect(self._server_chosen)
        manage = QPushButton("Serveurs…", clicked=open_servers)
        top = QHBoxLayout()
        top.addWidget(self.server, 1)
        top.addWidget(manage)
        self.rooms = QListWidget(objectName="formats")
        self.rooms.itemSelectionChanged.connect(self._refresh_buttons)
        self.rooms.itemDoubleClicked.connect(lambda _item: self._join())
        self.share = QPushButton("Partager le montage ouvert", clicked=self._share)
        self.withdraw = QPushButton("Retirer", clicked=self._withdraw)
        self.withdraw.setToolTip("Ne plus partager ce montage")
        self.join = QPushButton("Rejoindre", objectName="strong", clicked=self._join)
        line = QHBoxLayout()
        line.addWidget(self.share)
        line.addStretch()
        line.addWidget(self.withdraw)
        line.addWidget(self.join)
        self._outside = QWidget()
        column = QVBoxLayout(self._outside)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(12)
        column.addLayout(top)
        column.addWidget(self.rooms, 1)
        column.addLayout(line)

        self.title = QLabel(objectName="title")
        self.present = QLabel(wordWrap=True)
        self.leave = QPushButton("Quitter le montage partagé", clicked=lambda: cowork.leave())
        self._inside = QWidget()
        column = QVBoxLayout(self._inside)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(12)
        column.addWidget(self.title)
        column.addWidget(self.present)
        column.addStretch()
        column.addWidget(self.leave, alignment=Qt.AlignmentFlag.AlignLeft)

        self.status = QLabel(objectName="quiet", wordWrap=True)
        for button in (manage, self.share, self.withdraw, self.join, self.leave):
            button.setAutoDefault(False)
        column = QVBoxLayout(self)
        column.setContentsMargins(18, 18, 18, 14)
        column.setSpacing(12)
        column.addWidget(self._outside, 1)
        column.addWidget(self._inside, 1)
        column.addWidget(self.status)
        cowork.changed.connect(self.refresh)
        cowork.listed.connect(self._show_rooms)
        cowork.failed.connect(self.status.setText)
        cowork.ended.connect(self._ended)
        lending.changed.connect(self._list_servers)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.status.clear()
        self._list_servers()
        self.refresh()

    # --- Serveur

    def _list_servers(self) -> None:
        if not self.isVisible():
            return
        before = self.server.currentData() or QSettings().value(_CHOSEN, "")
        self.server.clear()
        if self._lending.addresses:
            self.server.addItem("Ce PC", "own")
        for server in servers():
            self.server.addItem(server.name, server.seen)
        self.server.setCurrentIndex(max(0, self.server.findData(before)))
        if not self.server.count():
            self.rooms.clear()
            self.status.setText(
                "Il faut un serveur : dans « Serveurs », prêter ce PC ou ajouter celui d'un autre."
            )
        else:
            self._ask()
        self._refresh_buttons()

    def _server_chosen(self, _index: int) -> None:
        QSettings().setValue(_CHOSEN, self.server.currentData())
        self._ask()

    def _server(self) -> Server | None:
        chosen = self.server.currentData()
        if chosen != "own":
            return next((s for s in servers() if s.seen == chosen), None)
        try:
            from ..server.link import own

            port = int(self._lending.addresses[0].rpartition(":")[2])
            return own(authority(), port)
        except (ImportError, OSError, ProjectError, IndexError) as error:
            self.status.setText(str(error))
            return None

    def _ask(self) -> None:
        self.rooms.clear()
        if not self._cowork.session and (server := self._server()):
            self.status.setText("Connexion…")
            self._cowork.ask_list(server)

    def _show_rooms(self, rooms: list[dict]) -> None:
        self.rooms.clear()
        for room in rooms:
            people = ", ".join(room["people"]) or "personne en ce moment"
            item = QListWidgetItem(f"{room['name']}\n{people}")
            item.setData(Qt.ItemDataRole.UserRole, room)
            self.rooms.addItem(item)
        if rooms:
            self.rooms.setCurrentRow(0)
        self.status.setText("" if rooms else "Aucun montage partagé sur ce serveur.")

    # --- Actions

    def _room(self) -> dict | None:
        item = self.rooms.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def _join(self) -> None:
        room, server = self._room(), self._server()
        if room and server and not self._cowork.busy and self._may_leave():
            self.status.setText("Ouverture du montage…")
            self._cowork.join(server, room["id"])

    def _share(self) -> None:
        if server := self._server():
            self.status.setText("Lecture des médias…")
            self._cowork.share(server, self._name())

    def _withdraw(self) -> None:
        room, server = self._room(), self._server()
        if room and server:
            self._cowork.withdraw(server, room["id"])

    def _ended(self, reason: str) -> None:
        if self.isVisible():
            self._list_servers()
        if reason:
            self.status.setText(reason)

    # --- Affichage

    def _refresh_buttons(self) -> None:
        free, room = not self._cowork.busy, self._room()
        self.share.setEnabled(free and self.server.count() > 0)
        self.join.setEnabled(free and room is not None)
        self.withdraw.setVisible(bool(room and room["mine"]))
        self.withdraw.setEnabled(free)

    def refresh(self) -> None:
        cowork = self._cowork
        inside = cowork.session is not None
        self._outside.setVisible(not inside)
        self._inside.setVisible(inside)
        if inside:
            self.title.setText(cowork.session.name)
            names = ", ".join(p["name"] for p in cowork.people)
            self.present.setText(f"Avec {names}" if names else "Personne d'autre pour le moment.")
            self.status.setText(cowork.state)
        self._refresh_buttons()
