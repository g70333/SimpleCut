"""Envoi des rushs au serveur choisi, en arrière-plan, avant qu'un calcul n'en ait besoin."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QTimer, Signal

from ..core.made import is_made
from ..core.model import Media
from ..server.known import COMING, Server
from .estimator import write_job
from .servers import arguments, chosen, halt

_AGAIN = 120_000  # millisecondes avant de réessayer un envoi impossible


class Courier(QObject):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._paths: tuple[str, ...] = ()
        self._server: Server | None = None
        self._sent: set[tuple[str, str]] = set()  # serveur et fichier
        self._process: QProcess | None = None
        self._asked: list[str] = []
        self._job = self._file = ""
        self._text = ""
        self._again = QTimer(self, singleShot=True, interval=_AGAIN)
        self._again.timeout.connect(self._next)

    def follow(self, media: tuple[Media, ...]) -> None:
        """Les médias du projet ont peut-être changé."""
        paths = tuple(
            m.path
            for m in media
            if m.path and not is_made(m.path) and not os.path.basename(m.path).startswith(COMING)
        )
        if paths != self._paths:
            gone = self._file and self._file not in paths
            self._paths = paths
            if gone:
                self.stop()
            self._next()

    def refresh(self) -> None:
        """Le serveur choisi a peut-être changé."""
        if chosen() != self._server:
            self.stop()
            self._next()

    def state(self, path: str) -> str:
        """À écrire sous le nom d'un média, ou rien."""
        return self._text if path == self._file else ""

    def stop(self) -> None:
        self._again.stop()
        if self._process:
            halt(self._release(), self._server)
            self.changed.emit()

    def _next(self) -> None:
        if self._process:
            return
        self._server = chosen()
        if self._server is None:
            return
        rest = [p for p in self._paths if (self._server.seen, p) not in self._sent]
        if not rest:
            return
        self._again.stop()
        self._asked = list(dict.fromkeys(rest))
        self._job = write_job({"files": self._asked})
        self._process = QProcess(self)
        self._process.readyReadStandardOutput.connect(self._read)
        self._process.finished.connect(self._finished)
        self._process.errorOccurred.connect(self._crashed)
        self._process.start(sys.executable, arguments("media", self._job, self._server))

    def _release(self) -> QProcess:
        process, self._process = self._process, None
        process.finished.disconnect(self._finished)
        Path(self._job).unlink(missing_ok=True)
        self._file = self._text = ""
        return process

    def _read(self) -> None:
        while self._process and self._process.canReadLine():
            try:
                message = json.loads(bytes(self._process.readLine()))
            except ValueError:
                continue
            if "file" in message:
                self._file, self._text = message["file"], ""
            elif "sent" in message:
                self._sent.add((self._server.seen, message["sent"]))
                self._file = self._text = ""
            elif message.get("step") == "send" and 0 <= message["percent"] < 100:
                self._text = f"envoi {message['percent']} %"
        self.changed.emit()

    def _crashed(self, error) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._finished(1)

    def _finished(self, code: int, *_args) -> None:
        if self._process is None:
            return
        self._read()
        self._release().deleteLater()
        self.changed.emit()
        if code:  # injoignable, disque plein, ou envoi laissé au premier calcul : plus tard
            self._again.start()
        else:
            self._sent |= {(self._server.seen, path) for path in self._asked}
            self._next()
