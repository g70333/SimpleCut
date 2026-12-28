"""Fabrication des proxies, un à la fois, dans un autre processus."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QSettings, Signal

from ..core.model import Media
from ..media import proxy
from .estimator import write_job
from .servers import arguments, chosen, halt

_KEY = "preview/proxies"


class Proxies(QObject):
    """Les proxies des médias du projet : ceux qui sont prêts, et ceux qui se préparent."""

    changed = Signal()
    failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.enabled = QSettings().value(_KEY, "true") == "true"
        self.ready: dict[str, str] = {}  # fichier d'origine, et son proxy
        self.waiting: dict[str, Media] = {}  # le premier est en cours
        self.percent, self.step = 0, ""
        self._server = None
        self._known: tuple = ()
        self._process: QProcess | None = None
        self._job = ""
        self._message: dict = {}

    @property
    def used(self) -> dict[str, str]:
        return self.ready if self.enabled else {}

    def enable(self, on: bool) -> None:
        self.enabled = on
        QSettings().setValue(_KEY, str(on).lower())
        self.changed.emit()

    def follow(self, media: tuple[Media, ...]) -> None:
        """Les médias du projet ont peut-être changé."""
        paths = tuple(m.path for m in media if proxy.suits(m))
        if paths == self._known:
            return
        self._known = paths
        self.ready = {path: found for path in paths if (found := proxy.find(path))}
        self.stop([path for path in self.waiting if path not in paths])
        self.changed.emit()

    def add(self, media: list[Media]) -> None:
        for one in media:
            if proxy.suits(one) and one.path not in self.ready:
                self.waiting.setdefault(one.path, one)
        self._next()
        self.changed.emit()

    def remove(self, paths: list[str]) -> None:
        self.ready = {path: found for path, found in self.ready.items() if path not in paths}
        self.changed.emit()  # l'aperçu lâche ces fichiers avant qu'on les efface
        for path in paths:
            proxy.remove(path)

    def stop(self, paths: list[str] | None = None) -> None:
        """Renonce à ces proxies, ou à tous."""
        paths = list(self.waiting) if paths is None else paths
        if self._process and next(iter(self.waiting)) in paths:
            process = self._release()
            number = process.processId()
            halt(process, self._server)
            self._clean(next(iter(self.waiting)), number)
        for path in paths:
            self.waiting.pop(path, None)
        self._next()
        self.changed.emit()

    def state(self, path: str) -> str:
        """À écrire sous le nom d'un média, ou rien."""
        if path in self.ready:
            return "proxy"
        if path not in self.waiting:
            return ""
        if next(iter(self.waiting)) != path or self.step == "queue":
            return "proxy en attente"
        if self.step == "send" and self.percent < 100:
            return f"envoi {self.percent} %"
        return "proxy…" if self.step else f"proxy {self.percent} %"

    @staticmethod
    def _clean(path: str, number: int) -> None:
        """Efface ce qu'un processus arrêté de force a laissé."""
        try:
            proxy.place(path).with_suffix(f".{number}.mp4").unlink(missing_ok=True)
        except OSError:
            pass

    def _next(self) -> None:
        if self._process or not self.waiting:
            return
        media = next(iter(self.waiting.values()))
        self.percent, self.step, self._message = 0, "", {}
        self._job = write_job({"path": media.path, "seconds": str(media.duration)})
        self._process = QProcess(self)
        self._process.readyReadStandardOutput.connect(self._read)
        self._process.finished.connect(self._finished)
        self._process.errorOccurred.connect(self._crashed)
        self._server = chosen()
        self._process.start(sys.executable, arguments("proxy", self._job, self._server))

    def _release(self) -> QProcess:
        process, self._process = self._process, None
        process.finished.disconnect(self._finished)
        Path(self._job).unlink(missing_ok=True)
        return process

    def _read(self) -> None:
        while self._process and self._process.canReadLine():
            try:
                message = json.loads(bytes(self._process.readLine()))
            except ValueError:
                continue
            if "step" in message:
                self.step, self.percent = message["step"], message["percent"]
                self.changed.emit()
            elif "percent" in message:
                self.step, self.percent = "", message["percent"]
                self.changed.emit()
            else:
                self._message = message

    def _crashed(self, error) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._finished()

    def _finished(self, *_args) -> None:
        if self._process is None:
            return
        self._read()
        details = bytes(self._process.readAllStandardError()).decode(errors="replace").strip()
        self._release().deleteLater()
        path = next(iter(self.waiting))
        media = self.waiting.pop(path)
        if found := self._message.get("proxy"):
            self.ready = self.ready | {path: found}
        else:
            reason = details.splitlines()[-1:] or ["le processus s'est arrêté"]
            reason = self._message.get("error") or reason[0]
            self.failed.emit(f"Proxy impossible pour {media.name} : {reason}")
        self._next()
        self.changed.emit()
