"""Calculs par IA sur des clips, dans un autre processus : détourage, images intermédiaires."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, Signal

from ..core.model import Clip, Project
from ..matting import subject
from ..media import between
from .estimator import write_job
from .servers import STEPS, Server, arguments, chosen, halt

_STEPS = STEPS | {
    "modules": "Installation du module…",
    "model": "Téléchargement du modèle",
    "start": "Préparation du modèle…",
    "subject": "Détourage",
    "between": "Images intermédiaires",
}


class ClipRunner(QObject):
    KIND = ""  # la tâche, qui est aussi le nom de sa principale étape
    RESULT = ""  # où son dernier message met ce qu'elle a trouvé
    progressed = Signal(str)
    found = Signal(list, object)  # numéros des clips, et ce qui a été trouvé
    failed = Signal(str)
    ended = Signal()  # réussi, raté ou arrêté

    def __init__(self, parent=None):
        super().__init__(parent)
        self._process: QProcess | None = None
        self._clips: list[int] = []
        self._task: dict = {}
        self._path = ""
        self._server: Server | None = None
        self._message: dict = {}
        self._began: tuple[float, int] | None = None  # heure et pourcentage de départ
        self._loading = False  # tout est installé, le modèle démarre

    @property
    def busy(self) -> bool:
        return self._process is not None

    def _begin(self, clips: list[Clip], task: dict) -> None:
        self.stop()
        self._clips, self._task = [clip.id for clip in clips], task
        self._server = chosen()
        self._launch()

    def _launch(self) -> None:
        self._message, self._began, self._loading = {}, None, False
        self._path = write_job(self._task)
        self._process = QProcess(self)
        self._process.readyReadStandardOutput.connect(self._read)
        self._process.finished.connect(self._finished)
        self._process.errorOccurred.connect(self._crashed)
        self._process.start(sys.executable, arguments(self.KIND, self._path, self._server))
        self.progressed.emit(_STEPS["start"])

    def stop(self) -> None:
        if self.busy:
            process = self._release()
            halt(process, self._server)
            self.ended.emit()

    def _release(self) -> QProcess:
        process, self._process = self._process, None
        Path(self._path).unlink(missing_ok=True)
        return process

    def _read(self) -> None:
        while self._process and self._process.canReadLine():
            try:
                message = json.loads(bytes(self._process.readLine()))
            except ValueError:
                continue
            if "step" in message:
                self._loading |= message["step"] == "start"
                self.progressed.emit(self._told(message["step"], message["percent"]))
            else:
                self._message = message

    def _told(self, step: str, percent: int) -> str:
        text = _STEPS[step] + (f" : {percent} %" if percent >= 0 else "")
        if step != self.KIND:
            return text
        now = time.monotonic()
        self._began = self._began or (now, percent)
        began, first = self._began
        if percent > first and now - began > 3:
            text += f", encore {_lasting((now - began) * (100 - percent) / (percent - first))}"
        return text

    def _crashed(self, error) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._finished()

    def _finished(self, *_args) -> None:
        if self._process is None:
            return
        self._read()
        details = bytes(self._process.readAllStandardError()).decode(errors="replace").strip()
        self._release().deleteLater()
        if self.RESULT not in self._message and self._task["device"] == "auto":
            if (self._server or sys.platform == "win32") and self._loading:
                # Trop peu de mémoire vidéo ou un pilote ancien : le processeur est plus lent,
                # mais marche partout.
                self._task["device"] = "cpu"
                self._launch()
                return
        self.ended.emit()
        if self.RESULT in self._message:
            self.found.emit(self._clips, self._message[self.RESULT])
        else:
            reason = details.splitlines()[-1:] or ["le processus s'est arrêté"]
            what = _STEPS[self.KIND]
            self.failed.emit(self._message.get("error") or f"{what} : calcul arrêté, {reason[0]}")


class IsolateRunner(ClipRunner):
    """Trouve le masque de chaque fichier."""

    KIND, RESULT = "subject", "masks"

    def start(self, project: Project, clips: list[Clip], model: str) -> None:
        self._begin(clips, subject.job(project, clips, model))


class BetweenRunner(ClipRunner):
    """Trouve, pour chaque clip, sa vidéo d'images intermédiaires et son masque, ou rien."""

    KIND, RESULT = "between", "made"

    def start(self, project: Project, clips: list[Clip]) -> None:
        self._begin(clips, between.job(project, clips))


def _lasting(seconds: float) -> str:
    if seconds < 60:
        return "moins d'une minute"
    minutes = round(seconds / 60)
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60:02d}"
