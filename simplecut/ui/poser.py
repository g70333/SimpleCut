"""Recherche des articulations d'un personnage, dans un autre processus."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QObject, QProcess, Signal

from .estimator import write_job
from .servers import arguments

_STEPS = {
    "modules": "Installation du module…",
    "model": "Téléchargement du modèle",
    "start": "Recherche des articulations…",
}


class PoseRunner(QObject):
    progressed = Signal(str)  # vide à la fin
    found = Signal(int, dict)  # numéro du clip, et place de chaque articulation
    failed = Signal(int, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._process: QProcess | None = None
        self._clip, self._files, self._message = 0, (), {}

    @property
    def busy(self) -> bool:
        return self._process is not None

    def start(self, clip_id: int, picture: np.ndarray) -> None:
        """`picture` : image RGBA du personnage détouré, de 0 à 1."""
        self.stop()
        with tempfile.NamedTemporaryFile(suffix=".png", prefix="simplecut-", delete=False) as file:
            Image.fromarray((picture * 255).round().astype(np.uint8), "RGBA").save(file, "PNG")
        self._clip, self._message = clip_id, {}
        self._files = file.name, write_job({"picture": file.name})
        self._process = QProcess(self)
        self._process.readyReadStandardOutput.connect(self._read)
        self._process.finished.connect(self._finished)
        self._process.errorOccurred.connect(self._crashed)
        self._process.start(sys.executable, arguments("pose", self._files[1], None))
        self.progressed.emit(_STEPS["start"])

    def stop(self) -> None:
        if self.busy:
            process = self._release()
            process.kill()
            process.waitForFinished(5000)
            process.deleteLater()

    def _release(self) -> QProcess:
        process, self._process = self._process, None
        for path in self._files:
            Path(path).unlink(missing_ok=True)
        self.progressed.emit("")
        return process

    def _read(self) -> None:
        while self._process and self._process.canReadLine():
            try:
                message = json.loads(bytes(self._process.readLine()))
            except ValueError:
                continue
            if "step" in message:
                percent = message["percent"]
                told = f" : {percent} %" if percent >= 0 else ""
                self.progressed.emit(_STEPS[message["step"]] + told)
            else:
                self._message = message

    def _crashed(self, error) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._finished()

    def _finished(self, *_args) -> None:
        if self._process is None:
            return
        self._read()
        self._release().deleteLater()
        if joints := self._message.get("joints"):
            self.found.emit(self._clip, joints)
        else:
            self.failed.emit(self._clip, self._message.get("error") or "Recherche interrompue")
