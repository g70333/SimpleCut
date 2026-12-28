"""Suivi d'un élément de l'image, calculé dans un autre processus."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, Signal

from ..core.model import Clip, Project, ProjectError, to_dict
from ..motion import follow
from ..motion.tracker import Spot
from .estimator import write_job
from .servers import STEPS, arguments, chosen, halt


@dataclass(frozen=True)
class Follow:
    """Un suivi demandé, et ce qui en recevra le mouvement."""

    project: Project  # au moment de la demande
    wanted: follow.Request
    followers: tuple[int, ...]
    zone: int  # zone du clip suivi, ou 0 si ce sont des clips qui suivent
    size: bool
    turn: bool

    def moves(self, project: Project, path: list[Spot]) -> list[list]:
        """Images clés à poser dans le projet, tel qu'il est devenu pendant la recherche."""
        known = {clip.id: clip for clip in project.clips}
        before, now = self.project.get_clip(self.wanted.clip), known.get(self.wanted.clip)
        if now is None or _passage(before) != _passage(now):
            raise ProjectError("Le clip suivi a changé pendant la recherche. Suivi abandonné.")
        clips = [known[i] for i in self.followers if i in known]
        if self.zone:
            clips = [c for c in clips if any(z.id == self.zone for z in c.look.zones)]
        if not clips:
            raise ProjectError("Ce qui devait suivre n'existe plus. Suivi abandonné.")
        return [
            move
            for clip in clips
            for move in follow.attached(
                project, clip, self.zone, self.wanted, path, self.size, self.turn
            )
        ]


def _passage(clip: Clip) -> Clip:
    """Ce qui décide des images montrées, sans les réglages."""
    blank = Clip(clip.id, clip.media_id, 0, clip.start, clip.length, clip.source_in)
    return replace(blank, speed=clip.speed, speed_end=clip.speed_end, ramp=clip.ramp)


def _told(percent: int) -> str:
    return f"Recherche du mouvement : {percent} %"


class FollowRunner(QObject):
    progressed = Signal(str)
    found = Signal(object, list)  # demande, et place de l'élément sur chaque image
    failed = Signal(str)
    ended = Signal()  # réussi, raté ou arrêté

    def __init__(self, parent=None):
        super().__init__(parent)
        self._process: QProcess | None = None
        self._asked: Follow | None = None
        self._path = ""
        self._server = None
        self._message: dict = {}

    @property
    def busy(self) -> bool:
        return self._process is not None

    def start(self, asked: Follow) -> None:
        self.stop()
        follow.check(asked.project, asked.wanted)
        self._asked, self._message = asked, {}
        self._path = write_job(follow.job(to_dict(asked.project), asked.wanted))
        self._process = QProcess(self)
        self._process.readyReadStandardOutput.connect(self._read)
        self._process.finished.connect(self._finished)
        self._process.errorOccurred.connect(self._crashed)
        self._server = chosen()
        self._process.start(sys.executable, arguments("follow", self._path, self._server))
        self.progressed.emit(_told(0))

    def stop(self) -> None:
        if self.busy:
            halt(self._release(), self._server)
            self.ended.emit()

    def _release(self) -> QProcess:
        process, self._process = self._process, None
        process.finished.disconnect(self._finished)
        Path(self._path).unlink(missing_ok=True)
        return process

    def _read(self) -> None:
        while self._process and self._process.canReadLine():
            try:
                message = json.loads(bytes(self._process.readLine()))
            except ValueError:
                continue
            if "step" in message:
                share = f" : {message['percent']} %" if message["percent"] >= 0 else ""
                self.progressed.emit(STEPS[message["step"]] + share)
            elif "percent" in message:
                self.progressed.emit(_told(message["percent"]))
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
        self.ended.emit()
        if "path" in self._message:
            self.found.emit(self._asked, [Spot(*spot) for spot in self._message["path"]])
        else:
            reason = details.splitlines()[-1:] or ["le processus s'est arrêté"]
            self.failed.emit(self._message.get("error") or f"Suivi impossible : {reason[0]}")
