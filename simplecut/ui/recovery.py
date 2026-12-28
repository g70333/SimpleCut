"""Copie de secours automatique : au pire, un plantage fait perdre 20 secondes de travail."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QLockFile, QStandardPaths, QTimer

from ..core.commands import Engine
from ..core.model import Project, ProjectError
from ..core.storage import load_with_original, save

_INTERVAL = 20_000


class Recovery:
    def __init__(self, engine: Engine, current_path, folder: Path | None = None):
        location = QStandardPaths.StandardLocation.AppLocalDataLocation
        self._folder = folder or Path(QStandardPaths.writableLocation(location)) / "recovery"
        self._folder.mkdir(parents=True, exist_ok=True)
        self._engine = engine
        self._current_path = current_path
        self._path = self._folder / f"{os.getpid()}.scut"
        self._lock = _lock(self._path)
        self._lock.tryLock(0)
        self._written: Project | None = None
        self._timer = QTimer(interval=_INTERVAL)
        self._timer.timeout.connect(self.write)
        self._timer.start()

    def write(self) -> None:
        project = self._engine.project
        if not self._engine.dirty:
            self._path.unlink(missing_ok=True)
            self._written = None
        elif project is not self._written:
            try:
                save(project, self._path, original=self._current_path())
                self._written = project
            except (ProjectError, OSError):
                pass  # disque plein, par exemple : on réessaiera au prochain passage

    def abandoned(self) -> list[Path]:
        """Copies laissées par des sessions qui ne se sont pas fermées normalement."""
        found = []
        for path in self._folder.glob("*.scut"):
            if path == self._path:
                continue
            lock = _lock(path)
            if lock.tryLock(0):  # verrou libre : l'autre session n'existe plus
                lock.unlock()
                found.append(path)
        return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)

    @staticmethod
    def read(path: Path) -> tuple[Project, str | None]:
        return load_with_original(path)

    def close(self) -> None:
        self._timer.stop()
        self._path.unlink(missing_ok=True)
        self._lock.unlock()


def _lock(path: Path) -> QLockFile:
    lock = QLockFile(str(path) + ".lock")
    lock.setStaleLockTime(0)  # périmé seulement si le processus a disparu
    return lock
