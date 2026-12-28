"""Montages et modèles connus de ce PC, pour l'écran d'accueil."""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass, replace
from pathlib import Path

from PySide6.QtCore import QObject, QSettings, QStandardPaths, Signal

from ..core.model import ProjectError
from ..core.storage import Glimpse, glimpse
from ..speech.transcript import data_folder

SUFFIX = ".scut"
MODEL, LAST = "model", "last"
_KNOWN = "projects/known"
_HIDDEN = "projects/hidden"
_MOST = 300


@dataclass(frozen=True)
class Entry:
    path: str
    changed: float  # date du fichier, 0 s'il est introuvable
    seen: Glimpse | None
    kind: str = ""  # MODEL, ou LAST pour le dernier montage ouvert

    @property
    def name(self) -> str:
        return Path(self.path).stem


def _kept(key: str) -> list[str]:
    try:
        paths = json.loads(str(QSettings().value(key, "[]")))
    except ValueError:
        return []
    return [p for p in paths if isinstance(p, str)] if isinstance(paths, list) else []


def _keep(key: str, paths: list[str]) -> None:
    QSettings().setValue(key, json.dumps(paths[:_MOST]))


def remember(path: str) -> None:
    """Ce projet vient d'être ouvert ou enregistré."""
    path = os.path.abspath(path)
    if Path(path).parent == models_folder().absolute():
        return  # un modèle a déjà sa place
    _keep(_KNOWN, [path, *(p for p in _kept(_KNOWN) if p != path)])
    if path in (hidden := _kept(_HIDDEN)):
        _keep(_HIDDEN, [p for p in hidden if p != path])


def forget(path: str) -> None:
    """Le retire de la liste, sans toucher au fichier."""
    _keep(_KNOWN, [p for p in _kept(_KNOWN) if p != path])
    _keep(_HIDDEN, [path, *(p for p in _kept(_HIDDEN) if p != path)])


def usual_folders() -> list[str]:
    places = QStandardPaths.StandardLocation
    return [
        QStandardPaths.writableLocation(place)
        for place in (places.DocumentsLocation, places.MoviesLocation, places.DesktopLocation)
    ]


def models_folder() -> Path:
    return data_folder() / "models-montage"


def model_path(name: str) -> Path:
    """Le fichier d'un modèle qui porte ce nom."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", name).strip(" .")
    if not name:
        raise ProjectError("Donner un nom au modèle")
    return models_folder() / (name + SUFFIX)


def _inside(folder: str | Path) -> list[str]:
    try:
        with os.scandir(folder) as entries:
            return [e.path for e in entries if e.name.lower().endswith(SUFFIX) and e.is_file()]
    except OSError:
        return []


class Shelf(QObject):
    """Cherche et lit les projets en arrière-plan : un disque lent ne bloque pas la fenêtre."""

    ready = Signal(object, object)  # montages du plus récent au plus ancien ; dernier et modèles

    def __init__(self, parent=None):
        super().__init__(parent)
        self._read: dict[tuple[str, float], Glimpse | None] = {}
        self._turn = 0

    def refresh(self) -> None:
        self._turn += 1
        known, hidden = _kept(_KNOWN), set(_kept(_HIDDEN))
        folders = dict.fromkeys([*usual_folders(), *(os.path.dirname(p) for p in known)])
        work = known, hidden, [f for f in folders if f], models_folder(), self._turn
        threading.Thread(target=self._look, args=work, daemon=True).start()

    def _look(self, known, hidden, folders, models, turn) -> None:
        found = dict.fromkeys(os.path.normpath(p) for p in known)
        for folder in folders:
            found |= dict.fromkeys(os.path.normpath(p) for p in _inside(folder))
        projects = [self._entry(path) for path in found if path not in hidden]
        projects.sort(key=lambda e: e.changed, reverse=True)
        entries = (replace(self._entry(path), kind=MODEL) for path in _inside(models))
        kept = sorted(entries, key=lambda e: e.name.casefold())
        openable = {e.path: e for e in projects if e.seen}
        last = next((openable[p] for p in map(os.path.normpath, known) if p in openable), None)
        if last:
            kept.insert(0, replace(last, kind=LAST))
        if turn == self._turn:
            try:
                self.ready.emit(projects, kept)
            except RuntimeError:
                pass  # l'application vient de se fermer

    def _entry(self, path: str) -> Entry:
        try:
            changed = os.path.getmtime(path)
        except OSError:
            return Entry(path, 0.0, None)
        key = path, changed
        if key not in self._read:
            try:
                self._read[key] = glimpse(path)
            except ProjectError:
                self._read[key] = None
        return Entry(path, changed, self._read[key])
