"""Mouvements de marionnette gardés sur ce PC, un fichier par mouvement."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from ..core.model import ProjectError
from ..core.motions import Motion
from ..speech.transcript import data_folder

_SUFFIX = ".json"


def _folder() -> Path:
    return data_folder() / "motions"


def names() -> list[str]:
    try:
        return sorted((p.stem for p in _folder().glob(f"*{_SUFFIX}")), key=str.casefold)
    except OSError:
        return []


def place(name: str) -> Path:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", name).strip(" .")
    if not name:
        raise ProjectError("Donner un nom au mouvement")
    return _folder() / (name + _SUFFIX)


def keep(name: str, motion: Motion) -> None:
    target = place(name)
    partial = target.with_suffix(".part")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        partial.write_text(json.dumps(motion, ensure_ascii=False), encoding="utf-8")
        os.replace(partial, target)
    except OSError as error:
        raise ProjectError(f"Enregistrement impossible : {error.strerror or error}") from error


def read(name: str) -> Motion:
    try:
        return json.loads(place(name).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ProjectError(f"Mouvement illisible : {name}") from error


def remove(name: str) -> None:
    place(name).unlink(missing_ok=True)
