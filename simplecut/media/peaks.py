"""Formes d'onde gardées sur le disque : celle d'un long rush demande de le lire en entier."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from .source import read_peaks

_FORMAT = 1


def place(path: str) -> Path:
    from ..speech.transcript import data_folder

    state = os.stat(path)
    parts = [os.path.abspath(path), state.st_size, state.st_mtime_ns, _FORMAT]
    name = hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:32]
    return data_folder() / "peaks" / f"{name}.npy"


def kept(path: str) -> np.ndarray | None:
    """Forme d'onde déjà calculée de ce fichier, s'il n'a pas changé depuis."""
    try:
        found = np.load(place(path), allow_pickle=False)
    except (OSError, ValueError, EOFError):
        return None
    return found if found.dtype == np.uint8 and found.ndim == 1 else None


def keep(target: Path, peaks: np.ndarray) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f"{target.stem}.{os.getpid()}.npy")
    try:
        np.save(partial, peaks)
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)


def run_task(path: str) -> int:
    """Dans un autre processus : range la forme d'onde d'un fichier, ici ou à `target`."""

    def send(**message) -> None:
        sys.stdout.write(json.dumps(message) + "\n")
        sys.stdout.flush()

    try:
        with open(path, encoding="utf-8") as file:
            task = json.load(file)
        target = Path(task["target"]) if "target" in task else place(task["path"])
        keep(target, read_peaks(task["path"]))
        send(peaks=True)
    except Exception as error:  # tout doit remonter
        send(error=str(error) or type(error).__name__)
        return 1
    return 0
