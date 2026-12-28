"""Taille et durée estimées des exports, calculées dans un autre processus, et leurs textes."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from dataclasses import replace
from fractions import Fraction

from PySide6.QtCore import QObject, QProcess, QSettings, QTimer, Signal

from ..export.estimate import Guess
from .widgets import number


class Estimator(QObject):
    """Interroge un autre processus sur un export, et garde les réponses déjà connues."""

    # `Guess` ou None, message d'erreur, et vrai quand la réponse ne changera plus.
    changed = Signal(object, str, bool)

    def __init__(self, parent):
        super().__init__(parent)
        self._known: dict[str, Guess] = {}
        self._job: dict | None = None
        self._number = 0
        self._process: QProcess | None = None
        self._pause = QTimer(self, singleShot=True, interval=200)  # pendant qu'on règle encore
        self._pause.timeout.connect(self._send)

    def ask(self, job: dict) -> None:
        if job == self._job:
            return
        self._job = job
        self._number += 1  # les réponses à la demande précédente ne comptent plus
        guess = self._known.get(self._key())
        self._answer(guess, "", guess is not None)
        if guess is None:
            self._pause.start()

    def stop(self) -> None:
        self._pause.stop()
        self._job = None
        if self._process:
            process, self._process = self._process, None
            process.kill()
            process.waitForFinished(3000)
            process.deleteLater()

    def _answer(self, guess: Guess | None, error: str, final: bool) -> None:
        if guess:
            guess = replace(guess, seconds=guess.seconds * _habit(guess.encoder))
        self.changed.emit(guess, error, final)

    def _key(self) -> str:
        return json.dumps([self._job["settings"], self._job["project"]], sort_keys=True)

    def _send(self) -> None:
        if self._process is None:
            self._process = QProcess(self)
            self._process.setStandardErrorFile(QProcess.nullDevice())
            self._process.readyReadStandardOutput.connect(self._read)
            self._process.finished.connect(self._died)
            self._process.start(sys.executable, ["-m", "simplecut", "estimate-jobs"])
        # En ASCII : l'encodage de la console Windows n'y change rien.
        self._process.write(json.dumps([self._number, self._job]).encode("ascii") + b"\n")

    def _read(self) -> None:
        while self._process and self._process.canReadLine():
            try:
                message = json.loads(bytes(self._process.readLine()))
            except ValueError:
                continue
            if self._job is None or message.get("job") != self._number:
                continue
            guess, final = None, message.get("final", True)
            if "guess" in message:
                guess = Guess(**message["guess"])
                if final:
                    self._known[self._key()] = guess
            self._answer(guess, message.get("error", ""), final)

    def _died(self) -> None:
        if self._process is None:
            return
        self._process.deleteLater()
        self._process, self._job = None, None
        self.changed.emit(None, "le processus s'est arrêté", True)


def _habit(encoder: str) -> float:
    """Écart habituel, sur cet ordinateur, entre la durée réelle et la durée calculée."""
    return min(5.0, max(0.2, float(QSettings().value(f"export/pace/{encoder}", 1.0))))


def learn(guess: Guess, seconds: float) -> None:
    """Un export a pris `seconds` : les prochaines durées estimées en tiennent compte."""
    if seconds < 15:
        return  # trop court pour en tirer une leçon
    # Borné, car un ordinateur mis en veille pendant un export ne prouve rien.
    gap = min(2.0, max(0.5, seconds / guess.seconds))
    QSettings().setValue(f"export/pace/{guess.encoder}", _habit(guess.encoder) * (1 + gap) / 2)


def write_job(job: dict) -> str:
    with tempfile.NamedTemporaryFile(
        "w", suffix=".json", prefix="simplecut-", delete=False, encoding="utf-8"
    ) as file:
        json.dump(job, file)
    return file.name


def free_space(path: str) -> int | None:
    try:
        return shutil.disk_usage(os.path.dirname(os.path.abspath(path))).free
    except OSError:
        return None


def size_text(size: float) -> str:
    """Comme l'Explorateur de Windows : un Ko y vaut 1024 octets."""
    units = ["octets", "Ko", "Mo", "Go", "To"]
    while size >= 1000 and len(units) > 1:
        size /= 1024
        units.pop(0)
    return (f"{size:.3g}" if size < 100 else f"{size:.0f}").replace(".", ",") + f" {units[0]}"


def rate_text(rate: str) -> str:
    return f"{number(float(Fraction(rate)))} i/s"


def about_text(seconds: float) -> str:
    """Durée estimée, arrondie à ce qu'on en sait vraiment."""
    if seconds < 57:
        return f"environ {max(5, round(seconds / 5) * 5)} s"
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"environ {minutes} min"
    minutes = round(minutes / 10) * 10
    return f"environ {minutes // 60} h" + (f" {minutes % 60:02}" if minutes % 60 else "")


def duration_text(seconds: float) -> str:
    seconds = round(seconds)
    if seconds < 60:
        return f"{seconds} s"
    if seconds >= 3600:
        return f"{seconds // 3600} h {seconds % 3600 // 60:02} min"
    return f"{seconds // 60} min {seconds % 60:02} s"
