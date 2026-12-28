"""File d'attente des exports et des conversions, un seul à la fois.

Chaque tâche tourne dans un autre processus : le montage reste utilisable.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass

from PySide6.QtCore import QObject, QProcess, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..export.estimate import Guess
from ..export.formats import FORMATS
from ..export.job import Settings, discard, partial_path
from .estimator import about_text, duration_text, learn, size_text, write_job
from .icons import IconButton
from .servers import STEPS, Server, arguments, chosen, halt

WAITING, RUNNING, DONE, FAILED = "waiting", "running", "done", "failed"


@dataclass(eq=False)
class Task:
    job: dict
    guess: Guess | None = None
    state: str = WAITING
    done: int = 0
    total: int = 0
    text: str = "En attente"
    result: str = ""  # fichier ou dossier obtenu
    server: Server | None = None  # rien : sur ce PC
    lost: bool = False  # le serveur ne répond plus pour le moment

    def __post_init__(self):
        if self.server:
            self.text += f", sur {self.server.name}"
        elif self.guess:
            self.text += f", {about_text(self.guess.seconds)}"

    @property
    def output(self) -> str:
        return self.job["output"]

    @property
    def over(self) -> bool:
        return self.state in (DONE, FAILED)


class JobQueue(QObject):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.tasks: list[Task] = []
        self._process: QProcess | None = None
        self._job_path = self._partial = ""
        self._message: dict = {}
        self._started = 0.0

    @property
    def current(self) -> Task | None:
        return next((t for t in self.tasks if t.state == RUNNING), None)

    @property
    def busy(self) -> bool:
        return any(not t.over for t in self.tasks)

    @property
    def progress(self) -> float:
        """Avancée de ce qui a été demandé depuis que la file était vide, de 0 à 1."""
        parts = [1.0 if t.over else t.done / t.total if t.total else 0.0 for t in self.tasks]
        return sum(parts) / len(parts) if parts else 1.0

    def promised(self) -> set[str]:
        """Fichiers que les tâches restantes vont écrire."""
        return {t.output for t in self.tasks if not t.over}

    def add(self, jobs: list[dict], guesses: list[Guess | None]) -> None:
        """`guesses` : ce que chaque tâche devrait donner, si c'est connu."""
        if not self.busy:
            self.tasks = [t for t in self.tasks if t.state == FAILED]
        server = chosen()
        self.tasks += [Task(*p, server=server) for p in zip(jobs, guesses, strict=True)]
        self._next()
        self.changed.emit()

    def cancel(self, task: Task) -> None:
        """Retire une tâche. Celle qui tourne s'arrête et n'abandonne aucun fichier."""
        if task not in self.tasks:
            return
        if task.state == RUNNING:
            self._abandon(task)
        self.tasks.remove(task)
        self._next()
        self.changed.emit()

    def _abandon(self, task: Task) -> None:
        process, self._process = self._process, None
        process.finished.disconnect(self._finished)
        halt(process, task.server)
        if self._partial and task.server is None:
            discard(self._partial)
        os.unlink(self._job_path)

    def retry_here(self, task: Task) -> None:
        """Refait sur ce PC une tâche qu'un serveur n'a pas pu faire, ou dont on n'a plus de
        nouvelles."""
        place = self.tasks.index(task)
        if task.state == RUNNING:
            self._abandon(task)
        self.tasks[place] = Task(task.job, task.guess)
        self._next()
        self.changed.emit()

    def clear(self) -> None:
        """Oublie les tâches finies."""
        self.tasks = [t for t in self.tasks if not t.over]
        self.changed.emit()

    def close(self) -> None:
        for task in [t for t in self.tasks if t.state == WAITING]:
            self.tasks.remove(task)
        if self.current:
            self.cancel(self.current)

    def _next(self) -> None:
        task = next((t for t in self.tasks if t.state == WAITING), None)
        if task is None or self._process:
            return
        task.state, task.text = RUNNING, "Préparation…"
        self._job_path, self._partial, self._message = write_job(task.job), "", {}
        self._started = time.monotonic()
        self._process = QProcess(self)
        self._process.readyReadStandardOutput.connect(self._read)
        self._process.finished.connect(self._finished)
        self._process.started.connect(self._remember_partial)
        self._process.errorOccurred.connect(self._crashed)
        self._process.start(sys.executable, arguments("render", self._job_path, task.server))

    def _remember_partial(self) -> None:
        # Le numéro du processus n'est plus lisible une fois celui-ci arrêté.
        settings = Settings(**self.current.job["settings"])
        self._partial = partial_path(self.current.output, settings, self._process.processId())

    def _read(self) -> None:
        task = self.current
        while self._process and self._process.canReadLine():
            try:
                message = json.loads(bytes(self._process.readLine()))
            except ValueError:
                continue
            if "step" in message:
                share = f" : {message['percent']} %" if message["percent"] >= 0 else ""
                task.text = STEPS[message["step"]] + share
                task.lost = message["step"] == "lost"
                task.done, task.total = 0, 0
                self._started = time.monotonic()  # le temps restant ne compte que le calcul
            elif "done" in message:
                task.done, task.total = message["done"], message["total"]
                task.lost = False
                spent = time.monotonic() - self._started
                left = spent * (task.total - task.done) / max(1, task.done)
                task.text = f"{task.done * 100 // task.total} %, encore {duration_text(left)}"
            else:
                self._message = message
        self.changed.emit()

    def _crashed(self, error) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._finished()

    def _finished(self, *_args) -> None:
        if self._process is None:
            return
        self._read()
        task = self.current
        details = bytes(self._process.readAllStandardError()).decode(errors="replace").strip()
        self._process.deleteLater()
        self._process = None
        os.unlink(self._job_path)
        if result := self._message.get("result"):
            task.state, task.result = DONE, result["output"]
            spent, encoder = time.monotonic() - self._started, result["encoder"]
            weight = size_text(_weight(task.result))
            task.text = f"Terminé en {duration_text(spent)}, {weight}, avec {encoder}"
            if task.server:
                task.text = f"Terminé sur {task.server.name}, {weight}, avec {encoder}"
            elif task.guess and task.guess.encoder == encoder:
                learn(task.guess, spent)
        else:
            if self._partial:
                discard(self._partial)  # le processus a pu mourir sans faire le ménage
            task.state = FAILED
            reason = self._message.get("error") or details[-600:] or "le processus s'est arrêté"
            task.text = f"Impossible : {reason}"
        self._next()
        self.changed.emit()


def _weight(path: str) -> int:
    if os.path.isdir(path):
        return sum(entry.stat().st_size for entry in os.scandir(path))
    return os.path.getsize(path)


class _Row(QFrame):
    def __init__(self, queue: JobQueue, task: Task):
        super().__init__(objectName="panel")
        self._task = task
        name = QLabel(os.path.basename(task.output))
        name.setToolTip(task.output)
        self._kind = QLabel(FORMATS[task.job["settings"]["format"]].label, objectName="quiet")
        self._bar = QProgressBar()
        self._text = QLabel(objectName="quiet", wordWrap=True)
        self._folder = IconButton("folder", "Ouvrir le dossier")
        self._folder.clicked.connect(self._open_folder)
        self._again = IconButton("reset", "Recommencer sur ce PC")
        self._again.clicked.connect(lambda: queue.retry_here(task))
        self._remove = IconButton("close", "Annuler")
        self._remove.clicked.connect(lambda: queue.cancel(task))
        top = QHBoxLayout()
        top.addWidget(name)
        top.addWidget(self._kind)
        top.addStretch()
        top.addWidget(self._folder)
        top.addWidget(self._again)
        top.addWidget(self._remove)
        column = QVBoxLayout(self)
        column.setContentsMargins(12, 6, 8, 10)
        column.setSpacing(4)
        column.addLayout(top)
        column.addWidget(self._bar)
        column.addWidget(self._text)
        self.refresh()

    def refresh(self) -> None:
        task = self._task
        self._bar.setVisible(task.state == RUNNING)
        self._bar.setMaximum(max(1, task.total))
        self._bar.setValue(task.done)
        self._text.setText(task.text)
        self._folder.setVisible(task.state == DONE)
        self._again.setVisible(task.server is not None and (task.state == FAILED or task.lost))
        self._remove.setToolTip("Retirer de la liste" if task.over else "Annuler")

    def _open_folder(self) -> None:
        folder = os.path.dirname(self._task.result)
        QDesktopServices.openUrl(QUrl.fromLocalFile(folder))


class QueueWindow(QDialog):
    def __init__(self, parent, queue: JobQueue):
        super().__init__(parent)
        self.setWindowTitle("File d'attente")
        self.resize(560, 420)
        self._queue = queue
        self._rows: dict[Task, _Row] = {}
        self._empty = QLabel("Les exports et les conversions apparaissent ici.", objectName="quiet")
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        inside = QWidget()
        self._column = QVBoxLayout(inside)
        self._column.setContentsMargins(0, 0, 0, 0)
        self._column.setSpacing(8)
        self._column.addWidget(self._empty)
        self._column.addStretch()
        area = QScrollArea(widgetResizable=True)
        area.setWidget(inside)
        self._clear = QPushButton("Effacer les tâches finies", clicked=queue.clear)
        self._clear.setAutoDefault(False)
        close = QPushButton("Fermer", clicked=self.reject)
        buttons = QHBoxLayout()
        buttons.addWidget(self._clear)
        buttons.addStretch()
        buttons.addWidget(close)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.addWidget(area, 1)
        layout.addLayout(buttons)
        queue.changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        for task in [t for t in self._rows if t not in self._queue.tasks]:
            self._rows.pop(task).deleteLater()
        for task in self._queue.tasks:
            if task not in self._rows:
                self._rows[task] = _Row(self._queue, task)
                self._column.insertWidget(self._column.count() - 1, self._rows[task])
            self._rows[task].refresh()
        self._empty.setVisible(not self._rows)
        self._clear.setEnabled(any(t.over for t in self._queue.tasks))
