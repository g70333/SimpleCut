"""Fenêtres qui partent de la parole : sous-titres automatiques, et silences à couper."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QProcess, QSettings, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from ..core.commands import Engine
from ..core.model import Clip, ProjectError
from ..script.api import Clip as Handle
from ..script.api import Session
from ..speech.captions import STYLES, cues, spoken, subtitle_track, to_srt, to_vtt
from ..speech.transcript import (
    LANGUAGES,
    MODELS,
    downloaded,
    has_nvidia,
    installed,
    recall,
)
from .estimator import write_job
from .servers import STEPS, Server, ServerChoice, arguments, chosen, halt
from .thumbnails import Thumbnails
from .widgets import Choice, number

_STEPS = STEPS | {
    "modules": "Installation des modules, plusieurs minutes…",
    "model": "Téléchargement du modèle",
    "speech": "Transcription",
}


class SpeechRunner(QObject):
    """Installe, télécharge et transcrit dans un autre processus."""

    progressed = Signal(str, int)  # étape, pourcentage ou -1
    finished = Signal(str)  # message d'erreur, vide si tout va bien

    def __init__(self, parent=None):
        super().__init__(parent)
        self.owner = None
        self._process: QProcess | None = None
        self._task: dict = {}
        self._path = ""
        self._server: Server | None = None
        self._message: dict = {}
        self._step = ""

    @property
    def busy(self) -> bool:
        return self._process is not None

    def start(self, files: list[str], model: str, language: str, owner=None) -> None:
        if not self.busy:
            self.owner = owner  # qui attend le résultat
            self._task = {"files": files, "model": model, "language": language, "device": "auto"}
            self._server = chosen()
            self._launch()

    def _launch(self) -> None:
        self._message, self._step, self._path = {}, "", write_job(self._task)
        self._process = QProcess(self)
        self._process.readyReadStandardOutput.connect(self._read)
        self._process.finished.connect(self._ended)
        self._process.errorOccurred.connect(self._crashed)
        self._process.start(sys.executable, arguments("speech", self._path, self._server))

    def stop(self) -> None:
        if self.busy:
            process = self._release()
            halt(process, self._server)
            self.finished.emit("Transcription arrêtée.")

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
            if "step" not in message:
                self._message = message
                continue
            self._step, count = message["step"], len(self._task["files"])
            text = _STEPS[self._step]
            if self._step == "speech" and count > 1:
                text += f", fichier {message['index'] + 1} sur {count}"
            self.progressed.emit(text, message["percent"])

    def _crashed(self, error) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._ended()

    def _ended(self, *_args) -> None:
        if self._process is None:
            return
        self._read()
        details = bytes(self._process.readAllStandardError()).decode(errors="replace").strip()
        self._release().deleteLater()
        if self._message.get("done"):
            self.finished.emit("")
            return
        if self._step == "speech" and self._task["device"] == "auto":
            # Une bibliothèque NVIDIA absente ou trop peu de mémoire vidéo arrête souvent le
            # processus sans prévenir. Le processeur est plus lent, mais marche partout.
            self._task["device"] = "cpu"
            self._launch()
            return
        error = self._message.get("error") or details[-600:] or "le processus s'est arrêté"
        self.finished.emit(f"Transcription impossible : {error}")


def download_note(model: str) -> str:
    """Ce que la première utilisation télécharge, et où se fait le calcul."""
    if server := chosen():
        return f"Le son est envoyé à {server.name}, qui le transcrit."
    size = 0 if downloaded(model) else MODELS[model].size
    if not installed():
        size += 1.5 if has_nvidia() and sys.platform == "win32" else 0.2
    text = "Tout se passe sur ce PC, aucun son n'est envoyé."
    if size:
        text += f"\nPremière utilisation : environ {number(round(size, 1))} Go à télécharger."
    return text


class SubtitleWindow(QDialog):
    def __init__(self, parent, engine: Engine, runner: SpeechRunner):
        super().__init__(parent)
        self.setWindowTitle("Sous-titres automatiques")
        self.setMinimumWidth(430)
        self._engine, self._runner = engine, runner
        self._placed: set[int] = set()  # sous-titres posés depuis l'ouverture

        settings = QSettings()
        self._language, self._model, self._style = Choice(), Choice(), Choice()
        for box, items, key, default in (
            (self._language, LANGUAGES, "speech/language", ""),
            (self._model, {k: self._describe(k) for k in MODELS}, "speech/model", "turbo"),
            (self._style, {k: s.label for k, s in STYLES.items()}, "speech/style", "sentences"),
        ):
            for value, label in items.items():
                box.addItem(label, value)
            box.setCurrentIndex(max(0, box.findData(settings.value(key, default))))
            box.activated.connect(
                lambda _i, box=box, key=key: QSettings().setValue(key, box.currentData())
            )
        self._model.activated.connect(self._refresh)
        self._size = QSpinBox(minimum=20, maximum=200)
        self._size.setValue(int(settings.value("speech/size", 54)))
        self._size.valueChanged.connect(lambda v: QSettings().setValue("speech/size", v))
        form = QFormLayout()
        form.setVerticalSpacing(10)
        for label, field in (
            ("Langue", self._language),
            ("Précision", self._model),
            ("Découpage", self._style),
            ("Taille", self._size),
        ):
            form.addRow(QLabel(label, objectName="quiet"), field)
        self._server = ServerChoice()
        self._server.changed.connect(self._refresh)
        form.addRow(QLabel("Calculer sur", objectName="quiet"), self._server)
        self._form = form
        self._note = QLabel(objectName="quiet", wordWrap=True)
        self._bar = QProgressBar(maximum=100)
        self._bar.hide()
        self._status = QLabel(wordWrap=True)
        self._export = QPushButton("Enregistrer en .srt", clicked=self._save)
        self._stop = QPushButton("Arrêter", clicked=runner.stop)
        self._go = QPushButton("Créer les sous-titres", objectName="strong", clicked=self.create)
        buttons = QHBoxLayout()
        buttons.addWidget(self._export)
        buttons.addStretch()
        buttons.addWidget(self._stop)
        buttons.addWidget(self._go)
        for button in (self._export, self._stop):
            button.setAutoDefault(False)
        column = QVBoxLayout(self)
        column.setContentsMargins(18, 18, 18, 14)
        column.setSpacing(12)
        column.addLayout(form)
        column.addWidget(self._note)
        column.addWidget(self._bar)
        column.addWidget(self._status)
        column.addStretch()
        column.addLayout(buttons)
        runner.progressed.connect(self._progress)
        runner.finished.connect(self._finished)
        engine.subscribe(lambda _project: self._refresh() if self.isVisible() else None)

    @staticmethod
    def _describe(model: str) -> str:
        return f"{MODELS[model].label} ({number(MODELS[model].size)} Go)"

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._status.clear()
        self._server.refresh()
        self._form.setRowVisible(self._server, self._server.useful)
        self._refresh()

    def _refresh(self) -> None:
        busy, model = self._runner.busy, self._model.currentData()
        self._note.setText(download_note(model))
        self._go.setEnabled(not busy and bool(spoken(self._engine.project)))
        self._stop.setVisible(busy)
        self._bar.setVisible(busy)
        self._export.setEnabled(bool(subtitle_track(self._engine.project)))

    # --- Création

    def _transcript(self, path: str):
        return recall(path, self._model.currentData(), self._language.currentData())

    def create(self) -> None:
        project = self._engine.project
        files = dict.fromkeys(project.source(c).path for c in spoken(project))
        missing = [path for path in files if self._transcript(path) is None]
        if absent := [path for path in missing if not os.path.exists(path)]:
            self._status.setText(f"Fichier source introuvable : {absent[0]}")
            return
        if not missing:
            self._place()
            return
        self._status.setText("Préparation…")
        self._bar.setMaximum(0)
        self._runner.start(
            missing, self._model.currentData(), self._language.currentData(), owner=self
        )
        self._refresh()

    def _progress(self, text: str, percent: int) -> None:
        self._status.setText(text)
        self._bar.setMaximum(0 if percent < 0 else 100)
        self._bar.setValue(max(0, percent))

    def _finished(self, error: str) -> None:
        self._refresh()
        if self._runner.owner is not self:
            return
        if error:
            self._status.setText(error)
        else:
            self._place()

    def _place(self) -> None:
        """Remplace les sous-titres précédents : on peut essayer plusieurs découpages."""
        project = self._engine.project
        before = {c.id for c in project.clips}
        found = cues(project, self._transcript, self._style.currentData())
        try:
            self._engine.run(
                "add_subtitles",
                cues=[[c.start, c.end, c.text] for c in found],
                replaced=sorted(self._placed & before),
                size=self._size.value(),
                outline=5,
            )
        except ProjectError as error:
            self._status.setText(str(error))
            return
        self._placed = {c.id for c in self._engine.project.clips} - before
        self._status.setText(f"{len(found)} sous-titres ajoutés. Chacun se modifie comme un titre.")

    def _save(self) -> None:
        project = self._engine.project
        path, _ = QFileDialog.getSaveFileName(
            self, "Enregistrer les sous-titres", "sous-titres.srt", "SubRip (*.srt);;WebVTT (*.vtt)"
        )
        if not path:
            return
        write = to_vtt if path.lower().endswith(".vtt") else to_srt
        try:
            Path(path).write_text(write(subtitle_track(project), project.fps), encoding="utf-8")
            self._status.setText(f"Enregistré : {path}")
        except OSError as error:
            self._status.setText(f"Enregistrement impossible : {error.strerror}")


class SilenceWindow(QDialog):
    """Montre sur la timeline ce qui sera retiré, avant de le faire."""

    marked = Signal(list)  # passages concernés, en images

    def __init__(self, parent, engine: Engine, thumbnails: Thumbnails, chosen):
        super().__init__(parent)
        self.setWindowTitle("Couper les silences")
        self.setMinimumWidth(360)
        self._engine, self._thumbnails, self._chosen = engine, thumbnails, chosen
        self._found: list[tuple[int, list[tuple[float, float]]]] = []
        form = QFormLayout()
        form.setVerticalSpacing(10)
        self._fields: dict[str, QDoubleSpinBox] = {}
        for name, label, suffix, low, high, step, default, tip in (
            (
                "level",
                "Seuil",
                " dB",
                -48,
                -10,
                1,
                -40,
                "En dessous de ce niveau, c'est un silence",
            ),
            ("shortest", "Durée minimale", " s", 0.1, 10, 0.1, 0.6, "Plus court, il est gardé"),
            ("margin", "Marge", " s", 0, 2, 0.05, 0.1, "Laissée avant et après la parole"),
        ):
            field = QDoubleSpinBox(suffix=suffix, decimals=2 if step < 1 else 0)
            field.setRange(low, high)
            field.setSingleStep(step)
            field.setValue(float(QSettings().value(f"silence/{name}", default)))
            field.setToolTip(tip)
            field.valueChanged.connect(lambda _value: self._later.start())
            self._fields[name] = field
            form.addRow(QLabel(label, objectName="quiet"), field)
        self._status = QLabel(wordWrap=True)
        self._go = QPushButton("Couper", objectName="strong", clicked=self.apply)
        close = QPushButton("Fermer", clicked=self.reject)
        close.setAutoDefault(False)
        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(close)
        buttons.addWidget(self._go)
        column = QVBoxLayout(self)
        column.setContentsMargins(18, 18, 18, 14)
        column.setSpacing(12)
        column.addLayout(form)
        column.addWidget(self._status)
        column.addStretch()
        column.addLayout(buttons)
        self._later = QTimer(self, singleShot=True, interval=120)
        self._later.timeout.connect(self.refresh)
        thumbnails.ready.connect(self._sound_ready, Qt.ConnectionType.QueuedConnection)
        self._waiting = False
        engine.subscribe(lambda _project: self._later.start() if self.isVisible() else None)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh()

    def hideEvent(self, event) -> None:
        self._later.stop()
        self.marked.emit([])
        super().hideEvent(event)

    def selection_changed(self) -> None:
        if self.isVisible():
            self._later.start()

    def _sound_ready(self) -> None:
        if self._waiting and self.isVisible():
            self._later.start()

    def _session(self) -> tuple[Session, list[Clip]] | None:
        """Moteur de travail et clips à traiter. Rien tant que le son n'est pas analysé."""
        project, clips, peaks = self._engine.project, self._chosen(), {}
        for clip in clips:
            media = project.source(clip)
            levels = self._thumbnails.peaks(media)
            if levels is None:
                return None
            peaks[media.path] = np.asarray(levels)
        session = Session(Engine(project))
        session.peaks = peaks
        return session, clips

    def refresh(self) -> None:
        self._found = []
        ready = self._session()
        self._waiting = ready is None
        if ready is None:
            self._status.setText("Analyse du son…")
        else:
            session, clips = ready
            values = {name: field.value() for name, field in self._fields.items()}
            for clip in clips:
                if passages := Handle(session, clip.id).silences(**values):
                    self._found.append((clip.id, passages))
            spans = [span for _clip, passages in self._found for span in passages]
            total = sum(end - start for start, end in spans)
            self._status.setText(
                f"{len(spans)} silences, {number(round(total, 1))} s à retirer"
                if spans
                else "Aucun silence avec ces réglages"
                if clips
                else "Aucun clip avec du son à traiter"
            )
            frames = session.frames
            self.marked.emit([(frames(a), frames(b)) for a, b in spans])
        self._go.setEnabled(bool(self._found))

    def apply(self) -> None:
        self._later.stop()
        self.refresh()
        ready = self._session()
        if ready is None or not self._found:
            return
        for name, field in self._fields.items():
            QSettings().setValue(f"silence/{name}", field.value())
        session, _clips = ready
        # De la fin au début : retirer un passage ne décale pas ceux qui restent à traiter.
        order = sorted(self._found, key=lambda f: f[1][0], reverse=True)
        try:
            for number_, passages in order:
                Handle(session, number_).remove(passages)
        except ProjectError as error:
            self._status.setText(str(error))
            return
        journal = session.engine.journal()
        self.hide()
        self._engine.adopt(session.engine.project, journal, "Couper les silences")
