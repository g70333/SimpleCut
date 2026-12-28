"""Panneau de l'assistant : une discussion qui monte à la place de l'utilisateur."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QSettings, Qt, Signal
from PySide6.QtGui import QColor, QFont, QTextBlockFormat, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ..assist.agent import KEY
from ..assist.models import CLAUDE, LOCAL, installed, local_models
from ..core.commands import Engine
from ..core.model import ProjectError, from_dict, to_dict
from . import theme
from .estimator import write_job
from .widgets import Choice, number

_VAULT = "SimpleCut", "anthropic"
_STEPS = {
    "modules": "Installation des modules…",
    "model": "Téléchargement du modèle",
    "thinking": "Réflexion…",
}


def read_key() -> str:
    """Clé API, gardée par le système : le gestionnaire d'identification sous Windows."""
    if not installed():
        return ""
    import keyring
    from keyring.errors import KeyringError

    try:
        return keyring.get_password(*_VAULT) or ""
    except KeyringError:
        return ""


def write_key(key: str) -> None:
    import keyring
    from keyring.errors import KeyringError

    try:
        if key:
            keyring.set_password(*_VAULT, key)
        elif keyring.get_password(*_VAULT):
            keyring.delete_password(*_VAULT)
    except KeyringError as error:
        raise ProjectError("Le système n'a pas pu garder la clé") from error


def choice() -> tuple[str, str]:
    """Sorte de modèle, `claude`, `local` ou rien, et son nom."""
    settings = QSettings()
    kind = settings.value("assistant/kind", "")
    if kind == "claude":
        model = settings.value("assistant/claude", "")
        return kind, model if model in CLAUDE else next(iter(CLAUDE))
    if kind == "local":
        return kind, settings.value("assistant/local", "") or LOCAL
    return "", ""


class AssistantRunner(QObject):
    """Mène une demande dans un autre processus, et n'applique que son résultat final."""

    spoke = Signal(str)
    acted = Signal(str, bool)
    progressed = Signal(str, int)
    finished = Signal(str, dict)  # erreur, vide si tout va bien, et dernier message

    def __init__(self, parent=None):
        super().__init__(parent)
        self._process: QProcess | None = None
        self._path = ""
        self._message: dict = {}

    @property
    def busy(self) -> bool:
        return self._process is not None

    def start(self, task: dict, key: str = "") -> None:
        if self.busy:
            return
        self._message, self._path = {}, write_job(task)
        self._process = QProcess(self)
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert(KEY, key)
        self._process.setProcessEnvironment(environment)
        self._process.readyReadStandardOutput.connect(self._read)
        self._process.finished.connect(self._ended)
        self._process.errorOccurred.connect(self._crashed)
        self._process.start(sys.executable, ["-m", "simplecut", "assist-job", self._path])
        self._process.closeWriteChannel()

    def stop(self) -> None:
        if self.busy:
            process = self._release()
            process.kill()
            process.waitForFinished(5000)
            process.deleteLater()
            self.finished.emit("Demande arrêtée. Le montage n'a pas changé.", {})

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
            if "text" in message:
                self.spoke.emit(message["text"])
            elif "action" in message:
                self.acted.emit(message["action"], message["good"])
            elif "step" in message:
                self.progressed.emit(message["step"], message["percent"])
            else:
                self._message = message

    def _crashed(self, error) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._ended()

    def _ended(self, *_args) -> None:
        if self._process is None:
            return
        self._read()
        process, message = self._release(), self._message
        details = bytes(process.readAllStandardError()).decode(errors="replace").strip()
        process.deleteLater()
        if message and "error" not in message:
            self.finished.emit("", message)
        else:
            error = message.get("error") or details[-600:] or "L'assistant s'est arrêté"
            self.finished.emit(error, {})


class AssistantSettings(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Réglages de l'assistant")
        self.setMinimumWidth(460)
        kind, _model = choice()
        self.claude = QRadioButton("Claude, par Internet", checked=kind != "local")
        self.local = QRadioButton("Modèle local, avec Ollama", checked=kind == "local")
        group = QButtonGroup(self)
        self._pages = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)
        for button, page in ((self.claude, self._online()), (self.local, self._offline())):
            group.addButton(button)
            layout.addWidget(button)
            layout.addWidget(page)
            page.setVisible(button.isChecked())
            button.toggled.connect(page.setVisible)
        self._error = QLabel(objectName="quiet", wordWrap=True)
        layout.addWidget(self._error)
        layout.addStretch()
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(QPushButton("Annuler", clicked=self.reject, autoDefault=False))
        row.addWidget(QPushButton("Enregistrer", objectName="strong", clicked=self.save))
        layout.addLayout(row)

    def _online(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        form.setContentsMargins(24, 0, 0, 8)
        self.model = Choice()
        for name, offer in CLAUDE.items():
            self.model.addItem(offer.label, name)
        wanted = QSettings().value("assistant/claude", "")
        self.model.setCurrentIndex(max(0, self.model.findData(wanted)))
        self.key = QLineEdit(read_key(), echoMode=QLineEdit.EchoMode.Password)
        self.key.setPlaceholderText("sk-ant-…")
        form.addRow("Modèle", self.model)
        form.addRow("Clé API", self.key)
        note = QLabel(
            "La clé se crée sur <a href='https://platform.claude.com/keys/api-keys'>"
            "platform.claude.com</a>. Chaque demande est facturée sur ce compte, à part d'un "
            "abonnement Claude. La clé est gardée par le système.<br><br>Sont envoyés à "
            "Anthropic : la demande, les noms des médias, la description du montage et les "
            "transcriptions utiles. Les images et le son restent sur cet ordinateur.",
            objectName="quiet",
            wordWrap=True,
            openExternalLinks=True,
        )
        form.addRow(note)
        return page

    def _offline(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        form.setContentsMargins(24, 0, 0, 8)
        self.name = Choice(editable=True)
        try:
            known = local_models()
            state = ""
        except ProjectError:
            known, state = [], "Ollama n'est pas ouvert sur cet ordinateur. "
        self.name.addItems(list(dict.fromkeys([LOCAL, *known])))
        self.name.setCurrentText(QSettings().value("assistant/local", "") or LOCAL)
        form.addRow("Modèle", self.name)
        note = QLabel(
            f"{state}Il s'installe depuis <a href='https://ollama.com/download'>ollama.com</a>. "
            "Le modèle conseillé pèse environ 6,6 Go et se télécharge à la première demande. "
            "Gratuit, et rien ne quitte cet ordinateur.",
            objectName="quiet",
            wordWrap=True,
            openExternalLinks=True,
        )
        form.addRow(note)
        return page

    def save(self) -> None:
        settings, key = QSettings(), self.key.text().strip()
        if self.claude.isChecked():
            if not key:
                self._error.setText("Une clé API est nécessaire.")
                return
            settings.setValue("assistant/claude", self.model.currentData())
        else:
            name = self.name.currentText().strip()
            if not name:
                self._error.setText("Un nom de modèle est nécessaire.")
                return
            settings.setValue("assistant/local", name)
        try:
            if installed():
                write_key(key)
        except ProjectError as error:
            self._error.setText(str(error))
            return
        settings.setValue("assistant/kind", "claude" if self.claude.isChecked() else "local")
        self.accept()


class _Entry(QPlainTextEdit):
    """Entrée envoie, Maj + Entrée passe à la ligne."""

    sent = Signal()

    def keyPressEvent(self, event) -> None:
        enter = event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
        if enter and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.sent.emit()
        else:
            super().keyPressEvent(event)


class AssistantPanel(QWidget):
    """`situation` donne la sélection, la tête de lecture et le dossier du projet."""

    def __init__(self, engine: Engine, runner: AssistantRunner, situation):
        super().__init__()
        self._engine, self._runner, self._situation = engine, runner, situation
        self._history: list[dict] = []
        self._kind = ""  # les historiques de Claude et d'Ollama ne se mélangent pas
        self._before = None
        self._asked = self._key = ""
        self._cost = 0.0
        self._speaking = False

        self.talk = QTextBrowser(openLinks=False)
        self.entry = _Entry(placeholderText="Enlève les silences du premier clip")
        self.entry.setFixedHeight(68)
        self.entry.sent.connect(self.send)
        self._note = QLabel(objectName="quiet", wordWrap=True)
        self._new = QPushButton("Nouvelle", clicked=self.clear, toolTip="Oublier la discussion")
        self._set = QPushButton("Réglages", clicked=self.open_settings)
        self._stop = QPushButton("Arrêter", clicked=runner.stop)
        self._send = QPushButton("Envoyer", objectName="strong", clicked=self.send)
        row = QHBoxLayout()
        for button in (self._new, self._set):
            row.addWidget(button)
        row.addStretch()
        for button in (self._stop, self._send):
            row.addWidget(button)
        for button in (self._new, self._set, self._stop, self._send):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        column = QVBoxLayout(self)
        column.setContentsMargins(10, 4, 6, 8)
        column.addWidget(self.talk, 1)
        column.addWidget(self._note)
        column.addWidget(self.entry)
        column.addLayout(row)
        runner.spoke.connect(self._hear)
        runner.acted.connect(self._show_action)
        runner.progressed.connect(self._progress)
        runner.finished.connect(self._finished)
        self._refresh()
        self._rest()

    # --- Discussion

    def clear(self) -> None:
        self._history, self._cost = [], 0.0
        self.talk.clear()
        self._rest()

    def open_settings(self) -> bool:
        window = AssistantSettings(self)
        done = window.exec() == QDialog.DialogCode.Accepted
        if done:
            self._key = window.key.text().strip()
            if choice()[0] != self._kind and self._history:
                self.clear()
            self._rest()
        window.deleteLater()
        return done

    def send(self) -> None:
        text = self.entry.toPlainText().strip()
        if not text or self._runner.busy:
            return
        if not choice()[0] and not self.open_settings():
            return
        kind, model = choice()
        key = (self._key or read_key()) if kind == "claude" else ""
        if kind == "claude" and not key:
            self._note.setText("La clé API manque. Elle se donne dans les réglages.")
            return
        selection, frame, _folder = self._situation()
        self._before, self._asked, self._kind = self._engine.project, text, kind
        self._write(text, bold=True, right=True)
        self.entry.clear()
        task = {
            "kind": kind,
            "model": model,
            "text": text,
            "history": self._history,
            "project": to_dict(self._before),
            "selection": selection,
            "frame": frame,
        }
        self._runner.start(task, key)
        self._note.setText("Préparation…")
        self._refresh()

    def _write(self, text: str, bold=False, right=False, quiet=False) -> None:
        """Ouvre un paragraphe. Le texte reste du texte : aucune balise n'y est lue."""
        self._speaking = False
        block, look = QTextBlockFormat(), QTextCharFormat()
        block.setAlignment(Qt.AlignmentFlag.AlignRight if right else Qt.AlignmentFlag.AlignLeft)
        block.setTopMargin(14 if right else 3)
        block.setBottomMargin(6 if right else 3)
        look.setForeground(QColor(theme.current.quiet if quiet else theme.current.text))
        if bold:
            look.setFontWeight(QFont.Weight.DemiBold)
        cursor = QTextCursor(self.talk.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if self.talk.document().isEmpty():
            cursor.setBlockFormat(block)
            cursor.setBlockCharFormat(look)
        else:
            cursor.insertBlock(block, look)
        cursor.insertText(text, look)
        self._follow()

    def _follow(self) -> None:
        bar = self.talk.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _hear(self, text: str) -> None:
        if not self._speaking:
            self._write("")
            self._speaking = True
        cursor = QTextCursor(self.talk.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(text)
        self._follow()

    def _show_action(self, label: str, good: bool) -> None:
        # Un essai refusé est corrigé par le modèle : seuls les gestes faits intéressent.
        if good:
            self._write(label, quiet=True)
        self._note.setText("Réflexion…")

    def _progress(self, step: str, percent: int) -> None:
        self._note.setText(_STEPS[step] + (f" : {percent} %" if percent >= 0 else ""))

    def _finished(self, error: str, message: dict) -> None:
        if not error and self._engine.project is not self._before:
            error = "Le montage a changé pendant la demande : le résultat n'a pas été appliqué."
        if not error:
            try:
                project = from_dict(message["project"])
                self._engine.adopt(project, message["commands"], "Assistant")
            except ProjectError as problem:
                error = str(problem)
        if error:
            self._write(error, quiet=True)
            if not self.entry.toPlainText():
                self.entry.setPlainText(self._asked)
        else:
            self._history = message["history"]
            self._cost += message["cost"]
        if self._key and self._kind == "claude":  # les modules sont peut-être installés, maintenant
            self._keep_key()
        self._before = None
        self._refresh()
        self._rest()

    def _keep_key(self) -> None:
        try:
            if installed() and read_key() != self._key:
                write_key(self._key)
        except ProjectError as error:
            self._write(str(error), quiet=True)

    def _rest(self) -> None:
        kind, _model = choice()
        if self._cost:
            self._note.setText(f"Environ {number(round(self._cost, 3))} $ pour cette discussion.")
        elif not kind:
            self._note.setText("L'assistant monte à partir d'une demande écrite.")
        else:
            self._note.setText("Ctrl + Z annule toute une demande." if self._history else "")
        self._note.setVisible(True)

    def _refresh(self) -> None:
        busy = self._runner.busy
        self._stop.setVisible(busy)
        self._send.setVisible(not busy)
        self._new.setEnabled(not busy)
        self._set.setEnabled(not busy)
