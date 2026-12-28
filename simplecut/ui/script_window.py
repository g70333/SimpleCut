"""Fenêtre des scripts Python : un éditeur, ce que le script affiche, et la référence."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QRect, QRegularExpression, QSettings, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QKeySequence,
    QPainter,
    QShortcut,
    QSyntaxHighlighter,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..core.commands import Engine
from ..core.model import ProjectError, from_dict, to_dict
from ..export.job import discard
from ..script.examples import EXAMPLES, reference
from . import theme
from .estimator import write_job

_WORDS = (
    "and as assert break class continue def del elif else except False finally for from if import "
    "in is lambda None not or pass raise return True try while with yield"
).split()


class ScriptRunner(QObject):
    """Exécute un script dans un autre processus, puis applique son résultat en une étape."""

    printed = Signal(str)
    progressed = Signal(int)
    # Message d'erreur, vide si tout va bien, et ligne du script en cause.
    finished = Signal(str, int)
    applied = Signal(list, int)  # sélection et tête de lecture voulues par le script

    def __init__(self, engine: Engine, parent=None):
        super().__init__(parent)
        self._engine = engine
        self._process: QProcess | None = None
        self._path = self._partial = ""
        self._before = None
        self._message: dict = {}

    @property
    def busy(self) -> bool:
        return self._process is not None

    def start(self, source: str, selection: list[int], frame: int, folder: str) -> None:
        if self.busy:
            return
        self._before, self._message, self._partial = self._engine.project, {}, ""
        self._path = write_job(
            {
                "source": source,
                "project": to_dict(self._before),
                "selection": selection,
                "frame": frame,
                "folder": folder,
            }
        )
        self._process = QProcess(self)
        self._process.readyReadStandardOutput.connect(self._read)
        self._process.finished.connect(self._ended)
        self._process.errorOccurred.connect(self._crashed)
        self._process.start(sys.executable, ["-m", "simplecut", "script-job", self._path])
        self._process.closeWriteChannel()

    def stop(self) -> None:
        if self.busy:
            process = self._release()
            process.kill()
            process.waitForFinished(5000)
            process.deleteLater()
            self._clean()
            self.finished.emit("Script arrêté. Le montage n'a pas changé.", 0)

    def _release(self) -> QProcess:
        process, self._process = self._process, None
        return process

    def _clean(self) -> None:
        Path(self._path).unlink(missing_ok=True)
        if self._partial:
            discard(self._partial)  # export interrompu

    def _read(self) -> None:
        while self._process and self._process.canReadLine():
            try:
                message = json.loads(bytes(self._process.readLine()))
            except ValueError:
                continue
            if "text" in message:
                self.printed.emit(message["text"])
            elif "progress" in message:
                self.progressed.emit(message["progress"])
            elif "partial" in message:
                self._partial = message["partial"]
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
        self._clean()
        if "project" not in message:
            error = message.get("error") or details[-600:] or "Le script s'est arrêté"
            self.finished.emit(error, message.get("line", 0))
            return
        if self._engine.project is not self._before:
            text = "Le montage a changé pendant le script : son résultat n'a pas été appliqué."
            self.finished.emit(text, 0)
            return
        try:
            self._engine.adopt(from_dict(message["project"]), message["commands"], "Script")
        except ProjectError as error:
            self.finished.emit(str(error), 0)
            return
        self.applied.emit(message["selection"], message["frame"])
        self.finished.emit("", 0)


class _Highlighter(QSyntaxHighlighter):
    """Mots du langage en gras, commentaires et textes en gris : l'interface reste neutre."""

    def highlightBlock(self, text: str) -> None:
        word, quiet = QTextCharFormat(), QTextCharFormat()
        word.setFontWeight(QFont.Weight.Bold)
        quiet.setForeground(QColor(theme.current.quiet))
        words = QRegularExpression(rf"\b({'|'.join(_WORDS)})\b")
        # Les textes d'abord : un # à l'intérieur n'ouvre pas un commentaire.
        strings = QRegularExpression(r""""[^"\\]*(\\.[^"\\]*)*"|'[^'\\]*(\\.[^'\\]*)*'|#.*""")
        for pattern, look in ((words, word), (strings, quiet)):
            found = pattern.globalMatch(text)
            while found.hasNext():
                match = found.next()
                self.setFormat(match.capturedStart(), match.capturedLength(), look)


class _Numbers(QWidget):
    def __init__(self, editor: Editor):
        super().__init__(editor)
        self._editor = editor

    def paintEvent(self, event) -> None:
        self._editor.paint_numbers(self)


class Editor(QPlainTextEdit):
    """Éditeur avec numéros de ligne et retrait automatique."""

    def __init__(self):
        super().__init__(lineWrapMode=QPlainTextEdit.LineWrapMode.NoWrap)
        self.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self._numbers = _Numbers(self)
        self._highlighter = _Highlighter(self.document())
        self.setViewportMargins(self._gutter(), 0, 0, 0)
        self.blockCountChanged.connect(
            lambda _count: self.setViewportMargins(self._gutter(), 0, 0, 0)
        )
        self.updateRequest.connect(lambda _rect, _dy: self._numbers.update())

    def _gutter(self) -> int:
        digits = max(2, len(str(self.blockCount())))
        return self.fontMetrics().horizontalAdvance("0") * digits + 14

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        area = self.contentsRect()
        self._numbers.setGeometry(QRect(area.left(), area.top(), self._gutter(), area.height()))

    def paint_numbers(self, widget: QWidget) -> None:
        painter = QPainter(widget)
        painter.setFont(self.font())
        painter.setPen(QColor(theme.current.quiet))
        block, height = self.firstVisibleBlock(), self.fontMetrics().height()
        shift = self.viewport().geometry().top() - widget.geometry().top()
        while block.isValid():
            top = self.blockBoundingGeometry(block).translated(self.contentOffset()).top() + shift
            if top > widget.height():
                break
            line = QRect(0, round(top), self._gutter() - 8, height)
            painter.drawText(line, Qt.AlignmentFlag.AlignRight, str(block.blockNumber() + 1))
            block = block.next()

    def keyPressEvent(self, event) -> None:
        cursor = self.textCursor()
        if event.key() == Qt.Key.Key_Tab and not cursor.hasSelection():
            cursor.insertText(" " * (4 - cursor.positionInBlock() % 4))
        elif event.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab):
            self._indent(cursor, 4 if event.key() == Qt.Key.Key_Tab else -4)
        elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not event.modifiers():
            before = cursor.block().text()[: cursor.positionInBlock()]
            room = len(before) - len(before.lstrip(" "))
            cursor.insertText("\n" + " " * (room + 4 * before.rstrip().endswith(":")))
            self.ensureCursorVisible()
        else:
            super().keyPressEvent(event)

    def _indent(self, cursor: QTextCursor, by: int) -> None:
        document = self.document()
        first = document.findBlock(cursor.selectionStart()).blockNumber()
        last = document.findBlock(max(cursor.selectionStart(), cursor.selectionEnd() - 1))
        cursor.beginEditBlock()
        for number in range(first, last.blockNumber() + 1):
            block = document.findBlockByNumber(number)
            line = QTextCursor(block)
            if by > 0:
                line.insertText(" " * by)
                continue
            text = block.text()
            for _ in range(min(-by, len(text) - len(text.lstrip(" ")))):
                line.deleteChar()
        cursor.endEditBlock()

    def go_to(self, line: int) -> None:
        block = self.document().findBlockByNumber(line - 1)
        if block.isValid():
            cursor = QTextCursor(block)
            cursor.movePosition(
                QTextCursor.MoveOperation.EndOfBlock, QTextCursor.MoveMode.KeepAnchor
            )
            self.setTextCursor(cursor)


class ScriptWindow(QDialog):
    """`situation` donne la sélection, la tête de lecture et le dossier du projet."""

    def __init__(self, parent, runner: ScriptRunner, situation):
        super().__init__(parent)
        self.setWindowTitle("Scripts Python")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        self.resize(900, 640)
        self.runner, self._situation = runner, situation
        self._path = ""

        examples = QPushButton("Exemples")
        menu = QMenu(self)
        for name, source in EXAMPLES.items():
            menu.addAction(name, lambda source=source: self._replace(source))
        examples.setMenu(menu)
        opened = QPushButton("Ouvrir", clicked=self._open)
        saved = QPushButton("Enregistrer", clicked=self._save)
        self._help = QPushButton("Référence", objectName="tab", checkable=True)
        self._stop = QPushButton("Arrêter", clicked=runner.stop)
        self._run = QPushButton("Exécuter", objectName="strong", clicked=self.run)
        self._run.setToolTip("Ctrl + Entrée")
        row = QHBoxLayout()
        for button in (examples, opened, saved, self._help):
            row.addWidget(button)
        row.addStretch()
        for button in (self._stop, self._run):
            row.addWidget(button)
        for button in (examples, opened, saved, self._help, self._stop, self._run):
            button.setAutoDefault(False)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self.editor = Editor()
        first = EXAMPLES["Résumé du montage"]
        self.editor.setPlainText(QSettings().value("script/text", first) or first)
        self.output = QPlainTextEdit(readOnly=True, placeholderText="Résultat du script")
        self.output.setFont(self.editor.font())
        self.output.setMaximumBlockCount(5000)
        guide = QPlainTextEdit(reference(), readOnly=True)
        guide.setVisible(False)
        self._help.toggled.connect(guide.setVisible)
        code = QSplitter(Qt.Orientation.Vertical)
        code.addWidget(self.editor)
        code.addWidget(self.output)
        code.setSizes([420, 160])
        both = QSplitter()
        both.addWidget(code)
        both.addWidget(guide)
        both.setSizes([560, 340])
        for splitter in (code, both):
            splitter.setHandleWidth(8)
            splitter.setChildrenCollapsible(False)
        self._status = QLabel(objectName="quiet", wordWrap=True)
        self._show_origin()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.addLayout(row)
        layout.addWidget(both, 1)
        layout.addWidget(self._status)

        for keys in ("Ctrl+Return", "Ctrl+Enter"):
            QShortcut(QKeySequence(keys), self, self.run)
        QShortcut(QKeySequence.StandardKey.Save, self, self._save)
        QShortcut(QKeySequence.StandardKey.Open, self, self._open)
        runner.printed.connect(self._print)
        runner.progressed.connect(lambda part: self._status.setText(f"Export : {part} %"))
        runner.finished.connect(self._finished)
        self._refresh()

    # --- Exécution

    def run(self) -> None:
        if self.runner.busy or not self.editor.toPlainText().strip():
            return
        self.remember()
        self.output.clear()
        selection, frame, folder = self._situation()
        folder = os.path.dirname(self._path) or folder
        self.runner.start(self.editor.toPlainText(), selection, frame, folder)
        self._status.setText("Exécution en cours…")
        self._refresh()

    def _print(self, text: str) -> None:
        bar = self.output.verticalScrollBar()
        follow = bar.value() >= bar.maximum() - 2
        cursor = QTextCursor(self.output.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(text)
        if follow:
            bar.setValue(bar.maximum())

    def _finished(self, error: str, line: int) -> None:
        self._refresh()
        if not error:
            self._status.setText("Terminé. Ctrl + Z dans le montage annule tout le script.")
            return
        self._print(("\n" if self.output.toPlainText() else "") + error + "\n")
        self._status.setText("Script interrompu, le montage n'a pas changé.")
        if line:
            self.editor.go_to(line)

    def _refresh(self) -> None:
        self._run.setEnabled(not self.runner.busy)
        self._stop.setEnabled(self.runner.busy)

    # --- Fichiers

    def remember(self) -> None:
        """Garde le script en cours pour la prochaine ouverture."""
        QSettings().setValue("script/text", self.editor.toPlainText())

    def hideEvent(self, event) -> None:
        self.remember()
        super().hideEvent(event)

    def _show_origin(self) -> None:
        self._status.setText(
            self._path
            or "Un script a les mêmes droits que l'utilisateur : n'exécuter que des "
            "scripts de confiance."
        )

    def _replace(self, source: str) -> None:
        """Remplace le texte. Ctrl + Z dans l'éditeur rend le précédent."""
        cursor = QTextCursor(self.editor.document())
        cursor.select(QTextCursor.SelectionType.Document)
        cursor.insertText(source)
        self._path = ""
        self._show_origin()

    def _open(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Ouvrir un script", "", "Python (*.py)")
        if not path:
            return
        try:
            source = Path(path).read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as error:
            self._status.setText(f"Ouverture impossible : {error}")
            return
        self._replace(source)
        self._path = path
        self._show_origin()

    def _save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Enregistrer le script", self._path or "script.py", "Python (*.py)"
        )
        if not path:
            return
        try:
            Path(path).write_text(self.editor.toPlainText(), encoding="utf-8")
        except OSError as error:
            self._status.setText(f"Enregistrement impossible : {error.strerror}")
            return
        self._path = path
        self._show_origin()
