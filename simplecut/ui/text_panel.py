"""Montage par le texte : ce qui se dit dans le montage, où supprimer des mots coupe la vidéo."""

from __future__ import annotations

import os
from bisect import bisect_right
from dataclasses import dataclass

from PySide6.QtCore import QEvent, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..core.commands import Engine
from ..core.model import Project, ProjectError
from ..script.api import Clip as Handle
from ..script.api import Session
from ..speech.captions import placed, spoken
from ..speech.transcript import MODELS, Transcript, recall
from . import theme
from .speech_window import SpeechRunner, download_note
from .widgets import number

_PARAGRAPH = 1.0  # secondes de pause qui ouvrent un paragraphe
_BREATH = 0.05  # secondes gardées avant le mot qui suit une coupe


@dataclass(frozen=True, slots=True)
class _Said:
    clip: int
    start: float  # images de la timeline
    end: float
    first: int  # caractères dans le texte affiché
    last: int


class _Text(QPlainTextEdit):
    erased = Signal()

    def event(self, event) -> bool:
        # Sinon Suppr effacerait le clip sélectionné au lieu des mots choisis.
        if (
            event.type() == QEvent.Type.ShortcutOverride
            and event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace)
            and self.textCursor().hasSelection()
        ):
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.erased.emit()
        else:
            super().keyPressEvent(event)


class TextPanel(QWidget):
    sought = Signal(int)
    marked = Signal(list)

    def __init__(self, engine: Engine, runner: SpeechRunner):
        super().__init__()
        self._engine, self._runner = engine, runner
        self._transcripts: dict[str, Transcript] = {}
        self._words: list[_Said] = []
        self._starts: list[float] = []
        self._project: Project | None = None  # celui dont le texte est affiché
        self._current = -1
        self._frame = 0

        self.search = QLineEdit(placeholderText="Rechercher dans le texte", clearButtonEnabled=True)
        self.search.textChanged.connect(self._paint)
        self.search.returnPressed.connect(self._next_match)
        self.text = _Text(readOnly=True)
        self.text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.text.selectionChanged.connect(self._selected)
        self.text.erased.connect(self.erase)
        self._note = QLabel(objectName="quiet", wordWrap=True)
        self._bar = QProgressBar(maximum=100)
        self._make = QPushButton("Transcrire", clicked=self._transcribe)
        self._stop = QPushButton("Arrêter", clicked=runner.stop)
        self._erase = QPushButton("Supprimer le passage", clicked=self.erase)
        for button in (self._make, self._stop, self._erase):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        row = QHBoxLayout()
        row.addWidget(self._make)
        row.addWidget(self._stop)
        row.addWidget(self._erase)
        column = QVBoxLayout(self)
        column.setContentsMargins(10, 4, 6, 8)
        column.addWidget(self.search)
        column.addWidget(self.text, 1)
        column.addWidget(self._note)
        column.addWidget(self._bar)
        column.addLayout(row)
        self._later = QTimer(self, singleShot=True, interval=0)
        self._later.timeout.connect(self.refresh)
        engine.subscribe(lambda _project: self._later.start() if self.isVisible() else None)
        runner.progressed.connect(self._progress)
        runner.finished.connect(self._finished)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh()

    def hideEvent(self, event) -> None:
        self.marked.emit([])
        super().hideEvent(event)

    # --- Texte

    def _transcript(self, path: str) -> Transcript | None:
        if path not in self._transcripts:
            model, language = _wanted()
            tries = [(model, language), *((m, "") for m in MODELS), *((m, "fr") for m in MODELS)]
            found = next((t for m, lang in tries if (t := recall(path, m, lang))), None)
            if found is None:
                return None
            self._transcripts[path] = found
        return self._transcripts[path]

    def _missing(self) -> list[str]:
        project = self._engine.project
        paths = dict.fromkeys(project.source(c).path for c in spoken(project))
        return [path for path in paths if self._transcript(path) is None]

    def refresh(self, force: bool = False) -> None:
        project = self._engine.project
        if force or self._project is None or not _same_speech(project, self._project):
            self._write(project)
        self._project = project
        missing, busy = self._missing(), self._runner.busy
        self.text.setVisible(bool(self._words))
        self.search.setVisible(bool(self._words))
        self._make.setVisible(bool(missing) and not busy)
        self._stop.setVisible(busy)
        self._bar.setVisible(busy)
        if not busy:
            if missing:
                note = "Le texte de ce qui se dit s'affiche ici, et supprimer des mots coupe la "
                self._note.setText(f"{note}vidéo.\n{download_note(_wanted()[0])}")
            elif not self._words:
                self._note.setText(
                    "Aucune parole trouvée." if spoken(project) else "Aucun son sur la timeline."
                )
            else:
                self._note.clear()
            self._note.setVisible(bool(self._note.text()))
        self._show_choice()

    def _write(self, project: Project) -> None:
        said = []
        for clip in spoken(project):
            if transcript := self._transcript(project.source(clip).path):
                said += [(clip.id, word) for word in placed(project, clip, transcript)]
        said.sort(key=lambda pair: pair[1].start)
        parts, length, self._words = [], 0, []
        pause, before = _PARAGRAPH * float(project.fps), None
        for clip, word in said:
            if before is not None:
                gap = "\n\n" if word.start - before > pause else " "
                parts.append(gap)
                length += len(gap)
            parts.append(word.text)
            size = len(word.text.encode("utf-16-le")) // 2  # Qt compte ainsi
            self._words.append(_Said(clip, word.start, word.end, length, length + size))
            length += size
            before = word.end
        self._starts = [w.start for w in self._words]
        bar = self.text.verticalScrollBar()
        place = bar.value()
        self.text.setPlainText("".join(parts))
        bar.setValue(place)
        self._current = -1
        self.follow(self._frame, playing=False)
        self._paint()

    # --- Lecture

    def follow(self, frame: int, playing: bool) -> None:
        """Souligne le mot entendu sous la tête de lecture."""
        self._frame = frame
        if not self.isVisible():
            return
        index = bisect_right(self._starts, frame + 0.5) - 1
        if index >= 0 and frame > self._words[index].end:
            index = -1
        if index == self._current:
            return
        self._current = index
        self._paint()
        if playing and index >= 0:
            cursor = QTextCursor(self.text.document())
            cursor.setPosition(self._words[index].first)
            spot, view = self.text.cursorRect(cursor), self.text.viewport().height()
            if not 0 <= spot.top() <= view - 2 * spot.height():
                bar = self.text.verticalScrollBar()
                bar.setValue(bar.value() + round(spot.top() / max(1, spot.height())) - 2)

    def _paint(self) -> None:
        found = [(first, last, theme.current.hover) for first, last in self._matches()]
        if 0 <= self._current < len(self._words):
            word = self._words[self._current]
            found.append((word.first, word.last, None))
        looks = []
        for first, last, back in found:
            look = QTextEdit.ExtraSelection()
            look.cursor = QTextCursor(self.text.document())
            look.cursor.setPosition(first)
            look.cursor.setPosition(last, QTextCursor.MoveMode.KeepAnchor)
            look.format = QTextCharFormat()
            look.format.setBackground(QColor(back or theme.current.strong))
            if back is None:
                look.format.setForeground(QColor(theme.current.on_strong))
            looks.append(look)
        self.text.setExtraSelections(looks)

    # --- Recherche

    def _matches(self) -> list[tuple[int, int]]:
        wanted, places = self.search.text().strip(), []
        if not wanted:
            return places
        document = self.text.document()
        cursor = document.find(wanted)
        while not cursor.isNull() and len(places) < 500:
            places.append((cursor.selectionStart(), cursor.selectionEnd()))
            cursor = document.find(wanted, cursor)
        return places

    def _next_match(self) -> None:
        places = self._matches()
        if not places:
            return
        now = self.text.textCursor().selectionStart()
        chosen = self.text.textCursor().hasSelection()
        following = [p for p in places if p[0] > now or (p[0] == now and not chosen)]
        self._choose(*(following or places)[0])

    def _choose(self, first: int, last: int) -> None:
        cursor = self.text.textCursor()
        cursor.setPosition(first)
        cursor.setPosition(last, QTextCursor.MoveMode.KeepAnchor)
        self.text.setTextCursor(cursor)
        self.text.ensureCursorVisible()

    # --- Choix et coupe

    def _chosen(self) -> list[_Said]:
        """Mots touchés par la sélection, même à moitié."""
        cursor = self.text.textCursor()
        first, last = cursor.selectionStart(), cursor.selectionEnd()
        return [w for w in self._words if w.last > first and w.first < last]

    def _selected(self) -> None:
        cursor = self.text.textCursor()
        words = self._words
        if cursor.hasSelection():
            words = self._chosen()
        else:
            words = [w for w in words if w.first <= cursor.position() <= w.last]
        if words and self.text.hasFocus() or cursor.hasSelection() and words:
            self.sought.emit(round(words[0].start))
        self._show_choice()

    def _passages(self) -> dict[int, list[tuple[float, float]]]:
        """Passages à retirer de chaque clip, en images. La pause qui suit part avec les mots."""
        chosen = {(w.clip, w.start) for w in self._chosen()}
        breath, fps = _BREATH * float(self._engine.project.fps), float(self._engine.project.fps)
        result: dict[int, list[tuple[float, float]]] = {}
        for clip in dict.fromkeys(clip for clip, _start in chosen):
            words = [w for w in self._words if w.clip == clip]
            limits = self._engine.project.get_clip(clip)
            for index, word in enumerate(words):
                if (clip, word.start) not in chosen:
                    continue
                before = words[index - 1].end if index else limits.start
                start = word.start - min(breath, max(0, word.start - before) / 2)
                if index + 1 < len(words):
                    gap = max(0, words[index + 1].start - word.end)
                    # Une longue pause est peut-être une action sans parole : on la garde.
                    end = word.end + (gap - min(breath, gap / 2) if gap < fps else 2 * breath)
                else:
                    end = min(limits.end, word.end + 2 * breath)
                result.setdefault(clip, []).append((start, end))
        return result

    def _show_choice(self) -> None:
        passages = [p for found in self._passages().values() for p in found] if self._words else []
        self._erase.setVisible(bool(passages))
        if passages:
            seconds = sum(end - start for start, end in passages) / float(self._engine.project.fps)
            self._erase.setText(f"Supprimer le passage ({number(round(seconds, 1))} s)")
        if self.isVisible():
            self.marked.emit([(round(start), round(end)) for start, end in passages])

    def erase(self) -> None:
        passages = self._passages()
        if not passages:
            return
        session, first = Session(Engine(self._engine.project)), self._chosen()[0]
        try:
            for clip, found in sorted(passages.items(), key=lambda p: p[1][0], reverse=True):
                seconds = [(session.seconds(start), session.seconds(end)) for start, end in found]
                Handle(session, clip).remove(seconds)
        except ProjectError as error:
            self._note.setText(str(error))
            self._note.show()
            return
        cursor = self.text.textCursor()
        cursor.clearSelection()
        self.text.setTextCursor(cursor)
        journal = session.engine.journal()
        self._engine.adopt(session.engine.project, journal, "Supprimer un passage")
        self.sought.emit(round(first.start))

    # --- Transcription

    def _transcribe(self) -> None:
        missing = self._missing()
        if absent := [path for path in missing if not os.path.exists(path)]:
            self._note.setText(f"Fichier source introuvable : {absent[0]}")
            return
        self._runner.start(missing, *_wanted(), owner=self)
        self._progress("Préparation…", -1)
        self.refresh()

    def _progress(self, text: str, percent: int) -> None:
        self._note.setText(text)
        self._note.show()
        self._bar.setMaximum(0 if percent < 0 else 100)
        self._bar.setValue(max(0, percent))

    def _finished(self, error: str) -> None:
        self.refresh(force=True)
        if error and self._runner.owner is self:
            self._note.setText(error)
            self._note.show()


def _wanted() -> tuple[str, str]:
    """Modèle et langue choisis dans la fenêtre des sous-titres."""
    settings = QSettings()
    model = settings.value("speech/model", "turbo")
    return (model if model in MODELS else "turbo"), settings.value("speech/language", "") or ""


def _same_speech(a: Project, b: Project) -> bool:
    return a.fps == b.fps and a.media == b.media and spoken(a) == spoken(b)
