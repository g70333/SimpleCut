"""Onglet Sons : les sons des dossiers choisis, à écouter et à poser dans n'importe quel projet.

Rien n'est copié ni déplacé : seuls les chemins des dossiers sont retenus."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable, Iterator
from typing import NamedTuple

import numpy as np
from PySide6.QtCore import QMimeData, QRectF, QSettings, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from ..core.model import ProjectError
from ..media.source import probe
from . import theme
from .icons import IconButton
from .widgets import Choice

SOUND_MIME = "application/x-simplecut-sounds"  # descriptions de fichiers, en JSON
_KINDS = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aac", ".aif", ".aiff", ".wma")
_MOST = 5000  # au-delà, un disque entier a sans doute été choisi par erreur
_PATH = Qt.ItemDataRole.UserRole
_FOLDERS = "sounds/folders"
_EMPTY = (
    "Choisir un dossier du PC : ses sons s'affichent ici, dans tous les projets.\n\n"
    "Les fichiers restent où ils sont."
)


class Found(NamedTuple):
    path: str
    root: str  # dossier choisi
    place: str  # sous-dossier, ou nom du dossier choisi


def find_sounds(folders: list[str]) -> Iterator[Found]:
    """Sons de ces dossiers et de leurs sous-dossiers, chacun une seule fois."""
    seen = set()
    for root in folders:
        for folder, inside, files in os.walk(root):
            inside[:] = sorted((d for d in inside if not d.startswith(".")), key=str.casefold)
            for name in sorted(files, key=str.casefold):
                path = os.path.join(folder, name)
                if name.lower().endswith(_KINDS) and not name.startswith(".") and path not in seen:
                    seen.add(path)
                    yield Found(path, root, _name(folder))


def _name(folder: str) -> str:
    return os.path.basename(folder.rstrip("/\\")) or folder


def described(paths: list[str]) -> list[dict]:
    """Ce qu'attend `add_files`, sans les fichiers illisibles."""
    found = []
    for path in paths:
        try:
            info = probe(path)
        except ProjectError:
            continue
        if info["has_audio"] and not info["has_video"]:
            found.append(info)
    return found


class _List(QListWidget):
    def mimeData(self, items) -> QMimeData:
        data = QMimeData()
        paths = [item.data(_PATH).path for item in sorted(items, key=self.row)]
        if found := described(paths):
            data.setData(SOUND_MIME, json.dumps(found).encode())
        return data


class _Line(QStyledItemDelegate):
    """Le nom du son, et son dossier à droite."""

    def sizeHint(self, _option, _index) -> QSize:
        return QSize(80, 26)

    def paint(self, painter: QPainter, option, index) -> None:
        colors, sound = theme.current, index.data(_PATH)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        chosen = option.state & QStyle.StateFlag.State_Selected
        if chosen or option.state & QStyle.StateFlag.State_MouseOver:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(colors.hover if chosen else colors.raised))
            painter.drawRoundedRect(option.rect.adjusted(0, 1, -4, -1), 6, 6)
        area, metrics = option.rect.adjusted(8, 0, -12, 0), painter.fontMetrics()
        middle, elide = Qt.AlignmentFlag.AlignVCenter, Qt.TextElideMode.ElideRight
        place = metrics.elidedText(sound.place, elide, area.width() * 2 // 5)
        painter.setPen(QColor(colors.quiet))
        painter.drawText(area, middle | Qt.AlignmentFlag.AlignRight, place)
        area.setRight(area.right() - metrics.horizontalAdvance(place) - 10)
        painter.setPen(QColor(colors.text))
        name = metrics.elidedText(index.data(), elide, area.width())
        painter.drawText(area, middle | Qt.AlignmentFlag.AlignLeft, name)
        painter.restore()


class Wave(QWidget):
    """Forme du son, et où en est l'écoute. Un clic l'écoute ou l'arrête."""

    pressed = Signal()

    def __init__(self):
        super().__init__(toolTip="Écouter, ou arrêter")
        self.setFixedHeight(44)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._levels = np.zeros(1)
        self._part = 0.0

    def show_sound(self, data: np.ndarray) -> None:
        peaks = np.abs(data).max(axis=1)
        self._levels = np.array([part.max(initial=0) for part in np.array_split(peaks, 160)])
        self.update()

    def show_part(self, part: float) -> None:
        if part != self._part:
            self._part = part
            self.update()

    def mousePressEvent(self, event) -> None:
        self.pressed.emit()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        colors, area = theme.current, QRectF(self.rect())
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(colors.lane))
        painter.drawRoundedRect(area, 7, 7)
        area = area.adjusted(8, 5, -8, -5)
        step = area.width() / len(self._levels)
        top = max(1e-6, self._levels.max())
        for index, level in enumerate(self._levels):
            done = 0 < self._part < 1 and index / len(self._levels) <= self._part
            painter.setBrush(QColor(colors.text if done else colors.quiet))
            height = max(1.0, area.height() * float(level / top) ** 0.7)
            x = area.left() + index * step
            painter.drawRect(QRectF(x, area.center().y() - height / 2, step * 0.7, height))


class SoundPanel(QWidget):
    wanted = Signal(str)  # fichier à écouter
    stopped = Signal()
    placed = Signal(list)  # fichiers à poser
    _scanned = Signal(int, list)

    def __init__(self, part: Callable[[], float]):
        """`part` : où en est l'écoute, de 0 à 1. 0 si rien ne s'écoute."""
        super().__init__(objectName="panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self._part = part
        self._sounds: list[Found] = []
        self._turn = 0
        self._heard = ""
        self.search = QLineEdit(placeholderText="Rechercher", clearButtonEnabled=True)
        self.search.textChanged.connect(self._fill)
        self.folder = Choice(toolTip="Dossier affiché")
        self.folder.currentIndexChanged.connect(self._fill)
        self.more = IconButton("folder", "Ajouter un dossier de sons")
        self.more.clicked.connect(self._browse)
        self.list = _List()
        self.list.setItemDelegate(_Line(self.list))
        self.list.setMouseTracking(True)
        self.list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.list.setDragDropMode(QListWidget.DragDropMode.DragOnly)
        self.list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(
            lambda at: self.menu().exec(self.list.viewport().mapToGlobal(at))
        )
        self.list.itemClicked.connect(lambda _item: self.listen())
        self.list.itemSelectionChanged.connect(self._tell)
        self.wave = Wave()
        self.wave.pressed.connect(self._toggle)
        self.add = QPushButton("Ajouter à la tête de lecture")
        self.add.setToolTip("Ou glisser les sons de la liste vers la timeline")
        self.add.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.add.clicked.connect(lambda: self.placed.emit(self.chosen()))
        self._clock = QTimer(self, interval=40)
        self._clock.timeout.connect(self._follow)
        self._scanned.connect(self._found)

        top = QHBoxLayout()
        top.addWidget(self.search, 1)
        top.addWidget(self.folder)
        top.addWidget(self.more)
        full = QWidget()
        column = QVBoxLayout(full)
        column.setContentsMargins(0, 0, 0, 0)
        column.addLayout(top)
        column.addWidget(self.list, 1)
        column.addWidget(self.wave)
        column.addWidget(self.add)
        about = QLabel(_EMPTY, objectName="quiet", wordWrap=True)
        about.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.first = QPushButton("Ajouter un dossier de sons")
        self.first.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.first.clicked.connect(self._browse)
        empty = QWidget()
        column = QVBoxLayout(empty)
        column.addStretch()
        column.addWidget(about)
        column.addSpacing(10)
        column.addWidget(self.first, 0, Qt.AlignmentFlag.AlignCenter)
        column.addStretch()
        self.pages = QStackedWidget()
        self.pages.addWidget(empty)
        self.pages.addWidget(full)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 6, 8)
        layout.addWidget(self.pages)
        self._show_folders()
        self._tell()

    # --- Dossiers

    def folders(self) -> list[str]:
        kept = QSettings().value(_FOLDERS) or []
        return [kept] if isinstance(kept, str) else list(kept)  # Qt rend un texte s'il est seul

    def add_folder(self, folder: str) -> None:
        folder = os.path.abspath(folder)
        self._keep([*(f for f in self.folders() if f != folder), folder])

    def remove_folder(self, folder: str) -> None:
        """Le retire de la liste. Ses fichiers ne bougent pas."""
        self._keep([f for f in self.folders() if f != folder])

    def _keep(self, folders: list[str]) -> None:
        QSettings().setValue(_FOLDERS, folders)
        self._show_folders()
        self.refresh()

    def _show_folders(self) -> None:
        folders, current = self.folders(), self.folder.currentData()
        self.folder.blockSignals(True)
        self.folder.clear()
        self.folder.addItem("Tous", "")
        for folder in folders:
            self.folder.addItem(_name(folder), folder)
        self.folder.setCurrentIndex(max(0, self.folder.findData(current)))
        self.folder.blockSignals(False)
        self.pages.setCurrentIndex(bool(folders))

    def _browse(self) -> None:
        if folder := QFileDialog.getExistingDirectory(self, "Dossier de sons"):
            self.add_folder(folder)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh()  # des sons ont pu être ajoutés au dossier

    def refresh(self) -> None:
        """Relit les dossiers dans un thread : un disque réseau peut être lent."""
        self._turn += 1
        turn, folders = self._turn, self.folders()

        def look() -> None:
            found = []
            for sound in find_sounds(folders):
                found.append(sound)
                if len(found) == _MOST or turn != self._turn:
                    break
            try:
                self._scanned.emit(turn, found)
            except RuntimeError:  # l'application se ferme
                pass

        threading.Thread(target=look, daemon=True).start()

    def _found(self, turn: int, sounds: list[Found]) -> None:
        if turn == self._turn and sounds != self._sounds:
            self._sounds = sounds
            self._fill()

    # --- Liste

    def _fill(self, *_args) -> None:
        kept, root = set(self.chosen()), self.folder.currentData()
        words = self.search.text().casefold().split()
        self.list.clear()
        for sound in self._sounds:
            name = os.path.splitext(os.path.basename(sound.path))[0]
            text = f"{name} {sound.place}".casefold()
            if root in ("", sound.root) and all(word in text for word in words):
                item = QListWidgetItem(name)
                item.setData(_PATH, sound)
                item.setToolTip(sound.path)
                self.list.addItem(item)
                item.setSelected(sound.path in kept)
        self._tell()

    def chosen(self) -> list[str]:
        items = sorted(self.list.selectedItems(), key=self.list.row)
        return [item.data(_PATH).path for item in items]

    def _tell(self) -> None:
        count = len(self.list.selectedItems())
        self.add.setEnabled(count > 0)
        self.add.setText(
            f"Ajouter les {count} sons à la tête de lecture"
            if count > 1
            else "Ajouter à la tête de lecture"
        )

    def menu(self) -> QMenu:
        menu, paths = QMenu(self), self.chosen()
        if paths:
            menu.addAction(self.add.text(), lambda: self.placed.emit(paths))
        roots = dict.fromkeys(item.data(_PATH).root for item in self.list.selectedItems())
        for root in roots or self.folders():
            menu.addAction(
                f"Ne plus afficher le dossier « {_name(root)} »",
                lambda root=root: self.remove_folder(root),
            )
        return menu

    # --- Écoute

    def listen(self) -> None:
        item = self.list.currentItem()
        if item and item.isSelected():
            self._heard = item.data(_PATH).path
            self.wanted.emit(self._heard)

    def _toggle(self) -> None:
        if 0 < self._part() < 1:
            self.stopped.emit()
        else:
            self.listen()

    def show_sound(self, path: str, data: np.ndarray) -> None:
        if path == self._heard:
            self.wave.show_sound(data)
            self._clock.start()

    def _follow(self) -> None:
        part = self._part()
        self.wave.show_part(part)
        if not 0 < part < 1:
            self._clock.stop()
