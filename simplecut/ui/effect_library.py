"""Onglet « Mes effets » : les effets enregistrés, à poser dans n'importe quel montage."""

from __future__ import annotations

import json
import os
import sys
import threading
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QMimeData, QObject, QProcess, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from ..core.model import ProjectError
from ..media import effect_file
from ..media.effect_file import SUFFIX, Saved
from . import theme
from .estimator import write_job
from .icons import IconButton, pixmap
from .widgets import number

EFFECT_MIME = "application/x-simplecut-effect"  # chemin du fichier
_DATA = Qt.ItemDataRole.UserRole
_TURN = 90  # millisecondes par image de l'aperçu
_KIND = f"Effet SimpleCut (*{SUFFIX})"
_EMPTY = (
    "Un effet enregistré se pose sur n'importe quel clip, dans tous les projets.\n\n"
    "Pour en créer un : régler et animer un clip, puis clic droit, "
    "« Enregistrer comme effet… ». Une scène 3D s'enregistre depuis l'onglet Scène."
)


@lru_cache(maxsize=16)
def _read(path: str, _changed: float) -> dict:
    return effect_file.read(path)


def content(path: str) -> dict:
    """Le contenu d'un effet, relu seulement s'il a changé."""
    try:
        return _read(path, os.path.getmtime(path))
    except OSError as error:
        raise ProjectError(f"Effet introuvable : {Path(path).stem}") from error


class EffectKeeper(QObject):
    """Enregistre des effets dans un autre processus, qui dessine aussi leur aperçu."""

    kept = Signal(str)
    failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._waiting: list[dict] = []
        self._process: QProcess | None = None
        self._job = ""

    @property
    def busy(self) -> bool:
        return self._process is not None

    def keep(self, content: dict, path: str | Path) -> None:
        self._waiting.append({"content": content, "path": str(path)})
        if not self.busy:
            self._next()

    def _next(self) -> None:
        if not self._waiting:
            return
        self._job = write_job(self._waiting.pop(0))
        self._process = QProcess(self)
        self._process.finished.connect(self._finished)
        self._process.errorOccurred.connect(
            lambda error: error == QProcess.ProcessError.FailedToStart and self._finished()
        )
        self._process.start(sys.executable, ["-m", "simplecut", "effect-job", self._job])

    def _finished(self, *_args) -> None:
        if self._process is None:
            return
        process, self._process = self._process, None
        Path(self._job).unlink(missing_ok=True)
        lines = bytes(process.readAllStandardOutput()).splitlines()
        process.deleteLater()
        try:
            message = json.loads(lines[-1])
        except (IndexError, ValueError):
            message = {"error": "Enregistrement de l'effet interrompu"}
        if "kept" in message:
            self.kept.emit(message["kept"])
        else:
            self.failed.emit(message["error"])
        self._next()

    def stop(self) -> None:
        """Laisse finir ce qui est commencé : un effet enregistré ne doit pas se perdre."""
        while self._process:
            process = self._process
            if not process.waitForFinished(60_000):
                process.kill()
                process.waitForFinished(1000)
            self._finished()


class _Tiles(QListWidget):
    def __init__(self):
        super().__init__()
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setMovement(QListView.Movement.Static)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setDragEnabled(True)  # setViewMode le désactive avec Static
        self.setDragDropMode(QListWidget.DragDropMode.DragOnly)
        self.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.setMouseTracking(True)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)

    def mimeData(self, items) -> QMimeData:
        data = QMimeData()
        if items:
            data.setData(EFFECT_MIME, items[0].data(_DATA).path.encode())
        return data

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.scheduleDelayedItemsLayout()


class _Tile(QStyledItemDelegate):
    """L'aperçu, qui s'anime sous la souris, et le nom."""

    def __init__(self, tiles: _Tiles):
        super().__init__(tiles)
        self._tiles = tiles
        self._shots: dict[tuple[str, float], list[QImage]] = {}
        self.step = 0

    def sizeHint(self, _option, _index) -> QSize:
        width = self._tiles.viewport().width() - 2
        each = width // max(1, width // 130)
        return QSize(each, round((each - 12) * 9 / 16) + 48)

    def _pictures(self, saved: Saved) -> list[QImage]:
        key = saved.path, saved.changed
        if key not in self._shots:
            if len(self._shots) > 200:
                self._shots.clear()
            images = [QImage.fromData(shot) for shot in saved.shots]
            self._shots[key] = [image for image in images if not image.isNull()]
        return self._shots[key]

    def paint(self, painter: QPainter, option, index) -> None:
        saved, colors = index.data(_DATA), theme.current
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        area = option.rect.adjusted(2, 2, -2, -2)
        chosen = option.state & QStyle.StateFlag.State_Selected
        over = option.state & QStyle.StateFlag.State_MouseOver
        if chosen or over:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(colors.hover if chosen else colors.raised))
            painter.drawRoundedRect(area, 8, 8)
        picture = area.adjusted(4, 4, -4, -40)
        shape = QPainterPath()
        shape.addRoundedRect(QRectF(picture), 5, 5)
        painter.save()
        painter.setClipPath(shape)
        painter.fillRect(picture, QColor(colors.lane))
        if shots := self._pictures(saved):
            # Au repos, le milieu : un effet commence souvent par une image encore intacte.
            image = shots[self.step % len(shots) if over else len(shots) // 2]
            size = image.size().scaled(picture.size(), Qt.AspectRatioMode.KeepAspectRatio)
            target = QRect(0, 0, size.width(), size.height())
            target.moveCenter(picture.center())
            painter.drawImage(target, image)
        else:
            symbol = pixmap("effect", 22, colors.quiet, painter.device().devicePixelRatio())
            painter.drawPixmap(picture.center().x() - 11, picture.center().y() - 11, symbol)
        painter.restore()
        text = QRect(area.left() + 8, picture.bottom() + 4, area.width() - 16, 34)
        metrics, elide = painter.fontMetrics(), Qt.TextElideMode.ElideRight
        left = Qt.AlignmentFlag.AlignLeft
        painter.setPen(QColor(colors.text))
        name = metrics.elidedText(saved.name, elide, text.width())
        painter.drawText(text, left | Qt.AlignmentFlag.AlignTop, name)
        painter.setPen(QColor(colors.quiet))
        detail = "Sur un clip" if saved.slot else f"Au-dessus, {number(round(saved.seconds, 1))} s"
        detail = metrics.elidedText(detail, elide, text.width())
        painter.drawText(text, left | Qt.AlignmentFlag.AlignBottom, detail)
        painter.restore()


class EffectPanel(QWidget):
    wanted = Signal(str)  # effet à poser
    creating = Signal()  # enregistrer la sélection ou la scène ouverte
    changed = Signal()  # la liste a changé
    failed = Signal(str)
    _scanned = Signal(int, list)

    def __init__(self):
        super().__init__(objectName="panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.effects: list[Saved] = []
        self._known: dict[tuple[str, float], Saved] = {}
        self._turn, self._awaited = 0, ""
        self.search = QLineEdit(placeholderText="Rechercher", clearButtonEnabled=True)
        self.search.textChanged.connect(self._fill)
        self.create_ = IconButton("add", "Enregistrer comme effet les clips choisis")
        self.create_.clicked.connect(self.creating)
        self.load = IconButton("import", "Ajouter un effet reçu en fichier")
        self.load.clicked.connect(self._browse)
        self.list = _Tiles()
        self._tile = _Tile(self.list)
        self.list.setItemDelegate(self._tile)
        self.list.itemDoubleClicked.connect(lambda item: self.wanted.emit(item.data(_DATA).path))
        self.list.itemSelectionChanged.connect(self._tell)
        self.list.customContextMenuRequested.connect(self._open_menu)
        self.add = QPushButton("Appliquer aux clips choisis")
        self.add.setToolTip("Ou glisser l'effet sur un clip de la timeline")
        self.add.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.add.clicked.connect(lambda: self.wanted.emit(self.chosen().path))
        self._clock = QTimer(self, interval=_TURN)
        self._clock.timeout.connect(self._advance)
        self._scanned.connect(self._found)

        top = QHBoxLayout()
        top.addWidget(self.search, 1)
        top.addWidget(self.create_)
        top.addWidget(self.load)
        about = QLabel(_EMPTY, objectName="quiet", wordWrap=True)
        about.setAlignment(Qt.AlignmentFlag.AlignCenter)
        bring = QPushButton("Ajouter un effet reçu…")
        bring.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        bring.clicked.connect(self._browse)
        empty = QWidget()
        column = QVBoxLayout(empty)
        column.addStretch()
        column.addWidget(about)
        column.addSpacing(10)
        column.addWidget(bring, 0, Qt.AlignmentFlag.AlignCenter)
        column.addStretch()
        full = QWidget()
        column = QVBoxLayout(full)
        column.setContentsMargins(0, 0, 0, 0)
        column.addLayout(top)
        column.addWidget(self.list, 1)
        column.addWidget(self.add)
        self.pages = QStackedWidget()
        self.pages.addWidget(empty)
        self.pages.addWidget(full)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 6, 8)
        layout.addWidget(self.pages)
        self._tell()

    # --- Liste

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._clock.start()
        self.refresh()

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self._clock.stop()

    def refresh(self, chosen: str = "") -> None:
        """Relit le dossier dans un thread. `chosen` : l'effet à montrer ensuite."""
        self._awaited = chosen or self._awaited
        self._turn += 1
        turn, known = self._turn, self._known

        def look() -> None:
            found = []
            for path in effect_file.listed():
                try:
                    key = str(path), path.stat().st_mtime
                    found.append(known.get(key) or effect_file.glance(path))
                except (OSError, ProjectError):  # il disparaît, ou n'est pas un effet
                    continue
            try:
                self._scanned.emit(turn, found)
            except RuntimeError:  # l'application se ferme
                pass

        threading.Thread(target=look, daemon=True).start()

    def _found(self, turn: int, effects: list[Saved]) -> None:
        if turn != self._turn:
            return
        self._known = {(e.path, e.changed): e for e in effects}
        awaited, self._awaited = self._awaited, ""
        if effects != self.effects or awaited:
            self.effects = effects
            self._fill(chosen=awaited)
            self.changed.emit()

    def _fill(self, *_args, chosen: str = "") -> None:
        now = self.chosen()
        chosen = chosen or (now.path if now else "")
        words = self.search.text().casefold().split()
        self.list.clear()
        for saved in self.effects:
            if all(word in saved.name.casefold() for word in words) or saved.path == chosen:
                item = QListWidgetItem()
                item.setData(_DATA, saved)
                item.setData(Qt.ItemDataRole.AccessibleTextRole, saved.name)
                item.setToolTip(saved.name)
                self.list.addItem(item)
                if saved.path == chosen:
                    self.list.setCurrentItem(item)
        self.pages.setCurrentIndex(bool(self.effects))
        self._tell()

    def chosen(self) -> Saved | None:
        items = self.list.selectedItems()
        return items[0].data(_DATA) if items else None

    def names(self) -> list[str]:
        return [self.list.item(i).data(_DATA).name for i in range(self.list.count())]

    def find(self, source: str) -> Saved | None:
        return next((e for e in self.effects if source and e.source == source), None)

    def _tell(self) -> None:
        saved = self.chosen()
        self.add.setEnabled(saved is not None)
        self.add.setText(
            "Appliquer aux clips choisis"
            if saved is None or saved.slot
            else "Ajouter au-dessus, à la tête de lecture"
        )

    def _advance(self) -> None:
        """Seul l'effet sous la souris bouge."""
        spot = self.list.viewport().mapFromGlobal(self.cursor().pos())
        item = self.list.itemAt(spot) if self.list.viewport().rect().contains(spot) else None
        if item is None:
            self._tile.step = 0
            return
        self._tile.step += 1
        self.list.viewport().update(self.list.visualItemRect(item))

    # --- Fichiers

    def _open_menu(self, spot) -> None:
        self.menu().exec(self.list.viewport().mapToGlobal(spot))

    def menu(self) -> QMenu:
        menu, saved = QMenu(self), self.chosen()
        if saved:
            menu.addAction(self.add.text(), lambda: self.wanted.emit(saved.path))
            menu.addSeparator()
            menu.addAction("Renommer…", lambda: self._rename(saved))
            menu.addAction("Enregistrer une copie à envoyer…", lambda: self._give(saved))
            menu.addAction("Supprimer de mes effets…", lambda: self._remove(saved))
            menu.addSeparator()
        menu.addAction("Ajouter un effet reçu…", self._browse)
        return menu

    def _attempt(self, action, *args):
        try:
            return action(*args)
        except ProjectError as error:
            self.failed.emit(str(error))

    def _browse(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Ajouter un effet reçu", "", _KIND)
        self.bring(paths)

    def bring(self, paths: list[str]) -> None:
        for path in paths:
            if found := self._attempt(effect_file.bring, path):
                self.refresh(str(found))

    def _rename(self, saved: Saved) -> None:
        name, done = QInputDialog.getText(self, "Renommer l'effet", "Nom", text=saved.name)
        if done and (found := self._attempt(effect_file.rename, saved.path, name)):
            self.refresh(str(found))

    def _give(self, saved: Saved) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Enregistrer une copie à envoyer", saved.name + SUFFIX, _KIND
        )
        if path:
            path = path if path.lower().endswith(SUFFIX) else path + SUFFIX
            self._attempt(effect_file.give, saved.path, path)

    def _remove(self, saved: Saved) -> None:
        answer = QMessageBox.question(
            self,
            "Supprimer un effet",
            f"Supprimer « {saved.name} » de mes effets ?\n\n"
            "Les montages qui l'utilisent n'en ont plus besoin et ne changent pas.",
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.remove(saved)

    def remove(self, saved: Saved) -> None:
        try:
            os.remove(saved.path)
        except OSError as error:
            self.failed.emit(f"Impossible de supprimer : {error.strerror or error}")
        self.refresh()
