"""Panneau des médias : recherche, tri, affichage en liste ou en vignettes."""

from __future__ import annotations

import json
import os

from PySide6.QtCore import (
    QItemSelectionModel,
    QMimeData,
    QRect,
    QRectF,
    QSettings,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import QColor, QPainter, QPainterPath
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from ..core.model import Media
from ..media import proxy
from ..server.known import COMING
from . import theme
from .courier import Courier
from .icons import IconButton, icon, pixmap
from .proxies import Proxies
from .thumbnails import Thumbnails
from .widgets import Choice, number

MEDIA_MIME = "application/x-simplecut-media"  # numéros des médias, en JSON
_ID = Qt.ItemDataRole.UserRole


def kind_icon(media: Media) -> str:
    if media.is_scene:
        return "cube"
    if media.is_sequence:
        return "layers"
    if media.is_model:
        return "cube"
    if media.is_made:
        return "wave"
    return "photo" if media.is_image else "film" if media.has_video else "music"


def _duration(media: Media) -> str:
    if media.is_model:
        return "Objet 3D"
    if media.is_image:
        return "Photo"
    seconds = round(media.duration)
    text = f"{seconds // 60 % 60}:{seconds % 60:02}"
    return f"{seconds // 3600}:{text.zfill(5)}" if seconds >= 3600 else text


def _details(media: Media) -> str:
    if media.is_scene:
        return "Scène 3D"
    if media.is_sequence:
        return "Séquence"
    if media.is_made:
        return "Son fabriqué"
    if os.path.basename(media.path).startswith(COMING):
        return "En cours de réception"
    if not os.path.exists(media.path):
        return "Fichier introuvable"
    if media.is_model:
        return "Objet 3D"
    parts = []
    if media.has_video:
        parts.append(f"{media.width}×{media.height}")
    if media.fps:
        parts.append(f"{number(float(media.fps))} i/s")
    return ", ".join(parts) or "Son"


def _modified(media: Media) -> float:
    try:
        return os.path.getmtime(media.path)
    except OSError:
        return 0.0


_SORTS = {
    "Ajout": lambda m: m.id,
    "Nom": lambda m: m.name.casefold(),
    "Date": _modified,
    "Durée": lambda m: m.duration,
    "Type": lambda m: (kind_icon(m), m.name.casefold()),
}


class _Card(QStyledItemDelegate):
    def __init__(self, panel: MediaPanel):
        super().__init__(panel)
        self._panel = panel

    def sizeHint(self, _option, _index) -> QSize:
        if self._panel.grid:
            width = self._panel.list.viewport().width() - 2
            columns = max(1, width // 130)
            return QSize(width // columns, round((width // columns - 12) * 9 / 16) + 48)
        return QSize(100, 54)

    def paint(self, painter: QPainter, option, index) -> None:
        media = self._panel.media.get(index.data(_ID))
        if media is None:
            return
        colors = theme.current
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        area = option.rect.adjusted(2, 2, -2, -2)
        if option.state & (QStyle.StateFlag.State_Selected | QStyle.StateFlag.State_MouseOver):
            selected = option.state & QStyle.StateFlag.State_Selected
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(colors.hover if selected else colors.raised))
            painter.drawRoundedRect(area, 8, 8)
        if self._panel.grid:
            picture = area.adjusted(4, 4, -4, -40)
            text = QRect(area.left() + 8, picture.bottom() + 4, area.width() - 16, 34)
        else:
            picture = QRect(area.left() + 4, area.top() + 4, 74, area.height() - 8)
            text = QRect(picture.right() + 10, area.top() + 7, area.right() - picture.right() - 14,
                         area.height() - 12)  # fmt: skip
        self._paint_picture(painter, media, picture)
        flags = Qt.AlignmentFlag.AlignLeft
        metrics = painter.fontMetrics()
        elide = Qt.TextElideMode.ElideRight
        painter.setPen(QColor(colors.text))
        painter.drawText(
            text,
            flags | Qt.AlignmentFlag.AlignTop,
            metrics.elidedText(media.name, elide, text.width()),
        )
        painter.setPen(QColor(colors.quiet))
        painter.drawText(
            text,
            flags | Qt.AlignmentFlag.AlignBottom,
            metrics.elidedText(self._details(media), elide, text.width()),
        )
        painter.restore()

    def _details(self, media: Media) -> str:
        state = self._panel.proxies.state(media.path) if self._panel.proxies else ""
        if self._panel.courier and not state:
            state = self._panel.courier.state(media.path)
        return ", ".join(filter(None, (state.capitalize(), _details(media))))  # la fin est coupée

    def _paint_picture(self, painter: QPainter, media: Media, area: QRect) -> None:
        colors = theme.current
        shape = QPainterPath()
        shape.addRoundedRect(QRectF(area), 5, 5)
        painter.save()
        painter.setClipPath(shape)
        painter.fillRect(area, QColor(colors.lane))
        image = None
        if media.has_video:
            # Un peu après le début : la première image est souvent noire.
            image = self._panel.thumbnails.image(media, media.duration / 10)
        if image is not None:
            size = image.size().scaled(area.size(), Qt.AspectRatioMode.KeepAspectRatioByExpanding)
            target = QRect(0, 0, size.width(), size.height())
            target.moveCenter(area.center())
            painter.drawImage(target, image)
        else:
            symbol = pixmap(kind_icon(media), 22, colors.quiet, painter.device().devicePixelRatio())
            painter.drawPixmap(area.center().x() - 11, area.center().y() - 11, symbol)
        label = _duration(media)
        width = painter.fontMetrics().horizontalAdvance(label) + 8
        tag = QRect(area.right() - width - 2, area.bottom() - 17, width, 15)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 170))
        painter.drawRoundedRect(tag, 3, 3)
        painter.setPen(QColor("#ffffff"))
        painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, label)
        painter.restore()


class _List(QListWidget):
    def mimeData(self, items) -> QMimeData:
        data = QMimeData()
        items = sorted(items, key=self.row)  # dans l'ordre affiché, pas celui des clics
        data.setData(MEDIA_MIME, json.dumps([item.data(_ID) for item in items]).encode())
        return data

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.scheduleDelayedItemsLayout()


class MediaPanel(QWidget):
    add_requested = Signal(list)
    remove_requested = Signal(list)
    reveal_requested = Signal(str)
    convert_requested = Signal(list)
    open_requested = Signal(int)
    rename_requested = Signal(int)
    scene_requested = Signal()
    sequence_requested = Signal()
    proxies: Proxies | None = None  # donnés par la fenêtre
    courier: Courier | None = None

    def __init__(self, thumbnails: Thumbnails, import_action):
        super().__init__(objectName="panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.thumbnails = thumbnails
        self.media: dict[int, Media] = {}
        settings = QSettings()
        self.grid = settings.value("media/grid", "true") == "true"
        self._descending = settings.value("media/descending", "false") == "true"

        self._import = QPushButton("Importer", clicked=import_action.trigger)
        self._import.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._search = QLineEdit(placeholderText="Rechercher", clearButtonEnabled=True)
        self._search.textChanged.connect(self._rebuild)
        self._sort = Choice(toolTip="Trier par")
        self._sort.addItems(_SORTS)
        self._sort.setCurrentText(settings.value("media/sort", "Ajout"))
        self._sort.currentTextChanged.connect(self._resort)
        self._order = IconButton("down", "Inverser l'ordre")
        self._order.clicked.connect(self._reverse)
        self._view = IconButton("list", "Afficher en liste ou en vignettes")
        self._view.clicked.connect(self._toggle_view)

        self.list = _List()
        self.list.setItemDelegate(_Card(self))
        self.list.setMouseTracking(True)
        self.list.setDragDropMode(QListWidget.DragDropMode.DragOnly)
        self.list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.list.itemDoubleClicked.connect(lambda item: self.add_requested.emit([item.data(_ID)]))
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._menu)
        thumbnails.ready.connect(self.list.viewport().update)

        top = QHBoxLayout()
        top.addWidget(self._import)
        top.addWidget(self._search, 1)
        tools = QHBoxLayout()
        tools.setSpacing(2)
        tools.addWidget(self._sort, 1)
        tools.addWidget(self._order)
        tools.addWidget(self._view)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 6, 8)
        layout.addLayout(top)
        layout.addLayout(tools)
        layout.addWidget(self.list, 1)
        self._apply_view()
        self.refresh_icons()

    def refresh_icons(self) -> None:
        self._import.setIcon(icon("import"))

    def show_media(self, media: tuple[Media, ...]) -> None:
        media = {m.id: m for m in media}
        if media != self.media:
            self.media = media
            self._rebuild()

    def current_id(self) -> int | None:
        item = self.list.currentItem()
        return item.data(_ID) if item else None

    def chosen(self) -> list[int]:
        """Médias sélectionnés, dans l'ordre affiché."""
        items = (self.list.item(i) for i in range(self.list.count()))
        return [item.data(_ID) for item in items if item.isSelected()]

    def names(self) -> list[str]:
        """Noms dans l'ordre affiché."""
        return [self.media[self.list.item(i).data(_ID)].name for i in range(self.list.count())]

    def _rebuild(self) -> None:
        current, chosen = self.current_id(), set(self.chosen())
        self.list.clear()
        words = self._search.text().casefold().split()
        found = [m for m in self.media.values() if all(w in m.name.casefold() for w in words)]
        key = _SORTS[self._sort.currentText()]
        for m in sorted(found, key=key, reverse=self._descending):
            item = QListWidgetItem()
            item.setData(_ID, m.id)
            item.setData(Qt.ItemDataRole.AccessibleTextRole, f"{m.name}, {_details(m)}")
            item.setToolTip("" if m.is_made else m.path)
            self.list.addItem(item)
            if m.id == current:
                self.list.setCurrentItem(item, QItemSelectionModel.SelectionFlag.NoUpdate)
            item.setSelected(m.id in chosen)

    def _resort(self, name: str) -> None:
        QSettings().setValue("media/sort", name)
        self._rebuild()

    def _reverse(self) -> None:
        self._descending = not self._descending
        QSettings().setValue("media/descending", str(self._descending).lower())
        self._apply_view()
        self._rebuild()

    def _toggle_view(self) -> None:
        self.grid = not self.grid
        QSettings().setValue("media/grid", str(self.grid).lower())
        self._apply_view()

    def reload_view(self) -> None:
        settings = QSettings()
        self.grid = settings.value("media/grid", "true") == "true"
        self._descending = settings.value("media/descending", "false") == "true"
        self._sort.setCurrentText(settings.value("media/sort", "Ajout"))
        self._apply_view()
        self._rebuild()

    def _apply_view(self) -> None:
        mode = QListView.ViewMode.IconMode if self.grid else QListView.ViewMode.ListMode
        self.list.setViewMode(mode)
        self.list.setMovement(QListView.Movement.Static)
        self.list.setResizeMode(QListView.ResizeMode.Adjust)
        self.list.setDragEnabled(True)  # setViewMode le désactive avec Static
        self._view.set_icon("list" if self.grid else "grid")
        self._order.set_icon("up" if self._descending else "down")

    def show_proxies(self, proxies: Proxies) -> None:
        self.proxies = proxies
        proxies.changed.connect(self.list.viewport().update)

    def show_courier(self, courier: Courier) -> None:
        self.courier = courier
        courier.changed.connect(self.list.viewport().update)

    def _offer_proxies(self, menu: QMenu, media: list[Media]) -> None:
        proxies = self.proxies
        suited = [m for m in media if proxy.suits(m)]
        waiting = [m.path for m in suited if m.path in proxies.waiting]
        ready = [m.path for m in suited if m.path in proxies.ready]
        rest = [m for m in suited if m.path not in waiting and m.path not in ready]
        several = "les proxies" if len(suited) > 1 else "le proxy"
        if rest:
            label = "Créer des proxies" if len(rest) > 1 else "Créer un proxy"
            menu.addAction(label, lambda: proxies.add(rest)).setToolTip(
                "Une copie légère, pour un aperçu fluide. L'export lit toujours l'original"
            )
            menu.setToolTipsVisible(True)
        if waiting:
            menu.addAction(f"Arrêter {several}", lambda: proxies.stop(waiting))
        if ready:
            menu.addAction(f"Supprimer {several}", lambda: proxies.remove(ready))

    def _menu(self, position) -> None:
        item = self.list.itemAt(position)
        menu = QMenu(self)
        if item is None:
            menu.addAction("Nouvelle séquence", self.sequence_requested.emit)
            menu.addAction("Nouvelle scène 3D", self.scene_requested.emit)
            menu.exec(self.list.viewport().mapToGlobal(position))
            return
        media, chosen = self.media[item.data(_ID)], self.chosen()
        paths = [
            self.media[i].path
            for i in chosen
            if not (self.media[i].is_sequence or self.media[i].is_made)
        ]
        menu.addAction("Ajouter à la timeline", lambda: self.add_requested.emit(chosen))
        if paths:
            menu.addAction("Convertir…", lambda: self.convert_requested.emit(paths))
        if self.proxies:
            self._offer_proxies(menu, [self.media[i] for i in chosen])
        if len(chosen) == 1:
            if media.is_sequence:
                what = "Ouvrir la scène" if media.is_scene else "Ouvrir la séquence"
                menu.addAction(what, lambda: self.open_requested.emit(media.id))
            elif not media.is_made:
                menu.addAction("Ouvrir le dossier", lambda: self.reveal_requested.emit(media.path))
            menu.addAction("Renommer", lambda: self.rename_requested.emit(media.id))
        menu.addSeparator()
        menu.addAction("Retirer du projet", lambda: self.remove_requested.emit(chosen))
        menu.exec(self.list.viewport().mapToGlobal(position))
