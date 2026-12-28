"""Écran d'accueil : reprendre un montage, ou en commencer un d'après un modèle."""

from __future__ import annotations

import os
from collections.abc import Callable
from datetime import date, datetime

from PySide6.QtCore import QFile, QPoint, QRect, QRectF, QSettings, QSize, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QImage, QPainter, QPainterPath
from PySide6.QtWidgets import (
    QDialog,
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
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
)

from .. import __version__
from ..core.model import Media, ProjectError
from . import theme
from .icons import pixmap
from .shelf import LAST, MODEL, Entry, Shelf, forget, model_path
from .thumbnails import Thumbnails
from .widgets import Check

EMPTY, VERTICAL = "empty", "vertical"
_STARTS = (
    (EMPTY, "Montage vide", "Format de la première vidéo", "new"),
    (VERTICAL, "Montage vertical", "Format 9:16", "vertical"),
)
_KINDS = {MODEL: "Modèle", LAST: "Dernier ouvert"}
_AT_START = "home/at_start"
_DATA = Qt.ItemDataRole.UserRole  # une `Entry`, ou l'un des départs ci-dessus


def at_start() -> bool:
    return str(QSettings().value(_AT_START, "true")).lower() != "false"


def open_at_start(on: bool) -> None:
    QSettings().setValue(_AT_START, "true" if on else "false")


def day(moment: float) -> str:
    when = datetime.fromtimestamp(moment)
    days = (date.today() - when.date()).days
    if days == 0:
        return f"Aujourd'hui, {when:%H:%M}"
    return f"Hier, {when:%H:%M}" if days == 1 else f"{when:%d/%m/%Y}"


def _length(seconds: float) -> str:
    seconds = round(seconds)
    text = f"{seconds // 60 % 60}:{seconds % 60:02}"
    return f"{seconds // 3600}:{text.zfill(5)}" if seconds >= 3600 else text


class _Cards(QListWidget):
    """Des cartes qu'un clic ouvre."""

    picked = Signal(object)

    def __init__(self, thumbnails: Thumbnails):
        super().__init__(objectName="cards")
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setMovement(QListView.Movement.Static)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMouseTracking(True)
        self.setItemDelegate(_Card(self, thumbnails))
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.itemClicked.connect(lambda item: self.picked.emit(item.data(_DATA)))

    def add(self, data, name: str) -> None:
        item = QListWidgetItem()
        item.setData(_DATA, data)
        item.setData(Qt.ItemDataRole.AccessibleTextRole, name)
        if isinstance(data, Entry):
            item.setToolTip(data.path)
        self.addItem(item)

    def names(self) -> list[str]:
        role = Qt.ItemDataRole.AccessibleTextRole
        return [self.item(i).data(role) for i in range(self.count())]

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self.currentItem():
            self.picked.emit(self.currentItem().data(_DATA))
        else:
            super().keyPressEvent(event)


class _Card(QStyledItemDelegate):
    def __init__(self, cards: _Cards, thumbnails: Thumbnails):
        super().__init__(cards)
        self._cards, self._thumbnails = cards, thumbnails
        self._covers: dict[bytes, QImage] = {}

    def sizeHint(self, _option, _index) -> QSize:
        width = self._cards.viewport().width() - 2
        each = width // max(1, width // 180)
        return QSize(each, round((each - 12) * 9 / 16) + 50)

    def paint(self, painter: QPainter, option, index) -> None:
        data, colors = index.data(_DATA), theme.current
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        area = option.rect.adjusted(2, 2, -2, -2)
        focus = option.state & QStyle.StateFlag.State_HasFocus
        if focus or option.state & QStyle.StateFlag.State_MouseOver:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(colors.raised))
            painter.drawRoundedRect(area, 8, 8)
        picture = area.adjusted(4, 4, -4, -42)
        text = QRect(area.left() + 8, picture.bottom() + 4, area.width() - 16, 36)
        image, kind, corner = None, "film", ""
        if isinstance(data, Entry):
            name, detail = data.name, _KINDS.get(data.kind) or day(data.changed)
            if not data.changed:
                detail = "Fichier introuvable"
            if data.seen:
                image, corner = self._image(data), _length(data.seen.seconds)
            elif data.changed:
                detail = "Fichier illisible"
        else:
            _key, name, detail, kind = data
        shape = QPainterPath()
        shape.addRoundedRect(QRectF(picture), 5, 5)
        painter.save()
        painter.setClipPath(shape)
        painter.fillRect(picture, QColor(colors.lane))
        if image is not None:
            size = image.size().scaled(picture.size(), Qt.AspectRatioMode.KeepAspectRatio)
            target = QRect(0, 0, size.width(), size.height())
            target.moveCenter(picture.center())
            painter.drawImage(target, image)
        else:
            drawn = pixmap(kind, 28, colors.quiet, self._cards.devicePixelRatioF())
            size = drawn.deviceIndependentSize()
            painter.drawPixmap(
                round(picture.center().x() - size.width() / 2),
                round(picture.center().y() - size.height() / 2),
                drawn,
            )
        painter.restore()
        metrics = painter.fontMetrics()
        if corner:
            box = QRect(0, 0, metrics.horizontalAdvance(corner) + 8, metrics.height() + 2)
            box.moveBottomRight(picture.bottomRight() - QPoint(4, 4))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, 170))
            painter.drawRoundedRect(box, 3, 3)
            painter.setPen(QColor("white"))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, corner)
        elide, left = Qt.TextElideMode.ElideRight, Qt.AlignmentFlag.AlignLeft
        for words, color, side in (
            (name, colors.text, Qt.AlignmentFlag.AlignTop),
            (detail, colors.quiet, Qt.AlignmentFlag.AlignBottom),
        ):
            painter.setPen(QColor(color))
            painter.drawText(text, left | side, metrics.elidedText(words, elide, text.width()))
        painter.restore()

    def _image(self, entry: Entry) -> QImage | None:
        seen = entry.seen
        if seen.cover:
            if seen.cover not in self._covers:
                self._covers[seen.cover] = QImage.fromData(seen.cover)
            image = self._covers[seen.cover]
            return None if image.isNull() else image
        if not seen.picture:
            return None
        # Projet d'avant les images de couverture : son premier plan la remplace.
        path, moment, still = seen.picture
        media = Media(0, path, "", moment, True, False, is_image=still)
        return self._thumbnails.image(media, moment)


class Home(QDialog):
    opened = Signal(str)  # reprendre ce projet
    started = Signal(str)  # l'un des départs fournis
    copied = Signal(str)  # commencer d'après ce fichier

    def __init__(
        self,
        parent,
        thumbnails: Thumbnails,
        keep_model: Callable[[str, str | None], bool],
        open_name: Callable[[], str | None],
        browse: Callable[[], None],
    ):
        """`keep_model(nom, fichier)` : garde comme modèle ce fichier, ou le montage ouvert.
        `open_name` : nom du montage ouvert, None s'il ne contient rien."""
        super().__init__(parent)
        self.setWindowTitle("Accueil")
        self.resize(980, 680)
        self._keep_model, self._open_name = keep_model, open_name
        self._projects: list[Entry] = []
        self.shelf = Shelf(self)
        self.shelf.ready.connect(self._show)

        self.models = _Cards(thumbnails)
        self.projects = _Cards(thumbnails)
        self.models.picked.connect(self._start)
        self.projects.picked.connect(lambda entry: self._leave(self.opened, entry.path))
        self.models.customContextMenuRequested.connect(self._model_menu)
        self.projects.customContextMenuRequested.connect(self._project_menu)
        for cards in (self.models, self.projects):
            thumbnails.ready.connect(cards.viewport().update, Qt.ConnectionType.QueuedConnection)
        self.search = QLineEdit(placeholderText="Rechercher", clearButtonEnabled=True)
        self.search.setMaximumWidth(220)
        self.search.textChanged.connect(self._filter)
        self.keep = QPushButton(clicked=self._keep_open)
        self.keep.setToolTip(
            "Un modèle sert de point de départ : chaque nouveau montage en reprend une copie,\n"
            "où il suffit de remplacer les images. Le montage d'origine ne change pas."
        )
        self.browse = QPushButton("Ouvrir un fichier…", clicked=browse)
        self.empty = QLabel("Les montages enregistrés apparaissent ici.", objectName="quiet")
        self.shown = Check("Ouvrir cet accueil à chaque lancement de SimpleCut")
        self.shown.setChecked(at_start())
        self.shown.toggled.connect(open_at_start)
        close = QPushButton("Fermer", clicked=self.reject)
        self.updates = QPushButton("Mises à jour…")
        for button in (self.keep, self.browse, self.updates, close):
            button.setAutoDefault(False)

        new = QHBoxLayout()
        new.addWidget(QLabel("Reprendre ou commencer", objectName="title"))
        new.addStretch()
        new.addWidget(self.keep)
        old = QHBoxLayout()
        old.addWidget(QLabel("Montages enregistrés", objectName="title"))
        old.addStretch()
        old.addWidget(self.search)
        old.addWidget(self.browse)
        bottom = QHBoxLayout()
        bottom.addWidget(self.shown)
        bottom.addStretch()
        bottom.addWidget(QLabel(f"SimpleCut {__version__}", objectName="quiet"))
        bottom.addWidget(self.updates)
        bottom.addWidget(close)
        column = QVBoxLayout(self)
        column.setContentsMargins(18, 16, 18, 14)
        column.setSpacing(10)
        column.addLayout(new)
        column.addWidget(self.models)
        column.addLayout(old)
        column.addWidget(self.empty)
        column.addWidget(self.projects, 1)
        column.addLayout(bottom)
        self._show_models([])
        self.projects.setFocus()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        name = self._open_name()
        self.keep.setVisible(name is not None)
        short = self.fontMetrics().elidedText(name or "", Qt.TextElideMode.ElideRight, 220)
        source = f"de « {short} »" if name else "du montage en cours"
        self.keep.setText(f"Créer un modèle à partir {source}")
        self.shelf.refresh()
        self._fit()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        """Les modèles prennent une rangée, ou deux s'il le faut, puis défilent."""
        # Une barre de défilement apparue pour rien prendrait la place de la dernière carte.
        bars = Qt.ScrollBarPolicy
        self.models.setVerticalScrollBarPolicy(bars.ScrollBarAlwaysOff)
        for _ in range(2):  # sa largeur change la taille des cartes
            self.models.doItemsLayout()
            each = self.models.itemDelegate().sizeHint(None, None).height()
            last = self.models.visualItemRect(self.models.item(self.models.count() - 1))
            rows = round((last.bottom() + self.models.verticalScrollBar().value()) / each)
            if rows <= 2:
                break
            self.models.setVerticalScrollBarPolicy(bars.ScrollBarAlwaysOn)
        self.models.setFixedHeight(min(2, max(1, rows)) * each + 6)

    # --- Contenu

    def _show(self, projects: list[Entry], models: list[Entry]) -> None:
        self._projects = projects
        self._show_models(models)
        self._filter()

    def _show_models(self, models: list[Entry]) -> None:
        self.models.clear()
        last = [entry for entry in models if entry.kind == LAST]
        for entry in last:
            self.models.add(entry, entry.name)
        for start in _STARTS:
            self.models.add(start, start[1])
        for entry in models[len(last) :]:
            self.models.add(entry, entry.name)
        self._fit()

    def _filter(self) -> None:
        words = self.search.text().casefold().split()
        self.projects.clear()
        for entry in self._projects:
            if all(word in entry.name.casefold() for word in words):
                self.projects.add(entry, entry.name)
        self.empty.setText(
            "Aucun montage ne porte ce nom."
            if self._projects
            else "Les montages enregistrés apparaissent ici."
        )
        self.empty.setVisible(not self.projects.count())

    # --- Gestes

    def _leave(self, signal, value: str) -> None:
        self.hide()
        signal.emit(value)

    def _start(self, data) -> None:
        if isinstance(data, Entry):
            self._leave(self.opened if data.kind == LAST else self.copied, data.path)
        else:
            self._leave(self.started, data[0])

    def _keep_open(self) -> None:
        self._name_model(None, self._open_name() or "")

    def _name_model(self, path: str | None, name: str) -> None:
        name, done = QInputDialog.getText(self, "Créer un modèle", "Nom du modèle", text=name)
        if done and self._keep_model(name, path):
            self.shelf.refresh()

    def _project_menu(self, spot) -> None:
        if item := self.projects.itemAt(spot):
            self.project_menu(item.data(_DATA)).exec(self.projects.viewport().mapToGlobal(spot))

    def project_menu(self, entry: Entry) -> QMenu:
        menu = QMenu(self)
        if entry.seen:
            menu.addAction("Ouvrir", lambda: self._leave(self.opened, entry.path))
            menu.addAction(
                "Nouveau montage d'après celui-ci", lambda: self._leave(self.copied, entry.path)
            )
            menu.addAction(
                "Créer un modèle à partir de celui-ci…",
                lambda: self._name_model(entry.path, entry.name),
            )
            menu.addSeparator()
        folder = os.path.dirname(entry.path)
        if os.path.isdir(folder):
            url = QUrl.fromLocalFile(folder)
            menu.addAction("Ouvrir le dossier", lambda: QDesktopServices.openUrl(url))
        menu.addAction("Retirer de la liste", lambda: self._forget(entry.path))
        return menu

    def _forget(self, path: str) -> None:
        forget(path)
        self.shelf.refresh()

    def _model_menu(self, spot) -> None:
        item = self.models.itemAt(spot)
        data = item.data(_DATA) if item else None
        if isinstance(data, Entry):
            menu = self.project_menu(data) if data.kind == LAST else self.model_menu(data)
            menu.exec(self.models.viewport().mapToGlobal(spot))

    def model_menu(self, entry: Entry) -> QMenu:
        menu = QMenu(self)
        menu.addAction("Nouveau montage", lambda: self._leave(self.copied, entry.path))
        menu.addAction("Modifier le modèle", lambda: self._leave(self.opened, entry.path))
        menu.addAction("Renommer…", lambda: self._rename(entry))
        menu.addAction("Mettre à la corbeille", lambda: self._discard(entry))
        return menu

    def _rename(self, entry: Entry) -> None:
        name, done = QInputDialog.getText(self, "Renommer le modèle", "Nom", text=entry.name)
        if not done or name == entry.name:
            return
        try:
            target = model_path(name)
            if target.exists() and not target.samefile(entry.path):
                raise ProjectError("Un modèle porte déjà ce nom")
            os.replace(entry.path, target)
        except (ProjectError, OSError) as error:
            QMessageBox.warning(self, "SimpleCut", str(error))
        self.shelf.refresh()

    def _discard(self, entry: Entry) -> None:
        if not QFile(entry.path).moveToTrash():
            QMessageBox.warning(self, "SimpleCut", "La corbeille ne peut pas recevoir ce fichier.")
        self.shelf.refresh()
