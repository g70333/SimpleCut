"""Choix d'une police : chacune écrite avec elle-même, et essayée dans l'image au survol."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QSettings, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QFontMetrics, QPainter
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
)

from ..core.model import ProjectError
from ..media import fonts
from . import theme
from .widgets import line_through

_FAMILY = Qt.ItemDataRole.UserRole
_LATIN = QFontDatabase.WritingSystem.Latin
_RECENT, _MOST = "fonts/recent", 5


def recent() -> list[str]:
    names = QSettings().value(_RECENT, "", str).split("\n")
    return [name for name in names if name and fonts.exists(name)]


def remember(family: str) -> None:
    names = [family, *(name for name in recent() if name != family)]
    QSettings().setValue(_RECENT, "\n".join(names[:_MOST]))


class _Drawing(QStyledItemDelegate):
    """Le nom de chaque police, écrit avec elle."""

    def sizeHint(self, option, index) -> QSize:
        return QSize(100, 32 if index.data(_FAMILY) else 28)

    def paint(self, painter: QPainter, option, index) -> None:
        colors, area = theme.current, option.rect.adjusted(8, 0, -8, 0)
        family, name = index.data(_FAMILY), index.data()
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if family and option.state & QStyle.StateFlag.State_Selected:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(colors.hover))
            painter.drawRoundedRect(option.rect.adjusted(2, 1, -2, -1), 6, 6)
        font = QFont(option.font)
        # Une police de symboles rendrait son propre nom illisible.
        if family and _LATIN in QFontDatabase.writingSystems(family):
            font = QFont(family)
            font.setPixelSize(17)
            tall = QFontMetrics(font).height()
            if tall > 30:
                font.setPixelSize(max(9, 17 * 30 // tall))
        elif not family:
            font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor(colors.text if family else colors.quiet))
        text = QFontMetrics(font).elidedText(name, Qt.TextElideMode.ElideRight, area.width())
        painter.drawText(area, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
        painter.restore()


class FontList(QFrame):
    """La liste qui s'ouvre sous le bouton."""

    tried = Signal(str)  # montrer cette police dans l'image, sans la choisir
    picked = Signal(str)
    left = Signal()  # fermée sans rien choisir
    failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Popup)
        self.setObjectName("popup")
        self.search = QLineEdit(placeholderText="Rechercher une police", clearButtonEnabled=True)
        self.search.textChanged.connect(self._list)
        self.search.installEventFilter(self)
        self.names = QListWidget(mouseTracking=True)
        self.names.setItemDelegate(_Drawing(self.names))
        self.names.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.names.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.names.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.names.itemEntered.connect(self._enter)
        self.names.itemClicked.connect(lambda item: self._pick(item.data(_FAMILY)))
        self.names.currentItemChanged.connect(self._try)
        self.more = QPushButton("Ajouter une police…")
        self.more.setToolTip("Fichier .ttf ou .otf. On peut aussi le glisser dans la fenêtre")
        self.more.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.more.clicked.connect(self._browse)
        column = QVBoxLayout(self)
        column.setContentsMargins(8, 8, 8, 8)
        for widget in (self.search, self.names, self.more):
            column.addWidget(widget)
        self._family, self._done = "", True

    def open_at(self, place: QPoint, width: int, family: str) -> None:
        self._family, self._done = family, False
        self.search.clear()
        self._list()
        size = QSize(max(280, width), 420)
        room = self.screen().availableGeometry() if self.screen() else None
        if room:  # près d'un bord de l'écran, la liste reste entière
            place.setX(max(room.left(), min(place.x(), room.right() - size.width())))
            place.setY(max(room.top(), min(place.y(), room.bottom() - size.height())))
        self.setGeometry(place.x(), place.y(), size.width(), size.height())
        self.show()
        self.search.setFocus()

    def _list(self) -> None:
        words = self.search.text().casefold().split()
        groups = {"Récentes": recent()} | fonts.families()
        self.names.blockSignals(True)
        self.names.clear()
        current = None
        for title, families in groups.items():
            shown = [f for f in families if all(word in f.casefold() for word in words)]
            if words and title == "Récentes" or not shown:
                continue
            header = QListWidgetItem(title)
            header.setFlags(Qt.ItemFlag.NoItemFlags)
            self.names.addItem(header)
            for family in shown:
                item = QListWidgetItem(family)
                item.setData(_FAMILY, family)
                self.names.addItem(item)
                if current is None and (words or family == self._family):
                    current = item
        if current:
            self.names.setCurrentItem(current)
            self.names.scrollToItem(current, QListWidget.ScrollHint.PositionAtCenter)
        self.names.blockSignals(False)
        if words and current:
            self._try(current)

    def _enter(self, item: QListWidgetItem) -> None:
        if item.data(_FAMILY):
            self.names.setCurrentItem(item)

    def _try(self, item: QListWidgetItem | None, _before=None) -> None:
        if item and item.data(_FAMILY):
            self.tried.emit(item.data(_FAMILY))

    def _pick(self, family: str | None) -> None:
        if family:
            self._done = True
            remember(family)
            self.picked.emit(family)
            self.close()

    def _browse(self) -> None:
        kinds = " ".join(f"*{extension}" for extension in fonts.EXTENSIONS)
        path, _ = QFileDialog.getOpenFileName(
            self.window(), "Ajouter une police", "", f"Polices ({kinds})"
        )
        if path:
            try:
                self._pick(fonts.add(path))
            except ProjectError as error:
                self.failed.emit(str(error))
                self.close()

    def eventFilter(self, _search, event) -> bool:
        """Les flèches parcourent la liste sans quitter la recherche."""
        if event.type() != event.Type.KeyPress:
            return False
        key, step = event.key(), 0
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            item = self.names.currentItem()
            self._pick(item.data(_FAMILY) if item else None)
            return True
        if key in (Qt.Key.Key_Down, Qt.Key.Key_Up):
            step = 1 if key == Qt.Key.Key_Down else -1
            row = self.names.currentRow() + step
            while 0 <= row < self.names.count() and not self.names.item(row).data(_FAMILY):
                row += step
            if 0 <= row < self.names.count():
                self.names.setCurrentRow(row)
        return bool(step)

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        if not self._done:
            self._done = True
            self.left.emit()


class FontButton(QPushButton):
    """La police choisie, écrite avec elle-même. Un clic ouvre la liste."""

    def __init__(self):
        super().__init__(objectName="choice")
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setMinimumWidth(80)
        self.list = FontList(self)
        self.family = ""
        self.clicked.connect(self._open)

    def show_family(self, family: str) -> None:
        self.family = family or self.window().font().family()
        there = fonts.exists(self.family)
        self.setToolTip(
            self.family if there else f"{self.family} n'est pas sur ce PC : une autre la remplace"
        )
        self.setAccessibleName(f"Police : {self.family}")
        self.update()

    def _open(self) -> None:
        corner = self.mapToGlobal(QPoint(0, self.height() + 4))
        self.list.open_at(corner, self.width(), self.family)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        there, painter = fonts.exists(self.family), QPainter(self)
        name = self.family if there else f"{self.family} (absente)"
        font = QFont(self.font())
        if there and _LATIN in QFontDatabase.writingSystems(self.family):
            font = QFont(self.family)
            font.setPixelSize(14)
        painter.setFont(font)
        painter.setPen(QColor(theme.current.text if there else theme.current.quiet))
        area = self.rect().adjusted(9, 0, -26, 0)
        text = QFontMetrics(font).elidedText(name, Qt.TextElideMode.ElideRight, area.width())
        painter.drawText(area, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
        painter.end()
        x, y = self.width() - 15, self.height() / 2 + 1
        line_through(self, [(x - 4, y - 2), (x, y + 2), (x + 4, y - 2)], theme.current.quiet)
