"""Raccourcis clavier : ceux d'origine, ceux qu'on choisit, et la page pour les changer."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QEvent, QKeyCombination, QObject, Qt, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .icons import IconButton
from .preferences import read_table, write_table

_MOUSE = [
    ("Molette", "Faire défiler la timeline"),
    ("Ctrl + molette", "Zoomer dans la timeline"),
    ("Alt + clic", "Prendre l'image ou le son seul"),
    ("Ctrl + clic", "Ajouter à la sélection"),
    ("Double-clic", "Ouvrir une séquence ou modifier un titre"),
]
_ALONE = (  # touches qui attendent la suite d'une combinaison
    Qt.Key.Key_Control,
    Qt.Key.Key_Shift,
    Qt.Key.Key_Alt,
    Qt.Key.Key_AltGr,
    Qt.Key.Key_Meta,
    Qt.Key.Key_CapsLock,
    Qt.Key.Key_NumLock,
    Qt.Key.Key_Dead_Circumflex,
    Qt.Key.Key_unknown,
)


@dataclass(frozen=True)
class Shortcut:
    action: QAction
    label: str
    default: str


def shown(keys: QKeySequence) -> str:
    return keys.toString(QKeySequence.SequenceFormat.NativeText)


class Shortcuts(QObject):
    """Une touche par action au plus, et jamais deux actions sur la même touche."""

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.known: dict[str, Shortcut] = {}

    def register(self, name: str, action: QAction, default: str) -> None:
        self.known[name] = Shortcut(action, action.text(), default)
        action.setShortcut(QKeySequence(default))

    def reload(self) -> None:
        """Applique les choix enregistrés par-dessus les raccourcis d'origine."""
        chosen = {n: str(k) for n, k in read_table("shortcuts").items() if n in self.known}
        taken = {QKeySequence(keys).toString() for keys in chosen.values()}
        used = set()
        for name, item in self.known.items():
            keys = QKeySequence(chosen.get(name, item.default)).toString()
            # Une touche prise par un choix n'est plus à l'action qui l'avait d'origine.
            if keys in used or (name not in chosen and keys in taken):
                keys = ""
            used |= {keys} - {""}
            item.action.setShortcut(QKeySequence(keys))
        self.changed.emit()

    def assign(self, name: str, keys: str) -> str:
        """Donne une touche à une action. Renvoie le nom de celle qui la perd, s'il y en a une."""
        keys = QKeySequence(keys).toString()
        loser = ""
        for other, item in self.known.items():
            if keys and other != name and item.action.shortcut().toString() == keys:
                item.action.setShortcut(QKeySequence())
                loser = item.label
        self.known[name].action.setShortcut(QKeySequence(keys))
        self._save()
        return loser

    def restore(self) -> None:
        write_table("shortcuts", {})
        self.reload()

    def _save(self) -> None:
        now = {n: i.action.shortcut().toString() for n, i in self.known.items()}
        defaults = {n: QKeySequence(i.default).toString() for n, i in self.known.items()}
        write_table("shortcuts", {n: keys for n, keys in now.items() if keys != defaults[n]})
        self.changed.emit()


class KeyCapture(QPushButton):
    """Affiche une touche. Après un clic, prend la prochaine combinaison pressée."""

    captured = Signal(str)

    def __init__(self):
        super().__init__(objectName="key")
        self.setMinimumWidth(130)
        self.setAutoDefault(False)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.listening = False
        self._keys = QKeySequence()
        self.clicked.connect(self._listen)

    def show_keys(self, keys: QKeySequence) -> None:
        self._keys = keys
        self.listening = False
        self.setText(shown(keys) or "Aucune")

    def _listen(self) -> None:
        self.listening = True
        self.setFocus()
        self.setText("Nouvelle touche…")

    def event(self, event) -> bool:
        # Pendant l'écoute, Tab, Échap et les raccourcis en place sont des touches ordinaires.
        if self.listening and event.type() == QEvent.Type.ShortcutOverride:
            event.accept()
            return True
        if self.listening and event.type() == QEvent.Type.KeyPress:
            self._take(event)
            return True
        return super().event(event)

    def _take(self, event) -> None:
        key = Qt.Key(event.key())
        if key in _ALONE or event.isAutoRepeat():
            return
        modifiers = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        if key == Qt.Key.Key_Escape and not modifiers:
            self.show_keys(self._keys)
            return
        if key == Qt.Key.Key_Backtab:
            key = Qt.Key.Key_Tab
        self.listening = False
        self.captured.emit(QKeySequence(QKeyCombination(modifiers, key)).toString())

    def focusOutEvent(self, event) -> None:
        if self.listening:
            self.show_keys(self._keys)
        super().focusOutEvent(event)


class _Row(QWidget):
    def __init__(self, window: ShortcutPage, name: str, item: Shortcut):
        super().__init__()
        self.name, self.item = name, item
        self.keys = KeyCapture()
        self.keys.captured.connect(lambda keys: window.assign(name, keys))
        self._none = IconButton("close", "Retirer le raccourci")
        self._none.clicked.connect(lambda: window.assign(name, ""))
        self._reset = IconButton("reset", "Remettre le raccourci d'origine")
        self._reset.clicked.connect(lambda: window.assign(name, item.default))
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 1, 6, 1)
        row.addWidget(QLabel(item.label), 1)
        row.addWidget(self.keys)
        row.addWidget(self._none)
        row.addWidget(self._reset)

    def refresh(self) -> None:
        now = self.item.action.shortcut()
        self.keys.show_keys(now)
        self._none.setEnabled(not now.isEmpty())
        self._reset.setEnabled(now != QKeySequence(self.item.default))


class ShortcutPage(QWidget):
    """Tous les raccourcis, à changer d'un clic."""

    def __init__(self, shortcuts: Shortcuts):
        super().__init__()
        self._shortcuts = shortcuts
        self._search = QLineEdit(placeholderText="Rechercher une action ou une touche")
        self._search.setClearButtonEnabled(True)
        self._search.textChanged.connect(self._filter)
        inside = QWidget()
        column = QVBoxLayout(inside)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(2)
        self.rows = {name: _Row(self, name, item) for name, item in shortcuts.known.items()}
        for row in self.rows.values():
            column.addWidget(row)
        self._mouse = QWidget()
        mouse = QVBoxLayout(self._mouse)
        mouse.setContentsMargins(0, 12, 6, 0)
        for gesture, text in _MOUSE:
            line = QHBoxLayout()
            line.addWidget(QLabel(text), 1)
            line.addWidget(QLabel(gesture, objectName="quiet"))
            mouse.addLayout(line)
        column.addWidget(self._mouse)
        column.addStretch()
        area = QScrollArea(widgetResizable=True)
        area.setWidget(inside)
        self.status = QLabel(objectName="quiet", wordWrap=True)
        self.restore = QPushButton("Remettre tous les raccourcis d'origine", clicked=self._restore)
        self.restore.setAutoDefault(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._search)
        layout.addWidget(area, 1)
        layout.addWidget(self.status)
        layout.addWidget(self.restore, 0, Qt.AlignmentFlag.AlignLeft)
        self._hint()
        shortcuts.changed.connect(self._refresh)
        self._refresh()

    def _hint(self) -> None:
        self.status.setText("Cliquer sur un raccourci pour le changer. Échap annule.")

    def _refresh(self) -> None:
        for row in self.rows.values():
            row.refresh()

    def _filter(self, text: str) -> None:
        words = text.casefold().split()
        for row in self.rows.values():
            seen = f"{row.item.label} {shown(row.item.action.shortcut())}".casefold()
            row.setVisible(all(word in seen for word in words))
        self._mouse.setVisible(not words)

    def assign(self, name: str, keys: str) -> None:
        loser = self._shortcuts.assign(name, keys)
        if loser:
            taken = shown(QKeySequence(keys))
            self.status.setText(f"« {loser} » utilisait {taken} et n'a plus de raccourci.")
        else:
            self._hint()

    def _restore(self) -> None:
        question = "Remettre tous les raccourcis d'origine ?"
        if QMessageBox.question(self, "Raccourcis", question) == QMessageBox.StandardButton.Yes:
            self._shortcuts.restore()
            self._hint()
