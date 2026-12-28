"""Thèmes : des gris neutres, sans couleur d'accentuation, pour ne pas fausser l'étalonnage."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

THEMES = {"system": "Système", "light": "Clair", "gray": "Gris", "dark": "Sombre"}


def saved() -> str:
    name = QSettings().value("theme", "system")
    return name if name in THEMES else "system"


@dataclass(frozen=True)
class Colors:
    back: str  # derrière les panneaux
    panel: str
    raised: str  # boutons, champs
    hover: str
    border: str
    text: str
    quiet: str
    lane: str  # fond des pistes
    clip: str
    clip_sound: str
    wave: str
    strong: str  # bouton principal
    on_strong: str


_COLORS = {
    "dark": Colors("#0d0d0d", "#181818", "#242424", "#303030", "#2b2b2b", "#ededed", "#8f8f8f",
                   "#111111", "#343434", "#2a2a2a", "#9d9d9d", "#f0f0f0", "#111111"),
    "gray": Colors("#3c3c3c", "#4a4a4a", "#595959", "#676767", "#5a5a5a", "#f5f5f5", "#bdbdbd",
                   "#404040", "#6c6c6c", "#5f5f5f", "#d2d2d2", "#f5f5f5", "#2a2a2a"),
    "light": Colors("#dcdcdc", "#f6f6f6", "#e7e7e7", "#dadada", "#d2d2d2", "#1a1a1a", "#6a6a6a",
                    "#e9e9e9", "#cfcfcf", "#d9d9d9", "#7a7a7a", "#1c1c1c", "#fafafa"),
}  # fmt: skip

current = _COLORS["dark"]

_STYLE = """
* {{ outline: none; }}
QWidget {{ color: {text}; font-size: 12px; }}
QMainWindow, QDialog {{ background: {back}; }}
#panel, #bar {{ background: {panel}; border-radius: 10px; }}
QLabel {{ background: transparent; }}
#quiet {{ color: {quiet}; }}
#title {{ font-size: 13px; font-weight: 600; }}
#time {{ font-size: 15px; font-weight: 600; }}
QToolTip {{ background: {raised}; color: {text}; border: 1px solid {border}; padding: 5px 7px; }}

QToolButton {{ background: transparent; border: none; border-radius: 7px; padding: 6px; }}
QToolButton:hover {{ background: {hover}; }}
QToolButton:pressed {{ background: {raised}; }}
QToolButton:checked {{ background: {hover}; }}
QToolButton::menu-indicator {{ image: none; }}
QPushButton {{ background: {raised}; border: none; border-radius: 7px; padding: 7px 14px; }}
QPushButton:hover {{ background: {hover}; }}
QPushButton:checked {{ background: {hover}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {quiet}; }}
QPushButton#strong {{ background: {strong}; color: {on_strong}; font-weight: 600; }}
QPushButton#strong:disabled {{ background: {raised}; color: {quiet}; }}
QPushButton#tab, QPushButton#page {{ background: transparent; color: {quiet};
    padding: 7px 10px; }}
QPushButton#page {{ padding: 7px 6px; }}
QPushButton#tab:hover, QPushButton#page:hover {{ color: {text}; }}
QPushButton#tab:checked, QPushButton#page:checked {{ background: {raised}; color: {text}; }}
QPushButton#small {{ background: transparent; color: {quiet}; padding: 5px 7px; }}
QPushButton#small:hover {{ color: {text}; }}
QPushButton#small:checked {{ background: {raised}; color: {text}; }}
QFrame#segments {{ background: {raised}; border-radius: 7px; }}
QPushButton#segment {{ background: transparent; color: {quiet}; padding: 5px 8px; margin: 2px; }}
QPushButton#segment:hover {{ color: {text}; }}
QPushButton#segment:checked {{ background: {hover}; color: {text}; }}
QFrame#popup {{ background: {panel}; border: 1px solid {border}; }}
QPushButton#choice {{ padding: 6px 9px; min-height: 15px; }}
QFrame#card {{ background: {lane}; border-radius: 8px; }}
QFrame#strip {{ background: {lane}; border-radius: 8px; border: 1px solid transparent; }}
QFrame#strip[chosen="true"] {{ border-color: {quiet}; }}
QPushButton#switch {{ padding: 4px 0; font-weight: 600; color: {quiet}; }}
QPushButton#switch:checked {{ background: {strong}; color: {on_strong}; }}
QPushButton#section {{ background: transparent; font-weight: 600; text-align: left;
    padding: 6px 2px; }}

QLineEdit, QPlainTextEdit, QComboBox, QAbstractSpinBox {{
    background: {raised}; border: 1px solid transparent;
    border-radius: 7px; padding: 5px 8px; selection-background-color: {quiet}; }}
QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QAbstractSpinBox:focus {{
    border-color: {quiet}; }}
QAbstractSpinBox {{ padding: 3px 6px; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ width: 0; border: none; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView, QMenu {{ background: {panel}; border: 1px solid {border};
    selection-background-color: {hover}; selection-color: {text}; padding: 4px; }}
QMenu::item {{ padding: 6px 22px 6px 14px; border-radius: 5px; }}
QMenu::item:selected {{ background: {hover}; }}
QMenu::item:disabled {{ color: {quiet}; }}
QMenu::separator {{ height: 1px; background: {border}; margin: 4px 8px; }}

QListWidget, QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent;
    border: none; }}
QTreeWidget#elements {{ background: transparent; border: none; outline: none; }}
QTreeWidget#elements::item {{ padding: 5px 2px; }}
QTreeWidget#elements::item:hover {{ background: {raised}; }}
QTreeWidget#elements::item:selected {{ background: {hover}; color: {text}; }}
QListWidget#formats::item {{ padding: 6px 8px; border-radius: 6px; }}
QListWidget#formats::item:disabled {{ color: {quiet}; font-weight: 600; padding-top: 12px; }}
QListWidget#formats::item:hover {{ background: {raised}; }}
QListWidget#formats::item:selected {{ background: {hover}; color: {text}; }}

QSlider::groove:horizontal {{ height: 3px; background: {hover}; border-radius: 1px; }}
QSlider::handle:horizontal {{ width: 13px; height: 13px; margin: -5px 0; border-radius: 6px;
    background: {text}; }}
QSlider::handle:horizontal:disabled {{ background: {quiet}; }}
QCheckBox::indicator {{ width: 15px; height: 15px; border-radius: 4px; background: {raised};
    border: 1px solid {quiet}; }}
QCheckBox::indicator:checked {{ background: {text}; }}
QCheckBox:disabled {{ color: {quiet}; }}
QCheckBox::indicator:checked:disabled {{ background: {quiet}; }}
QRadioButton::indicator {{ width: 9px; height: 9px; border-radius: 6px; background: {panel};
    border: 2px solid {quiet}; }}
QRadioButton::indicator:checked {{ background: {text}; border-color: {text}; }}
QTextBrowser {{ background: transparent; border: none; }}
QProgressBar {{ background: {raised}; border: none; border-radius: 4px; height: 8px;
    text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {text}; border-radius: 4px; }}

QScrollBar:horizontal {{ height: 10px; background: transparent; }}
QScrollBar:vertical {{ width: 10px; background: transparent; }}
QScrollBar::handle {{ background: {hover}; border-radius: 3px; margin: 2px; }}
QScrollBar::handle:horizontal {{ min-width: 30px; }}
QScrollBar::handle:vertical {{ min-height: 30px; }}
QScrollBar::handle:hover {{ background: {quiet}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QSplitter::handle {{ background: transparent; }}
"""


def apply(app: QApplication, name: str) -> None:
    global current
    scheme = Qt.ColorScheme
    # Règle aussi la barre de titre de Windows.
    wanted = {"dark": scheme.Dark, "gray": scheme.Dark, "light": scheme.Light}
    app.styleHints().setColorScheme(wanted.get(name, scheme.Unknown))
    if name == "system":
        name = "light" if app.styleHints().colorScheme() == scheme.Light else "dark"
    current = _COLORS[name]
    c, role = current, QPalette.ColorRole
    palette = QPalette()
    for color, roles in {
        c.back: (role.Window,),
        c.panel: (role.Base, role.AlternateBase, role.ToolTipBase),
        c.raised: (role.Button,),
        c.hover: (role.Highlight, role.Accent),
        c.quiet: (role.PlaceholderText, role.Mid),
        c.text: (role.WindowText, role.Text, role.ButtonText, role.BrightText, role.ToolTipText,
                 role.HighlightedText, role.Link),
    }.items():  # fmt: skip
        for r in roles:
            palette.setColor(r, QColor(color))
    for r in (role.WindowText, role.Text, role.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, r, QColor(c.quiet))
    app.setPalette(palette)
    app.setStyleSheet(_STYLE.format(**vars(c)))
