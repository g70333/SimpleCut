"""Icônes au trait, dessinées pour SimpleCut dans une grille de 24. Elles suivent le thème."""

from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QToolButton

from . import theme

_SHAPES = {
    "import": '<path d="M12 4v11M7.5 10.5 12 15l4.5-4.5M4 17v3h16v-3"/>',
    "export": '<path d="M12 15V4M7.5 8.5 12 4l4.5 4.5M4 17v3h16v-3"/>',
    "home": '<path d="M4 11 12 4l8 7v9h-5.5v-6h-5v6H4z"/>',
    "vertical": '<path d="M7 3h10v18H7zM11 18h2"/>',
    "new": '<path d="M6 3h8l4 4v14H6zM12 10v7M8.5 13.5h7"/>',
    "open": '<path d="M3 19V5h6l2 3h9v3M3 19l3-8h16l-3 8z"/>',
    "save": '<path d="M4 4h13l3 3v13H4zM8 4v5h7V4M7 20v-6h10v6"/>',
    "undo": '<path d="M8 5 4 9l4 4M4 9h10a5.5 5.5 0 0 1 0 11H9"/>',
    "redo": '<path d="m16 5 4 4-4 4M20 9H10a5.5 5.5 0 0 0 0 11h5"/>',
    "settings": '<path d="M4 7h9M17 7h3M4 17h3M11 17h9"/><circle cx="15" cy="7" r="2"/>'
    '<circle cx="9" cy="17" r="2"/>',
    "theme": '<circle cx="12" cy="12" r="8"/><path fill="{color}" d="M12 4a8 8 0 0 1 0 16z"/>',
    "search": '<circle cx="11" cy="11" r="6"/><path d="m16 16 4 4"/>',
    "grid": '<path d="M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z"/>',
    "list": '<path d="M9 6h11M9 12h11M9 18h11M4 6h1M4 12h1M4 18h1"/>',
    "down": '<path d="M12 5v14M6.5 13.5 12 19l5.5-5.5"/>',
    "up": '<path d="M12 19V5M6.5 10.5 12 5l5.5 5.5"/>',
    "cut": '<circle cx="6" cy="6.5" r="2.5"/><circle cx="6" cy="17.5" r="2.5"/>'
    '<path d="M8.2 8 20 17M8.2 16 20 7"/>',
    "trim-left": '<path d="M12 3v18M16 7h4v10h-4"/><path stroke-dasharray="2 2.5" '
    'd="M8 7H4v10h4"/><path d="m6.5 10 3 4M9.5 10l-3 4"/>',
    "trim-right": '<path d="M12 3v18M8 7H4v10h4"/><path stroke-dasharray="2 2.5" '
    'd="M16 7h4v10h-4"/><path d="m14.5 10 3 4M17.5 10l-3 4"/>',
    "trash": '<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v5M14 11v5"/>',
    "magnet": '<path d="M5 4h4v8a3 3 0 0 0 6 0V4h4v8a7 7 0 0 1-14 0zM5 8h4M15 8h4"/>',
    "ripple": '<path d="M4 5v14M20 5v14M17 12H8M11.5 8.5 8 12l3.5 3.5"/>',
    "anchor": '<circle cx="12" cy="5.5" r="2.2"/><path d="M12 8v12M8 11.5h8M4.5 13.5a7.5 '
    '7 0 0 0 15 0"/>',
    "link": '<path d="M10 14a4 4 0 0 0 5.7 0l3-3A4 4 0 0 0 13 5.3l-1 1M14 10a4 4 0 0 0-5.7 '
    '0l-3 3A4 4 0 0 0 11 18.7l1-1"/>',
    "unlink": '<path d="m15 12 3.7-3.7A4 4 0 0 0 13 2.7L10.5 5.2M9 12l-3.7 3.7a4 4 0 0 0 '
    '5.7 5.6l2.5-2.5M4 4l16 16"/>',
    "zoom-out": '<circle cx="11" cy="11" r="6"/><path d="m16 16 4 4M8.5 11h5"/>',
    "zoom-in": '<circle cx="11" cy="11" r="6"/><path d="m16 16 4 4M8.5 11h5M11 8.5v5"/>',
    "fit": '<path d="M4 6v12M20 6v12M8 12h8M10 9.5 7.5 12l2.5 2.5M14 9.5l2.5 2.5-2.5 2.5"/>',
    "play": '<path fill="{color}" d="M8 5v14l11-7z"/>',
    "pause": '<path fill="{color}" d="M7 5h3v14H7zM14 5h3v14h-3z"/>',
    "start": '<path d="M6 5v14"/><path fill="{color}" d="M18 6v12l-8-6z"/>',
    "end": '<path d="M18 5v14"/><path fill="{color}" d="M6 6v12l8-6z"/>',
    "previous": '<path d="M13 6l-6 6 6 6M18 6l-6 6 6 6"/>',
    "next": '<path d="m11 6 6 6-6 6M6 6l6 6-6 6"/>',
    "fullscreen": '<path d="M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5"/>',
    "eye": '<path d="M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12z"/>'
    '<circle cx="12" cy="12" r="2.8"/>',
    "eye-off": '<path d="M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 '
    '12zM4 4l16 16"/>',
    "sound": '<path d="M4 9.5h4L13 5v14l-5-4.5H4zM16.5 9a4 4 0 0 1 0 6M19 6.5a8 8 0 0 1 0 11"/>',
    "mute": '<path d="M4 9.5h4L13 5v14l-5-4.5H4zM16.5 9.5l4.5 5M21 9.5l-4.5 5"/>',
    "film": '<path d="M4 5h16v14H4zM8 5v14M16 5v14M4 10h4M4 14h4M16 10h4M16 14h4"/>',
    "photo": '<path d="M4 5h16v14H4zM4 16l5-5 4 4 2.5-2.5L20 17"/>'
    '<circle cx="15.5" cy="9" r="1.2"/>',
    "music": '<path d="M9 18V6l10-2v12"/><circle cx="6.5" cy="18" r="2.5"/>'
    '<circle cx="16.5" cy="16" r="2.5"/>',
    "reset": '<path d="M5 5v5h5M5.5 10a7.5 7.5 0 1 1-1 4"/>',
    "flip-h": '<path stroke-dasharray="2 2.5" d="M12 3v18"/><path d="M9 7v10H3zM15 7v10h6z"/>',
    "flip-v": '<path stroke-dasharray="2 2.5" d="M3 12h18"/><path d="M7 9h10V3zM7 15h10v6z"/>',
    "layers": '<path d="m12 4 9 4.5-9 4.5-9-4.5zM4 13l8 4 8-4M4 17l8 4 8-4"/>',
    "title": '<path d="M5 7V4h14v3M12 4v16M9 20h6"/>',
    "captions": '<path d="M3 5h18v14H3zM7 11h4M13 11h4M7 15h7M16.5 15h.5"/>',
    "silence": '<path d="M3 10v4M6.5 7v10M17.5 7v10M21 10v4M10 12h.5M13.5 12h.5"/>',
    "key": '<path d="M12 4l8 8-8 8-8-8z"/>',
    "transition": '<path d="M3 6h18v12H3zM3 18 21 6M7 18v-2.5M11 18v-5M15 18v-8"/>',
    "convert": '<path d="M4 9h14l-3.5-3.5M20 15H6l3.5 3.5"/>',
    "script": '<path d="M8 7l-5 5 5 5M16 7l5 5-5 5M13.5 5l-3 14"/>',
    "queue": '<path d="M4 6h16M4 11h16M4 16h9M16 14v6l5-3z"/>',
    "server": '<path d="M4 4h16v6H4zM4 14h16v6H4zM7.5 7h.01M7.5 17h.01M11 7h6M11 17h6"/>',
    "people": '<circle cx="9" cy="8.5" r="3.5"/><path d="M2.5 19.5c0-3.500 2.900-6 6.500-6s6.500 2.500 6.500 6M15.5 5.300a3.500 3.500 0 0 1 0 6.400M17.5 14c2.500.7 4 2.800 4 5.500"/>',
    "copy": '<path d="M8 8h12v12H8zM16 8V4H4v12h4"/>',
    "paste": '<path d="M9 3h6v4H9zM9 5H5v16h14V5h-4M9 12h6M9 16h4"/>',
    "pipette": '<path d="m13 7 4 4M15.5 4.5a2.8 2.8 0 0 1 4 4L16 12l-4-4zM13.5 9.5 6 17l-2 3 3-2 '
    '7.5-7.5"/>',
    "cube": '<path d="m12 3 8 4.5v9L12 21l-8-4.5v-9zM4 7.5l8 4.5 8-4.5M12 12v9"/>',
    "camera": '<path d="M3 7h12v10H3zM15 11l6-3.5v9L15 13"/>',
    "light": '<path d="M9 18h6M10 21h4M8.5 15a6 6 0 1 1 7 0c-.6.5-.8 1-.8 1.700H9.300c0-.7-.2-1.200-.8-1.700z"/>',
    "nodes": '<path d="M3 5h6v5H3zM3 14h6v5H3zM15 9.5h6v5h-6zM9 7.5c4 0 2 4.5 6 4.5M9 16.5c4 0 2-4.5 6-4.5"/>',
    "mixer": '<path d="M6 4v16M12 4v16M18 4v16"/><path fill="{color}" d="M4 13h4v3H4zM10 7h4v3h-4zM16 '
    '11h4v3h-4z"/>',
    "dice": '<rect x="4.5" y="4.5" width="15" height="15" rx="3"/><path stroke-width="2.4" d="M9 9h.01'
    'M15 9h.01M12 12h.01M9 15h.01M15 15h.01"/>',
    "wave": '<path d="M4 10v4M8 6v12M12 9v6M16 4v16M20 10v4"/>',
    "mic": '<rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5.5 11.5a6.5 6.5 0 0 0 13 0M12 '
    '18v3M8.5 21h7"/>',
    "beat": '<path d="M9 4h6l3.5 16h-13zM7 15h10M12 15l5-9"/>',
    "orbit": '<circle cx="12" cy="12" r="2.4"/><path d="M19.5 9a8 8 0 1 0 .4 5M20 4.500V9h-4.500"/>',
    "add": '<path d="M12 5v14M5 12h14"/>',
    "back": '<path d="M15 5l-7 7 7 7"/>',
    "close": '<path d="M6 6l12 12M18 6 6 18"/>',
    "folder": '<path d="M3 19V5h6l2 3h10v11z"/>',
    "effect": '<path d="M11 4l1.800 5.200L18 11l-5.200 1.800L11 18l-1.800-5.200L4 11l5.200-1.800z'
    'M18.500 15.500v5M16 18h5"/>',
}


def pixmap(name: str, size: int, color: str, ratio: float = 1.0) -> QPixmap:
    return _render(name, size, color, ratio)


@lru_cache(maxsize=512)
def _render(name: str, size: int, color: str, ratio: float) -> QPixmap:
    shapes = _SHAPES[name].replace("{color}", color)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}"'
        f' stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">{shapes}</svg>'
    )
    image = QPixmap(round(size * ratio), round(size * ratio))
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    QSvgRenderer(QByteArray(svg.encode())).render(painter, QRectF(image.rect()))
    painter.end()
    image.setDevicePixelRatio(ratio)
    return image


def icon(name: str, color: str | None = None) -> QIcon:
    result = QIcon()
    for ratio in (1.0, 2.0):
        result.addPixmap(pixmap(name, 20, color or theme.current.text, ratio))
        quiet = pixmap(name, 20, theme.current.hover, ratio)
        result.addPixmap(quiet, QIcon.Mode.Disabled)
    return result


class IconButton(QToolButton):
    """Bouton à icône, relié ou non à une action. L'icône se redessine au changement de thème."""

    def __init__(self, name: str, tip: str, action=None, checkable: bool = False):
        super().__init__()
        self._name = name
        self._action = action
        self.setCheckable(checkable)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAccessibleName(tip)
        self._tip, self._hint = tip, ""
        self.setToolTip(tip)
        self.refresh()
        if action is not None:
            self.setCheckable(action.isCheckable())
            self.clicked.connect(lambda _checked=False: action.trigger())
            action.changed.connect(self._follow)
            self._follow()

    def _follow(self) -> None:
        self.setEnabled(self._action.isEnabled())
        self.setChecked(self._action.isChecked())
        keys = self._action.shortcut()
        keys = keys.toString(keys.SequenceFormat.NativeText)
        self.setToolTip((f"{self._tip}  ({keys})" if keys else self._tip) + self._hint)

    def set_hint(self, text: str) -> None:
        self._hint = f"\n{text}"
        self._follow()

    def set_icon(self, name: str) -> None:
        if name != self._name:
            self._name = name
            self.refresh()

    def refresh(self) -> None:
        self.setIcon(icon(self._name))
