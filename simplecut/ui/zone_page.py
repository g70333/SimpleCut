"""Zones de l'image réglées à part : leur choix, leur forme et les couleurs qu'elles visent."""

from __future__ import annotations

import colorsys

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..core.model import MOST_ZONES, SHAPES, ZONE_LIMITS, Clip, Zone, in_zone
from ..render.zone import KEY
from . import theme
from .icons import IconButton
from .rows import Field, KeyButton, Row, Section
from .widgets import Check, Choice

PLACE = ("x", "y", "width", "height", "rotation")  # animés ensemble
ZONES = {  # sortes de zones proposées, et leurs réglages de départ
    "ellipse": ("Ellipse", {"shape": "ellipse"}),
    "rectangle": ("Rectangle", {"shape": "rectangle", "soft": 0.1}),
    "gradient": ("Dégradé", {"shape": "gradient", "height": 0.4}),
    "color": ("Une couleur de l'image", {"shape": "all"}),
    "vignette": (
        "Vignette",
        {"width": 1.3, "height": 1.3, "soft": 0.8, "invert": True, "exposure": -1.2},
    ),
    "blur": (
        "Flou, pour cacher un visage ou un texte",
        {"shape": "ellipse", "width": 0.2, "height": 0.35, "soft": 0.2, "blur": 0.5},
    ),
    "mask": (
        "Masque, pour n'en garder qu'une partie",
        {"shape": "rectangle", "soft": 0.0, "invert": True, "erase": 1.0},
    ),
}
LABELS = {
    "x": "horizontal",
    "y": "vertical",
    "width": "largeur",
    "height": "hauteur",
    "rotation": "rotation",
    "soft": "douceur",
    "amount": "intensité",
    "erase": "effacement",
    "blur": "flou",
    "hue": "teinte visée",
    "hue_width": "écart de teinte",
    "vivid_low": "saturation la plus basse",
    "vivid_high": "saturation la plus haute",
    "luma_low": "luminosité la plus basse",
    "luma_high": "luminosité la plus haute",
    "key_soft": "douceur des couleurs visées",
}
_NEAR = 9  # pixels


class ZoneBar(QWidget):
    """Toute l'image, puis ses zones, et de quoi en ajouter ou en retirer."""

    chosen = Signal(int)  # 0 pour toute l'image
    added = Signal(str)  # une clé de `ZONES`
    copied = Signal(int)
    removed = Signal(int)

    def __init__(self):
        super().__init__()
        self._zones: list[int] = []
        self._shown = 0
        self._group = QButtonGroup(self)
        self.tabs: dict[int, QPushButton] = {}
        self.add = IconButton("add", "Ajouter une zone, pour ne régler qu'une partie de l'image")
        self.add.setText("Ajouter une zone")
        self.add.clicked.connect(self._offer)
        self.bin = IconButton("trash", "Supprimer cette zone")
        self.bin.clicked.connect(lambda: self.removed.emit(self._shown))
        self._line = QHBoxLayout(self)
        self._line.setContentsMargins(0, 0, 0, 0)
        self._line.setSpacing(0)
        self._line.addWidget(self.add)
        self._line.addStretch()
        self._line.addWidget(self.bin)
        self.show_zones((), 0)

    def show_zones(self, zones: tuple[Zone, ...], shown: int) -> None:
        numbers = [zone.id for zone in zones]
        if numbers != self._zones or not self.tabs:
            self._zones = numbers
            for tab in self.tabs.values():
                self._group.removeButton(tab)
                tab.deleteLater()
            self.tabs = {number: self._tab(number) for number in (0, *numbers)}
            for place, tab in enumerate(self.tabs.values()):
                self._line.insertWidget(place, tab)
        for zone in zones:
            self.tabs[zone.id].setToolTip(f"Zone {zone.id} : {_kind(zone)}")
        self._shown = shown
        self.tabs[shown].setChecked(True)
        self.tabs[0].setVisible(bool(numbers))
        style = Qt.ToolButtonStyle
        self.add.setToolButtonStyle(
            style.ToolButtonIconOnly if numbers else style.ToolButtonTextBesideIcon
        )
        self.bin.setVisible(bool(shown))
        self.add.setEnabled(len(numbers) < MOST_ZONES)

    def _tab(self, number: int) -> QPushButton:
        name = f"Zone {number}" if len(self._zones) <= 3 else str(number)
        tab = QPushButton(name if number else "Tout", objectName="small", checkable=True)
        tab.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        tab.clicked.connect(lambda _on, number=number: self.chosen.emit(number))
        if number:
            tab.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            tab.customContextMenuRequested.connect(
                lambda spot, number=number, tab=tab: self._menu(number, tab.mapToGlobal(spot))
            )
        else:
            tab.setToolTip("Régler toute l'image")
        self._group.addButton(tab)
        return tab

    def _menu(self, number: int, position) -> None:
        menu = QMenu(self)
        menu.addAction("Dupliquer", lambda: self.copied.emit(number))
        menu.addAction("Supprimer", lambda: self.removed.emit(number))
        menu.exec(position)

    def _offer(self) -> None:
        menu = QMenu(self)
        for kind, (label, _values) in ZONES.items():
            menu.addAction(label, lambda kind=kind: self.added.emit(kind))
        menu.exec(self.add.mapToGlobal(self.add.rect().bottomLeft()))


def _kind(zone: Zone) -> str:
    if zone.shape != "all":
        return SHAPES[zone.shape].lower()
    return "couleurs choisies" if zone.keyed else "toute l'image"


class RangeBar(QWidget):
    """Plage de teintes, de saturations ou de luminosités. Tirer un bord l'étend, tirer le milieu
    la déplace. Ce qui est choisi reste vif."""

    changing = Signal(dict)
    changed = Signal(dict)

    def __init__(self, kind: str, name: str):
        super().__init__(toolTip="Tirer un bord ou le milieu. Double-clic : tout prendre")
        self.setAccessibleName(name)
        self.setFixedHeight(24)
        self.setMouseTracking(True)
        self._kind = kind
        self._range = 0.0, 1.0  # une plage de teintes peut dépasser de 0 à 1
        self._soft, self._hue = 0.1, 0.0
        self._drag: tuple[str, float, tuple[float, float]] | None = None
        self._moved = False

    @property
    def _around(self) -> bool:
        return self._kind == "hue"

    def show_zone(self, zone: Zone) -> None:
        if self._around:
            # Toutes les teintes : les bords se rangent à gauche et à droite.
            middle = zone.hue if zone.hue_width < 0.5 else 0.5
            found = middle - zone.hue_width, middle + zone.hue_width
        else:
            found = getattr(zone, f"{self._kind}_low"), getattr(zone, f"{self._kind}_high")
        if self._drag is None:
            self._range = found
        self._soft, self._hue = zone.key_soft, zone.hue if zone.hue_width < 0.5 else 0.0
        self.update()

    def _values(self) -> dict[str, float]:
        low, high = self._range
        if self._around:
            return {
                "hue": round((low + high) / 2 % 1, 4),
                "hue_width": round(min(0.5, (high - low) / 2), 4),
            }
        return {f"{self._kind}_low": round(low, 4), f"{self._kind}_high": round(high, 4)}

    # --- Souris

    def _area(self) -> QRectF:
        return QRectF(self.rect()).adjusted(5, 5, -5, -5)

    def _x(self, value: float) -> float:
        area = self._area()
        if self._around and not 0 <= value <= 1:
            value %= 1
        return area.left() + value * area.width()

    def _part(self, x: float) -> str:
        """Ce que la souris tient : un bord, l'intérieur, ou rien."""
        low, high = self._range
        gaps = {"low": abs(self._x(low) - x), "high": abs(self._x(high) - x)}
        nearest = min(gaps, key=gaps.get)
        if gaps[nearest] < _NEAR:
            # Deux bords l'un sur l'autre : celui qui a de la place.
            return "high" if gaps["low"] == gaps["high"] and low <= 0 else nearest
        value = (x - self._area().left()) / self._area().width()
        turns = (-1, 0, 1) if self._around else (0,)
        return "all" if any(low <= value + turn <= high for turn in turns) else ""

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        x, (low, high) = event.position().x(), self._range
        part = self._part(x)
        self._moved = False
        if not part:  # un clic à côté y amène la plage
            value = (x - self._area().left()) / self._area().width()
            half = (high - low) / 2
            middle = value if self._around else min(1 - half, max(half, value))
            self._range, part, self._moved = (middle - half, middle + half), "all", True
            self.changing.emit(self._values())
        self._drag = part, x, self._range
        self.update()

    def mouseMoveEvent(self, event) -> None:
        x = event.position().x()
        if self._drag is None:
            part = self._part(x)
            shapes = {"": Qt.CursorShape.PointingHandCursor, "all": Qt.CursorShape.SizeAllCursor}
            self.setCursor(shapes.get(part, Qt.CursorShape.SizeHorCursor))
            return
        part, origin, (low, high) = self._drag
        change = (x - origin) / self._area().width()
        least, most = (high - 1, low + 1) if self._around else (0.0, 1.0)
        if part == "low":
            low = min(high, max(least, low + change))
        elif part == "high":
            high = max(low, min(most, high + change))
        else:
            if not self._around:
                change = min(1 - high, max(-low, change))
            low, high = low + change, high + change
        self._range, self._moved = (low, high), True
        self.update()
        self.changing.emit(self._values())

    def mouseReleaseEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._drag is None:
            return
        self._drag = None
        self.update()
        if self._moved:
            self.changed.emit(self._values())

    def mouseDoubleClickEvent(self, event) -> None:
        self._range = 0.0, 1.0
        self.changed.emit({"hue": 0.0, "hue_width": 0.5} if self._around else self._values())

    # --- Dessin

    def _strength(self, at: np.ndarray) -> np.ndarray:
        """Part choisie à chaque endroit, comme dans `render.zone`."""
        low, high, soft = *self._range, max(0.004, self._soft)

        def smooth(edge: float, value: np.ndarray) -> np.ndarray:
            t = np.clip((value - edge) / soft, 0, 1)
            return t * t * (3 - 2 * t)

        if self._around:
            soft /= 2
            away = np.abs((at - (low + high) / 2 + 0.5) % 1 - 0.5)
            return 1 - smooth((high - low) / 2, away)
        return smooth(low - soft, at) * (1 - smooth(high, at))

    def _colors(self, at: np.ndarray) -> np.ndarray:
        if self._kind == "luma":
            return np.repeat(at[:, None], 3, axis=1)
        spots = [(x, 0.75, 0.85) if self._around else (self._hue, x, 0.8) for x in at]
        return np.array([colorsys.hsv_to_rgb(*spot) for spot in spots])

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        colors, area = theme.current, self._area()
        at = (np.arange(int(area.width())) + 0.5) / int(area.width())
        lane = np.array(QColor(colors.lane).getRgb()[:3])
        part = 0.12 + 0.88 * self._strength(at)[:, None]
        line = (lane + (255 * self._colors(at) - lane) * part).round().astype(np.uint8)
        image = QImage(line.tobytes(), len(at), 1, 3 * len(at), QImage.Format.Format_RGB888)
        shape = QPainterPath()
        shape.addRoundedRect(area, 4, 4)
        painter.setClipPath(shape)
        painter.drawImage(area, image)
        painter.setClipping(False)
        for value in self._range:
            x = self._x(value)
            for color, width in ((QColor(0, 0, 0, 150), 5.0), (QColor("#ffffff"), 2.6)):
                pen = QPen(color, width)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                painter.setPen(pen)
                painter.drawLine(QPointF(x, 3.5), QPointF(x, self.height() - 3.5))


class ZoneBox(QWidget):
    """Réglages propres à une zone : sa forme, puis les couleurs qu'elle vise."""

    changing = Signal(dict)
    changed = Signal(dict)
    key_toggled = Signal(object)  # noms des réglages concernés
    key_menu_requested = Signal(object, object)  # noms, bouton
    revealed = Signal(bool)  # montrer ce qui est choisi

    def __init__(self, pipette: QWidget):
        super().__init__()
        self.rows: dict[str, Row] = {}
        self.shape = Choice()
        for key, label in SHAPES.items():
            self.shape.addItem(label, key)
        self.shape.activated.connect(
            lambda _index: self.changed.emit({"shape": self.shape.currentData()})
        )
        self.invert = Check("Inverser")
        self.invert.setToolTip("Régler ce qui est en dehors")
        self.invert.clicked.connect(lambda on: self.changed.emit({"invert": on}))
        self.reveal = QPushButton("Montrer la zone", objectName="small", checkable=True)
        self.reveal.setToolTip("Éteindre le reste de l'image, pour voir ce qui est choisi")
        self.reveal.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.reveal.clicked.connect(self.revealed)
        self.form = form = Section("Zone", "Couleur", self.reveal)
        form.add_line("Forme", self.shape, self.invert)
        self._add_row(form, Field("soft", "Douceur"))
        self._add_row(form, Field("amount", "Intensité"), keyed=True)
        self._add_row(form, Field("blur", "Flouter"), keyed=True)
        self._add_row(form, Field("erase", "Effacer"), keyed=True)
        self.place_key = self._key(PLACE)
        self.place = Section("Place de la forme", "Couleur", self.place_key, opened=False)
        for field in (
            Field("x", "Horizontal", decimals=1, low=-0.5, high=0.5),
            Field("y", "Vertical", decimals=1, low=-0.5, high=0.5),
            Field("width", "Largeur", low=0.01, high=1.5),
            Field("height", "Hauteur", low=0.01, high=1.5),
            Field("rotation", "Rotation", 1, "°", 1, -180, 180),
        ):
            self._add_row(self.place, field)
        clear = IconButton("reset", "Prendre toutes les couleurs")
        clear.clicked.connect(lambda: self._reset(KEY))
        self.colors = Section("Couleurs visées", "Couleur", pipette, clear)
        self.bars = {}
        for kind, name in (("hue", "Teinte"), ("vivid", "Saturation"), ("luma", "Luminosité")):
            self.bars[kind] = bar = RangeBar(kind, f"{name} visée")
            bar.changing.connect(self.changing)
            bar.changed.connect(self.changed)
            self.colors.add_line(name, bar)
        self._add_row(self.colors, Field("key_soft", "Douceur", high=0.5))
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        for section in (form, self.place, self.colors):
            column.addWidget(section)

    def _add_row(self, section: Section, field: Field, keyed: bool = False) -> None:
        default = float(getattr(Zone(), field.name))
        row = Row(field, ZONE_LIMITS[field.name], default, keyed=keyed)
        row.changing.connect(lambda name, value: self.changing.emit({name: value}))
        row.changed.connect(lambda name, value: self.changed.emit({name: value}))
        if row.key:
            self._follow_key(row.key, (field.name,))
        self.rows[field.name] = row
        section.rows.addWidget(row)

    def _key(self, names: tuple[str, ...]) -> KeyButton:
        key = KeyButton()
        self._follow_key(key, names)
        return key

    def _follow_key(self, key: KeyButton, names: tuple[str, ...]) -> None:
        key.clicked.connect(lambda _on: self.key_toggled.emit(names))
        key.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        key.customContextMenuRequested.connect(
            lambda _spot: self.key_menu_requested.emit(names, key)
        )

    def _reset(self, names: tuple[str, ...]) -> None:
        self.changed.emit({name: getattr(Zone(), name) for name in names})

    def show_zone(self, clip: Clip, zone: Zone, at: int, node: bool = False) -> None:
        """`zone` : ses réglages sur l'image `at` du clip. `node` : c'est un nœud Masque."""
        self.form.fold.setText("Masque" if node else "Zone")
        self.reveal.setVisible(not node)  # l'éditeur de nœuds a le sien
        self.rows["erase"].setVisible(not node)
        self.rows["blur"].rename("Flou du bord" if node else "Flouter")
        self.shape.setCurrentIndex(self.shape.findData(zone.shape))
        self.invert.setChecked(zone.invert)
        for name, row in self.rows.items():
            row.show_value(getattr(zone, name))
        shaped, gradient = zone.shape != "all", zone.shape == "gradient"
        self.place.setVisible(shaped)
        self.rows["soft"].setVisible(shaped and not gradient)
        self.rows["width"].setVisible(not gradient)
        for bar in self.bars.values():
            bar.show_zone(zone)
        number = -zone.id if node else zone.id
        keys = [(self.rows[name].key, (name,)) for name in ("amount", "blur", "erase")]
        for key, names in (*keys, (self.place_key, PLACE)):
            found = [a for a in (clip.animation(in_zone(number, name)) for name in names) if a]
            here = len(found) == len(names)
            here = here and all(any(k.at == at for k in a.keys) for a in found)
            key.show_state(bool(found), here)
