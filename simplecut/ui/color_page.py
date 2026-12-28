"""Étalonnage à la souris : roues de couleur, courbes et tables de couleurs."""

from __future__ import annotations

import colorsys
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSettings, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QConicalGradient, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..core.model import (
    CURVES,
    HUE_CURVES,
    MOST_POINTS,
    WHEELS,
    Clip,
    Grade,
    Points,
    ProjectError,
    in_zone,
)
from ..render.cube import load_cube
from ..render.grade import curve, toward
from . import theme
from .rows import Field, KeyButton, Row
from .widgets import Choice

_NAMES = {
    "lift": "Ombres",
    "gamma": "Tons moyens",
    "gain": "Hautes lumières",
    "offset": "Ensemble",
}
LABELS = {  # réglages animés, dans la page des images clés
    f"{wheel}{part}": f"{_NAMES[wheel]}, {what}"
    for wheel in WHEELS
    for part, what in (("_x", "vers le bleu"), ("_y", "vers le rouge"), ("", "niveau"))
} | {"lut_amount": "Intensité de la LUT"}
_FINE = 0.25  # la touche Maj ralentit le geste


def wheel_fields(wheel: str) -> tuple[str, str, str]:
    return f"{wheel}_x", f"{wheel}_y", wheel


class Wheel(QWidget):
    """Disque de couleurs, aux directions du vecteurscope. Le point suit la souris, et l'effet
    grandit de plus en plus vite en s'éloignant du centre."""

    changing = Signal(float, float)
    changed = Signal(float, float)

    def __init__(self, name: str):
        super().__init__(toolTip="Maj : plus fin. Double-clic : rétablir la couleur")
        self.setAccessibleName(f"Couleur : {name}")
        self.setFixedSize(112, 112)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._value = 0.0, 0.0
        self._last: QPointF | None = None  # souris, pendant un geste
        self._spot = QPointF()  # point tenu, le centre en 0 et le bord en 1
        self._moved = False

    def show_value(self, x: float, y: float) -> None:
        if self._last is None and (x, y) != self._value:
            self._value = x, y
            self.update()

    @property
    def _reach(self) -> float:
        return self.width() / 2 - 12

    def _place(self) -> QPointF:
        """Du réglage au point, dont la distance au centre est la racine de la force."""
        x, y = self._value
        size = math.hypot(x, y)
        return QPointF(x, -y) / math.sqrt(size) if size else QPointF()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._last, self._spot, self._moved = event.position(), self._place(), False

    def mouseMoveEvent(self, event) -> None:
        if self._last is None:
            return
        fine = event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        self._spot += (event.position() - self._last) / self._reach * (_FINE if fine else 1)
        self._last, self._moved = event.position(), True
        size = math.hypot(self._spot.x(), self._spot.y())
        if size > 1:
            self._spot, size = self._spot / size, 1.0
        self._value = round(self._spot.x() * size, 4), round(-self._spot.y() * size, 4)
        self.update()
        self.changing.emit(*self._value)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._last is None:
            return
        self._last = None
        if self._moved:
            self.changed.emit(*self._value)

    def mouseDoubleClickEvent(self, event) -> None:
        self.changed.emit(0.0, 0.0)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        colors, center = theme.current, QRectF(self.rect()).center()
        ring = self.width() / 2 - 4
        rainbow = QConicalGradient(center, 0)
        for step in range(25):
            angle = 2 * math.pi * step / 24
            rainbow.setColorAt(step / 24, _vivid(math.cos(angle), math.sin(angle)))
        painter.setPen(QPen(rainbow, 4))
        painter.setBrush(QColor(colors.lane))
        painter.drawEllipse(center, ring, ring)
        painter.setPen(QPen(QColor(colors.border), 1))
        for way in (QPointF(ring - 8, 0), QPointF(0, ring - 8)):
            painter.drawLine(center - way, center + way)
        place = self._spot if self._last else self._place()
        spot = center + place * self._reach
        painter.setPen(QPen(QColor(colors.quiet), 1))
        painter.drawLine(center, spot)
        size = min(1.0, math.hypot(place.x(), place.y()) * 1.5)
        painter.setBrush(_vivid(place.x(), -place.y(), size) if size else QColor(colors.lane))
        painter.setPen(QPen(QColor(colors.text), 1.8))
        painter.drawEllipse(spot, 5, 5)


def _vivid(x: float, y: float, strength: float = 0.8) -> QColor:
    """Couleur montrée pour une direction du vecteurscope."""
    tint = toward(x, y)
    most = max(map(abs, tint)) or 1.0
    return QColor.fromRgbF(*(0.5 + 0.5 * strength * c / most for c in tint))


class WheelBox(QWidget):
    """Une roue, son niveau et son image clé."""

    changing = Signal(dict)
    changed = Signal(dict)

    def __init__(self, wheel: str):
        super().__init__()
        self._wheel = wheel
        label = QLabel(_NAMES[wheel], objectName="quiet", toolTip="Double-clic : rétablir")
        label.mouseDoubleClickEvent = lambda _event: self.changed.emit(
            dict.fromkeys(wheel_fields(wheel), 0.0)
        )
        self.key = KeyButton()
        self.disc = Wheel(_NAMES[wheel])
        self.level = Row(Field(wheel, f"Niveau : {_NAMES[wheel]}", suffix=""), compact=True)
        head = QHBoxLayout()
        head.setContentsMargins(4, 0, 0, 0)
        head.addWidget(label, 1)
        head.addWidget(self.key)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 6)
        column.setSpacing(2)
        column.addLayout(head)
        column.addWidget(self.disc, 0, Qt.AlignmentFlag.AlignHCenter)
        column.addWidget(self.level)
        across, up, _level = wheel_fields(wheel)
        self.disc.changing.connect(lambda x, y: self.changing.emit({across: x, up: y}))
        self.disc.changed.connect(lambda x, y: self.changed.emit({across: x, up: y}))
        self.level.changing.connect(lambda name, value: self.changing.emit({name: value}))
        self.level.changed.connect(lambda name, value: self.changed.emit({name: value}))

    def show_clip(self, clip: Clip, grade: Grade, at: int, zone: int) -> None:
        names = wheel_fields(self._wheel)
        x, y, level = (getattr(grade, name) for name in names)
        self.disc.show_value(x, y)
        self.level.show_value(level)
        found = [a for a in (clip.animation(in_zone(zone, name)) for name in names) if a]
        here = len(found) == 3 and all(any(k.at == at for k in a.keys) for a in found)
        self.key.show_state(bool(found), here)


class Wheels(QWidget):
    changing = Signal(dict)
    changed = Signal(dict)
    key_toggled = Signal(object)  # noms des réglages concernés
    key_menu_requested = Signal(object, object)  # noms, bouton

    def __init__(self):
        super().__init__()
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        self.boxes = {wheel: WheelBox(wheel) for wheel in WHEELS}
        for index, (wheel, box) in enumerate(self.boxes.items()):
            box.changing.connect(self.changing)
            box.changed.connect(self.changed)
            names = wheel_fields(wheel)
            box.key.clicked.connect(lambda _on, names=names: self.key_toggled.emit(names))
            box.key.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            box.key.customContextMenuRequested.connect(
                lambda _spot, names=names, key=box.key: self.key_menu_requested.emit(names, key)
            )
            grid.addWidget(box, index // 2, index % 2)

    def show_clip(self, clip: Clip, grade: Grade, at: int, zone: int = 0) -> None:
        """`grade` : étalonnage sur l'image `at` du clip, celui d'une zone ou de toute l'image."""
        for box in self.boxes.values():
            box.show_clip(clip, grade, at, zone)


_STARTS: dict[str, Points] = {  # points montrés quand une courbe est neutre
    **dict.fromkeys(CURVES, ((0.0, 0.0), (1.0, 1.0))),
    **dict.fromkeys(HUE_CURVES, tuple((round(i / 6, 4), 0.5) for i in range(6))),
}
_LINES = {"curve_red": "#e2645f", "curve_green": "#5fb56a", "curve_blue": "#6a93e6"}
_NEAR = 11  # pixels
_APART = 0.01  # écart le plus petit entre deux points


class PointCurve(QWidget):
    """Courbe passant par des points. Un clic en ajoute un, le tirer dehors le retire."""

    changing = Signal(dict)
    changed = Signal(dict)

    def __init__(self):
        super().__init__()
        self.setFixedHeight(196)
        self.setMouseTracking(True)
        self.name = CURVES[0]
        self._points: Points = _STARTS[self.name]
        self._held: int | None = None  # point tenu
        self._before = self._start = self._points  # avant le geste, et avec le point tenu
        self._offset = QPointF()

    def show_points(self, name: str, points: Points) -> None:
        points = points or self._home(name)
        if self._held is None and (name, points) != (self.name, self._points):
            self.name, self._points = name, points
            self.update()

    @staticmethod
    def _home(name: str) -> Points:
        """Points montrés quand cette courbe est neutre."""
        return _STARTS[name]

    # --- Coordonnées

    @property
    def _around(self) -> bool:
        return self.name in HUE_CURVES

    def _area(self) -> QRectF:
        return QRectF(self.rect()).adjusted(8, 8, -8, -8)

    def _spot(self, x: float, y: float) -> QPointF:
        area = self._area()
        return QPointF(area.left() + x * area.width(), area.bottom() - y * area.height())

    def _value(self, spot: QPointF) -> tuple[float, float]:
        area = self._area()
        return (spot.x() - area.left()) / area.width(), (area.bottom() - spot.y()) / area.height()

    def _at(self, x: float) -> float:
        return float(curve(self._points, np.array([x]), self._around)[0])

    def _nearest(self, spot: QPointF) -> int | None:
        gaps = [(self._spot(*p) - spot).manhattanLength() for p in self._points]
        best = min(range(len(gaps)), key=gaps.__getitem__, default=None)
        return best if best is not None and gaps[best] < _NEAR * 1.4 else None

    # --- Souris

    def _insert(self, x: float, y: float) -> int:
        """Ajoute un point, ou retrouve celui qui est déjà là. Donne sa place."""
        near = [i for i, (place, _) in enumerate(self._points) if abs(place - x) < _APART]
        if near or len(self._points) >= MOST_POINTS:
            return near[0] if near else min(
                range(len(self._points)), key=lambda i: abs(self._points[i][0] - x)
            )  # fmt: skip
        point = round(x, 4), round(y, 4)
        self._points = tuple(sorted((*self._points, point)))
        return self._points.index(point)

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        spot = event.position()
        self._before, held = self._points, self._nearest(spot)
        if held is None:
            x, _y = self._value(spot)
            if not 0 <= x <= 1 or abs(self._spot(x, self._at(x)).y() - spot.y()) > 2 * _NEAR:
                return
            held = self._insert(x, self._at(x))
        self._held, self._offset = held, self._spot(*self._points[held]) - spot
        self._start = self._points
        self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._held is None:
            near = self._nearest(event.position()) is not None
            shape = Qt.CursorShape.PointingHandCursor if near else Qt.CursorShape.CrossCursor
            self.setCursor(shape)
            return
        others = [p for i, p in enumerate(self._start) if i != self._held]
        least = 1 if self._around else 2
        away = not QRectF(self.rect()).adjusted(-24, -24, 24, 24).contains(event.position())
        if away and len(others) >= least:
            self._points = tuple(others)
        else:
            x, y = self._value(event.position() + self._offset)
            low, high = self._room(self._held)
            x, y = min(high, max(low, x)), min(1.0, max(0.0, y))
            if self._around and abs(y - 0.5) * self._area().height() < 3:
                y = 0.5  # la ligne neutre se retrouve facilement
            self._points = tuple(sorted((*others, (round(x, 4), round(y, 4)))))
        self.update()
        self.changing.emit({self.name: self._kept()})

    def _room(self, index: int) -> tuple[float, float]:
        """Entrées possibles pour un point, entre ses voisins."""
        places = [x for x, _y in self._start]
        if self._around and len(places) > 1:  # le premier et le dernier sont voisins
            places = [places[-1] - 1, *places, places[0] + 1]
        else:
            places = [-_APART, *places, 1 + _APART]
        return max(0.0, places[index] + _APART), min(1.0, places[index + 2] - _APART)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._held is None:
            return
        self._held = None
        self.update()
        if self._points != self._before:
            self.changed.emit({self.name: self._kept()})

    def mouseDoubleClickEvent(self, event) -> None:
        held = self._nearest(event.position())
        if held is not None:
            self._remove(held)

    def contextMenuEvent(self, event) -> None:
        held = self._nearest(QPointF(event.pos()))
        menu = QMenu(self)
        remove = menu.addAction("Retirer ce point", lambda: self._remove(held))
        remove.setEnabled(held is not None and self._removable())
        menu.addAction("Rétablir cette courbe", lambda: self.changed.emit({self.name: ()}))
        menu.exec(event.globalPos())

    def _removable(self) -> bool:
        return len(self._points) > (1 if self._around else 2)

    def _remove(self, index: int) -> None:
        if self._removable():
            self._points = tuple(p for i, p in enumerate(self._points) if i != index)
            self.update()
            self.changed.emit({self.name: self._kept()})

    def _kept(self) -> Points:
        """Points à enregistrer : aucun si la courbe est revenue à son départ."""
        return () if self._points == self._home(self.name) else self._points

    def add(self, x: float) -> None:
        """Ajoute un point sur la courbe, à cette entrée. Une teinte est aussi isolée du reste."""
        for place in ((x - 0.06) % 1, (x + 0.06) % 1, x) if self._around else (x,):
            self._insert(place, self._at(place))
        self.update()
        self.changed.emit({self.name: self._kept()})

    # --- Dessin

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        colors, area = theme.current, self._area()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(colors.lane))
        painter.drawRoundedRect(QRectF(self.rect()), 7, 7)
        if self._around:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.setOpacity(0.45)
            painter.drawImage(area, _meaning(self.name))
            painter.setOpacity(1)
        painter.setPen(QPen(QColor(colors.border), 1))
        self._paint_guides(painter)
        at = np.linspace(0, 1, int(area.width()) + 1)
        values = curve(self._points, at, self._around)
        painter.setPen(QPen(QColor(_LINES.get(self.name, colors.text)), 1.8))
        painter.drawPolyline(QPolygonF([self._spot(x, y) for x, y in zip(at, values, strict=True)]))
        for index, point in enumerate(self._points):
            painter.setPen(QPen(QColor(colors.text), 1.5))
            painter.setBrush(QColor(colors.text if index == self._held else colors.lane))
            painter.drawEllipse(self._spot(*point), 4, 4)
        if self._held is not None and self._held < len(self._points):
            painter.setPen(QColor(colors.text))
            painter.drawText(area.adjusted(4, 2, -4, 0), self._reading(*self._points[self._held]))

    def _paint_guides(self, painter: QPainter) -> None:
        for part in (0.25, 0.5, 0.75):
            painter.drawLine(self._spot(0, part), self._spot(1, part))
            if not self._around:
                painter.drawLine(self._spot(part, 0), self._spot(part, 1))
        if not self._around:
            painter.drawLine(self._spot(0, 0), self._spot(1, 1))

    def _reading(self, x: float, y: float) -> str:
        if self.name == "hue_hue":
            return f"{(y - 0.5) * 360:+.0f}°"
        if self.name == "hue_saturation":
            return f"{y * 200:.0f} %"
        if self.name == "hue_luma":
            return f"{100 * 2 ** (2 * y - 1):.0f} %"
        return f"{x * 100:.0f} → {y * 100:.0f}"


@lru_cache(maxsize=8)
def _meaning(name: str) -> QImage:
    """Fond d'une courbe par teinte : la couleur qu'on obtient à chaque hauteur."""
    width, height = 96, 48
    image = np.empty((height, width, 3), np.uint8)
    for row, column in np.ndindex(height, width):
        hue, rise = column / (width - 1), 1 - row / (height - 1)
        saturation, value = 0.62, 0.62
        if name == "hue_hue":
            hue += rise - 0.5
        elif name == "hue_saturation":
            saturation = 0.9 * rise
        else:
            value = 0.15 + 0.8 * rise
        image[row, column] = [255 * c for c in colorsys.hsv_to_rgb(hue % 1, saturation, value)]
    return QImage(image.data, width, height, 3 * width, QImage.Format.Format_RGB888).copy()


class Tones(QWidget):
    """Choix d'une courbe, et la courbe."""

    changing = Signal(dict)
    changed = Signal(dict)

    def __init__(self):
        super().__init__()
        self.editor = PointCurve()
        self.editor.changing.connect(self.changing)
        self.editor.changed.connect(self.changed)
        self._grade = Grade()
        self._tabs: dict[str, QPushButton] = {}
        group, line = QButtonGroup(self), QHBoxLayout()
        line.setSpacing(0)
        for name, text, tip in (
            ("curve", "RVB", "Les trois couleurs ensemble"),
            ("curve_red", "R", "Rouge"),
            ("curve_green", "V", "Vert"),
            ("curve_blue", "B", "Bleu"),
            ("hue_hue", "Teinte", "Teinte selon la teinte : changer une couleur en une autre"),
            ("hue_saturation", "Satur.", "Saturation selon la teinte"),
            ("hue_luma", "Lum.", "Luminosité selon la teinte"),
        ):
            tab = QPushButton(text, objectName="small", checkable=True, toolTip=tip)
            tab.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            tab.clicked.connect(lambda _on, name=name: self.choose(name))
            group.addButton(tab)
            line.addWidget(tab)
            self._tabs[name] = tab
            if name == CURVES[-1]:
                line.addStretch()
        self._tabs["curve"].setChecked(True)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 6)
        column.setSpacing(4)
        column.addLayout(line)
        column.addWidget(self.editor)
        self._texts = {name: tab.text() for name, tab in self._tabs.items()}

    def choose(self, name: str) -> None:
        self._tabs[name].setChecked(True)
        self.editor.show_points(name, getattr(self._grade, name))

    def show_grade(self, grade: Grade) -> None:
        self._grade = grade
        for name, tab in self._tabs.items():
            used = " •" if getattr(grade, name) else ""
            if tab.text() != self._texts[name] + used:
                tab.setText(self._texts[name] + used)
        self.editor.show_points(self.editor.name, getattr(grade, self.editor.name))

    def before(self) -> dict:
        """Réglages à neutraliser pour voir l'image telle qu'elle arrive à cette courbe."""
        names = (*HUE_CURVES, "saturation", "lut")
        if self.editor.name not in HUE_CURVES:
            names += CURVES if self.editor.name == "curve" else CURVES[1:]
        return {name: getattr(Grade(), name) for name in names}

    def aim(self, color: tuple[float, float, float]) -> None:
        """Ajoute le point qui règle cette couleur de l'image."""
        name = self.editor.name
        if name in HUE_CURVES:
            if max(color) - min(color) < 0.05:
                raise ProjectError("Cet endroit n'a pas assez de couleur pour une courbe de teinte")
            self.editor.add(colorsys.rgb_to_hsv(*color)[0])
            return
        luma = 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]
        self.editor.add(min(1.0, dict(zip(CURVES, (luma, *color), strict=True))[name]))


class LutChoice(Choice):
    """Tables de couleurs du dernier dossier ouvert. Les survoler montre leur effet."""

    changing = Signal(dict)
    changed = Signal(dict)
    failed = Signal(str)

    def __init__(self):
        super().__init__()
        self._path = ""
        self._listed: tuple[str, list[str]] | None = None
        self._tried = False
        self.setAccessibleName("Table de couleurs")
        self.activated.connect(self._choose)
        self.highlighted.connect(self._try)

    def show_lut(self, path: str) -> None:
        if path != self._path or self._listed is None:
            self._path = path
            self._fill()

    def _files(self) -> list[str]:
        folder = QSettings().value("lut_folder", "", str)
        try:
            files = Path(folder).glob("*.cube") if folder else ()
            files = [str(f) for f in sorted(files, key=lambda f: f.name.casefold())[:300]]
        except OSError:
            files = []
        if self._path and self._path not in files:
            files.insert(0, self._path)
        return files

    def _fill(self) -> None:
        files = self._files()
        with QSignalBlocker(self):
            if (self._path, files) != self._listed:
                self._listed = self._path, files
                self.clear()
                self.addItem("Aucune", "")
                for file in files:
                    lost = "" if os.path.exists(file) else " (introuvable)"
                    self.addItem(Path(file).stem + lost, file)
                self.insertSeparator(self.count())
                self.addItem("Parcourir…", None)
            self.setCurrentIndex(max(0, self.findData(self._path)))
        self.setToolTip(self._path)

    def showPopup(self) -> None:
        self._fill()  # le contenu du dossier a pu changer
        super().showPopup()

    def hidePopup(self) -> None:
        super().hidePopup()
        if self._tried:
            self._tried = False
            self.changing.emit({"lut": self._path})

    def _try(self, index: int) -> None:
        path = self.itemData(index)
        if path is not None and (path != self._path or self._tried):
            self._tried = True
            self.changing.emit({"lut": path})

    def _choose(self, index: int) -> None:
        self._tried = False
        path = self.itemData(index)
        if path is None:
            folder = os.path.dirname(self._path) or QSettings().value("lut_folder", "", str)
            path, _filter = QFileDialog.getOpenFileName(
                self.window(), "Table de couleurs", folder, "Tables de couleurs (*.cube)"
            )
            if not path:
                self._fill()
                self.changing.emit({"lut": self._path})
                return
        self.take(path)

    def take(self, path: str) -> None:
        """Applique un fichier, après avoir vérifié qu'il se lit."""
        try:
            if path:
                load_cube(path)
                QSettings().setValue("lut_folder", os.path.dirname(path))
        except ProjectError as error:
            self.failed.emit(str(error))
            path = self._path
        self.changed.emit({"lut": path})
        self._fill()
