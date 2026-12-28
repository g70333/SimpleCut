"""Suite d'effets sonores d'un clip, d'une piste ou de la sortie. Elle ne change rien elle-même :
elle demande par ses signaux."""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSettings, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..core.model import (
    PART_LIMITS,
    SOUND_ANIMATED,
    SOUND_PART,
    Clip,
    Points,
    Sound,
    Strip,
    in_zone,
)
from ..core.sounds import CHAINS, SOUNDS
from . import theme
from .color_page import PointCurve
from .icons import IconButton
from .rows import Field, Row
from .widgets import Check, Choice

# Comment montrer chaque réglage. Son nom dépend de l'effet : voir `SoundKind.settings`.
_FIELDS = {
    "mix": Field("mix", ""),
    "gain": Field("gain", "", 1, " dB", 1, -12, 18),
    "size": Field("size", "", 1, " s", 1, 0.1, 12, log=True),
    "time": Field("time", "", 1000, " ms", 0, 0.001, 1.5, log=True),
    "feedback": Field("feedback", ""),
    "damp": Field("damp", ""),
    "width": Field("width", "", low=0, high=2),
    "angle": Field("angle", "", 1, "°", 0, -180, 180),
    "distance": Field("distance", ""),
    "cutoff": Field("cutoff", "", 1, " Hz", 0, 20, 20000, log=True),
    "resonance": Field("resonance", ""),
    "drive": Field("drive", ""),
    "bits": Field("bits", "", 1, "", 1),
    "semitones": Field("semitones", "", 1, "", 1),
    "formant": Field("formant", "", 1, "", 1),
    "rate": Field("rate", "", 1, " Hz", 2, 0.05, 20, log=True),
    "depth": Field("depth", ""),
    "threshold": Field("threshold", "", 1, " dB", 1),
    "ratio": Field("ratio", "", 1, " : 1", 1, 1, 20, log=True),
    "attack": Field("attack", "", 1000, " ms", 0, 0, 0.2),
    "release": Field("release", "", 1000, " ms", 0, 0.01, 2, log=True),
    "punch": Field("punch", "", 1, " dB", 1, -12, 12),
    "sustain": Field("sustain", "", 1, " dB", 1, -12, 12),
}
_TIPS = {
    "mix": "Part du son transformé",
    "formant": "Taille du corps qui parle : plus grand si c'est négatif. 0 garde celui d'origine",
}


def sound_labels() -> dict[str, str]:
    """Nom de chaque réglage quand on ne sait pas de quel effet il vient."""
    found: dict[str, str] = {}
    for kind in SOUNDS.values():
        for name, label in kind.settings.items():
            found.setdefault(name, label)
    return found


class EqualizerCurve(PointCurve):
    """Niveau de chaque fréquence, de 20 Hz à 20 kHz, jusqu'à 24 dB de plus ou de moins."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(150)
        self.setToolTip("Cliquer sur la ligne pour ajouter un point, le tirer dehors pour l'ôter")
        self._spectrum = np.zeros(0)

    def show_spectrum(self, values: np.ndarray) -> None:
        """Force de chaque fréquence dans ce que l'on entend, de 0 à 1."""
        self._spectrum = values
        self.update()

    @staticmethod
    def _home(_name: str) -> Points:
        return ((0.0, 0.5), (1.0, 0.5))

    def _paint_guides(self, painter: QPainter) -> None:
        if self._spectrum.any():
            painter.save()
            shade = QColor(theme.current.quiet)
            shade.setAlpha(90)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(shade)
            last = len(self._spectrum) - 1
            tops = [self._spot(i / last, v) for i, v in enumerate(self._spectrum.tolist())]
            painter.drawPolygon(QPolygonF([self._spot(0, 0), *tops, self._spot(1, 0)]))
            painter.restore()
        for level in (0.25, 0.5, 0.75):
            painter.drawLine(self._spot(0, level), self._spot(1, level))
        font = painter.font()
        font.setPixelSize(9)
        painter.setFont(font)
        for frequency, label in ((100, "100"), (1000, "1k"), (10000, "10k")):
            x = math.log(frequency / 20) / math.log(1000)
            painter.drawLine(self._spot(x, 0), self._spot(x, 1))
            painter.save()
            painter.setPen(QColor(theme.current.quiet))
            painter.drawText(self._spot(x, 0) + QPointF(3, -3), label)
            painter.restore()

    def _reading(self, x: float, y: float) -> str:
        frequency = 20 * 1000**x
        shown = f"{frequency / 1000:.1f} kHz" if frequency >= 1000 else f"{frequency:.0f} Hz"
        return f"{shown.replace('.', ',')}   {(y - 0.5) * 48:+.1f} dB".replace(".", ",")


class HeadPad(QWidget):
    """Vue de dessus : la tête au milieu, et le son qu'on déplace autour."""

    changing = Signal(dict)
    changed = Signal(dict)

    def __init__(self):
        super().__init__(toolTip="Tirer le point pour placer le son autour de la tête")
        self.setFixedHeight(150)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._angle, self._far = 0.0, 0.0
        self._held = False

    def show_place(self, angle: float, far: float) -> None:
        if not self._held and (angle, far) != (self._angle, self._far):
            self._angle, self._far = angle, far
            self.update()

    def _radius(self) -> float:
        return self.height() / 2 - 10

    def _spot(self) -> QPointF:
        reach, turn = 26 + (self._radius() - 26) * self._far, math.radians(self._angle)
        center = QRectF(self.rect()).center()
        return center + QPointF(math.sin(turn), -math.cos(turn)) * reach

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._held = True
            self.mouseMoveEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if not self._held:
            return
        way = event.position() - QRectF(self.rect()).center()
        far = (math.hypot(way.x(), way.y()) - 26) / (self._radius() - 26)
        angle = math.degrees(math.atan2(way.x(), -way.y()))
        # Le tour le plus proche : passer derrière ne fait pas revenir par devant.
        angle += 360 * round((self._angle - angle) / 360)
        self._angle, self._far = round(angle, 1), round(min(1, max(0, far)), 3)
        self.update()
        self.changing.emit(self._values())

    def mouseReleaseEvent(self, event) -> None:
        if self._held and event.button() == Qt.MouseButton.LeftButton:
            self._held = False
            self.changed.emit(self._values())

    def _values(self) -> dict[str, float]:
        return {"angle": self._angle, "distance": self._far}

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        colors, center = theme.current, QRectF(self.rect()).center()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(colors.lane))
        painter.drawRoundedRect(QRectF(self.rect()), 7, 7)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(colors.border), 1))
        for part in (0.5, 1.0):
            size = 26 + (self._radius() - 26) * part
            painter.drawEllipse(center, size, size)
        painter.setPen(QPen(QColor(colors.quiet), 1.6))
        painter.drawPolyline(  # le nez, vers le haut
            [center + QPointF(-4, -11), center + QPointF(0, -17), center + QPointF(4, -11)]
        )
        painter.setBrush(QColor(colors.raised))
        painter.drawEllipse(center, 11, 12)
        for side in (-1, 1):
            painter.drawEllipse(center + QPointF(12.5 * side, 0), 2, 4)
        painter.setBrush(QColor(colors.text))
        painter.setPen(QPen(QColor(colors.lane), 2))
        painter.drawEllipse(self._spot(), 7, 7)


class PlaceButton(QPushButton):
    """Fichier dont un effet prend la résonance."""

    changed = Signal(dict)

    def __init__(self):
        super().__init__("Choisir un son…")
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.clicked.connect(self._browse)

    def show_file(self, path: str) -> None:
        name = os.path.basename(path) or "Choisir un son…"
        lost = " (introuvable)" if path and not os.path.exists(path) else ""
        elide = Qt.TextElideMode.ElideMiddle
        self.setText(self.fontMetrics().elidedText(name, elide, 190) + lost)
        self.setToolTip(
            path or "Un claquement de mains ou un ballon qui éclate, enregistré dans le lieu voulu"
        )

    def _browse(self) -> None:
        folder = QSettings().value("place_folder", "", str)
        kinds = "Sons (*.wav *.flac *.aif *.aiff *.mp3 *.ogg *.opus *.m4a)"
        path, _kind = QFileDialog.getOpenFileName(self, "Son d'un lieu", folder, kinds)
        if path:
            QSettings().setValue("place_folder", str(Path(path).parent))
            self.changed.emit({"file": path})


class SoundCard(QFrame):
    """Un effet : en service ou non, sa variante et ses réglages."""

    changing = Signal(dict)  # réglages de l'effet, sans son numéro
    changed = Signal(dict)
    key_toggled = Signal(object)
    key_menu_requested = Signal(object, object)
    removed = Signal()
    moved = Signal(int)  # de combien de places

    def __init__(self, sound: Sound, keyed: bool):
        super().__init__(objectName="card")
        kind = self.kind = SOUNDS[sound.kind]
        self.on = Check(kind.label)
        self.on.setToolTip(kind.about)
        self.on.clicked.connect(lambda on: self.changed.emit({"on": on}))
        self.up = IconButton("up", "Appliquer plus tôt")
        self.down = IconButton("down", "Appliquer plus tard")
        self.up.clicked.connect(lambda: self.moved.emit(-1))
        self.down.clicked.connect(lambda: self.moved.emit(1))
        close = self.close_button = IconButton("close", f"Retirer : {kind.label}")
        close.clicked.connect(self.removed)
        head = QHBoxLayout()
        head.setSpacing(0)
        head.addWidget(self.on, 1)
        for button in (self.up, self.down, close):
            head.addWidget(button)
        self._body = QWidget()
        rows = QVBoxLayout(self._body)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(2)
        self.mode = Choice()
        for name, label in kind.modes.items():
            self.mode.addItem(label, name)
        self.mode.setVisible(bool(kind.modes))
        self.mode.activated.connect(
            lambda _index: self.changed.emit({"mode": self.mode.currentData()})
        )
        rows.addWidget(self.mode)
        self.curve = self.pad = self.file = None
        if sound.kind == "eq":
            self.curve = EqualizerCurve()
            tool = self.curve
        elif sound.kind == "around":
            self.pad = tool = HeadPad()
        elif sound.kind == "place":
            self.file = tool = PlaceButton()
        else:
            tool = None
        if tool:
            if tool is not self.file:
                tool.changing.connect(self.changing)
            tool.changed.connect(self.changed)
            rows.addWidget(tool)
        self.rows: dict[str, Row] = {}
        for name, label in kind.settings.items():
            start = kind.start.get(name, getattr(Sound(), name))
            row = Row(_FIELDS[name], PART_LIMITS[name], start, keyed=name in SOUND_ANIMATED)
            row.rename(label)
            row.setToolTip(_TIPS.get(name, ""))
            row.key and row.key.setVisible(keyed)
            row.changing.connect(lambda name, value: self.changing.emit({name: value}))
            row.changed.connect(lambda name, value: self.changed.emit({name: value}))
            if row.key:
                row.key.clicked.connect(lambda _on, name=name: self.key_toggled.emit(name))
                row.key.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
                row.key.customContextMenuRequested.connect(
                    lambda _spot, name=name, key=row.key: self.key_menu_requested.emit(name, key)
                )
            self.rows[name] = row
            rows.addWidget(row)
        column = QVBoxLayout(self)
        column.setContentsMargins(8, 4, 4, 8)
        column.setSpacing(4)
        column.addLayout(head)
        column.addWidget(self._body)

    def show_sound(self, sound: Sound, first: bool, last: bool) -> None:
        self.on.setChecked(sound.on)
        self._body.setEnabled(sound.on)
        self.up.setEnabled(not first)
        self.down.setEnabled(not last)
        with QSignalBlocker(self.mode):
            self.mode.setCurrentIndex(max(0, self.mode.findData(sound.mode)))
        for name, row in self.rows.items():
            row.show_value(getattr(sound, name))
        if self.curve:
            self.curve.show_points("curve", sound.curve)
        if self.pad:
            self.pad.show_place(sound.angle, sound.distance)
        if self.file:
            self.file.show_file(sound.file)


class RackBox(QWidget):
    """Les effets, dans l'ordre où le son les traverse."""

    changing = Signal(dict)  # réglages sous leur nom complet, comme `sound2.mix`
    changed = Signal(dict)
    key_toggled = Signal(object)
    key_menu_requested = Signal(object, object)
    added = Signal(str)
    chained = Signal(list)  # remplacer tous les effets par ceux-ci
    removed = Signal(int)
    moved = Signal(int, int)  # effet, nouvelle place

    def __init__(self, keyed: bool = True):
        super().__init__()
        self._keyed = keyed
        self.cards: dict[int, SoundCard] = {}
        self._shape: tuple = ()
        self.more = QPushButton("Ajouter un effet sonore")
        self.more.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.more.clicked.connect(lambda: self.offer(self.more))
        self._column = QVBoxLayout(self)
        self._column.setContentsMargins(0, 0, 0, 0)
        self._column.setSpacing(6)
        self._column.addWidget(self.more)

    @property
    def equalizers(self) -> list[EqualizerCurve]:
        """Courbes d'égaliseur que l'on voit."""
        return [c.curve for c in self.cards.values() if c.curve and c.curve.isVisible()]

    def menu(self) -> QMenu:
        """Les suites toutes prêtes, puis chaque effet, rangé par famille et expliqué au survol."""
        menu, groups = QMenu(self), {}
        ready = menu.addMenu("Tout prêts")
        for label, group, chain in CHAINS.values():
            if group not in groups:
                groups[group] = ready.addMenu(group)
            groups[group].addAction(label, lambda chain=chain: self.chained.emit(chain))
        menu.addSeparator()
        for name, kind in SOUNDS.items():
            if kind.group not in groups:
                groups[kind.group] = menu.addMenu(kind.group)
                groups[kind.group].setToolTipsVisible(True)
            action = groups[kind.group].addAction(
                kind.label, lambda name=name: self.added.emit(name)
            )
            action.setToolTip(kind.about)
        return menu

    def offer(self, button: QWidget) -> None:
        self.menu().exec(button.mapToGlobal(button.rect().bottomLeft()))

    def show_sounds(self, sounds: tuple[Sound, ...], owner: object = None) -> None:
        """`owner` : à qui sont ces effets. Quand il change, un geste en cours est oublié."""
        shape = owner, tuple((s.id, s.kind) for s in sounds)
        if shape != self._shape:
            self._shape = shape
            for card in self.cards.values():
                self._column.removeWidget(card)
                card.hide()
                card.deleteLater()
            self.cards = {s.id: self._card(s) for s in sounds}
            for place, card in enumerate(self.cards.values()):
                self._column.insertWidget(place, card)
        for place, sound in enumerate(sounds):
            self.cards[sound.id].show_sound(sound, not place, place == len(sounds) - 1)

    def show_keys(self, clip: Clip, at: int) -> None:
        """Losanges des images clés, à l'image `at` du clip."""
        for number, card in self.cards.items():
            for name, row in card.rows.items():
                if row.key:
                    animation = clip.animation(in_zone(SOUND_PART + number, name))
                    here = bool(animation) and any(k.at == at for k in animation.keys)
                    row.key.show_state(animation is not None, here)

    def show_strip(self, strip: Strip, owner: object) -> None:
        self.show_sounds(strip.sounds, owner)

    def _card(self, sound: Sound) -> SoundCard:
        card, number = SoundCard(sound, self._keyed), sound.id

        def named(values: dict) -> dict:
            return {in_zone(SOUND_PART + number, name): value for name, value in values.items()}

        def full(name: str) -> tuple[str, ...]:
            return (in_zone(SOUND_PART + number, name),)

        card.changing.connect(lambda values: self.changing.emit(named(values)))
        card.changed.connect(lambda values: self.changed.emit(named(values)))
        card.key_toggled.connect(lambda name: self.key_toggled.emit(full(name)))
        card.key_menu_requested.connect(
            lambda name, button: self.key_menu_requested.emit(full(name), button)
        )
        card.removed.connect(lambda: self.removed.emit(number))
        card.moved.connect(lambda by: self.moved.emit(number, list(self.cards).index(number) + by))
        return card
