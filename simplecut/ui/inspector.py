"""Inspecteur : réglages du clip sélectionné, ou format du projet."""

from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QAbstractButton,
    QButtonGroup,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..core.effects import EFFECTS
from ..core.made import read_recipe
from ..core.model import (
    ANIMATED,
    COLOR_FIELDS,
    CURVES,
    CUTOUT_FIELDS,
    EASES,
    HUE_CURVES,
    NODE_EFFECTS,
    PIN_PART,
    SPEAKERS,
    SPEEDS,
    TITLE_LIMITS,
    TRANSITIONS,
    VIDEO,
    WHEELS,
    ZONE_ANIMATED,
    Clip,
    Look,
    Node,
    Project,
    Title,
    in_zone,
    is_sound,
    part_name,
    part_of,
)
from ..core.sounds import SOUNDS
from ..export.formats import FRAME_RATES
from ..media import fonts
from ..render.cutout import MATTE
from .between_box import BetweenBox
from .color_page import LABELS, LutChoice, Tones, Wheels, wheel_fields
from .curves import CurveEditor, ease_name
from .effect_section import EffectSection, effect_of
from .effects_page import PRESETS, FollowTool, ScreenTool, effect_shown
from .font_picker import FontButton
from .icons import IconButton
from .made_box import MadeBox
from .node_page import NodeBox
from .puppet_page import PIN_LABELS, PuppetTool
from .rack import RackBox, sound_labels
from .room import FIELDS as SURROUND
from .room import LISTENING, MOVES, Room
from .rows import LABEL, Field, Row, Section
from .sound_page import SpeechTool
from .speed_curve import PRESETS as CURVES_READY
from .speed_curve import SpeedCurve, slowed
from .widgets import Check, Choice, Swatch, number
from .zone_page import LABELS as ZONE_LABELS
from .zone_page import ZoneBar, ZoneBox

_PAGES: dict[str, dict[str, list[Field]]] = {
    "Image": {
        "Placement": [
            Field("x", "Horizontal", decimals=1, low=-1, high=1),
            Field("y", "Vertical", decimals=1, low=-1, high=1),
            Field("scale", "Taille", low=0.01, high=3),
            Field("rotation", "Rotation", 1, "°", 1, -180, 180),
            Field("opacity", "Opacité"),
        ],
        "Espace": [
            Field("z", "Profondeur", decimals=1, low=-1, high=3),
            Field("turn_x", "Bascule", 1, "°", 1, -180, 180),
            Field("turn_y", "Pivot", 1, "°", 1, -180, 180),
            Field("lens", "Angle de vue", 1, "°", 0, 10, 100),
        ],
        "Lumière": [
            Field("light_power", "Puissance", low=0, high=4),
            Field("light_reach", "Portée", low=0.1, high=6),
            Field("light_fill", "Clarté des ombres"),
        ],
        "Recadrage": [
            Field("crop_left", "Gauche", decimals=1),
            Field("crop_right", "Droite", decimals=1),
            Field("crop_top", "Haut", decimals=1),
            Field("crop_bottom", "Bas", decimals=1),
        ],
        "Fondus": [
            Field("fade_in", "Entrée", 1, " s", 2, 0, 5),
            Field("fade_out", "Sortie", 1, " s", 2, 0, 5),
        ],
    },
    "Couleur": {
        "Lumière": [
            Field("exposure", "Exposition", 1, " IL", 2, -3, 3),
            Field("contrast", "Contraste", suffix=""),
            Field("highlights", "Hautes lumières", suffix=""),
            Field("shadows", "Ombres", suffix=""),
        ],
        "Teinte": [
            Field("temperature", "Température", suffix=""),
            Field("tint", "Vert, magenta", suffix=""),
            Field("saturation", "Saturation"),
        ],
        "Roues": [],
        "Courbes": [],
        "Table de couleurs (LUT)": [Field("lut_amount", "Intensité")],
    },
    "Effets": {
        "Effets visuels": [
            *(
                Field(name, effect.short or effect.label)
                for name, effect in EFFECTS.items()
                if name != "motion"
            ),
            Field("motion", EFFECTS["motion"].label),
            Field("motion_angle", "Direction", 1, "°", 0, -180, 180),
        ],
        "Détourage": [
            Field("screen_clean", "Nettoyer le fond"),
            Field("screen_solid", "Remplir le sujet"),
            Field("screen_spill", "Ôter le reflet"),
            Field("screen_shrink", "Resserrer le bord"),
            Field("screen_soft", "Adoucir le bord"),
        ],
        "Suivi": [],
        "Marionnette": [],
    },
    "Son": {
        "Son fabriqué": [],
        "Niveau": [
            Field("volume", "Volume", 1, " dB", 1),
            Field("pan", "Gauche, droite", suffix=""),
        ],
        "Place dans l'espace": [
            Field("x", "Horizontal", decimals=1, low=-2, high=2),
            Field("y", "Vertical", decimals=1, low=-2, high=2),
            Field("z", "Profondeur", decimals=1, low=-2, high=3),
            Field("earshot", "Portée", low=0.1, high=6),
            Field("doppler", "Effet Doppler", low=0, high=3),
        ],
        "Autour de l'auditeur": list(SURROUND),
        "Voix et musique": [Field("duck", "Sous la voix", 1, " dB", 0, 0, 30)],
        "Effets sonores": [],
        "Égaliseur": [
            Field("low_cut", "Coupe-graves", 1, " Hz", 0, 0, 300),
            Field("bass", "Graves", 1, " dB", 1, -12, 12),
            Field("middle", "Médiums", 1, " dB", 1, -12, 12),
            Field("treble", "Aigus", 1, " dB", 1, -12, 12),
        ],
        "Nettoyage": [
            Field("denoise", "Réduire le bruit"),
            Field("compress", "Compresseur"),
        ],
        "Fondus": [
            Field("fade_in", "Entrée", 1, " s", 2, 0, 5),
            Field("fade_out", "Sortie", 1, " s", 2, 0, 5),
        ],
    },
}
_FOLLOWING = ("x", "y", "width", "height", "scale", "rotation")  # réglages que le suivi anime
_ZONED = ("Couleur", "Effets")  # pages qui règlent aussi une zone
_RATIOS = {"16:9": (16, 9), "9:16": (9, 16), "1:1": (1, 1), "4:5": (4, 5), "4:3": (4, 3),
           "21:9": (64, 27)}  # fmt: skip
_SIZES = {"720p": 720, "1080p": 1080, "1440p": 1440, "2160p 4K": 2160, "4320p 8K": 4320}


def _page_of(node: Node) -> str:
    """Page qui règle un nœud."""
    return "Couleur" if node.kind == "color" else "Effets"


# Réglages d'une image, par leur nom : ce qu'un effet enregistré peut montrer.
FIELDS = {
    field.name: field
    for page in ("Image", "Couleur", "Effets")
    for fields in _PAGES[page].values()
    for field in fields
}


class SpeedSection(Section):
    """Une vitesse pour tout le clip, ou une courbe qui passe par plusieurs."""

    changing = Signal(dict)  # `points`, ou `speed`, avec le reste de la commande
    changed = Signal(dict)
    sought = Signal(int)  # image du clip

    def __init__(self, page: str):
        super().__init__("Vitesse", page)
        self._clip: Clip | None = None
        self._fps = Fraction(30)
        self.start = Row(Field("speed", "Vitesse", low=0.1, high=4), tuple(map(float, SPEEDS)), 1.0)
        self.variable = Check("Vitesse variable")
        self.curve = SpeedCurve()
        self.between = BetweenBox()
        self.slow = QPushButton("Ralentir à la tête de lecture")
        self.slow.setToolTip("Descend à 25 % autour de cet instant, sans toucher au reste")
        self.presets = QPushButton("Courbes prêtes")
        self.menu = QMenu(self.presets)
        for name, points in CURVES_READY.items():
            self.menu.addAction(name, lambda points=points: self._draw(points))
        self.presets.setMenu(self.menu)
        self.add = IconButton("add", "Ajouter un point à la tête de lecture")
        self.remove = IconButton("trash", "Retirer le point choisi")
        self.smooth = Check("Passer en douceur d'un point à l'autre")
        self.pitch = Check("Garder la hauteur du son")
        self._tools = QWidget()
        tools = QHBoxLayout(self._tools)
        tools.setContentsMargins(0, 0, 0, 0)
        for widget in (self.presets, self.add, self.remove):
            tools.addWidget(widget, 1 if widget is self.presets else 0)
        for widget in (self.start, self.variable, self.curve, self.slow, self._tools, self.smooth,
                       self.pitch, self.between):  # fmt: skip
            self.rows.addWidget(widget)
        for button in (self.slow, self.presets):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.start.changed.connect(lambda _name, value: self._emit(value))
        self.curve.changing.connect(lambda points: self._draw(points, self.changing))
        self.curve.changed.connect(self._draw)
        self.curve.selected.connect(self._show_tools)
        self.curve.sought.connect(self.sought)
        self.slow.clicked.connect(self._slow_here)
        self.add.clicked.connect(lambda: self.curve.add(self.curve.head))
        self.remove.clicked.connect(lambda: self.curve.remove(self.curve.chosen))
        self.smooth.clicked.connect(lambda _on: self._draw(self.curve.points))
        self.pitch.clicked.connect(lambda _on: self._again())
        self.variable.clicked.connect(self._toggle)

    def _toggle(self, on: bool) -> None:
        """La durée ne change pas : une courbe plate d'abord, ou la vitesse moyenne ensuite."""
        used = self._clip.source_time(self._clip.end, Fraction(1)) - self._clip.source_in
        average = float(used / self._clip.length)
        if on:
            self.smooth.setChecked(True)
            self._draw([(0, average), (1, average)])
        else:
            self._emit(average)

    def _again(self) -> None:
        if self.variable.isChecked():
            self._draw(self.curve.points)
        else:
            self._emit(self.start.box.value() / 100)

    def _emit(self, speed: float) -> None:
        exact = str(Fraction(speed).limit_denominator(10000))
        self.changed.emit({"speed": exact, "keep_pitch": self.pitch.isChecked()})

    def _draw(self, points, signal=None) -> None:
        values = {"points": [list(p) for p in points], "smooth": self.smooth.isChecked()}
        (signal or self.changed).emit(values | {"keep_pitch": self.pitch.isChecked()})

    def _slow_here(self) -> None:
        """Une demi-seconde de source de chaque côté."""
        used = self._clip.source_time(self._clip.end, Fraction(1)) - self._clip.source_in
        reach = min(0.25, float(self._fps / 2 / used))
        self._draw(slowed(self.curve.points, self.curve.head, reach))

    def show_clip(self, clip: Clip, fps: Fraction, frame: int) -> None:
        self._clip, self._fps = clip, fps
        variable = not clip.steady
        self.start.show_value(float(clip.speed))
        self.pitch.setChecked(clip.keep_pitch)
        self.variable.setChecked(variable)
        self.start.setVisible(not variable)
        for widget in (self.curve, self.slow, self._tools, self.smooth):
            widget.setVisible(variable)
        if variable:
            smooth = any(p.smooth for p in clip.ramp)
            self.smooth.setChecked(smooth)
            self.curve.show_clip(clip, smooth)
        self.show_head(frame)

    def show_head(self, frame: int) -> None:
        if self._clip is not None and not self._clip.steady:
            self.curve.show_head(frame)
            self._show_tools()

    def _show_tools(self) -> None:
        here = self.curve.head >= 0
        self.slow.setEnabled(here)
        self.add.setEnabled(here)
        self.remove.setEnabled(0 < self.curve.chosen < len(self.curve.points) - 1)


class TransitionSection(Section):
    changing = Signal(dict)
    changed = Signal(dict)
    spread = Signal()

    def __init__(self, page: str):
        super().__init__("Transition", page)
        self.setToolTip("Passage du clip précédent à celui-ci")
        self.kind, self.align, self.ease = Choice(), Choice(), Choice()
        self.kind.addItem("Aucune", "")
        for key, effect in TRANSITIONS.items():
            self.kind.addItem(effect.label, key)
        for name, key in (
            ("À cheval sur la coupe", "center"),
            ("Après la coupe", "after"),
            ("Avant la coupe", "before"),
        ):
            self.align.addItem(name, key)
        self._eases = {n: v for n, v in EASES.items() if v and max(v) <= 1}
        self.ease.addItems(list(self._eases))
        self.add_line("Effet", self.kind)
        self.more = QWidget()
        self._lines, outer = QVBoxLayout(self.more), self.rows
        self._lines.setContentsMargins(0, 0, 0, 0)
        self._lines.setSpacing(4)
        self.sliders: dict[str, Row] = {}
        for field, limits, default in (
            (Field("seconds", "Durée", 1, " s", 2, 0.04, 3), (0.04, 30.0), 0.5),
            (Field("angle", "Direction", 1, " °", 0), (0.0, 360.0), 180.0),
            (Field("soft", "Douceur"), (0.0, 1.0), 0.0),
            (Field("amount", "Intensité"), (0.0, 1.0), 0.5),
        ):
            row = Row(field, limits, default)
            row.changing.connect(lambda name, value: self._emit(self.changing, **{name: value}))
            row.changed.connect(lambda name, value: self._emit(self.changed, **{name: value}))
            self.sliders[field.name] = row
            self._lines.addWidget(row)
        self.color = Swatch("Couleur de la transition")
        self.color.picked.connect(lambda color: self._emit(self.changed, color=color))
        self.reverse = Check("Inverser le sens")
        self.reverse.clicked.connect(lambda on: self._emit(self.changed, reverse=on))
        self.rows = self._lines
        self._color_line = QWidget()
        line = QHBoxLayout(self._color_line)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(QLabel("Couleur", objectName="quiet"))
        line.addStretch()
        line.addWidget(self.color)
        self._lines.addWidget(self._color_line)
        self._lines.addWidget(self.reverse)
        self.add_line("Position", self.align)
        self.add_line("Allure", self.ease)
        everywhere = QPushButton("Mettre sur toutes les coupes de la piste")
        everywhere.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        everywhere.clicked.connect(self.spread)
        self._lines.addWidget(everywhere)
        self.rows = outer
        self.rows.addWidget(self.more)
        self.kind.activated.connect(lambda _index: self._emit(self.changed))
        self.align.activated.connect(
            lambda _index: self._emit(self.changed, align=self.align.currentData())
        )
        self.ease.activated.connect(
            lambda _index: self._emit(self.changed, ease=list(self._eases[self.ease.currentText()]))
        )

    def _emit(self, signal, **values) -> None:
        signal.emit({"kind": self.kind.currentData(), **values})

    def show_clip(self, project: Project, clip: Clip) -> None:
        now = clip.transition
        self.kind.setCurrentIndex(self.kind.findData(now.kind if now else ""))
        self.more.setVisible(now is not None)
        if now is None:
            return
        params = TRANSITIONS[now.kind].params
        self.sliders["seconds"].show_value(float(now.length / project.fps))
        for name in ("angle", "soft", "amount"):
            self.sliders[name].setVisible(name in params)
            self.sliders[name].show_value(getattr(now, name))
        self._color_line.setVisible("color" in params)
        self.color.show_color(now.color)
        self.reverse.setVisible("reverse" in params)
        self.reverse.setChecked(now.reverse)
        self.align.setCurrentIndex(self.align.findData(now.align))
        self.ease.setCurrentText(ease_name(now.ease, EASES) or "Douce")


class TitleSection(Section):
    changing = Signal(list, dict)  # clips concernés, valeurs
    changed = Signal(list, dict)

    def __init__(self):
        super().__init__("Titre", "Image")
        self._clips: list[int] = []
        self.text = QPlainTextEdit(placeholderText="Texte du titre")
        self.text.setFixedHeight(72)
        self.text.setTabChangesFocus(True)
        # L'image suit chaque frappe. L'historique, lui, attend la fin de la phrase.
        self._pause = QTimer(self, singleShot=True, interval=600)
        self._pause.timeout.connect(self._keep_text)
        self.text.textChanged.connect(self._typed)
        self._title = Title("")
        self.font = FontButton()
        self.font.list.tried.connect(lambda f: self.changing.emit(self._clips, self._in(f)))
        self.font.list.picked.connect(self.use_font)
        self.font.list.left.connect(lambda: self.changing.emit(self._clips, {}))
        self.weight = Choice()
        self.weight.setToolTip("Graisse")
        self.weight.activated.connect(lambda _i: self._emit(**_bold(self.weight.currentData())))
        self.italic = QPushButton("I", objectName="tab", checkable=True, toolTip="Italique")
        self.italic.setStyleSheet("font-style: italic;")
        self.italic.clicked.connect(lambda on: self._emit(italic=on))
        self.upper = QPushButton("AA", objectName="tab", checkable=True, toolTip="Capitales")
        self.upper.clicked.connect(lambda on: self._emit(upper=on))
        self.align = Choice()
        for name, key in (("À gauche", "left"), ("Centré", "center"), ("À droite", "right")):
            self.align.addItem(name, key)
        self.align.activated.connect(lambda _i: self._emit(align=self.align.currentData()))
        self.colors: dict[str, Swatch] = {}
        self.sliders: dict[str, Row] = {}
        self.rows.addWidget(self.text)
        self.add_line("Police", self.font)
        self.add_line("Style", self.weight, self.italic, self.upper)
        self.add_line("Alignement", self.align, self._swatch("color", "Couleur du texte"))
        for field, color, tip in (
            (Field("size", "Taille", 1, " px", 0, 10, 400), None, ""),
            (Field("spacing", "Lettres", low=-0.1, high=0.5), None, ""),
            (Field("leading", "Lignes", low=0.6, high=2), None, ""),
            (Field("outline", "Contour", 1, " px", 0, 0, 30), "outline_color", "Contour"),
            (Field("shadow", "Ombre"), None, ""),
            (Field("box", "Fond"), "box_color", "Couleur du fond"),
            (Field("depth", "Relief", low=0, high=1), "side_color", "Couleur des côtés"),
            (Field("bevel", "Biseau"), None, ""),
            (Field("metal", "Métal"), None, ""),
        ):
            row = Row(field, TITLE_LIMITS[field.name], float(getattr(Title(""), field.name)))
            row.changing.connect(lambda name, value: self.changing.emit(self._clips, {name: value}))
            row.changed.connect(lambda name, value: self._emit(**{name: value}))
            self.sliders[field.name] = row
            if color:
                row.layout().addWidget(self._swatch(color, tip))
            self.rows.addWidget(row)

    def _swatch(self, name: str, tip: str) -> Swatch:
        swatch = Swatch(tip)
        swatch.picked.connect(lambda color: self._emit(**{name: color}))
        self.colors[name] = swatch
        return swatch

    def _emit(self, **values) -> None:
        if self._pause.isActive():  # le texte en cours part avec le reste
            self._pause.stop()
            values = {"text": self.text.toPlainText()} | values
        self.changed.emit(self._clips, values)

    def _in(self, family: str) -> dict:
        """Ce que devient le titre dans cette police : la graisse la plus proche qu'elle ait."""
        now = self._title.weight or (700 if self._title.bold else 400)
        return {"font": family} | _bold(fonts.drawn(family, now))

    def use_font(self, family: str) -> None:
        self._emit(**self._in(family))

    def _typed(self) -> None:
        self._pause.start()
        self.changing.emit(self._clips, {"text": self.text.toPlainText()})

    def _keep_text(self) -> None:
        self._pause.stop()
        self.changed.emit(self._clips, {"text": self.text.toPlainText()})

    def flush(self) -> None:
        """Enregistre tout de suite un texte en cours de frappe."""
        if self._pause.isActive():
            self._keep_text()

    def edit(self) -> None:
        self.text.setFocus()
        self.text.selectAll()

    def show_titles(self, clips: list[Clip]) -> None:
        """Les réglages affichés sont ceux du premier titre. Changés, ils vont à tous."""
        clip_ids, title = [c.id for c in clips], clips[0].title
        if clip_ids != self._clips:
            self.flush()  # la frappe en cours appartient au titre précédent
            self._clips = clip_ids
        # Des textes différents ne se remplacent pas par erreur en changeant leur style.
        same = len({c.title.text for c in clips}) == 1
        self.text.setEnabled(same)
        self.text.setPlaceholderText("Texte du titre" if same else "Plusieurs textes")
        text = title.text if same else ""
        if self.text.toPlainText() != text and not self._pause.isActive():
            with QSignalBlocker(self.text):
                self.text.setPlainText(text)
        self._title = title
        self.font.show_family(title.font)
        self.weight.clear()
        for weight in fonts.weights(self.font.family):
            self.weight.addItem(fonts.WEIGHTS[weight], weight)
        wanted = title.weight or (700 if title.bold else 400)
        rows = range(self.weight.count())
        near = min(rows, key=lambda i: abs(self.weight.itemData(i) - wanted))
        self.weight.setCurrentIndex(near)
        self.upper.setChecked(title.upper)
        self.italic.setChecked(title.italic)
        self.align.setCurrentIndex(self.align.findData(title.align))
        for name, swatch in self.colors.items():
            swatch.show_color(getattr(title, name) or title.color)
        for name, row in self.sliders.items():
            row.show_value(getattr(title, name))
        for name in ("bevel", "metal"):
            self.sliders[name].setVisible(bool(title.depth))


def _bold(weight: int) -> dict:
    return {"bold": weight >= 600, "weight": weight}


class CurvePage(QWidget):
    """Choix du réglage animé, sa courbe et des allures toutes prêtes."""

    def __init__(self):
        super().__init__()
        self.editor = CurveEditor()
        self.name = Choice()
        self.name.activated.connect(lambda _index: self._show())
        self._clips: list[Clip] = []
        self._frame = 0
        self.eases: dict[str, QPushButton] = {}
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 6, 8, 0)
        column.addWidget(self.name)
        column.addWidget(self.editor)
        row = None
        for index, label in enumerate(EASES):
            if index % 3 == 0:
                row = QHBoxLayout()
                row.setSpacing(4)
                column.addLayout(row)
            button = QPushButton(label, objectName="tab", checkable=True)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.clicked.connect(lambda _on, label=label: self._pick(label))
            self.eases[label] = button
            row.addWidget(button, 1)
        self.note = QLabel(objectName="quiet", wordWrap=True)
        column.addWidget(self.note)
        column.addStretch()
        self.editor.key_selected.connect(self._show_ease)

    def clip(self) -> Clip | None:
        return next((c for c in self._clips if c.animation(self.name.currentData())), None)

    def show_clips(self, clips: list[Clip], frame: int, labels: dict[str, str]) -> None:
        self._clips, self._frame = clips, frame
        animated = {a.name for c in clips for a in c.animations}
        names = [n for n in ANIMATED if n in animated]
        names += sorted((n for n in animated if part_of(n)[0]), key=part_of)
        if names != [self.name.itemData(i) for i in range(self.name.count())]:
            wanted = self.name.currentData()
            self.name.clear()
            for name in names:
                number, field = part_of(name)
                if number:
                    kind, own = part_name(number)
                    if is_sound(number):
                        label = sound_labels()[field].lower()
                        sound = next(filter(None, (c.look.find_part(number) for c in clips)))
                        kind = SOUNDS[sound.kind].label
                    elif number > PIN_PART:
                        pin = next(filter(None, (c.look.find_part(number) for c in clips)))
                        kind, own = pin.name or kind, "" if pin.name else own
                        label = PIN_LABELS[field].lower()
                    else:
                        label = ZONE_LABELS.get(field) or labels[field].lower()
                    self.name.addItem(f"{kind} {own}".strip() + f", {label}", name)
                else:
                    self.name.addItem(labels[name], name)
            self.name.setCurrentIndex(max(0, self.name.findData(wanted)))
        self.name.setVisible(bool(names))
        self._show()

    def _show(self) -> None:
        clip = self.clip()
        head = self._frame - clip.start if clip else 0
        self.editor.show_curve(clip, self.name.currentData() or "", head)
        self._show_ease()

    def _show_ease(self) -> None:
        key = self.editor.current()
        name = ease_name(key.ease, EASES) if key else None
        for label, button in self.eases.items():
            button.setEnabled(key is not None)
            button.setChecked(label == name)
        self.note.setText(
            "L'allure part de l'image clé choisie. Les poignées rondes permettent de la dessiner."
            if key
            else ""
        )

    def _pick(self, label: str) -> None:
        key = self.editor.current()
        if key:
            values = {"name": self.name.currentData(), "at": key.at, "ease": list(EASES[label])}
            self.editor.changed.emit(values)


class Inspector(QWidget):
    changing = Signal(dict)  # pendant qu'un curseur bouge
    changed = Signal(dict)
    format_changed = Signal(dict)
    key_toggled = Signal(object)  # un réglage, ou plusieurs qui vont ensemble
    keys_cleared = Signal(object)
    compared = Signal(bool)  # montrer l'image sans étalonnage
    zone_shown = Signal(int)  # zone que la souris règle dans l'aperçu, ou 0
    zone_added = Signal(str)  # voir `zone_page.ZONES`
    zone_copied = Signal(int)
    zone_removed = Signal(int)
    revealed = Signal()  # montrer ou non l'étendue de la zone, ou le masque du fond vert
    screen_wanted = Signal()  # trouver la couleur d'un fond et le retirer
    subject_wanted = Signal(str)  # détourer le sujet, avec ce modèle
    effects_cleared = Signal()
    effect_wanted = Signal(str)  # voir `effects_page.EFFECTS`
    puppet_cleared = Signal()
    follow_wanted = Signal()  # accrocher ce qui est choisi à un élément de l'image
    aim_requested = Signal(str)  # pipette prise, ou reposée si c'est vide
    carried = Signal(int)  # attacher les sons posés dans l'espace à ce clip, ou à rien
    travelled = Signal(dict)  # déplacement du son, du début à la fin du clip
    speakers_changed = Signal(int)
    listening_changed = Signal(str)
    speaker_tried = Signal(int)
    speed_changing = Signal(dict)
    speed_changed = Signal(dict)
    speed_sought = Signal(int)  # image du clip à montrer
    between_wanted = Signal(bool)  # calculer des images intermédiaires, ou les retirer
    between_stopped = Signal()
    transition_changed = Signal(dict)
    transition_changing = Signal(dict)
    transition_spread = Signal()
    title_changing = Signal(list, dict)
    title_changed = Signal(list, dict)

    def __init__(self):
        super().__init__(objectName="panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.rows: dict[str, list[Row]] = {}
        self._flips: dict[str, IconButton] = {}
        self._stack = QStackedWidget()
        self._tabs: dict[str, QPushButton] = {}
        self._group = QButtonGroup(self)
        self._chosen = "Image"
        tabs = QHBoxLayout()
        tabs.setSpacing(2)
        self.curves = CurvePage()
        self.wheels, self.tones, self.lut = Wheels(), Tones(), LutChoice()
        self.pipettes: dict[str, QAbstractButton] = {}
        self.zone = 0  # zone réglée par les pages Couleur et Effets, 0 pour toute l'image
        self._zone_told = 0
        self.known_effects: set[str] = set()  # ceux de « Mes effets », par leur numéro
        self._effects_shown: set[str] = set()  # curseurs d'effets montrés
        self._effects_of: tuple[int, int] | None = None  # clip et nœud auxquels ils se rapportent
        self.zones = ZoneBar()
        self.zones.chosen.connect(self.choose_zone)
        self.zones.added.connect(self.zone_added)
        self.zones.copied.connect(self.zone_copied)
        self.zones.removed.connect(self.zone_removed)
        tip = "Choisir une couleur dans l'image. Avec Maj : l'ajouter à celles déjà choisies"
        self.zone_box = ZoneBox(self._pipette("key", tip))
        self.zone_box.revealed.connect(self.revealed)
        self.node_box = NodeBox()
        for tool in (self.wheels, self.tones, self.lut, self.zone_box, self.node_box):
            tool.changing.connect(lambda values: self.changing.emit(self._named(values)))
            tool.changed.connect(lambda values: self.changed.emit(self._named(values)))
        for tool in (self.wheels, self.zone_box, self.node_box):
            tool.key_toggled.connect(lambda names: self.key_toggled.emit(tuple(self._named(names))))
            tool.key_menu_requested.connect(
                lambda names, button: self._key_menu(tuple(self._named(names)), button)
            )
        self.screen = ScreenTool()
        self.screen.changed.connect(lambda values: self.changed.emit(self.stepped(values)))
        self.screen.wanted.connect(self.screen_wanted)
        self.screen.subject_wanted.connect(self.subject_wanted)
        self.screen.revealed.connect(self.revealed)
        self.speech = SpeechTool()
        self.speech.changed.connect(self.changed)
        self.made = MadeBox()
        self.rack = RackBox()
        self.rack.changing.connect(self.changing)
        self.rack.changed.connect(self.changed)
        self.rack.key_toggled.connect(self.key_toggled)
        self.rack.key_menu_requested.connect(self._key_menu)
        self.follow = FollowTool()
        self.follow.wanted.connect(self.follow_wanted)
        self.puppet = PuppetTool()
        self.worn = EffectSection(FIELDS)
        self.sections: dict[tuple[str, str], Section] = {}
        self._columns: dict[str, QVBoxLayout] = {}
        self.title = TitleSection()
        self.title.changing.connect(self.title_changing)
        self.title.changed.connect(self.title_changed)
        self._speeds: list[SpeedSection] = []
        self._transitions: list[TransitionSection] = []
        for index, name in enumerate((*_PAGES, "Animation", "Projet")):
            tab = QPushButton(name, objectName="page", checkable=True)
            tab.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            tab.clicked.connect(lambda _on, name=name: self._choose(name))
            self._group.addButton(tab, index)
            self._tabs[name] = tab
            tabs.addWidget(tab)
            if name in _PAGES:
                page = self._page(name)
            else:
                page = self.curves if name == "Animation" else self._project_page()
            scroll = QScrollArea(widgetResizable=True, frameShape=QScrollArea.Shape.NoFrame)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setWidget(page)
            self._stack.addWidget(scroll)
        self.rows["earshot"][0].setToolTip(
            "Jusqu'à cette distance le son garde toute sa force, puis il faiblit. "
            "100 % : la hauteur du cadre"
        )
        self.rows["doppler"][0].setToolTip(
            "Le son monte quand il approche de la caméra, et descend quand il s'en éloigne. "
            "0 % : sa hauteur ne change pas"
        )
        self._place_zones("Couleur")  # sans page, elles s'ouvriraient dans leur propre fenêtre
        tabs.addStretch()
        self._name = QLabel(objectName="title")
        self._name.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 6, 8)
        layout.addLayout(tabs)
        layout.addWidget(self._name)
        layout.addWidget(self._stack, 1)
        # Les noms des pages restent entiers, quelle que soit la police du système.
        self.setMinimumWidth(layout.contentsMargins().left() + tabs.sizeHint().width() + 6)

    def _page(self, name: str) -> QWidget:
        page = QWidget()
        column = self._columns[name] = QVBoxLayout(page)
        column.setContentsMargins(0, 0, 8, 0)
        if name == "Image":
            column.addWidget(self.title)
        elif name == "Couleur":
            column.addLayout(self._color_tools())
        elif name == "Effets":
            column.addWidget(self.worn)
        # Les réglages de couleur sont ceux de la zone choisie.
        named = {"Couleur": self._named, "Effets": self.stepped}.get(name, dict)
        for title, fields in _PAGES[name].items():
            buttons, tools, names = self._extras(name, title)
            names = [*names, *(f.name for f in fields)]
            if title == "Suivi":
                reset = IconButton("reset", "Retirer le suivi, en gardant la place actuelle")
                reset.clicked.connect(self._unfollow)
            elif title == "Effets visuels":
                reset = IconButton("reset", "Retirer tous les effets, images clés comprises")
                reset.clicked.connect(self.forget_effects)
            elif title == "Marionnette":
                reset = IconButton("reset", "Retirer la marionnette : points, gestes et morceaux")
                reset.clicked.connect(self.puppet_cleared)
            elif title == "Son fabriqué":
                reset = self.made.reset
            else:
                reset = IconButton("reset", f"Rétablir : {title[0].lower()}{title[1:]}")
                reset.clicked.connect(lambda _on=False, names=names: self._reset(names, named))
            section = self.sections[name, title] = Section(title, name, *buttons, reset)
            section.rows.setSpacing(2)
            for tool in tools:
                section.rows.addWidget(tool)
            for field in fields:
                section.rows.addWidget(self._row(field, named))
            column.addWidget(section)
        if name in ("Image", "Son"):
            transition, speed = TransitionSection(name), SpeedSection(name)
            transition.changing.connect(self.transition_changing)
            transition.changed.connect(self.transition_changed)
            transition.spread.connect(self.transition_spread)
            speed.changing.connect(self.speed_changing)
            speed.changed.connect(self.speed_changed)
            speed.sought.connect(self.speed_sought)
            speed.between.wanted.connect(lambda: self.between_wanted.emit(True))
            speed.between.dropped.connect(lambda: self.between_wanted.emit(False))
            speed.between.stopped.connect(self.between_stopped)
            self._transitions.append(transition)
            self._speeds.append(speed)
            column.addWidget(speed)
            column.addWidget(transition)
        column.addStretch()
        return page

    def _row(self, field: Field, named) -> Row:
        row = Row(field)
        row.changing.connect(lambda name, value: self.changing.emit(named({name: value})))
        row.changed.connect(lambda name, value: self.changed.emit(named({name: value})))
        if row.key:
            row.key.clicked.connect(
                lambda _on: self.key_toggled.emit(tuple(named({field.name: 0})))
            )
            row.key.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            row.key.customContextMenuRequested.connect(
                lambda _spot: self._key_menu(tuple(named({field.name: 0})), row.key)
            )
        self.rows.setdefault(field.name, []).append(row)
        return row

    def _extras(
        self, page: str, title: str
    ) -> tuple[list[QWidget], list[QWidget], tuple[str, ...]]:
        """Ce qu'une section a de plus que ses curseurs : dans l'en-tête, dessous, et les réglages
        concernés."""
        if title == "Placement":
            for name, picture, tip in (
                ("flip_h", "flip-h", "Miroir horizontal"),
                ("flip_v", "flip-v", "Miroir vertical"),
            ):
                flip = IconButton(picture, tip, checkable=True)
                flip.clicked.connect(lambda on, name=name: self.changed.emit({name: on}))
                self._flips[name] = flip
            return list(self._flips.values()), [], tuple(self._flips)
        if title == "Espace":
            self.in_space = Check("Vu par la caméra et les lumières")
            self.in_space.setToolTip("Sinon le clip reste devant elles, comme un sous-titre")
            self.in_space.clicked.connect(lambda on: self.changed.emit({"space": on}))
            return [], [self.in_space], ("space",)
        if title == "Lumière" and page == "Image":
            self.light_color = Swatch("Couleur de la lumière")
            self.light_color.picked.connect(lambda c: self.changed.emit({"light_color": c}))
            return [self.light_color], [], ("light_color",)
        if title == "Teinte":
            tip = "Équilibrer : cliquer dans l'image sur ce qui devrait être gris ou blanc"
            return [self._pipette("balance", tip)], [], ()
        if title == "Roues":
            return [], [self.wheels], tuple(n for w in WHEELS for n in wheel_fields(w))
        if title == "Courbes":
            tip = "Cliquer dans l'image sur la couleur à régler avec cette courbe"
            return [self._pipette("curve", tip)], [self.tones], (*CURVES, *HUE_CURVES)
        if title == "Détourage":
            pick = self.pipettes["screen"] = self.screen.pick
            pick.clicked.connect(lambda on: self.aim_requested.emit("screen" if on else ""))
            return [], [self.screen], ("screen", "subject")
        if title == "Effets visuels":
            self.effects = IconButton("add", "Ajouter un effet")
            self.effects.clicked.connect(self._offer_effects)
            self._no_effect = QPushButton("Ajouter un effet")
            self._no_effect.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self._no_effect.clicked.connect(self._offer_effects)
            return [self.effects], [self._no_effect], ()
        if title == "Suivi":
            return [], [self.follow], ()
        if title == "Marionnette":
            return [], [self.puppet], ()
        if title == "Son fabriqué":
            return [], [self.made], ()
        if title == "Place dans l'espace":
            self.placed = Check("Entendu depuis la caméra")
            self.placed.setToolTip(
                "Le volume et la direction dépendent de la caméra. Sinon rien ne les change"
            )
            self.placed.clicked.connect(lambda on: self.changed.emit({"placed": on}))
            self._carrier = QWidget()
            line = QHBoxLayout(self._carrier)
            line.setContentsMargins(0, 1, 0, 1)
            label = QLabel("Attaché à", objectName="quiet")
            label.setMinimumWidth(LABEL)
            self.carrier = Choice()
            self.carrier.setAccessibleName("Élément que le son suit")
            self.carrier.setToolTip("Le son prend la place de cet élément et suit ses mouvements")
            self.carrier.activated.connect(
                lambda _index: self.carried.emit(self.carrier.currentData())
            )
            line.addWidget(label)
            line.addWidget(self.carrier, 1)
            return [], [self.placed, self._carrier], ("placed",)
        if title == "Autour de l'auditeur":
            self.room = Room()
            self.room.changing.connect(self.changing)
            self.room.changed.connect(self.changed)
            moves = IconButton("orbit", "Faire bouger le son, du début à la fin du clip")
            moves.clicked.connect(lambda: self._moves().exec(
                moves.mapToGlobal(moves.rect().bottomLeft())))  # fmt: skip
            return [moves], [self.room], ()
        if title == "Voix et musique":
            return [], [self.speech], ("voice",)
        if title == "Effets sonores":
            more = IconButton("add", "Ajouter un effet sonore")
            more.clicked.connect(lambda: self.rack.offer(more))
            return [more], [self.rack], ("sounds",)
        return [], [self.lut] if "LUT" in title else [], ("lut",) if "LUT" in title else ()

    def _moves(self) -> QMenu:
        menu = QMenu(self)
        for label, ends in MOVES.items():
            menu.addAction(label, lambda ends=ends: self._move_around(ends))
        return menu

    def _move_around(self, ends: dict[str, tuple[float, float]]) -> None:
        sounds = [c for c in self._clips if self._project.get_track(c.track_id).kind != VIDEO]
        now = sounds[0].look.around if sounds else 0.0
        turn = {"around": [now + by for by in ends["turn"]]} if "turn" in ends else {}
        self.travelled.emit({n: list(v) for n, v in ends.items() if n != "turn"} | turn)

    def _pipette(self, use: str, tip: str) -> IconButton:
        button = IconButton("pipette", tip, checkable=True)
        button.clicked.connect(lambda on: self.aim_requested.emit(use if on else ""))
        self.pipettes[use] = button
        return button

    def show_aim(self, use: str) -> None:
        for name, button in self.pipettes.items():
            button.setChecked(name == use)
        self.follow.start.setChecked(use == "follow")

    def _color_tools(self) -> QHBoxLayout:
        line = QHBoxLayout()
        compare = self._compare = QPushButton()
        compare.setToolTip("Maintenir le bouton de la souris pour comparer")
        compare.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        compare.pressed.connect(lambda: self.compared.emit(True))
        compare.released.connect(lambda: self.compared.emit(False))
        reset = self._reset_all = IconButton("reset", "")
        reset.clicked.connect(self._forget_color)
        line.addWidget(compare)
        line.addStretch()
        line.addWidget(reset)
        self._color_line = line
        return line

    def add_color_actions(self, copy: QAction, paste: QAction) -> None:
        """Copier un clip, et coller seulement son étalonnage sur ceux qu'on choisit ensuite."""
        self._color_line.insertWidget(2, IconButton("copy", "Copier le clip", copy))
        self._color_line.insertWidget(3, IconButton("paste", "Coller l'étalonnage", paste))

    def _key_menu(self, names: tuple[str, ...], button: QWidget) -> None:
        menu = QMenu(self)
        menu.addAction("Voir la courbe", lambda: self.show_curve(*names))
        menu.addAction("Retirer l'animation", lambda: self.keys_cleared.emit(names))
        menu.exec(button.mapToGlobal(button.rect().bottomLeft()))

    def show_curve(self, *names: str) -> None:
        """Ouvre la courbe du premier de ces réglages qui est animé."""
        found = [i for i in map(self.curves.name.findData, names) if i >= 0]
        if found:
            self.curves.name.setCurrentIndex(found[0])
            self._choose("Animation")
            self.curves._show()

    def _reset(self, names: Iterable[str], named=dict) -> None:
        self.changed.emit(named({name: getattr(Look(), name) for name in names}))

    def _add_effect(self, name: str) -> None:
        self.changed.emit(self.stepped({name: EFFECTS[name].start}))

    def _show_effects(self, clip: Clip | None) -> None:
        """Seuls les effets en service ont un curseur. Ramené à zéro, il reste là tant que le clip
        est choisi, pour ne pas s'échapper de la main."""
        shown = (clip.id, self.zone) if clip else None
        if clip is None or shown != self._effects_of:
            self._effects_shown = set()
        self._effects_of = shown
        look = self._part(clip) if clip and self.zone < 0 else clip and clip.look
        for name in (*EFFECTS, "motion_angle") if clip else ():
            [full] = self.stepped([name])
            if hasattr(look, name) and (clip.animation(full) or effect_shown(name, look)):
                self._effects_shown.add(name)
        for name in (*EFFECTS, "motion_angle"):
            self.rows[name][0].setVisible(name in self._effects_shown)
        self._no_effect.setVisible(not self._effects_shown)

    def show_worn(self) -> None:
        """L'effet enregistré que portent les clips choisis."""
        videos = {t.id for t in self._project.tracks_of(VIDEO)}
        clips = [c for c in self._clips if c.track_id in videos]
        worn = next(filter(None, (effect_of(self._project, c) for c in clips)), None)
        known = worn is not None and worn.effect.source in self.known_effects
        self.worn.show_clips(self._project, clips, known)

    def forget_effects(self) -> None:
        self._effects_shown = set()
        self.effects_cleared.emit()

    def _offer_effects(self) -> None:
        """Les effets tout prêts, puis chaque effet, rangé par famille et expliqué au survol."""
        menu, groups = QMenu(self), {}
        for kind, (label, _values, _seconds) in PRESETS.items():
            menu.addAction(label, lambda kind=kind: self.effect_wanted.emit(kind))
        menu.addSeparator()
        for name, effect in EFFECTS.items():
            if effect.group not in groups:
                groups[effect.group] = menu.addMenu(effect.group)
                groups[effect.group].setToolTipsVisible(True)
            action = groups[effect.group].addAction(
                effect.label, lambda name=name: self._add_effect(name)
            )
            action.setToolTip(effect.about)
            whole = name == "shake" and self.zone < 0  # c'est le clip entier qui tremble
            action.setEnabled(name not in self._effects_shown and not whole)
        menu.exec(self.effects.mapToGlobal(self.effects.rect().bottomLeft()))

    def _unfollow(self) -> None:
        zone = self.zone
        fields = ZONE_ANIMATED if zone else ANIMATED
        self.keys_cleared.emit(tuple(in_zone(zone, n) for n in _FOLLOWING if n in fields))

    def _forget_color(self) -> None:
        """Rend l'étalonnage neutre : celui de la zone choisie, sinon tout, zones comprises."""
        self._reset(COLOR_FIELDS if self.zone else (*COLOR_FIELDS, "zones"), self._named)

    @property
    def between(self) -> BetweenBox:
        return self._speeds[0].between

    # --- Zones

    def _named(self, values: dict[str, object] | Iterable[str]) -> dict[str, object]:
        """Réglages de couleur, sous leur nom complet : ce sont ceux de la zone choisie."""
        values = values if isinstance(values, dict) else dict.fromkeys(values)
        return {in_zone(self.zone, name): value for name, value in values.items()}

    def stepped(self, values: dict[str, object] | Iterable[str]) -> dict[str, object]:
        """Effets et fond vert, sous leur nom complet : ce sont ceux du nœud choisi, ou du clip."""
        values = values if isinstance(values, dict) else dict.fromkeys(values)
        if self.zone < 0:
            values = {name: value for name, value in values.items() if name != "subject"}
        return {in_zone(min(0, self.zone), name): value for name, value in values.items()}

    def _part(self, clip: Clip | None):
        """La zone ou le nœud choisi, dans ce clip."""
        return clip.look.find_part(self.zone) if clip and self.zone else None

    def choose_zone(self, number: int) -> None:
        """Règle une zone, un nœud si le numéro est négatif, ou toute l'image si c'est 0."""
        self.zone = number
        pictures = (c for c in self._clips if c.look.find_part(number))
        if number < 0 and (node := self._part(next(pictures, None))):
            self._chosen = _page_of(node)
        self.show_clips(self._project, self._clips, self._frame)

    @property
    def active_zone(self) -> int:
        """Zone réglée par la page affichée, ou 0."""
        return self.zone if any(self._tabs[page].isChecked() for page in _ZONED) else 0

    @property
    def part_revealed(self) -> int:
        """Zone dont l'aperçu doit montrer l'étendue, `MATTE` pour le fond vert, ou 0."""
        if self.active_zone:
            return self.zone if self.zone > 0 and self.zone_box.reveal.isChecked() else 0
        shown = self._tabs["Effets"].isChecked() and self.screen.matte.isChecked()
        return MATTE if shown else 0

    def _tell_zone(self) -> None:
        if self.active_zone != self._zone_told:
            self._zone_told = self.active_zone
            self.zone_shown.emit(self._zone_told)
        self.revealed.emit()

    def _project_page(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        form.setContentsMargins(0, 6, 8, 0)
        form.setVerticalSpacing(8)
        self._ratio, self._size, self._fps = Choice(), Choice(), Choice()
        self._ratio.addItems(_RATIOS)
        self._size.addItems(_SIZES)
        for rate in FRAME_RATES:
            self._fps.addItem(f"{number(float(rate))} i/s", str(rate))
        form.addRow(QLabel("Format", objectName="quiet"), self._ratio)
        form.addRow(QLabel("Définition", objectName="quiet"), self._size)
        form.addRow(QLabel("Cadence", objectName="quiet"), self._fps)
        self._note = QLabel(objectName="quiet", wordWrap=True)
        form.addRow(self._note)
        self.speakers, self.listening = Choice(), Choice()
        for count, label in SPEAKERS.items():
            self.speakers.addItem(label, count)
        for label, mode in LISTENING.items():
            self.listening.addItem(label, mode)
        self.speakers.setToolTip("En surround, chaque son se place autour de l'auditeur")
        self.speakers.activated.connect(
            lambda _index: self.speakers_changed.emit(self.speakers.currentData())
        )
        self.listening.activated.connect(
            lambda _index: self.listening_changed.emit(self.listening.currentData())
        )
        self.tester = Room(testing=True)
        self.tester.tried.connect(self.speaker_tried)
        self._heard = QLabel(objectName="quiet", wordWrap=True)
        form.addRow(QLabel("Son", objectName="quiet"), self.speakers)
        form.addRow(QLabel("Écoute", objectName="quiet"), self.listening)
        form.addRow(self.tester)
        form.addRow(self._heard)
        self._project_form = form
        for combo in (self._ratio, self._size, self._fps):
            combo.activated.connect(self._format_picked)
        return page

    def show_listening(self, mode: str, played: int) -> None:
        """Comment s'écoute le montage, et combien de voies le périphérique en joue."""
        speakers = self._project.speakers
        self.listening.setCurrentIndex(self.listening.findData(mode))
        text = "Cliquer sur une enceinte pour l'entendre."
        if mode == "headphones":
            text += " Au casque, chacune s'entend d'où elle serait dans la pièce."
        elif played < speakers:
            wanted = SPEAKERS[played].replace("Surround ", "").lower()
            text += f" Le montage s'écoute ici en {wanted}"
            text += "." if mode == "stereo" else " : la sortie du PC n'a pas plus de voies."
        self._heard.setText(text)

    def _format_picked(self, _index: int) -> None:
        ratio = _RATIOS.get(self._ratio.currentText())
        short = _SIZES.get(self._size.currentText())
        project = self._project
        width, height = project.width, project.height
        if ratio is None:
            ratio = width, height
        short = short or min(width, height)
        scale = Fraction(short, min(ratio))
        width, height = (round(side * scale / 2) * 2 for side in ratio)
        fps = self._fps.currentData() or str(project.fps)
        self.format_changed.emit({"width": width, "height": height, "fps": fps})

    def _choose(self, name: str) -> None:
        self._chosen = name
        if name not in ("Effets", "Animation") and self.puppet.mode:
            self.puppet.turn("")  # la souris reprend son rôle habituel dans l'aperçu
        self._show_page(name)

    def _show_page(self, name: str) -> None:
        self._tabs[name].setChecked(True)
        self._place_zones(name)
        self._stack.setCurrentIndex(self._group.id(self._tabs[name]))
        self._tell_zone()

    def _place_zones(self, name: str) -> None:
        """Le choix d'une zone sert à deux pages : il va sur celle qu'on voit."""
        if name in _ZONED and self._columns[name].indexOf(self.zones) < 0:
            first = int(name == "Effets")  # sous l'effet enregistré que porte le clip
            self._columns[name].insertWidget(first, self.zones)
            place = 2
            self._columns[name].insertWidget(place, self.zone_box)
            self._columns[name].insertWidget(place, self.node_box)

    def show_clips(self, project: Project, clips: list[Clip], frame: int = 0) -> None:
        self._project, self._clips, self._frame = project, clips, frame
        kinds = {project.get_track(c.track_id).kind: c for c in reversed(clips)}
        pages = {"Image": VIDEO, "Couleur": VIDEO, "Effets": VIDEO, "Son": "audio"}
        for name, kind in pages.items():
            self._tabs[name].setEnabled(kind in kinds)
        self._tabs["Animation"].setEnabled(bool(clips))
        usable = [name for name, kind in pages.items() if kind in kinds]
        if VIDEO in kinds and kinds[VIDEO].rig in ("camera", "light"):
            for name in ("Couleur", "Effets"):
                self._tabs[name].setEnabled(False)
                usable.remove(name)
        usable += ["Animation", "Projet"] if clips else ["Projet"]
        zones = kinds[VIDEO].look.zones if VIDEO in kinds else ()
        part = self._part(kinds.get(VIDEO))
        if part is None:
            self.zone = 0
        node = part.kind if part and self.zone < 0 else ""
        masking = self.zone > 0 or node == "mask"
        self.zones.setVisible(not node)
        self.zones.show_zones(zones, max(0, self.zone))
        self.zone_box.setVisible(masking)
        self.node_box.setVisible(bool(node) and not masking)
        for title, kind in (("Effets visuels", "effect"), ("Détourage", "key")):
            self.sections["Effets", title].setVisible(node == kind or not self.zone)
        shape = part.shape if part and masking else ""
        self.sections["Effets", "Suivi"].setVisible((masking and shape != "all") or not self.zone)
        self.sections["Effets", "Marionnette"].setVisible(not self.zone)
        self.follow.show_zone(shape in ("ellipse", "rectangle"))
        if node:  # une page ne règle qu'une partie des nœuds
            other = "Effets" if _page_of(part) == "Couleur" else "Couleur"
            self._tabs[other].setEnabled(False)
            usable = [name for name in usable if name != other]
        self._show_effects(kinds.get(VIDEO))
        self.show_worn()
        look = part if node else kinds[VIDEO].look if VIDEO in kinds else Look()
        subject = "" if node else look.subject
        self.screen.show_cut(self._effects_of, look.screen, subject, bool(node))
        for field in _PAGES["Effets"]["Détourage"]:
            useful = (look.screen or subject) and (look.screen or field.name != "screen_spill")
            self.rows[field.name][0].setVisible(bool(useful))
        part_name = "ce nœud" if node else "cette zone" if self.zone else ""
        self._compare.setText(f"Voir sans {part_name or 'étalonnage'}")
        what = part_name or "tout l'étalonnage, zones comprises"
        self._reset_all.setToolTip(f"Rétablir {what}")
        self._show_page(self._chosen if self._chosen in usable else usable[0])
        self.show_values(clips, frame)
        for kind, speed, transition in zip(
            (VIDEO, "audio"), self._speeds, self._transitions, strict=True
        ):
            clip = kinds.get(kind)
            speed.setVisible(clip is not None and not project.source(clip).is_image)
            touching = clip is not None and any(
                c.track_id == clip.track_id and c.end == clip.start for c in project.clips
            )
            transition.setVisible(touching)
            if clip:
                speed.show_clip(clip, project.fps, frame)
                speed.between.show_clip(project, clip)
                transition.show_clip(project, clip)
        self._show_rig(kinds.get(VIDEO))
        # Dans une scène, le curseur va jusqu'au fond.
        for row in self.rows["z"]:
            row.reach(max((c.look.z for c in project.clips), default=0))
        titles = [c for c in clips if c.title]
        self.title.setVisible(bool(titles))
        if titles:
            self.title.show_titles(titles)
        if sound := kinds.get("audio"):
            self.speech.show_voice(sound.look.voice)
            self._show_placed(project, sound)
            self.rack.show_sounds(sound.look.sounds, sound.id)
            made = project.source(sound).is_made
            self.sections["Son", "Son fabriqué"].setVisible(made)
            if made:
                self.made.show_made(*read_recipe(project.source(sound).path))
        if picture := kinds.get(VIDEO):
            for name, flip in self._flips.items():
                flip.setChecked(getattr(picture.look, name))
        self._show_project(project)
        names = {project.source(c).name for c in clips}
        title = names.pop() if len(names) == 1 else f"{len(clips)} clips" if clips else "Projet"
        width = max(200, self.width() - 30)
        elide = Qt.TextElideMode.ElideMiddle
        self._name.setText(self._name.fontMetrics().elidedText(title, elide, width))

    def _show_placed(self, project: Project, clip: Clip) -> None:
        """Posé dans l'espace, un son n'a plus ni balance ni place autour de l'auditeur."""
        placed = clip.look.placed
        self.placed.setChecked(placed)
        self._carrier.setVisible(placed)
        for field in _PAGES["Son"]["Place dans l'espace"]:
            self.rows[field.name][-1].setVisible(placed)
        self.rows["pan"][0].setVisible(not placed)
        if not placed:
            return
        videos = {t.id for t in project.tracks_of(VIDEO)}
        held = [c for c in project.clips if c.track_id in videos and c.rig != "camera"]
        names = [("Rien", 0)] + [(project.source(c).name, c.id) for c in held]
        if names != [
            (self.carrier.itemText(i), self.carrier.itemData(i))
            for i in range(self.carrier.count())
        ]:
            self.carrier.clear()
            for name, number_ in names:
                self.carrier.addItem(name, number_)
        self.carrier.setCurrentIndex(max(0, self.carrier.findData(clip.carrier)))

    def _show_rig(self, clip: Clip | None) -> None:
        """Une caméra ou une lumière n'a que quelques réglages."""
        rig = clip.rig if clip and clip.rig != "slot" else ""
        hidden = {
            "camera": ("scale", "opacity"),
            "light": ("scale", "opacity", "rotation", "turn_x", "turn_y", "lens"),
        }.get(rig, ("lens",))
        for name in ("scale", "opacity", "rotation", "turn_x", "turn_y", "lens"):
            self.rows[name][0].setVisible(name not in hidden)
        for title in ("Recadrage", "Fondus"):
            self.sections["Image", title].setVisible(not rig)
        self.sections["Image", "Lumière"].setVisible(rig == "light")
        for flip in self._flips.values():
            flip.setVisible(not rig)
        self.in_space.setVisible(not rig)
        if rig:
            self._transitions[0].hide()
        if clip:
            self.in_space.setChecked(clip.look.space)
            self.light_color.show_color(clip.look.light_color)

    def show_values(self, clips: list[Clip], frame: int) -> None:
        """Valeurs à l'instant `frame`. Appelé à chaque déplacement si un réglage est animé."""
        self._frame = frame
        kinds = {self._project.get_track(c.track_id).kind: c for c in reversed(clips)}
        for kind, speed in zip((VIDEO, "audio"), self._speeds, strict=True):
            if kind in kinds:
                speed.show_head(frame)
        looks = {kind: clip.look_at(frame) for kind, clip in kinds.items()}
        labels = {name: rows[0].field.label for name, rows in self.rows.items()} | LABELS
        for name, rows in self.rows.items():
            # Le nom complet d'un réglage de couleur est celui de la zone choisie.
            full = in_zone(self.zone, name) if name in COLOR_FIELDS else name
            if name in NODE_EFFECTS or name in CUTOUT_FIELDS:
                full = in_zone(min(0, self.zone), name)
            for row, kind in zip(rows, self._kinds(name), strict=True):
                if kind not in kinds:
                    continue
                row.show_value(looks[kind].setting(full))
                if row.key:
                    clip = kinds[kind]
                    animation = clip.animation(full)
                    at = min(clip.length - 1, max(0, frame - clip.start))
                    here = bool(animation) and any(k.at == at for k in animation.keys)
                    row.key.show_state(animation is not None, here)
        if clip := kinds.get(VIDEO):
            at = min(clip.length - 1, max(0, frame - clip.start))
            grade = looks[VIDEO].zone(self.zone) if self.zone else looks[VIDEO]
            self.wheels.show_clip(clip, grade, at, self.zone)
            self.tones.show_grade(grade)
            self.lut.show_lut(grade.lut)
            if self.zone > 0 or (self.zone and grade.kind == "mask"):
                self.zone_box.show_zone(clip, grade, at, self.zone < 0)
            elif self.zone:
                self.node_box.show_node(clip, grade, at)
        if clip := kinds.get("audio"):
            self.room.show_look(looks["audio"], self._project.speakers)
            self.rack.show_sounds(looks["audio"].sounds, clip.id)
            self.rack.show_keys(clip, min(clip.length - 1, max(0, frame - clip.start)))
        self.curves.show_clips(clips, frame, labels)

    @staticmethod
    def _kinds(name: str) -> list[str]:
        """Type de clip réglé par chaque ligne portant ce nom, dans l'ordre des pages."""
        return [
            "audio" if page == "Son" else VIDEO
            for page, sections in _PAGES.items()
            for fields in sections.values()
            for field in fields
            if field.name == name
        ]

    @property
    def kind(self) -> str:
        """Type de clip concerné par la page affichée."""
        return (
            "audio"
            if self._tabs["Son"].isChecked() or not self._tabs["Image"].isEnabled()
            else VIDEO
        )

    def _show_project(self, project: Project) -> None:
        surround = project.speakers > 2
        placed = any(c.look.placed for c in self._clips)
        self.sections["Son", "Autour de l'auditeur"].setVisible(surround and not placed)
        self.speakers.setCurrentIndex(self.speakers.findData(project.speakers))
        for widget in (self.listening, self.tester, self._heard):
            self._project_form.setRowVisible(widget, surround)
        if surround:
            self.tester.show_look(Look(), project.speakers)
        for combo, shown in (
            (self._ratio, self._ratio_name(project)),
            (self._size, self._size_name(project)),
        ):
            if combo.itemText(0) not in (*_RATIOS, *_SIZES):
                combo.removeItem(0)
            if combo.findText(shown) < 0:
                combo.insertItem(0, shown)
            combo.setCurrentText(shown)
        index = self._fps.findData(str(project.fps))
        if index < 0:
            self._fps.addItem(f"{number(float(project.fps))} i/s", str(project.fps))
            index = self._fps.count() - 1
        self._fps.setCurrentIndex(index)
        empty = not any(s.clips for s in project.sequences)
        self._fps.setEnabled(empty)
        note = f"{project.width}×{project.height}"
        if not empty:
            note += "\nLa cadence se choisit avant de poser le premier clip."
            note += " L'export peut en utiliser une autre."
        self._note.setText(note)

    @staticmethod
    def _ratio_name(project: Project) -> str:
        actual = project.width / project.height
        for name, (w, h) in _RATIOS.items():
            if abs(actual - w / h) < 0.01:
                return name
        return "Personnalisé"

    @staticmethod
    def _size_name(project: Project) -> str:
        short = min(project.width, project.height)
        return next((n for n, s in _SIZES.items() if s == short), f"{short}p")
