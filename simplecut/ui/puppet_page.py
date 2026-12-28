"""Section « Marionnette » de l'inspecteur : poser des points sur un personnage et l'animer."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMenu, QPushButton, QVBoxLayout, QWidget

from ..core.model import PIN_LIMITS, PIN_PART, Clip, in_zone
from ..core.motions import BUILT
from ..core.puppet import NAMES
from ..matting.engine import missing
from . import motion_shelf
from .rows import Field, Row
from .widgets import Check, Choice, Segments

PIN_LABELS = {"turn": "Angle", "stretch": "Longueur", "x": "Horizontal", "y": "Vertical"}
_FIELDS = (
    Field("turn", PIN_LABELS["turn"], 1, "°", 1, -180, 180),
    Field("stretch", PIN_LABELS["stretch"], low=0.2, high=2),
    Field("x", PIN_LABELS["x"], decimals=1, low=-1, high=1),
    Field("y", PIN_LABELS["y"], decimals=1, low=-1, high=1),
)
_HELP = {
    "place": "Cliquer sur le personnage pose un point, relié au point choisi. Une articulation se "
    "place là où le corps se plie. Suppr retire les points choisis.",
    "move": "Tirer un point fait bouger le corps et pose une image clé à la tête de lecture. "
    "Avancer dans le clip, puis tirer encore : le mouvement se fait entre les deux.",
    "cut": "Entourer dans l'image un bras ou une jambe posé devant le corps. Il bouge ensuite "
    "séparément, et le trou derrière lui se rebouche.",
}


def _button(text: str, tip: str = "", **options) -> QPushButton:
    button = QPushButton(text, toolTip=tip, **options)
    button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    return button


class PuppetTool(QWidget):
    turned = Signal(str)  # mode voulu dans l'aperçu : voir `PuppetHands`
    skeleton_wanted = Signal()
    changing = Signal(dict)  # réglages des points choisis
    changed = Signal(dict)
    key_toggled = Signal(object)
    removed = Signal()  # les points choisis
    rested = Signal()  # la pose de départ, à cet instant
    named = Signal(str)  # le point choisi
    motion_wanted = Signal(str, bool)  # mouvement fourni ou enregistré, et s'il se répète
    motion_kept = Signal()
    motion_dropped = Signal(str)
    glued = Signal()  # le dernier morceau détaché

    def __init__(self):
        super().__init__()
        self.mode, self._clip_id, self._pins = "", 0, []
        self._searching, self._any = "", False
        self.start = _button("Animer le corps", "Poser des points sur le personnage, puis les "
                             "tirer pour le faire bouger", checkable=True)  # fmt: skip
        self.start.clicked.connect(lambda on: self.turn(self._usual if on else ""))
        self._usual = "place"
        self._ways = Segments(
            ("Placer les points", "Poser les points et les corriger, sur l'image au repos"),
            ("Faire bouger", "Tirer les points pour animer le personnage"),
        )
        self.place, self.pull = self._ways.buttons
        self.place.clicked.connect(lambda: self.turn("place"))
        self.pull.clicked.connect(lambda: self.turn("move"))
        self.skeleton = _button("Poser un squelette complet")
        self.skeleton.clicked.connect(self.skeleton_wanted)
        self.help = QLabel(objectName="quiet", wordWrap=True)
        self._name = QLabel(objectName="quiet", wordWrap=True)
        self.rows = {field.name: self._row(field) for field in _FIELDS}
        self.joint = Choice()
        self.joint.addItem("Sans nom", "")
        for name in NAMES:
            self.joint.addItem(name, name)
        self.joint.setToolTip("Un mouvement se donne d'un personnage à l'autre par ces noms")
        self.joint.activated.connect(lambda _index: self.named.emit(self.joint.currentData()))
        self.motion = _button("Donner un mouvement", "Part de la tête de lecture")
        self.motion.clicked.connect(lambda: self._motions().exec(
            self.motion.mapToGlobal(self.motion.rect().bottomLeft())))  # fmt: skip
        self.repeat = Check("Répéter ce mouvement jusqu'à la fin du clip")
        self.repeat.setChecked(True)
        self.rest = _button("Revenir à la pose de départ", "À la tête de lecture seulement")
        self.rest.clicked.connect(self.rested)
        self.remove = _button("Retirer le point")
        self.remove.clicked.connect(self.removed)
        self.cut = _button("Détacher un membre", _HELP["cut"], checkable=True)
        self.cut.clicked.connect(lambda on: self.turn("cut" if on else "place"))
        self.glue = _button("Recoller", "Recoller au corps le dernier membre détaché")
        self.glue.clicked.connect(self.glued)
        pieces = QHBoxLayout()
        pieces.addWidget(self.cut, 1)
        pieces.addWidget(self.glue)
        self._body = QWidget()
        body = QVBoxLayout(self._body)
        body.setContentsMargins(0, 2, 0, 0)
        for widget in (self._ways, self.skeleton, self.motion, self.repeat, self.help, self._name,
                       self.joint, *self.rows.values(), self.rest, self.remove):  # fmt: skip
            body.addWidget(widget)
        body.addLayout(pieces)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 2)
        column.addWidget(self.start)
        column.addWidget(self._body)
        self._body.hide()

    def _row(self, field: Field) -> Row:
        row = Row(field, PIN_LIMITS[field.name], float(field.name == "stretch"), keyed=True)
        row.changing.connect(lambda name, value: self.changing.emit({name: value}))
        row.changed.connect(lambda name, value: self.changed.emit({name: value}))
        row.key.clicked.connect(lambda _on: self.key_toggled.emit(tuple(self._named(field.name))))
        return row

    def _motions(self) -> QMenu:
        menu, kept = QMenu(self), motion_shelf.names()

        def offer(name: str) -> None:
            menu.addAction(name, lambda: self.motion_wanted.emit(name, self.repeat.isChecked()))

        for name in BUILT:
            offer(name)
        menu.addSeparator()
        for name in kept:
            offer(name)
        menu.addSeparator()
        menu.addAction("Enregistrer le mouvement de ce personnage…", self.motion_kept.emit)
        if kept:
            dropped = menu.addMenu("Supprimer un mouvement enregistré")
            for name in kept:
                dropped.addAction(name, lambda name=name: self.motion_dropped.emit(name))
        return menu

    def show_progress(self, text: str) -> None:
        """Avancement de la recherche des articulations, vide quand elle est finie."""
        self._searching = text
        self.skeleton.setEnabled(not text)
        self._tell_skeleton()

    def _tell_skeleton(self) -> None:
        usual = "Remplacer par un squelette complet" if self._any else "Poser un squelette complet"
        self.skeleton.setText(self._searching or usual)
        tip = "Trouve les articulations du personnage et y pose les points"
        if size := missing("pose"):
            tip += f". La première fois, télécharge {round(size * 1000)} Mo"
        self.skeleton.setToolTip(tip)

    def _named(self, field: str) -> list[str]:
        return [in_zone(PIN_PART + number, field) for number in self._pins]

    def turn(self, mode: str) -> None:
        """Change ce que fait la souris dans l'aperçu."""
        self.mode = mode
        if mode in ("place", "move"):
            self._usual = mode
        self.start.setChecked(bool(mode))
        self.start.setText("Terminer" if mode else "Animer le corps")
        self._body.setVisible(bool(mode))
        (self.pull if mode == "move" else self.place).setChecked(True)
        self.cut.setChecked(mode == "cut")
        self.help.setText(_HELP.get(mode, ""))
        self.turned.emit(mode)

    def show_clip(self, clip: Clip | None, frame: int, chosen: list[int]) -> None:
        """`chosen` : points choisis dans l'aperçu."""
        if clip is None or clip.id != self._clip_id:
            self._clip_id = clip.id if clip else 0
            self._usual = "move" if clip and clip.look.pins else "place"
            if self.mode:
                self.turn(self._usual if clip else "")
        if clip is None or not self.mode:
            return
        look, moving = clip.look_at(frame), self.mode == "move"
        pins = {pin.id: pin for pin in look.pins}
        self._pins = [number for number in chosen if number in pins]
        self.pull.setEnabled(bool(pins))
        self.skeleton.setText("Remplacer par un squelette complet" if pins
                              else "Poser un squelette complet")  # fmt: skip
        self._any = bool(pins)
        self._tell_skeleton()
        self.skeleton.setVisible(self.mode == "place")
        for widget in (self.rest, self.motion, self.repeat):
            widget.setVisible(moving)
        count = len(self._pins)
        self.remove.setVisible(self.mode == "place" and count > 0)
        self.remove.setText(f"Retirer les {count} points" if count > 1 else "Retirer le point")
        self.cut.setVisible(not moving and bool(pins))
        self.glue.setVisible(not moving and bool(look.pieces))
        last = pins[self._pins[-1]] if self._pins else None
        self._name.setVisible(moving and count > 0)
        self.joint.setVisible(self.mode == "place" and count == 1)
        if count == 1:
            self.joint.setCurrentIndex(max(0, self.joint.findData(last.name)))
        if count > 1:
            self._name.setText(f"{count} points choisis")
        elif last:
            self._name.setText(last.name or f"Point {last.id}")
        for name, row in self.rows.items():
            fits = last and (name == "turn" or (name == "stretch") == bool(last.parent))
            row.setVisible(bool(moving and fits))
            if fits:
                row.show_value(getattr(last, name))
                animation = clip.animation(in_zone(PIN_PART + last.id, name))
                at = min(clip.length - 1, max(0, frame - clip.start))
                here = bool(animation) and any(key.at == at for key in animation.keys)
                row.key.show_state(animation is not None, here)
