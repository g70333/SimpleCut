"""Fenêtre « Enregistrer comme effet » : un nom, et les réglages à montrer quand on le pose."""

from __future__ import annotations

from collections.abc import Iterable
from typing import NamedTuple

from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QLabel,
    QLineEdit,
    QRadioButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..core import reusable
from ..core.effects import EFFECTS
from ..core.model import (
    AUDIO,
    MOST_KNOBS,
    Clip,
    Look,
    Project,
    ProjectError,
    recipe_from,
)
from ..media import effect_file
from .rows import Field
from .widgets import Check

_START = Look()
_TEXTS = {"title.text": "Texte", "title.color": "Couleur du texte"}
_LIGHTS = {"light_color": "Couleur de la lumière", "light_power": "Puissance"}
_USUAL = (*_TEXTS, *_LIGHTS, *EFFECTS)  # cochés d'avance
_FEW = 6


class Candidate(NamedTuple):
    clip: int
    name: str
    label: str
    element: str
    usual: bool


def _element(project: Project, clip: Clip, slot: Clip | None) -> str:
    if clip.rig == "slot" or (slot and clip.track_id == slot.track_id and not clip.made):
        return "Vidéo"
    if clip.title:
        text = " ".join(clip.title.text.split())
        return f"Titre « {text[:24]}{'…' if len(text) > 24 else ''} »"
    return project.source(clip).name


def candidates(
    project: Project, clips: Iterable[Clip], numbers: dict[int, int], fields: dict[str, Field]
) -> list[Candidate]:
    """Réglages qui font cet effet : ceux qui ont été changés ou animés. `numbers` : les éléments
    que l'effet garde vraiment."""
    clips = [c for c in clips if c.id in numbers]
    sounds = {t.id for t in project.tracks if t.kind == AUDIO}
    slot = None  # dans une scène, seul l'emplacement montre la vidéo du clip
    if not any(c.rig == "slot" for c in clips):
        slot = reusable.base_clip(project, [c.id for c in clips])
    found = []

    def add(clip: Clip, name: str, label: str) -> None:
        found.append(Candidate(clip.id, name, label, _element(project, clip, slot), name in _USUAL))

    for clip in clips:
        if clip.track_id in sounds:
            add(clip, "volume", "Volume")
            continue
        texts = _TEXTS if clip.title else _LIGHTS if clip.rig == "light" else {}
        for name, label in texts.items():
            add(clip, name, label)
        for name, field in fields.items():
            changed = getattr(clip.look, name) != getattr(_START, name) or clip.animation(name)
            if changed and name not in texts:
                add(clip, name, field.label)
    order = {name: i for i, name in enumerate(dict.fromkeys((*_USUAL, *fields)))}
    found.sort(key=lambda c: order.get(c.name, len(order)))
    return found


class EffectDialog(QDialog):
    def __init__(
        self,
        parent,
        content: dict,
        found: list[Candidate],
        name: str = "",
        taken: Iterable[str] = (),
    ):
        """`content` : voir `reusable.gather`. `taken` : noms des effets déjà enregistrés."""
        super().__init__(parent)
        self.setWindowTitle("Enregistrer comme effet")
        self.setMinimumWidth(460)
        self._numbers = content.pop("numbers")
        self._content = content
        self._taken = {one.casefold() for one in taken}
        slot = reusable.has_slot(reusable.scene_of(content))
        self.name = QLineEdit(name, placeholderText="Nom de l'effet")
        self.name.setMaxLength(80)
        self.name.selectAll()
        about = QLabel(
            "Il montrera la vidéo du clip sur lequel il sera posé."
            if slot
            else "Il se posera au-dessus des clips, sans les changer.",
            objectName="quiet",
            wordWrap=True,
        )
        self.lines: list[tuple[Candidate, Check, QLineEdit]] = []
        grid_page = QWidget()
        grid = QGridLayout(grid_page)
        grid.setContentsMargins(0, 0, 8, 0)
        grid.setColumnStretch(1, 1)
        usual = 0
        kept = {(k["clip"], k["name"]): k["label"] for k in content["recipe"]["knobs"]}
        for index, one in enumerate(found):
            key = self._numbers[one.clip], one.name
            usual += one.usual
            check = Check()
            check.setChecked(key in kept if kept else one.usual and usual <= _FEW)
            alike = sum(c.label == one.label for c in found) > 1
            label = kept.get(key) or (f"{one.label}, {one.element}" if alike else one.label)
            text = QLineEdit(label[:60], maxLength=60)
            text.setToolTip("Nom affiché quand l'effet est posé")
            check.setAccessibleName(f"Montrer : {label}")
            check.toggled.connect(self._judge)
            text.textChanged.connect(self._judge)
            element = QLabel(one.element, objectName="quiet")
            element.setMaximumWidth(170)
            for place, widget in enumerate((check, text, element)):
                grid.addWidget(widget, index, place)
            self.lines.append((one, check, text))
        scroll = QScrollArea(widgetResizable=True, frameShape=QScrollArea.Shape.NoFrame)
        scroll.setWidget(grid_page)
        scroll.setMinimumHeight(min(240, grid_page.sizeHint().height()))
        self.middle = QRadioButton("Garder le rythme du début et de la fin, allonger le milieu")
        self.whole = QRadioButton("Étirer tout l'effet")
        group = QButtonGroup(self)
        for button in (self.middle, self.whole):
            group.addButton(button)
        (self.whole if content["recipe"]["whole"] else self.middle).setChecked(True)
        self.problem = QLabel(objectName="quiet", wordWrap=True)
        self.buttons = QDialogButtonBox()
        self.save = self.buttons.addButton("Enregistrer", QDialogButtonBox.ButtonRole.AcceptRole)
        self.buttons.addButton("Annuler", QDialogButtonBox.ButtonRole.RejectRole)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.name.textChanged.connect(self._judge)

        column = QVBoxLayout(self)
        column.setContentsMargins(18, 16, 18, 14)
        column.setSpacing(8)
        column.addWidget(self.name)
        column.addWidget(about)
        if found:
            column.addSpacing(6)
            column.addWidget(QLabel("Réglages à montrer sur les clips", objectName="title"))
            column.addWidget(scroll, 1)
        column.addSpacing(6)
        column.addWidget(QLabel("Sur un clip plus long ou plus court", objectName="title"))
        column.addWidget(self.middle)
        column.addWidget(self.whole)
        column.addWidget(self.problem)
        column.addWidget(self.buttons)
        self._judge()

    def _judge(self, *_args) -> None:
        name = self.name.text().strip()
        problem, replacing = "", name.casefold() in self._taken
        if name:
            try:
                effect_file.place(name)
            except ProjectError as error:
                problem = str(error)
        if sum(check.isChecked() for _one, check, _text in self.lines) > MOST_KNOBS:
            problem = f"Pas plus de {MOST_KNOBS} réglages"
        if any(check.isChecked() and not text.text().strip() for _one, check, text in self.lines):
            problem = "Donner un nom à chaque réglage coché"
        told = problem or ("Un effet porte déjà ce nom : il sera remplacé." if replacing else "")
        self.problem.setText(told)
        self.save.setText("Remplacer" if replacing else "Enregistrer")
        self.save.setEnabled(bool(name) and not problem)

    def content(self, source: str) -> dict:
        """L'effet à enregistrer, sous ce numéro."""
        recipe = self._content["recipe"] | {
            "source": source,
            "whole": self.whole.isChecked(),
            "knobs": [
                {
                    "label": text.text().strip(),
                    "clip": self._numbers[one.clip],
                    "name": one.name,
                }
                for one, check, text in self.lines
                if check.isChecked()
            ],
        }
        recipe_from(recipe)
        return self._content | {"recipe": recipe}
