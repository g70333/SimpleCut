"""Réglages d'un effet posé, dans l'inspecteur."""

from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QWidget

from ..core import reusable
from ..core.model import AMOUNTS, LIMITS, PACES, Clip, Knob, Look, Media, Project
from .rows import LABEL, Field, Row, Section
from .widgets import Swatch

_PACE = "pace"


def effect_of(project: Project, clip: Clip) -> Media | None:
    media = project.source(clip)
    return media if media.effect and media.effect.source else None


class _Text(QWidget):
    """Un texte de l'effet. La frappe s'enregistre après une courte pause."""

    changed = Signal(str)

    def __init__(self, label: str):
        super().__init__()
        self.edit = QPlainTextEdit(tabChangesFocus=True)
        self.edit.setFixedHeight(50)
        self.edit.setAccessibleName(label)
        self.pause = QTimer(self, singleShot=True, interval=500)
        self.pause.timeout.connect(lambda: self.changed.emit(self.edit.toPlainText()))
        self.edit.textChanged.connect(self.pause.start)
        name = QLabel(label, objectName="quiet")
        name.setMinimumWidth(LABEL)
        line = QHBoxLayout(self)
        line.setContentsMargins(0, 1, 0, 1)
        line.addWidget(name, 0, Qt.AlignmentFlag.AlignTop)
        line.addWidget(self.edit, 1)

    def show_value(self, text: str) -> None:
        if not self.pause.isActive() and self.edit.toPlainText() != text:
            with QSignalBlocker(self.edit):
                self.edit.setPlainText(text)

    def flush(self) -> None:
        if self.pause.isActive():
            self.pause.stop()
            self.changed.emit(self.edit.toPlainText())


class _Color(QWidget):
    changed = Signal(str)

    def __init__(self, label: str):
        super().__init__()
        self.swatch = Swatch(label)
        self.swatch.picked.connect(self.changed)
        name = QLabel(label, objectName="quiet")
        name.setMinimumWidth(LABEL)
        line = QHBoxLayout(self)
        line.setContentsMargins(0, 1, 0, 1)
        line.addWidget(name)
        line.addWidget(self.swatch)
        line.addStretch()

    def show_value(self, color: str) -> None:
        self.swatch.show_color(color)


class EffectSection(Section):
    """Ce qui se montre d'un effet, sans avoir à l'ouvrir. Tout va à chaque clip choisi qui porte le
    même effet."""

    turning = Signal(list, int, object)  # clips, réglage, valeur, pendant le geste
    turned = Signal(list, int, object)
    pacing = Signal(list, float)
    paced = Signal(list, float)
    fitted = Signal(list)
    opened = Signal(int)
    updated = Signal(int)
    dropped = Signal(list)

    def __init__(self, fields: dict[str, Field]):
        super().__init__("Effet", "Mes effets")
        self._fields = fields
        self._clips: list[int] = []
        self._shape: tuple = ()
        self.knobs: list[QWidget | None] = []
        self._place = self.rows.count()
        self.pace = Row(Field(_PACE, "Vitesse", low=PACES[0], high=PACES[1], log=True), PACES, 1.0)
        self.pace.setToolTip("Vitesse des mouvements du début et de la fin de l'effet")
        self.pace.changing.connect(lambda _name, value: self.pacing.emit(self._clips, value))
        self.pace.changed.connect(lambda _name, value: self.paced.emit(self._clips, value))
        self.fit = self._button("Adapter l'effet à la durée du clip", self.fitted, True)
        self.open = self._button("Ouvrir l'effet", self.opened)
        self.open.setToolTip("Modifier la scène de cet effet. Seul ce clip change")
        self.update_ = self._button("", self.updated)
        self.drop = self._button("Retirer l'effet", self.dropped, True)
        self.rows.addWidget(self.pace)
        self.rows.addWidget(self.fit)
        line = QHBoxLayout()
        line.addWidget(self.open, 1)
        line.addWidget(self.drop, 1)
        self.rows.addLayout(line)
        self.rows.addWidget(self.update_)

    def _button(self, text: str, signal, several: bool = False) -> QPushButton:
        button = QPushButton(text)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.clicked.connect(
            lambda: self._clips and signal.emit(self._clips if several else self._clips[0])
        )
        return button

    def show_clips(self, project: Project, clips: list[Clip], known: bool) -> None:
        """`known` : l'effet est encore dans « Mes effets »."""
        worn = [(c, media) for c in clips if (media := effect_of(project, c))]
        self.setVisible(bool(worn))
        if not worn:
            self.flush()
            self._clips, self._shape = [], ()
            return
        clip, media = worn[0]
        recipe, scene = media.effect, project.opened(media.id)
        same = [c.id for c, m in worn if self._kind(m) == self._kind(media)]
        if same != self._clips:
            self.flush()  # la frappe en cours appartient au clip précédent
            self._clips = same
        self.fold.setText(f"Effet « {media.name} »")
        values = [reusable.knob_value(scene, knob) for knob in recipe.knobs]
        moving = {c.id: {a.name for a in c.animations} for c in scene.clips}
        shape = tuple(
            (knob.label, knob.name, knob.name in moving.get(knob.clip, ()), value is None)
            for knob, value in zip(recipe.knobs, values, strict=True)
        )
        if shape != self._shape:
            self._shape = shape
            self._build(recipe.knobs, shape)
        for widget, value in zip(self.knobs, values, strict=True):
            if widget is not None:
                widget.show_value(value)
        length = max(c.end for c in scene.clips)
        calm = recipe.hold[1] - recipe.hold[0]
        self.pace.setVisible(not recipe.whole and 0 < calm < length)
        self.pace.show_value(recipe.pace)
        self.fit.setVisible(clip.length != length or bool(clip.source_in))
        self.update_.setText(
            "Mettre à jour l'effet enregistré" if known else "Ajouter à « Mes effets »"
        )
        self.update_.setToolTip(
            "Les prochaines poses auront ces réglages. Les clips déjà habillés ne changent pas"
        )

    def _kind(self, media: Media) -> tuple:
        return media.effect.source, tuple((k.label, k.name) for k in media.effect.knobs)

    def _build(self, knobs: tuple[Knob, ...], shape: tuple) -> None:
        for widget in filter(None, self.knobs):
            self.rows.removeWidget(widget)
            widget.hide()
            widget.deleteLater()
        self.knobs = []
        for index, (label, name, moving, gone) in enumerate(shape):
            widget = None if gone else self._widget(index, label, name, moving)
            if widget:
                self.rows.insertWidget(self._place + index, widget)
            self.knobs.append(widget)

    def _widget(self, index: int, label: str, name: str, moving: bool) -> QWidget:
        def done(*args) -> None:
            self.turned.emit(self._clips, index, args[-1])

        if name in ("title.text", "title.color", "light_color"):
            widget = _Text(label) if name == "title.text" else _Color(label)
            widget.changed.connect(done)
            return widget
        if moving:
            row = Row(Field(name, label, low=0, high=2), (0, AMOUNTS), 1.0)
            row.setToolTip("Force du mouvement. 100 % : tel qu'enregistré")
        else:
            field = self._fields.get(name) or Field(name, label)
            row = Row(field, LIMITS[name], float(getattr(Look(), name)))
            row.rename(label)
        row.changing.connect(lambda _name, value: self.turning.emit(self._clips, index, value))
        row.changed.connect(done)
        return row

    def flush(self) -> None:
        """Enregistre tout de suite un texte en cours de frappe."""
        for widget in self.knobs:
            if isinstance(widget, _Text):
                widget.flush()
