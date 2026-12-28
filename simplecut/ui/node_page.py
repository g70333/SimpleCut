"""Réglages propres à un nœud : son intensité, et ce que les autres outils ne règlent pas."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ..core.model import NODE_LIMITS, Clip, Node, in_zone
from ..core.nodes import MODES, NODES
from .rows import LABEL, Field, Row, Section
from .widgets import Choice, Swatch

PLACE = ("x", "y", "scale", "rotation")
_AMOUNTS = {"blend": "Opacité", "place": "Opacité", "fill": "Opacité"}


def animated_together(node: Node) -> tuple[str, ...]:
    """Réglages sur lesquels la touche des images clés agit d'un coup."""
    return PLACE if node.kind == "place" else ("amount",)


class NodeBox(QWidget):
    changing = Signal(dict)
    changed = Signal(dict)
    key_toggled = Signal(object)
    key_menu_requested = Signal(object, object)

    def __init__(self):
        super().__init__()
        self.rows: dict[str, Row] = {}
        self.section = Section("Nœud", "Couleur")
        self.mode = Choice()
        for name, label in MODES.items():
            self.mode.addItem(label, name)
        self.mode.activated.connect(
            lambda _index: self.changed.emit({"mode": self.mode.currentData()})
        )
        self.fill = Swatch("Couleur du nœud")
        self.fill.picked.connect(lambda color: self.changed.emit({"fill": color}))
        self._mode, self._fill = _line("Mélange", self.mode), _line("Couleur", self.fill)
        self.section.rows.addWidget(self._mode)
        self.section.rows.addWidget(self._fill)
        for field in (
            Field("x", "Horizontal", decimals=1, low=-0.5, high=0.5),
            Field("y", "Vertical", decimals=1, low=-0.5, high=0.5),
            Field("scale", "Échelle", low=0.01, high=3),
            Field("rotation", "Rotation", 1, "°", 1, -180, 180),
            Field("amount", "Intensité"),
        ):
            self._add_row(field)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.section)

    def _add_row(self, field: Field) -> None:
        name = field.name
        row = Row(field, NODE_LIMITS[name], float(getattr(Node(), name)), keyed=True)
        row.changing.connect(lambda name, value: self.changing.emit({name: value}))
        row.changed.connect(lambda name, value: self.changed.emit({name: value}))
        row.key.clicked.connect(lambda _on: self.key_toggled.emit((name,)))
        row.key.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        row.key.customContextMenuRequested.connect(
            lambda _spot: self.key_menu_requested.emit((name,), row.key)
        )
        self.rows[name] = row
        self.section.rows.addWidget(row)

    def show_node(self, clip: Clip, node: Node, at: int) -> None:
        """`node` : ses réglages sur l'image `at` du clip."""
        self.section.fold.setText(NODES[node.kind].label)
        self._mode.setVisible(node.kind == "blend")
        self.mode.setCurrentIndex(self.mode.findData(node.mode))
        self._fill.setVisible(node.kind == "fill")
        self.fill.show_color(node.fill)
        for name, row in self.rows.items():
            row.setVisible((node.kind == "place" or name == "amount") and node.kind != "key")
            row.show_value(getattr(node, name))
            animation = clip.animation(in_zone(-node.id, name))
            here = bool(animation) and any(key.at == at for key in animation.keys)
            row.key.show_state(animation is not None, here)
        self.rows["amount"].rename(_AMOUNTS.get(node.kind, "Intensité"))


def _line(label: str, widget: QWidget) -> QWidget:
    holder = QWidget()
    line = QHBoxLayout(holder)
    line.setContentsMargins(0, 0, 0, 0)
    name = QLabel(label, objectName="quiet")
    name.setMinimumWidth(LABEL)
    line.addWidget(name)
    line.addWidget(widget, 0 if isinstance(widget, Swatch) else 1)
    if isinstance(widget, Swatch):
        line.addStretch()
    return holder
