"""Éléments d'une scène 3D : la liste, de quoi en ajouter, et la répartition en profondeur."""

from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core.model import VIDEO, Clip, Project
from .icons import icon
from .rows import Field, Row
from .widgets import Check, Choice, Segments

_ID = Qt.ItemDataRole.UserRole
_ORDERS = {"Noms des fichiers": "name", "Ordre actuel": "depth", "Au hasard": "random"}
_KINDS = {
    "pictures": ("photo", "Images ou vidéos…"),
    "slot": ("film", "Emplacement vidéo"),
    "title": ("title", "Titre"),
    "model": ("cube", "Objet 3D…"),
    "camera": ("camera", "Caméra"),
    "light": ("light", "Lumière"),
    "sound": ("sound", "Son…"),
}
_NEAR = 0.25
_RIGHT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter


class ScenePanel(QWidget):
    added = Signal(str)  # une clé de `_KINDS`
    chosen = Signal(set)  # clips choisis dans la liste
    spreading = Signal(dict)  # pendant le geste
    spread = Signal(dict)
    faded = Signal(list, float)  # couches, et distance où elles s'effacent
    crossed = Signal()
    opened = Signal(int)  # une autre scène, ou 0 pour une nouvelle
    renamed = Signal(int)
    kept = Signal()  # enregistrer la scène comme effet

    def __init__(self):
        super().__init__()
        self._project: Project | None = None
        self._shown: tuple = ()
        self._selected: set[int] = set()
        self._draw = 0  # change le hasard à chaque répartition
        self._scenes = Choice()
        self._scenes.setAccessibleName("Scène")
        self._scenes.activated.connect(self._pick_scene)
        add = QPushButton("Ajouter")
        add.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.menu = QMenu(add)
        for kind, (name, text) in _KINDS.items():
            self.menu.addAction(icon(name), text, lambda kind=kind: self.added.emit(kind))
        add.setMenu(self.menu)

        self.list = QTreeWidget(objectName="elements")
        self.list.setColumnCount(2)
        self.list.setHeaderHidden(True)
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.list.setIndentation(14)
        header = self.list.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.list.itemSelectionChanged.connect(self._picked)

        self.gap = Row(Field("gap", "Écart", low=0, high=4), (0, 100), 0.5)
        self.chance = Row(Field("chance", "Hasard"), (0, 1), 0.0)
        self.gap.setToolTip("Distance entre deux couches. 100 % : la hauteur du cadre")
        self.chance.setToolTip("Rend les écarts irréguliers")
        self.gap.show_value(0.5)
        self.chance.show_value(0.0)
        self._values = {"gap": 0.5, "chance": 0.0}
        for row in (self.gap, self.chance):
            row.changing.connect(lambda name, value: self._change(name, value, self.spreading))
            row.changed.connect(lambda name, value: self._change(name, value, self.spread))
        self.order = Choice()
        self.order.addItems(list(_ORDERS))
        self.order.setAccessibleName("Ordre des couches, de la plus proche à la plus éloignée")
        self.order.setToolTip(self.order.accessibleName())
        self.apply = QPushButton("Répartir en profondeur", objectName="strong")
        self.apply.clicked.connect(self._apply)
        self.fade = Check("Effacer les couches que la caméra frôle")
        self.fade.setToolTip("Sinon elles emplissent l'image d'un coup avant de disparaître")
        self.fade.clicked.connect(
            lambda on: self.faded.emit([c.id for c in self.targets()], _NEAR if on else 0.0)
        )
        self.cross = QPushButton("Animer la caméra à travers les couches")
        self.cross.setToolTip(
            "De la première couche jusqu'à l'emplacement vidéo, ou jusqu'à la dernière"
        )
        self.cross.clicked.connect(self.crossed)
        for button in (self.apply, self.cross):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self.depth = QWidget()
        column = QVBoxLayout(self.depth)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(6)
        line = QHBoxLayout()
        label = QLabel("Ordre", objectName="quiet")
        label.setMinimumWidth(self.gap._label.minimumWidth())
        line.addWidget(label)
        line.addWidget(self.order, 1)
        for part in (self.gap, self.chance, line, self.apply, self.fade, self.cross):
            column.addLayout(part) if part is line else column.addWidget(part)

        self.keep = QPushButton("Enregistrer comme effet…")
        self.keep.setToolTip("Pour poser cette scène sur d'autres clips, dans tous les projets")
        self.keep.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.keep.clicked.connect(self.kept)

        column = QVBoxLayout(self)
        column.setContentsMargins(12, 10, 12, 12)
        column.setSpacing(8)
        top = QHBoxLayout()
        top.addWidget(self._scenes, 1)
        top.addWidget(add)
        column.addLayout(top)
        column.addWidget(self.list, 1)
        column.addWidget(self.depth)
        column.addWidget(self.keep)

    def show_scene(self, project: Project, selection: set[int]) -> None:
        self._project, self._selected = project, set(selection)
        self._list_scenes(project)
        videos = {t.id for t in project.tracks_of(VIDEO)}
        clips = [c for c in project.clips if c.track_id in videos or c.look.placed]
        shown = tuple(
            (c.id, project.source(c).name, c.look.z, bool(c.animations), c.carrier) for c in clips
        )
        with QSignalBlocker(self.list):
            if shown != self._shown:
                self._shown = shown
                self._fill(project, clips)
            self._mark(self.list.invisibleRootItem())
        targets = self.targets()
        self.depth.setVisible(bool(self._layers()))
        self.keep.setEnabled(bool(project.clips))
        self.fade.setChecked(bool(targets) and all(c.look.near for c in targets))
        picked = any(c.id in self._selected for c in targets)
        which = "couches choisies" if picked else "couches"
        self.apply.setText(f"Répartir {len(targets)} {which} en profondeur")
        self.apply.setEnabled(len(targets) > 1)
        self.cross.setEnabled(len(self._layers()) > 1)

    def targets(self) -> list[Clip]:
        """Les couches choisies s'il y en a plusieurs, sinon toutes."""
        layers = self._layers()
        chosen = [c for c in layers if c.id in self._selected]
        return chosen if len(chosen) > 1 else layers

    def _layers(self) -> list[Clip]:
        project = self._project
        videos = {t.id for t in project.tracks_of(VIDEO)}
        return [c for c in project.clips if c.track_id in videos and c.rig in ("", "slot")]

    def _list_scenes(self, project: Project) -> None:
        scenes = [
            m for m in project.media if m.is_scene and (not m.effect or m.id == project.current)
        ]
        names = [(m.name, m.id) for m in scenes] + [("Renommer la scène…", -1)]
        names.append(("Nouvelle scène", 0))
        with QSignalBlocker(self._scenes):
            if names != [
                (self._scenes.itemText(i), self._scenes.itemData(i))
                for i in range(self._scenes.count())
                if self._scenes.itemText(i)
            ]:
                self._scenes.clear()
                for i, (name, number_) in enumerate(names):
                    if i == len(scenes):
                        self._scenes.insertSeparator(i)
                    self._scenes.addItem(name, number_)
            self._scenes.setCurrentIndex(max(0, self._scenes.findData(project.current)))

    def _pick_scene(self, index: int) -> None:
        found, current = self._scenes.itemData(index), self._project.current
        with QSignalBlocker(self._scenes):
            self._scenes.setCurrentIndex(self._scenes.findData(current))
        if found == -1:
            self.renamed.emit(current)
        elif found is not None and found != current:
            self.opened.emit(found)

    def _fill(self, project: Project, clips: list[Clip]) -> None:
        folded = {
            self.list.topLevelItem(i).text(0)
            for i in range(self.list.topLevelItemCount())
            if not self.list.topLevelItem(i).isExpanded()
        }
        self.list.clear()
        for kind in ("camera", "light", "slot"):
            for clip in clips:
                if clip.rig == kind:
                    self._add(self.list, project, clip)
        for clip in clips:
            if clip.look.placed:
                self._add(self.list, project, clip)
        pictures = (c for c in clips if not (c.rig or c.look.placed))
        layers = sorted(pictures, key=lambda c: (c.look.z, c.id))
        if not layers:
            return
        name = "Couches"
        group = QTreeWidgetItem(self.list, [name, str(len(layers))])
        group.setIcon(0, icon("layers"))
        group.setTextAlignment(1, _RIGHT)
        group.setToolTip(0, "Un clic choisit toutes les couches")
        for clip in layers:
            self._add(group, project, clip)
        group.setExpanded(name not in folded)

    def _add(self, parent, project: Project, clip: Clip) -> None:
        media = project.source(clip)
        if clip.rig == "camera":
            note = "animée" if clip.animations else "fixe"
        elif clip.look.placed and (bearers := project.bearers(clip)):
            note = f"suit {project.source(bearers[0]).name}"
            note = note if len(note) < 19 else note[:17] + "…"
        elif not (clip.look.space or clip.rig):
            note = "à plat"
        else:
            note = "animé" if clip.look.placed else "animée"
            note = note if clip.animation("z") else f"{round(clip.look.z * 100)} %"
        row = QTreeWidgetItem(parent, [media.name, note])
        name = {"slot": "film"}.get(clip.rig, clip.rig) or (
            "sound"
            if clip.look.placed
            else "title"
            if clip.title
            else "cube"
            if media.is_model
            else "photo"
        )
        row.setIcon(0, icon(name))
        row.setData(0, _ID, clip.id)
        row.setTextAlignment(1, _RIGHT)
        row.setToolTip(0, media.name)
        row.setToolTip(1, "Profondeur" if note[0].isdigit() or note[0] == "-" else "")

    def _mark(self, parent: QTreeWidgetItem) -> None:
        for i in range(parent.childCount()):
            row = parent.child(i)
            self._mark(row)
            inside = [row.child(k).data(0, _ID) for k in range(row.childCount())]
            row.setSelected(
                self._selected.issuperset(inside) if inside else row.data(0, _ID) in self._selected
            )

    def _picked(self) -> None:
        """Choisir le groupe choisit tout ce qu'il contient."""
        found = set()
        rows = self.list.selectedItems()
        alone = [r for r in rows if r.data(0, _ID) is not None]
        group = next((r for r in rows if r.data(0, _ID) is None), None)
        if group is not None and (self.list.currentItem() is group or not alone):
            found = {group.child(i).data(0, _ID) for i in range(group.childCount())}
        self.chosen.emit(found | {r.data(0, _ID) for r in alone})

    def _change(self, name: str, value: float, signal) -> None:
        self._values[name] = value
        signal.emit(self.settings("depth"))

    def _apply(self) -> None:
        self._draw += 1
        self.spread.emit(self.settings(_ORDERS[self.order.currentText()]))

    def settings(self, order: str) -> dict:
        """Ce que demande `spread_depth`. Les curseurs gardent l'ordre des couches."""
        targets = self.targets()
        first = min((c.look.z for c in targets), default=0.0)
        return {
            "clip_ids": [c.id for c in targets],
            "first": first,
            **self._values,
            "seed": self._draw,
            "order": order,
        }


def view_switch() -> Segments:
    return Segments(
        (
            "Vue libre",
            "Tirer : tourner. Clic droit et tirer : glisser. Molette : avancer",
        ),
        ("Vue de la caméra", "Ce que montre la scène dans le montage"),
    )
