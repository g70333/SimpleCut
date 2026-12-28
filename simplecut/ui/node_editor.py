"""Éditeur du graphe d'un clip : nœuds, liens, et ce qu'on regarde. Il ne change rien lui-même,
il demande à la fenêtre par ses signaux."""

from __future__ import annotations

from dataclasses import dataclass, field

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMenu, QVBoxLayout, QWidget

from ..core import graph
from ..core.effects import EFFECTS
from ..core.model import MOST_NODES, SHAPES, Clip, Node
from ..core.nodes import FIXED, MASK, MODES, NODES
from . import theme
from .icons import IconButton, pixmap

_WIDTH, _HEIGHT = 132.0, 46.0
_PORT, _NEAR = 5.0, 13.0  # rayon d'une prise, et distance où la souris l'attrape, en pixels
_ZOOMS = 0.3, 2.0
_KEYS = Qt.KeyboardModifier


@dataclass
class _Drag:
    kind: str  # "nodes", "wire", "box" ou "view"
    origin: QPointF  # dans le graphe, ou à l'écran pour "view"
    at: QPointF
    source: int = 0  # lien tiré : le nœud d'où il part
    unplugged: tuple[int, int] | None = None  # et l'entrée d'où il vient d'être retiré
    kept: set[int] = field(default_factory=set)  # cadre : ce qui était déjà choisi
    moved: bool = False


class NodeView(QWidget):
    added = Signal(str, object, object)  # sorte, nœud à suivre, place (ou None)
    linked = Signal(int, int, int)  # nœud, entrée, source
    removed = Signal(list)
    moved = Signal(object)  # {nœud: (gauche, haut)}
    copied = Signal(int)
    chosen = Signal(int)  # nœud réglé, ou 0
    viewed = Signal()  # le nœud regardé a changé

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setMinimumSize(240, 120)
        self.nodes: graph.Nodes = ()
        self.selection: set[int] = set()
        self.viewer = 0  # nœud dont l'aperçu montre l'image, 0 pour le résultat
        self._clip = 0
        self._scale, self._shift = 1.0, QPointF(30, 60)
        self._drag: _Drag | None = None
        self._fitted = False

    # --- Contenu

    def show_clip(self, clip: Clip | None) -> None:
        nodes = (clip.look.nodes or graph.start()) if clip else ()
        number = clip.id if clip else 0
        if number != self._clip:
            self._clip, self.selection, self._drag, self._fitted = number, set(), None, False
            self.look_at(0)
        old = {node.id for node in self.nodes}
        self.nodes = nodes
        known = {node.id for node in nodes}
        if self.selection - known:
            self.selection &= known
        if self.viewer not in known:
            self.look_at(0)
        if self._drag and self._drag.kind in ("nodes", "wire") and old != known:
            self._drag = None
        hidden = known - old and not self._shows_all()
        if nodes and self.isVisible() and (hidden or not self._fitted):
            self.fit()
        self.update()

    @property
    def current(self) -> int:
        """Le nœud à régler : celui qui est choisi, s'il est seul et s'il a des réglages."""
        if len(self.selection) != 1:
            return 0
        [number] = self.selection
        return 0 if graph.find(self.nodes, number).kind in FIXED else number

    def choose(self, numbers: set[int]) -> None:
        if numbers != self.selection:
            self.selection = numbers
            self.chosen.emit(self.current)
            self.update()

    def look_at(self, number: int) -> None:
        if number != self.viewer:
            self.viewer = number
            self.viewed.emit()
            self.update()

    def _shows_all(self) -> bool:
        whole = QRectF(self._inside(QPointF()), self._inside(QPointF(self.width(), self.height())))
        return all(whole.contains(self._area(node)) for node in self.nodes)

    def fit(self) -> None:
        """Montre tout le graphe."""
        if not self.nodes:
            return
        left, top = min(n.left for n in self.nodes), min(n.top for n in self.nodes)
        wide = max(n.left for n in self.nodes) + _WIDTH - left
        tall = max(n.top for n in self.nodes) + _HEIGHT - top
        room = (self.width() - 50) / wide, (self.height() - 50) / tall
        self._scale = min(1.0, max(_ZOOMS[0], min(room)))
        middle = QPointF(left + wide / 2, top + tall / 2)
        self._shift = QPointF(self.width() / 2, self.height() / 2) - middle * self._scale
        self._fitted = True
        self.update()

    def resizeEvent(self, event) -> None:
        if not self._drag:
            self.fit()

    def showEvent(self, event) -> None:
        self.fit()

    # --- Géométrie, dans le graphe

    def _inside(self, position: QPointF) -> QPointF:
        return (position - self._shift) / self._scale

    def _area(self, node: Node) -> QRectF:
        shift = QPointF()
        if self._drag and self._drag.kind == "nodes" and node.id in self.selection:
            shift = self._drag.at - self._drag.origin
        return QRectF(node.left + shift.x(), node.top + shift.y(), _WIDTH, _HEIGHT)

    def _exit(self, node: Node) -> QPointF:
        area = self._area(node)
        return QPointF(area.right(), area.center().y())

    def _entry(self, node: Node, slot: int) -> QPointF:
        """Les images entrent à gauche, le masque par en dessous."""
        area, slots = self._area(node), NODES[node.kind].slots
        if slots[slot] == MASK:
            return QPointF(area.center().x(), area.bottom())
        count = len([s for s in slots if s != MASK])
        return QPointF(area.left(), area.top() + _HEIGHT * (slot + 1) / (count + 1))

    def _eye(self, node: Node) -> QRectF:
        area = self._area(node)
        return QRectF(area.right() - 25, area.top() + 5, 16, 16)

    def _node_at(self, spot: QPointF) -> Node | None:
        return next((n for n in reversed(self.nodes) if self._area(n).contains(spot)), None)

    def _entry_at(self, spot: QPointF) -> tuple[Node, int] | None:
        reach = _NEAR / self._scale
        found = [
            ((self._entry(n, slot) - spot).manhattanLength(), n.id, slot)
            for n in self.nodes
            for slot in range(len(n.inputs))
        ]
        distance, number, slot = min(found, default=(reach, 0, 0))
        return (graph.find(self.nodes, number), slot) if distance < reach else None

    def _exit_at(self, spot: QPointF) -> Node | None:
        near = [n for n in self.nodes if n.kind != "output"]
        reach = _NEAR / self._scale
        return next((n for n in near if (self._exit(n) - spot).manhattanLength() < reach), None)

    def _landing(self, spot: QPointF, source: int) -> tuple[Node, int] | None:
        """Entrée où tombe un lien : celle sous la souris, ou la plus utile du nœud."""
        if found := self._entry_at(spot):
            return found if found[0].id != source else None
        node = self._node_at(spot)
        if node is None or node.id == source or not node.inputs:
            return None
        slots = NODES[node.kind].slots
        if graph.find(self.nodes, source).kind == "mask" and MASK in slots:
            return node, slots.index(MASK)
        free = (slot for slot, used in enumerate(node.inputs) if not used and slots[slot] != MASK)
        return node, next(free, 0)

    # --- Souris

    def mousePressEvent(self, event) -> None:
        position, spot = event.position(), self._inside(event.position())
        if event.button() == Qt.MouseButton.MiddleButton:
            self._drag = _Drag("view", position, position)
            return
        if event.button() != Qt.MouseButton.LeftButton or not self.nodes:
            return
        more = bool(event.modifiers() & (_KEYS.ControlModifier | _KEYS.ShiftModifier))
        node = self._node_at(spot)
        if node and self._eye(node).contains(spot):
            self.look_at(0 if node.kind == "output" or self.viewer == node.id else node.id)
        elif source := self._exit_at(spot):
            self._drag = _Drag("wire", spot, spot, source.id)
        elif entry := self._entry_at(spot):
            target, slot = entry
            if target.inputs[slot]:  # le lien reste dans la main
                self._drag = _Drag("wire", spot, spot, target.inputs[slot], (target.id, slot))
        elif node:
            if more:
                self.choose(self.selection ^ {node.id})
            elif node.id not in self.selection:
                self.choose({node.id})
            self._drag = _Drag("nodes", spot, spot)
        else:
            kept = set(self.selection) if more else set()
            self.choose(kept)
            self._drag = _Drag("box", spot, spot, kept=kept)
        self.update()

    def mouseMoveEvent(self, event) -> None:
        position, spot, drag = event.position(), self._inside(event.position()), self._drag
        if drag is None:
            self._hover(spot)
            return
        if drag.kind == "view":
            self._shift += position - drag.at
            drag.at = position
        else:
            drag.moved |= (spot - drag.origin).manhattanLength() * self._scale > 4
            drag.at = spot if drag.moved else drag.origin
            if drag.kind == "box" and drag.moved:
                box = QRectF(drag.origin, spot).normalized()
                self.choose(drag.kept | {n.id for n in self.nodes if box.intersects(self._area(n))})
        self.update()

    def _hover(self, spot: QPointF) -> None:
        shape, tip = Qt.CursorShape.ArrowCursor, ""
        node = self._node_at(spot)
        if node and self._eye(node).contains(spot):
            shape, tip = Qt.CursorShape.PointingHandCursor, "Voir l'image à cette étape"
        elif self._exit_at(spot):
            shape, tip = Qt.CursorShape.CrossCursor, "Tirer un lien vers un autre nœud"
        elif entry := self._entry_at(spot):
            shape, tip = Qt.CursorShape.CrossCursor, NODES[entry[0].kind].slots[entry[1]]
        elif node:
            tip = NODES[node.kind].about
        self.setCursor(shape)
        self.setToolTip(tip)

    def mouseReleaseEvent(self, event) -> None:
        drag, self._drag = self._drag, None
        self.update()
        if drag is None or not drag.moved:
            return
        spot = self._inside(event.position())
        if drag.kind == "nodes":
            shift = spot - drag.origin
            self.moved.emit(
                {
                    n.id: (round(n.left + shift.x(), 1), round(n.top + shift.y(), 1))
                    for n in self.nodes
                    if n.id in self.selection
                }
            )
        elif drag.kind == "wire":
            self._drop(drag, spot, event.globalPosition().toPoint())

    def _drop(self, drag: _Drag, spot: QPointF, position) -> None:
        found = self._landing(spot, drag.source)
        if found:
            target, slot = found
            if drag.unplugged and drag.unplugged != (target.id, slot):
                self.linked.emit(*drag.unplugged, 0)
            if target.inputs[slot] != drag.source:
                self.linked.emit(target.id, slot, drag.source)
        elif drag.unplugged:
            self.linked.emit(*drag.unplugged, 0)
        elif self._node_at(spot) is None:  # dans le vide : le nœud à y mettre
            self._offer(position, spot, drag.source)

    def mouseDoubleClickEvent(self, event) -> None:
        spot = self._inside(event.position())
        if self._node_at(spot) or event.button() != Qt.MouseButton.LeftButton:
            self.mousePressEvent(event)
        else:
            self._offer(event.globalPosition().toPoint(), spot, 0)

    def contextMenuEvent(self, event) -> None:
        spot = self._inside(QPointF(event.pos()))
        node = self._node_at(spot)
        if node is None:
            self._offer(event.globalPos(), spot, 0)
            return
        if node.id not in self.selection:
            self.choose({node.id})
        menu = QMenu(self)
        looking = self.viewer == node.id
        if node.kind != "output":
            menu.addAction("Voir le résultat" if looking else "Voir l'image à cette étape",
                           lambda: self.look_at(0 if looking else node.id))  # fmt: skip
            self._list_kinds(menu.addMenu("Ajouter à la suite"), node.id, None)
        if node.kind not in FIXED:
            menu.addAction("Dupliquer", lambda: self.copied.emit(node.id))
            menu.addAction("Supprimer", self.remove)
        if menu.actions():
            menu.exec(event.globalPos())

    def _offer(self, position, spot: QPointF, after: int) -> None:
        menu = QMenu(self)
        self._list_kinds(menu, after, (spot.x(), spot.y() - _HEIGHT / 2))
        menu.exec(position)

    def _list_kinds(self, menu: QMenu, after: int | None, place) -> None:
        menu.setToolTipsVisible(True)
        for kind, about in NODES.items():
            if kind not in FIXED:
                action = menu.addAction(
                    about.label, lambda kind=kind: self.added.emit(kind, after, place)
                )
                action.setToolTip(about.about)
                action.setEnabled(len(self.nodes) < MOST_NODES)

    def offer_after(self, position) -> None:
        """Le même menu, pour ajouter à la suite du nœud choisi, ou avant le résultat."""
        menu = QMenu(self)
        after = next(iter(self.selection)) if len(self.selection) == 1 else None
        self._list_kinds(menu, after, None)
        menu.exec(position)

    def wheelEvent(self, event) -> None:
        position = event.position()
        delta = event.angleDelta().y() or event.angleDelta().x()
        spot = self._inside(position)
        self._scale = min(_ZOOMS[1], max(_ZOOMS[0], self._scale * 1.0015**delta))
        self._shift = position - spot * self._scale
        self.update()

    # --- Clavier : Suppr agit ici sur les nœuds, et non sur les clips

    def _takes(self, event) -> bool:
        return event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and bool(self.selection)

    def event(self, event) -> bool:
        if event.type() == event.Type.ShortcutOverride and self._takes(event):
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event) -> None:
        if self._takes(event):
            self.remove()
        elif event.key() == Qt.Key.Key_Escape and self._drag:
            self._drag = None
            self.update()
        else:
            super().keyPressEvent(event)

    def remove(self) -> None:
        gone = [n.id for n in self.nodes if n.id in self.selection and n.kind not in FIXED]
        if gone:
            self.removed.emit(gone)

    # --- Dessin

    def paintEvent(self, event) -> None:
        colors = theme.current
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        frame = QPainterPath()
        frame.addRoundedRect(QRectF(self.rect()), 6, 6)
        painter.fillPath(frame, QColor(colors.lane))
        if not self.nodes:
            painter.setPen(QColor(colors.quiet))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "Choisir un clip pour voir ses nœuds")  # fmt: skip
            return
        painter.setClipPath(frame)
        painter.translate(self._shift)
        painter.scale(self._scale, self._scale)
        used = {n.id for n in graph.order(self.nodes, self.viewer or graph.OUTPUT)}
        drag = self._drag
        for node in self.nodes:
            for slot, source in enumerate(node.inputs):
                if source and not (drag and drag.unplugged == (node.id, slot)):
                    start = self._exit(graph.find(self.nodes, source))
                    self._wire(painter, start, node, slot, node.id in used and source in used)
        for node in self.nodes:
            self._paint_node(painter, node, node.id in used)
        if drag and drag.kind == "wire" and drag.moved:
            start = self._exit(graph.find(self.nodes, drag.source))
            found = self._landing(drag.at, drag.source)
            if found:
                self._wire(painter, start, *found, True)
            else:
                self._curve(painter, start, drag.at, False, colors.text)
        if drag and drag.kind == "box" and drag.moved:
            painter.setPen(QPen(QColor(colors.quiet), 1 / self._scale))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRectF(drag.origin, drag.at).normalized())

    def _wire(self, painter, start: QPointF, node: Node, slot: int, lit: bool) -> None:
        colors = theme.current
        upward = NODES[node.kind].slots[slot] == MASK
        self._curve(painter, start, self._entry(node, slot), upward,
                    colors.text if lit else colors.quiet)  # fmt: skip

    @staticmethod
    def _curve(painter, start: QPointF, end: QPointF, upward: bool, color: str) -> None:
        bend = max(30.0, abs(end.x() - start.x()) / 2)
        last = QPointF(end.x(), end.y() + 34) if upward else QPointF(end.x() - bend, end.y())
        path = QPainterPath(start)
        path.cubicTo(QPointF(start.x() + bend, start.y()), last, end)
        painter.setPen(QPen(QColor(color), 1.6))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)

    def _paint_node(self, painter: QPainter, node: Node, used: bool) -> None:
        colors, area = theme.current, self._area(node)
        chosen = node.id in self.selection
        painter.setPen(QPen(QColor(colors.text if chosen else colors.hover), 1.8 if chosen else 1))
        painter.setBrush(QColor(colors.raised))
        painter.drawRoundedRect(area, 7, 7)
        font = painter.font()
        words = area.adjusted(12, 6, -28, -6)
        painter.setPen(QColor(colors.text if used else colors.quiet))
        font.setBold(True)
        painter.setFont(font)
        align = Qt.AlignmentFlag
        about = _about(node)
        high = align.AlignTop if about else align.AlignVCenter
        painter.drawText(words, high | align.AlignLeft, NODES[node.kind].label)
        font.setBold(False)
        painter.setFont(font)
        if about:
            words = area.adjusted(12, 6, -10, -6)
            painter.setPen(QColor(colors.quiet))
            about = painter.fontMetrics().elidedText(
                about, Qt.TextElideMode.ElideRight, int(words.width())
            )
            painter.drawText(words, align.AlignBottom | align.AlignLeft, about)
        if node.kind == "fill":
            painter.setPen(QPen(QColor(colors.quiet), 1))
            painter.setBrush(QColor(node.fill))
            painter.drawRoundedRect(QRectF(area.right() - 26, area.bottom() - 19, 16, 12), 3, 3)
        seen = self.viewer or graph.OUTPUT
        color = colors.text if seen == node.id else colors.quiet
        ratio = self.devicePixelRatioF() * max(1.0, self._scale)
        painter.drawPixmap(self._eye(node).topLeft(), pixmap("eye", 16, color, ratio))
        painter.setPen(QPen(QColor(colors.lane), 1.5))
        for slot, source in enumerate(node.inputs):
            painter.setBrush(QColor(colors.text if source else colors.quiet))
            painter.drawEllipse(self._entry(node, slot), _PORT, _PORT)
        if node.kind != "output":
            painter.setBrush(QColor(colors.text))
            painter.drawEllipse(self._exit(node), _PORT, _PORT)


def _about(node: Node) -> str:
    """Ce qu'il fait, en deux mots."""
    if node.kind == "mask":
        return "Couleurs visées" if node.shape == "all" and node.keyed else SHAPES[node.shape]
    if node.kind == "blend":
        return MODES[node.mode]
    if node.kind == "effect":
        names = [e.short or e.label for name, e in EFFECTS.items() if getattr(node, name, 0)]
        return ", ".join(names) or "Aucun effet"
    if node.kind == "key" and not node.screen:
        return "Aucune couleur"
    return node.fill if node.kind == "fill" else ""


class NodeEditor(QWidget):
    """L'éditeur et sa barre d'outils."""

    cleared = Signal()

    def __init__(self):
        super().__init__()
        self.view = NodeView()
        self.add = IconButton("add", "Ajouter un nœud à la suite de celui qui est choisi")
        self.add.setText("Ajouter un nœud")
        self.add.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.add.clicked.connect(
            lambda: self.view.offer_after(self.add.mapToGlobal(self.add.rect().bottomLeft()))
        )
        self.bin = IconButton("trash", "Supprimer les nœuds choisis")
        self.bin.clicked.connect(self.view.remove)
        self.back = IconButton("eye", "Voir de nouveau le résultat")
        self.back.clicked.connect(lambda: self.view.look_at(0))
        self.name = QLabel(objectName="quiet")
        whole = IconButton("fit", "Voir tout le graphe")
        whole.clicked.connect(self.view.fit)
        self.reset = IconButton("reset", "Retirer tous les nœuds de ce clip")
        self.reset.clicked.connect(self.cleared)
        line = QHBoxLayout()
        line.setSpacing(2)
        line.addWidget(self.add)
        line.addWidget(self.bin)
        line.addStretch()
        line.addWidget(self.name)
        line.addWidget(self.back)
        line.addWidget(whole)
        line.addWidget(self.reset)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(4)
        column.addLayout(line)
        column.addWidget(self.view, 1)
        self.view.viewed.connect(self._refresh)
        self.view.chosen.connect(lambda _number: self._refresh())
        self.show_clip(None)

    def show_clip(self, clip: Clip | None) -> None:
        self.view.show_clip(clip)
        self.add.setEnabled(clip is not None and len(self.view.nodes) < MOST_NODES)
        self.reset.setEnabled(clip is not None and bool(clip.look.nodes))
        self._refresh()

    def _refresh(self) -> None:
        view = self.view
        kinds = {node.kind for node in view.nodes if node.id in view.selection}
        self.bin.setEnabled(bool(kinds - set(FIXED)))
        self.back.setVisible(bool(view.viewer))
        seen = view.viewer and NODES[graph.find(view.nodes, view.viewer).kind].label
        self.name.setText(f"Aperçu : {seen}" if seen else "")
