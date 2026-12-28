"""Points d'une marionnette dans l'aperçu : les poser, les tirer, entourer un morceau à détacher."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF, QTransform

from ..core import puppet
from ..core.model import Clip, Pin

_REACH = 12
_LEFT = Qt.MouseButton.LeftButton
_MORE = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier
_STEP = 5  # pixels entre deux points d'un contour
_LIGHT, _DARK = QColor("#ffffff"), QColor(0, 0, 0, 150)


class PuppetHands(QObject):
    """`mode` : rien, « place » pour poser les points, « move » pour les faire bouger, « cut » pour
    entourer un morceau. Les places sont en hauteurs d'image, depuis son coin en haut à gauche."""

    trying = Signal(str, dict)  # commande, pendant le geste
    done = Signal(str, dict)  # et à la fin
    chosen = Signal()  # d'autres points sont choisis

    def __init__(self, clip: Callable[[], Clip | None], place: Callable[[Clip], tuple]):
        """`clip` donne le clip réglé s'il est à l'image. `place` donne, pour un clip, le passage du
        centre de son image à l'écran, sa demi-taille et ses miroirs."""
        super().__init__()
        self._clip, self._place = clip, place
        self.mode = ""
        self.pins: list[int] = []  # points choisis, dans l'ordre
        self._held: tuple[int, QPointF, Clip] | None = None  # 0 pour le vide
        self._values: tuple[str, dict] | None = None
        self._trace: list[QPointF] = []
        self._box = QRectF()

    def show(self, mode: str) -> None:
        self.mode, self._held, self._values = mode, None, None
        self._trace, self._box = [], QRectF()

    def choose(self, pins: list[int]) -> None:
        if pins != self.pins:
            self.pins = pins
            self.chosen.emit()

    def _map(self, clip: Clip) -> tuple[QTransform, float]:
        """De l'image à l'écran, et la largeur de l'image pour une hauteur de 1."""
        pose, half, flips = self._place(clip)
        aspect, unit = half[0] / half[1], 2 * half[1]
        found = QTransform(pose)
        found.scale(-unit if flips[0] else unit, -unit if flips[1] else unit)
        found.translate(-aspect / 2, -0.5)
        return found, aspect

    def spots(self, clip: Clip, frame: int) -> dict[int, QPointF]:
        """Où se voit chaque point."""
        to_screen, aspect = self._map(clip)
        pins = clip.look_at(frame).pins
        if self.mode == "move":
            places = {i: spot[:2] for i, spot in puppet.pose(pins, aspect).items()}
        else:
            places = {p.id: puppet.home(p, aspect) for p in pins}
        return {i: to_screen.map(QPointF(*spot)) for i, spot in places.items()}

    def at(self, position: QPointF, frame: int) -> int:
        """Le point sous la souris, ou 0."""
        clip = self._clip()
        if clip is None or self.mode == "cut":
            return 0
        gaps = {i: (s - position).manhattanLength() for i, s in self.spots(clip, frame).items()}
        # Un point choisi passe devant ceux qu'il recouvre.
        near = min(gaps, key=lambda i: (gaps[i] >= _REACH, i not in self.pins, gaps[i]), default=0)
        return near if near and gaps[near] < _REACH else 0

    def press(self, event, frame: int) -> None:
        clip = self._clip()
        if clip is None or event.button() != _LEFT:
            return
        position, self._values = event.position(), None
        found = self.at(position, frame)
        if self.mode == "cut":
            self._trace = [position]
        elif found and event.modifiers() & _MORE:
            kept = [i for i in self.pins if i != found]
            self.choose(kept if found in self.pins else [*kept, found])
            return
        self._held = found, position, clip
        self._was = found in self.pins
        if found and not self._was:
            self.choose([found])

    def move(self, event, frame: int) -> None:
        if self._held is None:
            return
        found, origin, clip = self._held
        position = event.position()
        if self.mode == "cut":
            if (position - self._trace[-1]).manhattanLength() >= _STEP:
                self._trace.append(position)
            return
        far = (position - origin).manhattanLength() >= 4
        if not (far or self._values or not self._box.isEmpty()):
            return
        if not found:
            self._box = QRectF(origin, position).normalized()
            return
        to_screen, aspect = self._map(clip)
        back = to_screen.inverted()[0]
        step = back.map(position) - back.map(origin)
        pins = clip.look_at(frame).pins
        if self.mode == "place":
            places = {
                p.id: (p.home_x + step.x() / aspect, p.home_y + step.y())
                for p in pins
                if p.id in self.pins
            }
            places = {i: tuple(min(2, max(-1, v)) for v in at) for i, at in places.items()}
            self._values = "place_pins", {"clip_id": clip.id, "places": places}
        else:
            self._values = (
                "pose_puppet",
                {
                    "clip_id": clip.id,
                    "values": self._pulled(pins, aspect, step),
                    "frame": frame,
                },
            )
        self.trying.emit(*self._values)

    def _pulled(self, pins: tuple[Pin, ...], aspect: float, step: QPointF) -> dict:
        """Emmène ensemble les points choisis, chacun depuis la pose que laissent les autres."""
        start, values = puppet.pose(pins, aspect), {}
        for pin in puppet.ordered(pins):
            if pin.id not in self.pins:
                continue
            to = start[pin.id][0] + step.x(), start[pin.id][1] + step.y()
            for number, found in puppet.moved(pins, aspect, pin.id, to).items():
                values.setdefault(number, {}).update(found)
            pins = puppet.posed(pins, values)
        return values

    def release(self, event, frame: int) -> None:
        if self._held is None or event.button() != _LEFT:
            return
        (found, origin, clip), self._held = self._held, None
        box, self._box = self._box, QRectF()
        trace, self._trace = self._trace, []
        values, self._values = self._values, None
        if self.mode == "cut":
            self._cut(clip, trace)
        elif values:
            self.done.emit(*values)
        elif not box.isEmpty():
            inside = [i for i, spot in self.spots(clip, frame).items() if box.contains(spot)]
            kept = [i for i in self.pins if i not in inside]
            self.choose([*kept, *inside] if event.modifiers() & _MORE else inside)
        elif found:
            # Un simple clic sur le seul point choisi le laisse, pour en poser un qui soit libre.
            alone = self._was and self.pins == [found] and self.mode == "place"
            self.choose([] if alone else [found])
        elif self.mode == "place":
            self._add(clip, origin)
        else:
            self.choose([])

    def _image_spot(self, clip: Clip, position: QPointF) -> tuple[float, float]:
        """En fraction de l'image."""
        to_screen, aspect = self._map(clip)
        spot = to_screen.inverted()[0].map(position)
        return spot.x() / aspect, spot.y()

    def _add(self, clip: Clip, position: QPointF) -> None:
        x, y = self._image_spot(clip, position)
        if not (0 <= x <= 1 and 0 <= y <= 1):
            self.choose([])
            return
        parent = self.pins[-1] if self.pins else 0
        self.done.emit("add_pin", {"clip_id": clip.id, "x": x, "y": y, "parent": parent})

    def _cut(self, clip: Clip, trace: list[QPointF]) -> None:
        size = QPolygonF(trace).boundingRect()
        if len(trace) < 3 or min(size.width(), size.height()) < _STEP:
            return
        outline = [self._image_spot(clip, spot) for spot in trace]
        outline = [tuple(min(1.0, max(0.0, v)) for v in spot) for spot in outline]
        self.done.emit("add_piece", {"clip_id": clip.id, "outline": outline})

    def paint(self, painter: QPainter, frame: int) -> None:
        clip = self._clip()
        if clip is None:
            return
        pins, spots = clip.look.pins, self.spots(clip, frame)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if self.mode != "move":
            to_screen, aspect = self._map(clip)
            for piece in clip.look.pieces:
                shape = QPolygonF([to_screen.map(QPointF(x * aspect, y)) for x, y in piece])
                for pen in (QPen(_DARK, 3), QPen(_LIGHT, 1.2, Qt.PenStyle.DashLine)):
                    painter.setPen(pen)
                    painter.drawPolygon(shape)
        for pen in (QPen(_DARK, 4), QPen(_LIGHT, 1.8)):  # lisible sur fond clair comme sombre
            painter.setPen(pen)
            for pin in pins:
                if pin.parent:
                    painter.drawLine(spots[pin.parent], spots[pin.id])
            if self._trace:
                painter.drawPolyline(QPolygonF(self._trace))
            if not self._box.isEmpty():
                painter.drawRect(self._box)
        for pin in pins:
            chosen, spot = pin.id in self.pins, spots[pin.id]
            painter.setPen(QPen(_DARK, 1.5))
            painter.setBrush(_LIGHT)
            painter.drawEllipse(spot, *((8, 8) if chosen else (5, 5)))
            if chosen:
                painter.setBrush(QColor("#202020"))
                painter.drawEllipse(spot, 4, 4)
        for pin in pins:
            if pin.id in self.pins and pin.name and len(self.pins) == 1:
                self._write(painter, spots[pin.id], pin.name)

    @staticmethod
    def _write(painter: QPainter, spot: QPointF, text: str) -> None:
        metrics = painter.fontMetrics()
        width, height = metrics.horizontalAdvance(text) + 13, metrics.height() + 4
        box = QRectF(spot.x() + 14, spot.y() - height / 2, width, height)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 170))
        painter.drawRoundedRect(box, 4, 4)
        painter.setPen(_LIGHT)
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
