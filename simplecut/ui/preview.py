"""Aperçu : même moteur de rendu que l'export, et placement des clips à la souris."""

from __future__ import annotations

import math
import time
from collections.abc import Iterable
from dataclasses import replace
from itertools import product

import moderngl
import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF, QTransform
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QWidget

from ..core.model import PIN_PART, VIDEO, Clip, Look, Project, in_zone, limits, part_of
from ..media.solid import Volume
from ..media.source import Picture
from ..media.timeline import Layer
from ..media.title import title_size
from ..playback.player import Player
from ..render import space
from ..render.compositor import Compositor, eyes_at, place
from ..render.scopes import Scopes
from .free_view import FreeView, Hand, paint_space
from .puppet_hands import PuppetHands
from .zone_handles import ZoneShape

_SCOPE_PAUSE = 1 / 30
_HANDLE = 5
_REACH = 11
_SNAP = 8
_TURN = 0.3  # degrés par pixel
_ALT = Qt.KeyboardModifier.AltModifier
_AROUND = 0.08  # ce que prend un clic, en hauteurs d'image
_MORE = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier


class Preview(QOpenGLWidget):
    moved = Signal(int)  # numéro de l'image affichée
    arrived = Signal()  # une image décodée est là, prête à être dessinée
    unavailable = Signal(str)
    troubled = Signal(str)  # ce qui manque pour montrer la bonne image, dit une seule fois
    measured = Signal(dict)  # oscilloscope et compagnie, voir `render.scopes`

    def __init__(self, player: Player, project: Project):
        super().__init__()
        self.setMinimumSize(320, 180)
        self._player = player
        self._project = project
        self._layers: list[Layer] = []
        self._stale = True
        self.free: FreeView | None = None  # vue libre d'une scène, à la place de sa caméra
        self._context: moderngl.Context | None = None
        self._compositor: Compositor | None = None
        self._frame, self._playing = -1, False
        self._revealed: dict[int, int] = {}
        self._laid = 0
        self._told: set[str] = set()
        self._scopes: Scopes | None = None
        self._wanted: tuple[frozenset[str], float] = frozenset(), 1.0  # mesures et zoom
        self._late = False  # l'image a changé depuis la dernière mesure
        self._measuring = False
        self._measured, self._rest = 0.0, _SCOPE_PAUSE  # dernière mesure, et temps entre deux
        self.overlay = Overlay(self)
        timer = QTimer(self, interval=8, timerType=Qt.TimerType.PreciseTimer)
        timer.timeout.connect(self._tick)
        timer.start()

    @property
    def project(self) -> Project:
        return self._project

    @property
    def layers(self) -> list[Layer]:
        return self._layers

    @property
    def frame(self) -> int:
        return self._player.frame

    def set_project(self, project: Project) -> None:
        self._project = project
        self._stale = True
        self.update()
        self.overlay.update()

    def look_freely(self, view: FreeView | None) -> None:
        """Regarde la scène depuis cette vue, ou par sa caméra si c'est None."""
        self.free, self._stale = view, True
        self.overlay.view_changed()
        self.refresh()

    def refresh(self) -> None:
        self._stale = True
        self.update()
        self.overlay.update()

    def eye(self) -> Look | None:
        """D'où la scène est vue : la vue libre, sinon sa caméra."""
        return self.free.look() if self.free else eyes_at(self._project, self.frame)[0]

    def inset(self) -> QRectF:
        """Où la vue libre montre l'image de la caméra."""
        area = self.picture_area()
        size = area.size() * 0.3
        return QRectF(area.right() - size.width() - 10, area.top() + 10, *size.toTuple())

    def picture_area(self) -> QRectF:
        """Zone de l'écran occupée par le cadre du projet, en pixels logiques."""
        margin = 8
        width, height = self.width() - 2 * margin, self.height() - 2 * margin
        scale = min(width / self._project.width, height / self._project.height)
        w, h = self._project.width * scale, self._project.height * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def color_at(self, clip: Clip, look: Look, spot: QPointF) -> tuple[float, float, float] | None:
        """Couleur d'un clip sous un point de l'écran, avec ces réglages. None s'il n'y est pas."""
        layer = next((layer for layer in self._layers if layer[0] == clip.id), None)
        if layer is None or self._compositor is None:
            return None
        area = self.picture_area()
        place = (spot - area.topLeft()) * self._project.width / area.width()
        self.makeCurrent()
        try:
            spot = place.x(), place.y()
            return self._compositor.color_at(self._project, layer, look, spot, self.frame)
        finally:
            self.doneCurrent()
            self._stale = True
            self.update()

    def picture(self) -> QImage | None:
        """L'image affichée, sans ses bords. None s'il n'y a rien à voir."""
        if self._compositor is None or not self._layers:
            return None
        whole, area = self.grabFramebuffer(), self.picture_area()
        ratio = whole.width() / max(1, self.width())
        corner = area.topLeft() * ratio
        return whole.copy(QRectF(corner, area.size() * ratio).toRect())

    def glance(self, clip: Clip, cut: bool = False, side: int = 192) -> np.ndarray | None:
        """Petite version de l'image d'origine d'un clip, s'il est à l'écran. Avec `cut`, elle est
        détourée comme lui."""
        layer = next((layer for layer in self._layers if layer[0] == clip.id), None)
        if layer is None or self._compositor is None:
            return None
        self.makeCurrent()
        try:
            look = clip.look_at(self.frame) if cut else None
            return self._compositor.glance(self._project, layer, side, look)
        finally:
            self.doneCurrent()
            self._stale = True
            self.update()

    def reveal(self, zones: dict[int, int]) -> None:
        """Pour chacun de ces clips, éteint ce que cette zone ne prend pas, ou montre le masque de
        son fond vert. Voir `render.compositor.Shown`."""
        if zones != self._revealed:
            self._revealed, self._stale = zones, True
            self.update()

    def lay(self, clip_id: int) -> None:
        """Montre la marionnette de ce clip au repos, pour y placer ses points. 0 : comme elle est
        animée."""
        if clip_id != self._laid:
            self._laid = clip_id
            self.refresh()

    def _seen(self) -> Project:
        """Le montage tel que l'aperçu le montre."""
        clip = self._project.find_clip(self._laid) if self._laid else None
        if clip is None or not clip.look.pins:
            return self._project
        kept = tuple(a for a in clip.animations if part_of(a.name)[0] < PIN_PART)
        laid = replace(clip, look=replace(clip.look, pins=()), animations=kept)
        return self._project.with_clips(laid if c is clip else c for c in self._project.clips)

    def measure(self, kinds: Iterable[str], zoom: float) -> None:
        """Ce qu'il faut mesurer sur chaque image affichée."""
        self._wanted, self._late = (frozenset(kinds), zoom), True

    def _follow_scopes(self) -> None:
        """Recueille les mesures en cours, ou en redemande si l'image a changé."""
        now = time.monotonic()
        if self._measuring:
            if now - self._measured < 0.008:
                return  # la carte graphique travaille encore
            self._measuring = False
            self.makeCurrent()
            results = self._scopes.collect()
            self.doneCurrent()
            # Sur une machine lente, les mesures ne prennent jamais plus d'un cinquième du temps.
            spent = time.monotonic() - now
            self._rest = min(1.0, max(_SCOPE_PAUSE, 5 * spent))
            self.measured.emit(results)
        elif self._late and self._wanted[0] and now - self._measured > self._rest:
            self.update()

    def _tick(self) -> None:
        fresh, layers = self._player.update()
        if fresh:
            self._layers, self._stale = layers, True
            self.update()
            self.arrived.emit()
        state = self._player.frame, self._player.playing
        if state != (self._frame, self._playing):
            self._frame, self._playing = state
            self.moved.emit(self._frame)
            self.overlay.update()
        self._follow_scopes()

    def initializeGL(self) -> None:
        try:
            self._context = moderngl.create_context(require=330)
            self._compositor = Compositor(self._context)
        except Exception as error:
            self._compositor = None
            self.unavailable.emit(str(error))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._stale = self._stale or self.free is not None  # elle est gardée à la taille affichée
        self.overlay.setGeometry(self.rect())

    def paintGL(self) -> None:
        if self._compositor is None:
            return
        screen = self._context.detect_framebuffer(self.defaultFramebufferObject())
        ratio = self.devicePixelRatioF()
        if self._stale:
            project = self._seen()
            shown = min(self._player.frame, max(0, self._project.duration - 1))
            if self.free:
                view = project, self._layers, shown, {}, self.free.look()
                self._compositor.render(*view)
                w, h = self.picture_area().size().toTuple()
                self._compositor.keep((max(1, round(w * ratio)), max(1, round(h * ratio))))
            self._compositor.render(project, self._layers, shown, self._revealed)
            self._stale, self._late = False, True
            for problem in self._compositor.problems - self._told:
                self._told.add(problem)
                self.troubled.emit(problem)
        now = time.monotonic()
        if self._late and self._wanted[0] and now - self._measured > self._rest:
            self._scopes = self._scopes or Scopes(self._context)
            self._scopes.measure(self._compositor.picture, *self._wanted)
            self._late, self._measuring, self._measured = False, True, now
        screen.use()
        self._context.viewport = 0, 0, round(self.width() * ratio), round(self.height() * ratio)
        background = self.palette().base().color()
        self._context.clear(background.redF(), background.greenF(), background.blueF(), 1.0)

        def pixels(area: QRectF) -> tuple[int, int, int, int]:
            zone = area.left(), self.height() - area.bottom(), area.width(), area.height()
            return tuple(round(v * ratio) for v in zone)

        if self.free:
            self._compositor.show_kept(screen, pixels(self.picture_area()))
            self._compositor.show(screen, pixels(self.inset()))
        else:
            self._compositor.show(screen, pixels(self.picture_area()))


class Overlay(QWidget):
    """Cadre et poignées du clip sélectionné, ou de sa zone d'étalonnage, par-dessus l'aperçu."""

    changing = Signal(int, dict)  # pendant le geste
    changed = Signal(int, dict)  # à la fin
    picked = Signal(int, bool)  # clip, et s'il s'ajoute à la sélection
    opened = Signal(int)  # double-clic
    # Clip visé avec la pipette, ou None pour la reposer, et si la couleur s'ajoute aux autres
    aimed = Signal(object, QPointF, bool)
    framed = Signal(QRectF)  # rectangle tracé dans l'image, vide pour renoncer
    camera_wanted = Signal()  # double-clic sur l'image de la caméra, dans la vue libre
    erased = Signal()  # la zone réglée, au clavier

    def __init__(self, preview: Preview):
        super().__init__(preview)
        self._preview = preview
        self._selected: set[int] = set()
        self._drag: tuple[str, QPointF, Clip] | None = None
        self._fresh = False  # le clip tenu vient d'être choisi
        self._values: dict = {}
        self._guides: tuple[bool, bool] = (False, False)
        self._zone = 0  # zone réglée à la souris, plutôt que le clip
        self.aiming = False
        self._framing = False  # tracer un rectangle plutôt que prendre une couleur
        self._corner: QPointF | None = None  # où le rectangle commence
        self._box = QRectF()
        self._hand: Hand | None = None  # geste en cours dans la vue libre
        self._rolled = 0, 0.0  # caméra avancée à la molette, et sa profondeur
        self._rolling = QTimer(self, interval=300, singleShot=True)
        self._rolling.timeout.connect(
            lambda: self.changed.emit(self._rolled[0], {"z": self._rolled[1]})
        )
        self.puppet = PuppetHands(self._puppeted, self._puppet_place)
        self.puppet.chosen.connect(self.update)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)

    def select(self, clip_ids: set[int]) -> None:
        self._selected = set(clip_ids)
        self.update()

    def show_zone(self, number: int) -> None:
        """La souris règle cette zone des clips choisis, ou les clips eux-mêmes si c'est 0."""
        self._zone, self._drag = number, None
        self.update()

    def aim(self, on: bool, frame: bool = False) -> None:
        """Le prochain clic choisit une couleur dans un des clips choisis. Avec `frame`, le prochain
        geste entoure un élément."""
        self.aiming, self._framing = on, on and frame
        self._corner, self._box = None, QRectF()
        self.setCursor(Qt.CursorShape.CrossCursor if on else Qt.CursorShape.ArrowCursor)
        self.update()

    def show_puppet(self, mode: str) -> None:
        """La souris pose ou tire les points d'une marionnette. Voir `PuppetHands`."""
        self._drag = None
        self.puppet.show(mode)
        chosen = next(iter(self._selected), 0)
        self._preview.lay(chosen if mode in ("place", "cut") else 0)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.update()

    def _puppeted(self) -> Clip | None:
        clips = self._clips() if len(self._selected) == 1 else []
        return clips[0] if clips else None

    def _puppet_place(self, clip: Clip) -> tuple:
        look = clip.look_at(self._preview.frame)
        return self._pose(look), self._half(clip), (look.flip_h, look.flip_v)

    def _clips(self) -> list[Clip]:
        """Images choisies et visibles à cet instant."""
        pictures = (c for c in self._active() if c.rig in ("", "slot"))
        return [c for c in pictures if self._corners(c)]

    def _active(self) -> list[Clip]:
        project, frame = self._preview.project, self._preview.frame
        shown = {t.id for t in project.tracks_of(VIDEO) if t.enabled}
        return [
            c
            for c in project.clips
            if c.id in self._selected and c.track_id in shown and c.start <= frame < c.end
        ]

    def _rig(self, kind: str) -> Clip | None:
        """La caméra en service ou une lumière, si elle est seule choisie."""
        clips = self._active()
        if len(self._selected) != 1 or not clips or clips[0].rig != kind or self._preview.free:
            return None
        used = kind != "camera" or self._preview.project.rigs_at(self._preview.frame)[0] == clips[0]
        return clips[0] if used else None

    def _half(self, clip: Clip) -> tuple[float, float]:
        """Demi-taille du clip, en pixels du projet."""
        project = self._preview.project
        media = project.source(clip)
        size, natural = (media.width or 16, media.height or 9), 0.0
        if clip.title:
            size, natural = title_size(clip.title, project.height), 1.0
        elif clip.rig:
            size = project.width, project.height
        look = clip.look_at(self._preview.frame)
        return place(size, look, project.width, project.height, natural).half_size

    def _pose(self, look: Look) -> QTransform:
        """Du centre d'un clip, en pixels du projet, à l'écran."""
        project, area = self._preview.project, self._preview.picture_area()
        camera = self._preview.eye()
        found = space.plane(look, (project.width, project.height), camera)
        scale = area.width() / project.width
        screen = QTransform(scale, 0, 0, scale, area.left(), area.top())
        return QTransform(*map(float, found.T.ravel())) * screen

    def _floor(self, look: Look) -> QTransform:
        """De l'espace à l'écran, sur le plan parallèle au cadre qui passe par ce clip."""
        return self._pose(replace(look, x=0.0, y=0.0, turn_x=0.0, turn_y=0.0, rotation=0.0))

    def _center(self, clip: Clip) -> QPointF:
        return self._pose(clip.look_at(self._preview.frame)).map(QPointF(0, 0))

    def _corners(self, clip: Clip) -> list[QPointF]:
        """Coins à l'écran, ou rien si le clip passe derrière la caméra."""
        w, h = self._half(clip)
        look = clip.look_at(self._preview.frame)
        volume = self._volume(clip)
        if volume and (volume.natural == 0 or look.turn_x or look.turn_y):
            return self._around(volume, look, 2 * w / volume.size[0])
        left, right = 2 * look.crop_left - 1, 1 - 2 * look.crop_right
        top, bottom = 2 * look.crop_top - 1, 1 - 2 * look.crop_bottom
        pose = self._pose(look)
        spots = [
            (x * w, y * h) for x, y in ((left, top), (right, top), (right, bottom), (left, bottom))
        ]
        if min(pose.m13() * x + pose.m23() * y + pose.m33() for x, y in spots) <= space.NEAR:
            return []
        return [pose.map(QPointF(*spot)) for spot in spots]

    def _volume(self, clip: Clip) -> Volume | None:
        """L'objet 3D ou le titre en relief que montre ce clip."""
        found = next((p for i, p in self._preview.layers if i == clip.id), None)
        return found if isinstance(found, Volume) else None

    def _around(self, volume: Volume, look: Look, zoom: float) -> list[QPointF]:
        """Coins du rectangle qui entoure un volume : tourné de côté, il garde une surface."""
        project, area = self._preview.project, self._preview.picture_area()
        size = project.width, project.height
        camera = self._preview.eye() if look.space else None
        reach = np.array(volume.reach) * zoom
        turn = space.turned(look) @ space.spun(look.rotation)
        spots = np.array([turn @ (reach * way) for way in product((-1, 1), repeat=3)])
        spots = np.column_stack([spots + space.where(look, size), np.ones(8)])
        seen = spots @ space.view(size, camera).T
        if seen[:, 3].min() <= space.NEAR:
            return []
        at = (seen[:, :2] / seen[:, 3:] + 1) / 2 * (area.width(), area.height())
        low, high = at.min(axis=0), at.max(axis=0)
        box = QRectF(QPointF(*low), QPointF(*high)).translated(area.left(), area.top())
        return [box.topLeft(), box.topRight(), box.bottomRight(), box.bottomLeft()]

    def _knob(self, clip: Clip) -> QPointF:
        corners = self._corners(clip)
        middle = (corners[0] + corners[1]) / 2
        away = middle - (corners[2] + corners[3]) / 2
        length = math.hypot(away.x(), away.y()) or 1.0
        return middle + away * (24 / length)

    def _part(self, clip: Clip, position: QPointF) -> str:
        if (self._knob(clip) - position).manhattanLength() < _REACH:
            return "rotate"
        corners = self._corners(clip)
        if any((c - position).manhattanLength() < _REACH for c in corners):
            return "scale"
        inside = QPolygonF(corners).containsPoint(position, Qt.FillRule.WindingFill)
        return "move" if inside else ""

    def _shape(self, clip: Clip) -> ZoneShape | None:
        """Forme de la zone réglée, si ce clip l'a et si elle en a une."""
        look = clip.look_at(self._preview.frame)
        zone = look.find_part(self._zone)
        if zone is None or zone.shape == "all" or getattr(zone, "kind", "mask") != "mask":
            return None
        if self._volume(clip):  # ses zones se posent sur l'image où il est dessiné
            project = self._preview.project
            half = project.width / 2, project.height / 2
            return ZoneShape(zone, self._pose(Look()), half, (False, False))
        return ZoneShape(zone, self._pose(look), self._half(clip), (look.flip_h, look.flip_v))

    def _zone_part(self, clip: Clip, position: QPointF) -> str:
        shape = self._shape(clip)
        return shape.part_at(position) if shape else ""

    def _target(self, position: QPointF) -> tuple[Clip | None, str]:
        """Clip choisi visé, et par où. Les poignées passent avant l'intérieur."""
        find = self._zone_part if self._zone else self._part
        parts = [(clip, find(clip, position)) for clip in self._clips()]
        held = [p for p in parts if p[1]]
        return min(held, key=lambda p: p[1] == "move", default=(None, ""))

    def touches(self, clip: Clip, position: QPointF) -> bool:
        inside = Qt.FillRule.WindingFill
        return QPolygonF(self._corners(clip)).containsPoint(position, inside)

    def _topmost(self, position: QPointF) -> int | None:
        """Ce qui se voit à cet endroit : le calque le plus haut, et dans l'espace le plus proche,
        sans compter là où il est transparent."""
        project, solid = self._preview.project, []
        for clip_id, picture in reversed(self._preview.layers):
            clip = project.find_clip(clip_id)
            if clip is None or not self.touches(clip, position):
                continue
            look = clip.look_at(self._preview.frame)
            if look.flat:
                if solid:
                    break
                return clip_id
            pose = self._pose(look)
            spot = pose.inverted()[0].map(position)
            half = self._half(clip)
            place = [(v / h + 1) / 2 for v, h in zip(spot.toTuple(), half, strict=True)]
            flips = look.flip_h, look.flip_v
            place = [1 - v if on else v for v, on in zip(place, flips, strict=True)]
            if not (isinstance(picture, Picture) and picture.clear_at(*place)):
                away = pose.m13() * spot.x() + pose.m23() * spot.y() + pose.m33()
                solid.append((away, clip_id))
        return min(solid)[1] if solid else None

    def view_changed(self) -> None:
        self._drag, self._values, self._hand = None, {}, None
        self.update()

    def _aim_at(self, event) -> None:
        clips, position = [], event.position()
        if event.button() == Qt.MouseButton.LeftButton:
            clips = [c for c in self._clips() if self._part(c, position)]
        self.aim(False)
        # Le premier plan passe devant ce qu'il recouvre.
        order = [clip_id for clip_id, _picture in self._preview.layers]
        clips.sort(key=lambda c: order.index(c.id) if c.id in order else -1)
        more = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        self.aimed.emit(clips[-1] if clips else None, position, more)

    # Suppr agit sur ce qui a été touché en dernier : une zone ici, un clip sur la timeline.

    def _erases(self, event) -> bool:
        held = self._zone or (self.puppet.mode == "place" and self.puppet.pins)
        return bool(held) and event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace)

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.ShortcutOverride and self._erases(event):
            event.accept()  # avant le raccourci de la fenêtre
            return True
        return super().event(event)

    def keyPressEvent(self, event) -> None:
        if self._erases(event):
            self.erased.emit()
        else:
            super().keyPressEvent(event)

    def mousePressEvent(self, event) -> None:
        if self._framing:
            if event.button() == Qt.MouseButton.LeftButton:
                self._corner = event.position()
            else:
                self._frame_done(QRectF())
            return
        if self.aiming:
            self._aim_at(event)
            return
        if self.puppet.mode and not self._preview.free:
            self.puppet.press(event, self._preview.frame)
            self.update()
            return
        if self._preview.free and not self._holds_handle(event):
            self._hand = Hand(self._preview, event, self._held(event.position()))
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        position = event.position()
        self._fresh = False
        if self._hold_rig(event):
            return
        clip, part = self._target(position)
        if self._zone:
            top = None if part else self._topmost(position)
            if top is not None and top not in self._selected:
                self.picked.emit(top, bool(event.modifiers() & _MORE))
        elif part in ("", "move"):
            top = self._topmost(position)
            if top is not None:
                if top not in self._selected:
                    self._fresh = True
                    self.picked.emit(top, bool(event.modifiers() & _MORE))
                clip, part = next((c for c in self._clips() if c.id == top), None), "move"
        if clip and part == "move" and not self._zone and event.modifiers() & _ALT:
            part = "orbit"
        if clip and part:
            self._drag, self._values = (part, position, clip), {}

    # Vue libre : tirer un élément choisi le déplace, tirer ailleurs tourne autour de la scène.

    def _holds_handle(self, event) -> bool:
        if event.button() != Qt.MouseButton.LeftButton:
            return False
        return bool(self._zone) or self._target(event.position())[1] in ("rotate", "scale")

    def _seen_at(self, position: QPointF) -> int | None:
        """L'élément de la scène à cet endroit, caméra, lumières et sons compris."""
        rig = self._preview.free.rig_at(self._preview, position)
        return self._topmost(position) if rig is None else rig

    def _held(self, position: QPointF) -> Clip | None:
        project, frame = self._preview.project, self._preview.frame
        found = self._seen_at(position)
        if found not in self._selected:
            clip, part = self._target(position)
            found = clip.id if part == "move" and len(self._selected) == 1 else None
        clip = project.find_clip(found) if found else None
        if clip is None:
            return None
        held = clip.rig or clip.look.placed or not clip.look_at(frame).flat
        return clip if held else None

    def _hold_rig(self, event) -> bool:
        """Prend la caméra choisie, où que soit la souris, ou la lumière choisie si elle est
        dessous."""
        position = event.position()
        if camera := self._rig("camera"):
            pans = event.modifiers() & (Qt.KeyboardModifier.ShiftModifier | _ALT)
            self._drag, self._values = ("pan" if pans else "around", position, camera), {}
        elif light := self._rig("light"):
            if (self._center(light) - position).manhattanLength() > 2 * _REACH:
                return False
            self._drag, self._values = ("move", position, light), {}
        else:
            return False
        return True

    def wheelEvent(self, event) -> None:
        """La molette avance la caméra choisie, ou la vue libre."""
        if self._preview.free:
            self._preview.free.zoom(event.angleDelta().y() / 120)
            self._preview.refresh()
            return
        camera = self._rig("camera")
        if camera is None:
            event.ignore()
            return
        if not self._rolling.isActive():
            self._rolled = camera.id, camera.look_at(self._preview.frame).z
        low, high = limits("z")
        z = min(high, max(low, round(self._rolled[1] + event.angleDelta().y() / 1200, 5)))
        self._rolled = camera.id, z
        self.changing.emit(camera.id, {"z": z})
        self._rolling.start()  # un seul geste dans l'historique

    def mouseDoubleClickEvent(self, event) -> None:
        if self._preview.free:
            if self._preview.inset().contains(event.position()):
                self.camera_wanted.emit()
            elif (found := self._seen_at(event.position())) is not None:
                self.opened.emit(found)
            return
        top = self._topmost(event.position())
        if top is not None and not self._zone and not self.puppet.mode:
            self.opened.emit(top)

    def mouseMoveEvent(self, event) -> None:
        position = event.position()
        if self._corner is not None:
            area = self._preview.picture_area()
            self._box = QRectF(self._corner, position).normalized().intersected(area)
            self.update()
        if self.aiming:
            return
        if self.puppet.mode and not self._preview.free:
            self.puppet.move(event, self._preview.frame)
            over = self.puppet.at(position, self._preview.frame)
            shape = Qt.CursorShape
            self.setCursor(shape.PointingHandCursor if over else shape.CrossCursor)
            self.update()
            return
        if self._hand:
            self._hand.move(event)
            if self._hand.values:
                self.changing.emit(self._hand.clip.id, self._hand.values)
            return
        if self._preview.free and self._drag is None:
            part = self._target(position)[1] if not self._zone else ""
            shape = {"rotate": Qt.CursorShape.CrossCursor, "scale": Qt.CursorShape.SizeFDiagCursor}
            held = Qt.CursorShape.SizeAllCursor if self._held(position) else None
            self.setCursor(shape.get(part, held or Qt.CursorShape.OpenHandCursor))
            return
        if self._drag is None:
            shapes = {
                "": Qt.CursorShape.ArrowCursor,
                "rotate": Qt.CursorShape.CrossCursor,
                "turn": Qt.CursorShape.CrossCursor,
                "scale": Qt.CursorShape.SizeFDiagCursor,
                "move": Qt.CursorShape.SizeAllCursor,
            }
            part = "move" if self._rig("camera") else self._target(position)[1]
            if light := self._rig("light"):
                near = (self._center(light) - position).manhattanLength() < 2 * _REACH
                part = "move" if near else part
            self.setCursor(shapes.get(part, Qt.CursorShape.PointingHandCursor))
            return
        part, origin, clip = self._drag
        if not self._values and (position - origin).manhattanLength() < 3:
            return
        free = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        area, look = self._preview.picture_area(), clip.look_at(self._preview.frame)
        center = self._center(clip)
        before, after = origin - center, position - center
        if self._zone:
            both = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            found = self._shape(clip).dragged(part, origin, position, free, both)
            values = {in_zone(self._zone, name): value for name, value in found.items()}
        elif part in ("around", "orbit"):  # la scène suit la souris
            sense = -1 if part == "around" else 1
            across, down = (position - origin).toTuple()
            values = {"turn_y": look.turn_y + sense * _TURN * across,
                      "turn_x": look.turn_x - sense * _TURN * down}  # fmt: skip
        elif part == "pan":
            x = look.x - (position.x() - origin.x()) / area.width()
            y = look.y - (position.y() - origin.y()) / area.height()
            values = {"x": x, "y": y}
        elif part == "move":
            project = self._preview.project
            back = self._floor(look).inverted()[0]
            step = back.map(position) - back.map(origin)
            x, y = look.x + step.x() / project.width, look.y + step.y() / project.height
            free = free or bool(clip.rig)
            near_x = not free and abs(x) * area.width() < _SNAP
            near_y = not free and abs(y) * area.height() < _SNAP
            self._guides = near_x, near_y
            values = {"x": 0.0 if near_x else x, "y": 0.0 if near_y else y}
        elif part == "scale":
            ratio = math.hypot(after.x(), after.y()) / max(1.0, math.hypot(before.x(), before.y()))
            values = {"scale": look.scale * ratio}
        else:
            spot = self._pose(replace(look, rotation=0.0)).inverted()[0].map(position)
            angle = math.degrees(math.atan2(spot.y(), spot.x()) + math.pi / 2)
            if not free:  # s'arrête aux angles ronds
                nearest = round(angle / 45) * 45
                angle = nearest if abs(angle - nearest) < 4 else angle
            values = {"rotation": (angle + 180) % 360 - 180}
        self._values = {}
        for name, value in values.items():
            low, high = limits(name)
            self._values[name] = min(high, max(low, round(value, 5)))
        self.changing.emit(clip.id, self._values)
        self.update()

    def _paint_light(self, painter: QPainter, light: Clip) -> None:
        center, color = self._center(light), light.look.light_color
        painter.setPen(QPen(QColor(0, 0, 0, 140), 3))
        painter.setBrush(QColor(color))
        painter.drawEllipse(center, 9, 9)
        for pen in (QPen(QColor(0, 0, 0, 140), 4), QPen(QColor("#ffffff"), 2)):
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(center, 9, 9)
            for index in range(8):
                way = QPointF(math.cos(index * math.pi / 4), math.sin(index * math.pi / 4))
                painter.drawLine(center + way * 13, center + way * 18)

    def _frame_done(self, box: QRectF) -> None:
        self.aim(False)
        self.framed.emit(box)

    def mouseReleaseEvent(self, event) -> None:
        if self._corner is not None and event.button() == Qt.MouseButton.LeftButton:
            box = self._box
            if max(box.width(), box.height()) < _REACH:  # un simple clic prend ce qui l'entoure
                side = _AROUND * self._preview.picture_area().height()
                box = QRectF(0, 0, side, side)
                box.moveCenter(self._corner)
            self._frame_done(box.intersected(self._preview.picture_area()))
            return
        if self.puppet.mode and not self._preview.free:
            self.puppet.release(event, self._preview.frame)
            self.update()
            return
        if self._hand:
            hand, self._hand = self._hand, None
            if hand.values:
                self.changed.emit(hand.clip.id, hand.values)
            elif not hand.moved and event.button() == Qt.MouseButton.LeftButton:
                found = self._seen_at(event.position())
                if found is not None:
                    self.picked.emit(found, bool(event.modifiers() & _MORE))
            return
        if event.button() != Qt.MouseButton.LeftButton or self._drag is None:
            return
        (part, _origin, clip), values = self._drag, self._values
        self._drag, self._values, self._guides = None, {}, (False, False)
        more = bool(event.modifiers() & _MORE)
        if values:
            self.changed.emit(clip.id, values)
        elif clip.rig:  # un simple clic choisit ce qui est dessous
            top = self._topmost(event.position())
            if top is not None:
                self.picked.emit(top, more)
        elif self._zone:
            pass  # un simple clic sur une zone ne change pas la sélection
        elif part == "move" and not self._fresh and (more or len(self._selected) > 1):
            self.picked.emit(clip.id, more)  # un simple clic ne garde que lui, ou le retire
        self.update()

    def paintEvent(self, event) -> None:
        if not self._box.isEmpty():
            painter = QPainter(self)
            for pen in (QPen(QColor(0, 0, 0, 140), 3), QPen(QColor("#ffffff"), 1.5)):
                painter.setPen(pen)
                painter.drawRect(self._box)
        if self._preview.free:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            paint_space(painter, self._preview, self._selected, self._corners)
            painter.end()
        clips, light = self._clips(), self._rig("light")
        if not (clips or light) or self._preview._playing or self.aiming:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if light:
            self._paint_light(painter, light)
            return
        if self.puppet.mode and not self._preview.free:
            self.puppet.paint(painter, self._preview.frame)
            return
        area = self._preview.picture_area()
        light, dark = QColor("#ffffff"), QColor(0, 0, 0, 140)
        painter.setPen(QPen(light, 1, Qt.PenStyle.DashLine))
        if self._guides[0]:
            x = area.center().x()
            painter.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom()))
        if self._guides[1]:
            y = area.center().y()
            painter.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
        if self._zone:
            for clip in clips:
                if shape := self._shape(clip):
                    shape.paint(painter, self._corners(clip))
            return
        for clip in clips:
            corners, knob = self._corners(clip), self._knob(clip)
            for pen in (QPen(dark, 3), QPen(light, 1.5)):  # lisible sur fond clair comme sombre
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPolygon(QPolygonF(corners))
                painter.drawLine((corners[0] + corners[1]) / 2, knob)
            painter.setPen(QPen(dark, 1))
            painter.setBrush(light)
            for point in (*corners, knob):
                painter.drawEllipse(point, _HANDLE, _HANDLE)
