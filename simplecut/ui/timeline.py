"""Timeline multipiste : vignettes, formes d'onde, sélection, déplacement, rognage, ancrages."""

from __future__ import annotations

import json
import math
from bisect import bisect_left
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import groupby
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QAbstractScrollArea

from ..core.commands import Engine, trim_limits
from ..core.model import AUDIO, LIMITS, SILENCE, VIDEO, Clip, Project, ProjectError
from ..core.reusable import bare
from ..media.source import PEAKS_PER_SECOND, SAMPLE_RATE
from ..media.stretch import Path as SourcePath
from . import theme
from .curves import diamond
from .effect_library import EFFECT_MIME, content
from .icons import pixmap
from .media_panel import MEDIA_MIME
from .sound_library import SOUND_MIME
from .thumbnails import Thumbnails

_KEYS = Qt.KeyboardModifier
HEADER = 64
_RULER, _GAP = 28, 4
_MAIN, _VIDEO, _SOUND = 76, 52, 46
_ROOM = 16  # place libre au-dessus et en dessous, pour déposer sur une nouvelle piste
_EDGE = 7  # largeur de la poignée de rognage, en pixels
_SNAP = 9
_BORDER = 40  # près du bord, un geste fait défiler la timeline
_AFTER = 42  # place laissée après la fin quand on voit toute la timeline
_LABEL = 17
_THIN = 6  # en dessous de cette largeur, un clip n'est plus qu'une bande unie
_LOUDEST = LIMITS["volume"][1]
_EXACT_BELOW = Fraction(2)  # en dessous de 2 s entre vignettes, on veut l'image exacte
_STEPS = [
    *(Fraction(1, n) for n in (30, 15, 10, 5, 2)),
    *map(Fraction, (1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1200, 3600)),
]
_SECONDS = [float(step) for step in _STEPS]


def timecode(frame: int, fps) -> str:
    """Temps réel écoulé, suivi du numéro d'image dans la seconde."""
    seconds = int(frame / fps)
    rest = frame - -(-seconds * fps.numerator // fps.denominator)
    return f"{seconds // 3600:02}:{seconds // 60 % 60:02}:{seconds % 60:02}:{rest:02}"


@dataclass
class _Drag:
    kind: str  # move, start, end, scrub, box, key, fade_in, fade_out, volume, marker, markers, drop
    clip: Clip | None = None
    grab: int = 0
    origin: QPointF | None = None
    alone: bool = False
    active: bool = False
    at: QPointF | None = None  # dernière position du curseur
    scroll: QPoint = field(default_factory=QPoint)  # défilement au départ du geste
    kept: set[int] = field(default_factory=set)  # sélection à laquelle un cadre s'ajoute
    media: list[int] = field(default_factory=list)  # médias venus de la liste
    files: list[dict] = field(default_factory=list)  # ou des fichiers pas encore importés
    effect: str = ""  # ou un effet enregistré


def key_frames(clip: Clip) -> set[int]:
    """Images du montage où ce clip porte une image clé."""
    places = {k.at for a in clip.animations for k in a.keys}
    return {clip.start + at for at in places if 0 <= at < clip.length}


def _offset(images: int, fps: Fraction) -> str:
    """Un écart : en images quand il est petit, sinon en secondes. Rien s'il est nul."""
    if not images:
        return ""
    if abs(images) < 2 * fps:
        return f"{images:+} image" + ("s" if abs(images) > 1 else "")
    return f"{float(images / fps):+.2f} s".replace(".", ",")


def _volume_y(level: float, body: QRectF) -> float:
    """Hauteur de la ligne de volume. Le carré laisse plus de place autour de 0 dB."""
    part = (max(SILENCE, level) - SILENCE) / (_LOUDEST - SILENCE)
    return body.bottom() - 2 - part**2 * (body.height() - 4)


def _volume_at(y: float, body: QRectF) -> float:
    part = min(1.0, max(0.0, (body.bottom() - 2 - y) / (body.height() - 4)))
    level = round(SILENCE + part**0.5 * (_LOUDEST - SILENCE), 1)
    return 0.0 if abs(level) < 0.8 else level  # se cale sur le volume d'origine


class Timeline(QAbstractScrollArea):
    sought = Signal(int)
    failed = Signal(str)
    selection_changed = Signal()
    opened = Signal(int)  # double-clic sur un clip
    menu_requested = Signal(QPoint)
    zoomed = Signal()
    key_menu_requested = Signal(QPoint)
    marker_menu_requested = Signal(QPoint, int)
    marker_opened = Signal(int)
    dressed = Signal(object)  # un effet vient d'être posé : numéros des clips d'avant

    def __init__(self, engine: Engine, thumbnails: Thumbnails):
        super().__init__(objectName="panel")
        self._engine = engine
        self._thumbnails = thumbnails
        self._scale = 4.0  # pixels par image
        self._playhead = 0
        self._heads: list[tuple[str, int]] = []  # têtes de lecture des autres, et leurs noms
        self._drag: _Drag | None = None
        self._ghost: tuple[str, dict, Project] | None = None
        self._snap_line: int | None = None
        self._box: QRectF | None = None
        self._marks: list[tuple[int, int]] = []  # passages montrés avant d'être retirés
        self._value: tuple[QPointF, str] | None = None  # réglage en cours, écrit près du curseur
        self._over = 0  # clip sous le curseur : ses poignées se montrent
        self.selection: set[int] = set()
        self.keys: set[tuple[int, int]] = set()  # images clés choisies : clip, place dans le clip
        self.markers: set[int] = set()  # repères choisis. Ni clip ni image clé ne l'est alors
        self.snapping = self.ripple = self.anchoring = True
        self.setMinimumHeight(_RULER + _MAIN + _SOUND + 60)
        self.setFrameShape(QAbstractScrollArea.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setAcceptDrops(True)
        self.viewport().setMouseTracking(True)
        self._scroller = QTimer(self, interval=30)
        self._scroller.timeout.connect(self._scroll_along)
        engine.subscribe(self._changed)
        thumbnails.ready.connect(self.viewport().update)

    # --- Coordonnées

    def _x(self, frame: float) -> float:
        return HEADER + frame * self._scale - self.horizontalScrollBar().value()

    def _frame(self, x: float) -> int:
        position = x - HEADER + self.horizontalScrollBar().value()
        return max(0, round(position / self._scale))

    def _rows(self, project: Project) -> dict[int, tuple[float, int]]:
        """Haut et hauteur de chaque piste. La piste principale ne bouge pas pendant un dépôt."""
        reference = self._engine.project
        above = len(reference.tracks_of(VIDEO)) - 1
        content = self._content_height(reference)
        spare = max(0, self.viewport().height() - content) / 2
        top = _RULER + _ROOM + spare + above * (_VIDEO + _GAP) - self.verticalScrollBar().value()
        rows, y = {}, top
        for index, track in enumerate(project.tracks_of(VIDEO)):
            if index:
                y -= _VIDEO + _GAP
            rows[track.id] = y, _VIDEO if index else _MAIN
        y = top + _MAIN + _GAP
        for track in project.tracks_of(AUDIO):
            rows[track.id] = y, _SOUND
            y += _SOUND + _GAP
        return rows

    def _content_height(self, project: Project) -> int:
        videos, sounds = len(project.tracks_of(VIDEO)), len(project.tracks_of(AUDIO))
        tracks = _MAIN + _GAP + (videos - 1) * (_VIDEO + _GAP) + sounds * (_SOUND + _GAP)
        return _RULER + 2 * _ROOM + tracks

    def _track_at(self, y: float, kind: str) -> int:
        """Piste du bon type la plus proche de `y`, ou 0 pour en créer une au-delà."""
        rows = self._rows(self._engine.project)
        tracks = [(t.id, *rows[t.id]) for t in self._engine.project.tracks_of(kind)]
        if kind == VIDEO and y < min(top for _, top, _ in tracks) - _GAP:
            return 0
        if kind == AUDIO and y > max(top + height for _, top, height in tracks) + _GAP:
            return 0
        return min(tracks, key=lambda t: abs(t[1] + t[2] / 2 - y))[0]

    def _update_range(self) -> None:
        width = self.viewport().width() - HEADER
        content = int(self._engine.project.duration * self._scale + width * 0.6)
        bar = self.horizontalScrollBar()
        bar.setRange(0, max(0, content - width))
        bar.setPageStep(width)
        bar.setSingleStep(40)
        height = self.viewport().height()
        bar = self.verticalScrollBar()
        bar.setRange(0, max(0, self._content_height(self._engine.project) - height))
        bar.setPageStep(height)
        bar.setSingleStep(20)

    @property
    def scale(self) -> float:
        return self._scale

    def set_scale(self, scale: float, x: float | None = None) -> None:
        """Zoome autour de `x`, ou de la tête de lecture."""
        x = self._x(self._playhead) if x is None else x
        if not HEADER <= x <= self.viewport().width():
            x = self.viewport().width() / 2
        bar = self.horizontalScrollBar()
        frame = (x - HEADER + bar.value()) / self._scale
        self._scale = min(60.0, max(0.002, scale))
        self._update_range()
        bar.setValue(round(HEADER + frame * self._scale - x))
        self.viewport().update()
        self.zoomed.emit()

    def zoom(self, factor: float, x: float | None = None) -> None:
        self.set_scale(self._scale * factor, x)

    def zoom_to_fit(self) -> None:
        width = self.viewport().width() - HEADER - _AFTER
        self.set_scale(width / max(1, self._engine.project.duration))
        self.horizontalScrollBar().setValue(0)

    # --- État

    def _changed(self, project: Project) -> None:
        self._cancel_drag()
        if gone := self.selection - {c.id for c in project.clips}:
            self.select(self.selection - gone)
        there = {(c.id, k.at) for c in project.clips for a in c.animations for k in a.keys}
        self.keys &= there
        self.choose_markers(self.markers & {m.at for m in project.shown_markers})
        self._update_range()
        self.viewport().update()

    def mark(self, passages: list[tuple[int, int]]) -> None:
        self._marks = passages
        self.viewport().update()

    def select(self, ids: set[int]) -> None:
        self.selection = set(ids)
        self.keys = {(clip, at) for clip, at in self.keys if clip in self.selection}
        if ids:
            self.markers = set()
        self.selection_changed.emit()
        self.viewport().update()

    def choose_markers(self, frames: set[int]) -> None:
        if frames == self.markers:
            return
        self.markers = set(frames)
        if frames:
            self.select(set())
        else:
            self.selection_changed.emit()
            self.viewport().update()

    def show_others(self, others: list[tuple[str, int]]) -> None:
        if others != self._heads:
            self._heads = others
            self.viewport().update()

    def set_playhead(self, frame: int, follow: bool) -> None:
        if frame == self._playhead:
            return
        before, self._playhead = self._x(self._playhead), frame
        if follow:
            x, width = self._x(frame), self.viewport().width()
            if not HEADER <= x <= width - 30:
                bar = self.horizontalScrollBar()
                bar.setValue(bar.value() + round(x - HEADER - width * 0.1))
                self.viewport().update()
                return
        # Pendant la lecture, seule la bande où la tête passe est redessinée.
        for x in (before, self._x(frame)):
            self.viewport().update(QRect(int(x) - 8, 0, 17, self.viewport().height()))

    # --- Aimantation

    def _snap(self, frames: list[int], ignored: set[int] = frozenset()) -> int:
        """Décalage à appliquer pour coller l'un des `frames` à un repère proche."""
        self._snap_line = None
        if not self.snapping:
            return 0
        targets = {0, self._playhead}
        for clip in self._engine.project.clips:
            if clip.id not in ignored:
                targets |= {clip.start, clip.end}
        held = self.markers if self._drag and self._drag.kind == "marker" else set()
        targets |= {m.at for m in self._engine.project.shown_markers} - held
        delta, target = min(
            ((t - f, t) for t in targets for f in frames), key=lambda pair: abs(pair[0])
        )
        if abs(delta) * self._scale > _SNAP:
            return 0
        self._snap_line = target
        return delta

    def _companions(self, ids: set[int]) -> set[int]:
        """Clips qui bougent avec ceux-ci : ils ne doivent pas les aimanter."""
        project = self._engine.project
        ids = project.with_partners(ids)
        while more := {c.id for c in project.clips if c.anchor in ids} - ids:
            ids = project.with_partners(ids | more)
        return ids

    def _others(self, clip: Clip) -> list[int]:
        """Clips choisis en plus de celui qu'on tient et de ceux qui lui sont liés."""
        return sorted(self.selection - self._engine.project.with_partners({clip.id}))

    def _alike(self, clip: Clip) -> list[int]:
        """Clips choisis du même genre que celui-ci, images ou sons."""
        project = self._engine.project
        tracks = {t.id for t in project.tracks_of(project.get_track(clip.track_id).kind)}
        chosen = self.selection | {clip.id}
        return [c.id for c in project.clips if c.id in chosen and c.track_id in tracks]

    def _count(self, ids: set[int]) -> str:
        """« 5 clips », ou rien s'il n'y en a qu'un. Une image et son son comptent pour un."""
        count = len({c.link or -c.id for c in self._engine.project.clips if c.id in ids})
        return f"{count} clips" if count > 1 else ""

    def _write(self, position: QPointF, *parts: str) -> None:
        """Écrit près du curseur ce que fait le geste en cours."""
        text = ", ".join(filter(None, parts))
        self._value = (position, text) if text else None

    # --- Souris

    def _hit(self, position: QPointF) -> tuple[Clip | None, str]:
        x, y = position.x(), position.y()
        if x < HEADER or y < _RULER:
            return None, ""
        rows = self._rows(self._engine.project)
        for clip in self._engine.project.clips:
            top, height = rows[clip.track_id]
            left, right = self._x(clip.start), self._x(clip.end)
            if left <= x < right and top <= y < top + height:
                edge = min(_EDGE, (right - left) / 4)
                if x < left + edge:
                    return clip, "start"
                return clip, "end" if x >= right - edge else "move"
        return None, ""

    def _key_at(self, clip: Clip, position: QPointF) -> int | None:
        """Image du montage où se trouve l'image clé visée."""
        top, height = self._rows(self._engine.project)[clip.track_id]
        if position.y() < top + height - 16:
            return None
        near = min(key_frames(clip), key=lambda f: abs(self._x(f) - position.x()), default=None)
        return near if near is not None and abs(self._x(near) - position.x()) <= 6 else None

    def _body(self, clip: Clip) -> QRectF:
        """Partie du clip sous son nom : pellicule ou forme d'onde."""
        top, height = self._rows(self._engine.project)[clip.track_id]
        left = self._x(clip.start)
        return QRectF(left, top + 1 + _LABEL, clip.length * self._scale, height - 2 - _LABEL)

    def _fade_spot(self, clip: Clip, name: str, body: QRectF) -> QPointF:
        """Poignée d'un fondu : au bord du clip, ou au bout du fondu."""
        length = getattr(clip.look, name) * float(self._engine.project.fps) * self._scale
        length = min(max(length, _EDGE + 6), body.width() - _EDGE - 6)
        x = body.left() + length if name == "fade_in" else body.right() - length
        return QPointF(x, body.top() + 5)

    def _handle_at(self, clip: Clip, position: QPointF) -> str | None:
        """Poignée de fondu ou ligne de volume visée."""
        body = self._body(clip)
        if body.width() < 60 or clip.rig:
            return None
        for name in ("fade_in", "fade_out"):
            if (self._fade_spot(clip, name, body) - position).manhattanLength() <= 9:
                return name
        if self._engine.project.get_track(clip.track_id).kind == AUDIO:
            frame = (position.x() - body.left()) / self._scale
            level = clip.look_at(clip.start + frame).volume
            if abs(_volume_y(level, body) - position.y()) <= 3:  # au-delà, on prend le clip
                return "volume"
        return None

    def _marker_at(self, position: QPointF) -> int | None:
        if position.x() < HEADER or position.y() >= _RULER:
            return None
        places = [m.at for m in self._engine.project.shown_markers]
        near = min(places, key=lambda at: abs(self._x(at) - position.x()), default=None)
        return near if near is not None and abs(self._x(near) - position.x()) <= 6 else None

    def _header_track(self, position: QPointF) -> int | None:
        if position.x() >= HEADER or position.y() < _RULER:
            return None
        for track_id, (top, height) in self._rows(self._engine.project).items():
            if top <= position.y() < top + height:
                return track_id
        return None

    def mousePressEvent(self, event) -> None:
        position = event.position()
        clip, part = self._hit(position)
        marker = self._marker_at(position)
        if event.button() == Qt.MouseButton.RightButton:
            place = event.globalPosition().toPoint()
            if marker is not None:
                if marker not in self.markers:
                    self.choose_markers({marker})
                self.marker_menu_requested.emit(place, marker)
                return
            if clip and part == "move" and (frame := self._key_at(clip, position)) is not None:
                if (clip.id, frame - clip.start) not in self.keys:
                    self._choose_key(clip, frame, add=False)
                self.key_menu_requested.emit(place)
                return
            if clip and clip.id not in self.selection:
                self.select(self._engine.project.with_partners({clip.id}))
            self.menu_requested.emit(event.globalPosition().toPoint())
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        track_id = self._header_track(position)
        if track_id is not None:
            enabled = self._engine.project.get_track(track_id).enabled
            self._engine.run("set_track", track_id=track_id, enabled=not enabled)
            return
        if position.x() < HEADER:
            return
        more = bool(event.modifiers() & (_KEYS.ControlModifier | _KEYS.ShiftModifier))
        if marker is not None and more:
            self.choose_markers(self.markers ^ {marker})
            return
        if marker is not None:
            if marker not in self.markers:  # déjà choisi, il garde les autres avec lui
                self.choose_markers({marker})
            self._begin("marker", position, grab=marker)
            self.sought.emit(marker)
            return
        if position.y() < _RULER and more:
            self._begin("markers", position)
            self._drag.kept = self.markers
            return
        if clip is None:
            self._begin("scrub" if position.y() < _RULER else "box", position)
            if self._drag.kind == "scrub":
                self.choose_markers(set())
                self.sought.emit(self._frame(position.x()))
            elif more:
                self._drag.kept = self.selection
            return
        frame = self._key_at(clip, position) if part == "move" else None
        if frame is not None:
            self._choose_key(clip, frame, add=more)
            self._begin("key", position, clip, frame)
            return
        alone = bool(event.modifiers() & _KEYS.AltModifier)
        handle = None if alone else self._handle_at(clip, position)
        if handle and more and handle == "volume":  # Ctrl + clic : une image clé sur la ligne
            self.select(self._engine.project.with_partners({clip.id}))
            values = {"name": "volume", "frame": self._frame(position.x())}
            self._engine.run("toggle_key", clip_ids=[clip.id], **values)
            return
        if handle and not more:
            if clip.id not in self.selection:
                self.select(self._engine.project.with_partners({clip.id}))
            self._begin(handle, position, clip)
            return
        group = {clip.id} if alone else self._engine.project.with_partners({clip.id})
        if more:
            self.select(
                self.selection - group if clip.id in self.selection else self.selection | group
            )
            return
        self.keys = set()
        if clip.id not in self.selection:  # déjà choisi, il garde les autres avec lui
            self.select(group)
        self._begin(part, position, clip, self._frame(position.x()) - clip.start, alone)

    def _begin(
        self,
        kind: str,
        position: QPointF,
        clip: Clip | None = None,
        grab: int = 0,
        alone: bool = False,
    ) -> None:
        scroll = QPoint(self.horizontalScrollBar().value(), self.verticalScrollBar().value())
        self._drag = _Drag(kind, clip, grab, position, alone, scroll=scroll)

    def _choose_key(self, clip: Clip, frame: int, add: bool) -> None:
        """Choisit une image clé. Déjà choisie, elle garde les autres, pour les glisser ensemble."""
        key = clip.id, frame - clip.start
        if clip.id not in self.selection:
            self.select(self._engine.project.with_partners({clip.id}))
        if add:
            self.keys ^= {key}
        elif key not in self.keys:
            self.keys = {key}
        self.sought.emit(frame)
        self.viewport().update()

    def mouseDoubleClickEvent(self, event) -> None:
        clip, _part = self._hit(event.position())
        if (marker := self._marker_at(event.position())) is not None:
            self._cancel_drag()
            self.marker_opened.emit(marker)
            return
        if clip and (handle := self._handle_at(clip, event.position())):
            self._cancel_drag()  # un double-clic rétablit la valeur d'origine
            self._engine.run("set_look", clip_ids=self._alike(clip), **{handle: 0.0})
            return
        if clip and event.button() == Qt.MouseButton.LeftButton:
            self._cancel_drag()
            self.opened.emit(clip.id)
        else:
            self.mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        position, drag = event.position(), self._drag
        if drag is None:
            self._hover(position)
            return
        if drag.kind != "scrub" and not drag.active:
            if (position - drag.origin).manhattanLength() < 4:
                return
        drag.active, drag.at = True, position
        self._advance(drag)

    def _advance(self, drag: _Drag) -> None:
        self._follow(drag)
        if not self._beyond(drag.at.x()):
            self._scroller.stop()
        elif not self._scroller.isActive():
            self._scroller.start()

    def _follow(self, drag: _Drag) -> None:
        position = drag.at
        if drag.kind == "scrub":
            self.sought.emit(self._frame(position.x()))
        elif drag.kind == "box":
            self._select_box(drag)
        elif drag.kind == "drop":
            self._drop(drag)
        elif drag.kind == "move":
            self._move(drag)
        elif drag.kind == "key":
            self._drag_keys(drag)
        elif drag.kind == "marker":
            at = self._frame(position.x())
            delta = max(at + self._snap([at]) - drag.grab, -min(self.markers))
            count = len(self.markers)
            self._write(
                position,
                f"{count} repères" if count > 1 else "",
                _offset(delta, self._engine.project.fps),
            )
            self._show("move_markers", frames=sorted(self.markers), delta=delta)
        elif drag.kind == "markers":
            self._box = box = QRectF(self._origin(drag), position).normalized()
            box.setTop(0)
            box.setBottom(_RULER)
            shown = self._engine.project.shown_markers
            inside = {m.at for m in shown if box.left() <= self._x(m.at) <= box.right()}
            self.choose_markers(drag.kept | inside)
            self.viewport().update()
        elif drag.kind in ("fade_in", "fade_out", "volume"):
            self._drag_handle(drag)
        else:
            self._trim(drag)

    def _beyond(self, x: float) -> float:
        """De combien le curseur dépasse sur un bord, négatif à gauche. 0 s'il est au milieu."""
        return min(0.0, x - HEADER - _BORDER) or max(0.0, x - self.viewport().width() + _BORDER)

    def _scroll_along(self) -> None:
        """Défile tant qu'un geste reste au bord, d'autant plus vite qu'il en dépasse."""
        drag, bar = self._drag, self.horizontalScrollBar()
        still = drag is None or drag.at is None or drag.kind in ("fade_in", "fade_out", "volume")
        beyond = 0.0 if still else self._beyond(drag.at.x())
        before = bar.value()
        bar.setValue(before + round(min(60.0, max(-60.0, beyond * 0.6))))
        if bar.value() == before:
            self._scroller.stop()
        else:
            self._follow(drag)

    def _origin(self, drag: _Drag) -> QPointF:
        """Départ du geste, là où il se trouve à l'écran si la timeline a défilé depuis."""
        now = QPoint(self.horizontalScrollBar().value(), self.verticalScrollBar().value())
        return drag.origin + QPointF(drag.scroll - now)

    def _move(self, drag: _Drag) -> None:
        """Glisse le clip tenu, et avec lui toute la sélection."""
        clip, project, position = drag.clip, self._engine.project, drag.at
        others = self._others(clip)
        together = {clip.id, *others}
        group = [c for c in project.clips if c.id in together]
        start = self._frame(position.x()) - drag.grab
        edges = {clip.start, clip.end, min(c.start for c in group), max(c.end for c in group)}
        start += self._snap([e + start - clip.start for e in edges], self._companions(together))
        track = self._track_at(position.y(), project.get_track(clip.track_id).kind)
        options = {"track_id": track, "anchored": self.anchoring}
        if others:
            options["others"] = others
        self._show("move_clip", clip_id=clip.id, start=max(0, start), **options)
        if self._ghost:
            moved = self._ghost[2].get_clip(clip.id).start - clip.start
            self._write(position, self._count(together), _offset(moved, project.fps))

    def _drag_keys(self, drag: _Drag) -> None:
        delta = self._frame(drag.at.x()) - self._frame(self._origin(drag).x())
        delta += self._snap([drag.grab + delta])
        for clip_id, at in self.keys:  # aucune ne sort de son clip
            length = self._engine.project.get_clip(clip_id).length
            delta = min(length - 1 - at, max(-at, delta))
        self._write(drag.at, _offset(delta, self._engine.project.fps))
        self._show("move_keys", keys=sorted(map(list, self.keys)), delta=delta)

    def _drag_handle(self, drag: _Drag) -> None:
        clip, body, fps = drag.clip, self._body(drag.clip), float(self._engine.project.fps)
        ids, command = self._alike(clip), "set_look"
        if drag.kind == "volume":
            level = _volume_at(drag.at.y(), body)
            values, at = {"volume": level}, (self._origin(drag).x() - body.left()) / self._scale
            text = "Muet" if level <= SILENCE else f"{level:+.1f} dB".replace(".", ",")
            if len(ids) > 1:  # chacun garde son écart avec les autres
                change = level - clip.look_at(clip.start + at).volume
                command, values = "adjust_look", {"volume": round(change, 1)}
                text = f"{change:+.1f} dB".replace(".", ",")
            elif animation := clip.animation("volume"):
                # La ligne suit des images clés : on règle la plus proche de l'endroit saisi.
                near = min(animation.keys, key=lambda k: abs(k.at - at)).at
                values["frame"] = clip.start + min(clip.length - 1, max(0, near))
        else:
            x = drag.at.x()
            length = x - body.left() if drag.kind == "fade_in" else body.right() - x
            seconds = min(round(length / self._scale / fps, 2), clip.length / fps, 60)
            if length <= _EDGE:
                seconds = 0.0
            values = {drag.kind: seconds}
            text = f"{seconds:.2f} s".replace(".", ",")
        self._write(drag.at, self._count(set(ids)), text)
        self._show(command, clip_ids=ids, **values)

    def leaveEvent(self, event) -> None:
        self._over = 0
        self.viewport().update()

    def _hover(self, position: QPointF) -> None:
        clip, part = self._hit(position)
        shape = Qt.CursorShape.ArrowCursor
        if part in ("start", "end"):
            shape = Qt.CursorShape.SizeHorCursor
        elif self._header_track(position) is not None:
            shape = Qt.CursorShape.PointingHandCursor
        name = self._engine.project.source(clip).name if clip else ""
        if (header := self._header_track(position)) is not None:
            name = self._engine.project.get_track(header).name
        handle = self._handle_at(clip, position) if clip else None
        if part == "move" and self._key_at(clip, position) is not None:
            shape = Qt.CursorShape.PointingHandCursor
            name = "Image clé : glisser pour la déplacer, clic droit pour son allure"
        elif handle == "volume":
            shape = Qt.CursorShape.SizeVerCursor
            name = "Volume : glisser pour le régler, Ctrl + clic pour une image clé"
        elif handle:
            shape = Qt.CursorShape.PointingHandCursor
            name = "Fondu d'entrée" if handle == "fade_in" else "Fondu de sortie"
        elif (at := self._marker_at(position)) is not None:
            shape = Qt.CursorShape.PointingHandCursor
            name = next(m.name for m in self._engine.project.shown_markers if m.at == at)
            name = name or "Repère : double-clic pour le nommer, Suppr pour le retirer"
        over = clip.id if clip else 0
        if over != self._over:
            self._over = over
            self.viewport().update()
        self.viewport().setCursor(shape)
        self.viewport().setToolTip(name)

    def _trim(self, drag: _Drag) -> None:
        clip, project, linked, x = drag.clip, self._engine.project, not drag.alone, drag.at.x()
        frame = self._frame(x) if x > HEADER else round(
            (x - HEADER + self.horizontalScrollBar().value()) / self._scale
        )  # fmt: skip
        others = self._others(clip)
        frame += self._snap([frame], self._companions({clip.id, *others}))
        on_main = any(c.track_id == project.main_track.id for c in (clip, *project.partners(clip)))
        ripple = self.ripple and linked and on_main
        low, high = trim_limits(project, clip, drag.kind, ripple, linked)
        frame = min(high, max(low, frame))
        values = {"clip_id": clip.id, "edge": drag.kind, "frame": frame, "ripple": ripple}
        if others:
            values["others"] = others
        self._show("trim_clip", linked=linked, **values)
        if self._ghost:
            length = self._ghost[2].get_clip(clip.id).length / project.fps
            duration = "" if others else f"durée {float(length):.2f} s".replace(".", ",")
            offset = _offset(frame - getattr(clip, drag.kind), project.fps)
            self._write(drag.at, self._count({clip.id, *others}), offset, duration)

    def _select_box(self, drag: _Drag) -> None:
        self._box = box = QRectF(self._origin(drag), drag.at).normalized()
        rows = self._rows(self._engine.project)
        ids = {
            c.id
            for c in self._engine.project.clips
            if box.intersects(
                QRectF(self._x(c.start), rows[c.track_id][0], c.length * self._scale,
                       rows[c.track_id][1])
            )
        }  # fmt: skip
        chosen = drag.kept | self._engine.project.with_partners(ids)
        if chosen != self.selection:
            self.select(chosen)
        self.viewport().update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._drag is None:
            return
        drag = self._drag
        if not drag.active:  # un simple clic
            if drag.kind == "marker":
                self.choose_markers({drag.grab})
            elif drag.kind == "box" and not drag.kept:
                self.choose_markers(set())
                self.select(set())
                self.sought.emit(self._frame(event.position().x()))
            elif drag.kind in ("move", "start", "end"):
                chosen = {drag.clip.id}
                self.select(chosen if drag.alone else self._engine.project.with_partners(chosen))
        self._commit()

    def _show(self, name: str, /, **args) -> None:
        """Montre le résultat exact de la commande avant de la lancer."""
        try:
            self._ghost = name, args, self._engine.preview(name, **args)
        except ProjectError:
            self._ghost = None
        self.viewport().update()

    def _commit(self) -> None:
        ghost, keys = self._ghost, self.keys
        self._cancel_drag()
        if ghost and ghost[0] == "move_keys":  # elles restent choisies à leur nouvelle place
            self.keys = keys | {(clip, at + ghost[1]["delta"]) for clip, at in keys}
        if ghost:
            try:
                self._engine.run(ghost[0], **ghost[1])
            except ProjectError as error:
                self.failed.emit(str(error))
                return
            if ghost[0] == "move_markers":
                self.choose_markers({at + ghost[1]["delta"] for at in ghost[1]["frames"]})

    def _cancel_drag(self) -> None:
        self._drag = self._ghost = self._snap_line = self._box = self._value = None
        self._scroller.stop()
        self.viewport().update()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape and self._drag:
            self._cancel_drag()
        else:
            event.ignore()

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y() or event.angleDelta().x()
        if event.modifiers() & _KEYS.ControlModifier:
            self.zoom(1.0015**delta, event.position().x())
        elif event.modifiers() & _KEYS.ShiftModifier:
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta // 2)
        else:
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta)

    def resizeEvent(self, event) -> None:
        self._update_range()

    # --- Dépôt d'un média

    def dragEnterEvent(self, event) -> None:
        if any(map(event.mimeData().hasFormat, (MEDIA_MIME, SOUND_MIME, EFFECT_MIME))):
            event.acceptProposedAction()
        else:
            event.ignore()  # la fenêtre s'occupe des fichiers

    def dragMoveEvent(self, event) -> None:
        self._drag = _Drag("drop", at=event.position())
        if event.mimeData().hasFormat(SOUND_MIME):
            self._drag.files = json.loads(bytes(event.mimeData().data(SOUND_MIME)))
        elif event.mimeData().hasFormat(EFFECT_MIME):
            self._drag.effect = bytes(event.mimeData().data(EFFECT_MIME)).decode()
        else:
            self._drag.media = json.loads(bytes(event.mimeData().data(MEDIA_MIME)))
        self._advance(self._drag)
        event.acceptProposedAction()

    def _drop_effect(self, drag: _Drag) -> None:
        """Un effet va au clip visé, ou à tous les clips choisis si celui-ci en fait partie."""
        project = self._engine.project
        try:
            found = content(drag.effect)
        except ProjectError as error:
            self.failed.emit(str(error))
            return
        videos = {t.id for t in project.tracks_of(VIDEO)}
        clip, _part = self._hit(drag.at)
        if clip and clip.track_id not in videos:  # visé par son son
            clip = next((c for c in project.partners(clip) if c.track_id in videos), None)
        ids = [clip.id] if clip else []
        if clip and clip.id in self.selection:
            chosen = (c for c in project.clips if c.id in self.selection)
            ids = [c.id for c in chosen if c.track_id in videos and not c.rig]
        start = self._frame(drag.at.x())
        start = max(0, start + self._snap([start]))
        name = Path(drag.effect).stem
        self._show("add_effect", content=found, name=name, clip_ids=ids, start=start)

    def _drop(self, drag: _Drag) -> None:
        if drag.effect:
            self._drop_effect(drag)
            return
        first = None if drag.files else self._engine.project.get_media(drag.media[0])
        start = self._frame(drag.at.x())
        start = max(0, start + self._snap([start]))
        track = self._track_at(drag.at.y(), VIDEO if first and first.has_video else AUDIO)
        options = {"start": start, "track_id": track, "anchored": self.anchoring}
        if drag.files:
            self._show("add_files", files=drag.files, **options)
            return
        self._show("add_clips", media_ids=drag.media, **options)

    def dragLeaveEvent(self, event) -> None:
        self._cancel_drag()

    def dropEvent(self, event) -> None:
        worn = self._drag is not None and bool(self._drag.effect)
        if worn and self._ghost is None:
            self.failed.emit("Déposer cet effet sur un clip vidéo, une image ou un titre")
        before = {c.id for c in self._engine.project.clips}
        self._commit()
        if worn:
            self.dressed.emit(before)
        event.acceptProposedAction()

    # --- Dessin

    def paintEvent(self, event) -> None:
        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        width, height = self.viewport().width(), self.viewport().height()
        shown = event.rect()
        colors = theme.current
        project = self._ghost[2] if self._ghost else self._engine.project
        rows = self._rows(project)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(colors.lane))
        for top, size in rows.values():
            painter.drawRoundedRect(QRectF(HEADER, top, width - HEADER, size), 5, 5)
        painter.save()
        painter.setClipRect(QRectF(HEADER, _RULER, width - HEADER, height))
        # Images montrées, comparées telles quelles : le montage peut compter des milliers de clips.
        base = HEADER - self.horizontalScrollBar().value()
        low = (max(HEADER, shown.left()) - base) / self._scale
        high = (min(width, shown.right() + 1) - base) / self._scale
        visible = [c for c in project.clips if c.start <= high and c.start + c.length >= low]
        for clip in visible:
            top, size = rows[clip.track_id]
            area = QRectF(self._x(clip.start), top, clip.length * self._scale, size)
            self._paint_clip(painter, project, clip, area)
        for clip in project.clips:
            if (mix := clip.transition) and mix.length * self._scale >= 3:
                if clip.start - mix.length <= high and clip.start + mix.length >= low:
                    self._paint_transition(painter, project, clip, rows)
        self._paint_marks(painter, height)
        self._paint_anchors(painter, project, visible, rows)
        painter.restore()
        if not project.clips:
            top, size = rows[project.main_track.id]
            painter.setPen(QColor(colors.quiet))
            message = "Glisser un média ici, ou double-cliquer dessus dans la liste"
            area = QRectF(HEADER, top, width - HEADER, size)
            painter.drawText(area, Qt.AlignmentFlag.AlignCenter, message)
        self._paint_ruler(painter, width)
        self._paint_markers(painter, project, width, height)
        self._paint_others(painter, width, height)
        self._paint_headers(painter, project, rows, height)
        if self._box:
            painter.setPen(QPen(QColor(colors.text), 1))
            fill = QColor(colors.text)
            fill.setAlpha(30)
            painter.setBrush(fill)
            painter.drawRect(self._box)
        painter.setClipRect(QRectF(HEADER - 1, 0, width - HEADER + 1, height))
        if self._snap_line is not None:
            x = self._x(self._snap_line)
            painter.setPen(QPen(QColor(colors.text), 1, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(x, _RULER), QPointF(x, height))
        if self._x(self._playhead) >= HEADER - 1:
            painter.setClipping(False)  # à 0 s, la tête dépasse un peu sur les en-têtes
            self._paint_playhead(painter, height)
        if self._value:
            painter.setClipping(False)
            self._paint_value(painter)

    def _paint_markers(self, painter: QPainter, project: Project, width: int, height: int) -> None:
        color = QColor(theme.current.text)
        chosen = self.markers
        if self._ghost and self._ghost[0] == "move_markers":
            chosen = {at + self._ghost[1]["delta"] for at in chosen}
        painter.save()
        painter.setClipRect(QRectF(HEADER - 5, 0, width, height))
        for marker in project.shown_markers:
            x = self._x(marker.at)
            if not HEADER - 1 <= x <= width + 5:
                continue
            # Choisis, les autres s'effacent un peu : on voit ce que Suppr va retirer.
            color.setAlpha(170 if marker.at in chosen else 70)
            painter.setPen(QPen(color, 1))
            painter.drawLine(QPointF(x, _RULER), QPointF(x, height))
            color.setAlpha(90 if chosen and marker.at not in chosen else 255)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            corners = [(-4, 1), (4, 1), (4, 8), (0, 12), (-4, 8)]
            painter.drawPolygon(QPolygonF([QPointF(x + a, b) for a, b in corners]))
            if marker.name:
                room = painter.fontMetrics().horizontalAdvance(marker.name) + 8
                tag = QRectF(x + 6, 0, room, 13)
                painter.setBrush(QColor(theme.current.hover))
                painter.drawRoundedRect(tag, 3, 3)
                painter.setPen(QColor(theme.current.text))
                painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, marker.name)
        painter.restore()

    def _paint_others(self, painter: QPainter, width: int, height: int) -> None:
        """Où en sont les autres, dans un montage à plusieurs."""
        color = QColor(theme.current.quiet)
        painter.save()
        painter.setClipRect(QRectF(HEADER, 0, width, height))
        for name, frame in self._heads:
            x = self._x(frame)
            painter.setPen(QPen(color, 1, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(x, _RULER), QPointF(x, height))
            tag = QRectF(x, _RULER, painter.fontMetrics().horizontalAdvance(name) + 10, 15)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawRoundedRect(tag, 3, 3)
            painter.setPen(QColor(theme.current.back))
            painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, name)
        painter.restore()

    def _paint_value(self, painter: QPainter) -> None:
        position, text = self._value
        room = painter.fontMetrics().horizontalAdvance(text) + 14
        tag = QRectF(position.x() + 12, position.y() - 26, room, 20)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(theme.current.strong))
        painter.drawRoundedRect(tag, 5, 5)
        painter.setPen(QColor(theme.current.on_strong))
        painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, text)

    def _paint_marks(self, painter: QPainter, height: int) -> None:
        veil = QColor(theme.current.back)
        veil.setAlpha(190)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(veil)
        for start, end in self._marks:
            left, right = self._x(start), self._x(end)
            painter.drawRect(QRectF(left, _RULER, max(1.0, right - left), height))

    def _paint_playhead(self, painter: QPainter, height: int) -> None:
        x, color = self._x(self._playhead), QColor(theme.current.text)
        painter.setPen(QPen(color, 1.5))
        painter.drawLine(QPointF(x, 14), QPointF(x, height))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        head = [(-6, 5), (6, 5), (6, 13), (0, 19), (-6, 13)]
        painter.drawPolygon(QPolygonF([QPointF(x + dx, dy) for dx, dy in head]))

    def _paint_ruler(self, painter: QPainter, width: int) -> None:
        painter.fillRect(QRectF(0, 0, width, _RULER), QColor(theme.current.panel))
        fps = self._engine.project.fps
        steps = [1, 2, 5, 10]
        steps += [round(fps * s) for s in (1, 2, 5, 10, 30, 60, 120, 300, 600, 1800, 3600)]
        step = next((s for s in steps if s * self._scale >= 100), steps[-1])
        painter.setPen(QColor(theme.current.quiet))
        painter.save()
        painter.setClipRect(QRectF(HEADER, 0, width - HEADER, _RULER))
        first = self._frame(HEADER) // step * step
        for frame in range(first, self._frame(width) + step, step):
            x = self._x(frame)
            for part in range(5):
                tick = x + part * step * self._scale / 5
                top = _RULER - (9 if part == 0 else 4)
                painter.drawLine(QPointF(tick, top), QPointF(tick, _RULER - 1))
            painter.drawText(QPointF(x + 5, _RULER - 11), timecode(frame, fps))
        painter.restore()

    def _paint_headers(self, painter: QPainter, project: Project, rows, height: int) -> None:
        colors = theme.current
        painter.fillRect(QRectF(0, _RULER, HEADER - 4, height), QColor(colors.panel))
        ratio = self.devicePixelRatioF()
        for kind, letter in ((VIDEO, "V"), (AUDIO, "A")):
            for index, track in enumerate(project.tracks_of(kind)):
                top, size = rows[track.id]
                if top + size < _RULER:
                    continue
                middle = top + size / 2
                on = track.id in project.playing
                painter.setPen(QColor(colors.text if on else colors.quiet))
                label = QRectF(8, middle - 10, 22, 20)
                painter.drawText(label, Qt.AlignmentFlag.AlignCenter, f"{letter}{index + 1}")
                names = ("eye", "eye-off") if kind == VIDEO else ("sound", "mute")
                name = names[0] if track.enabled else names[1]
                color = colors.quiet if track.enabled else colors.text
                painter.drawPixmap(QPointF(34, middle - 9), pixmap(name, 18, color, ratio))
        painter.fillRect(QRectF(0, 0, HEADER, _RULER), QColor(colors.panel))

    def _paint_clip(self, painter: QPainter, project: Project, clip: Clip, area: QRectF) -> None:
        colors = theme.current
        track = project.get_track(clip.track_id)
        selected = clip.id in self.selection
        fill = QColor(colors.clip if track.kind == VIDEO else colors.clip_sound)
        if area.width() < _THIN:
            gap = min(1.0, area.width() / 4)
            painter.fillRect(
                area.adjusted(0, 1, -gap, -1), QColor(colors.quiet) if selected else fill
            )
            return
        media = project.source(clip)
        area = area.adjusted(0.5, 1, -0.5, -1)
        shape = QPainterPath()
        shape.addRoundedRect(area, 5, 5)
        painter.save()
        painter.setClipPath(shape, Qt.ClipOperation.IntersectClip)
        painter.fillPath(shape, fill)
        body = area.adjusted(0, _LABEL, 0, 0)
        shown, name = bare(project, clip), media.name  # le plan se reconnaît, même sous un effet
        if shown is not clip:
            media = project.source(shown)
            name = f"{media.name}  +  {name}"
        if track.kind == VIDEO:
            self._paint_frames(painter, project, shown, media, body)
        else:
            self._paint_wave(painter, project, shown, media, body)
        self._paint_fades(painter, project, clip, area)
        self._paint_label(painter, clip, name, area)
        self._paint_handles(painter, clip, body, track.kind)
        self._paint_keys(painter, clip, area)
        if track.id not in project.playing:
            veil = QColor(colors.lane)
            veil.setAlpha(170)
            painter.fillPath(shape, veil)
        painter.restore()
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(colors.text if selected else colors.back), 2 if selected else 1))
        painter.drawPath(shape)

    def _paint_label(self, painter: QPainter, clip: Clip, name: str, area: QRectF) -> None:
        # Le nom reste lisible même quand le début du clip sort de l'écran.
        left = max(area.left(), HEADER) + 7
        colors, ratio = theme.current, self.devicePixelRatioF()
        for shown, sign in ((clip.anchor, "anchor"), (clip.link, "link")):
            if shown and area.right() - left > 40:
                painter.drawPixmap(
                    QPointF(left - 2, area.top() + 3), pixmap(sign, 12, colors.quiet, ratio)
                )
                left += 14
        room = QRectF(left, area.top() + 1, area.right() - left - 6, _LABEL)
        if room.width() > 22:
            elide = Qt.TextElideMode.ElideRight
            if clip.paced:
                inside = (p.speed for p in clip.ramp if 0 < p.at < clip.length)
                speeds = (clip.speed, *inside, clip.speed_end)
                shown = [f"{value:.0f}" for value, _same in groupby(round(v * 100) for v in speeds)]
                name = f"{' → '.join(shown)} %   {name}"
            text = painter.fontMetrics().elidedText(name, elide, int(room.width()))
            painter.setPen(QColor(colors.text))
            painter.drawText(room, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)

    def _paint_frames(self, painter, project: Project, clip: Clip, media, area: QRectF) -> None:
        """Pellicule : chaque vignette montre ce que contient le plan à cet endroit."""
        if clip.made or media.is_sequence:
            name = {"slot": "film"}.get(clip.rig, clip.rig) or (
                "title" if clip.title else "cube" if media.is_scene else "layers"
            )
            left = max(area.left(), HEADER) + 8
            symbol = pixmap(name, 18, theme.current.quiet, self.devicePixelRatioF())
            painter.drawPixmap(QPointF(left, area.center().y() - 9), symbol)
            return
        ratio = media.width / media.height if media.height else 16 / 9
        ratio = 16 / 9 if media.is_model else ratio  # voir `media.solid.sketch`
        tile = max(12.0, area.height() * ratio)
        per_second = self._scale * float(project.fps)
        seconds = tile / per_second
        step = _STEPS[min(bisect_left(_SECONDS, seconds), len(_STEPS) - 1)]
        # Une photo est la même partout : elle se répète en entier.
        span = tile if media.is_image else float(step) * per_second
        origin = area.left() - float(clip.source_in) * per_second
        low, high = max(area.left(), HEADER), min(area.right(), self.viewport().width())
        if clip.paced:
            for index in range(
                int((low - area.left()) // tile), int((high - area.left()) // tile) + 1
            ):
                x = area.left() + index * tile
                frame = clip.start + min(clip.length, Fraction(index * tile / self._scale))
                moment = clip.source_time(frame, project.fps) // step * step
                image = self._thumbnails.image(media, moment, step < _EXACT_BELOW)
                if image is not None:
                    painter.drawImage(QRectF(x, area.top(), tile, area.height()), image)
            return
        for index in range(max(0, int((low - origin) // span)), int((high - origin) // span) + 1):
            image = self._thumbnails.image(media, index * step, step < _EXACT_BELOW)
            if image is None:
                continue
            x, end = origin + index * span, origin + (index + 1) * span
            while x < end - 0.5:  # on répète la vignette jusqu'à la suivante
                width = min(tile, end - x)
                if x + width >= low and x <= high:
                    part = QRectF(0, 0, image.width() * width / tile, image.height())
                    painter.drawImage(QRectF(x, area.top(), width, area.height()), image, part)
                x += tile

    def _paint_wave(self, painter, project: Project, clip: Clip, media, area: QRectF) -> None:
        peaks = self._thumbnails.peaks(media)
        silent = clip.look.volume <= SILENCE and not clip.animation("volume")
        if peaks is None or not len(peaks) or silent:
            return
        low = int(max(area.left(), HEADER))
        high = int(min(area.right(), self.viewport().width())) + 1
        if high <= low:
            return
        places = (np.arange(low, high + 1) - area.left()) / self._scale  # en images
        samples = SAMPLE_RATE / float(project.fps)
        edges = SourcePath(clip, clip.length * samples)(places * samples) / SAMPLE_RATE
        edges = np.clip((edges * PEAKS_PER_SECOND).astype(int), 0, len(peaks) - 1)
        volume = clip.look.volume
        if animation := clip.animation("volume"):
            volume = np.array([animation.value_at(p) for p in places[:-1]])
        levels = np.maximum.reduceat(peaks, edges[:-1]) / 255 * 10 ** (volume / 20)
        middle, half = area.center().y(), area.height() / 2 - 2
        sizes = np.minimum(levels, 1.0) * half
        outline = [QPointF(x, middle - s) for x, s in zip(range(low, high), sizes, strict=True)]
        outline += [
            QPointF(x, middle + s + 0.6)
            for x, s in zip(range(high - 1, low - 1, -1), sizes[::-1], strict=True)
        ]
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(theme.current.wave))
        painter.drawPolygon(QPolygonF(outline))

    def _paint_fades(self, painter, project: Project, clip: Clip, area: QRectF) -> None:
        shade = QColor(theme.current.lane)
        shade.setAlpha(190)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(shade)
        for seconds, side, sign in (
            (clip.look.fade_in, area.left(), 1),
            (clip.look.fade_out, area.right(), -1),
        ):
            if seconds:
                reach = side + sign * seconds * float(project.fps) * self._scale
                corners = [(side, area.bottom()), (side, area.top()), (reach, area.top())]
                painter.drawPolygon(QPolygonF([QPointF(*c) for c in corners]))

    def _paint_handles(self, painter: QPainter, clip: Clip, body: QRectF, kind: str) -> None:
        """Ligne de volume, et poignées des fondus sur le clip visé ou choisi."""
        if body.width() < 60:
            return
        colors = theme.current
        if kind == AUDIO:
            painter.setPen(QPen(QColor(colors.text), 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            if animation := clip.animation("volume"):
                low = max(0.0, (HEADER - body.left()) / self._scale)
                high = min(
                    float(clip.length), (self.viewport().width() - body.left()) / self._scale
                )
                places = np.linspace(low, max(low, high), 200)
                line = [
                    QPointF(body.left() + p * self._scale, _volume_y(animation.value_at(p), body))
                    for p in places
                ]
                painter.drawPolyline(QPolygonF(line))
            else:
                y = _volume_y(clip.look.volume, body)
                painter.drawLine(QPointF(body.left(), y), QPointF(body.right(), y))
        if clip.rig or (clip.id != self._over and clip.id not in self.selection):
            return
        painter.setPen(QPen(QColor(colors.lane), 1))
        painter.setBrush(QColor(colors.text))
        for name in ("fade_in", "fade_out"):
            painter.drawEllipse(self._fade_spot(clip, name, body), 4, 4)

    def _paint_keys(self, painter: QPainter, clip: Clip, area: QRectF) -> None:
        painter.setPen(QPen(QColor(theme.current.lane), 1))
        colors, selected = theme.current, clip.id in self.selection
        # Pendant un glissement, le projet montré a déjà les images clés à leur nouvelle place.
        moving = self._ghost and self._ghost[0] == "move_keys"
        delta = self._ghost[1]["delta"] if moving else 0
        last = -math.inf
        for frame in sorted(key_frames(clip)):
            x = self._x(frame)
            chosen = (clip.id, frame - clip.start - delta) in self.keys
            # Un suivi en pose des milliers : inutile de les dessiner toutes au même endroit.
            if not -8 < x < self.viewport().width() + 8 or (x - last < 3 and not chosen):
                continue
            last, spot = x, QPointF(x, area.bottom() - 8)
            painter.setPen(QPen(QColor(colors.lane), 1))
            painter.setBrush(QColor(colors.text if selected else colors.quiet))
            painter.drawPolygon(diamond(spot, 5.5 if selected else 4))
            if chosen:
                painter.setPen(QPen(QColor(colors.text), 1.5))
                painter.setBrush(QColor(colors.lane))
                painter.drawPolygon(diamond(spot, 7))
                painter.setBrush(QColor(colors.text))
                painter.drawPolygon(diamond(spot, 3))

    def _paint_transition(self, painter: QPainter, project: Project, clip: Clip, rows) -> None:
        mix = project.mix_into(clip)
        if mix is None:
            return
        top, size = rows[clip.track_id]
        left, right = self._x(float(mix.start)), self._x(float(mix.end))
        area = QRectF(left, top + _LABEL + 3, right - left, size - _LABEL - 6)
        shade = QColor(theme.current.back)
        shade.setAlpha(150)
        painter.setBrush(shade)
        painter.setPen(QPen(QColor(theme.current.text), 1))
        painter.drawRoundedRect(area, 4, 4)
        painter.drawLine(area.bottomLeft(), area.topRight())

    def _paint_anchors(self, painter: QPainter, project: Project, visible, rows) -> None:
        """Un trait relie chaque clip sélectionné à son ancre."""
        clips = {c.id: c for c in project.clips}
        painter.setPen(QPen(QColor(theme.current.text), 1.5))
        painter.setBrush(QColor(theme.current.text))
        for clip in visible:
            leader = clips.get(clip.anchor)
            if leader is None or not (clip.id in self.selection or leader.id in self.selection):
                continue
            x = self._x(clip.start) + 1
            top, size = rows[clip.track_id]
            other, other_size = rows[leader.track_id]
            start, end = (top + size, other + 4) if top < other else (top, other + other_size - 4)
            painter.drawLine(QPointF(x, start), QPointF(x, end))
            painter.drawEllipse(QPointF(x, end), 3, 3)
