"""Fenêtres qui partent d'un son : caler le montage sur son rythme, et le faire bouger avec lui."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable

import av
import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QSettings, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPolygonF
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ..core.commands import Engine
from ..core.effects import EFFECTS
from ..core.model import AUDIO, PIN_PART, VIDEO, Clip, ProjectError, in_zone, part_of
from ..media import reaction, rhythm
from . import theme
from .rows import LABEL, Field, Row
from .widgets import Choice, number

_MOST = 3000  # au-delà, ce n'est plus un rythme mais un réglage oublié


class Ear(QObject):
    """Analyse les sons dans un thread, un à la fois, et garde ce qui est entendu."""

    ready = Signal(str)

    def __init__(self):
        super().__init__()
        self._known: dict[str, rhythm.Hearing | None] = {}
        self._asked: list[str] = []
        self._condition = threading.Condition()
        self._closing = False
        self._thread: threading.Thread | None = None

    def hearing(self, path: str) -> rhythm.Hearing | None:
        """Ce qu'on entend dans ce fichier. S'il faut attendre, `ready` préviendra."""
        with self._condition:
            if path in self._known or path in self._asked:
                return self._known.get(path)
            self._asked.append(path)
            self._condition.notify()
            if self._thread is None:
                self._thread = threading.Thread(target=self._work, daemon=True)
                self._thread.start()
        return None

    def failed(self, path: str) -> bool:
        return path in self._known and self._known[path] is None

    def close(self) -> None:
        with self._condition:
            self._closing = True
            self._condition.notify()
        if self._thread:
            self._thread.join(5)

    def _work(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closing or self._asked)
                if self._closing:
                    return
                path = self._asked[0]
            try:
                found = rhythm.hear(path, lambda: self._closing)
            except (av.error.FFmpegError, OSError, IndexError):
                found = None
            with self._condition:
                self._known[path] = found
                self._asked.remove(path)
            self.ready.emit(path)


class _SoundWindow(QDialog):
    """Ce que les deux fenêtres ont en commun : un son choisi parmi ceux de la timeline."""

    def __init__(self, parent, title: str, engine: Engine, ear: Ear, chosen: Callable):
        """`chosen` donne les clips sélectionnés."""
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(400)
        self._engine, self._ear, self._chosen = engine, ear, chosen
        self.source = Choice()
        self.source.activated.connect(lambda _index: self.refresh())
        self.status = QLabel(wordWrap=True)
        self.column = QVBoxLayout(self)
        self.column.setContentsMargins(18, 18, 18, 14)
        self.column.setSpacing(8)
        self.line("Son", self.source)
        self._later = QTimer(self, singleShot=True, interval=60)
        self._later.timeout.connect(self.refresh)
        ear.ready.connect(lambda _path: self._soon(), Qt.ConnectionType.QueuedConnection)
        engine.subscribe(lambda _project: self._soon())

    def line(self, label: str, *widgets: QWidget) -> list[QWidget]:
        row = QHBoxLayout()
        name = QLabel(label, objectName="quiet")
        name.setMinimumWidth(LABEL)
        row.addWidget(name)
        for index, widget in enumerate(widgets):
            row.addWidget(widget, 0 if index else 1)
        self.column.addLayout(row)
        return [name, *widgets]

    def finish(self, *buttons: QPushButton) -> None:
        self.column.addSpacing(4)
        self.column.addWidget(self.status)
        self.column.addStretch()
        close = QPushButton("Fermer", clicked=self.reject)
        row = QHBoxLayout()
        row.addWidget(close)
        row.addStretch()
        for button in buttons:
            row.addWidget(button)
        for button in (close, *buttons):
            button.setAutoDefault(False)
        self.column.addLayout(row)

    def _soon(self) -> None:
        if self.isVisible():
            self._later.start()

    def selection_changed(self) -> None:
        self._soon()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._list_sounds(prefer=True)
        self.refresh()

    def _list_sounds(self, prefer: bool = False) -> None:
        """Clips qui ont un son. À l'ouverture, celui de la sélection passe devant."""
        project = self._engine.project
        sounds = [
            c for c in project.clips
            if project.get_track(c.track_id).kind == AUDIO and project.source(c).path
        ]  # fmt: skip
        names = [(f"{project.source(c).name}", c.id) for c in sounds]
        if names != [(self.source.itemText(i), self.source.itemData(i))
                     for i in range(self.source.count())]:  # fmt: skip
            kept = self.source.currentData()
            with QSignalBlocker(self.source):
                self.source.clear()
                for name, clip_id in names:
                    self.source.addItem(name, clip_id)
                self.source.setCurrentIndex(max(0, self.source.findData(kept)))
        if prefer and sounds:
            picked = {c.id for c in self._chosen()}
            # À défaut, une musique : un son sans image, le plus long.
            best = max(sounds, key=lambda c: (c.id in picked and not c.link, not c.link, c.length))
            self.source.setCurrentIndex(self.source.findData(best.id))
        self.source.setEnabled(bool(sounds))

    def sound(self) -> tuple[Clip, rhythm.Hearing] | None:
        """Le clip choisi et ce qu'on y entend. Sinon, dit pourquoi dans l'état."""
        self._list_sounds()
        if not self.source.count():
            self.status.setText("Aucun son sur la timeline")
            return None
        clip = self._engine.project.get_clip(self.source.currentData())
        path = self._engine.project.source(clip).path
        heard = self._ear.hearing(path)
        if heard is None:
            lost = self._ear.failed(path)
            self.status.setText(
                f"Illisible : {os.path.basename(path)}" if lost else "Analyse du son…"
            )
        return (clip, heard) if heard else None

    def pictures(self) -> list[Clip]:
        """Plans choisis, ou à défaut ceux de la piste principale."""
        project = self._engine.project
        found = [
            c for c in self._chosen()
            if project.get_track(c.track_id).kind == VIDEO and c.rig in ("", "slot")
        ]  # fmt: skip
        return found or list(project.on_track(project.main_track.id))

    def attempt(self, action: Callable, done: str) -> None:
        try:
            action()
        except ProjectError as error:
            done = str(error)
        self._later.stop()
        self.refresh()
        self.status.setText(done)

    def refresh(self) -> None:
        raise NotImplementedError


class RhythmWindow(_SoundWindow):
    """Montre les temps d'une musique, puis y pose des repères, des coupes ou des à-coups."""

    marked = Signal(list)  # instants trouvés, en images

    def __init__(self, parent, engine: Engine, ear: Ear, chosen: Callable):
        super().__init__(parent, "Caler sur le rythme", engine, ear, chosen)
        self.kind = Choice()
        self.kind.addItem("Les temps de la musique", "beats")
        self.kind.addItem("Les sons qui claquent", "hits")
        self.kind.setItemData(1, "Coups, tirs, impacts", Qt.ItemDataRole.ToolTipRole)
        self.line("Repérer", self.kind)
        self.every = Choice()
        for label, step in (
            ("Deux par temps", 0.5), ("Tous", 1), ("Un sur 2", 2), ("Un sur 4", 4),
            ("Un sur 8", 8), ("Un sur 16", 16),
        ):  # fmt: skip
            self.every.addItem(label, step)
        self.every.setCurrentIndex(1)
        self.shift = QPushButton("Décaler d'un temps", clicked=self._shift)
        self.shift.setAutoDefault(False)
        self.shift.setToolTip("Si le premier temps de la mesure n'est pas le bon")
        self._shifted = 0
        self._beats = self.line("Garder", self.every, self.shift)
        self.sensitivity = Row(Field("sensitivity", "Sensibilité"), (0.0, 1.0), 0.6)
        self.sensitivity.show_value(0.6)
        self._sensitivity = 0.6
        for signal in (self.sensitivity.changing, self.sensitivity.changed):
            signal.connect(self._sense)
        self.column.addWidget(self.sensitivity)
        self.kind.activated.connect(lambda _index: self.refresh())
        self.every.activated.connect(lambda _index: self._keep())
        self.marks = QPushButton("Poser des repères", clicked=self._mark)
        self.cuts = QPushButton("Couper les plans", clicked=self._cut)
        self.cuts.setToolTip("Coupe les plans choisis, ou ceux de la piste principale")
        self.jolts = QPushButton("À-coups de zoom", clicked=self._jolt)
        self.jolts.setToolTip("L'image avance d'un coup à chaque instant, puis revient")
        self.clear = QPushButton("Retirer tous les repères", clicked=self._clear)
        self.clear.setToolTip("Ceux de toute la timeline, posés ici ou à la main")
        self.finish(self.clear, self.jolts, self.cuts, self.marks)
        self._posed: set[int] = set()  # les derniers repères posés ici
        self._frames: list[int] = []

    def hideEvent(self, event) -> None:
        self._later.stop()
        self.marked.emit([])
        super().hideEvent(event)

    def _keep(self) -> None:
        self._shifted = 0
        self.refresh()

    def _shift(self) -> None:
        self._shifted += 1
        self.refresh()

    def _sense(self, _name: str, value: float) -> None:
        self._sensitivity = value
        self.sensitivity.show_value(value)
        self._later.start()

    def refresh(self) -> None:
        beating = self.kind.currentData() == "beats"
        for widget in self._beats:
            widget.setVisible(beating)
        self.sensitivity.setVisible(not beating)
        self.shift.setEnabled(self.every.currentData() > 1)
        self._frames, found = [], self.sound()
        if found:
            clip, heard = found
            if beating:
                beats = rhythm.beats(heard)
                moments = rhythm.counted(heard, beats, self.every.currentData(), self._shifted)
            else:
                moments = rhythm.hits(heard, self._sensitivity)
            self._frames = reaction.placed(self._engine.project, clip, moments)
            self.status.setText(self._tell(beats if beating else None))
        self.marked.emit([(frame, frame + 1) for frame in self._frames])
        for button in (self.marks, self.cuts, self.jolts):
            button.setEnabled(0 < len(self._frames) <= _MOST)
        self.clear.setEnabled(bool(self._engine.project.shown_markers))

    def _tell(self, beats: np.ndarray | None) -> str:
        count = len(self._frames)
        if not count:
            return "Aucun rythme net dans ce son" if beats is not None else "Rien ne ressort assez"
        instants = f"{count} instant{'s' * (count > 1)}"
        if beats is not None and len(beats) > 1:
            pace = 60 / (np.diff(beats).mean())
            return f"{instants}, environ {number(round(pace))} temps par minute"
        return instants

    def _mark(self) -> None:
        """Les repères posés juste avant, avec un autre choix, laissent la place aux nouveaux."""
        frames, project = list(self._frames), self._engine.project
        there = {m.at for m in project.shown_markers if not m.name}
        old = sorted(self._posed & there)
        new = set(frames) - {m.at for m in project.shown_markers}

        def run() -> None:
            self._engine.run("add_markers", frames=frames, instead=old)
            self._posed = (self._posed & set(frames)) | new

        self.attempt(run, "Repères posés")

    def _clear(self) -> None:
        self.attempt(lambda: self._engine.run("clear_markers"), "Repères retirés")

    def _cut(self) -> None:
        ids, run = [c.id for c in self.pictures()], self._engine.run
        self.attempt(lambda: run("split_at", frames=self._frames, clip_ids=ids), "Plans coupés")

    def _jolt(self) -> None:
        fps, clips, commands = self._engine.project.fps, self.pictures(), []
        gaps = np.diff(self._frames)
        length = max(1, min(round(fps * 0.4), int(gaps.min()) - 1 if len(gaps) else 1 << 30))
        for frame in self._frames:
            ids = [c.id for c in clips if c.start <= frame < c.end]
            if ids:
                values = {"clip_ids": ids, "frame": frame, "length": length, "scale": 0.08}
                commands.append(("pulse", values))

        def run() -> None:
            if not commands:
                raise ProjectError("Aucun plan à ces instants")
            self._engine.run_many(commands, "À-coups de zoom")

        self.attempt(run, "À-coups posés")


class Trace(QWidget):
    """Force du son au fil du temps, telle qu'elle va mener le réglage."""

    def __init__(self):
        super().__init__(toolTip="Ce que le réglage va suivre, sur la durée du son")
        self.setFixedHeight(56)
        self._values = np.zeros(0)

    def show_values(self, values: np.ndarray) -> None:
        self._values = values
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        colors, area = theme.current, QRectF(self.rect())
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(colors.lane))
        painter.drawRoundedRect(area, 6, 6)
        if len(self._values) < 2:
            return
        count = max(2, self.width() - 12)
        edges = np.linspace(0, len(self._values), count + 1).astype(int)[:-1]
        tops = np.maximum.reduceat(self._values, np.minimum(edges, len(self._values) - 1))
        bottom, height = area.bottom() - 6, area.height() - 12
        points = [QPointF(6 + x, bottom - top * height) for x, top in enumerate(tops.tolist())]
        painter.setBrush(QColor(colors.quiet))
        painter.drawPolygon(
            QPolygonF([QPointF(6, bottom), *points, QPointF(6 + count - 1, bottom)])
        )


# Réglages proposés, avec le mouvement donné au départ. Un effet se règle en part de sa force.
_MOVES = {
    "scale": (Field("scale", "Taille", low=-0.5, high=1), 0.12),
    "y": (Field("y", "Position verticale", decimals=1, low=-0.5, high=0.5), -0.04),
    "x": (Field("x", "Position horizontale", decimals=1, low=-0.5, high=0.5), 0.04),
    "rotation": (Field("rotation", "Rotation", 1, "°", 1, -45, 45), 4.0),
    "opacity": (Field("opacity", "Opacité", low=-1, high=1), -0.5),
    "exposure": (Field("exposure", "Exposition", 1, " IL", 2, -3, 3), 0.8),
    "saturation": (Field("saturation", "Saturation", low=-1, high=1), 0.6),
} | {
    name: (Field(name, EFFECTS[name].label, low=0, high=1), 0.5)
    for name in ("shake", "aberration", "fringe", "glow", "glitch", "blur", "zoom_blur", "vignette")
}  # fmt: skip


_TURN = Field("turn", "Angle", 1, "°", 0, -90, 90), 15.0  # d'un os de marionnette


class ReactWindow(_SoundWindow):
    """Fait suivre à un réglage la force d'un son."""

    def __init__(self, parent, engine: Engine, ear: Ear, chosen: Callable):
        super().__init__(parent, "Animer d'après le son", engine, ear, chosen)
        self.band = Choice()
        for name, (label, _low, _high) in rhythm.BANDS.items():
            self.band.addItem(label, name)
        self.band.activated.connect(lambda _index: self.refresh())
        self.line("Écouter", self.band)
        self.trace = Trace()
        self.column.addWidget(self.trace)
        self.setting = Choice()
        for name, (field, _amount) in _MOVES.items():
            self.setting.addItem(field.label, name)
        self.setting.activated.connect(lambda _index: (self._pick(), self.refresh()))
        self.line("Animer", self.setting)
        self.amounts: dict[str, Row] = {}
        self._values = {"release": 0.25, "turn": _TURN[1]} | {
            name: amount for name, (_f, amount) in _MOVES.items()
        }
        self._pins: list[tuple[str, str]] = []  # angles des marionnettes : nom à l'écran, réglage
        for name, (field, amount) in (_MOVES | {"turn": _TURN}).items():
            named = Field(name, "Force", field.factor, field.suffix, field.decimals)
            row = self.amounts[name] = Row(named, (field.low, field.high), amount)
            row.setToolTip("Ce qui s'ajoute au réglage dans les passages les plus forts")
        self.release = Row(Field("release", "Retour", 1, " s", 2), (0.05, 2.0), 0.25)
        self.release.setToolTip("Durée pour retomber après un son fort")
        for row in (*self.amounts.values(), self.release):
            row.show_value(self._values[row.field.name])
            row.changing.connect(self._tune)
            row.changed.connect(self._tune)
            self.column.addWidget(row)
        self.go = QPushButton("Animer", objectName="strong", clicked=self.apply)
        self.finish(self.go)
        kept = QSettings().value("react/setting", "scale", str)
        self.setting.setCurrentIndex(max(0, self.setting.findData(kept)))
        self._pick()

    def hideEvent(self, event) -> None:
        self._later.stop()
        super().hideEvent(event)

    def _pick(self) -> None:
        name = self.setting.currentData()
        QSettings().setValue("react/setting", name)
        for other, row in self.amounts.items():
            row.setVisible(other == ("turn" if "." in name else name))

    def _tune(self, name: str, value: float) -> None:
        self._values[name] = value
        (self.release if name == "release" else self.amounts[name]).show_value(value)
        if name == "release":
            self._later.start()

    def _offer_pins(self, clips: list[Clip]) -> None:
        """Propose de faire tourner chaque os des marionnettes à animer."""
        pins = {
            in_zone(PIN_PART + pin.id, "turn"): f"Angle : {pin.name or f'point {pin.id}'}"
            for clip in clips
            for pin in clip.look.pins
        }
        if list(pins.items()) == self._pins:
            return
        self._pins, chosen = list(pins.items()), self.setting.currentData()
        while self.setting.count() > len(_MOVES):
            self.setting.removeItem(len(_MOVES))
        for name, label in self._pins:
            self.setting.addItem(label, name)
        self.setting.setCurrentIndex(max(0, self.setting.findData(chosen)))
        self._pick()

    def refresh(self) -> None:
        found = self.sound()
        self._offer_pins(self._around(found[0]) if found else [])
        self.go.setEnabled(found is not None)
        if not found:
            self.trace.show_values(np.zeros(0))
            return
        clip, heard = found
        self.trace.show_values(
            reaction.force(
                self._engine.project, clip, heard, self.band.currentData(), self._values["release"]
            )
        )
        count = len(self._targets(clip))
        self.status.setText(
            f"{count} plan{'s' * (count > 1)} à animer. Relancer remplace le mouvement précédent."
            if count
            else "Aucun plan au-dessus de ce son"
        )
        self.go.setEnabled(count > 0)

    def _around(self, clip: Clip) -> list[Clip]:
        return [c for c in self.pictures() if c.start < clip.end and c.end > clip.start]

    def _targets(self, clip: Clip) -> list[Clip]:
        number = part_of(self.setting.currentData())[0]
        return [c for c in self._around(clip) if not number or c.look.find_part(number)]

    def apply(self) -> None:
        found = self.sound()
        if not found:
            return
        clip, heard = found
        name, band = self.setting.currentData(), self.band.currentData()
        amount, moves = self._values["turn" if "." in name else name], []
        for target in self._targets(clip):
            rest = reaction.resting(target, name, amount)
            moves.append(reaction.reaction(
                self._engine.project, clip, heard, target, name, rest + amount, band,
                self._values["release"], rest,
            ))  # fmt: skip
        self.attempt(lambda: self._engine.run("follow", moves=moves), "Mouvement posé")
