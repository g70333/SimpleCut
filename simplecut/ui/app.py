"""Fenêtre principale."""

from __future__ import annotations

import ctypes
import math
import os
import sys
import time
from bisect import bisect_left
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from fractions import Fraction
from pathlib import Path

import numpy as np
from PySide6.QtCore import (
    QBuffer,
    QLibraryInfo,
    QLocale,
    QPointF,
    QRectF,
    QSettings,
    Qt,
    QTranslator,
    QUrl,
)
from PySide6.QtGui import QAction, QActionGroup, QColor, QDesktopServices, QImage, QSurfaceFormat
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QSlider,
    QSplitter,
    QStackedWidget,
    QStatusBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..core import graph, reusable
from ..core.commands import Engine
from ..core.model import (
    AUDIO,
    COLOR_FIELDS,
    EASES,
    EFFECT_FIELDS,
    MODELS,
    NODE_EFFECTS,
    SOUND_FIELDS,
    TRANSITIONS,
    VIDEO,
    Clip,
    Look,
    Project,
    ProjectError,
    Zone,
    clip_to_dict,
    in_zone,
    is_sound,
    node_to_dict,
    part_of,
    zone_to_dict,
)
from ..core.motions import BUILT, record
from ..core.storage import glimpse, load, save
from ..media import between, effect_file, fonts, heic
from ..media.proxy import HEAVY
from ..media.source import probe
from ..motion.follow import Request, around, framed, span
from ..motion.tracker import Spot
from ..playback.player import Player
from ..render.cutout import find_screen
from ..render.grade import neutral_balance
from ..render.zone import key_around, key_with
from ..server.known import COMING
from ..speech.transcript import data_folder
from . import motion_shelf, servers, shelf, theme
from .assistant import AssistantPanel, AssistantRunner
from .converter import Converter
from .courier import Courier
from .cowork import Cowork, CoworkWindow
from .effect_dialog import EffectDialog, candidates
from .effect_library import EffectKeeper, EffectPanel, content
from .effect_section import effect_of
from .effects_page import PRESETS
from .export import ExportDialog
from .follower import Follow, FollowRunner
from .font_picker import recent, remember
from .free_view import FreeView
from .home import VERTICAL, Home, at_start
from .icons import IconButton, icon
from .inspector import FIELDS, Inspector
from .isolator import BetweenRunner, IsolateRunner
from .made_box import SoundMaker
from .media_panel import MediaPanel
from .meter import Meter
from .mixer import Mixer
from .node_editor import NodeEditor
from .node_page import animated_together
from .poser import PoseRunner
from .preferences import read_table, write_table
from .preview import Preview
from .proxies import Proxies
from .queue import JobQueue, QueueWindow
from .recorder import RecordWindow
from .recovery import Recovery
from .rhythm_window import Ear, ReactWindow, RhythmWindow
from .scene_panel import ScenePanel, view_switch
from .scopes import ScopePanel
from .script_window import ScriptRunner, ScriptWindow
from .servers import Lending, ServersWindow
from .settings_window import OUTPUT, SettingsWindow
from .shortcuts import Shortcuts
from .sound_library import SoundPanel, described
from .spectrum import SpectrumFeed
from .speech_window import SilenceWindow, SpeechRunner, SubtitleWindow
from .text_panel import TextPanel
from .thumbnails import Thumbnails
from .timeline import Timeline, key_frames, timecode
from .updates import Updates, UpdateWindow
from .widgets import Segments, number
from .zone_page import PLACE, ZONES

_PROJECT_FILTER = "Projet SimpleCut (*.scut)"
_UNGRADED = {name: getattr(Look(), name) for name in (*COLOR_FIELDS, "zones")}
_UNGRADED_ZONE = {name: getattr(Zone(), name) for name in COLOR_FIELDS}
_AIMS = {
    "balance": "ce qui devrait être gris ou blanc",
    "curve": "la couleur à régler",
    "key": "la couleur à choisir, avec Maj pour en ajouter",
    "screen": "le fond à retirer",
}
_FRAMING = "Entourer dans l'image l'élément à suivre. Échap pour renoncer."


class MainWindow(QMainWindow):
    def __init__(self, recovery_folder: Path | None = None):
        super().__init__()
        self.setAcceptDrops(True)
        self.setWindowIcon(icon("film"))
        self.resize(1440, 860)
        self._path: str | None = None
        self._export: ExportDialog | None = None
        self._converter: Converter | None = None
        self._scripts: ScriptWindow | None = None
        self._captions: SubtitleWindow | None = None
        self._silences: SilenceWindow | None = None
        self._home: Home | None = None
        self.updates = Updates(self)
        self.updates.changed.connect(self._show_update)
        self._update_window: UpdateWindow | None = None
        self.restarting = False  # vrai si une mise à jour attend la fermeture
        self._format_chosen = False  # le format du projet est choisi : un rush ne le change pas
        self._recording: RecordWindow | None = None
        self._rhythms: list[RhythmWindow | ReactWindow] = []
        self.ear = Ear()
        self.queue = JobQueue(self)
        self.speech = SpeechRunner(self)
        self.follower = FollowRunner(self)
        self.isolator = IsolateRunner(self)
        self.filler = BetweenRunner(self)
        self.proxies = Proxies(self)
        self.courier = Courier(self)
        servers.chooser().changed.connect(self.courier.refresh)
        self.shortcuts = Shortcuts(self)
        self.queue.changed.connect(self._show_queue_progress)
        self._queue_window = None
        self.lending = Lending(self)
        self._servers: ServersWindow | None = None
        self._settings: SettingsWindow | None = None
        self._cowork_window: CoworkWindow | None = None
        self._reported: set[str] = set()
        self._copied: list[dict] = []
        self._aiming = ""  # outil qui se sert de la pipette
        self._finding = -1  # image attendue pour y chercher la couleur d'un fond
        self.engine = Engine()
        self.runner = ScriptRunner(self.engine, self)
        self.runner.applied.connect(self._script_applied)
        self.assistant = AssistantRunner(self)
        self.player = Player(self.engine.project)
        self.player.listening = str(QSettings().value("listening", "auto"))
        self.player.output = str(QSettings().value(OUTPUT, ""))
        self.cowork = Cowork(self.engine, lambda: self.player.frame, self)
        self.cowork.joined.connect(self._joined)
        self.cowork.changed.connect(self._show_others)
        self.cowork.ended.connect(lambda reason: self._say(reason) if reason else None)
        self.recovery = Recovery(self.engine, lambda: self._path, recovery_folder)
        self.thumbnails = Thumbnails(lambda: self.player.playing)

        self.preview = Preview(self.player, self.engine.project)
        self.preview.moved.connect(self._moved)
        self.preview.arrived.connect(self._arrived)
        # En attente, car ils arrivent pendant l'ouverture de la fenêtre ou le dessin de l'image.
        self.preview.unavailable.connect(self._no_preview, Qt.ConnectionType.QueuedConnection)
        self.preview.troubled.connect(self._say, Qt.ConnectionType.QueuedConnection)
        self.timeline = Timeline(self.engine, self.thumbnails)
        self.timeline.sought.connect(self.player.seek)
        self.timeline.failed.connect(self._say)
        self.timeline.selection_changed.connect(self._selected)
        self.timeline.menu_requested.connect(self._timeline_menu)
        self.timeline.key_menu_requested.connect(self._key_menu)
        self.timeline.marker_menu_requested.connect(self._marker_menu)
        self.timeline.marker_opened.connect(self._name_marker)
        self.timeline.zoomed.connect(self._show_zoom)
        self.inspector = Inspector()
        self.inspector.changing.connect(self._try_look)
        self.inspector.changed.connect(self._set_look)
        self.inspector.format_changed.connect(
            lambda values: self._attempt(lambda: self.engine.run("set_format", **values))
        )
        self.inspector.speakers_changed.connect(
            lambda count: self._attempt(lambda: self.engine.run("set_speakers", speakers=count))
        )
        self.inspector.listening_changed.connect(self._listen_with)
        self.inspector.speaker_tried.connect(self.player.try_speaker)
        self.inspector.travelled.connect(
            lambda ends: self._attempt(
                lambda: self.engine.run("travel", clip_ids=self._look_targets(tuple(ends)), **ends)
            )
        )
        self.inspector.carried.connect(self._carry)
        self.inspector.key_toggled.connect(self._toggle_key)
        self.inspector.keys_cleared.connect(
            lambda name: self._edit("clear_keys", self._look_targets(name), name=name)
        )
        self.inspector.compared.connect(self._compare)
        self.inspector.zone_shown.connect(self._zone_shown)
        self.inspector.revealed.connect(self._reveal)
        self.inspector.screen_wanted.connect(self._find_screen)
        self.inspector.effect_wanted.connect(self._add_effect)
        self.inspector.effects_cleared.connect(lambda: self._attempt(self._clear_effects))
        self.inspector.subject_wanted.connect(self._isolate)
        self.inspector.screen.stopped.connect(self.isolator.stop)
        self.isolator.progressed.connect(self.inspector.screen.show_progress)
        self.isolator.ended.connect(lambda: self.inspector.screen.show_progress(""))
        self.isolator.failed.connect(self._say)
        self.isolator.found.connect(lambda *f: self._attempt(lambda: self._isolated(*f)))
        self.inspector.follow_wanted.connect(self._want_follow)
        tool = self.inspector.follow
        tool.stopped.connect(self.follower.stop)
        self.follower.progressed.connect(tool.show_progress)
        self.follower.ended.connect(lambda: tool.show_progress(""))
        self.follower.failed.connect(self._say)
        self.follower.found.connect(lambda *found: self._attempt(lambda: self._followed(*found)))
        self._build_puppet()
        self.inspector.zone_added.connect(self._add_zone)
        self.inspector.zone_copied.connect(self._copy_zone)
        self.inspector.zone_removed.connect(self._remove_zone)
        self.inspector.aim_requested.connect(self._aim)
        self.nodes = NodeEditor()
        graphed = self.nodes.view
        graphed.chosen.connect(lambda number: self.inspector.choose_zone(-number))
        graphed.viewed.connect(self._reveal)
        graphed.added.connect(self._add_node)
        graphed.copied.connect(self._copy_node)
        graphed.linked.connect(
            lambda node, slot, source: self._change_nodes(
                "link_node", node=node, slot=slot, source=source
            )
        )
        graphed.moved.connect(lambda places: self._change_nodes("move_nodes", places=places))
        graphed.removed.connect(lambda nodes: self._change_nodes("remove_nodes", nodes=nodes))
        self.nodes.cleared.connect(lambda: self._change_nodes("clear_nodes"))
        rack = self.inspector.rack
        rack.added.connect(lambda kind: self._change_sounds("add_sound", kind=kind))
        rack.chained.connect(lambda chain: self._change_sounds("set_sounds", sounds=chain))
        rack.removed.connect(lambda sound: self._change_sounds("remove_sound", sound=sound))
        rack.moved.connect(lambda sound, to: self._change_sounds("move_sound", sound=sound, to=to))
        self.mixer = Mixer(self.player)
        self.mixer.changing.connect(self._try_strip)
        self.mixer.changed.connect(lambda track, values: self._strip("set_strip", track, **values))
        self.mixer.tracked.connect(lambda track, values: self._strip("set_track", track, **values))
        self.mixer.added.connect(lambda track, kind: self._strip("add_sound", track, kind=kind))
        self.mixer.chained.connect(
            lambda track, chain: self._strip("set_sounds", track, sounds=chain)
        )
        self.mixer.removed.connect(
            lambda track, sound: self._strip("remove_sound", track, sound=sound)
        )
        self.mixer.moved.connect(
            lambda track, sound, to: self._strip("move_sound", track, sound=sound, to=to)
        )
        self.spectrum = SpectrumFeed(self.player, self._equalizers)
        self.inspector.title.font.list.failed.connect(self._say)
        self.inspector.lut.failed.connect(self._say)
        self.inspector.between_wanted.connect(lambda on: self._attempt(lambda: self._fill_slow(on)))
        self.inspector.between_stopped.connect(self.filler.stop)
        self.filler.progressed.connect(self.inspector.between.show_progress)
        self.filler.ended.connect(lambda: self.inspector.between.show_progress(""))
        self.filler.failed.connect(self._say)
        self.filler.found.connect(lambda *f: self._attempt(lambda: self._filled(*f)))
        self.inspector.speed_changing.connect(self._try_speed)
        self.inspector.speed_changed.connect(self._set_speed)
        self.inspector.speed_sought.connect(self._seek_in_clip)
        self.inspector.transition_changed.connect(self._set_transition)
        self.inspector.title_changed.connect(self._set_title)
        self.inspector.title_changing.connect(self._try_title)
        self.inspector.transition_changing.connect(self._try_transition)
        self.inspector.transition_spread.connect(lambda: self._attempt(self._spread_transition))
        curve = self.inspector.curves.editor
        curve.changing.connect(lambda values: self._set_key(values, final=False))
        curve.changed.connect(lambda values: self._set_key(values, final=True))
        curve.sought.connect(lambda at: self.player.seek(self.inspector.curves.clip().start + at))
        self.timeline.opened.connect(self._open_clip)
        overlay = self.preview.overlay
        overlay.opened.connect(self._open_clip)
        overlay.picked.connect(self._pick)
        overlay.aimed.connect(self._aimed)
        overlay.framed.connect(self._framed)
        overlay.erased.connect(self._erase_part)
        self.inspector.zones.chosen.connect(lambda _number: overlay.setFocus())
        overlay.changing.connect(lambda i, values: self._place(i, values, final=False))
        overlay.changed.connect(lambda i, values: self._place(i, values, final=True))

        self._build_actions()
        self.inspector.add_color_actions(self.act_copy, self.act_paste_color)
        self.media = MediaPanel(self.thumbnails, self.act_import)
        self.sounds = SoundPanel(lambda: self.player.listened)
        self.effects = EffectPanel()
        self.keeper = EffectKeeper(self)
        self._connect_effects()
        self.maker = SoundMaker()
        self.sounds.wanted.connect(self.maker.ask)
        self.sounds.placed.connect(self._place_sounds)
        self.sounds.stopped.connect(lambda: self.player.hush())
        self.maker.ready.connect(self._hear)
        self.maker.failed.connect(self._say)
        self.inspector.made.changed.connect(self._remake)
        self.inspector.made.listened.connect(self._listen_made)
        self.words = TextPanel(self.engine, self.speech)
        self.elements = ScenePanel()
        self.helper = AssistantPanel(self.engine, self.assistant, self._situation)
        self.scopes = ScopePanel()
        self.scopes.wanted.connect(self.preview.measure)
        self.preview.measured.connect(self.scopes.show_results)
        self.words.sought.connect(self.player.seek)
        self.words.marked.connect(self.timeline.mark)
        self.media.add_requested.connect(lambda ids: self.append(*ids))
        self.media.remove_requested.connect(
            lambda ids: self._attempt(
                lambda: self.engine.run_many([("remove_media", {"media_id": i}) for i in ids])
            )
        )
        self.media.reveal_requested.connect(
            lambda path: QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(path)))
        )
        self.media.open_requested.connect(self._open_sequence)
        self.media.rename_requested.connect(self._rename_media)
        self.media.convert_requested.connect(self._open_converter)
        self.media.sequence_requested.connect(
            lambda: self._attempt(lambda: self.engine.run("add_sequence"))
        )
        self.media.scene_requested.connect(lambda: self._attempt(self._new_scene))
        self._connect_scene()
        self.media.show_proxies(self.proxies)
        self.media.show_courier(self.courier)
        self._build_layout()
        self.proxies.changed.connect(self._show_proxies)
        self.proxies.failed.connect(self._say)
        self._show_proxies()
        self.engine.subscribe(self._changed)
        self._changed(self.engine.project)

    # --- Construction

    def _action(
        self, name: str, text: str, shortcut: str, slot, checkable: bool = False
    ) -> QAction:
        """`name` identifie l'action dans les réglages : il ne doit plus changer."""
        action = QAction(text, self)
        self.shortcuts.register(name, action, shortcut)
        if checkable:
            action.setCheckable(True)
            action.toggled.connect(slot)
        else:
            action.triggered.connect(lambda _checked=False: self._attempt(slot))
        self.addAction(action)
        return action

    def _build_actions(self) -> None:
        add, engine, player = self._action, self.engine, self.player
        self.act_home = add("home", "Accueil", "Ctrl+Shift+O", self.open_home)
        self.act_new = add("new", "Nouveau projet", "Ctrl+N", self._new)
        self.act_open = add("open", "Ouvrir un projet", "Ctrl+O", self._open)
        self.act_save = add("save", "Enregistrer", "Ctrl+S", self._save)
        self.act_save_as = add("save_as", "Enregistrer sous", "Ctrl+Shift+S", self._save_as)
        self.act_import = add("import", "Importer des médias", "Ctrl+I", self._import)
        self.act_export = add("export", "Exporter", "Ctrl+E", self._open_export)
        self.act_convert = add(
            "convert", "Convertir des fichiers", "Ctrl+Shift+E", self._open_converter
        )
        self.act_script = add("script", "Scripts Python", "Ctrl+P", self._open_scripts)
        self.act_queue = add("queue", "File d'attente", "Ctrl+J", self._open_queue)
        self.act_servers = add("servers", "Serveurs", "Ctrl+Shift+J", self._open_servers)
        self.act_cowork = add("cowork", "Montage à plusieurs", "Ctrl+Shift+M", self._open_cowork)
        self.act_undo = add("undo", "Annuler", "Ctrl+Z", engine.undo)
        self.act_redo = add("redo", "Rétablir", "Ctrl+Y", engine.redo)

        self.act_split = add("split", "Couper", "S", self._split)
        self.act_split_all = add("split_all", "Couper toutes les pistes", "Shift+S",
                                 lambda: engine.run("split", frame=player.frame))  # fmt: skip
        self.act_left = add(
            "left", "Couper et supprimer à gauche", "Q", lambda: self._trim("start")
        )
        self.act_right = add(
            "right", "Couper et supprimer à droite", "D", lambda: self._trim("end")
        )
        self.act_delete = add(
            "delete", "Supprimer", "Delete", lambda: self._delete(self.timeline.ripple)
        )
        self.act_delete_other = add(
            "delete_other",
            "Supprimer sans recaler (ou l'inverse)",
            "Shift+Delete",
            lambda: self._delete(not self.timeline.ripple),
        )
        self.act_gap = add(
            "gap", "Combler le trou", "G", lambda: engine.run("close_gap", frame=player.frame)
        )
        self.act_link = add("link", "Dissocier ou lier le son", "L", self._toggle_link)
        self.act_anchor = add("anchor", "Ancrer ou libérer", "A", self._toggle_anchor)

        self.act_key = add("key", "Image clé", "K", self._toggle_keys)
        self.act_captions = add(
            "captions", "Sous-titres automatiques", "Ctrl+T", self._open_captions
        )
        self.act_silences = add("silences", "Couper les silences", "Ctrl+K", self._open_silences)
        self.act_record = add("record", "Enregistrer une voix", "Shift+R", self._open_recorder)
        self.act_rhythm = add("rhythm", "Caler sur le rythme", "B", self._open_rhythm)
        self.act_react = add("react", "Animer d'après le son", "Shift+B", self._open_react)
        self.act_title = add("title", "Ajouter un titre", "T", self._add_title)
        self.act_camera = add("camera", "Ajouter une caméra", "", lambda: self._add_rig("camera"))
        self.act_model = add("model", "Ajouter un objet 3D", "", self._add_model)
        self.act_light = add("light", "Ajouter une lumière", "", lambda: self._add_rig("light"))
        self.act_transition = add("transition", "Transition", "X", self._add_transition)
        self.act_nest = add("nest", "Imbriquer dans une séquence", "Ctrl+G", self._nest)
        self.act_back = add("back", "Revenir au montage principal", "Backspace",
                            lambda: self._open_sequence(0))  # fmt: skip

        self.act_all = add("select_all", "Tout sélectionner", "Ctrl+A", self._select_all)
        self.act_after = add(
            "select_after", "Sélectionner la suite", "Ctrl+Shift+A", self._select_after
        )
        self.act_copy = add("copy", "Copier", "Ctrl+C", self._copy)
        self.act_cut = add("cut", "Couper dans le presse-papiers", "Ctrl+X", self._cut)
        self.act_paste = add("paste", "Coller à la tête de lecture", "Ctrl+V", self._paste)
        self.act_paste_look = add(
            "paste_look", "Coller les réglages", "Ctrl+Shift+V", self._paste_look
        )
        self.act_paste_color = add(
            "paste_color", "Coller l'étalonnage", "Ctrl+Alt+V", lambda: self._paste_look(color=True)
        )
        self.act_duplicate = add("duplicate", "Dupliquer", "Ctrl+D", self._duplicate)
        self.act_marker = add(
            "marker",
            "Poser ou retirer un repère",
            "M",
            lambda: engine.run("toggle_marker", frame=player.frame),
        )

        self.act_snap = self._toggle("snap", "Aimantation", "N", "snapping")
        self.act_ripple = self._toggle("ripple", "Recalage automatique", "R", "ripple")
        self.act_anchoring = self._toggle(
            "anchoring", "Ancrage automatique", "Shift+A", "anchoring"
        )

        self.act_nodes = add("nodes", "Nœuds du clip", "Shift+N", self._show_nodes, checkable=True)

        self.act_mixer = add(
            "mixer", "Console de mixage", "Shift+C", self._show_mixer, checkable=True
        )

        self.act_play = add("play", "Lecture ou pause", "Space", self._toggle_play)
        add("back_frame", "Image précédente", "Left", lambda: self._step(-1))
        add("next_frame", "Image suivante", "Right", lambda: self._step(1))
        add(
            "back_second",
            "Une seconde en arrière",
            "Shift+Left",
            lambda: self._step(-round(self._fps)),
        )
        add(
            "next_second",
            "Une seconde en avant",
            "Shift+Right",
            lambda: self._step(round(self._fps)),
        )
        self.act_previous = add("previous", "Coupe précédente", "Up", lambda: self._jump(-1))
        self.act_next = add("next", "Coupe suivante", "Down", lambda: self._jump(1))
        add("previous_key", "Image clé précédente", "Ctrl+Left", lambda: self._jump_key(-1))
        add("next_key", "Image clé suivante", "Ctrl+Right", lambda: self._jump_key(1))
        self.act_start = add("start", "Aller au début", "Home", lambda: player.seek(0))
        self.act_end = add(
            "end", "Aller à la fin", "End", lambda: player.seek(engine.project.duration)
        )

        self.act_in = add("in", "Zoom avant", "Ctrl++", lambda: self.timeline.zoom(1.5))
        self.act_out = add("out", "Zoom arrière", "Ctrl+-", lambda: self.timeline.zoom(1 / 1.5))
        self.act_fit = add("fit", "Voir toute la timeline", "Shift+Z", self.timeline.zoom_to_fit)
        self.act_full = add("full", "Aperçu en plein écran", "F", self._toggle_full)
        self.act_updates = add("updates", "Mises à jour", "", self._open_updates)
        self.act_keys = add("keys", "Paramètres", "F1", self._open_settings)
        self.shortcuts.reload()

    def _toggle(self, name: str, text: str, shortcut: str, attribute: str) -> QAction:
        """Bascule de la timeline, gardée d'une session à l'autre."""

        def change(on: bool) -> None:
            setattr(self.timeline, attribute, on)
            QSettings().setValue(f"timeline/{attribute}", str(on).lower())

        action = self._action(name, text, shortcut, change, checkable=True)
        action.setChecked(QSettings().value(f"timeline/{attribute}", "true") == "true")
        setattr(self.timeline, attribute, action.isChecked())
        return action

    @property
    def _fps(self):
        return self.engine.project.fps

    def _build_layout(self) -> None:
        self._top = self._build_top()
        self._center = QWidget(objectName="panel")
        self._center.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        column = QVBoxLayout(self._center)
        column.setContentsMargins(6, 6, 6, 6)
        column.addWidget(self.preview, 1)
        column.addWidget(self._build_transport())
        self._panels = QSplitter()
        self._panels.addWidget(self._build_left())
        self._panels.addWidget(self._center)
        self._panels.addWidget(self.inspector)
        self._panels.setStretchFactor(1, 1)
        self._panels.setSizes([300, 820, 310])

        self._bottom = QWidget(objectName="panel")
        self._bottom.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        column = QVBoxLayout(self._bottom)
        column.setContentsMargins(8, 6, 8, 4)
        column.addWidget(self._build_tools())
        lanes = QWidget()
        row = QHBoxLayout(lanes)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.timeline, 1)
        row.addWidget(Meter(self.player))
        self.nodes.hide()
        self.mixer.hide()
        both = QSplitter()
        both.addWidget(self.nodes)
        both.addWidget(self.mixer)
        both.addWidget(lanes)
        both.setSizes([700, 700, 600])
        column.addWidget(both, 1)

        main = QSplitter(Qt.Orientation.Vertical)
        main.addWidget(self._panels)
        main.addWidget(self._bottom)
        main.setStretchFactor(0, 1)
        main.setSizes([460, 370])
        for splitter in (self._panels, main, both):
            splitter.setHandleWidth(8)
            splitter.setChildrenCollapsible(False)
        body = QWidget()
        column = QVBoxLayout(body)
        column.setContentsMargins(8, 8, 8, 8)
        column.setSpacing(8)
        column.addWidget(self._top)
        column.addWidget(main, 1)
        self.setCentralWidget(body)
        self._message = QStatusBar(sizeGripEnabled=False)
        self.setStatusBar(self._message)
        self._message.messageChanged.connect(lambda text: self._message.setVisible(bool(text)))
        self._message.hide()

    def _build_left(self) -> QWidget:
        """Médias, sons, texte, assistant ou mesures : une page à la fois."""
        self._left = QWidget(objectName="panel")
        self._left.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        pages, group, tabs = QStackedWidget(), QButtonGroup(self._left), QHBoxLayout()
        tabs.setContentsMargins(10, 8, 6, 0)
        tabs.setSpacing(2)
        self.left_tabs = {}
        named = {
            "Scène": self.elements,
            "Médias": self.media,
            "Sons": self.sounds,
            "Texte": self.words,
            "Mes effets": self.effects,
        }
        named |= {"Assistant": self.helper, "Scopes": self.scopes}
        for name, page in named.items():
            tab = QPushButton(name, objectName="tab", checkable=True)
            tab.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            tab.clicked.connect(lambda _on, page=page: pages.setCurrentWidget(page))
            group.addButton(tab)
            tabs.addWidget(tab)
            pages.addWidget(page)
            self.left_tabs[name] = tab
        self.left_tabs["Médias"].click()
        self.left_tabs["Scène"].hide()
        tabs.addStretch()
        column = QVBoxLayout(self._left)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addLayout(tabs)
        column.addWidget(pages, 1)
        return self._left

    def _build_top(self) -> QWidget:
        bar = QWidget(objectName="bar")
        bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        row = QHBoxLayout(bar)
        row.setContentsMargins(8, 5, 8, 5)
        row.setSpacing(2)
        row.addWidget(IconButton("home", "Accueil", self.act_home))
        row.addSpacing(6)
        self._title = QLabel(objectName="title")
        row.addWidget(self._title)
        row.addSpacing(8)
        self._modes = Segments(
            ("Montage", "Le montage principal"),
            ("Scène 3D", "Des images dans l'espace, devant une caméra, à placer dans le montage"),
        )
        self._modes.buttons[0].clicked.connect(lambda: self._open_sequence(0))
        self._modes.buttons[1].clicked.connect(lambda: self._attempt(self._enter_scene))
        row.addWidget(self._modes)
        self._back = QPushButton("Montage principal")
        self._back.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._back.clicked.connect(self.act_back.trigger)
        self._where = QLabel(objectName="quiet")
        row.addSpacing(8)
        row.addWidget(self._back)
        row.addWidget(self._where)
        row.addSpacing(10)
        row.addWidget(IconButton("undo", "Annuler", self.act_undo))
        row.addWidget(IconButton("redo", "Rétablir", self.act_redo))
        row.addStretch()
        row.addWidget(IconButton("new", "Nouveau projet", self.act_new))
        row.addWidget(IconButton("open", "Ouvrir un projet", self.act_open))
        row.addWidget(IconButton("save", "Enregistrer", self.act_save))
        row.addWidget(IconButton("convert", "Convertir des fichiers", self.act_convert))
        row.addWidget(IconButton("script", "Scripts Python", self.act_script))
        self._queue_button = IconButton("queue", "File d'attente", self.act_queue)
        self._queue_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        row.addWidget(self._queue_button)
        row.addWidget(IconButton("server", "Serveurs", self.act_servers))
        self._people_button = IconButton("people", "Montage à plusieurs", self.act_cowork)
        self._people_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        row.addWidget(self._people_button)
        row.addWidget(IconButton("settings", "Paramètres", self.act_keys))
        look = IconButton("theme", "Thème")
        menu, group = QMenu(look), QActionGroup(self)
        for name, label in theme.THEMES.items():
            action = menu.addAction(label, lambda name=name: self._set_theme(name))
            action.setCheckable(True)
            action.setChecked(name == theme.saved())
            action.setData(name)
            group.addAction(action)
        look.setMenu(menu)
        self._theme_menu = menu
        look.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        row.addWidget(look)
        row.addSpacing(8)
        self._update_button = QPushButton()
        self._update_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._update_button.clicked.connect(self.act_updates.trigger)
        self._update_button.hide()
        row.addWidget(self._update_button)
        self._place_button = QPushButton("Placer dans le montage")
        self._place_button.setToolTip("Ajoute la scène à la fin du montage principal")
        self._place_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._place_button.clicked.connect(lambda: self._attempt(self._place_scene))
        self._place_button.hide()
        row.addWidget(self._place_button)
        self._export_button = QPushButton("Exporter", objectName="strong")
        self._export_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._export_button.clicked.connect(self.act_export.trigger)
        row.addWidget(self._export_button)
        return bar

    def _build_transport(self) -> QWidget:
        self._transport = QWidget()
        self._time = QLabel(objectName="time")
        self._total = QLabel(objectName="quiet")
        self._play_button = IconButton("play", "Lecture ou pause", self.act_play)
        buttons = QHBoxLayout()
        buttons.setSpacing(4)
        for button in (
            IconButton("start", "Début", self.act_start),
            IconButton("previous", "Coupe précédente", self.act_previous),
            self._play_button,
            IconButton("next", "Coupe suivante", self.act_next),
            IconButton("end", "Fin", self.act_end),
        ):
            buttons.addWidget(button)
        times = QHBoxLayout()
        times.addWidget(self._time)
        times.addWidget(self._total)
        times.addStretch()
        # Trois colonnes, dont les deux extérieures ont la même largeur : lecture reste au centre.
        row = QGridLayout(self._transport)
        row.setContentsMargins(6, 0, 4, 0)
        row.addLayout(times, 0, 0)
        row.addLayout(buttons, 0, 1)
        full = IconButton("fullscreen", "Plein écran", self.act_full)
        self._light = QPushButton("Proxies", objectName="small", checkable=True)
        self._light.setToolTip("Lire les copies légères dans l'aperçu. L'export lit les originaux")
        self._light.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._light.clicked.connect(self.proxies.enable)
        side = QHBoxLayout()
        side.addStretch()
        side.addWidget(self._light)
        side.addWidget(full)
        row.addLayout(side, 0, 2)
        row.setColumnStretch(0, 1)
        row.setColumnStretch(2, 1)
        return self._transport

    def _build_tools(self) -> QWidget:
        tools = QWidget()
        row = QHBoxLayout(tools)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(2)
        menus = {
            "beat": ("Rythme", [self.act_rhythm, self.act_react]),
            "cube": ("Scène 3D", [self.act_model, self.act_camera, self.act_light]),
        }
        for name, action in (
            ("cut", self.act_split),
            ("trim-left", self.act_left),
            ("trim-right", self.act_right),
            ("trash", self.act_delete),
            ("", None),
            ("unlink", self.act_link),
            ("anchor", self.act_anchor),
            ("", None),
            ("key", self.act_key),
            ("silence", self.act_silences),
            ("mic", self.act_record),
            ("beat", None),
            ("title", self.act_title),
            ("captions", self.act_captions),
            ("transition", self.act_transition),
            ("layers", self.act_nest),
            ("cube", None),
            ("nodes", self.act_nodes),
            ("mixer", self.act_mixer),
        ):
            if not name:
                row.addSpacing(14)
                continue
            label, choices = menus.get(name, ("", []))
            button = IconButton(name, action.text() if action else label, action)
            row.addWidget(button)
            if choices:
                menu = QMenu(button)
                menu.addActions(choices)
                button.setMenu(menu)
                button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
            if name == "transition":
                button.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
                button.customContextMenuRequested.connect(
                    lambda spot, button=button: self._transition_menu(button.mapToGlobal(spot))
                )
                button.set_hint("Clic droit : choisir l'effet")
        row.addStretch()
        for name, action in (("magnet", self.act_snap), ("ripple", self.act_ripple)):
            row.addWidget(IconButton(name, action.text(), action))
        row.addSpacing(14)
        row.addWidget(IconButton("zoom-out", "Zoom arrière", self.act_out))
        self._zoom = QSlider(Qt.Orientation.Horizontal, minimum=0, maximum=1000)
        self._zoom.setFixedWidth(120)
        self._zoom.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._zoom.setToolTip("Zoom de la timeline")
        self._zoom.valueChanged.connect(
            lambda value: self.timeline.set_scale(0.01 * 6000 ** (value / 1000))
        )
        row.addWidget(self._zoom)
        row.addWidget(IconButton("zoom-in", "Zoom avant", self.act_in))
        row.addWidget(IconButton("fit", "Tout voir", self.act_fit))
        return tools

    def _show_zoom(self) -> None:
        self._zoom.blockSignals(True)
        self._zoom.setValue(round(1000 * math.log(self.timeline.scale / 0.01) / math.log(6000)))
        self._zoom.blockSignals(False)

    # --- Réactions

    def _attempt(self, action) -> None:
        try:
            action()
        except ProjectError as error:
            self._say(str(error))

    def _say(self, message: str) -> None:
        self._message.show()
        self._message.showMessage(message, 6000)

    def _warn(self, message: str) -> None:
        QMessageBox.warning(self, "SimpleCut", message)

    def _no_preview(self, reason: str) -> None:
        self._warn(
            "L'aperçu ne peut afficher aucune image : la carte graphique ou son pilote ne propose "
            "pas OpenGL 3.3.\n\nInstaller le dernier pilote de la carte graphique règle souvent "
            f"ce problème.\n\nDétail : {reason}"
        )

    def _changed(self, project: Project) -> None:
        self._show_project(project)
        self.media.show_media(tuple(m for m in project.media if not m.effect))
        self.proxies.follow(project.media)
        self.courier.follow(project.media)
        self._moved(self.player.frame)
        self._refresh_title()
        self._selected()

    def _show_project(self, project: Project) -> None:
        project = reusable.filled(project)
        self.player.set_project(project)
        self.preview.set_project(project)

    def _moved(self, frame: int) -> None:
        project = self.engine.project
        self._time.setText(timecode(frame, project.fps))
        self._total.setText(timecode(project.duration, project.fps))
        self.timeline.set_playhead(frame, follow=self.player.playing)
        self.words.follow(frame, self.player.playing)
        clips = self._selection()
        if any(c.animations or not c.steady for c in clips):
            self.inspector.show_values(clips, frame)
        if self.inspector.puppet.mode:
            self._show_puppet()
        self._play_button.set_icon("pause" if self.player.playing else "play")
        for path in self.player.errors - self._reported:
            self._reported.add(path)
            if os.path.basename(path).startswith(COMING):
                continue  # il arrive
            self._say(f"Fichier illisible ou introuvable : {path}")

    def _selection(self) -> list[Clip]:
        return [c for c in self.engine.project.clips if c.id in self.timeline.selection]

    def _selected(self) -> None:
        project, clips = self.engine.project, self._selection()
        pictures = [c for c in clips if project.get_track(c.track_id).kind == VIDEO]
        placed = {c.id for c in clips if c.look.placed}
        self.preview.overlay.select({c.id for c in pictures} | placed)
        self._finding = -1
        if self._in_scene():
            self.elements.show_scene(project, self.timeline.selection)
        if not self.nodes.isHidden():
            shown = (c for c in pictures if c.rig in ("", "slot"))
            self.nodes.show_clip(next(shown, None))
            if not self.nodes.view.current and self.inspector.zone < 0:
                self.inspector.zone = 0
        self.inspector.show_clips(project, clips, self.player.frame)
        self._show_puppet()
        if project.speakers > 2:
            self.inspector.show_listening(self.player.listening, self.player.played)
        if not self.mixer.isHidden():
            self.mixer.show_project(project)
        self._refresh_actions()

    def _refresh_title(self) -> None:
        inside = self.engine.project.current
        scene = self._in_scene()
        self._modes.buttons[bool(scene)].setChecked(True)
        self._back.setVisible(bool(inside) and not scene)
        self._where.setVisible(bool(inside))
        self._show_scene(scene)
        if inside:
            self._where.setText(f"›  {self.engine.project.get_media(inside).name}")
        name = os.path.splitext(os.path.basename(self._path))[0] if self._path else "Sans titre"
        self.setWindowTitle(f"{name}[*] – SimpleCut")
        self.setWindowModified(self.engine.dirty)
        self._title.setText(name + (" •" if self.engine.dirty else ""))
        self._title.setToolTip(self._path or "Projet pas encore enregistré")

    def _refresh_actions(self) -> None:
        undo, redo = self.engine.undo_label, self.engine.redo_label
        self.act_undo.setEnabled(undo is not None)
        self.act_undo.setText(f"Annuler : {undo}" if undo else "Annuler")
        self.act_redo.setEnabled(redo is not None)
        self.act_redo.setText(f"Rétablir : {redo}" if redo else "Rétablir")
        has_clips, clips = bool(self.engine.project.clips), self._selection()
        for action in (self.act_play, self.act_split, self.act_split_all, self.act_left,
                       self.act_right, self.act_export, self.act_fit,
                       self.act_all, self.act_after):  # fmt: skip
            action.setEnabled(has_clips)
        self._export_button.setEnabled(has_clips)
        for action in (self.act_delete, self.act_delete_other):
            action.setEnabled(bool(clips or self.timeline.markers))
        for action in (self.act_nest, self.act_copy, self.act_cut, self.act_duplicate):
            action.setEnabled(bool(clips))
        self.act_paste.setEnabled(bool(self._copied))
        for action in (self.act_paste_look, self.act_paste_color):
            action.setEnabled(bool(self._copied and clips))
        self.act_key.setEnabled(bool(clips))
        self.act_transition.setEnabled(has_clips)
        self.act_back.setEnabled(bool(self.engine.project.current))
        main = self.engine.project.main_track.id
        self.act_anchor.setEnabled(any(c.track_id != main for c in clips))
        self.act_link.setEnabled(any(c.link for c in clips) or len(clips) == 2)

    # --- Lecture

    def _toggle_play(self) -> None:
        if self.player.hush():
            return
        if self._recording and self._recording.recording:
            self._recording.stop()
            return
        if self.player.playing:
            self.player.pause()
        else:
            self.player.play()
        self._moved(self.player.frame)

    def _step(self, delta: int) -> None:
        self.player.pause()
        self.player.seek(self.player.frame + delta)

    def _jump(self, direction: int) -> None:
        clips, now = self.engine.project.clips, self.player.frame
        cuts = {0} | {c.start for c in clips} | {c.end for c in clips}
        cuts |= {m.at for m in self.engine.project.shown_markers}
        for clip in self._selection():  # et les images clés de ce qui est sélectionné
            cuts |= key_frames(clip)
        self._seek_beyond(cuts, now, direction)

    def _jump_key(self, direction: int) -> None:
        """Images clés de la sélection, ou de tout le montage si rien n'est sélectionné."""
        clips = self._selection() or self.engine.project.clips
        self._seek_beyond({f for c in clips for f in key_frames(c)}, self.player.frame, direction)

    def _seek_beyond(self, frames: set[int], now: int, direction: int) -> None:
        beyond = [f for f in frames if (f - now) * direction > 0]
        if beyond:
            self.player.seek(min(beyond, key=lambda f: abs(f - now)))

    def _toggle_full(self) -> None:
        full = not self.isFullScreen()
        for widget in (self._top, self._left, self.inspector, self._bottom):
            widget.setVisible(not full)
        # On ne change que ce qui concerne le plein écran : une fenêtre agrandie le reste.
        self.setWindowState(self.windowState() ^ Qt.WindowState.WindowFullScreen)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape and self.preview.overlay.aiming:
            self._aim("")
        elif event.key() == Qt.Key.Key_Escape and self.inspector.puppet.mode:
            self.inspector.puppet.turn("")
        elif event.key() == Qt.Key.Key_Escape and self.isFullScreen():
            self._toggle_full()
        else:
            super().keyPressEvent(event)

    # --- Montage

    def _targets(self) -> list[Clip]:
        """Clips visés par un raccourci : la sélection sous la tête de lecture, sinon le plan
        principal, sinon le clip du dessus."""
        project = self.engine.project
        under = project.clips_at(self.player.frame)
        chosen = [c for c in under if c.id in self.timeline.selection]
        if chosen:
            return chosen
        main = [c for c in under if c.track_id == project.main_track.id]
        order = [t.id for t in project.tracks]
        videos = [c for c in under if project.get_track(c.track_id).kind == VIDEO]
        top = sorted(videos or under, key=lambda c: order.index(c.track_id), reverse=True)
        found = main or top[:1]
        if not found:
            raise ProjectError("Aucun clip sous la tête de lecture")
        return found

    def _select_all(self) -> None:
        if self.media.list.hasFocus():
            self.media.list.selectAll()
        else:
            self.timeline.select({c.id for c in self.engine.project.clips})

    def _select_after(self) -> None:
        """Tout ce qui commence à la tête de lecture ou après."""
        project, frame = self.engine.project, self.player.frame
        after = {c.id for c in project.clips if c.start >= frame}
        self.timeline.select(project.with_partners(after))

    def _split(self) -> None:
        ids = [c.id for c in self._targets()]
        self.engine.run("split", frame=self.player.frame, clip_ids=ids)

    def _trim(self, edge: str) -> None:
        """Retire ce qui est à gauche ou à droite de la tête, dans le plan visé uniquement."""
        frame, project = self.player.frame, self.engine.project
        done, commands = set(), []
        for clip in self._targets():
            if clip.id in done or (edge == "start" and clip.start == frame):
                continue
            done |= project.with_partners({clip.id})
            values = {"clip_id": clip.id, "edge": edge, "frame": frame}
            commands.append(("trim_clip", values | {"ripple": self.timeline.ripple}))
        if not commands:
            raise ProjectError("Rien à retirer de ce côté")
        first = project.get_clip(commands[0][1]["clip_id"])
        if len(commands) > 1:
            # Un recalage déplacerait les suivants sous nos pieds : on ne recale que le premier.
            main = [c for c in commands if self._on_main(c[1]["clip_id"])]
            others = [c for c in commands if c not in main]
            for _name, values in others:
                values["ripple"] = False
            commands = others + main
            first = project.get_clip(commands[-1][1]["clip_id"])
        self.engine.run_many(commands)
        if edge == "start" and self.timeline.ripple and self._on_main(first.id):
            self.player.seek(first.start)

    def _on_main(self, clip_id: int) -> bool:
        project = self.engine.project
        clip = project.get_clip(clip_id)
        return any(c.track_id == project.main_track.id for c in (clip, *project.partners(clip)))

    def _delete(self, ripple: bool) -> None:
        ids = sorted(self.timeline.selection)
        if self.timeline.markers:
            self.engine.run("delete_markers", frames=sorted(self.timeline.markers))
        elif self.timeline.keys:
            self.engine.run("delete_keys", keys=sorted(map(list, self.timeline.keys)))
        elif ids:
            self.engine.run("delete_clips", clip_ids=ids, ripple=ripple)

    # --- Presse-papiers

    def _copy(self) -> None:
        project = self.engine.project
        main = project.main_track.id
        self._copied = [
            clip_to_dict(c)
            | {"main": c.track_id == main, "kind": project.get_track(c.track_id).kind}
            for c in self._selection()
        ]
        self._refresh_actions()

    def _cut(self) -> None:
        self._copy()
        ids = sorted(self.timeline.selection)
        self.engine.run("delete_clips", clip_ids=ids, ripple=self.timeline.ripple)

    def _paste(self, at: int | None = None) -> None:
        before = {c.id for c in self.engine.project.clips}
        start = self.player.frame if at is None else at
        self.engine.run("paste_clips", clips=self._copied, start=start)
        self.timeline.select({c.id for c in self.engine.project.clips} - before)

    def _duplicate(self) -> None:
        kept = self._copied
        self._copy()
        try:
            self._paste(max(c.end for c in self._selection()))
        finally:
            self._copied = kept  # dupliquer ne remplace pas ce qui était copié
            self._refresh_actions()

    def _paste_look(self, color: bool = False) -> None:
        """Chaque clip choisi reçoit les réglages du clip copié de même nature, ou seulement ses
        couleurs."""
        project, commands = self.engine.project, []
        for kind in (VIDEO,) if color else (VIDEO, AUDIO):
            source = next((c for c in self._copied if c["kind"] == kind), None)
            ids = [c.id for c in self._selection() if project.get_track(c.track_id).kind == kind]
            if source and ids:
                commands.append(("paste_look", {"clip_ids": ids, "source": source, "color": color}))
        self.engine.run_many(commands, "Coller l'étalonnage" if color else "Coller les réglages")

    # --- Repères et images clés

    def _name_marker(self, frame: int) -> None:
        marker = next(m for m in self.engine.project.shown_markers if m.at == frame)
        name, done = QInputDialog.getText(self, "Repère", "Nom", text=marker.name)
        if done:
            self.engine.run("set_marker", frame=frame, name=name)

    def _marker_menu(self, position, frame: int) -> None:
        menu = QMenu(self)
        chosen = sorted(self.timeline.markers)
        if len(chosen) == 1:
            menu.addAction("Nommer le repère", lambda: self._name_marker(frame))
        text = f"Retirer les {len(chosen)} repères choisis" if len(chosen) > 1 else None
        menu.addAction(
            text or "Retirer le repère", lambda: self.engine.run("delete_markers", frames=chosen)
        )
        self._offer_clearing(menu)
        menu.exec(position)

    def _offer_clearing(self, menu: QMenu) -> None:
        """De quoi retirer d'un coup tous les repères."""
        if (count := len(self.engine.project.shown_markers)) > 1:
            menu.addAction(
                f"Retirer tous les repères ({count})", lambda: self.engine.run("clear_markers")
            )

    def _key_menu(self, position) -> None:
        keys = sorted(map(list, self.timeline.keys))
        menu = QMenu(self)
        for label, ease in EASES.items():
            menu.addAction(
                label,
                lambda ease=ease: self.engine.run("ease_keys", keys=keys, ease=list(ease)),
            )
        menu.addSeparator()
        clip = self.engine.project.get_clip(keys[0][0])
        name = next(a.name for a in clip.animations if any(k.at == keys[0][1] for k in a.keys))
        menu.addAction("Voir la courbe", lambda: self.inspector.show_curve(name))
        menu.addAction("Supprimer", lambda: self.engine.run("delete_keys", keys=keys))
        menu.exec(position)

    def _toggle_link(self) -> None:
        clips = self._selection()
        name = "unlink" if any(c.link for c in clips) else "link"
        self.engine.run(name, clip_ids=[c.id for c in clips])
        if name == "unlink":  # chaque image se retrouve choisie sans son son
            project = self.engine.project
            pictures = {t.id for t in project.tracks_of(VIDEO)}
            self.timeline.select({c.id for c in clips if c.track_id in pictures} or {clips[0].id})

    def _toggle_anchor(self) -> None:
        main = self.engine.project.main_track.id
        clips = [c for c in self._selection() if c.track_id != main]
        anchored = any(c.anchor for c in clips)
        self.engine.run("anchor", clip_ids=[c.id for c in clips], to=0 if anchored else None)

    def _look_targets(self, name: str | tuple[str, ...] = "") -> list[int]:
        """Clips concernés par la page affichée, ou par le ou les réglages `name`."""
        names = {name} if isinstance(name, str) else set(name)
        sounding = names & set(SOUND_FIELDS) or any(is_sound(part_of(n)[0]) for n in names)
        return self._chosen(AUDIO if sounding else self.inspector.kind, names)

    def _chosen(self, kind: str, names: Iterable[str]) -> list[int]:
        """Clips choisis, image ou son. Un réglage de zone ne concerne que ceux qui l'ont."""
        tracks = {t.id for t in self.engine.project.tracks_of(kind)}
        zones = {part_of(name)[0] for name in names} - {0}
        clips = [c for c in self._selection() if c.track_id in tracks]
        if any(map(is_sound, zones)):  # sous ce numéro, le même effet que l'affiché

            def kinds(clip: Clip) -> list[str]:
                return [part.kind for part in map(clip.look.find_part, zones) if part]

            clips = [c for c in clips if kinds(c) == kinds(clips[0])]
        return [c.id for c in clips if zones <= c.look.parts]

    def _try_look(self, values: dict) -> None:
        self._try("set_look", self._look_targets(tuple(values)), **values)

    def _set_look(self, values: dict) -> None:
        self._edit("set_look", self._look_targets(tuple(values)), **values)

    def _compare(self, on: bool) -> None:
        """Montre l'image sans étalonnage, ou sans la zone choisie, le temps d'un appui."""
        project, zone = self.engine.project, self.inspector.zone
        if on:
            values = {in_zone(zone, "amount"): 0.0} if zone else _UNGRADED
            targets = self._look_targets(tuple(values))
            project = self.engine.preview("set_look", clip_ids=targets, **values)
        self._show_project(project)

    # --- Zones et pipettes

    def _add_zone(self, kind: str) -> None:
        """Ajoute une zone d'une sorte de `ZONES` aux clips choisis, et la choisit."""
        self._go_to_chosen()
        values, targets = dict(ZONES[kind][1]), self._look_targets()
        if kind == "ellipse":  # ronde dans l'image du premier clip
            media = self.engine.project.source(self.engine.project.get_clip(targets[0]))
            values["width"] = round(0.5 * (media.height or 9) / (media.width or 16), 4)
        self._attempt(lambda: self._new_zone(targets, values))
        if kind == "color" and self.inspector.zone:
            self._aim("key")

    def _new_zone(self, targets: list[int], values: dict) -> None:
        project = self.engine.run("add_zone", clip_ids=targets, **values)
        self.inspector.choose_zone(project.get_clip(targets[0]).look.zones[-1].id)
        self.preview.overlay.setFocus()

    def _copy_zone(self, number: int) -> None:
        targets = self._look_targets(in_zone(number, "amount"))
        look = self.engine.project.get_clip(targets[0]).look_at(self.player.frame)
        values = zone_to_dict(look.zone(number))
        self._attempt(lambda: self._new_zone(targets, values))

    def _remove_zone(self, number: int) -> None:
        targets = self._look_targets()
        if number < 0:
            self._change_nodes("remove_nodes", nodes=[-number])
            return
        self._attempt(lambda: self.engine.run("remove_zone", clip_ids=targets, zone=number))

    # --- Nœuds

    def _graph_clips(self) -> list[Clip]:
        """Images choisies dont le graphe est relié comme celui qui est affiché."""
        project = self.engine.project
        clips = [project.get_clip(i) for i in self._chosen(VIDEO, ())]

        def shape(clip: Clip) -> list:
            return [(n.id, n.kind, n.inputs) for n in clip.look.nodes or graph.start()]

        return [c for c in clips if shape(c) == shape(clips[0])]

    def _change_nodes(self, command: str, **values) -> None:
        clips = [c.id for c in self._graph_clips()]
        if clips:
            self._attempt(lambda: self.engine.run(command, clip_ids=clips, **values))

    def _add_node(self, kind: str, after: int | None, place, **values) -> None:
        """Ajoute un nœud aux clips choisis, et le choisit."""
        clips = self._graph_clips()
        if not clips:
            return
        if place:
            values |= {"left": place[0], "top": place[1]}
        ids, known = [c.id for c in clips], len(clips[0].look.nodes)
        self._attempt(
            lambda: self.engine.run("add_node", clip_ids=ids, kind=kind, after=after, **values)
        )
        nodes = self.engine.project.get_clip(ids[0]).look.nodes
        if len(nodes) <= known:
            return  # refusé
        self.nodes.view.choose({nodes[-1].id})
        if kind == "key":
            self._find_screen()

    def _copy_node(self, number: int) -> None:
        look = self._graph_clips()[0].look_at(self.player.frame)
        node = look.zone(-number)
        values = node_to_dict(node)
        for name in ("id", "kind", "inputs", "left", "top"):
            values.pop(name, None)
        self._add_node(node.kind, 0, (node.left + 30, node.top + 70), **values)

    # --- Sons : ceux de l'onglet, et ceux fabriqués que contiennent d'anciens projets

    def _hear(self, path: str, data: np.ndarray) -> None:
        self.player.listen(data)
        self.sounds.show_sound(path, data)

    def _place_sounds(self, paths: list[str]) -> None:
        """Pose ces fichiers à la suite, dès la tête de lecture, et les choisit."""
        files = described(paths)
        if len(files) < len(paths):
            self._say("Fichier illisible" if len(paths) == 1 else "Des fichiers sont illisibles")
        if not files:
            return
        before = {c.id for c in self.engine.project.clips}
        values = {"start": self.player.frame, "anchored": self.timeline.anchoring}
        self._attempt(lambda: self.engine.run("add_files", files=files, **values))
        self.timeline.select({c.id for c in self.engine.project.clips} - before)
        if not before:
            self.timeline.zoom_to_fit()

    def _made_clips(self) -> list[int]:
        project = self.engine.project
        found = self._chosen(AUDIO, ())
        return [i for i in found if project.source(project.get_clip(i)).is_made]

    def _remake(self, values: dict) -> None:
        clips = self._made_clips()
        self._attempt(lambda: self.engine.run("set_made", clip_ids=clips, **values))
        if not self.player.playing:
            self._listen_made()

    def _listen_made(self) -> None:
        if clips := self._made_clips():
            project = self.engine.project
            self.maker.ask(project.source(project.get_clip(clips[0])).path)

    # --- Effets sonores et console

    def _change_sounds(self, command: str, **values) -> None:
        clips = self._chosen(AUDIO, ())
        self._attempt(lambda: self.engine.run(command, clip_ids=clips, **values))

    def _strip(self, command: str, track_id: int, **values) -> None:
        self._attempt(lambda: self.engine.run(command, track_id=track_id, **values))
        self._show_project(self.engine.project)  # même si rien n'a changé
        self.mixer.show_project(self.engine.project)

    def _try_strip(self, track_id: int, values: dict) -> None:
        self._attempt(
            lambda: self._show_project(
                self.engine.preview("set_strip", track_id=track_id, **values)
            )
        )

    def _show_mixer(self, on: bool) -> None:
        self.mixer.setVisible(on)
        if on:
            self.act_nodes.setChecked(False)  # les deux prennent la même place
            self.mixer.show_project(self.engine.project)

    def _show_nodes(self, on: bool) -> None:
        self.nodes.setVisible(on)
        if on:
            self.act_mixer.setChecked(False)
            self._selected()
        else:
            self.nodes.view.choose(set())
        self._reveal()

    def _zone_shown(self, number: int) -> None:
        if self._aiming:
            self._aim("")  # la pipette appartenait à l'autre zone
        self.preview.overlay.show_zone(number)

    def _reveal(self) -> None:
        """Montre dans l'aperçu ce que prend la zone choisie, ou le masque du fond vert, si c'est
        demandé."""
        part = -self.nodes.view.viewer if not self.nodes.isHidden() else 0
        part = part or self.inspector.part_revealed
        self.preview.reveal(dict.fromkeys(self._look_targets(), part) if part else {})

    def _find_screen(self) -> None:
        """Retire le fond des clips choisis, d'après sa couleur dans l'image affichée."""
        self._go_to_chosen()
        clips = map(self.engine.project.get_clip, self._look_targets())
        seen = [picture for picture in map(self.preview.glance, clips) if picture is not None]
        color = next(filter(None, map(find_screen, seen)), None)
        if color:
            self._set_look(self.inspector.stepped({"screen": color, "subject": ""}))
        elif seen:
            self._aim("screen")
            self._say("Aucun fond de couleur vive trouvé. Cliquer dessus dans l'image.")
        elif not self.player.settled:
            self._finding = self.player.frame  # suite dans `_arrived`
        else:
            self._say("Le clip choisi n'est pas à l'image")

    def _isolate(self, model: str) -> None:
        """Détoure le sujet des clips choisis. Le montage continue pendant le calcul."""
        project = self.engine.project
        clips = [project.get_clip(i) for i in self._look_targets()]
        if clips:
            self._attempt(lambda: self.isolator.start(project, clips, model))

    def _isolated(self, clips: list[int], masks: dict[str, str]) -> None:
        """Les masques sont prêts : chaque clip toujours là reçoit celui de son fichier."""
        project, targets = self.engine.project, {}
        for clip in filter(None, map(project.find_clip, clips)):
            targets.setdefault(masks.get(project.source(clip).path, ""), []).append(clip.id)
        targets.pop("", None)
        if not targets:
            self._say("Les clips à détourer n'existent plus. Détourage abandonné.")
            return
        commands = [
            ("set_look", {"clip_ids": ids, "subject": mask, "screen": ""})
            for mask, ids in targets.items()
        ]
        self.engine.run_many(commands, "Détourer le sujet")
        self._selected()
        self._say("Détourage terminé")

    def _arrived(self) -> None:
        """Une image est là. C'est peut-être celle qui manquait à `_find_screen`."""
        waited, self._finding = self._finding, -1
        if waited == self.player.frame:
            self._find_screen()

    def _go_to_chosen(self) -> None:
        """Amène la tête de lecture sur le plus proche des clips choisis, s'ils sont ailleurs."""
        here = self.player.frame
        clips = map(self.engine.project.get_clip, self._look_targets())
        spots = [min(max(here, clip.start), clip.end - 1) for clip in clips]
        if spots and here not in spots:
            self.player.seek(min(spots, key=lambda at: abs(at - here)))

    def _aim(self, use: str) -> None:
        """Prend la pipette pour un des outils de couleur, ou la repose."""
        if use:
            self._go_to_chosen()
        self._aiming = use
        self.preview.overlay.aim(bool(use), use == "follow")
        self.inspector.show_aim(use)
        if use == "follow":
            self._say(_FRAMING)
        elif use:
            self._say(f"Cliquer dans l'image sur {_AIMS[use]}. Échap pour renoncer.")
        else:
            self._message.clearMessage()

    def _aimed(self, clip: Clip | None, spot: QPointF, more: bool) -> None:
        use = self._aiming
        self._aim("")
        if clip is None:
            self._say("Aucun clip choisi à cet endroit")
            return
        zone, tones = self.inspector.zone, self.inspector.tones
        color = self.preview.color_at(clip, self._read_by(use, clip), spot)
        if color is None:
            self._say("Rien à cet endroit")
        elif use == "curve":
            self._attempt(lambda: tones.aim(color))
        elif use == "key":
            if more:  # la pipette reste en main, pour prendre d'autres couleurs
                self._aim("key")
            self._attempt(lambda: self._take_color(clip, color, more))
        elif use == "screen":
            picked = QColor.fromRgbF(*(min(1.0, c) for c in color)).name()
            self._set_look(self.inspector.stepped({"screen": picked, "subject": ""}))
        else:
            values = dict(zip(("temperature", "tint"), neutral_balance(color), strict=True))
            self._set_look({in_zone(zone, name): round(v, 4) for name, v in values.items()})

    # --- Marionnette

    def _build_puppet(self) -> None:
        tool, hands = self.inspector.puppet, self.preview.overlay.puppet
        tool.turned.connect(self._turn_puppet)
        tool.skeleton_wanted.connect(self._pose_skeleton)
        tool.changing.connect(lambda values: self._pose_pins(values, final=False))
        tool.changed.connect(lambda values: self._pose_pins(values, final=True))
        tool.key_toggled.connect(self._toggle_key)
        tool.removed.connect(self._remove_pins)
        tool.rested.connect(self._rest_puppet)
        tool.glued.connect(self._glue_piece)
        tool.named.connect(self._name_pin)
        tool.motion_wanted.connect(self._give_motion)
        tool.motion_kept.connect(self._keep_motion)
        tool.motion_dropped.connect(motion_shelf.remove)
        self.poser = PoseRunner(self)
        self.poser.progressed.connect(tool.show_progress)
        self.poser.found.connect(self._pose_found)
        self.poser.failed.connect(self._pose_missed)
        self.inspector.puppet_cleared.connect(lambda: self._change_puppet("clear_puppet"))
        hands.trying.connect(self._try_puppet)
        hands.done.connect(self._puppet_done)
        hands.chosen.connect(self._show_puppet)

    def _puppet_clip(self) -> Clip | None:
        """L'image choisie, si elle est seule."""
        project = self.engine.project
        clips = [c for c in self._selection() if project.get_track(c.track_id).kind == VIDEO]
        return clips[0] if len(clips) == 1 and not clips[0].rig else None

    def _show_puppet(self) -> None:
        clip, hands = self._puppet_clip(), self.preview.overlay.puppet
        tool = self.inspector.puppet
        if self.inspector.zone:
            clip = None
        clip = clip and self.preview.project.find_clip(clip.id)  # tel qu'un geste le montre
        known = {pin.id for pin in clip.look.pins} if clip else set()
        kept = [number for number in hands.pins if number in known]
        if kept != hands.pins:
            hands.choose(kept)  # revient ici
            return
        tool.show_clip(clip, self.player.frame, kept)
        tool.start.setEnabled(clip is not None)
        tool.start.setToolTip("" if clip else "Choisir un seul clip d'image")

    def _turn_puppet(self, mode: str) -> None:
        if mode:
            self.player.pause()
            self._go_to_chosen()
        self.preview.overlay.show_puppet(mode)
        self.preview.overlay.setFocus()
        self._show_puppet()

    def _change_puppet(self, command: str, **values) -> None:
        if clip := self._puppet_clip():
            self._attempt(lambda: self.engine.run(command, clip_id=clip.id, **values))
            self._show_project(self.engine.project)
            self._selected()

    def _try_puppet(self, command: str, values: dict) -> None:
        self._attempt(lambda: self._show_project(self.engine.preview(command, **values)))
        self._show_puppet()

    def _puppet_done(self, command: str, values: dict) -> None:
        """Un geste fini dans l'aperçu."""
        self._attempt(lambda: self.engine.run(command, **values))
        self._show_project(self.engine.project)  # même si rien n'a changé ou en cas de refus
        if command == "add_pin":  # le suivant se reliera à lui
            pins = self.engine.project.get_clip(values["clip_id"]).look.pins
            self.preview.overlay.puppet.choose([pins[-1].id] if pins else [])
        elif command == "add_piece":
            self.inspector.puppet.turn("move")
        self._selected()

    def _pose_skeleton(self) -> None:
        """Cherche les articulations du personnage : ce qui n'est pas transparent."""
        clip = self._puppet_clip()
        seen = self.preview.glance(clip, cut=True, side=512) if clip else None
        if seen is None:
            self._say("Image pas encore affichée : réessayer")
            return
        self._framed_body = 0.0, 0.0, 1.0, 1.0
        solid = np.argwhere(seen[..., 3] > 0.5)
        if len(solid):
            (top, left), (bottom, right) = solid.min(axis=0), solid.max(axis=0) + 1
            height, width = seen.shape[:2]
            self._framed_body = left / width, top / height, right / width, bottom / height
        self._whole_body = bool(len(solid) == seen.shape[0] * seen.shape[1])
        self.poser.start(clip.id, seen)

    def _posed(self, clip_id: int, **values) -> None:
        if self.engine.project.find_clip(clip_id) is None:
            return  # supprimé pendant la recherche
        self._attempt(lambda: self.engine.run("add_skeleton", clip_id=clip_id, **values))
        self._selected()

    def _pose_found(self, clip_id: int, joints: dict) -> None:
        self._posed(clip_id, joints=joints)
        if self._whole_body:
            self._say("Personnage pas détouré : le décor se tordra avec lui")
        else:
            self._say("Squelette posé : corriger les points mal placés en les tirant")

    def _pose_missed(self, clip_id: int, reason: str) -> None:
        self._posed(clip_id, box=[float(side) for side in self._framed_body])
        self._say(f"{reason} : squelette debout posé, à placer sur les articulations")

    def _give_motion(self, name: str, repeat: bool) -> None:
        clip = self._puppet_clip()
        if clip is None:
            return
        half = self.preview.overlay._half(clip)
        self._attempt(
            lambda: self.engine.run(
                "add_motion",
                clip_id=clip.id,
                motion=BUILT.get(name) or motion_shelf.read(name),
                frame=self.player.frame,
                repeat=repeat,
                aspect=half[0] / half[1],
            )
        )
        self._selected()

    def _keep_motion(self) -> None:
        clip = self._puppet_clip()
        if clip is None:
            return
        half = self.preview.overlay._half(clip)

        def keep() -> None:
            motion = record(clip, half[0] / half[1], self.engine.project.fps)
            name, done = QInputDialog.getText(self, "Enregistrer le mouvement", "Nom du mouvement")
            if not done:
                return
            if name.strip() in BUILT:
                raise ProjectError("Un mouvement fourni porte déjà ce nom")
            motion_shelf.keep(name, motion)
            self._say("Mouvement enregistré, à donner à d'autres personnages")

        self._attempt(keep)

    def _name_pin(self, name: str) -> None:
        if len(pins := self.preview.overlay.puppet.pins) == 1:
            self._change_puppet("name_pin", pin=pins[0], name=name)

    def _pose_pins(self, values: dict[str, float], final: bool) -> None:
        """Règle les points choisis qui ont ce réglage : libres ou reliés."""
        clip = self._puppet_clip()
        if clip is None:
            return
        chosen = set(self.preview.overlay.puppet.pins)
        pins = [p for p in clip.look.pins if p.id in chosen]
        if "turn" not in values:
            pins = [p for p in pins if bool(p.parent) == ("stretch" in values)]
        moves = {"clip_id": clip.id, "values": {p.id: values for p in pins},
                 "frame": self.player.frame}  # fmt: skip
        if final:
            self._puppet_done("pose_puppet", moves)
        else:
            self._try_puppet("pose_puppet", moves)

    def _rest_puppet(self) -> None:
        if clip := self._puppet_clip():
            rest = {p.id: {"turn": 0.0, "stretch": 1.0, "x": 0.0, "y": 0.0}
                    for p in clip.look.pins}  # fmt: skip
            self._change_puppet("pose_puppet", values=rest, frame=self.player.frame)

    def _remove_pins(self) -> None:
        self._change_puppet("remove_pins", pins=list(self.preview.overlay.puppet.pins))

    def _glue_piece(self) -> None:
        clip = self._puppet_clip()
        self._change_puppet("remove_piece", index=len(clip.look.pieces) - 1)

    def _erase_part(self) -> None:
        if self.inspector.puppet.mode:
            self._remove_pins()
        else:
            self._remove_zone(self.inspector.active_zone)

    def _show_proxies(self) -> None:
        self.player.set_proxies(self.proxies.used)
        self._light.setVisible(bool(self.proxies.ready))
        self._light.setChecked(self.proxies.enabled)

    # --- Effets et suivi

    def _add_effect(self, kind: str) -> None:
        """Donne aux clips choisis un effet tout prêt. Un effet bref part de la tête de lecture."""
        _label, values, seconds = PRESETS[kind]
        if self.inspector.zone < 0:
            values = {name: value for name, value in values.items() if name != "shake"}
        values = self.inspector.stepped(values)
        if seconds:
            self._go_to_chosen()
            length = max(2, round(seconds * self.engine.project.fps))
            self._edit("pulse", self._look_targets(), length=length, **values)
        else:
            self._set_look(dict(values))

    def _clear_effects(self) -> None:
        clips = {"clip_ids": self._look_targets()}
        fields = NODE_EFFECTS if self.inspector.zone < 0 else EFFECT_FIELDS
        none = self.inspector.stepped(dict.fromkeys(fields, 0.0))
        still = {"name": list(none), "frame": self.player.frame}
        commands = [("clear_keys", clips | still), ("set_look", clips | none)]
        self.engine.run_many(commands, "Retirer les effets")
        self._selected()

    def _want_follow(self) -> None:
        """Une zone suit ce qu'elle entoure. Pour le reste, l'élément s'entoure à la souris."""
        if self._aiming == "follow":
            self._aim("")
            return
        self.player.pause()
        self._go_to_chosen()
        zone, project, frame = self.inspector.zone, self.engine.project, self.player.frame
        if not zone and all(self._followable(i) is None for i in self._under(self._look_targets())):
            self._aim("")
            self._say("Choisir ce qui doit suivre : un titre, un clip posé par-dessus ou une zone")
            return
        clip = self._zone_owner() if zone else None
        if clip and clip.look_at(frame).zone(zone).shape in ("ellipse", "rectangle"):
            self.inspector.show_aim("")
            self._attempt(
                lambda: self._start_follow(around(project, clip, zone, frame), [clip.id], zone)
            )
        else:
            self._aim("follow")

    def _zone_owner(self) -> Clip | None:
        """Le clip à l'image, parmi ceux qui ont la zone choisie."""
        targets = self._look_targets(in_zone(self.inspector.zone, "amount"))
        shown = [i for i, _picture in self.preview.layers if i in targets]
        return self.engine.project.get_clip(shown[-1]) if shown else None

    def _under(self, followers: list[int]) -> list[int]:
        """Clips à l'image qu'on peut suivre avec ceux-là, de haut en bas."""
        project, frame = self.engine.project, self.player.frame
        order = [t.id for t in project.tracks_of(VIDEO) if t.enabled]
        clips = [c for c in project.clips_at(frame) if c.track_id in order]
        clips.sort(key=lambda c: order.index(c.track_id), reverse=True)
        return [c.id for c in clips if c.id not in followers]

    def _followable(self, clip_id: int) -> Clip | None:
        project = self.engine.project
        clip = project.get_clip(clip_id)
        media = None if clip.made else project.source(clip)
        moving = media and media.has_video and not media.is_image and not media.is_sequence
        return clip if moving else None

    def _framed(self, box: QRectF) -> None:
        self._aim("")
        if box.isEmpty():
            return
        project, frame, zone = self.engine.project, self.player.frame, self.inspector.zone
        followers = self._look_targets()
        if zone:
            clip = self._zone_owner()
            followers = [clip.id] if clip else []
        else:
            touched = self.preview.overlay.touches
            below = (self._followable(i) for i in self._under(followers))
            clip = next((c for c in below if c and touched(c, box.center())), None)
        if clip is None:
            self._say("Aucun clip vidéo à suivre à cet endroit")
            return
        area = self.preview.picture_area()
        scale = project.width / area.width()
        first, last = (
            ((corner.x() - area.left()) * scale, (corner.y() - area.top()) * scale)
            for corner in (box.topLeft(), box.bottomRight())
        )

        def start() -> None:
            place = framed(project, clip, frame, first, last)
            clips = [project.get_clip(i) for i in followers]
            wanted = Request(clip.id, frame, *place, *span(project, clip, clips))
            self._start_follow(wanted, followers, zone)

        self._attempt(start)

    def _start_follow(self, wanted: Request, followers: list[int], zone: int) -> None:
        tool = self.inspector.follow
        choices = tool.size.isChecked(), tool.turn.isChecked()
        self.follower.start(Follow(self.engine.project, wanted, tuple(followers), zone, *choices))

    def _followed(self, asked: Follow, path: list[Spot]) -> None:
        """L'élément est trouvé : ce qui le suit reçoit son mouvement."""
        self.engine.run("follow", moves=asked.moves(self.engine.project, path))
        self._selected()
        lost = [i for i, spot in enumerate(path) if not spot.seen]
        if lost:
            fps = self.engine.project.fps
            at = timecode(asked.wanted.first + lost[0], fps)
            seconds = number(round(float(len(lost) / fps), 1))
            self._say(f"Suivi terminé. Élément caché ou perdu pendant {seconds} s, dès {at}.")
        else:
            self._say("Suivi terminé")

    def _take_color(self, clip: Clip, color: tuple[float, float, float], more: bool) -> None:
        """Vise une couleur avec la zone choisie, seule ou en plus des autres."""
        now = clip.look_at(self.player.frame).zone(self.inspector.zone)
        values = key_with(now, color) if more else key_around(color)
        number = self.inspector.zone
        self._set_look({in_zone(number, name): value for name, value in values.items()})

    def _read_by(self, use: str, clip: Clip) -> Look:
        """Réglages sous lesquels lire l'image : ceux qui passent avant l'outil de la pipette."""
        look, number = clip.look_at(self.player.frame), self.inspector.zone
        if number < 0:
            return replace(look, nodes=self._nodes_before(look, use))
        look = replace(look, nodes=())
        if use == "screen":
            return replace(look, **_UNGRADED, screen="", subject="")
        if use == "key" or (use == "balance" and not number):
            return replace(look, **_UNGRADED)
        neutral = _UNGRADED_ZONE if use == "balance" else self.inspector.tones.before()
        if not number:
            return replace(look, zones=(), **neutral)
        # Dans une zone, la couleur est lue comme si la zone prenait toute l'image.
        zone = look.zone(number)
        graded = {name: getattr(zone, name) for name in COLOR_FIELDS} | neutral
        before = look.zones[: look.zones.index(zone)]
        return replace(look, zones=(*before, Zone(id=number, shape="all", **graded)))

    def _nodes_before(self, look: Look, use: str) -> graph.Nodes:
        """Le graphe arrêté à ce que voit la pipette du nœud choisi."""
        node = look.zone(self.inspector.zone)
        if use in ("screen", "key"):
            return graph.shown_until(look.nodes, node.id)
        neutral = _UNGRADED_ZONE if use == "balance" else self.inspector.tones.before()
        whole = replace(node, inputs=(node.inputs[0], 0), amount=1.0, **neutral)
        return graph.shown_until(look.nodes, node.id, whole)

    def _pick(self, clip_id: int, more: bool) -> None:
        """Clic sur une image de l'aperçu. `more` l'ajoute à la sélection, ou l'en retire."""
        chosen, group = self.timeline.selection, self.engine.project.with_partners({clip_id})
        if more:
            group = chosen - group if clip_id in chosen else chosen | group
        self.timeline.select(group)

    def _place(self, clip_id: int, values: dict, final: bool) -> None:
        """Geste dans l'aperçu : les autres images choisies changent d'autant."""
        ids, command = self._chosen(VIDEO, values), "set_look"
        if set(values) <= {"x", "y", "z"}:  # un son attaché à l'un d'eux le suit déjà
            sounds = [c for c in self._selection() if c.look.placed]
            ids += [c.id for c in sounds if c.id == clip_id or c.carrier not in ids]
        if len(ids) > 1:
            look = self.engine.project.get_clip(clip_id).look_at(self.player.frame)

            def change(name: str, value: float) -> float:
                now = look.setting(name)
                if part_of(name)[1] == "rotation":  # par le plus court chemin
                    return (value - now + 180) % 360 - 180
                return value / now if name == "scale" else value - now

            command = "adjust_look"
            values = {name: change(name, value) for name, value in values.items()}
        (self._edit if final else self._try)(command, ids or [clip_id], **values)

    def _try(self, command: str, clip_ids: list[int], **values) -> None:
        """Montre un réglage en cours sans l'inscrire dans l'historique."""
        values |= {"clip_ids": clip_ids, "frame": self.player.frame}
        self._attempt(lambda: self._show_project(self.engine.preview(command, **values)))

    def _edit(self, command: str, clip_ids: list[int], **values) -> None:
        """Commande qui dépend de la tête de lecture : elle peut poser une image clé."""
        values |= {"clip_ids": clip_ids, "frame": self.player.frame}
        self._attempt(lambda: self.engine.run(command, **values))
        self._show_project(self.engine.project)  # même si rien n'a changé ou en cas de refus
        self._selected()

    def _toggle_key(self, name: str | tuple[str, ...]) -> None:
        self._edit("toggle_key", self._look_targets(name), name=name)

    def _toggle_keys(self) -> None:
        if zone := self.inspector.active_zone:
            names, targets = PLACE, self._look_targets(in_zone(zone, "amount"))
            part = self.engine.project.get_clip(targets[0]).look.zone(zone)
            if zone < 0 and part.kind != "mask":
                names = animated_together(part)
            self._toggle_key(tuple(in_zone(zone, name) for name in names))
        else:
            self._edit("toggle_keys", self._look_targets())

    def _set_key(self, values: dict, final: bool) -> None:
        clip = self.inspector.curves.clip()
        if clip is None:
            return
        values = {"clip_id": clip.id} | values
        if final:
            self._attempt(lambda: self.engine.run("set_key", **values))
            self._show_project(self.engine.project)
            self._selected()
            return

        def show() -> None:
            project = self.engine.preview("set_key", **values)
            self._show_project(project)
            chosen = self.timeline.selection
            clips = [c for c in project.clips if c.id in chosen]
            self.inspector.show_values(clips, self.player.frame)

        self._attempt(show)

    # --- Titres, transitions, séquences

    def _add_title(self) -> None:
        before = {c.id for c in self.engine.project.clips}
        videos = self.engine.project.tracks_of(VIDEO)[1:]
        self.engine.run(
            "add_title",
            start=self.player.frame,
            track_id=videos[0].id if videos else 0,
            anchored=self.timeline.anchoring,
            font=(recent() or ["Inter"])[0],
        )
        self.timeline.select({c.id for c in self.engine.project.clips} - before)
        self.inspector._choose("Image")
        self.inspector.title.edit()

    def _add_model(self) -> None:
        """Importe des objets 3D et les pose à la tête de lecture."""
        kinds = " ".join("*" + ending for ending in MODELS)
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Ajouter un objet 3D", filter=f"Objets 3D glTF ({kinds})"
        )
        self.import_files(paths)
        found = {os.path.abspath(path) for path in paths}
        ids = [m.id for m in self.engine.project.media if m.path in found]
        if ids:
            before = {c.id for c in self.engine.project.clips}
            self.append(*ids)
            self.timeline.select({c.id for c in self.engine.project.clips} - before)
            self.inspector._choose("Image")

    def _add_rig(self, kind: str) -> None:
        """Le temps des clips choisis, qui entrent dans l'espace. Sans choix, de la tête de lecture
        à la fin, pour tout ce qui s'y trouve sauf les titres."""
        project, chosen = self.engine.project, self._selection()
        videos = {t.id for t in project.tracks_of(VIDEO)}
        seen = [c for c in chosen if c.track_id in videos and c.rig in ("", "slot")]
        if seen:
            start, end = min(c.start for c in seen), max(c.end for c in seen)
        else:
            start, end = self.player.frame, project.duration
            if end <= start:
                start, end = 0, max(1, end)
            seen = [c for c in project.clips if c.track_id in videos and not c.made
                    and c.start < end and c.end > start]  # fmt: skip
        before = {c.id for c in project.clips}
        ids = [c.id for c in seen]
        self.engine.run("add_rig", kind=kind, start=start, length=end - start, seen=ids)
        self.timeline.select({c.id for c in self.engine.project.clips} - before)
        self.inspector._choose("Image")
        if kind == "camera":
            self._say("Tirer dans l'aperçu tourne autour de la scène, Maj + tirer la déplace, "
                      "la molette avance")  # fmt: skip

    def _try_title(self, clip_ids: list[int], values: dict) -> None:
        """Montre un titre pendant la frappe, sans l'inscrire dans l'historique."""
        self._attempt(
            lambda: self._show_project(
                self.engine.preview("set_title", clip_ids=clip_ids, **values)
            )
        )

    def _set_title(self, clip_ids: list[int], values: dict) -> None:
        present = {c.id for c in self.engine.project.clips}
        if present.issuperset(clip_ids):  # le clip a pu être supprimé pendant la frappe
            self._attempt(lambda: self.engine.run("set_title", clip_ids=clip_ids, **values))

    def _transition_targets(self) -> list[int]:
        """Coupes entre les clips choisis, sinon celles où ils commencent, sinon la coupe la plus
        proche de la tête de lecture."""
        project, chosen = self.engine.project, self.timeline.selection
        ends = {(c.track_id, c.end): c.id for c in project.clips}
        touching = [c for c in project.clips if (c.track_id, c.start) in ends]
        found = [c.id for c in touching if {c.id, ends[c.track_id, c.start]} <= chosen]
        found = found or [c.id for c in touching if c.id in chosen]
        if not found:
            main = [c for c in touching if c.track_id == project.main_track.id] or touching
            if not main:
                raise ProjectError("Il faut deux clips collés sur la même piste")
            found = [min(main, key=lambda c: abs(c.start - self.player.frame)).id]
        return found

    def _add_transition(self, kind: str = "") -> None:
        """Pose un effet. Sans `kind`, reprend le dernier utilisé, avec ses réglages."""
        targets = self._transition_targets()
        values = {} if kind else read_table("transition")
        if values.get("kind") not in TRANSITIONS:
            values = {"kind": kind or "dissolve"}
        try:
            if "seconds" in values:
                values["length"] = max(1, round(float(values.pop("seconds")) * self._fps))
            self.engine.run("set_transition", clip_ids=targets, **values)
        except (TypeError, ValueError):  # réglages importés d'un fichier retouché à la main
            self.engine.run("set_transition", clip_ids=targets)
        self._remember_transition(targets[0])

    def _remember_transition(self, clip_id: int) -> None:
        now = self.engine.project.get_clip(clip_id).transition
        if now:
            values = asdict(now)
            seconds = values.pop("length") / float(self._fps)
            write_table("transition", values | {"seconds": seconds})

    def _transition_menu(self, position) -> None:
        menu = QMenu(self)
        for kind, effect in TRANSITIONS.items():
            menu.addAction(
                effect.label, lambda kind=kind: self._attempt(lambda: self._add_transition(kind))
            )
        menu.exec(position)

    def _transition_values(self, values: dict) -> dict:
        values = {"clip_ids": self._look_targets()} | values
        if "seconds" in values:
            values["length"] = max(1, round(values.pop("seconds") * self._fps))
        return values

    def _try_speed(self, values: dict) -> None:
        self._attempt(lambda: self._show_project(self._run_speed(self.engine.preview, values)))

    def _set_speed(self, values: dict) -> None:
        """La tête de lecture reste sur la même image du clip, qui change de durée."""
        clip = self._speed_clip()
        self._attempt(lambda: self._run_speed(self.engine.run, values))
        after = self.engine.project.find_clip(clip.id) if clip else None
        if after and clip.start <= self.player.frame < clip.end:
            shown = clip.source_time(self.player.frame, Fraction(1))
            frames = range(after.start, after.end)
            at = bisect_left(frames, shown, key=lambda f: after.source_time(f, Fraction(1)))
            self.player.seek(min(after.end - 1, after.start + at))

    def _fill_slow(self, on: bool) -> None:
        """Calcule les images qui manquent aux ralentis choisis, ou les retire. Le montage continue
        pendant le calcul."""
        project = self.engine.project
        clips = [project.get_clip(i) for i in self._look_targets()]
        if on:
            self.filler.start(project, [c for c in clips if between.suits(project, c)])
            return
        ids = [c.id for c in clips if c.look.between]
        command = "set_look", {"clip_ids": ids, "between": ""}
        self.engine.run_many([command], "Retirer les images intermédiaires")
        self._selected()

    def _filled(self, clips: list[int], made: list[list[str]]) -> None:
        """Les images sont prêtes : chaque clip toujours là reçoit les siennes."""
        commands = []
        for clip_id, (pictures, mask) in zip(clips, made, strict=True):
            if clip := self.engine.project.find_clip(clip_id):
                values = {"between": pictures}
                if mask and clip.look.subject:
                    values["subject"] = mask
                commands.append(("set_look", {"clip_ids": [clip_id], **values}))
        if not commands:
            self._say("Les clips ralentis n'existent plus. Images intermédiaires abandonnées.")
            return
        self.engine.run_many(commands, "Images intermédiaires")
        self._selected()
        self._say("Images intermédiaires en place")

    def _speed_clip(self) -> Clip | None:
        targets = self._look_targets()
        return next((c for c in self._selection() if c.id in targets), None)

    def _run_speed(self, run, values: dict):
        command = "set_speed_curve" if "points" in values else "set_speed"
        values = values | {"clip_ids": self._look_targets(), "ripple": self.timeline.ripple}
        return run(command, **values)

    def _seek_in_clip(self, at: int) -> None:
        if clip := self._speed_clip():
            self.player.seek(clip.start + at)

    def _try_transition(self, values: dict) -> None:
        values = self._transition_values(values)
        self._attempt(lambda: self._show_project(self.engine.preview("set_transition", **values)))

    def _set_transition(self, values: dict) -> None:
        values = self._transition_values(values)
        self._attempt(lambda: self.engine.run("set_transition", **values))
        self._remember_transition(values["clip_ids"][0])
        self._show_project(self.engine.project)
        self._selected()

    def _spread_transition(self) -> None:
        """Copie la transition du clip choisi sur toutes les coupes de sa piste."""
        project = self.engine.project
        clip = project.get_clip(self._look_targets()[0])
        ends = {c.end for c in project.clips if c.track_id == clip.track_id}
        ids = [c.id for c in project.clips if c.track_id == clip.track_id and c.start in ends]
        self.engine.run("set_transition", clip_ids=ids, **asdict(clip.transition))

    def _nest(self) -> None:
        self.engine.run("nest", clip_ids=sorted(self.timeline.selection))

    def _open_clip(self, clip_id: int) -> None:
        project = self.engine.project
        clip = project.get_clip(clip_id)
        if clip.title:
            self.timeline.select({clip_id})
            self.inspector._choose("Image")
            self.inspector.title.edit()
        elif effect_of(project, clip):
            self._open_effect(clip_id)
        elif project.source(clip).is_sequence:
            self._open_sequence(clip.media_id)

    # --- Effets enregistrés

    def _connect_effects(self) -> None:
        panel, worn = self.effects, self.inspector.worn
        panel.wanted.connect(lambda path: self._attempt(lambda: self._put_effect(path)))
        panel.creating.connect(lambda: self._attempt(self._keep_effect))
        panel.failed.connect(self._say)
        panel.changed.connect(self._know_effects)
        self.keeper.kept.connect(self._effect_kept)
        self.keeper.failed.connect(self._say)
        self.timeline.dressed.connect(self._dressed)
        worn.turning.connect(
            lambda ids, knob, value: self._try_effect("turn_knob", ids, knob=knob, value=value)
        )
        worn.turned.connect(
            lambda ids, knob, value: self._edit_effect("turn_knob", ids, knob=knob, value=value)
        )
        worn.pacing.connect(lambda ids, pace: self._try_effect("fit_effects", ids, pace=pace))
        worn.paced.connect(lambda ids, pace: self._edit_effect("fit_effects", ids, pace=pace))
        worn.fitted.connect(lambda ids: self._edit_effect("fit_effects", ids))
        worn.opened.connect(self._open_effect)
        worn.updated.connect(lambda clip: self._attempt(lambda: self._update_effect(clip)))
        worn.dropped.connect(self._drop_effects)
        panel.refresh()

    def _know_effects(self) -> None:
        self.inspector.known_effects = {e.source for e in self.effects.effects}
        self.inspector.show_worn()

    def _try_effect(self, command: str, clip_ids: list[int], **values) -> None:
        self._attempt(
            lambda: self._show_project(self.engine.preview(command, clip_ids=clip_ids, **values))
        )

    def _edit_effect(self, command: str, clip_ids: list[int], **values) -> None:
        self._attempt(lambda: self.engine.run(command, clip_ids=clip_ids, **values))
        self._show_project(self.engine.project)  # même si rien n'a changé ou en cas de refus
        self._selected()

    def _put_effect(self, path: str) -> None:
        """Pose un effet sur les clips choisis, sinon sur celui que montre la tête de lecture."""
        project, frame = self.engine.project, self.player.frame
        videos = {t.id for t in project.tracks_of(VIDEO)}
        chosen = [c for c in self._selection() if c.track_id in videos and not c.rig]
        found = content(path)
        slot = reusable.has_slot(reusable.scene_of(found))
        if not chosen and slot:
            line = project.on_track(project.main_track.id)
            chosen = [c for c in line if c.start <= frame < c.end]
            if not chosen:
                raise ProjectError("Choisir d'abord les clips qui reçoivent l'effet")
        before = {c.id for c in project.clips}
        ids = [c.id for c in chosen]
        self.engine.run("add_effect", content=found, name=Path(path).stem, clip_ids=ids,
                        start=frame)  # fmt: skip
        self._dressed(before)

    def _dressed(self, before: set[int]) -> None:
        """Choisit ce qu'un effet vient de poser, et montre ses réglages."""
        new = {c.id for c in self.engine.project.clips} - before
        if new:
            self.timeline.select(new)
            self.inspector._choose("Effets")

    def _drop_effects(self, clip_ids: list[int]) -> None:
        self._attempt(lambda: self.engine.run("drop_effects", clip_ids=clip_ids))

    def _open_effect(self, clip_id: int) -> None:
        def show() -> None:
            self.engine.run("own_effects", clip_ids=[clip_id])
            self._open_sequence(self.engine.project.get_clip(clip_id).media_id)
            if not any(c.look.space or c.rig in ("camera", "light")
                       for c in self.engine.project.clips):  # fmt: skip
                self._look_freely(False)  # rien n'y est dans l'espace

        self._attempt(show)

    def _keep_effect(self) -> None:
        """Enregistre comme effet les clips choisis, ou la scène ouverte si rien n'est choisi."""
        project, clips, scene = self.engine.project, self._selection(), self._in_scene()
        whole = scene and self.left_tabs["Scène"].isChecked()
        if whole or (scene and not clips):
            clips, wanted = list(project.clips), {"scene_id": scene}
            name = project.get_media(scene).name
        else:
            if not clips:
                raise ProjectError("Choisir les clips qui font l'effet")
            wanted, name = {"clip_ids": [c.id for c in clips]}, ""
        found = reusable.gather(project, **wanted)
        offered = candidates(project, clips, found["numbers"], FIELDS)
        dialog = EffectDialog(self, found, offered, name, [e.name for e in self.effects.effects])
        if not dialog.exec():
            return
        path = effect_file.place(dialog.name.text())
        there = next((e for e in self.effects.effects if e.name.casefold() == path.stem.casefold()),
                     None)  # fmt: skip
        source = there.source if there else effect_file.new_source()
        self.keeper.keep(dialog.content(source), there.path if there else path)
        self._say("Enregistrement de l'effet…")

    def _update_effect(self, clip_id: int) -> None:
        """L'effet enregistré devient ce que porte ce clip."""
        project = self.engine.project
        media = effect_of(project, project.get_clip(clip_id))
        found = reusable.gather(project, scene_id=media.id)
        del found["numbers"]
        saved = self.effects.find(media.effect.source)
        path = saved.path if saved else effect_file.free(media.name)
        self.keeper.keep(found, path)
        self._say("Enregistrement de l'effet…")

    def _effect_kept(self, path: str) -> None:
        self.effects.refresh(path)
        self._say(f"Effet « {Path(path).stem} » enregistré dans « Mes effets »")

    # --- Scènes 3D

    def _connect_scene(self) -> None:
        panel, overlay = self.elements, self.preview.overlay
        self._view_shown, self._free = 0, {}  # la vue libre de chaque scène
        self._last_scene = 0
        self._views = view_switch()
        self._views.setParent(self.preview)
        self._views.move(16, 16)
        self._views.adjustSize()
        self._views.hide()
        self._views.buttons[0].clicked.connect(lambda: self._look_freely(True))
        self._views.buttons[1].clicked.connect(lambda: self._look_freely(False))
        overlay.camera_wanted.connect(lambda: self._look_freely(False))
        panel.added.connect(lambda kind: self._attempt(lambda: self._add_element(kind)))
        panel.chosen.connect(self.timeline.select)
        panel.spreading.connect(
            lambda values: self._attempt(
                lambda: self._show_project(self.engine.preview("spread_depth", **values))
            )
        )
        panel.spread.connect(
            lambda values: self._attempt(lambda: self.engine.run("spread_depth", **values))
        )
        panel.faded.connect(
            lambda ids, near: self._attempt(
                lambda: self.engine.run("set_look", clip_ids=ids, near=near)
            )
        )
        panel.crossed.connect(lambda: self._attempt(self._cross_scene))
        panel.opened.connect(
            lambda i: self._open_sequence(i) if i else self._attempt(self._new_scene)
        )
        panel.renamed.connect(self._rename_media)
        panel.kept.connect(lambda: self._attempt(self._keep_effect))

    def _in_scene(self) -> int:
        """Le numéro de la scène ouverte, ou 0."""
        project = self.engine.project
        inside = project.current
        return inside if inside and project.get_media(inside).is_scene else 0

    def _show_scene(self, scene: int) -> None:
        """Montre ou cache ce qui ne sert que dans une scène."""
        if scene == self._view_shown:
            return
        before, self._view_shown = self._view_shown, scene
        self.left_tabs["Scène"].setVisible(bool(scene))
        self._views.setVisible(bool(scene))
        placeable = bool(scene) and not self.engine.project.get_media(scene).effect
        self._place_button.setVisible(placeable)  # un effet est déjà dans le montage
        if scene:
            self._last_scene = scene
            if not before:
                self.left_tabs["Scène"].click()
        elif self.left_tabs["Scène"].isChecked():
            self.left_tabs["Médias"].click()
        self._look_freely(bool(scene) and self._views.buttons[0].isChecked())

    def _look_freely(self, on: bool) -> None:
        scene = self._in_scene()
        if on and scene and scene not in self._free:
            self._free[scene] = FreeView(self.engine.project)
        if scene:
            self._views.buttons[0 if on else 1].setChecked(True)
        self.preview.look_freely(self._free[scene] if on and scene else None)

    def _frame_scene(self) -> None:
        """Recule la vue libre jusqu'à voir toute la scène."""
        if self.preview.free:
            self.preview.free.fit(self.engine.project)
            self.preview.refresh()

    def _enter_scene(self) -> None:
        scenes = [m.id for m in self.engine.project.media if m.is_scene and not m.effect]
        if self._in_scene():
            return
        if scenes:
            self._open_sequence(self._last_scene if self._last_scene in scenes else scenes[-1])
        else:
            self._new_scene()

    def _new_scene(self) -> None:
        self.engine.run("add_scene")
        self._open_sequence(self.engine.project.media[-1].id)

    def _add_layers(self, media_ids: list[int]) -> None:
        before = {c.id for c in self.engine.project.clips}
        self.engine.run("add_layers", media_ids=media_ids)
        self._select_new(before)

    def _select_new(self, before: set[int]) -> None:
        self.timeline.select({c.id for c in self.engine.project.clips} - before)
        self._frame_scene()

    def _add_element(self, kind: str) -> None:
        project = self.engine.project
        before = {c.id for c in project.clips}
        if kind == "pictures":
            paths, _ = QFileDialog.getOpenFileNames(self, "Ajouter des images ou des vidéos")
            self._add_scene_files(paths)
        elif kind == "slot":
            self.engine.run("add_slot")
            self._select_new(before)
        elif kind == "title":
            self._add_title()
            self._frame_scene()
        elif kind == "model":
            self._add_model()
        elif kind == "sound":
            paths, _ = QFileDialog.getOpenFileNames(self, "Poser des sons dans la scène")
            self._add_sources(paths)
        else:
            start, length = 0, max(1, project.duration)
            self.engine.run("add_rig", kind=kind, start=start, length=length, seen=[])
            self._select_new(before)

    def _add_scene_files(self, paths: list[str]) -> None:
        self.import_files(paths)
        found = {os.path.abspath(path): i for i, path in enumerate(paths)}
        media = [m for m in self.engine.project.media if m.path in found and m.has_video]
        if media:
            media.sort(key=lambda m: found[m.path])
            self._add_layers([m.id for m in media])

    def _add_sources(self, paths: list[str]) -> None:
        """Pose des sons dans l'espace, à la tête de lecture."""
        self.import_files(paths)
        found = {os.path.abspath(path) for path in paths}
        ids = [m.id for m in self.engine.project.media if m.path in found and m.has_audio]
        if ids:
            before = {c.id for c in self.engine.project.clips}
            self.engine.run("add_sources", media_ids=ids, start=self.player.frame)
            self._select_new(before)
            self.inspector._choose("Son")

    def _carry(self, to: int) -> None:
        ids = [c.id for c in self._selection() if c.look.placed]
        self._attempt(lambda: self.engine.run("carry_sounds", clip_ids=ids, to=to))

    def _cross_scene(self) -> None:
        project = self.engine.project
        camera = project.rigs_at(self.player.frame)[0]
        if camera is None:
            raise ProjectError("Il n'y a pas de caméra à cet instant")
        self.engine.run("cross_scene", clip_id=camera.id)
        self.timeline.select({camera.id})
        self._frame_scene()
        self.player.seek(camera.start)

    def _place_scene(self) -> None:
        scene = self._in_scene()
        self._open_sequence(0)
        before = {c.id for c in self.engine.project.clips}
        self.append(scene)
        new = [c for c in self.engine.project.clips if c.id not in before]
        self.timeline.select({c.id for c in new})
        self.timeline.zoom_to_fit()
        if new:
            self.player.seek(min(c.start for c in new))
        if any(c.rig == "slot" for c in self.engine.project.opened(scene).clips):
            self._say(
                "Pour remplir l'emplacement vidéo : clic droit sur un clip du montage, "
                "puis « Filmer dans une scène »"
            )

    def _offer_scenes(self, menu: QMenu, clips: list[Clip]) -> None:
        """Montrer des clips dans une scène, ou les en sortir."""
        project = self.engine.project
        videos = {t.id for t in project.tracks_of(VIDEO)}
        shots = [c for c in clips if c.track_id in videos and c.rig in ("", "slot")]
        worn = [c.id for c in shots if effect_of(project, c)]
        filmed = [c.id for c in shots if c.fill and c.id not in worn]
        if shots:
            menu.addAction("Enregistrer comme effet…", lambda: self._attempt(self._keep_effect))
        if worn:
            menu.addAction("Ouvrir l'effet", lambda: self._open_effect(worn[0]))
            menu.addAction("Retirer l'effet", lambda: self._drop_effects(worn))
        elif filmed:
            clip = project.get_clip(filmed[0])
            menu.addAction("Ouvrir la scène", lambda: self._open_sequence(clip.media_id))
            menu.addAction(
                "Ouvrir la vidéo filmée dans la scène", lambda: self._open_sequence(clip.fill)
            )
            menu.addAction(
                "Sortir la vidéo de la scène",
                lambda: self._attempt(lambda: self.engine.run("unfilm", clip_ids=filmed)),
            )
        elif shots and not any(c.rig for c in shots):
            scenes = [
                m
                for m in project.media
                if m.is_scene
                and not m.effect
                and m.id != project.current
                and any(c.rig == "slot" for c in project.opened(m.id).clips)
            ]
            offered = menu.addMenu("Filmer dans une scène")
            offered.setEnabled(bool(scenes))
            for media in scenes:
                offered.addAction(
                    media.name, lambda i=media.id: self._attempt(lambda: self._film(i))
                )

    def _film(self, scene: int) -> None:
        clips = [c.id for c in self._selection()]
        before = {c.id for c in self.engine.project.clips}
        self.engine.run("film", clip_ids=clips, scene_id=scene)
        self.timeline.select({c.id for c in self.engine.project.clips} - before)

    def _open_sequence(self, sequence_id: int) -> None:
        def show() -> None:
            self.engine.run("open_sequence", sequence_id=sequence_id)
            self.player.seek(0)
            self.timeline.zoom_to_fit()

        self._attempt(show)

    def _rename_media(self, media_id: int) -> None:
        name, done = QInputDialog.getText(
            self, "Renommer", "Nom", text=self.engine.project.get_media(media_id).name
        )
        if done:
            self._attempt(lambda: self.engine.run("rename_media", media_id=media_id, name=name))

    def append(self, *media_ids: int) -> None:
        """Les vidéos vont à la suite du montage ; les photos et les sons, à la tête de lecture."""
        project, commands = self.engine.project, []
        if self._in_scene():
            layers = [i for i in media_ids if project.get_media(i).has_video]
            media_ids = [i for i in media_ids if i not in layers]
            if layers:
                self._attempt(lambda: self._add_layers(layers))
            if not media_ids:
                return
        line = project.on_track(project.main_track.id)
        groups = {None: [], VIDEO: [], AUDIO: []}  # None : à la suite
        for media in map(project.get_media, media_ids):
            film = media.has_video and not (line and media.is_image)
            groups[None if film else VIDEO if media.has_video else AUDIO].append(media.id)
        for kind, ids in groups.items():
            values = {"media_ids": ids, "anchored": self.timeline.anchoring}
            if kind and (line or groups[None]):
                tracks = project.tracks_of(kind)[1:]
                values |= {"start": self.player.frame, "track_id": tracks[0].id if tracks else 0}
            if ids:
                commands.append(("add_clips", values))
        self._attempt(lambda: self.engine.run_many(commands))
        if not project.clips:
            self.timeline.zoom_to_fit()

    def _timeline_menu(self, position) -> None:
        menu = QMenu(self)
        clips = self._selection()
        if clips:
            menu.addActions([self.act_split, self.act_left, self.act_right])
            menu.addSeparator()
            effects = menu.addMenu("Transition")
            for kind, effect in TRANSITIONS.items():
                effects.addAction(
                    effect.label,
                    lambda kind=kind: self._attempt(lambda: self._add_transition(kind)),
                )
            menu.addAction(self.act_nest)
            self._offer_scenes(menu, clips)
            self._offer_media(menu, clips)
            menu.addSeparator()
            menu.addActions([self.act_link, self.act_anchor])
            menu.addSeparator()
            menu.addActions([self.act_copy, self.act_cut, self.act_duplicate])
            menu.addActions([self.act_paste, self.act_paste_look, self.act_paste_color])
            menu.addSeparator()
            menu.addActions([self.act_delete, self.act_delete_other])
        else:
            menu.addActions([self.act_import, self.act_title, self.act_camera, self.act_light])
            menu.addActions([self.act_gap, self.act_split_all])
            menu.addActions([self.act_paste, self.act_marker])
            self._offer_clearing(menu)
            menu.addSeparator()
            menu.addActions([self.act_all, self.act_after])
            menu.addSeparator()
            menu.addActions([self.act_snap, self.act_ripple, self.act_anchoring])
        menu.exec(position)

    def _offer_media(self, menu: QMenu, clips: list[Clip]) -> None:
        """De quoi mettre une autre photo ou une autre vidéo dans ce plan, sans toucher au reste."""
        project = self.engine.project
        shots = [c for c in clips if not c.made and project.source(c).has_video]
        shots = [c for c in shots if project.get_track(c.track_id).kind == VIDEO]
        if len(shots) != 1:
            return
        [clip] = shots
        offered = menu.addMenu("Remplacer par")
        offered.addAction("Choisir un fichier…", lambda: self._replace_from_file(clip.id))
        for media in (project.get_media(i) for i in self.media.chosen()):
            if media.has_video and media.id != clip.media_id:
                offered.addAction(media.name, lambda i=media.id: self._edit_media(clip.id, i))

    def _edit_media(self, clip_id: int, media_id: int) -> None:
        self._attempt(lambda: self.engine.run("replace_media", clip_id=clip_id, media_id=media_id))

    def _replace_from_file(self, clip_id: int) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Remplacer par")
        if path:
            self.import_files([path])
            path = os.path.abspath(path)
            for media in self.engine.project.media:
                if media.path == path:
                    self._edit_media(clip_id, media.id)
                    return

    def _open_settings(self) -> None:
        if self._settings is None:
            snap = "Coller l'élément déplacé aux clips, repères et tête de lecture proches"
            ripple = "Refermer le vide quand un plan de la piste principale est retiré ou raccourci"
            anchoring = (
                "Attacher un clip ajouté au-dessus au plan qu'il recouvre, qu'il suit ensuite"
            )
            editing = [
                (snap, self.act_snap),
                (ripple, self.act_ripple),
                (anchoring, self.act_anchoring),
            ]
            self._settings = SettingsWindow(
                self, self.shortcuts, self.player, editing, self.proxies
            )
            self._settings.imported.connect(self._reload_settings)
            self._settings.theme_changed.connect(self._set_theme)
            self._settings.listening_changed.connect(self._listen_with)
        self._settings.show()
        self._settings.raise_()
        self._settings.activateWindow()

    def _reload_settings(self) -> None:
        """Applique des réglages venus d'un fichier, sans redémarrer."""
        self.shortcuts.reload()
        self._set_theme(theme.saved())
        for action, name in (
            (self.act_snap, "snapping"),
            (self.act_ripple, "ripple"),
            (self.act_anchoring, "anchoring"),
        ):
            action.setChecked(QSettings().value(f"timeline/{name}", "true") == "true")
        self.media.reload_view()
        self.proxies.enable(QSettings().value("preview/proxies", "true") == "true")
        for window in (self._export, self._converter):
            if window:
                window.hide()
        self._export = self._converter = None  # rouvertes avec les nouveaux réglages

    # --- Fichiers

    def _import(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Importer des médias")
        self.import_files(paths)

    def import_files(self, paths: list[str]) -> None:
        """Ajoute des médias. Une table de couleurs va plutôt sur les clips choisis."""
        letters = [p for p in paths if p.lower().endswith(fonts.EXTENSIONS)]
        if letters:
            paths = [p for p in paths if p not in letters]
            self._attempt(lambda: self._add_fonts(letters))
        effects = [p for p in paths if p.lower().endswith(effect_file.SUFFIX)]
        if effects:
            paths = [p for p in paths if p not in effects]
            self.effects.bring(effects)
            self.left_tabs["Mes effets"].click()
        tables = [p for p in paths if p.lower().endswith(".cube")]
        if tables:
            paths = [p for p in paths if p not in tables]
            if self._selection():
                self.inspector.lut.take(tables[-1])
            else:
                self._say("Sélectionner d'abord les clips qui reçoivent la table de couleurs")
        project = self.engine.project
        known = {m.path for m in project.media}
        commands, problems = [], []
        empty = not any(s.clips for s in project.sequences)
        first = not any(m.fps for m in project.media) and empty
        for path in self._prepared(paths):
            try:
                info = probe(path)
            except ProjectError as error:
                problems.append(f"{os.path.basename(path)} : {error}")
                continue
            if info["path"] in known:
                continue
            known.add(info["path"])
            commands.append(("add_media", info))
            if "fps" in info:
                if first:  # le premier rush donne son format au projet
                    first = False
                    size = {k: max(2, info[k] // 2 * 2) for k in ("width", "height")}
                    if self._format_chosen:
                        # Le rush donne sa définition, sauf si une autre a été choisie entre-temps.
                        size = {"width": project.width, "height": project.height}
                        if (project.width, project.height) == (1080, 1920):
                            short = max(18, min(info["width"], info["height"]) // 18 * 18)
                            size = {"width": short, "height": short * 16 // 9}
                    commands.append(("set_format", {"fps": info["fps"], **size}))
        if commands:
            self._attempt(lambda: self.engine.run_many(commands, "Importer des médias"))
            videos = [i for name, i in commands if name == "add_media" and "fps" in i]
            heavy = [i for i in videos if min(i["width"], i["height"]) > HEAVY]
            if any(i["path"] not in self.proxies.ready for i in heavy):
                self._say(
                    "Vidéo lourde. Pour un aperçu plus fluide : clic droit dessus, Créer un proxy."
                )
        if problems:
            self._warn("\n\n".join(problems))

    def _prepared(self, paths: list[str]) -> list[str]:
        """Convertit d'abord les photos HEIC : à une demi-seconde chacune, un album entier figerait
        la fenêtre. Donne ce qu'il faut importer, donc rien si on y renonce."""
        new = [p for p in paths if heic.is_heic(p) and os.path.exists(p) and not heic.known(p)]
        if not new:
            return paths

        def convert(path: str) -> None:
            try:
                heic.stored(path)
            except (ProjectError, OSError):
                pass  # l'import dira pourquoi

        shown = QProgressDialog("Conversion des photos…", "Annuler", 0, len(new), self)
        shown.setWindowTitle("SimpleCut")
        shown.setWindowModality(Qt.WindowModality.WindowModal)
        shown.setMinimumDuration(400)
        with ThreadPoolExecutor(heic.ATONCE) as pool:
            jobs = [pool.submit(convert, path) for path in new]
            while not all(job.done() for job in jobs):
                shown.setValue(sum(job.done() for job in jobs))
                QApplication.processEvents()
                if shown.wasCanceled():
                    pool.shutdown(cancel_futures=True)
                    break
                time.sleep(0.02)
        given_up = shown.wasCanceled()
        shown.close()
        shown.deleteLater()
        return [] if given_up else paths

    def _add_fonts(self, paths: list[str]) -> None:
        """Garde ces polices, et donne la dernière aux titres choisis."""
        for path in paths:
            family = fonts.add(path)
        remember(family)
        if any(c.title for c in self._selection()):
            self.inspector.title.use_font(family)
        self._say(f"Police ajoutée : {family}")

    def _keep_changes(self) -> bool:
        """Propose d'enregistrer. Renvoie False s'il faut renoncer à l'action en cours."""
        self.inspector.title.flush()
        self.inspector.worn.flush()
        if self._recording:
            self._recording.stop()  # la prise en cours fait partie du projet
        if not self.engine.dirty:
            return True
        choice = QMessageBox.StandardButton
        answer = QMessageBox.question(
            self,
            "SimpleCut",
            "Enregistrer les modifications du projet ?",
            choice.Save | choice.Discard | choice.Cancel,
        )
        if answer == choice.Save:
            try:
                return self._save()
            except ProjectError as error:
                self._warn(str(error))
                return False
        return answer == choice.Discard

    def _load(self, project: Project, path: str | None) -> None:
        self._path = path
        self._format_chosen = False
        self.player.errors.clear()
        self._reported.clear()
        self.player.pause()
        self.assistant.stop()
        self.helper.clear()  # la discussion parlait d'un autre montage
        self.engine.reset(project)
        self.player.seek(0)
        self.timeline.zoom_to_fit()

    def _new(self) -> None:
        if self._keep_changes():
            self._load(Project(), None)

    def _open(self) -> None:
        if self._keep_changes():
            path, _ = QFileDialog.getOpenFileName(self, "Ouvrir un projet", "", _PROJECT_FILTER)
            if path:
                self.open_path(path)

    def open_path(self, path: str) -> None:
        try:
            project = load(path)
        except ProjectError as error:
            self._warn(str(error))
            return
        self._load(project, os.path.abspath(path))
        shelf.remember(path)

    # --- Accueil

    def open_home(self) -> None:
        if self._home is None:
            self._home = Home(
                self, self.thumbnails, self._keep_model,
                self._open_name, self._browse,
            )  # fmt: skip
            self._home.opened.connect(self._resume)
            self._home.started.connect(self._start)
            self._home.copied.connect(self._copy_model)
            self._home.updates.clicked.connect(self._open_updates)
        self._home.show()
        self._home.raise_()

    def _open_name(self) -> str | None:
        """Nom du montage ouvert, vide s'il n'en a pas encore. None s'il ne contient rien."""
        if not self.engine.project.clips:
            return None
        return Path(self._path).stem if self._path else ""

    def _browse(self) -> None:
        self._home.hide()
        self._open()

    def _resume(self, path: str) -> None:
        if path != self._path and self._keep_changes():
            self.open_path(path)

    def _start(self, kind: str) -> None:
        if not self._keep_changes():
            return
        project = Project()
        if kind == VERTICAL:
            project = replace(project, width=1080, height=1920)
        self._load(project, None)
        self._format_chosen = kind == VERTICAL

    def _copy_model(self, path: str) -> None:
        """Un nouveau montage, sans nom, avec le contenu de ce fichier."""
        if not self._keep_changes():
            return
        try:
            self._load(load(path), None)
        except ProjectError as error:
            self._warn(str(error))

    def _keep_model(self, name: str, path: str | None) -> bool:
        try:
            target = shelf.model_path(name)
            question = "Un modèle porte déjà ce nom. Le remplacer ?"
            choice = QMessageBox.StandardButton
            if target.exists():
                if QMessageBox.question(self, "SimpleCut", question) != choice.Yes:
                    return False
            target.parent.mkdir(parents=True, exist_ok=True)
            if path:
                save(load(path), target, cover=glimpse(path).cover)
            else:
                save(self.engine.project, target, cover=self._cover())
        except (ProjectError, OSError) as error:
            self._warn(str(error))
            return False
        self._say("Modèle créé. Il se trouve dans l'accueil.")
        return True

    def _cover(self) -> bytes | None:
        """L'image sous la tête de lecture, en petit. None si elle est vide ou toute noire."""
        picture = self.preview.picture()
        if picture is None or picture.isNull():
            return None
        picture = picture.scaled(
            400, 400, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        small = picture.scaled(16, 16).convertToFormat(QImage.Format.Format_Grayscale8)
        if max(bytes(small.constBits())) < 24:
            return None
        data = QBuffer()
        data.open(QBuffer.OpenModeFlag.WriteOnly)
        picture.save(data, "JPG", 85)
        return bytes(data.data())

    def _save(self) -> bool:
        return self._write(self._path) if self._path else self._save_as()

    def _save_as(self) -> bool:
        path, _ = QFileDialog.getSaveFileName(
            self, "Enregistrer le projet", self._path or "", _PROJECT_FILTER
        )
        if not path:
            return False
        return self._write(path if path.lower().endswith(".scut") else path + ".scut")

    def _write(self, path: str) -> bool:
        self.inspector.title.flush()
        self.inspector.worn.flush()
        save(self.engine.project, path, cover=self._cover())
        self._path = path
        shelf.remember(path)
        self.engine.mark_saved()
        self._refresh_title()
        if any(os.path.basename(m.path).startswith(COMING) for m in self.engine.project.media):
            self._say("Projet enregistré. Des médias arrivent encore : recommencer ensuite.")
        else:
            self._say("Projet enregistré")
        return True

    def _open_export(self) -> None:
        self.inspector.title.flush()
        self.inspector.worn.flush()
        if self._export and self._export.isVisible():
            self._export.raise_()
            return
        rushes = [m.path for m in self.engine.project.media if m.path and not m.is_made]
        base = Path(self._path or (rushes[0] if rushes else Path.home() / "SimpleCut"))
        suggestion = str(base.with_name(base.stem + "_export.mp4"))
        self._export = ExportDialog(self, self.engine.project, suggestion, self.queue)
        self._export.accepted.connect(self._open_queue)
        self._export.show()

    def _open_converter(self, paths: list[str] | None = None) -> None:
        if self._converter is None:
            self._converter = Converter(self, self.queue)
            self._converter.accepted.connect(self._open_queue)
        if not self._converter.isVisible():
            self._converter.clear()
        self._converter.show()
        self._converter.raise_()
        self._converter.add_files(paths or [])

    def _open_scripts(self) -> None:
        if self._scripts is None:
            self._scripts = ScriptWindow(self, self.runner, self._situation)
        self._scripts.show()
        self._scripts.raise_()
        self._scripts.activateWindow()

    def _open_captions(self) -> None:
        if self._captions is None:
            self._captions = SubtitleWindow(self, self.engine, self.speech)
        self._captions.show()
        self._captions.raise_()

    def _open_updates(self) -> None:
        if self._update_window is None:
            self._update_window = UpdateWindow(self, self.updates, self._restart)
        self._update_window.show()
        self._update_window.raise_()

    def _show_update(self) -> None:
        release = self.updates.release
        self._update_button.setVisible(release is not None)
        if release:
            self._update_button.setText(f"Mise à jour {release.version}")

    def _restart(self) -> bool:
        """Ferme pour mettre à jour, si rien ne s'y oppose."""
        self.restarting = self.close()
        return self.restarting

    def _open_silences(self) -> None:
        if self._silences is None:
            self._silences = SilenceWindow(self, self.engine, self.thumbnails, self._sounding)
            self._silences.marked.connect(self.timeline.mark)
            self.timeline.selection_changed.connect(self._silences.selection_changed)
        self._silences.show()
        self._silences.raise_()

    def _equalizers(self) -> tuple[list, int]:
        """Égaliseurs visibles, et la piste dont ils montrent le son. La console passe devant."""
        if curves := self.mixer.rack.equalizers:
            return curves, self.mixer.chosen
        clips = self._chosen(AUDIO, ()) if self.inspector.rack.equalizers else []
        if not clips:
            return [], 0
        return self.inspector.rack.equalizers, self.engine.project.get_clip(clips[0]).track_id

    def _listen_with(self, mode: str) -> None:
        QSettings().setValue("listening", mode)
        self.player.listening = mode
        self.inspector.show_listening(mode, self.player.played)

    def _open_recorder(self) -> None:
        if self._recording is None:
            self._recording = RecordWindow(self, self.engine, self.player, self._takes_folder)
            self._recording.marked.connect(self.timeline.mark)
        self._recording.show()
        self._recording.raise_()

    def _takes_folder(self) -> Path:
        """À côté du projet s'il est enregistré, sinon dans le dossier de l'application."""
        folder = Path(self._path).parent if self._path else data_folder()
        return folder / "Enregistrements"

    def _open_rhythm(self) -> None:
        self._open_sound_window(RhythmWindow)

    def _open_react(self) -> None:
        self._open_sound_window(ReactWindow)

    def _open_sound_window(self, kind: type) -> None:
        window = next((w for w in self._rhythms if type(w) is kind), None)
        if window is None:
            window = kind(self, self.engine, self.ear, self._selection)
            self._rhythms.append(window)
            self.timeline.selection_changed.connect(window.selection_changed)
            if kind is RhythmWindow:
                window.marked.connect(self.timeline.mark)
        window.show()
        window.raise_()

    def _sounding(self) -> list[Clip]:
        """Plans sonores de la sélection, ou à défaut de toute la piste principale."""
        project = self.engine.project
        main = [c for c in project.clips if c.track_id == project.main_track.id]
        found = {}
        for clip in self._selection() or main:
            for part in (clip, *project.partners(clip)):
                if project.get_track(part.track_id).kind == AUDIO and project.source(part).path:
                    found[part.id] = part
        return list(found.values())

    def _situation(self) -> tuple[list[int], int, str]:
        """Ce qu'un script doit savoir en plus du projet."""
        folder = os.path.dirname(self._path) if self._path else ""
        return sorted(self.timeline.selection), self.player.frame, folder

    def _script_applied(self, selection: list[int], frame: int) -> None:
        self.timeline.select(set(selection))
        if frame != self.player.frame:
            self.player.seek(frame)

    def _open_queue(self) -> None:
        if self._queue_window is None:
            self._queue_window = QueueWindow(self, self.queue)
        self._queue_window.show()
        self._queue_window.raise_()

    def _open_servers(self) -> None:
        if self._servers is None:
            self._servers = ServersWindow(self, self.lending)
            self._servers.changed.connect(self.inspector.screen.refresh_servers)
        self._servers.show()
        self._servers.raise_()

    def _open_cowork(self) -> None:
        self.inspector.title.flush()
        self.inspector.worn.flush()
        if self._cowork_window is None:
            self._cowork_window = CoworkWindow(
                self, self.cowork, self.lending, self._open_servers,
                lambda: Path(self._path).stem if self._path else "Sans titre", self._keep_changes,
            )  # fmt: skip
        self._cowork_window.show()
        self._cowork_window.raise_()

    def _joined(self, session, mine: bool) -> None:
        """Le montage partagé prend la place de celui qui était ouvert."""
        if not mine:
            self._load(session.room.project, None)
            self.engine.mark_dirty()
        self._say(f"Montage partagé : {session.name}")

    def _show_others(self) -> None:
        self.timeline.show_others(self.cowork.places())
        count = len(self.cowork.people) + 1
        self._people_button.setText(str(count) if self.cowork.session else "")

    def _show_queue_progress(self) -> None:
        text = f"{self.queue.progress * 100:.0f} %" if self.queue.busy else ""
        self._queue_button.setText(text)

    def offer_recovery(self) -> bool:
        """Vrai si un travail est récupéré."""
        question = "SimpleCut ne s'est pas fermé normalement. Récupérer le travail non enregistré ?"
        for path in self.recovery.abandoned():
            try:
                project, original = self.recovery.read(path)
            except ProjectError:
                continue
            choice = QMessageBox.StandardButton
            if QMessageBox.question(self, "SimpleCut", question) == choice.Yes:
                self._load(project, original)
                self.engine.mark_dirty()
                self.recovery.write()  # la nouvelle copie existe avant de supprimer l'ancienne
                self._refresh_title()
                path.unlink(missing_ok=True)
                return True
            break  # une seule proposition par démarrage, la plus récente
        return False

    def _set_theme(self, name: str) -> None:
        QSettings().setValue("theme", name)
        theme.apply(QApplication.instance(), name)
        for action in self._theme_menu.actions():
            action.setChecked(action.data() == name)
        self.refresh_theme()

    def refresh_theme(self) -> None:
        for button in self.findChildren(IconButton):
            button.refresh()
        self.media.refresh_icons()
        self.preview.update()
        self.timeline.viewport().update()

    # --- Fenêtre

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        self.import_files(paths)

    def _abandon_queue(self) -> bool:
        question = "Un export est en cours. Quitter et l'annuler ?"
        choice = QMessageBox.StandardButton
        return QMessageBox.question(self, "SimpleCut", question) == choice.Yes

    def closeEvent(self, event) -> None:
        if self.queue.busy and not self._abandon_queue():
            event.ignore()
        elif self._keep_changes():
            windows = (self._export, self._converter, self._scripts, self._silences)
            windows += (self._home, self._settings)
            for window in (*windows, self._recording, *self._rhythms):
                if window:
                    window.hide()  # arrête l'estimation en cours, garde le script
            self.runner.stop()
            self.speech.stop()
            self.follower.stop()
            self.isolator.stop()
            self.filler.stop()
            self.poser.stop()
            self.proxies.stop()
            self.courier.stop()
            self.updates.stop()
            self.keeper.stop()
            self.assistant.stop()
            self.queue.close()
            self.cowork.leave()
            self.lending.stop()
            servers.settle()
            self.thumbnails.close()
            self.maker.close()
            self.ear.close()
            self.player.close()
            self.recovery.close()
            event.accept()
        else:
            event.ignore()


def create_application() -> QApplication:
    surface = QSurfaceFormat()
    surface.setVersion(3, 3)
    # Sans cela, chaque clic attend le rafraîchissement de l'écran. Windows évite les déchirures.
    surface.setSwapInterval(0)
    surface.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    QSurfaceFormat.setDefaultFormat(surface)
    if sys.platform == "win32":  # sinon la barre des tâches montre l'icône de Python
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("SimpleCut")
    app = QApplication(sys.argv[:1])
    app.setApplicationName("SimpleCut")
    app.setOrganizationName("SimpleCut")
    app.setStyle("Fusion")
    QLocale.setDefault(QLocale(QLocale.Language.French))
    translator = QTranslator(app)  # boutons des boîtes de dialogue
    if translator.load("qtbase_fr", QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)):
        app.installTranslator(translator)
    theme.apply(app, theme.saved())
    fonts.load()

    def follow_system() -> None:
        if theme.saved() == "system":
            theme.apply(app, "system")
            for window in app.topLevelWidgets():
                if isinstance(window, MainWindow):
                    window.refresh_theme()

    app.styleHints().colorSchemeChanged.connect(follow_system)
    return app


def run(path: str | None = None) -> int:
    app = create_application()
    window = MainWindow()
    window.show()
    if path:
        window.open_path(path)
    elif not window.offer_recovery() and at_start():
        window.open_home()
    window.lending.resume()
    window.updates.start()
    code = app.exec()
    if window.restarting and window.updates.after:
        window.updates.after()
    return code
