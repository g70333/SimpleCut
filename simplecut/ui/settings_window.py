"""Fenêtre des paramètres : apparence, montage, périphériques de son et raccourcis."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..core.model import ProjectError
from ..export import outside
from ..media.source import SAMPLE_RATE
from ..playback import devices
from ..playback.player import Player
from . import home, theme, updates
from .encoders import EncoderOffer
from .preferences import export_to, import_from
from .room import LISTENING
from .shortcuts import ShortcutPage, Shortcuts
from .widgets import Check, Choice

OUTPUT, MICROPHONE = "sound/output", "record/microphone"


class SettingsWindow(QDialog):
    """Chaque réglage s'applique aussitôt, et reste d'une session à l'autre."""

    imported = Signal()
    theme_changed = Signal(str)
    listening_changed = Signal(str)

    def __init__(
        self,
        parent,
        shortcuts: Shortcuts,
        player: Player,
        editing: list[tuple[str, QAction]],
        proxies,
    ):
        """`editing` : les bascules de la timeline, avec ce que chacune fait."""
        super().__init__(parent)
        self.setWindowTitle("Paramètres")
        self.resize(720, 600)
        self._player, self._proxies = player, proxies
        self.shortcuts = ShortcutPage(shortcuts)
        self.names = QListWidget(objectName="formats")
        self.names.setFixedWidth(150)
        self._pages = QStackedWidget()
        for name, page in (
            ("Général", self._general()),
            ("Montage", self._editing(editing)),
            ("Export", self._exporting()),
            ("Son", self._sound()),
            ("Raccourcis", self.shortcuts),
        ):
            self.names.addItem(name)
            self._pages.addWidget(page)
        self.names.currentRowChanged.connect(self._pages.setCurrentIndex)
        self.names.setCurrentRow(0)
        self.status = QLabel(objectName="quiet", wordWrap=True)
        buttons = QHBoxLayout()
        for text, slot in (
            ("Importer les paramètres…", self._import),
            ("Exporter les paramètres…", self._export),
        ):
            button = QPushButton(text, clicked=slot)
            button.setAutoDefault(False)
            buttons.addWidget(button)
        buttons.addWidget(self.status, 1)
        close = QPushButton("Fermer", clicked=self.accept)
        close.setAutoDefault(False)
        buttons.addWidget(close)
        body = QHBoxLayout()
        body.setSpacing(18)
        body.addWidget(self.names)
        body.addWidget(self._pages, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(12)
        layout.addLayout(body, 1)
        layout.addLayout(buttons)
        self._generation = -1
        self._watch = QTimer(self, interval=500)
        self._watch.timeout.connect(self._look)

    # --- Pages

    def _general(self) -> QWidget:
        page, form = _page()
        self.theme = Choice()
        for name, label in theme.THEMES.items():
            self.theme.addItem(label, name)
        self.theme.activated.connect(lambda _i: self.theme_changed.emit(self.theme.currentData()))
        form.addRow(QLabel("Thème", objectName="quiet"), self.theme)
        self.home = Check("Ouvrir l'accueil à chaque lancement de SimpleCut")
        self.home.toggled.connect(home.open_at_start)
        self.updates = Check("Chercher les mises à jour à chaque lancement de SimpleCut")
        self.updates.toggled.connect(updates.look_at_start)
        form.addRow(self.home)
        form.addRow(self.updates)
        return page

    def _editing(self, toggles: list[tuple[str, QAction]]) -> QWidget:
        page, form = _page()
        self.toggles: list[Check] = []
        for text, action in toggles:
            check = Check(text)
            check.setChecked(action.isChecked())
            check.toggled.connect(action.setChecked)
            action.toggled.connect(check.setChecked)
            form.addRow(check)
            self.toggles.append(check)
        self.proxies = Check("Lire des copies légères des vidéos lourdes dans l'aperçu")
        self.proxies.toggled.connect(
            lambda on: on != self._proxies.enabled and self._proxies.enable(on)
        )
        self._proxies.changed.connect(lambda: self.proxies.setChecked(self._proxies.enabled))
        form.addRow(self.proxies)
        form.addRow(QLabel("L'export lit toujours les vidéos d'origine.", objectName="quiet"))
        return page

    def _exporting(self) -> QWidget:
        page, form = _page()
        self.encoders = EncoderOffer(removable=True)
        if outside.separate():
            note = (
                "Sans carte graphique compatible, x264 fait des fichiers H.264 environ deux fois "
                "plus légers. x265, VP8 et VP9 ajoutent des formats d'export. Ils viennent de "
                "FFmpeg, un programme indépendant de SimpleCut, sous licence GPL."
            )
        else:
            note = "x264, x265, VP8 et VP9 sont déjà présents dans cette installation."
        self.encoders.explain(note)
        form.addRow(self.encoders)
        return page

    def _sound(self) -> QWidget:
        page, form = _page()
        self.output, self.microphone, self.listening = Choice(), Choice(), Choice()
        for choice in (self.output, self.microphone):
            choice.setMinimumContentsLength(24)
            choice.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            choice.setSizeAdjustPolicy(
                Choice.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
        for label, mode in LISTENING.items():
            self.listening.addItem(label, mode)
        self.output.activated.connect(lambda _i: self._send_to(self.output.currentData()))
        self.microphone.activated.connect(
            lambda _i: QSettings().setValue(MICROPHONE, self.microphone.currentData())
        )
        self.listening.activated.connect(
            lambda _i: self.listening_changed.emit(self.listening.currentData())
        )
        self.tester = QPushButton("Jouer un son d'essai", clicked=self._try_output)
        self.tester.setAutoDefault(False)
        form.addRow(QLabel("Sortie du son", objectName="quiet"), self.output)
        form.addRow("", self.tester)
        note = "Un casque ou des enceintes branchés en cours de route sont pris en compte aussitôt."
        form.addRow("", QLabel(note, objectName="quiet", wordWrap=True))
        form.addRow(QLabel("Micro", objectName="quiet"), self.microphone)
        form.addRow(QLabel("Écoute des montages surround", objectName="quiet"), self.listening)
        return page

    # --- État

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh()
        self._watch.start()

    def hideEvent(self, event) -> None:
        self._watch.stop()
        super().hideEvent(event)

    def refresh(self) -> None:
        """Montre les réglages en vigueur : ils ont pu changer ailleurs."""
        self.theme.setCurrentIndex(self.theme.findData(theme.saved()))
        self.home.setChecked(home.at_start())
        self.updates.setChecked(updates.looks_at_start())
        self.proxies.setChecked(self._proxies.enabled)
        self.listening.setCurrentIndex(self.listening.findData(self._player.listening))
        self._list_devices()

    def _look(self) -> None:
        if self._generation != devices.generation:
            self._list_devices()

    def _list_devices(self) -> None:
        self._generation = devices.generation
        outputs = [d.name for d in devices.outputs()]
        _fill(self.output, outputs, self._player.output, "Celle du système")
        inputs = [d.name for d in devices.inputs()]
        chosen = QSettings().value(MICROPHONE, "", str)
        _fill(self.microphone, inputs, chosen, "Celui du système")
        self.tester.setEnabled(bool(outputs))

    def _send_to(self, name: str) -> None:
        QSettings().setValue(OUTPUT, name)
        self._player.output = name

    def _try_output(self) -> None:
        moments = np.arange(int(SAMPLE_RATE * 0.7)) / SAMPLE_RATE
        notes = np.where(moments < 0.3, 523.25, 783.99)
        fade = np.minimum(1, np.minimum(moments, moments[::-1]) / 0.05)
        tone = 0.2 * np.sin(2 * np.pi * np.cumsum(notes) / SAMPLE_RATE) * fade
        self._player.listen(np.repeat(tone[:, None], 2, axis=1).astype(np.float32))

    # --- Copie dans un fichier

    def _export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Exporter les paramètres", "simplecut-parametres.json", "Paramètres (*.json)"
        )
        if path:
            self._try(lambda: export_to(path), "Paramètres exportés.")

    def _import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Importer des paramètres", "", "Paramètres (*.json)"
        )
        if path:
            self._try(lambda: (import_from(path), self.imported.emit()), "Paramètres importés.")
            self.refresh()

    def _try(self, action, done: str) -> None:
        try:
            action()
            self.status.setText(done)
        except ProjectError as error:
            self.status.setText(str(error))


def _page() -> tuple[QWidget, QFormLayout]:
    page = QWidget()
    form = QFormLayout(page)
    form.setContentsMargins(0, 6, 6, 0)
    form.setVerticalSpacing(12)
    form.setHorizontalSpacing(14)
    form.setLabelAlignment(Qt.AlignmentFlag.AlignVCenter)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
    return page, form


def _fill(choice: Choice, names: list[str], chosen: str, system: str) -> None:
    """Le périphérique du système, puis les autres. Un choix débranché reste, et le dit."""
    choice.clear()
    choice.addItem(f"{system} : {names[0]}" if names else "Aucun périphérique branché", "")
    for name in names:
        choice.addItem(name, name)
    if chosen and chosen not in names:
        choice.addItem(f"{chosen} (débranché)", chosen)
    choice.setCurrentIndex(max(0, choice.findData(chosen)))
