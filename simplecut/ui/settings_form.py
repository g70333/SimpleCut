"""Choix du format et de ses réglages, commun à l'export et au convertisseur."""

from __future__ import annotations

from dataclasses import asdict, replace

from PySide6.QtCore import QSettings, Qt, Signal
from PySide6.QtWidgets import (
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..core.model import MAX_SIZE, ProjectError
from ..export import outside
from ..export.formats import CARDS, FORMATS, FRAME_RATES, RESOLUTIONS, Format, output_size
from ..export.job import SPEAKERS, Settings
from ..export.presets import PRESETS
from .encoders import EncoderOffer
from .estimator import rate_text
from .icons import IconButton
from .preferences import read_table, write_table
from .servers import ServerChoice
from .widgets import Check, Choice

_QUALITIES = {"Maximale": "max", "Haute": "high", "Standard": "standard", "Légère": "light"}
_KEY = Qt.ItemDataRole.UserRole


_LOUDNESS = {
    "Celui du montage": 0,
    "YouTube, Twitch (-14 LUFS)": -14,
    "Podcast (-16 LUFS)": -16,
    "Télévision (-23 LUFS)": -23,
}


_SPEAKERS = {
    "Comme le projet": "",
    "Surround 7.1": "7.1",
    "Surround 5.1": "5.1",
    "Stéréo": "stereo",
    "Stéréo pour casque, tout autour": "headphones",
}


class SettingsForm(QWidget):
    """Formats à gauche, réglages à droite. `side` accueille ce qu'une fenêtre ajoute dessous."""

    changed = Signal()

    def __init__(self, same: str):
        super().__init__()
        self._source: tuple[int, int, str] | None = None
        self._voices = 2  # voies du son d'origine
        self.search = QLineEdit(placeholderText="Rechercher un format", clearButtonEnabled=True)
        self.search.textChanged.connect(self._list_formats)
        self.formats = QListWidget(objectName="formats")
        self.formats.currentItemChanged.connect(self._format_changed)
        left = QVBoxLayout()
        left.addWidget(self.search)
        left.addWidget(self.formats, 1)

        self.preset = Choice()
        self.preset.activated.connect(self._preset_chosen)
        self._keep = IconButton("save", "Enregistrer ces réglages")
        self._keep.clicked.connect(self._keep_preset)
        self._forget = IconButton("trash", "Supprimer ce préréglage")
        self._forget.clicked.connect(self._forget_preset)
        presets = QHBoxLayout()
        presets.addWidget(self.preset, 1)
        presets.addWidget(self._keep)
        presets.addWidget(self._forget)

        self.size, self.rate, self.quality = Choice(), Choice(), Choice()
        self.size.addItem(same, 0)
        for name, side in RESOLUTIONS.items():
            self.size.addItem(name, side)
        self.size.addItem("Personnalisée", -1)
        self.custom = QSpinBox(minimum=2, maximum=MAX_SIZE, value=1080, suffix=" px")
        self.custom.setToolTip("Petit côté de l'image")
        self._size_row = QHBoxLayout()
        self._size_row.addWidget(self.size, 1)
        self._size_row.addWidget(self.custom)
        self.rate.addItem(same, "")
        for rate in FRAME_RATES:
            self.rate.addItem(rate_text(str(rate)), str(rate))
        for name, key in _QUALITIES.items():
            self.quality.addItem(name, key)
        self.quality.setCurrentText("Standard")
        self.loudness = Choice()
        for name, level in _LOUDNESS.items():
            self.loudness.addItem(name, level)
        self.loudness.setToolTip(
            "Mesure tout le montage, puis règle son volume. Les crêtes sont retenues"
        )
        self.speakers = Choice()
        for name, layout in _SPEAKERS.items():
            self.speakers.addItem(name, layout)
        self.hardware = Check("Utiliser la carte graphique si possible", checked=True)
        self.alpha = Check("Garder le fond transparent")
        self.summary = QLabel(objectName="quiet", wordWrap=True)
        self._refused = False
        self._encoder = ""  # celui que l'estimation a trouvé pour les réglages en cours
        self.encoders = EncoderOffer()
        self.encoders.changed.connect(self.refresh)
        for signal in (
            self.size.currentIndexChanged,
            self.custom.valueChanged,
            self.rate.currentIndexChanged,
            self.quality.currentIndexChanged,
            self.loudness.currentIndexChanged,
            self.speakers.currentIndexChanged,
            self.hardware.toggled,
            self.alpha.toggled,
        ):
            signal.connect(self.refresh)
        self.form = QFormLayout()
        self.form.setVerticalSpacing(10)
        self.form.addRow("Préréglage", presets)
        self.form.addRow("Définition", self._size_row)
        self.form.addRow("Cadence", self.rate)
        self.form.addRow("Qualité", self.quality)
        self.form.addRow("Son", self.speakers)
        self.form.addRow("Volume", self.loudness)
        self.form.addRow("", self.hardware)
        self.form.addRow("", self.alpha)
        self.form.addRow("", self.summary)
        self.form.addRow("", self.encoders)
        self.server = ServerChoice()
        self.server.changed.connect(self.changed)
        self.form.addRow("Calculer sur", self.server)
        self.side = QVBoxLayout()
        self.side.addLayout(self.form)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(18)
        layout.addLayout(left, 2)
        layout.addLayout(self.side, 3)

        self._chosen = QSettings().value("export/format", "mp4-h264")
        if self._chosen not in FORMATS:
            self._chosen = "mp4-h264"
        self._list_presets()
        self._list_formats()

    # --- Formats

    @property
    def kind(self) -> Format:
        return FORMATS[self._chosen]

    def choose(self, key: str) -> None:
        self._chosen = key
        self._list_formats()

    def set_source(self, width: int, height: int, fps: str, voices: int = 2) -> None:
        """Taille, cadence et voies du son d'origine, pour annoncer celles du résultat."""
        self._source, self._voices = (width, height, fps), voices
        for index, layout in enumerate(_SPEAKERS.values()):
            self.speakers.view().setRowHidden(index, SPEAKERS[layout] > voices)
        self.refresh()

    def _list_formats(self) -> None:
        words = self.search.text().casefold().split()
        self.formats.blockSignals(True)
        self.formats.clear()
        group = None
        for kind in FORMATS.values():
            text = f"{kind.group} {kind.label} {kind.extension}".casefold()
            if not all(word in text for word in words):
                continue
            if kind.group != group:
                group = kind.group
                title = QListWidgetItem(group)
                title.setFlags(Qt.ItemFlag.NoItemFlags)
                self.formats.addItem(title)
            item = QListWidgetItem(kind.label)
            item.setData(_KEY, kind.key)
            self.formats.addItem(item)
            if kind.key == self._chosen:
                self.formats.setCurrentItem(item)
        self.formats.blockSignals(False)
        self.refresh()

    def _format_changed(self, item: QListWidgetItem | None) -> None:
        if item and item.data(_KEY):
            self._chosen = item.data(_KEY)
            self.refresh()

    # --- Réglages

    def _short_side(self) -> int:
        side = self.size.currentData()
        return self.custom.value() if side == -1 else side

    def settings(self) -> Settings:
        """Réglages choisis. Peut lever `ProjectError`, par exemple si la cadence est trop haute."""
        kind = self.kind
        moving = bool(kind.encoders)
        return Settings(
            format=self._chosen,
            quality=self.quality.currentData() if kind.adjustable else "standard",
            short_side=self._short_side() if moving else 0,
            fps=self.rate.currentData() if moving else "",
            hardware=self.hardware.isChecked(),
            alpha=self.alpha.isChecked() and kind.alpha_pixels is not None,
            loudness=self.loudness.currentData() if kind.audio else 0,
            speakers=self.speakers.currentData() if kind.audio else "",
        )

    def add_text(self, name: str) -> QLabel:
        """Ajoute une ligne de texte. Son nom reste en face de la première ligne affichée."""
        text = QLabel(wordWrap=True)
        self.form.addRow(QLabel(name, alignment=Qt.AlignmentFlag.AlignTop), text)
        return text

    def apply(self, settings: Settings) -> None:
        self.blockSignals(True)
        side = self.size.findData(settings.short_side)
        self.size.setCurrentIndex(side if side >= 0 else self.size.findData(-1))
        if side < 0:
            self.custom.setValue(settings.short_side)
        self.rate.setCurrentIndex(max(0, self.rate.findData(settings.fps)))
        self.quality.setCurrentIndex(self.quality.findData(settings.quality))
        self.loudness.setCurrentIndex(max(0, self.loudness.findData(settings.loudness)))
        self.speakers.setCurrentIndex(max(0, self.speakers.findData(settings.speakers)))
        self.hardware.setChecked(settings.hardware)
        self.alpha.setChecked(settings.alpha)
        self.search.clear()
        self.blockSignals(False)
        self.choose(settings.format)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.server.refresh()
        self.form.setRowVisible(self.server, self.server.useful)

    def refresh(self) -> None:
        """Ne montre que les réglages qui ont un effet sur le format choisi."""
        kind = self.kind
        moving = bool(kind.encoders)
        for field, shown in (
            (self._size_row, moving),
            (self.rate, moving),
            (self.quality, kind.adjustable),
            (self.loudness, kind.audio is not None),
            (self.speakers, kind.audio is not None and self._voices > 2),
            (self.hardware, any(e in CARDS for e in kind.encoders)),
            (self.alpha, kind.alpha_pixels is not None),
        ):
            self.form.setRowVisible(field, shown)
        self.custom.setVisible(moving and self.size.currentData() == -1)
        lines, side = [], self._short_side()
        if moving and self._source:
            width, height, fps = self._source
            width, height = output_size(width, height, side)
            lines.append(f"{width}×{height}, {rate_text(self.rate.currentData() or fps)}")
            side = min(width, height)
        if moving and side > 4320:
            lines.append("Très grande image : export lent et gourmand en mémoire.")
        voices = SPEAKERS[self.speakers.currentData()] or self._voices
        if kind.audio and kind.voices < min(voices, self._voices):
            most = "au 5.1" if kind.voices == 6 else "à la stéréo"
            lines.append(f"Le son de ce format s'arrête {most}.")
        if kind.images:
            lines.append("Une vidéo donne un dossier d'images numérotées.")
        self.summary.setText("\n".join(lines))
        self.form.setRowVisible(self.summary, bool(lines))
        self._offer_encoders()
        self._show_preset()
        self.changed.emit()

    def encoded_by(self, encoder: str, refused: bool = False) -> None:
        """`refused` : aucun encodeur présent n'accepte les réglages en cours."""
        if encoder or refused:
            self._encoder, self._refused = encoder, refused
            self._offer_encoders()

    def _offer_encoders(self) -> None:
        """Propose x264 et les autres quand ils manquent, ou feraient des fichiers plus légers."""
        kind = self.kind
        if kind.missing:
            reason = "Ce format demande des encodeurs à télécharger."
        elif self._refused:
            reason = "À cette taille, ce format demande des encodeurs à télécharger."
        elif self._encoder in kind.encoders[-1:] and self._encoder == "libopenh264":
            reason = (
                "Sans carte graphique compatible, le fichier est environ deux fois plus lourd "
                "qu'avec x264."
            )
        else:
            reason = ""
        shown = bool(reason) and any(map(outside.wanted, kind.encoders))
        if shown:
            self.encoders.explain(reason)
        self.form.setRowVisible(self.encoders, shown)

    # --- Préréglages

    def _own(self) -> dict[str, Settings]:
        own = {}
        for name, values in read_table("export/presets").items():
            try:
                own[name] = Settings(**values)
            except (ProjectError, TypeError):
                continue  # format absent de cette machine, ou venu d'une autre version
        return own

    def _write_own(self, own: dict[str, Settings]) -> None:
        write_table("export/presets", {name: asdict(s) for name, s in own.items()})
        self._list_presets()

    def _list_presets(self) -> None:
        self._presets = PRESETS | self._own()
        self.preset.clear()
        self.preset.addItem("Réglages libres")
        self.preset.addItems(list(self._presets))
        self._show_preset()

    def _show_preset(self) -> None:
        """Le nom affiché suit les réglages : il disparaît dès qu'on en change un."""
        try:
            now = replace(self.settings(), hardware=True)
        except ProjectError:
            now = None
        same = [name for name, s in self._presets.items() if replace(s, hardware=True) == now]
        name = same[-1] if same else ""
        self.preset.setCurrentIndex(max(0, self.preset.findText(name)) if name else 0)
        self._keep.setEnabled(not name)
        self._forget.setVisible(bool(name) and name not in PRESETS)

    def _preset_chosen(self, index: int) -> None:
        if index:
            self.apply(self._presets[self.preset.itemText(index)])

    def _keep_preset(self) -> None:
        name, done = QInputDialog.getText(self, "Nouveau préréglage", "Nom")
        name = name.strip()
        if done and name and name not in PRESETS:
            self._write_own(self._own() | {name: self.settings()})

    def _forget_preset(self) -> None:
        own = self._own()
        own.pop(self.preset.currentText(), None)
        self._write_own(own)
