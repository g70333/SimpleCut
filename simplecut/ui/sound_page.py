"""Page Son de l'inspecteur : ce qui s'ajoute aux curseurs."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from .widgets import Check

VOICE = {"voice": True, "low_cut": 80.0, "denoise": 0.4, "compress": 0.5, "treble": 2.0}
MUSIC = {"voice": False, "duck": 12.0}


class SpeechTool(QWidget):
    """Deux réglages tout prêts, et quel clip est la voix."""

    changed = Signal(dict)

    def __init__(self):
        super().__init__()
        self.clear = _button("Voix claire", lambda: self.changed.emit(dict(VOICE)))
        self.clear.setToolTip("Graves coupés, bruit réduit, niveau égalisé, aigus un peu relevés")
        self.music = _button("Musique de fond", lambda: self.changed.emit(dict(MUSIC)))
        self.music.setToolTip("Baisse toute seule quand une voix parle, puis remonte")
        self.voice = Check("C'est une voix")
        self.voice.setToolTip(
            "Les musiques de fond baissent sous les clips cochés. Si aucun ne l'est, elles baissent"
            " sous tous les autres sons"
        )
        self.voice.clicked.connect(lambda on: self.changed.emit({"voice": on}))
        buttons = QHBoxLayout()
        buttons.addWidget(self.clear)
        buttons.addWidget(self.music)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 2)
        column.addLayout(buttons)
        column.addWidget(self.voice)

    def show_voice(self, on: bool) -> None:
        self.voice.setChecked(on)


def _button(text: str, use) -> QPushButton:
    button = QPushButton(text)
    button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    button.clicked.connect(use)
    return button
