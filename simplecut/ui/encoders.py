"""Téléchargement des encodeurs x264, x265, VP8 et VP9, proposé là où ils servent."""

from __future__ import annotations

import threading

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ..core.model import ProjectError
from ..export import outside


class _Fetcher(QObject):
    """Un seul téléchargement à la fois, montré partout où il est proposé."""

    changed = Signal()

    def __init__(self):
        super().__init__()
        self.busy, self.error = False, ""

    def start(self) -> None:
        if self.busy:
            return
        self.busy, self.error = True, ""
        threading.Thread(target=self._work, daemon=True).start()
        self.changed.emit()

    def _work(self) -> None:
        try:
            outside.install()
        except (ProjectError, OSError) as error:
            self.error = str(error)
        self.busy = False
        self.changed.emit()

    def remove(self) -> None:
        try:
            outside.remove()
            self.error = ""
        except OSError:
            self.error = "Impossible de les retirer pendant un export."
        self.changed.emit()


_fetcher: _Fetcher | None = None


def fetcher() -> _Fetcher:
    global _fetcher
    _fetcher = _fetcher or _Fetcher()
    return _fetcher


class EncoderOffer(QWidget):
    """Dit si les encodeurs sont là, et les télécharge. `removable` permet aussi de les retirer."""

    changed = Signal()

    def __init__(self, removable: bool = False):
        super().__init__()
        self._removable = removable
        self.note = QLabel(objectName="quiet", wordWrap=True)
        self.button = QPushButton(clicked=self._press)
        self.button.setAutoDefault(False)
        row = QHBoxLayout()
        row.addWidget(self.button)
        row.addStretch()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.note)
        layout.addLayout(row)
        self._reason = ""
        fetcher().changed.connect(self._refresh)
        self._show()

    def explain(self, reason: str) -> None:
        """Ce que ces encodeurs changeraient ici."""
        self._reason = reason
        self._show()

    def _press(self) -> None:
        if outside.program():
            fetcher().remove()
        else:
            fetcher().start()

    def _refresh(self) -> None:
        self._show()
        self.changed.emit()

    def _show(self) -> None:
        work, here = fetcher(), outside.program() is not None
        self.button.setEnabled(not work.busy)
        self.button.setVisible(outside.separate() and (self._removable or not here))
        if work.busy:
            self.button.setText("Téléchargement en cours…")
        elif here:
            self.button.setText("Retirer x264, x265, VP8 et VP9")
        else:
            self.button.setText(f"Télécharger x264, x265, VP8 et VP9 ({outside.WEIGHT} Mo)")
        self.note.setText(work.error or self._reason)
