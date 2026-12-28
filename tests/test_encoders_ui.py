"""Le téléchargement de x264, x265, VP8 et VP9, dans les paramètres et là où ils manquent."""

from pathlib import Path

import av
import pytest
from conftest import wait

from simplecut.core.model import ProjectError
from simplecut.export import outside
from simplecut.export.estimate import Guess
from simplecut.ui.encoders import fetcher


@pytest.fixture
def apart(monkeypatch):
    """Rien de téléchargé. `apart` reçoit la raison d'un échec, s'il en faut un."""
    known = av.codec.codecs_available - outside.ENCODERS | {"libopenh264"}
    monkeypatch.setattr(av.codec, "codecs_available", known)
    here, reasons = [], []

    def install():
        if reasons:
            raise ProjectError(reasons.pop())
        here.append(Path("ffmpeg"))

    monkeypatch.setattr(outside, "program", lambda: here[0] if here else None)
    monkeypatch.setattr(outside, "install", install)
    monkeypatch.setattr(outside, "remove", here.clear)
    fetcher().error = ""
    return reasons


def test_the_settings_download_and_remove_them(apart, window):
    window._open_settings()
    offer = window._settings.encoders
    assert offer.button.text().startswith("Télécharger x264")
    apart.append("Pas de connexion")
    offer.button.click()
    wait(lambda: not fetcher().busy, 5)
    wait(lambda: offer.note.text() == "Pas de connexion", 5)
    offer.button.click()
    wait(lambda: offer.button.text().startswith("Retirer"), 5)
    assert "licence GPL" in offer.note.text()
    offer.button.click()
    assert offer.button.text().startswith("Télécharger x264")


def test_the_export_offers_them_only_when_they_help(apart, window):
    window._open_export()
    dialog, form = window._export, window._export.settings

    def offered():
        return form.form.isRowVisible(form.encoders)

    form.choose("webm-vp9")
    assert offered() and "demande" in form.encoders.note.text()
    form.choose("mp4-av1")
    assert not offered()
    form.choose("mp4-h264")
    dialog._show_guess(Guess(1, 10, "h264_nvenc", False), "", True)
    assert not offered()
    dialog._show_guess(Guess(1, 10, "libopenh264", False), "", True)
    assert offered() and "plus lourd" in form.encoders.note.text()
    dialog._show_guess(None, outside.NEEDED, True)
    assert offered() and "taille" in form.encoders.note.text()
    form.choose("webm-vp9")
    form.encoders.button.click()
    wait(lambda: not offered(), 5)
