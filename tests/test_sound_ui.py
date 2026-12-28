"""Page Son et volume visé dans l'application réelle."""

import pytest

pytest.importorskip("PySide6.QtOpenGLWidgets", exc_type=ImportError)

from conftest import wait
from PySide6.QtTest import QTest
from test_color_ui import LEFT

from simplecut.export.job import Settings
from simplecut.ui.sound_page import MUSIC, VOICE


def sound(window):
    return next(c for c in window.engine.project.clips if window.engine.project.get_track(
        c.track_id).kind == "audio")  # fmt: skip


def test_voice_and_music_in_one_click(window):
    tool = window.inspector.speech
    window.timeline.select({sound(window).id})
    window.inspector._choose("Son")
    wait(lambda: tool.clear.height() > 10)
    QTest.mouseClick(tool.clear, LEFT)
    look = sound(window).look
    assert {name: getattr(look, name) for name in VOICE} == VOICE and tool.voice.isChecked()
    picture = next(c for c in window.engine.project.clips if c.id != sound(window).id)
    assert not picture.look.treated  # le son seul est réglé
    tool.voice.click()
    assert not sound(window).look.voice
    window.engine.undo()
    window.engine.undo()
    assert not sound(window).look.treated and not tool.voice.isChecked()
    QTest.mouseClick(tool.music, LEFT)
    assert sound(window).look.duck == MUSIC["duck"]
    row = window.inspector.rows["bass"][0]
    row.changed.emit("bass", 6.0)
    assert sound(window).look.bass == 6.0


def test_the_export_window_offers_a_loudness(window):
    window._open_export()
    form = window._export.settings
    form.choose("mp4-h264")
    assert form.settings().loudness == 0
    form.apply(Settings(loudness=-16.0))
    assert form.settings().loudness == -16
    form.preset.setCurrentText("YouTube 1080p")
    form._preset_chosen(form.preset.currentIndex())
    assert form.settings().loudness == -14 and form.preset.currentText() == "YouTube 1080p"
    form.choose("gif")
    assert not form.form.isRowVisible(form.loudness) and form.settings().loudness == 0
    window._export.hide()
