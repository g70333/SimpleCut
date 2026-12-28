"""Son surround dans l'application réelle : placement à la souris, écoute et export."""

import pytest

pytest.importorskip("PySide6.QtOpenGLWidgets", exc_type=ImportError)

from conftest import wait
from PySide6.QtTest import QTest
from test_color_ui import LEFT
from test_rack_ui import drag
from test_sound_ui import sound

from simplecut.core.model import AUDIO
from simplecut.ui.export import ExportDialog


def choose(combo, data):
    combo.setCurrentIndex(combo.findData(data))
    combo.activated.emit(combo.currentIndex())


@pytest.fixture
def room(window):
    window.timeline.select({sound(window).id})
    window.inspector._choose("Projet")
    choose(window.inspector.speakers, 8)
    window.inspector._choose("Son")
    wait(window.inspector.room.isVisible)
    return window.inspector.room


def at(room, angle, reach=1.0):
    return room.spot(angle, reach).toPoint()


def test_surround_is_only_shown_when_it_is_chosen(window):
    inspector = window.inspector
    window.timeline.select({sound(window).id})
    inspector._choose("Son")
    wait(inspector.rack.more.isVisible)
    assert not inspector.room.isVisible()
    inspector._choose("Projet")
    assert not inspector.tester.isVisible() and not inspector.listening.isVisible()
    choose(inspector.speakers, 6)
    assert window.engine.project.speakers == 6
    wait(inspector.tester.isVisible)
    window.engine.undo()
    assert not inspector.tester.isVisible() and inspector.speakers.currentData() == 2


def test_the_mouse_places_every_chosen_sound(window, room):
    first = sound(window)
    window.engine.run("add_clip", media_id=first.media_id, start=first.end + 30)
    tracks = {t.id for t in window.engine.project.tracks if t.kind == AUDIO}
    chosen = {c.id for c in window.engine.project.clips if c.track_id in tracks}
    assert len(chosen) == 2
    window.timeline.select(chosen)
    wait(room.isVisible)
    drag(room, at(room, 0), at(room, 92))
    looks = [window.engine.project.get_clip(c).look for c in chosen]
    assert [round(look.around) for look in looks] == [90, 90]  # l'enceinte retient le point
    assert all(look.reach == pytest.approx(1, abs=0.05) for look in looks)
    window.engine.undo()
    assert not any(window.engine.project.get_clip(c).look.around for c in chosen)
    drag(room, at(room, 0), at(room, -120, 0.5))
    look = window.engine.project.get_clip(min(chosen)).look
    assert look.around % 360 == pytest.approx(240, abs=3)
    assert look.reach == pytest.approx(0.5, abs=0.05)
    QTest.mouseDClick(room, LEFT, pos=at(room, 45, 0.4))
    look = window.engine.project.get_clip(min(chosen)).look
    assert (look.around, look.reach) == (0, 1)


def test_a_sound_turns_during_its_clip(window, room):
    window.inspector.travelled.emit({"around": [0, 360]})
    [turn] = sound(window).animations
    assert turn.name == "around" and [k.value for k in turn.keys] == [0, 360]


def test_the_console_places_a_track(window, room):
    window.act_mixer.setChecked(True)
    track = sound(window).track_id
    window.mixer.choose(track)
    wait(window.mixer.around.isVisible)
    around = window.mixer.around.room
    drag(around, at(around, 0), at(around, -92))
    assert window.engine.project.get_track(track).strip.around == pytest.approx(-90, abs=1)


def test_listening_is_chosen_here_and_speakers_can_be_tried(window, room, monkeypatch):
    inspector, tried = window.inspector, []
    monkeypatch.setattr(window.player, "listen", lambda data: tried.append(data) or None)
    inspector._choose("Projet")
    wait(inspector.tester.isVisible)
    before = window.engine.project
    choose(inspector.listening, "headphones")
    assert window.player.listening == "headphones" and window.engine.project is before
    QTest.mouseClick(inspector.tester, LEFT, pos=inspector.tester.speaker(6).toPoint())
    [data] = tried
    level = (data**2).mean(axis=0)
    assert data.shape[1] == 2 and level[0] > 2 * level[1]  # le côté gauche, au casque
    choose(inspector.listening, "auto")


def test_the_export_offers_the_voices_of_the_project(window, room, tmp_path):
    dialog = ExportDialog(window, window.engine.project, str(tmp_path / "film.mp4"), window.queue)
    form = dialog.settings
    hidden = form.speakers.view().isRowHidden
    assert form.settings().speakers == "" and not any(map(hidden, range(form.speakers.count())))
    form.speakers.setCurrentIndex(form.speakers.findData("5.1"))
    assert form.settings().channels(window.engine.project) == 6
    form.set_source(320, 180, "30", 6)
    assert hidden(form.speakers.findData("7.1")) and not hidden(form.speakers.findData("5.1"))
    dialog.close()
