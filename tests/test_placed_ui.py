"""Un son dans la Scène 3D : l'ajouter, le tirer à la souris, l'attacher, régler sa portée."""

import pytest
from conftest import wait
from PySide6.QtCore import QPointF
from test_rhythm import drums, write_sound
from test_scene_ui import clips, drag, scene  # noqa: F401

from simplecut.ui.free_view import _anchor, _Projection


@pytest.fixture
def heard(scene, tmp_path):  # noqa: F811
    """La scène, avec un son que la sélection tient."""
    data, _beats = drums(120, bars=2)
    scene._add_sources([str(write_sound(tmp_path / "pas.wav", data))])
    return scene


def sound(window):
    return next(c for c in window.engine.project.clips if c.look.placed)


def spot(window):
    return _Projection(window.preview).point(_anchor(sound(window), window.preview))


def test_an_added_sound_is_in_the_scene_and_in_its_list(heard):
    clip = sound(heard)
    assert heard.timeline.selection == {clip.id}
    names = [heard.elements.list.topLevelItem(i) for i in range(3)]
    assert "pas.wav" in [row.text(0) for row in names]
    assert clip.end <= max(c.end for c in clips(heard, "camera"))
    inspector = heard.inspector
    assert inspector._tabs["Son"].isChecked() and inspector.placed.isChecked()
    assert inspector.rows["earshot"][0].isVisible() and not inspector.rows["pan"][0].isVisible()
    heard.engine.run("set_speakers", speakers=6)
    around = inspector.sections["Son", "Autour de l'auditeur"]
    assert not around.isVisible()
    inspector.placed.click()
    assert around.isVisible()
    assert not sound_or_none(heard) and inspector.rows["pan"][0].isVisible()
    assert not inspector.rows["earshot"][0].isVisible()


def sound_or_none(window):
    return next((c for c in window.engine.project.clips if c.look.placed), None)


def test_the_mouse_moves_it_and_keys_draw_its_way(heard):
    heard._frame_scene()
    overlay, before = heard.preview.overlay, sound(heard).look
    start = spot(heard)
    drag(overlay, start, start + QPointF(60, -30))
    after = sound(heard).look
    assert (after.x, after.y, after.z) != (before.x, before.y, before.z)
    heard.inspector.key_toggled.emit(("x", "y", "z"))
    heard.player.seek(40)
    start = spot(heard)
    drag(overlay, start, start + QPointF(-80, 0))
    assert any(len(a.keys) == 2 for a in sound(heard).animations)
    overlay.grab()  # le trajet se dessine


def test_it_is_attached_from_the_inspector_and_follows(heard):
    slot = clips(heard, "slot")[0]
    choice = heard.inspector.carrier
    choice.setCurrentIndex(choice.findData(slot.id))
    choice.activated.emit(choice.currentIndex())
    project = heard.engine.project
    assert sound(heard).carrier == slot.id
    assert project.place_of(sound(heard), 0)[2] == slot.look.z
    # Choisis ensemble, ils avancent d'autant : le son ne fait pas deux fois le chemin.
    heard.timeline.select({slot.id, sound(heard).id})
    heard._place(slot.id, {"x": 0.5}, final=True)
    assert heard.engine.project.place_of(sound(heard), 0)[0] == pytest.approx(0.5)
    heard.timeline.select({sound(heard).id})
    heard.inspector.carrier.setCurrentIndex(0)
    heard.inspector.carrier.activated.emit(0)
    assert sound(heard).carrier == 0
    assert heard.engine.project.place_of(sound(heard), 0)[0] == pytest.approx(0.5)


def test_sliders_set_its_place_not_the_picture(heard):
    heard.inspector.changed.emit({"z": 2.0})
    assert sound(heard).look.z == 2.0
    heard.inspector.rows["z"][1].box.setValue(300)
    assert sound(heard).look.z == 3.0
    assert all(c.look.z != 3.0 for c in heard.engine.project.clips if not c.look.placed)
    wait(lambda: not heard.preview._stale)
