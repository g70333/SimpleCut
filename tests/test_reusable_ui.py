"""Effets enregistrés dans l'application : la fenêtre, l'onglet, le glisser et l'inspecteur."""

import pytest

pytest.importorskip("PySide6.QtOpenGLWidgets", exc_type=ImportError)

from conftest import wait
from PySide6.QtCore import QMimeData, QPointF, Qt
from PySide6.QtGui import QDragMoveEvent, QDropEvent
from PySide6.QtWidgets import QInputDialog, QMenu

from simplecut.media import effect_file
from simplecut.ui.effect_dialog import EffectDialog
from simplecut.ui.effect_library import EFFECT_MIME
from simplecut.ui.rows import Row

COPY, LEFT = Qt.DropAction.CopyAction, Qt.MouseButton.LeftButton
NONE = Qt.KeyboardModifier.NoModifier


@pytest.fixture(autouse=True)
def library(tmp_path, monkeypatch):
    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "donnees"))


def main(window):
    project = window.engine.project
    return project.on_track(project.main_track.id)


def answer(monkeypatch, name, change=lambda dialog: None):
    """Remplit la fenêtre d'enregistrement à la place de la personne."""
    seen = []

    def fill(dialog):
        dialog.name.setText(name)
        change(dialog)
        seen.append((dialog.save.text(), dialog.save.isEnabled()))
        return 1

    monkeypatch.setattr(EffectDialog, "exec", fill)
    return seen


@pytest.fixture
def saved(window, monkeypatch):
    """Un clip animé, enregistré comme effet, et deux autres clips."""
    for frame in (40, 80):
        window.engine.run("split", frame=frame)
    first = main(window)[0]
    for frame, value in ((0, 1.0), (10, 1.4), (30, 1.4), (39, 1.0)):
        window.engine.run("toggle_key", clip_ids=[first.id], name="scale", frame=frame)
        window.engine.run("set_key", clip_id=first.id, name="scale", at=frame, value=value)
    window.engine.run("set_look", clip_ids=[first.id], glow=0.5)
    window.timeline.select({first.id})

    def tick(dialog):
        for one, check, _text in dialog.lines:
            check.setChecked(one.name in ("scale", "glow"))

    answer(monkeypatch, "Pulsation", tick)
    window._keep_effect()
    wait(lambda: window.effects.effects, 30)
    return window


def drop(window, clip, sound=False):
    area, project = window.timeline, window.engine.project
    aimed = project.partners(clip)[0] if sound else clip
    top, height = area._rows(project)[aimed.track_id]
    spot = QPointF(area._x(clip.start + 10), top + height / 2)
    data = QMimeData()
    data.setData(EFFECT_MIME, window.effects.effects[0].path.encode())
    area.dragMoveEvent(QDragMoveEvent(spot.toPoint(), COPY, data, LEFT, NONE))
    area.dropEvent(QDropEvent(spot, COPY, data, LEFT, NONE))


def test_an_effect_is_saved_dropped_and_set(saved):
    window = saved
    [effect] = window.effects.effects
    assert effect.name == "Pulsation" and effect.slot and len(effect.shots) == 24
    assert window.effects.names() == ["Pulsation"]
    window.timeline.select(set())
    drop(window, main(window)[1])
    worn = main(window)[1]
    assert window.engine.project.source(worn).name == "Pulsation"
    assert window.timeline.selection >= {worn.id}
    assert window.media.names() == ["rush.mp4"]  # ses copies restent à l'écart
    section = window.inspector.worn
    assert section.isVisible() and "Pulsation" in section.fold.text()
    glow, scale = section.knobs
    assert isinstance(glow, Row) and glow.box.value() == 50 and scale.box.value() == 100
    glow.box.setValue(80)
    scale.box.setValue(200)
    scene = window.engine.project.opened(main(window)[1].media_id)
    assert scene.clips[0].look.glow == 0.8
    assert max(k.value for k in scene.clips[0].animation("scale").keys) == pytest.approx(1.8)
    section.drop.click()
    assert not window.engine.project.source(main(window)[1]).effect
    assert not section.isVisible()


def test_a_drop_goes_to_the_whole_selection(saved):
    window = saved
    second, third = main(window)[1:]
    window.timeline.select({second.id, third.id})
    drop(window, third, sound=True)
    names = [window.engine.project.source(c).name for c in main(window)]
    assert names == ["rush.mp4", "Pulsation", "Pulsation"]
    window.inspector.worn.pace.box.setValue(200)
    project = window.engine.project
    assert {project.source(c).effect.pace for c in main(window)[1:]} == {2}
    window.engine.undo()
    window.engine.undo()
    assert [window.engine.project.source(c).name for c in main(window)] == ["rush.mp4"] * 3


def test_the_effect_opens_changes_and_is_saved_again(saved):
    window = saved
    window.timeline.select({main(window)[1].id})
    window._put_effect(window.effects.effects[0].path)
    window.timeline.opened.emit(main(window)[1].id)  # double-clic
    project = window.engine.project
    assert project.current and project.get_media(project.current).name == "Pulsation"
    assert window.preview.free is None  # rien n'y est dans l'espace
    assert not window._place_button.isVisible()
    [slot] = project.clips
    window.engine.run("set_look", clip_ids=[slot.id], vignette=0.7)
    window._open_sequence(0)
    before = window.effects.effects[0]
    window.timeline.select({main(window)[1].id})
    window.inspector.worn.update_.click()
    wait(lambda: window.effects.effects[0].changed != before.changed, 30)
    assert window.effects.effects[0].source == before.source
    window.timeline.select({main(window)[2].id})
    window._put_effect(before.path)
    scene = window.engine.project.opened(main(window)[2].media_id)
    assert scene.clips[0].look.vignette == 0.7 and scene.clips[0].look.glow == 0.5


def test_a_scene_is_saved_and_replaced_by_name(saved, monkeypatch):
    window = saved
    window._new_scene()
    window.engine.run("add_slot")
    seen = answer(monkeypatch, "pulsation")
    source = window.effects.effects[0].source
    changed = window.effects.effects[0].changed
    window.elements.keep.click()
    assert seen == [("Remplacer", True)]
    wait(lambda: window.effects.effects[0].changed != changed, 30)
    assert [e.source for e in window.effects.effects] == [source]


def test_the_list_renames_sends_and_removes(saved, tmp_path, monkeypatch):
    window, panel = saved, saved.effects
    window.left_tabs["Mes effets"].click()
    panel.list.setCurrentRow(0)
    texts = [a.text() for a in panel.menu().actions() if a.text()]
    assert texts[0] == "Appliquer aux clips choisis" and len(texts) == 5
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Battement", True))
    panel._rename(panel.chosen())
    wait(lambda: panel.names() == ["Battement"])
    copy = tmp_path / "à envoyer.scfx"
    effect_file.give(panel.effects[0].path, copy)
    panel.remove(panel.effects[0])
    wait(lambda: not panel.effects)
    assert panel.pages.currentIndex() == 0
    window.import_files([str(copy)])  # déposé dans la fenêtre
    wait(lambda: panel.names() == ["à envoyer"])


def test_the_clip_menu_offers_it(saved):
    window = saved
    menu = QMenu()
    window._offer_scenes(menu, window._selection())
    texts = [a.text() for a in menu.actions()]
    assert "Enregistrer comme effet…" in texts and "Ouvrir l'effet" not in texts
    window._put_effect(window.effects.effects[0].path)
    menu = QMenu()
    window._offer_scenes(menu, window._selection())
    texts = [a.text() for a in menu.actions()]
    assert "Ouvrir l'effet" in texts and "Retirer l'effet" in texts
