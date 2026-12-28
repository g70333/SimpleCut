"""Détourage d'un sujet à la souris dans l'application réelle, avec un faux modèle."""

import pytest

pytest.importorskip("PySide6.QtOpenGLWidgets", exc_type=ImportError)

from conftest import wait
from PIL import Image
from PySide6.QtTest import QTest
from test_color_ui import LEFT, look
from test_cutout_ui import PURPLE, add, near

DARK, LIGHT = (20, 20, 30), (230, 225, 220)


@pytest.fixture
def clips(window, tmp_path, matting):
    """Un carré clair devant un fond sombre, deux fois de suite, par-dessus un décor violet."""
    Image.new("RGB", (300, 180), PURPLE).save(tmp_path / "decor.png")
    image = Image.new("RGB", (300, 180), DARK)
    image.paste(LIGHT, (100, 60, 200, 180))
    image.save(tmp_path / "sujet.png")
    window.engine.run("delete_clips", clip_ids=[c.id for c in window.engine.project.clips])
    window.import_files([str(tmp_path / "decor.png"), str(tmp_path / "sujet.png")])
    decor, subject = window.engine.project.media[-2:]
    window.append(decor.id)
    window.player.seek(0)
    found = [add(window, subject, 0), add(window, subject, 40)]
    window.timeline.select(set(found))
    window.inspector._choose("Effets")
    wait(lambda: near(window, 20, DARK))
    tool = window.inspector.screen
    tool.model.setCurrentIndex(tool.model.findData("fast"))
    QTest.mouseClick(tool.person, LEFT)
    wait(lambda: tool.subject.isVisible() and tool.subject.height() > 10)
    return found


def test_one_click_isolates_the_whole_selection(window, clips):
    tool = window.inspector.screen
    assert tool.subject.isVisible() and not tool._note.isVisible()  # tout est installé
    rows = window.inspector.rows
    assert not rows["screen_soft"][0].isVisible()
    QTest.mouseClick(tool.subject, LEFT)
    assert window.isolator.busy and tool.stop.isVisible() and not tool.subject.isVisible()
    wait(lambda: not window.isolator.busy)
    wait(lambda: near(window, 20, PURPLE) and near(window, 150, LIGHT))
    assert all(look(window, clip).subject for clip in clips)
    assert rows["screen_soft"][0].isVisible() and tool.person.isChecked()
    QTest.mouseClick(tool.matte, LEFT)
    wait(lambda: near(window, 20, (0, 0, 0)) and near(window, 150, (255, 255, 255)))
    QTest.mouseClick(tool.result, LEFT)
    window.engine.undo()  # un seul pas pour toute la sélection
    wait(lambda: near(window, 20, DARK))
    assert not any(look(window, clip).subject for clip in clips)


def test_it_can_be_stopped_and_mistakes_are_told(window, clips, monkeypatch):
    tool = window.inspector.screen
    QTest.mouseClick(tool.subject, LEFT)
    QTest.mouseClick(tool.stop, LEFT)
    assert not window.isolator.busy and tool.subject.isVisible() and not tool.stop.isVisible()
    assert not look(window, clips[0]).subject
    monkeypatch.setenv("FAKE_FAILURE", "1")
    QTest.mouseClick(tool.subject, LEFT)
    wait(lambda: not window.isolator.busy)
    assert "mémoire insuffisante" in window._message.currentMessage()
    monkeypatch.delenv("FAKE_FAILURE")
    QTest.mouseClick(tool.subject, LEFT)
    window.engine.run("delete_clips", clip_ids=clips)
    wait(lambda: not window.isolator.busy)
    assert "abandonné" in window._message.currentMessage()
