"""Onglet Sons : dossiers choisis, écoute, et pose sur la timeline, dans l'application réelle."""

import numpy as np
import pytest

pytest.importorskip("PySide6.QtOpenGLWidgets", exc_type=ImportError)

from conftest import wait
from PySide6.QtCore import QPointF, QSettings, Qt
from PySide6.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent
from PySide6.QtTest import QTest
from test_color_ui import LEFT
from test_rhythm import write_sound

from simplecut.ui.sound_library import find_sounds


@pytest.fixture
def library(window, tmp_path):
    folder = tmp_path / "Mes sons"
    (folder / "Impacts").mkdir(parents=True)
    tone = np.sin(np.arange(24000) / 20).astype(np.float32) * 0.5
    for name in ("Impacts/Boum.wav", "Impacts/clac.wav", "souffle.wav"):
        write_sound(folder / name, tone)
    (folder / "notes.txt").write_text("rien")
    (folder / "faux.wav").write_text("pas un son")
    panel = window.sounds
    window.left_tabs["Sons"].click()
    assert panel.first.isVisible() and not panel.list.isVisible()
    panel.add_folder(str(folder))
    wait(lambda: panel.list.count() == 4)
    yield panel, folder
    QSettings().remove("sounds/folders")


def pick(panel, *names):
    panel.list.clearSelection()
    for name in names:
        [item] = panel.list.findItems(name, Qt.MatchFlag.MatchExactly)
        item.setSelected(True)
        panel.list.setCurrentItem(item, panel.list.selectionModel().SelectionFlag.Select)


def names(window):
    project = window.engine.project
    sounds = [c for c in project.clips if project.source(c).name in {"Boum.wav", "clac.wav"}]
    return [(project.source(c).name, c.start) for c in sorted(sounds, key=lambda c: c.start)]


def test_folders_are_searched_and_removed(library, window):
    panel, folder = library
    panel.search.setText("impacts")  # le nom du sous-dossier compte
    assert panel.list.count() == 2
    panel.search.clear()
    write_sound(folder / "nouveau.wav", np.zeros(4800, np.float32))
    window.left_tabs["Médias"].click()
    window.left_tabs["Sons"].click()
    wait(lambda: panel.list.count() == 5)
    assert len({s.path for s in find_sounds([str(folder), str(folder / "Impacts")])}) == 5
    pick(panel, "Boum")
    [action] = [a for a in panel.menu().actions() if "Ne plus afficher" in a.text()]
    assert "Mes sons" in action.text()
    action.trigger()
    assert panel.first.isVisible() and (folder / "Impacts/Boum.wav").exists()


def test_a_click_listens_and_the_wave_stops(library, window):
    panel, _folder = library
    [item] = panel.list.findItems("Boum", Qt.MatchFlag.MatchExactly)
    QTest.mouseClick(panel.list.viewport(), LEFT, pos=panel.list.visualItemRect(item).center())
    wait(lambda: window.player._take is not None)
    assert len(panel.wave._levels) == 160 and not window.player.playing
    window.player._take._at = 100  # la carte son en a joué un peu
    panel.wave.pressed.emit()
    assert window.player._take is None
    panel.wave.pressed.emit()
    wait(lambda: window.player._take is not None)


def test_several_sounds_are_placed_in_one_step(library, window):
    panel, _folder = library
    media = len(window.engine.project.media)
    window.player.seek(20)
    pick(panel, "Boum", "clac", "faux")
    assert "3 sons" in panel.add.text()
    panel.add.click()  # le fichier illisible est laissé de côté
    (first, start), (second, after) = names(window)
    assert (first, start, second) == ("Boum.wav", 20, "clac.wav") and after > 20
    assert len(window.timeline.selection) == 2
    pick(panel, "Boum")
    panel.add.click()
    assert len(window.engine.project.media) == media + 2  # le même fichier ressert
    window.engine.undo()
    window.engine.undo()
    assert not names(window) and len(window.engine.project.media) == media


def test_sounds_are_dropped_on_the_timeline(library, window):
    panel, _folder = library
    pick(panel, "Boum", "clac")
    data, timeline = panel.list.mimeData(panel.list.selectedItems()), window.timeline
    where = QPointF(timeline._x(45), timeline.viewport().height() - 20)
    copy, none = Qt.DropAction.CopyAction, Qt.KeyboardModifier.NoModifier
    timeline.dragEnterEvent(QDragEnterEvent(where.toPoint(), copy, data, LEFT, none))
    timeline.dragMoveEvent(QDragMoveEvent(where.toPoint(), copy, data, LEFT, none))
    assert not names(window)
    timeline.dropEvent(QDropEvent(where, copy, data, LEFT, none))
    assert len(names(window)) == 2 and abs(names(window)[0][1] - 45) < 12
