"""Choix d'une police à la souris dans l'application réelle."""

import shutil
from pathlib import Path

import pytest

pytest.importorskip("PySide6.QtOpenGLWidgets", exc_type=ImportError)

from conftest import wait
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from test_color_ui import LEFT

from simplecut.media import fonts
from simplecut.ui.font_picker import _FAMILY, recent

FOLDER = Path(fonts.__file__).parent.parent / "fonts"


@pytest.fixture
def section(window, tmp_path, monkeypatch):
    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "data"))
    fonts.families.cache_clear()
    window._add_title()
    section = window.inspector.title
    wait(lambda: section.font.height() > 10)
    yield section
    fonts.families.cache_clear()


def title(window):
    return next(c.title for c in window.engine.project.clips if c.title)


def shown(window):
    """Le titre que montre l'aperçu, qui peut n'être qu'un essai."""
    return next(c.title for c in window.preview._project.clips if c.title)


def test_a_font_is_tried_then_chosen(window, section):
    assert title(window).font == section.font.family == "Inter"
    QTest.mouseClick(section.font, LEFT)
    picker = section.font.list
    assert picker.isVisible() and picker.names.currentItem().data(_FAMILY) == "Inter"
    label = window.engine.undo_label
    QTest.keyClicks(picker.search, "bang")
    assert picker.names.currentItem().data(_FAMILY) == "Bangers"
    assert shown(window).font == "Bangers" and title(window).font == "Inter"
    picker.close()  # renoncer rend la police d'avant
    assert shown(window).font == "Inter" and window.engine.undo_label == label
    QTest.mouseClick(section.font, LEFT)
    QTest.keyClicks(picker.search, "bang")
    QTest.keyClick(picker.search, Qt.Key.Key_Return)
    assert not picker.isVisible()
    assert title(window).font == "Bangers" and title(window).weight == 400  # pas de faux gras
    assert section.font.family == "Bangers" and recent() == ["Bangers"]
    window._add_title()
    assert [c.title.font for c in window.engine.project.clips if c.title] == ["Bangers"] * 2


def test_arrows_skip_the_headings(window, section):
    QTest.mouseClick(section.font, LEFT)
    picker = section.font.list
    seen = []
    for _ in range(30):
        QTest.keyClick(picker.search, Qt.Key.Key_Down)
        seen.append(picker.names.currentItem().data(_FAMILY))
    assert all(seen) and shown(window).font == seen[-1]
    picker.close()


def test_style_buttons(window, section):
    section.use_font("Montserrat")
    section.weight.setCurrentIndex(section.weight.findData(900))
    section.weight.activated.emit(section.weight.currentIndex())
    QTest.mouseClick(section.upper, LEFT)
    now = title(window)
    assert (now.font, now.weight, now.bold, now.upper) == ("Montserrat", 900, True, True)
    section.sliders["spacing"].changed.emit("spacing", 0.1)
    assert title(window).spacing == 0.1


def test_a_dropped_font_goes_to_the_title(window, section, tmp_path):
    path = tmp_path / "x.ttf"
    shutil.copy(next(FOLDER.glob("creepster/*.ttf")), path)
    window.import_files([str(path)])
    assert title(window).font == "Creepster" and "Creepster" in fonts.families()["Ajoutées"]
    window.engine.run(
        "set_title",
        clip_ids=[c.id for c in window.engine.project.clips if c.title],
        font="Police Inconnue",
    )
    assert "n'est pas sur ce PC" in section.font.toolTip()
