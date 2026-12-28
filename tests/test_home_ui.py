"""Écran d'accueil : montages enregistrés, modèles, départs fournis."""

import os
import sqlite3
from contextlib import closing
from fractions import Fraction

import pytest

pytest.importorskip("PySide6.QtOpenGLWidgets", exc_type=ImportError)

from conftest import pause, wait, write_video
from PySide6.QtCore import QSettings
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QInputDialog, QMessageBox

from simplecut.core.storage import glimpse, load, save
from simplecut.ui import home as home_module
from simplecut.ui import shelf


@pytest.fixture
def place(window, tmp_path, monkeypatch):
    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "data"))
    monkeypatch.setattr(shelf, "usual_folders", lambda: [str(tmp_path / "Documents")])
    (tmp_path / "Documents").mkdir()
    QSettings().remove("projects")
    yield tmp_path
    QSettings().remove("projects")


def opened(window, count):
    window.act_home.trigger()
    wait(lambda: window._home.projects.count() == count)
    return window._home


def entry(home, name):
    return next(e for e in home._projects if e.name == name)


def test_saved_projects_are_found_with_their_picture(window, place):
    window.player.seek(1)
    wait(lambda: window.preview._layers)
    window._write(str(place / "un.scut"))
    save(window.engine.project, place / "Documents" / "deux.scut")  # jamais ouvert ici
    os.utime(place / "Documents" / "deux.scut", (1e9, 1e9))
    (place / "Documents" / "faux.scut").write_text("rien")
    os.utime(place / "Documents" / "faux.scut", (9e8, 9e8))
    home = opened(window, 3)
    assert home.projects.names() == ["un", "deux", "faux"]
    seen = entry(home, "un").seen
    cover = QImage.fromData(seen.cover)
    assert seen.seconds == 4 and cover.width() == 400 and 223 <= cover.height() <= 226
    assert entry(home, "deux").seen.cover is None
    assert entry(home, "deux").seen.picture[0] == window.engine.project.media[0].path
    assert entry(home, "faux").seen is None
    home.grab()
    home.search.setText("DEU")
    assert home.projects.names() == ["deux"]
    home.search.clear()
    home.project_menu(entry(home, "deux")).actions()[-1].trigger()
    wait(lambda: home.projects.names() == ["un", "faux"])
    assert (place / "Documents" / "deux.scut").exists()
    os.remove(place / "un.scut")
    home.shelf.refresh()
    wait(lambda: home.projects.names() == ["faux", "un"])  # disque débranché : il reste cité
    home.grab()


def test_a_click_opens_a_project(window, place):
    window._write(str(place / "un.scut"))
    project = window.engine.project
    window._new()
    home = opened(window, 1)
    home.projects.itemClicked.emit(home.projects.item(0))
    assert window.engine.project == project and window._path == str(place / "un.scut")
    assert not home.isVisible()
    save(project, place / "Documents" / "recent.scut")  # plus récent, mais jamais ouvert
    window._new()
    home = opened(window, 2)
    wait(lambda: home.models.count() == 3)
    assert home.models.names()[0] == "un"
    home.models.itemClicked.emit(home.models.item(0))
    assert window._path == str(place / "un.scut")


def test_a_montage_becomes_a_model(window, place, monkeypatch):
    names = iter(["Devlog", "Devlog", "Intro / devlog", ""])
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: (next(names), True))
    asked = []
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a: asked.append(1) or QMessageBox.StandardButton.No
    )
    project = window.engine.project
    window._write(str(place / "un.scut"))
    home = opened(window, 1)
    home.keep.click()
    wait(lambda: home.models.count() == 4)
    home.keep.click()
    assert asked == [1]
    home.models.itemClicked.emit(home.models.item(3))
    assert window.engine.project == project and window._path is None and not window.engine.dirty
    home = opened(window, 1)
    model = home.models.item(3).data(home_module._DATA)
    home.model_menu(model).actions()[2].trigger()
    wait(lambda: home.models.names()[3:] == ["Intro   devlog"])
    home.keep.click()  # sans nom : refusé
    assert len(os.listdir(shelf.models_folder())) == 1
    model = home.models.item(3).data(home_module._DATA)
    home.model_menu(model).actions()[1].trigger()  # le modifier ne le met pas dans la liste
    assert window._path == model.path and shelf._kept("projects/known") == [str(place / "un.scut")]


def test_vertical_stays_vertical(window, place, tmp_path):
    window.engine.mark_saved()
    window._start("vertical")
    big = write_video(tmp_path / "grand.mp4", 1, Fraction(25), (1280, 720))
    window.import_files([big])
    project = window.engine.project
    assert (project.width, project.height, project.fps) == (720, 1280, 25)
    window.engine.mark_saved()
    window._start("vertical")
    window.engine.run("set_format", fps="30", width=2160, height=3840)  # choisie à la main
    window.import_files([big])
    assert (window.engine.project.width, window.engine.project.height) == (2160, 3840)
    window.engine.mark_saved()
    window._start("empty")
    window.import_files([big])
    assert window.engine.project.width == 1280


def test_a_cover_outlives_a_save_without_one(engine, tmp_path):
    path = tmp_path / "a.scut"
    save(engine.project, path, cover=b"image")
    save(engine.project, path)
    assert glimpse(path).cover == b"image" and glimpse(path).seconds == 0
    assert load(path) == engine.project
    with closing(sqlite3.connect(path)) as db, db:  # comme un projet des premières versions
        db.execute("DROP TABLE cover")
    assert glimpse(path).cover is None


@pytest.mark.parametrize(("count", "rows"), [(1, 1), (3, 2), (6, 2), (12, 2)])
def test_every_model_can_be_reached(window, place, count, rows):
    shelf.models_folder().mkdir(parents=True)
    for i in range(count):
        save(window.engine.project, shelf.models_folder() / f"{i:02}.scut")
    window._write(str(place / "un.scut"))
    home = opened(window, 1)
    wait(lambda: home.models.count() == count + 3)
    pause(50)
    cards = home.models
    each = cards.visualItemRect(cards.item(0)).height()
    assert rows * each <= cards.height() < (rows + 0.2) * each
    last = cards.item(cards.count() - 1)
    if count < 7:  # tout est visible
        assert cards.viewport().rect().contains(cards.visualItemRect(last))
    cards.scrollToItem(last)
    assert cards.viewport().rect().contains(cards.visualItemRect(last).center())


def test_the_button_names_what_becomes_a_model(window, place):
    home = opened(window, 0)
    assert home.keep.text() == "Créer un modèle à partir du montage en cours"
    home.hide()
    window._write(str(place / "Devlog 12.scut"))
    assert opened(window, 1).keep.text() == "Créer un modèle à partir de « Devlog 12 »"
    home.hide()
    window._new()
    window.act_home.trigger()
    assert not home.keep.isVisible()
