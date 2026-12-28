"""Sons fabriqués des anciens projets : réglages dans l'inspecteur, et écoute."""

import pillow_heif
import pytest
from PIL import Image

pytest.importorskip("PySide6.QtOpenGLWidgets", exc_type=ImportError)

from conftest import wait

from simplecut.core.made import read_recipe


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "data"))


def made(window):
    project = window.engine.project
    return [c for c in project.clips if project.source(c).is_made]


def told(window, clip):
    return read_recipe(window.engine.project.source(clip).path)


def place(window, kind):
    window.engine.run("add_made", kind=kind)
    window.timeline.select({made(window)[0].id})


def test_a_made_sound_is_set_in_the_inspector(window, monkeypatch):
    heard = []
    monkeypatch.setattr(window.player, "listen", heard.append)
    place(window, "riser")
    window.inspector._choose("Son")
    box, section = window.inspector.made, window.inspector.sections["Son", "Son fabriqué"]
    wait(lambda: box.isVisible())
    assert box.choice.currentText() == "Montée"
    box.rows["length"].changed.emit("length", 2.0)
    [clip] = made(window)
    assert told(window, clip)[1]["length"] == 2 and clip.length == 60
    wait(lambda: heard)
    box.choice.setCurrentIndex(box.choice.findData("boom"))
    box.choice.activated.emit(box.choice.currentIndex())
    assert told(window, made(window)[0])[0] == "boom" and "body" in box.rows
    box.rows["body"].changed.emit("body", 0.1)
    box.reset.click()
    assert told(window, made(window)[0])[1]["body"] == 0.8
    real = next(c for c in window.engine.project.clips if c.id not in {c.id for c in made(window)})
    window.timeline.select(window.engine.project.with_partners({real.id}))
    wait(lambda: not section.isVisible())


def test_listening_gives_way_to_the_montage(window):
    place(window, "riser")
    window._listen_made()
    wait(lambda: window.player._take is not None)
    assert not window.player.playing
    window._toggle_play()  # la barre d'espace fait d'abord taire le son
    assert window.player._take is None and not window.player.playing
    window._listen_made()
    wait(lambda: window.player._take is not None)
    window.player.play()
    assert window.player._take is None and window.player.playing
    window.player.pause()


@pytest.mark.skipif(not pillow_heif.libheif_info()["HEIF"], reason="HEIC lu mais pas écrit ici")
def test_an_album_of_heic_photos_is_imported(window, tmp_path, monkeypatch):
    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "data"))
    paths = []
    for i in range(6):
        paths.append(str(tmp_path / f"IMG_{i}.heic"))
        pillow_heif.from_pillow(Image.new("RGB", (640, 480), (40 * i, 0, 0))).save(paths[-1])
    before = len(window.engine.project.media)
    window.import_files(paths)
    added = window.engine.project.media[before:]
    assert [m.path for m in added] == paths and all(m.is_image for m in added)
