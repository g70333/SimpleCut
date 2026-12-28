"""Menu « Remplacer par », dans l'application réelle."""

import pytest

pytest.importorskip("PySide6.QtOpenGLWidgets", exc_type=ImportError)

from PIL import Image
from PySide6.QtWidgets import QMenu


def test_a_picture_is_replaced_from_its_menu(window, tmp_path):
    engine = window.engine
    engine.run("delete_clips", clip_ids=[c.id for c in engine.project.clips])
    for media in engine.project.media:
        engine.run("remove_media", media_id=media.id)
    for i, color in enumerate(("red", "green")):
        Image.new("RGB", (640, 480), color).save(tmp_path / f"{i}.jpg")
    window.import_files([str(tmp_path / f"{i}.jpg") for i in range(2)])
    first, second = (m.id for m in window.engine.project.media)
    window.append(first)
    [clip] = window.engine.project.clips
    window.timeline.select({clip.id})
    row = next(i for i in range(2) if window.media.list.item(i).toolTip().endswith("1.jpg"))
    window.media.list.item(row).setSelected(True)
    menu = QMenu()
    window._offer_media(menu, window._selection())
    [offered] = [a.menu() for a in menu.actions()]
    assert [a.text() for a in offered.actions()] == ["Choisir un fichier…", "1.jpg"]
    offered.actions()[1].trigger()
    [now] = window.engine.project.clips
    assert now.media_id == second and now.length == clip.length
