"""Suivi à la souris dans l'application réelle. Demande un écran et OpenGL 3.3."""

import math

import pytest

pytest.importorskip("PySide6.QtOpenGLWidgets", exc_type=ImportError)

from conftest import wait
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest
from test_color_ui import LEFT, pull
from test_motion import COUNT, HEIGHT, WIDTH, film, in_image, truth  # noqa: F401

from simplecut.ui.app import _FRAMING


@pytest.fixture
def scene(window, film):  # noqa: F811
    """Le film, un titre par-dessus, et la page Effets, sur l'image 20."""
    engine = window.engine
    engine.run("delete_clips", clip_ids=[c.id for c in engine.project.clips])
    window.import_files([film])
    window.append(engine.project.media[-1].id)
    engine.run("set_format", fps="30", width=WIDTH, height=HEIGHT)
    engine.run("add_title", text="Ici", start=0, length=COUNT)
    clip = next(c for c in engine.project.clips if not c.title)
    title = next(c for c in engine.project.clips if c.title)
    window.player.seek(20)
    window.timeline.select({title.id})
    window.inspector._choose("Effets")
    wait(lambda: any(i == clip.id for i, _ in window.preview.layers) and window.player.settled)
    return clip.id, title.id


def spot(window, i, dx=0.0, dy=0.0):
    """Position sur l'aperçu du centre de l'objet de l'image `i`."""
    x, y, *_ = truth(i)
    area = window.preview.picture_area()
    scale = area.width() / WIDTH
    return (area.topLeft() + QPointF(x + dx, y + dy) * scale).toPoint()


def surround(window, i):
    overlay = window.preview.overlay
    pull(overlay, spot(window, i, -28, -28), spot(window, i, 28, 28))


def place(window, clip_id, i):
    look = window.engine.project.get_clip(clip_id).look_at(i)
    return look.x * WIDTH, look.y * HEIGHT


def test_a_title_is_attached_by_drawing_a_rectangle(window, scene):
    clip, title = scene
    tool, said = window.inspector.follow, []
    window._say = said.append
    assert tool.start.text() == "Suivre un élément"
    QTest.mouseClick(tool.start, LEFT)
    assert tool.start.isChecked() and said[-1] == _FRAMING
    surround(window, 20)
    assert not tool.start.isChecked() and window.follower.busy and tool.stop.isVisible()
    wait(lambda: not window.follower.busy)
    assert said[-1] == "Suivi terminé" and tool.start.isVisible()
    assert window.engine.undo_label == "Suivre un mouvement"
    for i in (0, 40, COUNT - 1):
        x, y = place(window, title, i)
        away = truth(i)[0] - truth(20)[0], truth(i)[1] - truth(20)[1]
        size, turn = truth(i)[2] / truth(20)[2], truth(i)[3] - truth(20)[3]
        # Le titre est au centre du cadre : il tourne et s'éloigne avec l'objet.
        dx, dy = WIDTH / 2 - truth(20)[0], HEIGHT / 2 - truth(20)[1]
        c, s = math.cos(turn) * size, math.sin(turn) * size
        assert x == pytest.approx(away[0] + c * dx - s * dy - dx, abs=3)
        assert y == pytest.approx(away[1] + s * dx + c * dy - dy, abs=3)
    window.act_undo.trigger()
    assert not window.engine.project.get_clip(title).animations


def test_every_chosen_clip_follows_and_can_be_released(window, scene):
    clip, title = scene
    window.engine.run("add_title", text="Là", start=10, length=20)
    other = next(c.id for c in window.engine.project.clips if c.title and c.id != title)
    window.timeline.select({title, other})
    tool = window.inspector.follow
    tool.size.setChecked(False)
    tool.turn.setChecked(False)
    QTest.mouseClick(tool.start, LEFT)
    QTest.mouseClick(window.preview.overlay, LEFT, pos=spot(window, 20))  # un simple clic
    wait(lambda: not window.follower.busy)
    for clip_id in (title, other):
        found = window.engine.project.get_clip(clip_id)
        assert {a.name for a in found.animations} == {"x", "y"}
        assert place(window, clip_id, 28)[0] - place(window, clip_id, 12)[0] == pytest.approx(
            truth(28)[0] - truth(12)[0], abs=2
        )
    here = place(window, title, 20)
    window.inspector._unfollow()
    assert not any(window.engine.project.get_clip(i).animations for i in scene)
    assert place(window, title, 0) == pytest.approx(here)


def test_a_zone_keeps_what_it_surrounds(window, scene):
    clip, _title = scene
    window.timeline.select({clip})
    x, y = in_image(20)
    window._new_zone([clip], {"shape": "ellipse", "x": x * HEIGHT / WIDTH, "y": y,
                              "width": 0.15, "height": 0.26, "blur": 0.5})  # fmt: skip
    tool = window.inspector.follow
    assert tool.start.text() == "Suivre ce que la zone entoure"
    QTest.mouseClick(tool.start, LEFT)
    wait(lambda: not window.follower.busy)
    zone, (x, y) = window.engine.project.get_clip(clip).look_at(50).zone(1), in_image(50)
    assert (zone.x * WIDTH / HEIGHT, zone.y) == pytest.approx((x, y), abs=0.01)
    window._set_look(window.inspector._named({"shape": "all"}))
    assert window.inspector.sections["Effets", "Suivi"].isHidden()


def test_giving_up_and_mistakes(window, scene):
    clip, title = scene
    tool, said = window.inspector.follow, []
    window._say = said.append
    QTest.mouseClick(tool.start, LEFT)
    QTest.keyClick(window, Qt.Key.Key_Escape)
    assert not tool.start.isChecked() and not window.preview.overlay.aiming
    QTest.mouseClick(tool.start, LEFT)
    QTest.mouseClick(window.preview.overlay, Qt.MouseButton.RightButton, pos=QPoint(50, 50))
    assert not tool.start.isChecked() and not window.follower.busy
    window.timeline.select({clip, title})  # rien d'autre à suivre
    QTest.mouseClick(tool.start, LEFT)
    assert "Choisir ce qui doit suivre" in said[-1] and not tool.start.isChecked()
    window.timeline.select({title})
    QTest.mouseClick(tool.start, LEFT)
    surround(window, 20)
    QTest.mouseClick(tool.stop, LEFT)
    assert not window.follower.busy and tool.start.isVisible()
    QTest.mouseClick(tool.start, LEFT)
    surround(window, 20)
    window.engine.run("delete_clips", clip_ids=[clip])
    wait(lambda: not window.follower.busy)
    assert "abandonné" in said[-1]
    assert not window.engine.project.get_clip(title).animations
