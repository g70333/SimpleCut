"""Caméra, lumières et clips dans l'espace, à la souris. Demande un écran et OpenGL 3.3."""

import pytest

pytest.importorskip("PySide6.QtOpenGLWidgets", exc_type=ImportError)

from conftest import pause, wait
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from test_color_ui import LEFT, look, photo, pixel, pull  # noqa: F401

from simplecut.core.model import Zone

ALT, SHIFT = Qt.KeyboardModifier.AltModifier, Qt.KeyboardModifier.ShiftModifier
NONE = Qt.KeyboardModifier.NoModifier


def rig(window, kind):
    return next(c for c in window.engine.project.clips if c.rig == kind)


def middle(window):
    return window.preview.picture_area().center()


def test_a_clip_turns_moves_and_keeps_its_handles(window, photo):  # noqa: F811
    overlay = window.preview.overlay
    pull(overlay, middle(window), middle(window) + QPointF(100, 0), ALT)
    assert look(window, photo).turn_y == pytest.approx(30, abs=1) and look(window, photo).x == 0
    clip = window.engine.project.get_clip(photo)
    corners = overlay._corners(clip)
    assert corners[3].y() - corners[0].y() > 1.2 * (corners[2].y() - corners[1].y())
    window._set_look({"z": 0.5})
    start = overlay._center(window.engine.project.get_clip(photo))
    pull(overlay, start, start + QPointF(60, 40))  # à cette profondeur aussi, il suit la souris
    clip = window.engine.project.get_clip(photo)
    gap = overlay._center(clip) - start - QPointF(60, 40)
    assert gap.manhattanLength() < 0.5
    before = overlay._knob(clip)
    pull(overlay, before, before + QPointF(80, 40))
    assert look(window, photo).rotation > 10
    window._set_look({"z": -5.0})  # derrière la caméra
    assert overlay._clips() == []


def test_the_camera_is_held_in_the_preview(window, photo):  # noqa: F811
    window.timeline.select(set())
    window.player.seek(0)
    window.act_camera.trigger()
    camera, overlay = rig(window, "camera"), window.preview.overlay
    assert window.timeline.selection == {camera.id} and look(window, photo).space
    assert window.inspector.rows["lens"][0].isVisible()
    assert not window.inspector.rows["scale"][0].isVisible()
    assert not window.inspector._tabs["Effets"].isEnabled()
    pull(overlay, middle(window), middle(window) + QPointF(100, 0))
    assert look(window, camera.id).turn_y == pytest.approx(-30, abs=1)
    pull(overlay, middle(window), middle(window) + QPointF(50, 0), SHIFT)
    assert look(window, camera.id).x < 0
    place = middle(window)
    for _ in range(3):
        event = QWheelEvent(place, overlay.mapToGlobal(place), QPoint(), QPoint(0, 120),
                            Qt.MouseButton.NoButton, NONE, Qt.ScrollPhase.NoScrollPhase,
                            False)  # fmt: skip
        QApplication.sendEvent(overlay, event)
    wait(lambda: look(window, camera.id).z == pytest.approx(0.3))
    pause(400)
    window.engine.undo()  # les trois crans d'un coup
    assert look(window, camera.id).z == 0
    QTest.mouseClick(overlay, LEFT, NONE, middle(window).toPoint())
    assert window.timeline.selection == {photo}


def test_a_light_is_dragged_and_colored(window, photo):  # noqa: F811
    window.act_light.trigger()  # la photo est choisie : elle entre dans l'espace
    light, overlay = rig(window, "light"), window.preview.overlay
    assert (
        look(window, photo).space and light.length == window.engine.project.get_clip(photo).length
    )
    assert window.inspector.rows["light_power"][0].isVisible()
    start = overlay._center(light)
    assert window.preview.picture_area().contains(start)
    pull(overlay, start, middle(window) + QPointF(60, 0))
    moved = window.engine.project.get_clip(light.id)
    assert (overlay._center(moved) - middle(window) - QPointF(60, 0)).manhattanLength() < 1
    window.inspector.light_color.picked.emit("#0000ff")
    wait(lambda: pixel(window, 250)[2] > pixel(window, 250)[0] + 15)
    window.timeline.select({photo})
    window.inspector._choose("Image")
    window.inspector.in_space.click()
    wait(lambda: pixel(window, 30)[0] > 150)


def test_a_zone_follows_a_tilted_picture(window, photo):  # noqa: F811
    window._set_look({"turn_y": 40.0, "turn_x": 20.0})
    window._add_zone("ellipse")
    window._set_look({"zone1.x": 0.3, "zone1.y": 0.2})
    overlay = window.preview.overlay
    shape = overlay._shape(window.engine.project.get_clip(photo))
    center = shape._shape.map(QPointF(0, 0))
    pull(overlay, center, center + QPointF(-30, -20))
    shape = overlay._shape(window.engine.project.get_clip(photo))
    assert (shape._shape.map(QPointF(0, 0)) - center - QPointF(-30, -20)).manhattanLength() < 1
    zone = look(window, photo).zones[0]
    assert isinstance(zone, Zone) and zone.x < 0.3
    pause(20)
    assert overlay.grab().toImage().width() > 0  # se dessine sans erreur


def test_the_pipette_reads_through_the_camera(window, photo):  # noqa: F811
    window.act_camera.trigger()
    window._set_look({"z": -0.5})
    window.timeline.select({photo})
    window.inspector._choose("Couleur")
    wait(lambda: pixel(window, 10) == (0, 0, 0))
    clip = window.engine.project.get_clip(photo)
    spot = middle(window)
    color = window.preview.color_at(clip, clip.look, spot)
    assert color[2] > color[0] + 0.3
    area = window.preview.picture_area()
    assert window.preview.color_at(clip, clip.look, area.topLeft() + QPointF(8, 8)) is None


def test_a_model_is_added_and_held(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    from test_solid import box, glb

    path = glb(tmp_path / "boite.glb", *box((1, 1, 0.1)))
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *a, **k: ([path], ""))
    window.act_model.trigger()
    clip = window.engine.project.get_clip(*window.timeline.selection)
    assert window.engine.project.source(clip).is_model and clip.look.scale == 0.6
    overlay = window.preview.overlay
    wait(lambda: overlay._volume(clip))
    window._set_look({"turn_y": 90.0})  # de profil, il se prend encore
    clip = window.engine.project.get_clip(clip.id)
    left, right = overlay._corners(clip)[:2]
    assert right.x() - left.x() > 10
    start = overlay._center(clip)
    pull(overlay, start, start + QPointF(60, 40))
    assert look(window, clip.id).x > 0.02
    media = window.engine.project.source(clip)
    wait(lambda: window.media.thumbnails.image(media, media.duration / 10))


def test_relief_is_set_in_the_title_section(window):
    window.act_title.trigger()
    title, sliders = window.inspector.title, window.inspector.title.sliders
    assert not sliders["bevel"].isVisible()
    title.changed.emit(title._clips, {"depth": 0.4})
    assert sliders["bevel"].isVisible() and sliders["metal"].isVisible()
    clip = window.engine.project.get_clip(*window.timeline.selection)
    assert title.colors["side_color"].color == clip.title.color
    wait(lambda: window.preview.overlay._volume(clip))
