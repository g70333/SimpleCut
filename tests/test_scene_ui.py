"""Onglet Scène 3D : créer, remplir, répartir, tourner autour, et revenir au montage."""

import pytest
from conftest import pause, wait
from PIL import Image
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest

from simplecut.ui.free_view import _anchor, _Projection

LEFT, RIGHT = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton


@pytest.fixture
def scene(window, tmp_path):
    """Une scène de trois photos transparentes d'un côté et d'un emplacement vidéo."""
    window._modes.buttons[1].click()
    paths = []
    for i, color in enumerate(("red", "lime", "blue")):
        path, picture = tmp_path / f"{i}.png", Image.new("RGBA", (320, 180))
        picture.paste(color, (0, 0, 160, 180))
        picture.save(path)
        paths.append(str(path))
    window._add_scene_files(paths)
    window._add_element("slot")
    wait(lambda: len(window.preview.layers) == 4)
    return window


def rows(tree):
    group = next(
        tree.topLevelItem(i)
        for i in range(tree.topLevelItemCount())
        if tree.topLevelItem(i).childCount()
    )
    return group, [group.child(i) for i in range(group.childCount())]


def drag(overlay, start, end, button=LEFT):
    start, end = (p.toPoint() if isinstance(p, QPointF) else p for p in (start, end))
    QTest.mousePress(overlay, button, pos=start)
    for part in (0.5, 1):
        QTest.mouseMove(overlay, start + (end - start) * part)
        pause(5)
    QTest.mouseRelease(overlay, button, pos=end)


def clips(window, *kinds):
    return [c for c in window.engine.project.clips if c.rig in kinds]


def test_the_tab_opens_a_scene_and_goes_back(window):
    assert not window.left_tabs["Scène"].isVisible()
    window._modes.buttons[1].click()
    first = window._in_scene()
    assert first and window.left_tabs["Scène"].isVisible() and window.preview.free
    assert window._place_button.isVisible() and not window._back.isVisible()
    window._modes.buttons[0].click()
    assert not window._in_scene() and window.preview.free is None
    assert not window.left_tabs["Scène"].isVisible() and window.left_tabs["Médias"].isChecked()
    window._modes.buttons[1].click()
    assert window._in_scene() == first  # elle n'en crée pas une autre
    window.elements.opened.emit(0)
    assert window._in_scene() not in (0, first)
    window.engine.undo()


def test_the_list_follows_the_selection(scene):
    group, found = rows(scene.elements.list)
    assert group.text(1) == "3" and [r.text(1) for r in found] == ["0 %", "50 %", "100 %"]
    scene.elements.list.clearSelection()
    group.setSelected(True)
    assert scene.timeline.selection == {c.id for c in clips(scene, "")}
    group, found = rows(scene.elements.list)
    assert all(r.isSelected() for r in found)
    slot = clips(scene, "slot")[0].id
    scene.timeline.select({slot})
    assert [r.text(0) for r in scene.elements.list.selectedItems()] == ["Emplacement vidéo"]


def test_layers_are_spread_and_crossed(scene):
    panel = scene.elements
    scene.timeline.select(set())
    panel.gap.box.setValue(200)
    assert [c.look.z for c in clips(scene, "", "slot")] == [0, 2, 4, 6]
    panel.order.setCurrentText("Au hasard")
    panel.apply.click()
    assert clips(scene, "slot")[0].look.z == 6  # il reste au fond
    assert panel.fade.isChecked()
    panel.fade.click()
    assert not any(c.look.near for c in clips(scene, "", "slot"))
    panel.cross.click()
    [camera] = clips(scene, "camera")
    assert camera.look_at(0).z == pytest.approx(0, abs=1e-6)
    assert camera.look_at(camera.end - 1).z == 6
    pause(30)  # le trajet se dessine
    scene.engine.undo()
    assert not clips(scene, "camera")[0].animations


def test_the_free_view_turns_and_moves_things(scene):
    overlay, free = scene.preview.overlay, scene.preview.free
    scene.timeline.select(set())
    center, start = QPoint(overlay.width() // 2, overlay.height() // 2), free.turn_y
    before = scene.engine.project
    drag(overlay, center, center + QPoint(60, 0))
    assert free.turn_y == pytest.approx(start + 18)
    target = free.target.copy()
    drag(overlay, center, center + QPoint(40, 0), RIGHT)
    assert (free.target != target).any() and scene.engine.project is before
    # De côté, tirer la caméra change sa profondeur et sa hauteur, pas sa place horizontale.
    free.turn_x, free.turn_y = 0.0, 90.0
    scene._frame_scene()
    [camera] = clips(scene, "camera")
    spot = _Projection(scene.preview).point(_anchor(camera, scene.preview))
    QTest.mouseClick(overlay, LEFT, pos=spot.toPoint())
    assert scene.timeline.selection == {camera.id}
    drag(overlay, spot, spot + QPointF(40, 0))
    [moved] = clips(scene, "camera")
    assert moved.look.x == camera.look.x and abs(moved.look.z - camera.look.z) > 0.1
    assert abs(moved.look.y - camera.look.y) < 0.02
    after = _Projection(scene.preview).point(_anchor(moved, scene.preview))
    assert (after - spot - QPointF(40, 0)).manhattanLength() < 3


def test_a_click_goes_through_transparent_parts(scene):
    """Moitié droite vide : c'est l'emplacement vidéo, au fond, qui se choisit."""
    scene._look_freely(False)
    area, overlay = scene.preview.picture_area(), scene.preview.overlay
    scene.timeline.select(set())
    first, slot = clips(scene, "")[0], clips(scene, "slot")[0]
    middle = area.center()
    assert overlay._topmost(middle - QPointF(area.width() / 8, 0)) == first.id
    assert overlay._topmost(middle + QPointF(area.width() / 8, 0)) == slot.id


def test_both_views_are_drawn(scene):
    pause(50)
    inset = scene.preview.inset()
    whole = scene.preview.grabFramebuffer()
    ratio = whole.width() / scene.preview.width()

    def color(x, y):
        return whole.pixelColor(round(x * ratio), round(y * ratio))

    y = inset.center().y()
    assert color(inset.left() + inset.width() / 4, y).red() > 200
    assert abs(color(inset.right() - inset.width() / 3, y).red() - 86) < 60  # gris de l'emplacement
    scene._look_freely(False)
    pause(50)
    assert scene.preview.free is None
    whole, area = scene.preview.grabFramebuffer(), scene.preview.picture_area()
    assert color(area.left() + area.width() / 4, area.center().y()).red() > 200


def test_the_slot_is_an_ordinary_picture(scene):
    scene.timeline.select({clips(scene, "slot")[0].id})
    assert scene.inspector.rows["scale"][0].isVisibleTo(scene.inspector)
    assert not scene.inspector.rows["lens"][0].isVisibleTo(scene.inspector)
    scene.timeline.select({clips(scene, "camera")[0].id})
    assert not scene.inspector.rows["scale"][0].isVisibleTo(scene.inspector)


def test_a_clip_goes_in_and_out_of_the_scene(scene):
    number = scene._in_scene()
    scene._place_button.click()
    placed = [c for c in scene.engine.project.clips if c.media_id == number]
    assert not scene._in_scene() and placed and scene.timeline.selection == {c.id for c in placed}
    shot = scene.engine.project.clips[0]
    scene.timeline.select({shot.id})
    scene._film(number)
    [filmed] = [c for c in scene._selection() if c.fill and c.track_id == shot.track_id]
    assert (filmed.start, filmed.length) == (shot.start, shot.length)
    pause(50)
    scene._open_clip(filmed.id)
    assert scene._in_scene() == number
    scene._open_sequence(0)
    scene.engine.run("unfilm", clip_ids=[filmed.id])
    assert not any(c.fill for c in scene.engine.project.clips)
