"""Zones d'étalonnage à la souris dans l'application réelle. Demande un écran et OpenGL 3.3."""

import math
from dataclasses import replace

import pytest

pytest.importorskip("PySide6.QtOpenGLWidgets", exc_type=ImportError)

from conftest import pause, wait
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMenu
from test_color_ui import LEFT, SHIFT, look, photo, pixel, pull  # noqa: F401

from simplecut.core.model import Look, Zone, clip_to_dict
from simplecut.ui import zone_page

CTRL, NONE = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.NoModifier


@pytest.fixture
def menu(monkeypatch):
    """`menu("Dupliquer")` choisit cette ligne dans les menus qui s'ouvrent ensuite."""

    def choose(label):
        class Menu(QMenu):
            def exec(self, *_place):
                next(action for action in self.actions() if action.text() == label).trigger()

        monkeypatch.setattr(zone_page, "QMenu", Menu)

    return choose


def zones(window, clip_id):
    return look(window, clip_id).zones


def shape(window, clip_id):
    return window.preview.overlay._shape(window.engine.project.get_clip(clip_id))


def center(window, clip_id):
    return shape(window, clip_id)._shape.map(QPointF(0, 0))


def far(a, b):
    return math.hypot(a.x() - b.x(), a.y() - b.y())


def spot(window, x, y=0.5):
    """Position sur l'aperçu, en part de l'image."""
    area = window.preview.picture_area()
    return area.topLeft() + QPointF(area.width() * x, area.height() * y)


def is_gray(window, x):
    color = pixel(window, x)
    return max(color) - min(color) < 4


def test_a_zone_grades_its_part_only(window, photo, menu):  # noqa: F811
    bar, box = window.inspector.zones, window.inspector.zone_box
    middle, edge = pixel(window, 150), pixel(window, 12)
    assert list(bar.tabs) == [0] and bar.tabs[0].isHidden() and bar.bin.isHidden()
    assert box.isHidden()
    menu("Ellipse")
    QTest.mouseClick(bar.add, LEFT)
    assert list(bar.tabs) == [0, 1] and bar.tabs[1].isChecked() and not bar.bin.isHidden()
    [zone] = zones(window, photo)
    assert zone == Zone(width=zone.width) and window.engine.undo_label == "Ajouter une zone"
    width, height = shape(window, photo)._reach
    assert width == pytest.approx(height, abs=0.001)  # ronde
    # Les réglages de couleur de la page sont ceux de la zone.
    window.inspector.rows["exposure"][0].box.setValue(1.5)
    pull(window.inspector.wheels.boxes["gain"].disc, QPoint(56, 56), QPoint(56, 40))
    now = look(window, photo)
    assert now.zones[0].exposure == 1.5 and now.zones[0].gain_y > 0.1 and now.color == Look().color
    wait(lambda: pixel(window, 150)[2] > middle[2] + 30)
    assert pixel(window, 12) == edge
    QTest.mouseClick(bar.tabs[0], LEFT)
    assert window.inspector.rows["exposure"][0].box.value() == 0 and box.isHidden()
    menu("Vignette")
    QTest.mouseClick(bar.add, LEFT)
    wait(lambda: pixel(window, 12)[0] < edge[0] - 20)


def test_zones_are_copied_removed_and_brought_back(window, photo, menu):  # noqa: F811
    bar = window.inspector.zones
    window._add_zone("rectangle")
    window._set_look({"zone1.tint": 0.3})
    menu("Dupliquer")
    bar.tabs[1].customContextMenuRequested.emit(QPoint(5, 5))
    first, second = zones(window, photo)
    assert second == replace(first, id=2) and window.inspector.zone == 2
    menu("Supprimer")
    bar.tabs[1].customContextMenuRequested.emit(QPoint(5, 5))
    assert zones(window, photo) == (second,) and window.inspector.zone == 2
    QTest.mouseClick(bar.bin, LEFT)
    assert not zones(window, photo) and list(bar.tabs) == [0]
    assert window.inspector.zone == 0 and window.preview.overlay._zone == 0
    window.engine.undo()
    window.engine.undo()
    assert list(bar.tabs) == [0, 1, 2] and window.inspector.zone == 0
    # Suppr retire la zone touchée en dernier dans l'aperçu, ou le clip touché sur la timeline.
    QTest.mouseClick(bar.tabs[2], LEFT)
    QTest.keyClick(window.preview.overlay, Qt.Key.Key_Delete)
    assert list(bar.tabs) == [0, 1] and window.engine.undo_label == "Retirer une zone"
    window.engine.undo()
    window.inspector.choose_zone(1)
    QTest.mouseClick(window.preview.overlay, LEFT, NONE, spot(window, 0.5).toPoint())
    assert window.focusWidget() is window.preview.overlay
    QTest.keyClick(window.focusWidget(), Qt.Key.Key_Delete)
    assert list(bar.tabs) == [0, 2]
    window.engine.undo()
    window.inspector.choose_zone(1)
    window.timeline.setFocus()
    QTest.keyClick(window.focusWidget(), Qt.Key.Key_Delete)
    assert not window.engine.project.clips and bar.tabs[0].isHidden()
    window.engine.undo()
    window.timeline.select({photo})
    window.inspector._choose("Couleur")
    for _ in range(zone_page.MOST_ZONES - 2):
        window._add_zone("ellipse")
    assert not bar.add.isEnabled() and bar.tabs[8].text() == "8" and bar.tabs[8].isChecked()


PLACES = (
    {},
    {"scale": 1.3, "x": 0.1, "y": -0.05},
    {"rotation": 30.0, "flip_h": True},
    {"rotation": -70.0, "flip_v": True, "scale": 0.8, "crop_left": 0.2},
)


@pytest.mark.parametrize("kind", ["ellipse", "rectangle", "gradient"])
def test_handles_stay_under_the_mouse(window, photo, kind):  # noqa: F811
    """Quels que soient la place, la rotation et les miroirs de l'image."""
    window._add_zone(kind)
    overlay = window.preview.overlay
    start = {"zone1.x": 0.04, "zone1.y": -0.05, "zone1.rotation": 15.0, "zone1.soft": 0.4}
    start |= {"zone1.width": 0.4, "zone1.height": 0.5}
    for place in PLACES:
        window._set_look({"flip_h": False, "flip_v": False, "scale": 1.0} | place | start)
        middle, now = center(window, photo), shape(window, photo)
        spots = now.handles()
        assert ("soft" in spots) == (kind != "gradient")
        for name, origin in spots.items():
            target = middle + (origin - middle) * (0.7 if name == "soft" else 1.2)
            if name == "turn":
                away, cos, sin = origin - middle, math.cos(0.35), math.sin(0.35)
                target = middle + QPointF(
                    cos * away.x() - sin * away.y(), sin * away.x() + cos * away.y()
                )
            elif name == "soft" and kind == "rectangle":  # la même marge sur chaque côté
                target = now._shape.map(QPointF(*(side - 0.05 for side in now._inner())))
            pull(overlay, origin, target)
            assert far(shape(window, photo).handles()[name], target) < 1.5, (place, name)
            assert far(center(window, photo), middle) < 0.1
            window.engine.undo()
            assert far(shape(window, photo).handles()[name], origin) < 0.1
        pull(overlay, middle, middle + QPointF(40, 25))
        assert far(center(window, photo), middle + QPointF(40, 25)) < 0.1
        [zone] = zones(window, photo)
        assert (zone.width, zone.height, zone.rotation, zone.soft) == (0.4, 0.5, 15, 0.4)


def test_gestures_keep_proportions_and_stop_at_round_angles(window, photo):  # noqa: F811
    window._add_zone("rectangle")
    overlay, middle, spots = window.preview.overlay, spot(window, 0.5), {}
    spots = shape(window, photo).handles()
    pull(overlay, spots["right"], spots["right"] + QPointF(30, 0), SHIFT)
    [zone] = zones(window, photo)
    assert zone.width == zone.height > 0.55
    window.engine.undo()
    pull(overlay, spots["size2"], middle + (spots["size2"] - middle) * 0.5)
    [zone] = zones(window, photo)
    assert zone.width == zone.height == pytest.approx(0.25, abs=0.01)
    window.engine.undo()
    reach, angle = middle.y() - spots["turn"].y(), math.radians(43)
    near = middle + QPointF(reach * math.sin(angle), -reach * math.cos(angle))
    pull(overlay, spots["turn"], near)
    assert zones(window, photo)[0].rotation == 45
    window.engine.undo()
    pull(overlay, spots["turn"], near, CTRL)
    assert zones(window, photo)[0].rotation == pytest.approx(43, abs=0.3)
    # Hors de la forme, la souris ne règle rien, et un clic ne change pas la sélection.
    before = look(window, photo)
    pull(overlay, spot(window, 0.1, 0.1), spot(window, 0.3, 0.2))
    QTest.mouseClick(overlay, LEFT, NONE, middle.toPoint())
    assert look(window, photo) == before and window.timeline.selection == {photo}


def at(bar, value):
    return QPointF(bar._area().left() + value * bar._area().width(), 12)


def test_ranges_follow_the_mouse(window, photo):  # noqa: F811
    window._add_zone("color")
    QTest.keyClick(window, Qt.Key.Key_Escape)  # la pipette, prise d'office
    window._set_look({"zone1.saturation": 0.0})
    wait(lambda: is_gray(window, 30))
    hue, luma = (window.inspector.zone_box.bars[name] for name in ("hue", "luma"))
    seen = []
    hue.changing.connect(seen.append)

    def range_of(bar, start, end):
        pull(bar, at(bar, start), at(bar, end))
        [zone] = zones(window, photo)
        if bar is hue:
            return pytest.approx((zone.hue, zone.hue_width), abs=0.01)
        return pytest.approx((zone.luma_low, zone.luma_high), abs=0.01)

    assert range_of(hue, 1, 0.75) == (0.375, 0.375) and len(seen) == 2  # le bord droit
    assert range_of(hue, 0, 0.5) == (0.625, 0.125)
    wait(lambda: pixel(window, 30)[0] > 150)  # le rouge retrouve sa couleur, pas le bleu
    assert is_gray(window, 150)
    assert range_of(hue, 0.625, 0.125) == (0.125, 0.125)  # la plage entière
    assert range_of(hue, 0.125, 0.02) == (0.02, 0.125)  # à cheval sur le rouge
    wait(lambda: is_gray(window, 30))
    QTest.mouseClick(hue, LEFT, pos=at(hue, 0.5).toPoint())  # à côté : elle y va
    assert zones(window, photo)[0].hue == pytest.approx(0.5, abs=0.01)
    QTest.mouseDClick(hue, LEFT, pos=at(hue, 0.5).toPoint())
    assert not zones(window, photo)[0].keyed

    assert range_of(luma, 1, 0.3) == (0, 0.3)
    assert range_of(luma, 0.15, 0.95) == (0.7, 1)  # la plage s'arrête au bord
    assert range_of(luma, 0.7, 1.4) == (1, 1)  # un bord ne passe pas l'autre
    assert range_of(luma, 1, 0.6) == (0.6, 1)  # et refermée au bout, elle se rouvre
    assert range_of(luma, 0.6, 0) == (0, 1)
    assert range_of(luma, 1, -0.4) == (0, 0) and range_of(luma, 0, 0.4) == (0, 0.4)


def aim(window, x, modifiers=NONE):
    assert window.preview.overlay.aiming
    QTest.mouseClick(window.preview.overlay, LEFT, modifiers, spot(window, x).toPoint())


def test_the_pipette_chooses_colors(window, photo):  # noqa: F811
    window._add_zone("color")
    window._set_look({"zone1.saturation": 0.0, "exposure": 0.4})
    aim(window, 0.5)  # le bleu, lu dans l'image d'origine
    assert not window.preview.overlay.aiming
    assert zones(window, photo)[0].hue == pytest.approx(0.643, abs=0.01)
    wait(lambda: is_gray(window, 150) and pixel(window, 30)[0] > 150)
    QTest.mouseClick(window.inspector.pipettes["key"], LEFT)
    aim(window, 0.15, SHIFT)  # le rouge en plus
    assert window.preview.overlay.aiming and window.inspector.pipettes["key"].isChecked()
    wait(lambda: is_gray(window, 30))
    assert is_gray(window, 150)
    aim(window, 0.15)
    wait(lambda: not is_gray(window, 150))
    assert is_gray(window, 30) and not window.preview.overlay.aiming
    clip = window.engine.project.get_clip(photo)
    window._attempt(lambda: window._take_color(clip, (0.5, 0.5, 0.5), True))
    assert "gris" in window._message.currentMessage()
    # Changer de zone repose la pipette, qui appartenait à l'autre.
    QTest.mouseClick(window.inspector.pipettes["key"], LEFT)
    window.inspector.choose_zone(0)
    assert not window.preview.overlay.aiming


def test_tones_and_balance_are_read_inside_the_zone(window, photo):  # noqa: F811
    window._set_look({"temperature": -0.2})
    window._add_zone("ellipse")  # le point visé est en dehors
    QTest.mouseClick(window.inspector.pipettes["balance"], LEFT)
    aim(window, 0.85)
    now = look(window, photo)
    assert now.temperature == -0.2 and now.zones[0].temperature != 0
    window._set_look({"zone1.shape": "all"})
    wait(lambda: is_gray(window, 270))
    window.inspector.tones.choose("hue_saturation")
    window._set_look({"temperature": 0.0, "zone1.temperature": 0.0, "zone1.tint": 0.0})
    QTest.mouseClick(window.inspector.pipettes["curve"], LEFT)
    aim(window, 0.5)
    points = dict(zones(window, photo)[0].hue_saturation)
    assert min(abs(x - 0.643) for x in points) < 0.01 and not look(window, photo).hue_saturation


def test_the_extent_is_shown_only_on_demand(window, photo):  # noqa: F811
    window._add_zone("ellipse")
    button, edge = window.inspector.zone_box.reveal, pixel(window, 12)
    inside = pixel(window, 150)
    QTest.mouseClick(button, LEFT)
    wait(lambda: is_gray(window, 12))
    assert pixel(window, 12)[0] < 100 and pixel(window, 150) == inside
    for elsewhere in (
        lambda: window.inspector.choose_zone(0),
        lambda: window.inspector._choose("Image"),
        lambda: window.timeline.select(set()),
    ):
        elsewhere()
        wait(lambda: pixel(window, 12) == edge)
        window.timeline.select({photo})
        window.inspector._choose("Couleur")
        window.inspector.choose_zone(1)
        wait(lambda: is_gray(window, 12))
    QTest.mouseClick(button, LEFT)
    wait(lambda: pixel(window, 12) == edge)
    assert window.engine.undo_label == "Ajouter une zone"  # rien n'a changé dans le projet


def test_comparing_and_resetting_reach_the_right_colors(window, photo):  # noqa: F811
    window._set_look({"lift": 0.2})
    plain = pixel(window, 150)
    window._add_zone("ellipse")
    window._set_look({"zone1.exposure": -2.0, "zone1.x": 0.05})
    wait(lambda: pixel(window, 150)[2] < plain[2] - 40)
    window.inspector.compared.emit(True)  # sans la zone, mais avec le reste
    wait(lambda: pixel(window, 150) == plain)
    window.inspector.compared.emit(False)
    wait(lambda: pixel(window, 150)[2] < plain[2] - 40)
    window.inspector._forget_color()  # ses couleurs seulement
    [zone] = zones(window, photo)
    assert zone == Zone(width=zone.width, x=0.05) and look(window, photo).lift == 0.2
    window.inspector.choose_zone(0)
    window.inspector._forget_color()
    assert look(window, photo) == Look()


def test_a_zone_is_animated(window, photo):  # noqa: F811
    window._add_zone("ellipse")
    overlay, box = window.preview.overlay, window.inspector.zone_box
    QTest.keyClick(window, Qt.Key.Key_K)  # la place de la zone, pas celle du plan
    clip = window.engine.project.get_clip(photo)
    assert {a.name for a in clip.animations} == {f"zone1.{name}" for name in zone_page.PLACE}
    assert box.place_key._here
    window.player.seek(60)
    wait(lambda: not box.place_key._here)
    pull(overlay, spot(window, 0.5), spot(window, 0.75))
    clip = window.engine.project.get_clip(photo)
    assert [k.at for k in clip.animation("zone1.x").keys] == [0, 60]
    window.player.seek(30)
    wait(lambda: 0.05 < overlay._shape(clip)._zone.x < 0.25)
    row = box.rows["amount"]
    QTest.mouseClick(row.key, LEFT)
    assert window.engine.project.get_clip(photo).animation("zone1.amount")
    window.inspector.show_curve("zone1.amount")
    assert window.inspector.curves.name.currentText() == "Zone 1, intensité"
    assert window.preview.overlay._zone == 0  # la page Animation règle le plan
    window.inspector.keys_cleared.emit(tuple(f"zone1.{name}" for name in zone_page.PLACE))
    clip = window.engine.project.get_clip(photo)
    assert [a.name for a in clip.animations] == ["zone1.amount"]


def test_a_zone_follows_the_whole_selection(window, photo):  # noqa: F811
    window.player.seek(60)
    QTest.keyClick(window, Qt.Key.Key_S)
    first, second = (c.id for c in window.engine.project.clips)
    window.timeline.select({first, second})
    window._add_zone("ellipse")
    window._set_look({"zone1.exposure": 0.5})
    assert zones(window, first) == zones(window, second)
    window.timeline.select({second})
    window.inspector.choose_zone(1)
    pull(window.preview.overlay, spot(window, 0.5), spot(window, 0.6))
    assert zones(window, second)[0].x > 0.05 and zones(window, first)[0].x == 0
    window.timeline.select({first, second})
    window.inspector.choose_zone(1)
    pull(window.preview.overlay, spot(window, 0.6), spot(window, 0.6, 0.7))
    a, b = zones(window, first)[0], zones(window, second)[0]
    assert a.y == b.y > 0.1 and a.x == 0 and b.x > 0.05
    # Une zone que seul un des deux possède ne concerne que lui.
    window.timeline.select({first})
    window._add_zone("rectangle")
    window.timeline.select({first, second})
    window.inspector.choose_zone(2)
    window.inspector.rows["exposure"][0].box.setValue(1)
    assert zones(window, first)[1].exposure == 1 and len(zones(window, second)) == 1
    window._remove_zone(1)
    assert [z.id for z in zones(window, first)] == [2] and not zones(window, second)


def test_grading_is_pasted_with_its_zones(window, photo):  # noqa: F811
    window._add_zone("gradient")
    window._set_look({"zone1.exposure": -1.0})
    source = clip_to_dict(window.engine.project.get_clip(photo))
    window.append(window.engine.project.media[-1].id)
    second = window.engine.project.clips[-1].id
    window.engine.run("paste_look", clip_ids=[second], source=source, color=True)
    assert zones(window, second) == zones(window, photo)
    pause(20)
