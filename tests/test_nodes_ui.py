"""Éditeur de nœuds à la souris dans l'application réelle. Demande un écran et OpenGL 3.3."""

import pytest

pytest.importorskip("PySide6.QtOpenGLWidgets", exc_type=ImportError)

from conftest import pause, wait
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu
from test_color_ui import LEFT, look, photo, pixel, pull  # noqa: F401

from simplecut.core import graph
from simplecut.ui import node_editor

CTRL, NONE = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.NoModifier
NO_BUTTON = Qt.MouseButton.NoButton


@pytest.fixture
def menu(monkeypatch):
    """`menu("Masque")` choisit cette ligne dans les menus qui s'ouvrent ensuite."""

    def choose(label):
        class Menu(QMenu):
            def exec(self, *_place):
                next(action for action in self.actions() if action.text() == label).trigger()

        monkeypatch.setattr(node_editor, "QMenu", Menu)

    return choose


@pytest.fixture
def view(window, photo):  # noqa: F811
    window.resize(1360, 900)
    window.act_nodes.trigger()
    view = window.nodes.view
    wait(lambda: view.width() > 300 and view.nodes)
    pause(50)
    return view


def node(view, number):
    return graph.find(view.nodes, number)


def screen(view, spot):
    return view._shift + spot * view._scale


def body(view, number):
    return screen(view, view._area(node(view, number)).center())


def out(view, number):
    return screen(view, view._exit(node(view, number)))


def entry(view, number, slot=0):
    return screen(view, view._entry(node(view, number), slot))


def click(view, spot, modifiers=NONE):
    QTest.mouseClick(view, LEFT, modifiers, spot.toPoint())


def click_picture(window, use, x):
    """Prend une pipette, puis une couleur de l'image."""
    window.inspector.pipettes[use].click()
    area = window.preview.picture_area()
    spot = QPointF(area.left() + x / 300 * area.width(), area.center().y())
    QTest.mouseClick(window.preview.overlay, LEFT, NONE, spot.toPoint())


def wires(window, clip):
    return {n.id: n.inputs for n in look(window, clip).nodes}


def test_nodes_are_added_and_set(window, photo, view, menu):  # noqa: F811
    assert not look(window, photo).nodes and [n.kind for n in view.nodes] == ["input", "output"]
    menu("Couleur")
    QTest.mouseClick(window.nodes.add, LEFT)
    assert wires(window, photo) == {1: (), 3: (1, 0), 2: (3,)}
    inspector = window.inspector
    assert view.current == 3 and inspector.zone == -3 and inspector.zones.isHidden()
    window._set_look({"node3.exposure": 1.0})
    assert look(window, photo).nodes[-1].exposure == 1 and look(window, photo).exposure == 0
    wait(lambda: pixel(window, 30)[0] > 220)
    menu("Effets")
    QTest.mouseClick(window.nodes.add, LEFT)
    assert wires(window, photo)[4] == (3, 0)
    assert inspector.sections["Effets", "Effets visuels"].isVisible()
    assert not inspector.sections["Effets", "Détourage"].isVisible()
    inspector._add_effect("pixelate")
    assert node(view, 4).pixelate > 0 and look(window, photo).pixelate == 0
    menu("Fond vert")
    QTest.mouseClick(window.nodes.add, LEFT)
    assert inspector.sections["Effets", "Détourage"].isVisible()
    click(view, body(view, 1))
    assert inspector.zone == 0
    window.engine.undo()
    window.timeline.select(set())
    assert not view.nodes and not window.nodes.add.isEnabled()


def test_wires_are_pulled_and_cut(window, photo, view, menu):  # noqa: F811
    menu("Masque")
    pull(view, out(view, 1), out(view, 1) + QPointF(20, 90))  # dans le vide : le menu
    assert [n.kind for n in view.nodes] == ["input", "output", "mask"]
    menu("Effets")
    view.choose({1})
    QTest.mouseClick(window.nodes.add, LEFT)
    pull(view, out(view, 3), body(view, 4))  # un masque va de lui-même sur l'entrée du masque
    assert wires(window, photo)[4] == (1, 3)
    pull(view, entry(view, 4, 1), QPointF(5, 5))
    assert wires(window, photo)[4] == (1, 0)
    pull(view, out(view, 1), entry(view, 2))
    assert wires(window, photo)[2] == (1,)
    pull(view, entry(view, 2), entry(view, 4, 1))  # le lien change d'entrée
    assert wires(window, photo)[2] == (0,) and wires(window, photo)[4] == (1, 1)
    before = wires(window, photo)
    pull(view, out(view, 4), body(view, 4))
    assert wires(window, photo) == before


def test_nodes_are_moved_selected_and_removed(window, photo, view, menu):  # noqa: F811
    for kind in ("Couleur", "Effets", "Mélange"):
        menu(kind)
        QTest.mouseClick(window.nodes.add, LEFT)
    click(view, body(view, 3))
    click(view, body(view, 4), CTRL)
    old = {n.id: (n.left, n.top) for n in view.nodes}
    start = body(view, 3)
    pull(view, start, start + QPointF(0, 40))
    new = {n.id: (n.left, n.top) for n in view.nodes}
    assert new[3][1] - old[3][1] == pytest.approx(new[4][1] - old[4][1]) and new[3] != old[3]
    assert new[5] == old[5] and view.current == 0 and window.inspector.zone == 0
    view.setFocus()
    QTest.keyClick(view, Qt.Key.Key_Delete)
    assert wires(window, photo) == {1: (), 5: (1, 0, 0), 2: (5,)}
    assert window.engine.project.clips  # le clip, lui, reste
    pull(view, QPointF(3, 3), QPointF(view.width() - 3, view.height() - 3))
    assert view.selection == {1, 2, 5}
    view.choose({5})
    view.copied.emit(5)
    assert node(view, 6).kind == "blend" and node(view, 6).inputs == (0, 0, 0)
    window.nodes.reset.click()
    assert not look(window, photo).nodes and len(view.nodes) == 2


def test_a_mask_node_is_shown_and_shaped(window, photo, view, menu):  # noqa: F811
    menu("Couleur")
    QTest.mouseClick(window.nodes.add, LEFT)
    window._set_look({"node3.saturation": 0.0})
    menu("Masque")
    QTest.mouseClick(window.nodes.add, LEFT)
    assert wires(window, photo)[3] == (1, 4) and window.inspector.zone == -4
    window._set_look({"node4.shape": "rectangle", "node4.width": 0.3, "node4.soft": 0.0})
    clip = window.engine.project.get_clip(photo)
    assert window.preview.overlay._shape(clip) is not None
    wait(lambda: max(pixel(window, 150)) - min(pixel(window, 150)) < 6)
    assert pixel(window, 30)[0] > 150
    eye = screen(view, view._eye(node(view, 4)).center())
    click(view, eye)
    wait(lambda: pixel(window, 150) == (255, 255, 255) and pixel(window, 30) == (0, 0, 0))
    assert window.nodes.back.isVisible()
    window.act_nodes.trigger()  # fermer l'éditeur rend le résultat
    wait(lambda: pixel(window, 30)[0] > 150 and pixel(window, 30)[1] < 90)
    assert window.inspector.zone == 0
    window.act_nodes.trigger()
    assert window.preview.overlay._shape(window.engine.project.get_clip(photo)) is None


def test_node_settings_take_keys(window, photo, view, menu):  # noqa: F811
    menu("Placement")
    QTest.mouseClick(window.nodes.add, LEFT)
    box = window.inspector.node_box
    assert box.isVisible() and box.rows["scale"].isVisible()
    box.rows["x"].changed.emit("x", 0.2)
    window.act_key.trigger()
    names = {a.name for a in window.engine.project.get_clip(photo).animations}
    assert names == {"node3.x", "node3.y", "node3.scale", "node3.rotation"}
    menu("Mélange")
    QTest.mouseClick(window.nodes.add, LEFT)
    assert box.mode.isVisible() and not box.rows["scale"].isVisible()
    box.mode.activated.emit(box.mode.findData("multiply"))
    menu("Couleur unie")
    QTest.mouseClick(window.nodes.add, LEFT)
    box.fill.picked.emit("#ff0000")
    assert node(view, 5).fill == "#ff0000" and wires(window, photo)[4] == (3, 5, 0)


def test_alike_clips_change_together(window, photo, view, menu):  # noqa: F811
    window.append(window.engine.project.media[-1].id)
    window.append(window.engine.project.media[-1].id)
    clips = [c.id for c in window.engine.project.clips]
    window.engine.run("add_node", clip_ids=[clips[2]], kind="cut")
    window.timeline.select(set(clips))
    menu("Couleur")
    QTest.mouseClick(window.nodes.add, LEFT)
    kinds = [[n.kind for n in look(window, c).nodes[2:]] for c in clips]
    assert kinds == [["color"], ["color"], ["cut"]]


def test_the_wheel_zooms_under_the_mouse(window, photo, view):  # noqa: F811
    place = QPointF(100, 60)
    before, scale = view._inside(place), view._scale
    event = QWheelEvent(place, view.mapToGlobal(place), QPoint(), QPoint(0, -240), NO_BUTTON,
                        NONE, Qt.ScrollPhase.NoScrollPhase, False)  # fmt: skip
    QApplication.sendEvent(view, event)
    after = view._inside(place)
    assert view._scale < scale
    assert (after - before).manhattanLength() < 0.01


def test_pipettes_read_what_the_node_receives(window, photo, view, menu):  # noqa: F811
    menu("Couleur")
    QTest.mouseClick(window.nodes.add, LEFT)
    window._set_look({"node3.saturation": 0.0})
    menu("Masque")
    QTest.mouseClick(window.nodes.add, LEFT)
    click_picture(window, "key", 150)
    mask = node(view, 4)
    assert mask.keyed and mask.hue == pytest.approx(0.64, abs=0.03)  # le bleu d'avant le gris
    wait(lambda: max(pixel(window, 150)) - min(pixel(window, 150)) < 8)
    assert pixel(window, 30)[0] > pixel(window, 30)[1] + 60
    view.choose({3})
    window._set_look({"node3.saturation": 1.0})
    click_picture(window, "balance", 250)
    warm = node(view, 3)
    assert warm.temperature < 0 and look(window, photo).temperature == 0


def test_a_screen_node_finds_its_color(window, photo, view, menu, tmp_path):  # noqa: F811
    from PIL import Image

    picture = Image.new("RGB", (300, 180), (60, 175, 75))
    picture.paste((200, 60, 50), (100, 40, 200, 180))
    picture.save(tmp_path / "vert.png")
    window.engine.run("delete_clips", clip_ids=[photo])
    window.import_files([str(tmp_path / "vert.png")])
    window.append(window.engine.project.media[-1].id)
    clip = window.engine.project.clips[0].id
    window.timeline.select({clip})
    wait(lambda: pixel(window, 30)[1] > 150)
    menu("Fond vert")
    QTest.mouseClick(window.nodes.add, LEFT)
    assert node(view, 3).screen and not look(window, clip).screen
    wait(lambda: max(pixel(window, 30)) < 12)
    assert pixel(window, 150)[0] > 150
    window.nodes.view.look_at(1)
    wait(lambda: pixel(window, 30)[1] > 150)
