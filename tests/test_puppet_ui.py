"""Animer le corps : squelette, points, gestes dans l'aperçu, membre détaché."""

import pytest
from conftest import pause, wait
from PIL import Image, ImageDraw
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest

from simplecut.media.source import probe
from simplecut.ui import app, poser

LEFT = Qt.MouseButton.LeftButton


@pytest.fixture
def figure(window, tmp_path):
    """Un bonhomme aux bras écartés, sur fond transparent."""
    picture = Image.new("RGBA", (400, 400))
    on = ImageDraw.Draw(picture)
    on.ellipse((170, 20, 230, 80), fill="orange")
    on.rectangle((160, 80, 240, 230), fill="red")
    on.rectangle((60, 100, 340, 124), fill="blue")
    on.rectangle((165, 230, 190, 380), fill="green")
    on.rectangle((210, 230, 235, 380), fill="green")
    path = tmp_path / "bonhomme.png"
    picture.save(path)
    engine = window.engine
    engine.run("delete_clips", clip_ids=[c.id for c in engine.project.clips])
    engine.run("add_files", files=[probe(str(path))], start=0)
    wait(lambda: [i for i, _picture in window.preview.layers] == [clip(window).id])
    window.timeline.select({clip(window).id})
    window.inspector._choose("Effets")
    window.inspector.puppet.start.click()
    return window


def clip(window):
    return window.engine.project.clips[0]


def hands(window):
    return window.preview.overlay.puppet


def spot(window, x, y):
    """Un point de l'image de 400 pixels, à l'écran."""
    to_screen, _aspect = hands(window)._map(clip(window))
    return to_screen.map(QPointF(x / 400, y / 400)).toPoint()


def click(window, x, y, more=False):
    keys = Qt.KeyboardModifier.ShiftModifier if more else Qt.KeyboardModifier.NoModifier
    QTest.mouseClick(window.preview.overlay, LEFT, keys, spot(window, x, y))


def drag(window, *way):
    overlay, way = window.preview.overlay, [spot(window, *at) for at in way]
    QTest.mousePress(overlay, LEFT, pos=way[0])
    for start, end in zip(way, way[1:], strict=False):
        for part in (0.3, 0.6, 1):
            QTest.mouseMove(overlay, start + (end - start) * part)
            pause(2)
    QTest.mouseRelease(overlay, LEFT, pos=way[-1])


def arm(window):
    for at in ((200, 220), (200, 112), (270, 112), (330, 112)):
        click(window, *at)


def test_clicks_link_points_and_dragging_moves_them(figure):
    arm(figure)
    pins = clip(figure).look.pins
    assert [p.parent for p in pins] == [0, 1, 2, 3] and hands(figure).pins == [4]
    assert pins[3].home_x == pytest.approx(330 / 400, abs=0.01)
    drag(figure, (330, 112), (320, 118))
    assert clip(figure).look.pins[3].home_x == pytest.approx(0.8, abs=0.01)
    click(figure, 270, 112, more=True)
    assert hands(figure).pins == [4, 3]
    drag(figure, (270, 112), (280, 112))  # les deux ensemble
    assert clip(figure).look.pins[3].home_x == pytest.approx(0.825, abs=0.01)
    QTest.keyClick(figure.preview.overlay, Qt.Key.Key_Delete)
    assert len(clip(figure).look.pins) == 2 and hands(figure).pins == []
    figure.engine.undo()
    assert len(clip(figure).look.pins) == 4
    drag(figure, (30, 30), (380, 390))
    assert hands(figure).pins == [1, 2, 3, 4]
    click(figure, 330, 112)
    click(figure, 330, 112)
    assert hands(figure).pins == []  # le prochain point sera libre
    click(figure, 200, 50)
    assert clip(figure).look.pins[-1].parent == 0


def test_pulling_the_hand_bends_the_arm_and_makes_keys(figure):
    arm(figure)
    tool = figure.inspector.puppet
    tool.pull.click()
    drag(figure, (330, 112), (270, 170))
    names = {a.name for a in clip(figure).animations}
    assert names == {"pin3.turn", "pin4.turn"}
    now = hands(figure).spots(clip(figure), 0)[4] - spot(figure, 270, 170).toPointF()
    assert now.manhattanLength() < 3
    figure.player.seek(30)
    drag(figure, (270, 170), (300, 60))
    assert all([k.at for k in a.keys] == [0, 30] for a in clip(figure).animations)
    assert tool.rows["turn"].isVisible() and not tool.rows["x"].isVisible()
    tool.rows["turn"].box.setValue(12)
    assert clip(figure).look_at(30).pins[3].turn == pytest.approx(12)
    tool.rest.click()
    assert clip(figure).look_at(30).pins[2].turn == 0 != clip(figure).look_at(0).pins[2].turn


def test_a_skeleton_lands_on_the_joints_found(figure, monkeypatch):
    tool, asked = figure.inspector.puppet, []
    monkeypatch.setattr(figure.poser, "start", lambda number, seen: asked.append((number, seen)))
    tool.skeleton.click()
    [(number, seen)] = asked
    assert number == clip(figure).id and seen.shape == (512, 512, 4) and seen[..., 3].min() == 0
    figure.poser.failed.emit(number, "Aucun corps reconnu")  # un squelette debout à sa taille
    across = [p.home_x for p in clip(figure).look.pins]
    assert len(across) == 16 and min(across) > 60 / 400 and max(across) < 340 / 400
    figure.poser.found.emit(number, {"Bassin": (0.5, 0.55), "Tête": (0.5, 0.12)})
    assert [p.name for p in clip(figure).look.pins] == ["Bassin", "Tête"]
    tool.pull.click()
    head = hands(figure).spots(clip(figure), 0)[2]
    QTest.mouseClick(figure.preview.overlay, LEFT, pos=head.toPoint())
    assert tool._name.text() == "Tête"
    figure.inspector.puppet_cleared.emit()
    assert not clip(figure).look.pins and not tool.pull.isEnabled()


def test_the_search_runs_apart_and_tells_its_steps(figure, monkeypatch):
    script = (
        "import json,sys; json.load(open(sys.argv[1])); "
        "print(json.dumps({'step': 'model', 'percent': 40})); "
        "print(json.dumps({'joints': {'Bassin': [0.5, 0.5]}}))"
    )
    monkeypatch.setattr(poser, "arguments", lambda _kind, path, _server: ["-c", script, path])
    told, tool = [], figure.inspector.puppet
    figure.poser.progressed.connect(told.append)
    tool.skeleton.click()
    assert not tool.skeleton.isEnabled()
    wait(lambda: not figure.poser.busy)
    assert "Téléchargement du modèle : 40 %" in told and tool.skeleton.isEnabled()
    assert [p.name for p in clip(figure).look.pins] == ["Bassin"]


def test_a_motion_is_kept_and_given_again(figure, monkeypatch):
    tool = figure.inspector.puppet
    figure._framed_body = 0.1, 0.0, 0.9, 1.0
    figure._pose_missed(clip(figure).id, "Essai")
    tool.pull.click()
    tool.motion_wanted.emit("Danser", True)
    assert max(k.at for a in clip(figure).animations for k in a.keys) >= clip(figure).length - 1
    monkeypatch.setattr(app.QInputDialog, "getText", lambda *_args, **_more: ("Ma danse", True))
    tool.motion_kept.emit()
    entries = [a.text() for a in tool._motions().actions()]
    assert "Ma danse" in entries and "Danser" in entries
    moves = clip(figure).animations
    figure.engine.run("set_look", clip_ids=[clip(figure).id], opacity=0.5)
    tool.motion_wanted.emit("Ma danse", False)
    given = {a.name: a.keys for a in clip(figure).animations}
    assert all(len(given[a.name]) == len(a.keys) for a in moves)
    tool.motion_dropped.emit("Ma danse")
    assert "Ma danse" not in [a.text() for a in tool._motions().actions()]


def test_a_point_is_named(figure):
    arm(figure)
    tool = figure.inspector.puppet
    assert tool.joint.isVisible() and tool.joint.currentText() == "Sans nom"
    tool.joint.setCurrentIndex(tool.joint.findData("Main droite"))
    tool.joint.activated.emit(0)
    assert clip(figure).look.pins[-1].name == "Main droite"


def test_the_image_rests_while_points_are_placed(figure):
    arm(figure)
    tool = figure.inspector.puppet
    tool.pull.click()
    drag(figure, (330, 112), (270, 170))
    assert figure.preview._seen() is figure.preview.project
    tool.place.click()
    assert not figure.preview._seen().clips[0].look.pins
    figure.inspector._choose("Image")
    assert not tool.mode and figure.preview._seen() is figure.preview.project
    assert figure.preview.overlay._part(clip(figure), spot(figure, 200, 200).toPointF()) == "move"


def test_an_arm_is_detached_by_drawing_around_it(figure):
    arm(figure)
    tool = figure.inspector.puppet
    tool.cut.click()
    drag(figure, (235, 90), (350, 90), (350, 135), (235, 135))
    assert len(clip(figure).look.pieces) == 1 and tool.mode == "move"
    tool.place.click()
    tool.glue.click()
    assert not clip(figure).look.pieces and not tool.glue.isVisible()


def test_the_tool_closes(figure):
    tool = figure.inspector.puppet
    QTest.keyClick(figure.preview.overlay, Qt.Key.Key_Escape)
    assert not tool.mode and not tool.start.isChecked()
    figure.timeline.select(set())
    assert not tool.start.isEnabled() or not tool.isVisible()
