"""Étalonnage à la souris dans l'application réelle. Demande un écran et OpenGL 3.3."""

import numpy as np
import pytest

pytest.importorskip("PySide6.QtOpenGLWidgets", exc_type=ImportError)

from conftest import pause, wait
from PIL import Image
from PySide6.QtCore import QEvent, QPoint, QPointF, QSettings, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog
from test_color import write_cube

from simplecut.core.model import Look

LEFT = Qt.MouseButton.LeftButton
SHIFT = Qt.KeyboardModifier.ShiftModifier


def pixel(window, x, y=90):
    """Couleur affichée à une position de l'image, donnée sur 300 × 180."""
    area, image = window.preview.picture_area(), window.preview.grabFramebuffer()
    ratio = image.width() / window.preview.width()
    x, y = area.left() + x / 300 * area.width(), area.top() + y / 180 * area.height()
    return image.pixelColor(int(x * ratio), int(y * ratio)).getRgb()[:3]


def pull(widget, start, end, modifiers=Qt.KeyboardModifier.NoModifier):
    """Glisse d'un point à l'autre, en deux fois."""
    start, end, kind = QPointF(start), QPointF(end), QEvent.Type
    for step, spot in (
        (kind.MouseButtonPress, start),
        (kind.MouseMove, (start + end) / 2),
        (kind.MouseMove, end),
        (kind.MouseButtonRelease, end),
    ):
        held = LEFT if step != kind.MouseButtonRelease else Qt.MouseButton.NoButton
        event = QMouseEvent(step, spot, widget.mapToGlobal(spot), LEFT, held, modifiers)
        QApplication.sendEvent(widget, event)
        pause(5)


@pytest.fixture
def photo(window, tmp_path):
    """Trois bandes, rouge, bleu et gris orangé, sur toute l'image, et la page Couleur."""
    image = Image.new("RGB", (300, 180), (190, 50, 50))
    image.paste((50, 70, 190), (100, 0, 200, 180))
    image.paste((150, 128, 110), (200, 0, 300, 180))
    image.save(tmp_path / "bandes.png")
    window.engine.run("delete_clips", clip_ids=[c.id for c in window.engine.project.clips])
    window.import_files([str(tmp_path / "bandes.png")])
    window.append(window.engine.project.media[-1].id)
    clip = window.engine.project.clips[0]
    window.timeline.select({clip.id})
    window.inspector._choose("Couleur")
    wait(lambda: pixel(window, 30)[0] > 150)
    return clip.id


def look(window, clip_id):
    return window.engine.project.get_clip(clip_id).look


def test_a_wheel_follows_the_mouse(window, photo):
    box = window.inspector.wheels.boxes["gamma"]
    disc, middle = box.disc, QPoint(56, 56)
    seen = []
    disc.changing.connect(lambda *_: seen.append(pixel(window, 30)))
    pull(disc, middle, middle + QPoint(0, -30))
    first = look(window, photo)
    assert first.gamma_x == 0 and 0.35 < first.gamma_y < 0.6 and first.gamma == 0
    assert disc._place().y() == pytest.approx(-30 / disc._reach, abs=0.03)  # le point suit
    assert window.engine.undo_label == "Régler" and len(seen) == 2
    pull(disc, middle, middle + QPoint(20, 0), SHIFT)
    fine = look(window, photo)
    assert 0 < fine.gamma_x < 0.2
    window.engine.undo()
    assert look(window, photo) == first
    box.level.slider.setValue(750)
    assert look(window, photo).gamma == pytest.approx(0.5)
    QTest.mouseDClick(disc, LEFT, pos=middle)
    assert look(window, photo) == Look(gamma=0.5)
    pull(disc, middle, middle + QPoint(200, 0))  # le bord arrête le point
    assert look(window, photo).gamma_x == 1


def test_the_three_values_of_a_wheel_are_animated_together(window, photo):
    box = window.inspector.wheels.boxes["lift"]
    QTest.mouseClick(box.key, LEFT)
    clip = window.engine.project.get_clip(photo)
    assert {a.name for a in clip.animations} == {"lift_x", "lift_y", "lift"}
    assert box.key._here
    window.player.seek(60)
    wait(lambda: not box.key._here)
    pull(box.disc, QPoint(56, 56), QPoint(86, 56))
    clip = window.engine.project.get_clip(photo)
    assert [k.at for k in clip.animation("lift_x").keys] == [0, 60]
    window.inspector.show_curve("lift_x")
    assert window.inspector.curves.name.currentText() == "Ombres, vers le bleu"
    window.inspector.keys_cleared.emit(("lift_x", "lift_y", "lift"))
    clip = window.engine.project.get_clip(photo)
    assert not clip.animations and clip.look.lift_x > 0.2


def test_points_are_added_moved_and_removed_on_a_curve(window, photo):
    editor = window.inspector.tones.editor
    before = pixel(window, 270)
    pull(editor, editor._spot(0.5, 0.5), editor._spot(0.5, 0.7))
    (first, middle, last) = look(window, photo).curve
    assert first == (0, 0) and last == (1, 1) and middle == pytest.approx((0.5, 0.7), abs=0.01)
    wait(lambda: pixel(window, 270)[1] > before[1] + 25)
    pull(editor, editor._spot(*middle), editor._spot(0.3, 0.8))
    assert look(window, photo).curve[1] == pytest.approx((0.3, 0.8), abs=0.01)
    pull(editor, editor._spot(0, 0), editor._spot(0.6, 0))  # un point ne passe pas le suivant
    assert look(window, photo).curve[0][0] == pytest.approx(look(window, photo).curve[1][0] - 0.01)
    window.engine.undo()
    pull(editor, editor._spot(0.3, 0.8), QPoint(-90, -90))  # tiré dehors, il disparaît
    assert look(window, photo).curve == ()
    QTest.mouseClick(editor, LEFT, pos=editor._spot(0.2, 0.9).toPoint())  # loin de la courbe
    assert look(window, photo).curve == ()
    window.inspector.tones.choose("curve_blue")
    QTest.mouseClick(editor, LEFT, pos=editor._spot(0.4, 0.4).toPoint())
    assert len(look(window, photo).curve_blue) == 3
    assert window.inspector.tones._tabs["curve_blue"].text() == "B •"
    QTest.mouseDClick(editor, LEFT, pos=editor._spot(0.4, 0.4).toPoint())
    assert look(window, photo).curve_blue == ()


def aim(window, use, x):
    QTest.mouseClick(window.inspector.pipettes[use], LEFT)
    overlay, area = window.preview.overlay, window.preview.picture_area()
    assert overlay.aiming
    spot = area.topLeft() + QPointF(area.width() * x, area.height() / 2)
    QTest.mouseClick(overlay, LEFT, pos=spot.toPoint())
    assert not overlay.aiming and not window.inspector.pipettes[use].isChecked()


def test_the_pipette_balances_and_finds_a_color(window, photo):
    aim(window, "balance", 0.85)
    wait(lambda: max(pixel(window, 270)) - min(pixel(window, 270)) <= 3)
    now = look(window, photo)
    assert now.temperature < 0 and look(window, photo) == Look(
        temperature=now.temperature, tint=now.tint
    )
    # Un plan agrandi et déplacé : la couleur est celle qu'on voit sous la souris.
    window._set_look({"temperature": 0.0, "tint": 0.0, "scale": 3.0, "x": -1.0})
    aim(window, "balance", 0.2)
    assert look(window, photo).temperature == pytest.approx(now.temperature, abs=0.01)
    window._set_look({"temperature": 0.0, "tint": 0.0, "scale": 1.0, "x": 0.0})
    tones = window.inspector.tones
    tones.choose("hue_saturation")
    aim(window, "curve", 0.5)
    points = dict(look(window, photo).hue_saturation)
    blue = min(points, key=lambda x: abs(x - 0.643))
    assert blue == pytest.approx(0.643, abs=0.01) and set(points.values()) == {0.5}
    pull(tones.editor, tones.editor._spot(blue, 0.5), tones.editor._spot(blue, 0))
    wait(lambda: max(pixel(window, 150)) - min(pixel(window, 150)) < 25)
    assert pixel(window, 30)[0] > 170 and pixel(window, 30)[1] < 60  # rouge intact
    tones.choose("curve")
    aim(window, "curve", 0.85)
    assert look(window, photo).curve[1] == pytest.approx((0.52, 0.52), abs=0.02)
    QTest.mouseClick(window.inspector.pipettes["balance"], LEFT)
    QTest.keyClick(window, Qt.Key.Key_Escape)
    assert not window.preview.overlay.aiming


def test_tables_are_tried_chosen_and_dropped(window, photo, tmp_path, monkeypatch):
    folder = tmp_path / "tables"
    folder.mkdir()
    swap = write_cube(folder / "Échange.cube", lambda c: c[..., ::-1], 5)
    gray = write_cube(folder / "Gris.cube", lambda c: c.mean(axis=-1, keepdims=True) + 0 * c, 5)
    (folder / "Cassée.cube").write_text("rien")
    menu = window.inspector.lut
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (swap, ""))
    menu._choose(menu.count() - 1)
    assert look(window, photo).lut == swap
    wait(lambda: pixel(window, 30)[2] > 150)
    names = [menu.itemText(i) for i in range(menu.count())]
    assert names[:4] == ["Aucune", "Cassée", "Gris", "Échange"] and menu.currentText() == "Échange"
    menu.showPopup()
    menu.highlighted.emit(menu.findData(gray))  # survolée, elle se voit déjà
    wait(lambda: abs(pixel(window, 30)[2] - pixel(window, 30)[0]) < 4)
    menu.hidePopup()
    wait(lambda: pixel(window, 30)[2] > 150)
    assert look(window, photo).lut == swap
    said = []
    monkeypatch.setattr(window, "_say", said.append)
    menu.failed.connect(said.append)
    menu.take(str(folder / "Cassée.cube"))
    assert "LUT illisible" in said[0] and look(window, photo).lut == swap
    window.import_files([gray])
    assert look(window, photo).lut == gray and len(window.engine.project.media) == 2
    window.inspector.rows["lut_amount"][0].box.setValue(50)
    wait(lambda: 100 < pixel(window, 30)[0] < 170)
    assert QSettings().value("lut_folder") == str(folder)


def test_comparing_shows_the_original_while_pressed(window, photo):
    window._set_look({"saturation": 0.0, "lift": 0.3})
    wait(lambda: pixel(window, 30)[1] > 90)
    window.inspector.compared.emit(True)
    wait(lambda: pixel(window, 30)[1] < 60)
    window.inspector.compared.emit(False)
    wait(lambda: pixel(window, 30)[1] > 90)
    assert look(window, photo) == Look(saturation=0.0, lift=0.3)
    window.inspector._reset(("lift", "saturation"))
    assert look(window, photo) == Look()


def test_scopes_follow_the_picture_while_they_are_shown(window, photo):
    results = []
    window.preview.measured.connect(results.append)
    pause(100)
    assert not results and window.preview._scopes is None  # rien tant que la page est cachée
    before = pixel(window, 30)
    window.left_tabs["Scopes"].click()
    wait(lambda: results)
    assert set(results[-1]) == {"rgb", "vector", "histogram"}
    counts = results[-1]["histogram"]
    assert set(np.argsort(counts[:, 0])[-3:].round(-1)) == {50, 150, 190}
    for _ in range(3):  # mesurer ne change rien à l'image, même redessinée sans être recomposée
        window.preview.update()
        pause(40)
        assert pixel(window, 30) == before
    window.scopes.vector.hide()
    window.scopes.kind.setCurrentIndex(window.scopes.kind.findData("luma"))
    window.scopes.kind.activated.emit(0)
    wait(lambda: set(results[-1]) == {"luma", "histogram"})
    pause(200)
    count = len(results)
    pause(200)
    assert len(results) == count  # une image fixe ne se mesure qu'une fois
    window._set_look({"saturation": 0.0})
    wait(lambda: np.array_equal(*results[-1]["histogram"].T[:2]))
    assert window.scopes.histogram._counts is results[-1]["histogram"]
    window.left_tabs["Médias"].click()
    pause(50)
    count = len(results)
    window._set_look({"saturation": 1.0})
    pause(150)
    assert len(results) == count
