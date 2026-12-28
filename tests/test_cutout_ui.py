"""Fond vert à la souris dans l'application réelle. Demande un écran et OpenGL 3.3."""

import pytest

pytest.importorskip("PySide6.QtOpenGLWidgets", exc_type=ImportError)

from conftest import wait
from PIL import Image
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMenu
from test_color_ui import LEFT, look, pixel
from test_zones_ui import aim, menu, zones  # noqa: F401

from simplecut.core.effects import EFFECTS
from simplecut.core.model import CUTOUT_FIELDS, Look
from simplecut.ui import inspector as inspector_module

GREEN, PURPLE, GRAY = (70, 185, 85), (110, 50, 160), (128, 128, 128)


def near(window, x, color, y=90):
    """La couleur affichée à une position de l'image, donnée sur 300 × 180, est-elle celle-ci ?"""
    return all(abs(a - b) <= 4 for a, b in zip(pixel(window, x, y), color, strict=True))


def removed(window, clip, color):
    """Le fond retiré de ce clip est-il de cette couleur, à un arrondi près ?"""
    screen = look(window, clip).screen
    parts = [int(screen[i : i + 2], 16) for i in (1, 3, 5)] if screen else (0, 0, 0)
    return all(abs(a - b) <= 2 for a, b in zip(parts, color, strict=True))


def add(window, media, start):
    """Pose un média sur une nouvelle piste, au-dessus."""
    known = {clip.id for clip in window.engine.project.clips}
    window.engine.run("add_clip", media_id=media.id, start=start, track_id=0)
    [new] = {clip.id for clip in window.engine.project.clips} - known
    return new


@pytest.fixture
def media(window, tmp_path):
    """Un décor violet sur la piste principale, et un carré gris devant un fond vert."""
    Image.new("RGB", (300, 180), PURPLE).save(tmp_path / "decor.png")
    image = Image.new("RGB", (300, 180), GREEN)
    image.paste(GRAY, (100, 60, 200, 180))
    image.save(tmp_path / "sujet.png")
    window.engine.run("delete_clips", clip_ids=[c.id for c in window.engine.project.clips])
    window.import_files([str(tmp_path / "decor.png"), str(tmp_path / "sujet.png")])
    decor, subject = window.engine.project.media[-2:]
    window.append(decor.id)
    window.player.seek(0)
    return subject


@pytest.fixture
def subject(window, media):
    """Le sujet par-dessus le décor, choisi, et la page Effets."""
    clip = add(window, media, 0)
    window.timeline.select({clip})
    window.inspector._choose("Effets")
    wait(lambda: near(window, 20, GREEN))
    return clip


def test_one_click_removes_the_screen(window, subject):
    tool, rows = window.inspector.screen, window.inspector.rows
    assert tool.none.isChecked() and not tool.matte.isVisible()
    assert not any(rows[name][0].isVisible() for name in CUTOUT_FIELDS[1:])
    QTest.mouseClick(tool.find, LEFT)
    assert removed(window, subject, GREEN) and window.engine.undo_label == "Régler"
    wait(lambda: near(window, 20, PURPLE))
    assert near(window, 150, GRAY)
    assert tool.find.isChecked() and tool.color.color == look(window, subject).screen
    assert all(rows[name][0].isVisible() for name in CUTOUT_FIELDS[1:])
    # Un bord adouci, puis animé : la page suit.
    rows["screen_soft"][0].slider.setValue(1000)
    wait(lambda: look(window, subject).screen_soft == 1)
    wait(lambda: not near(window, 101, GRAY) and near(window, 150, GRAY))
    QTest.mouseClick(rows["screen_soft"][0].key, LEFT)
    clip = window.engine.project.get_clip(subject)
    assert [a.name for a in clip.animations] == ["screen_soft"]
    # Une autre couleur, puis tout est remis en place d'un seul coup.
    tool.color.picked.emit("#6e32a0")
    wait(lambda: near(window, 20, GREEN))
    window.inspector._reset(CUTOUT_FIELDS)
    assert look(window, subject) == Look() and tool.none.isChecked()
    window.engine.undo()
    window.engine.undo()
    wait(lambda: near(window, 20, PURPLE))


def test_every_page_name_is_readable(window, subject):
    for name, tab in window.inspector._tabs.items():
        assert tab.width() >= tab.sizeHint().width(), name


def test_the_playhead_goes_to_the_clip(window, media):
    """Le clip choisi n'est pas sous la tête de lecture : elle s'y rend, et le fond part."""
    clip = add(window, media, 60)
    window.timeline.select({clip})
    window.inspector._choose("Effets")
    wait(lambda: near(window, 20, PURPLE))
    QTest.mouseClick(window.inspector.screen.find, LEFT)
    wait(lambda: removed(window, clip, GREEN))
    assert window.player.frame == 60 and window._finding == -1
    wait(lambda: near(window, 150, GRAY) and near(window, 20, PURPLE))
    # Pareil avec la pipette, depuis la fin.
    window._set_look({"screen": ""})
    window.player.seek(window.engine.project.duration)
    window.inspector.pipettes["screen"].click()
    assert window.player.frame == window.engine.project.get_clip(clip).end - 1
    wait(lambda: near(window, 20, GREEN))
    aim(window, 0.05)
    assert removed(window, clip, GREEN) and not window.preview.overlay.aiming


def test_the_screen_is_looked_for_in_the_original_picture(window, media):
    decor = window.engine.project.clips[0]
    window.timeline.select({decor.id})
    window.inspector._choose("Effets")
    window._set_look({"saturation": 0.0, "crop_left": 0.5, "opacity": 0.5})
    # Sur une piste masquée, il n'y a rien à voir : c'est dit, et rien ne change.
    window.engine.run("set_track", track_id=decor.track_id, enabled=False)
    wait(lambda: window.player.settled and not window.preview.layers)
    window._find_screen()
    assert "n'est pas à l'image" in window._message.currentMessage()
    window.engine.run("set_track", track_id=decor.track_id, enabled=True)
    window._find_screen()  # attend l'image s'il le faut
    wait(lambda: removed(window, decor.id, PURPLE))


def test_a_dull_picture_offers_the_pipette(window):
    window.timeline.select({window.engine.project.clips[0].id})
    window.inspector._choose("Effets")
    window.player.seek(45)
    wait(lambda: 40 < pixel(window, 150)[0] < 80)
    QTest.mouseClick(window.inspector.screen.find, LEFT)
    assert window.preview.overlay.aiming and window.inspector.pipettes["screen"].isChecked()
    assert "Aucun fond" in window._message.currentMessage()
    aim(window, 0.5)
    assert "pas assez coloré" in window._message.currentMessage()
    assert not window.preview.overlay.aiming and window.engine.project.clips[0].look == Look()


def test_the_matte_is_shown_on_demand(window, subject):
    QTest.mouseClick(window.inspector.screen.find, LEFT)
    wait(lambda: near(window, 20, PURPLE))
    label, button = window.engine.undo_label, window.inspector.screen.matte
    wait(lambda: button.height() > 10)  # la page a pris sa nouvelle hauteur
    decor = next(c.id for c in window.engine.project.clips if c.id != subject)
    QTest.mouseClick(button, LEFT)
    for elsewhere in (
        lambda: window.inspector._choose("Image"),
        lambda: window.timeline.select({decor}),
        lambda: window.timeline.select(set()),
    ):
        wait(lambda: near(window, 150, (255, 255, 255)) and near(window, 20, (0, 0, 0)))
        elsewhere()
        wait(lambda: near(window, 150, GRAY) and near(window, 20, PURPLE))
        window.timeline.select({subject})
        window.inspector._choose("Effets")
    QTest.mouseClick(window.inspector.screen.result, LEFT)
    wait(lambda: near(window, 150, GRAY) and near(window, 20, PURPLE))
    assert window.engine.undo_label == label  # rien n'a changé dans le projet


def test_the_whole_selection_is_cut_out(window, subject, media):
    other = add(window, media, 0)
    window.engine.run("set_look", clip_ids=[other], scale=0.2, y=-0.35)
    window.timeline.select({subject, other})
    QTest.mouseClick(window.inspector.screen.find, LEFT)
    wait(lambda: near(window, 125, PURPLE, 15) and near(window, 20, PURPLE))
    window.inspector.rows["screen_solid"][0].box.setValue(40)
    assert removed(window, subject, GREEN) and look(window, subject).screen_solid == 0.4
    assert look(window, other).cutout == look(window, subject).cutout
    window.engine.undo()
    window.engine.undo()
    assert not look(window, subject).screen and not look(window, other).screen


def test_a_mask_keeps_a_part_of_the_picture(window, subject, menu):  # noqa: F811
    inspector = window.inspector
    screen = inspector.sections["Effets", "Détourage"]
    QTest.mouseClick(inspector.screen.find, LEFT)
    menu("Masque, pour n'en garder qu'une partie")
    QTest.mouseClick(inspector.zones.add, LEFT)
    [zone] = zones(window, subject)
    assert (zone.shape, zone.erase, zone.invert) == ("rectangle", 1, True)
    # Le carré gris descend jusqu'en bas, le masque s'arrête aux trois quarts de l'image.
    wait(lambda: near(window, 150, PURPLE, 160) and near(window, 150, GRAY, 100))
    assert inspector.zone_box.isVisible() and not screen.isVisible()
    inspector.zone_box.rows["erase"].box.setValue(0)
    wait(lambda: near(window, 150, GRAY, 160))
    box = inspector.zone_box.rows["amount"].box  # la saisie au clavier garde la main
    box.setFocus()
    box.setValue(80)
    assert zones(window, subject)[0].amount == 0.8 and box.hasFocus()
    box.setValue(100)
    # La même zone se règle depuis la page Couleur, et une autre page n'en montre rien.
    inspector._choose("Couleur")
    assert inspector.zones.isVisible() and inspector.zone_box.isVisible() and inspector.zone == 1
    inspector.rows["exposure"][0].box.setValue(1)
    wait(lambda: pixel(window, 150, 160)[0] > 150 and near(window, 150, GRAY, 100))
    inspector._choose("Image")
    assert not inspector.zones.isVisible() and window.preview.overlay._zone == 0
    inspector._choose("Effets")
    assert inspector.zones.isVisible() and window.preview.overlay._zone == 1
    inspector.choose_zone(0)
    assert screen.isVisible() and not inspector.zone_box.isVisible()


def test_effects_are_added_in_one_click_and_removed(window, subject, monkeypatch):
    inspector, engine = window.inspector, window.engine
    rows = {name: inspector.rows[name][0] for name in (*EFFECTS, "motion_angle")}

    def pick(*labels):
        class Menu(QMenu):
            def exec(self, *_place):
                level = self
                for label in labels:
                    action = next(a for a in level.actions() if a.text() == label)
                    level = action.menu()
                assert action.isEnabled()
                action.trigger()

        monkeypatch.setattr(inspector_module, "QMenu", Menu)
        QTest.mouseClick(inspector.effects, LEFT)

    def shown():
        return {name for name, row in rows.items() if not row.isHidden()}

    assert shown() == set() and inspector._no_effect.isVisible()
    pick("Lumière", "Lueur")
    assert look(window, subject).glow == 0.5 and rows["glow"].slider.value() > 0
    assert shown() == {"glow"} and not inspector._no_effect.isVisible()
    window._set_look({"glow": 0.0})
    assert shown() == {"glow"}  # le curseur reste sous la main
    window._set_look({"glow": 0.4})
    pick("Flous", "Flou de mouvement")
    assert shown() == {"glow", "motion", "motion_angle"}
    window.player.seek(20)
    pick("Impact, à la tête de lecture")
    clip = engine.project.get_clip(subject)
    assert clip.look_at(20).shake == pytest.approx(0.9)
    assert clip.look_at(19).shake == clip.look_at(60).shake == 0
    assert clip.look_at(20).glow == 0.4 and engine.undo_label == "Donner un coup"
    assert {"shake", "aberration"} < shown()
    inspector.forget_effects()
    assert not engine.project.get_clip(subject).animations and look(window, subject) == Look()
    assert shown() == set()
    window.act_undo.trigger()
    assert engine.project.get_clip(subject) == clip and "glow" in shown()
