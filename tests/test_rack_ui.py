"""Effets sonores et console de mixage dans l'application réelle, à la souris."""

import pytest

pytest.importorskip("PySide6.QtOpenGLWidgets", exc_type=ImportError)

from conftest import wait
from PySide6.QtCore import QPoint
from PySide6.QtTest import QTest
from test_color_ui import LEFT
from test_sound_ui import sound

from simplecut.core.model import AUDIO
from simplecut.core.sounds import SOUNDS


def drag(widget, start, end):
    QTest.mousePress(widget, LEFT, pos=start)
    QTest.mouseMove(widget, (start + end) / 2)
    QTest.mouseMove(widget, end)
    QTest.mouseRelease(widget, LEFT, pos=end)


def pick(menu, *labels):
    """Déclenche l'entrée d'un menu et de ses sous-menus."""
    for label in labels:
        action = next(a for a in menu.actions() if a.text() == label)
        menu = action.menu()
    action.trigger()


@pytest.fixture
def rack(window):
    window.timeline.select({sound(window).id})
    window.inspector._choose("Son")
    wait(lambda: window.inspector.rack.more.isVisible())
    return window.inspector.rack


def test_effects_are_added_moved_and_removed(window, rack):
    pick(rack.menu(), "Espace", "Réverbération")
    pick(rack.menu(), "Espace", "Écho")
    kinds = [s.kind for s in sound(window).look.sounds]
    assert kinds == ["reverb", "echo"] and len(rack.cards) == 2
    reverb, echo = rack.cards.values()
    assert not reverb.up.isEnabled() and not echo.down.isEnabled()
    wait(lambda: echo.up.height() > 10)
    QTest.mouseClick(echo.up, LEFT)
    assert [s.kind for s in sound(window).look.sounds] == ["echo", "reverb"]
    [echo, reverb] = rack.cards.values()
    reverb.mode.setCurrentIndex(reverb.mode.findData("cave"))
    reverb.mode.activated.emit(reverb.mode.currentIndex())
    assert sound(window).look.sounds[1].mode == "cave"
    echo.on.click()
    assert not sound(window).look.sounds[0].on and not echo._body.isEnabled()
    QTest.mouseClick(echo.close_button, LEFT)
    assert [s.kind for s in sound(window).look.sounds] == ["reverb"] and len(rack.cards) == 1
    pick(rack.menu(), "Tout prêts", "Appareils", "Téléphone")
    assert len(sound(window).look.sounds) == len(rack.cards) > 1
    for _ in range(7):
        window.engine.undo()
    assert not sound(window).look.sounds and not rack.cards


def test_every_effect_has_its_card(window, rack):
    for kind in SOUNDS:
        window._change_sounds("set_sounds", sounds=[{"kind": kind}])
        [card] = rack.cards.values()
        assert list(card.rows) == list(SOUNDS[kind].settings)
        wait(card.isVisible)


def test_effects_apply_to_the_whole_selection(window, rack):
    window.engine.run("split", frame=30)
    sounds = [c for c in window.engine.project.clips
              if window.engine.project.get_track(c.track_id).kind == AUDIO]  # fmt: skip
    window.timeline.select({c.id for c in sounds})
    pick(rack.menu(), "Espace", "Écho")
    [card] = rack.cards.values()
    card.rows["mix"].changed.emit("mix", 0.9)
    found = [window.engine.project.get_clip(c.id).look.sounds for c in sounds]
    assert len(found) == 2 and all([(s.kind, s.mix) for s in x] == [("echo", 0.9)] for x in found)


def test_a_sound_is_placed_around_the_head_and_animated(window, rack):
    pick(rack.menu(), "Espace", "Autour de la tête")
    [card] = rack.cards.values()
    wait(lambda: card.pad.width() > 60)
    middle = card.pad.rect().center()
    drag(card.pad, middle + QPoint(0, -30), middle + QPoint(60, 0))
    [around] = sound(window).look.sounds
    assert 80 < around.angle < 100 and around.distance > 0.5
    card.rows["angle"].key.click()
    assert sound(window).animation("sound1.angle") is not None
    assert card.rows["angle"].box.value() == pytest.approx(around.angle)


def test_the_equalizer_is_drawn(window, rack):
    pick(rack.menu(), "Fréquences", "Égaliseur à courbe")
    [card] = rack.cards.values()
    wait(lambda: card.curve.width() > 60)
    spot = card.curve._spot(0.5, 0.5).toPoint()
    drag(card.curve, spot, spot - QPoint(0, 30))
    curve = sound(window).look.sounds[0].curve
    assert len(curve) == 3 and curve[1][1] > 0.6


@pytest.fixture
def mixer(window):
    window.act_mixer.trigger()
    wait(lambda: window.mixer.isVisible() and window.mixer.strips[0].fader.height() > 60)
    return window.mixer


def track(window):
    return window.engine.project.tracks_of(AUDIO)[0]


def test_the_console_sets_volumes_and_balance(window, mixer):
    strip, output = mixer.strips[track(window).id], mixer.strips[0]
    fader = strip.fader
    x = fader.width() // 2 - 6
    at = QPoint(x, round(fader._y(0)))
    drag(fader, at, at + QPoint(0, 20))
    assert -20 < track(window).strip.volume < -1
    assert strip.box.value() == track(window).strip.volume
    QTest.mouseDClick(fader, LEFT, pos=at)
    assert track(window).strip.volume == 0
    output.box.setValue(-3)
    assert window.engine.project.master.volume == -3 and output.fader.value == -3
    pan = strip.pan
    drag(pan, pan.rect().center(), QPoint(pan.width() - 12, pan.height() // 2))
    assert track(window).strip.pan > 0.9
    assert abs(strip.fader.mapTo(mixer, QPoint(0, 0)).y()
               - output.fader.mapTo(mixer, QPoint(0, 0)).y()) < 2  # fmt: skip
    assert abs(strip.fader.height() - output.fader.height()) <= 2


def test_the_console_mutes_solos_and_holds_effects(window, mixer):
    strip = mixer.strips[track(window).id]
    strip.mute.click()
    assert not track(window).enabled and not strip.title.isEnabled()
    strip.mute.click()
    strip.solo.click()
    assert track(window).solo and track(window).enabled
    window._strip("set_track", track(window).id, name="Voix")
    assert strip.title.text() == "Voix"
    pick(mixer.rack.menu(), "Dynamique", "Limiteur")
    assert [s.kind for s in window.engine.project.master.sounds] == ["limiter"]
    QTest.mouseClick(strip.rack, LEFT)
    assert mixer.chosen == strip.number and not mixer.rack.cards
    pick(mixer.rack.menu(), "Tout prêts", "Appareils", "Téléphone")
    assert track(window).strip.sounds and "effet" in strip.rack.text()
    [first, *_] = mixer.rack.cards.values()
    first.close_button.click()
    assert len(mixer.rack.cards) == len(track(window).strip.sounds)


def test_nodes_and_console_share_the_same_place(window, mixer):
    window.act_nodes.trigger()
    assert not mixer.isVisible() and not window.act_mixer.isChecked()
    window.act_mixer.trigger()
    assert mixer.isVisible() and not window.nodes.isVisible()


def test_meters_follow_the_sound(window, mixer, monkeypatch):
    number, levels = track(window).id, {}
    monkeypatch.setattr(type(window.player), "levels", property(lambda _player: levels))
    levels |= {number: (0.5, 0.1), 0: (1.2, 1.2)}
    left, output = mixer.strips[number].fader, mixer.strips[0].fader
    wait(lambda: output._levels[0] > 1)
    assert left._levels == [pytest.approx(-6, abs=0.1), pytest.approx(-20, abs=0.1)]
    levels.clear()  # ils redescendent en douceur
    wait(lambda: output._levels[0] < -20)
