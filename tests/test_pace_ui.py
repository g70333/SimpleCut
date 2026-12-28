"""Courbe de vitesse : la dessiner, y poser un ralenti, revenir à une vitesse fixe."""

import pytest
from conftest import pause, wait
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from simplecut.ui.speed_curve import PRESETS, points_of, slowed

LEFT = Qt.MouseButton.LeftButton


@pytest.fixture
def speed(window):
    clip = window.engine.project.clip_at(0)
    window.timeline.select({clip.id})
    section = window.inspector._speeds[0]
    section.variable.click()
    pause(20)
    section.window_, section.id_ = window, clip.id
    return section


def clip_of(section):
    return section.window_.engine.project.get_clip(section.id_)


def test_a_point_is_added_dragged_and_removed(speed):
    curve, before = speed.curve, clip_of(speed)
    assert curve.isVisible() and not speed.start.isVisible() and before.ramp
    middle = curve._spot(0.5, 1).toPoint()
    QTest.mouseDClick(curve, LEFT, pos=middle)
    assert [round(at, 1) for at, _speed in points_of(clip_of(speed))] == [0, 0.5, 1]
    QTest.mousePress(curve, LEFT, pos=curve._spot(*curve.points[1]).toPoint())
    steps = len(speed.window_.engine._undo) if hasattr(speed.window_.engine, "_undo") else None
    for value in (0.6, 0.3):
        QTest.mouseMove(curve, curve._spot(0.5, value).toPoint())
        pause(5)
    assert clip_of(speed).length == before.length, "rien n'est inscrit pendant le geste"
    QTest.mouseRelease(curve, LEFT, pos=curve._spot(0.5, 0.3).toPoint())
    slow = clip_of(speed)
    assert slow.length > before.length and points_of(slow)[1][1] == pytest.approx(0.3, abs=0.02)
    if steps is not None:
        assert len(speed.window_.engine._undo) == steps + 1
    assert speed.remove.isEnabled()
    speed.remove.click()
    assert clip_of(speed).length == before.length
    curve.grab()


def test_slowing_down_at_the_playhead_keeps_the_picture(speed):
    window = speed.window_
    window.player.seek(40)
    pause(50)
    fps = window.engine.project.fps
    shown = clip_of(speed).source_time(40, fps)
    speed.slow.click()
    after = clip_of(speed)
    assert float(after.source_time(window.player.frame, fps) - shown) == pytest.approx(0, abs=0.04)
    assert float(after.speed_at(window.player.frame)) == pytest.approx(0.25, abs=0.05)
    assert after.speed == after.speed_end == 1


def test_a_ready_curve_then_one_speed_again(speed):
    before = clip_of(speed)
    for action in speed.menu.actions():
        action.trigger()
        assert len(points_of(clip_of(speed))) == len(PRESETS[action.text()])
    speed.smooth.click()
    assert not any(p.smooth for p in clip_of(speed).ramp)
    length = clip_of(speed).length
    speed.variable.click()
    clip = clip_of(speed)
    assert clip.steady and not clip.ramp and abs(clip.length - length) <= 1
    assert speed.start.isVisible() and not speed.curve.isVisible()
    assert before.id == clip.id


def test_a_click_moves_the_playhead_to_that_picture(speed):
    curve = speed.curve
    QTest.mouseClick(curve, LEFT, pos=curve._spot(0.5, 3).toPoint())
    clip = clip_of(speed)
    assert speed.window_.player.frame == pytest.approx(clip.start + clip.length / 2, abs=2)


def test_a_slow_moment_keeps_the_rest_of_the_curve():
    points = slowed([(0, 1), (0.5, 3), (1, 1)], 0.5, 0.1)
    assert points[0] == (0, 1) and points[-1] == (1, 1) and (0.5, 0.25) in points
    assert points[1] == pytest.approx((0.4, 2.6)) and points[3] == pytest.approx((0.6, 2.6))
    assert slowed([(0, 1), (1, 1)], 0, 0.1)[0] == (0, 0.25)


def test_new_pictures_replace_the_repeated_ones(window, matting):
    engine = window.engine
    clip = engine.project.clip_at(0)
    window.timeline.select({clip.id})
    section, box = window.inspector._speeds[0], window.inspector.between
    assert not box.isVisible(), "à vitesse normale, rien ne se répète"
    engine.run("trim_clip", clip_id=clip.id, edge="end", frame=clip.start + 10)
    window._set_speed({"speed": "1/2", "keep_pitch": True})
    assert box.make.isVisible() and not box.drop.isVisible() and "répète" in box.note.text()
    QTest.mouseClick(box.make, LEFT)
    assert window.filler.busy and box.stop.isVisible() and not box.make.isVisible()
    wait(lambda: not window.filler.busy, 60)
    assert engine.project.get_clip(clip.id).look.between, window._message.currentMessage()
    assert "en place" in box.note.text() and not box.make.isVisible() and box.drop.isVisible()
    window._set_speed({"speed": "2/5", "keep_pitch": True})
    assert box.make.isVisible() and box.make.text().startswith("Recalculer")
    window.engine.undo()
    pause(20)
    assert not box.make.isVisible()
    QTest.mouseClick(box.drop, LEFT)
    assert not engine.project.get_clip(clip.id).look.between and box.make.isVisible()
    section.grab()


def test_a_calculation_can_be_stopped_or_fail(window, matting, monkeypatch):
    clip = window.engine.project.clip_at(0)
    window.timeline.select({clip.id})
    window._set_speed({"speed": "1/2", "keep_pitch": True})
    box = window.inspector.between
    QTest.mouseClick(box.make, LEFT)
    QTest.mouseClick(box.stop, LEFT)
    assert not window.filler.busy and box.make.isVisible()
    monkeypatch.setenv("FAKE_FAILURE", "1")
    QTest.mouseClick(box.make, LEFT)
    wait(lambda: not window.filler.busy, 60)
    assert "mémoire insuffisante" in window._message.currentMessage()
    assert not window.engine.project.get_clip(clip.id).look.between
