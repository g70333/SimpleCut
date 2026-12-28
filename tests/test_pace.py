"""Vitesse à plusieurs points : ce qui se joue, à quel instant, après une coupe comme avant."""

import random
from fractions import Fraction

import numpy as np
import pytest
from test_commands import add, engine, main  # noqa: F401

from simplecut.core import pace
from simplecut.core.model import ProjectError, from_dict, to_dict
from simplecut.core.storage import load, save
from simplecut.media.stretch import Path
from simplecut.script.api import Project, Session
from simplecut.speech.captions import source_times

SLOW = [[0, 1], [0.4, 0.25], [0.6, 0.25], [1, 1]]


def curve(engine, clip, points=SLOW, **values):  # noqa: F811
    engine.run("set_speed_curve", clip_ids=[clip.id], points=points, **values)
    return engine.project.get_clip(clip.id)


@pytest.mark.parametrize("smooth", [True, False])
def test_the_same_passage_is_played_at_each_speed(engine, smooth):  # noqa: F811
    clip = add(engine, source_in=1, length=100)
    fps, end = engine.project.fps, clip.source_time(clip.end, engine.project.fps)
    slow = curve(engine, clip, smooth=smooth)
    # 40 images à 62,5 % de moyenne, 20 à 25 %, puis 40 à 62,5 %
    assert slow.length == round(64 + 80 + 64)
    assert float(slow.source_time(slow.end, fps) - end) == pytest.approx(0, abs=0.6 / 30)
    middle = slow.start + slow.length // 2
    assert slow.speed_at(middle) == Fraction(1, 4)
    assert float(slow.source_time(middle, fps)) == pytest.approx(1 + 50 / 30, abs=0.01)
    times = [slow.source_time(f, fps) for f in range(slow.start, slow.end + 1)]
    assert times == sorted(times)
    [sound] = engine.project.partners(slow)
    assert (sound.start, sound.end, sound.ramp) == (slow.start, slow.end, slow.ramp)


def test_a_smooth_change_has_no_corner():
    ramp = pace.laid([(Fraction(0), Fraction(1)), (Fraction(1), Fraction(3))], Fraction(200), True)
    end = ramp[-1].at
    first = pace.speed_at(ramp, Fraction(1)) - 1
    assert 0 < first < Fraction(2) / end / 5, "elle part doucement"
    assert pace.speed_at(ramp, end + 50) == 3 and pace.speed_at(ramp, Fraction(-50)) == 1


def test_the_quick_and_the_exact_agree(engine):  # noqa: F811
    dice = random.Random(3)
    for _ in range(20):
        points = [[dice.random(), dice.uniform(0.05, 8)] for _ in range(dice.randrange(1, 6))]
        ramp = pace.laid(
            [(Fraction(a), Fraction(s)) for a, s in points], Fraction(90), dice.random() < 0.5
        )
        ramp = pace.shifted(ramp, dice.randrange(-40, 40))
        places = [Fraction(dice.randrange(-3000, 9000), 40) for _ in range(30)]
        exact = [float(pace.travelled(ramp, p)) for p in places]
        assert pace.travelled_all(ramp, np.array(places, float)) == pytest.approx(exact, abs=1e-6)
    clip = curve(engine, add(engine, source_in=1))
    fps = engine.project.fps
    exact = [float(clip.source_time(f, fps)) for f in range(clip.start, clip.end + 1)]
    assert source_times(clip, fps) == pytest.approx(exact)
    length = clip.length * 1600
    heard = Path(clip, length)(np.arange(clip.length + 1) * 1600.0) / 48000
    assert heard == pytest.approx(exact, abs=1e-6)
    assert Path(clip, length)(1600.0 * 9) / 48000 == pytest.approx(exact[9])


def test_a_cut_changes_nothing_of_what_is_shown(engine):  # noqa: F811
    clip = curve(engine, add(engine, source_in=1))
    fps = engine.project.fps
    times = [clip.source_time(f, fps) for f in range(clip.length)]
    engine.run("split", frame=70)
    engine.run("split", frame=110)
    parts = main(engine)
    assert len(parts) == 3
    shown = [next(c for c in parts if c.start <= f < c.end) for f in range(clip.length)]
    assert [c.source_time(f, fps) for f, c in enumerate(shown)] == times
    engine.run("trim_clip", clip_id=parts[1].id, edge="start", frame=80)
    trimmed = engine.project.get_clip(parts[1].id)
    place = trimmed.start
    assert trimmed.source_time(place, fps) == times[80] and trimmed.speed == trimmed.speed_at(place)


def test_a_sound_with_its_own_edges_stays_in_step(engine):  # noqa: F811
    clip = add(engine, source_in=1, length=100)
    [sound] = engine.project.partners(clip)
    engine.run("unlink", clip_ids=[clip.id])
    engine.run("trim_clip", clip_id=sound.id, edge="start", frame=20)
    engine.run("trim_clip", clip_id=sound.id, edge="end", frame=70)
    engine.run("link", clip_ids=[clip.id, sound.id])
    fps = engine.project.fps
    for points in (SLOW, [[0, 3], [0.5, 0.5], [1, 2]]):
        curve(engine, clip, points)
        image, heard = (engine.project.get_clip(i) for i in (clip.id, sound.id))
        for frame in range(heard.start, heard.end):
            gap = image.source_time(frame, fps) - heard.source_time(frame, fps)
            assert abs(gap) < Fraction(1, 1000)
        assert float(heard.source_time(heard.start, fps)) == pytest.approx(1 + 20 / 30, abs=0.12)
        assert float(heard.source_time(heard.end, fps)) == pytest.approx(1 + 70 / 30, abs=0.12)


def test_a_curve_can_be_edited_again_and_removed(engine):  # noqa: F811
    clip = add(engine, length=100)
    slow = curve(engine, clip)
    again = pace.along(slow.ramp, slow.length)
    assert [at for at, _speed in again] == pytest.approx([0, 0.4, 0.6, 1], abs=0.01)
    assert [speed for _at, speed in again] == [1, 0.25, 0.25, 1]
    engine.run("set_speed", clip_ids=[clip.id], speed=1)
    back = engine.project.get_clip(clip.id)
    assert back.length == pytest.approx(100, abs=1) and not back.paced


def test_it_is_saved(engine, tmp_path):  # noqa: F811
    curve(engine, add(engine))
    save(engine.project, tmp_path / "a.scut")
    assert load(tmp_path / "a.scut") == engine.project == from_dict(to_dict(engine.project))


@pytest.mark.parametrize("points", [[], [[0, 0]], [[0, 30]], [[2, 1]], [["a", 1]], [[0]]])
def test_impossible_curves_are_refused(engine, points):  # noqa: F811
    clip = add(engine)
    with pytest.raises(ProjectError):
        curve(engine, clip, points)


def test_from_a_script(engine):  # noqa: F811
    add(engine, length=100)
    session = Session(engine)
    Project(session).timeline.clips[0].speed_curve({0: 1, 0.5: 0.5, 1: 1})
    assert main(engine)[0].length == round(100 / 0.75)
