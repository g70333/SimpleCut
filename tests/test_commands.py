import json
import random
import time
from dataclasses import replace
from fractions import Fraction

import pytest

from simplecut.core.commands import Engine, trim_limits
from simplecut.core.model import (
    AUDIO,
    MOST_ZONES,
    VIDEO,
    Clip,
    Look,
    Media,
    Project,
    ProjectError,
    Track,
    Transition,
    Zone,
    check,
    clip_to_dict,
    from_dict,
    title_from,
    to_dict,
)
from simplecut.core.storage import load, save

MEDIA = 3  # premier numéro libre après les deux pistes de départ


@pytest.fixture
def engine():
    engine = Engine()
    engine.run("add_media", path="/a.mp4", name="a", duration="10", has_video=True, has_audio=True)
    return engine


def main(engine):
    return engine.project.on_track(engine.project.main_track.id)


def layout(engine):
    return [(c.start, c.length, c.source_in) for c in main(engine)]


def ids(engine):
    return [c.id for c in main(engine)]


def starts(engine):
    return [(c.id, c.start) for c in main(engine)]


def test_split_keeps_source_continuous(engine):
    engine.run("add_clip", media_id=MEDIA)
    engine.run("split", frame=100)
    assert layout(engine) == [(0, 100, 0), (100, 200, Fraction(10, 3))]


def test_split_on_edge_is_refused(engine):
    engine.run("add_clip", media_id=MEDIA)
    for frame in (0, 300, 999):
        with pytest.raises(ProjectError):
            engine.run("split", frame=frame)


def test_ripple_delete_closes_only_the_removed_space(engine):
    engine.run("add_clip", media_id=MEDIA, length=10)
    engine.run("add_clip", media_id=MEDIA, length=10)
    engine.run("add_clip", media_id=MEDIA, start=30, length=10)
    engine.run("delete_clips", clip_ids=[ids(engine)[0]], ripple=True)
    assert [c.start for c in main(engine)] == [0, 20]


def test_ripple_delete_several(engine):
    for _ in range(4):
        engine.run("add_clip", media_id=MEDIA, length=10)
    a, b, c, d = ids(engine)
    engine.run("delete_clips", clip_ids=[a, c], ripple=True)
    assert starts(engine) == [(b, 0), (d, 10)]


def test_reorder_by_dragging(engine):
    for length in (10, 20, 30):
        engine.run("add_clip", media_id=MEDIA, length=length)
    a, b, c = ids(engine)
    engine.run("move_clip", clip_id=c, start=2)  # sur la moitié gauche de a
    assert starts(engine) == [(c, 0), (a, 30), (b, 40)]
    engine.undo()
    engine.run("move_clip", clip_id=a, start=25)  # sur la moitié droite de b
    assert starts(engine) == [(b, 0), (a, 20), (c, 30)]
    engine.undo()
    for start in (50, 60):  # sur la moitié droite du dernier, ou juste après lui
        engine.run("move_clip", clip_id=a, start=start)
        assert starts(engine) == [(b, 0), (c, 20), (a, 50)]
        engine.undo()
    engine.run("move_clip", clip_id=a, start=70)  # plus loin, il se pose sans rien changer
    assert starts(engine) == [(b, 10), (c, 30), (a, 70)]


def test_small_move_in_a_tight_place_changes_nothing(engine):
    for _ in range(3):
        engine.run("add_clip", media_id=MEDIA, length=20)
    before = engine.project
    engine.run("move_clip", clip_id=ids(engine)[1], start=23)
    assert engine.project is before


def test_trim_limits(engine):
    engine.run("add_clip", media_id=MEDIA, source_in=1, length=30)
    clip = main(engine)[0]
    assert trim_limits(engine.project, clip, "start") == (0, 29)
    assert trim_limits(engine.project, clip, "end") == (1, 270)
    engine.run("trim_clip", clip_id=clip.id, edge="start", frame=10)
    assert layout(engine) == [(10, 20, Fraction(4, 3))]
    with pytest.raises(ProjectError):
        engine.run("trim_clip", clip_id=clip.id, edge="end", frame=9999)


def test_close_gap(engine):
    engine.run("add_clip", media_id=MEDIA, length=10)
    engine.run("add_clip", media_id=MEDIA, start=50, length=10)
    engine.run("close_gap", frame=20)
    assert [c.start for c in main(engine)] == [0, 10]


def test_group_is_atomic_and_undone_at_once(engine):
    before = engine.project
    engine.run_many([("add_clip", {"media_id": MEDIA}), ("split", {"frame": 50})])
    assert len(main(engine)) == 2
    engine.undo()
    assert engine.project is before
    with pytest.raises(ProjectError):
        engine.run_many([("add_clip", {"media_id": MEDIA}), ("split", {"frame": 9999})])
    assert engine.project is before


@pytest.fixture
def layered(engine):
    """Deux plans sonores, une photo et un bruitage ancrés au second."""
    engine.run(
        "add_media",
        path="/i",
        name="i",
        duration="5",
        has_video=True,
        has_audio=False,
        is_image=True,
    )
    engine.run("add_media", path="/s", name="s", duration="1", has_video=False, has_audio=True)
    engine.run("add_clip", media_id=MEDIA, length=100)
    engine.run("add_clip", media_id=MEDIA, length=100)
    image, sound = [m.id for m in engine.project.media][1:]
    engine.run("add_clip", media_id=image, start=120, length=30, track_id=0)
    engine.run("add_clip", media_id=sound, start=150, track_id=0)
    return engine


def by_media(engine, name):
    media = {m.name: m.id for m in engine.project.media}[name]
    return [c for c in engine.project.clips if c.media_id == media]


def test_sound_and_picture_are_linked(engine):
    engine.run("add_clip", media_id=MEDIA)
    picture, sound = engine.project.clips
    assert picture.link == sound.link != 0
    engine.run("trim_clip", clip_id=sound.id, edge="end", frame=200)
    engine.run("split", frame=80, clip_ids=[picture.id])
    assert sorted((c.start, c.length) for c in engine.project.clips) == [
        (0, 80),
        (0, 80),
        (80, 120),
        (80, 120),
    ]
    left, right = main(engine)
    assert left.link != right.link
    assert len(engine.project.partners(left)) == len(engine.project.partners(right)) == 1


def test_unlinked_sound_is_edited_alone_but_still_follows(engine):
    engine.run("add_clip", media_id=MEDIA, length=50)
    engine.run("add_clip", media_id=MEDIA, length=50)
    picture = main(engine)[1]
    sound = engine.project.partners(picture)[0]
    engine.run("unlink", clip_ids=[picture.id])
    engine.run("trim_clip", clip_id=sound.id, edge="end", frame=70)
    assert engine.project.get_clip(picture.id).length == 50
    engine.run("move_clip", clip_id=picture.id, start=300)
    assert engine.project.get_clip(sound.id).start == 300
    engine.run("move_clip", clip_id=sound.id, start=310)
    assert engine.project.get_clip(picture.id).start == 300
    engine.run("delete_clips", clip_ids=[sound.id])
    engine.project.get_clip(picture.id)
    other = [c.id for c in engine.project.clips if c.start == 0]
    with pytest.raises(ProjectError):
        engine.run("link", clip_ids=other)


def test_anchored_clips_follow_their_shot(layered):
    first, second = main(layered)
    [image], [sound] = by_media(layered, "i"), by_media(layered, "s")
    assert image.anchor == sound.anchor == second.id
    layered.run("delete_clips", clip_ids=[first.id], ripple=True)
    assert [c.start for c in by_media(layered, "i") + by_media(layered, "s")] == [20, 50]
    layered.undo()
    layered.run("move_clip", clip_id=second.id, start=0)
    assert [c.start for c in by_media(layered, "i") + by_media(layered, "s")] == [20, 50]
    layered.undo()
    layered.run("anchor", clip_ids=[image.id], to=0)
    layered.run("move_clip", clip_id=second.id, start=500)
    assert [c.start for c in by_media(layered, "i") + by_media(layered, "s")] == [120, 550]


def test_split_hands_over_the_anchor(layered):
    layered.run("split", frame=140, clip_ids=[main(layered)[1].id])
    left, right = main(layered)[1:]
    assert by_media(layered, "i")[0].anchor == left.id
    assert by_media(layered, "s")[0].anchor == right.id


def test_cut_away_the_left_or_right_of_one_shot(layered):
    """Les touches Q et D : seul le plan visé perd de la matière, la suite se recale."""
    first, second = main(layered)
    layered.run("trim_clip", clip_id=first.id, edge="start", frame=30, ripple=True)
    assert layout(layered) == [(0, 70, Fraction(1)), (70, 100, 0)]
    assert [c.start for c in by_media(layered, "i") + by_media(layered, "s")] == [90, 120]
    layered.undo()
    layered.run("trim_clip", clip_id=second.id, edge="start", frame=130, ripple=True)
    assert layout(layered) == [(0, 100, 0), (100, 70, Fraction(1))]
    # La photo commençait dans la partie retirée : elle se cale au début du plan.
    assert [c.start for c in by_media(layered, "i") + by_media(layered, "s")] == [100, 120]
    layered.undo()
    layered.run("trim_clip", clip_id=first.id, edge="end", frame=60, ripple=True)
    assert layout(layered) == [(0, 60, 0), (60, 100, 0)]
    layered.run("trim_clip", clip_id=first.id, edge="end", frame=100, ripple=True)
    assert layout(layered) == [(0, 100, 0), (100, 100, 0)]


def test_nothing_is_ever_overwritten(engine):
    engine.run("add_clip", media_id=MEDIA, length=100)
    for _ in range(3):
        engine.run("add_clip", media_id=MEDIA, start=10, length=20, track_id=0)
    assert len(engine.project.tracks) == 8
    assert len(engine.project.clips) == 8


def test_looks_are_validated(engine):
    engine.run("add_clip", media_id=MEDIA)
    clip = main(engine)[0].id
    engine.run("set_look", clip_ids=[clip], x=0.25, saturation=0)
    engine.run("set_look", clip_ids=[clip], opacity=0.5)
    assert engine.project.get_clip(clip).look == Look(x=0.25, saturation=0, opacity=0.5)
    for bad in (
        {"opacity": 2},
        {"x": float("nan")},
        {"inconnu": 1},
        {"scale": 0},
        {"crop_left": 0.6, "crop_right": 0.6},
    ):
        with pytest.raises(ProjectError):
            engine.run("set_look", clip_ids=[clip], **bad)


def test_anchor_loops_are_refused(layered):
    [image], [sound] = by_media(layered, "i"), by_media(layered, "s")
    layered.run("anchor", clip_ids=[image.id], to=sound.id)
    with pytest.raises(ProjectError):
        layered.run("anchor", clip_ids=[sound.id], to=image.id)


@pytest.mark.parametrize("seed", range(4))
def test_random_edits_undo_redo_and_replay(seed):
    """Mille actions au hasard : invariants tenus, annulation exacte, journal rejouable."""
    rng = random.Random(seed)
    engine = Engine()
    engine.run("add_media", path="/a", name="a", duration="7/3", has_video=True, has_audio=True)
    engine.run(
        "add_media",
        path="/i",
        name="i",
        duration="5",
        has_video=True,
        has_audio=False,
        is_image=True,
    )
    engine.run("add_media", path="/s", name="s", duration="2", has_video=False, has_audio=True)
    history, done = [engine.project], set()
    for _ in range(1000):
        project = engine.project
        clip = rng.choice(project.clips or (None,))
        one = clip and clip.id
        some = [c.id for c in rng.sample(project.clips, min(len(project.clips), 2))]
        frame = rng.randint(0, project.duration + 20)
        flag = rng.random() < 0.5
        media = rng.choice(project.media)
        kind = "video" if media.has_video else "audio"
        track = rng.choice([None, 0, *(t.id for t in project.tracks_of(kind))])
        any_track = rng.choice([None, 0, *(t.id for t in project.tracks)])
        name, args = rng.choice(
            [
                (
                    "add_clip",
                    {
                        "media_id": media.id,
                        "start": frame,
                        "track_id": track,
                        "length": rng.randint(1, 60),
                        "anchored": flag,
                    },
                ),
                ("split", {"frame": frame, "clip_ids": rng.choice([None, some])}),
                ("close_gap", {"frame": frame}),
                ("move_clip", {"clip_id": one, "start": frame, "track_id": any_track}),
                (
                    "trim_clip",
                    {
                        "clip_id": one,
                        "edge": rng.choice(["start", "end"]),
                        "frame": frame,
                        "ripple": flag,
                        "linked": rng.random() < 0.8,
                    },
                ),
                ("delete_clips", {"clip_ids": some, "ripple": flag}),
                ("unlink", {"clip_ids": some}),
                ("link", {"clip_ids": some}),
                ("anchor", {"clip_ids": some, "to": rng.choice([None, 0, one])}),
                ("set_look", {"clip_ids": some, "x": rng.random()}),
                ("set_track", {"track_id": project.tracks[0].id, "enabled": flag}),
            ]
        )
        if name in ("add_clip",) and len(project.clips) > 25:
            continue
        try:
            engine.run(name, **args)
        except ProjectError:
            continue
        done.add(name)
        if engine.project is not history[-1]:
            history.append(engine.project)
        if name not in ("delete_clips", "add_clip"):
            assert len(engine.project.clips) >= len(project.clips)
    assert len(history) > 200 and len(done) == 11
    final, journal = engine.project, engine.journal()
    for expected in reversed(history[:-1]):
        engine.undo()
        assert engine.project is expected
    while engine.redo_label:
        engine.redo()
    assert engine.project is final
    replay = Engine()
    replay.run_many(journal)
    assert replay.project == final
    assert from_dict(json.loads(json.dumps(to_dict(final)))) == final


def test_version_1_projects_still_open():
    data = {
        "version": "1",
        "fps": "30",
        "width": "1920",
        "height": "1080",
        "next_id": "4",
        "media": [
            {
                "id": 1,
                "path": "/a",
                "name": "a",
                "duration": "4",
                "has_video": 1,
                "has_audio": 1,
                "width": 1920,
                "height": 1080,
                "fps": "30",
            }
        ],
        "clips": [
            {"id": 2, "media_id": 1, "start": 0, "length": 50, "source_in": "0"},
            {"id": 3, "media_id": 1, "start": 60, "length": 50, "source_in": "1/3"},
        ],
    }
    project = from_dict(data)
    assert [(c.start, c.length) for c in project.on_track(project.main_track.id)] == [
        (0, 50),
        (60, 50),
    ]
    assert all(len(project.partners(c)) == 1 for c in project.clips)


def test_check_refuses_broken_projects(engine):
    engine.run("add_clip", media_id=MEDIA)
    data = to_dict(engine.project)
    [sequence] = data["sequences"]
    clip = sequence["clips"][0]
    for change in (
        {"fps": "0"},
        {"fps": "1/0"},
        {"width": 0},
        {"next_id": 1},
        {"version": 99},
        {"sequences": []},
        {"sequences": data["sequences"] * 2},
        {"sequences": [sequence | {"clips": sequence["clips"] * 2}]},
        {"sequences": [sequence | {"clips": [{**clip, "length": 301}]}]},
        {"sequences": [sequence | {"clips": [{**clip, "media_id": 7}]}]},
        {"sequences": [sequence | {"clips": [{**clip, "speed": "30"}]}]},
        {"sequences": [sequence | {"clips": [{**clip, "animations": {"flip_h": [[0, 1, []]]}}]}]},
        {"media": None},
    ):
        with pytest.raises(ProjectError):
            from_dict(data | change)
    check(Project())


# --- Images clés, vitesse, transitions, titres, séquences


def add(engine, length=100, **values):
    engine.run("add_clip", media_id=MEDIA, length=length, **values)
    return main(engine)[-1]


def test_keyframes_animate_a_setting(engine):
    clip = add(engine)
    engine.run("toggle_key", clip_ids=[clip.id], name="scale", frame=10)
    engine.run("set_look", clip_ids=[clip.id], frame=50, scale=2)
    engine.run("set_key", clip_id=clip.id, name="scale", at=10, ease=[0, 0, 1, 1])
    clip = main(engine)[0]
    assert [clip.look_at(f).scale for f in (0, 10, 30, 50, 90)] == [1, 1, 1.5, 2, 2]
    engine.run("set_key", clip_id=clip.id, name="scale", at=10, ease=[])
    assert main(engine)[0].look_at(49).scale == 1
    engine.run("set_key", clip_id=clip.id, name="scale", at=10, ease=[0.42, 0, 0.58, 1])
    smooth = main(engine)[0]
    assert 1 < smooth.look_at(15).scale < 1.1 and smooth.look_at(30).scale == pytest.approx(1.5)
    engine.run("set_key", clip_id=clip.id, name="scale", at=50, to=70, value=3)
    assert main(engine)[0].look_at(70).scale == 3
    with pytest.raises(ProjectError):
        engine.run("set_key", clip_id=clip.id, name="scale", at=70, to=10)
    engine.run("toggle_key", clip_ids=[clip.id], name="scale", frame=70)
    engine.run("toggle_key", clip_ids=[clip.id], name="scale", frame=10)
    assert not main(engine)[0].animations and main(engine)[0].look.scale == 1


def test_one_command_keys_the_whole_placement(engine):
    clip = add(engine)
    names = {"x", "y", "scale", "rotation", "opacity"}
    engine.run("toggle_keys", clip_ids=[clip.id], frame=10)
    assert {a.name for a in main(engine)[0].animations} == names
    engine.run("clear_keys", clip_ids=[clip.id], name="x", frame=10)
    engine.run("toggle_keys", clip_ids=[clip.id], frame=30)  # seulement ce qui est animé
    keys = {a.name: [k.at for k in a.keys] for a in main(engine)[0].animations}
    assert keys == {name: [10, 30] for name in names - {"x"}}
    engine.run("toggle_keys", clip_ids=[clip.id], frame=30)
    engine.run("toggle_keys", clip_ids=[clip.id], frame=10)
    assert not main(engine)[0].animations
    engine.undo()
    assert len(main(engine)[0].animations) == 4


def test_cutting_keeps_the_animation_in_place(engine):
    clip = add(engine)
    engine.run("toggle_key", clip_ids=[clip.id], name="x", frame=20)
    engine.run("set_look", clip_ids=[clip.id], frame=80, x=1)
    before = [main(engine)[0].look_at(f).x for f in range(100)]
    engine.run("split", frame=50)
    left, right = main(engine)
    after = [(left if f < 50 else right).look_at(f).x for f in range(100)]
    assert after == pytest.approx(before)
    engine.run("trim_clip", clip_id=right.id, edge="start", frame=60)
    assert main(engine)[1].look_at(70).x == pytest.approx(before[70])
    engine.run("set_look", clip_ids=[left.id], x=0.5)
    assert not main(engine)[0].animations


def test_speed_changes_the_length_and_the_rest_follows(engine):
    first, second = add(engine), add(engine)
    engine.run("set_speed", clip_ids=[first.id], speed="2")
    assert starts(engine) == [(first.id, 0), (second.id, 50)]
    fast = main(engine)[0]
    assert fast.length == engine.project.partners(fast)[0].length == 50
    assert fast.source_time(50, engine.project.fps) == Fraction(100, 30)
    engine.run("set_speed", clip_ids=[first.id], speed="1/2", ripple=False)
    assert starts(engine) == [(first.id, 0), (second.id, 200)]
    engine.run("split", frame=80)
    assert main(engine)[1].source_in == Fraction(40, 30)
    assert trim_limits(engine.project, main(engine)[0], "end", ripple=True)[1] == 600


@pytest.mark.parametrize("speeds", [("2", "2"), ("1/2", "1/2"), ("1/2", "2"), ("3/2", "3/4")])
@pytest.mark.parametrize("edges", [(20, 120), (-15, 80), (10, 60)])
def test_sound_with_its_own_edges_stays_in_step(engine, speeds, edges):
    """Le son peut commencer avant son image ou finir après : la vitesse ne le décale pas."""
    add(engine, length=60)
    clip = add(engine, source_in=1, length=100)
    last = add(engine, length=30)
    fps = engine.project.fps
    [sound] = engine.project.partners(clip)
    engine.run("unlink", clip_ids=[clip.id])
    for edge, frame in zip(("start", "end"), edges, strict=True):
        if edge == "end" and frame > 100 or frame < 0:  # la place est libre
            track = engine.project.get_clip(sound.id).track_id
            others = [c.id for c in engine.project.on_track(track) if c.id != sound.id]
            engine.run("delete_clips", clip_ids=others)
        engine.run("trim_clip", clip_id=sound.id, edge=edge, frame=clip.start + frame)
    engine.run("link", clip_ids=[clip.id, sound.id])
    heard = engine.project.get_clip(sound.id)
    content = [heard.source_time(f, fps) for f in (heard.start, heard.end)]
    engine.run("set_speed", clip_ids=[clip.id], speed=speeds[0], speed_end=speeds[1])
    image, heard = (engine.project.get_clip(i) for i in (clip.id, sound.id))
    for frame in range(max(image.start, heard.start), min(image.end, heard.end)):
        gap = image.source_time(frame, fps) - heard.source_time(frame, fps)
        assert abs(gap) < Fraction(1, 1000)
    after = [heard.source_time(f, fps) for f in (heard.start, heard.end)]
    if (speeds, edges[0]) == (("1/2", "2"), -15):
        content[0] = after[0]  # prolongée si tôt, l'allure serait nulle : le début est coupé
    assert after == pytest.approx(content, abs=0.12)  # le même passage, à l'arrondi près
    assert engine.project.get_clip(last.id).start == image.end


def test_variable_speed_is_continuous_across_cuts(engine):
    clip = add(engine, source_in=1)
    engine.run("set_speed", clip_ids=[clip.id], speed="1/2", speed_end="3/2")
    fps = engine.project.fps
    whole = main(engine)[0]
    assert whole.length == 100
    times = [whole.source_time(f, fps) for f in range(100)]
    engine.run("split", frame=30)
    left, right = main(engine)
    assert left.speed_end == right.speed == Fraction(4, 5)
    assert [(left if f < 30 else right).source_time(f, fps) for f in range(100)] == times
    low, high = trim_limits(engine.project, right, "end")
    assert high > right.end
    engine.run("trim_clip", clip_id=right.id, edge="end", frame=high)
    with pytest.raises(ProjectError):
        engine.run("trim_clip", clip_id=right.id, edge="end", frame=high + 1)


def test_transition_needs_two_touching_clips(engine):
    first, second = add(engine), add(engine)
    with pytest.raises(ProjectError):
        engine.run("set_transition", clip_ids=[first.id])
    engine.run("set_transition", clip_ids=[second.id], kind="wipe-left", length=20)
    main_id = engine.project.main_track.id
    mix = engine.project.mix_at(main_id, 95)
    assert (mix.before.id, mix.after.id, mix.start, mix.end) == (first.id, second.id, 90, 110)
    assert 0 < mix.progress(95) < 0.25 and engine.project.mix_at(main_id, 110) is None
    sound = engine.project.partners(second)[0]
    assert engine.project.mix_into(engine.project.get_clip(sound.id))
    engine.run("split", frame=150)
    assert [bool(c.transition) for c in main(engine)] == [False, True, False]
    engine.run("delete_clips", clip_ids=[first.id, engine.project.partners(first)[0].id])
    assert not any(c.transition for c in engine.project.clips)


def test_titles_behave_like_pictures(engine):
    add(engine)
    engine.run("add_title", start=10, text="Bonjour")
    [title] = [c for c in engine.project.clips if c.title]
    assert title.anchor == main(engine)[0].id and engine.project.source(title).name == "Bonjour"
    engine.run("set_title", clip_ids=[title.id], text="Salut\nà tous", color="#ff0000")
    engine.run("split", frame=40, clip_ids=[title.id])
    assert len([c for c in engine.project.clips if c.title]) == 2
    with pytest.raises(ProjectError):
        engine.run("set_title", clip_ids=[title.id], color="rouge")
    with pytest.raises(ProjectError):
        engine.run("set_speed", clip_ids=[title.id], speed=2)
    assert from_dict(json.loads(json.dumps(to_dict(engine.project)))) == engine.project


def test_nesting_and_opening_sequences(engine):
    first, second, third = add(engine), add(engine), add(engine)
    engine.run("add_title", start=120)
    title = next(c for c in engine.project.clips if c.title)
    engine.run("nest", clip_ids=[first.id, second.id, title.id], name="Intro")
    media = engine.project.media[-1]
    nested, last = main(engine)
    assert (nested.start, nested.length, nested.media_id) == (0, 200, media.id)
    assert last.id == third.id and media.name == "Intro"
    engine.run("open_sequence", sequence_id=media.id)
    assert len(engine.project.clips) == 5 and engine.project.duration == 270
    with pytest.raises(ProjectError):
        engine.run("add_clip", media_id=media.id)  # dans elle-même
    engine.run("add_clip", media_id=MEDIA, length=60)
    with pytest.raises(ProjectError):
        engine.run("remove_media", media_id=media.id)
    engine.run("open_sequence")
    assert engine.project.get_media(media.id).duration == Fraction(270, 30)
    assert len(main(engine)) == 2
    assert from_dict(json.loads(json.dumps(to_dict(engine.project)))) == engine.project
    engine.run("delete_clips", clip_ids=[c.id for c in engine.project.clips])
    engine.run("remove_media", media_id=media.id)
    assert not engine.project.others


@pytest.mark.parametrize("seed", range(12))
def test_random_edits_with_the_new_tools_stay_valid(engine, seed):
    rng = random.Random(seed)
    for _ in range(3):
        add(engine, length=rng.randrange(20, 90))
    for _ in range(150):
        project = engine.project
        clips = [c.id for c in project.clips]
        if not clips:
            engine.run("add_clip", media_id=MEDIA, length=50)
            continue
        some, frame = rng.choice(clips), rng.randrange(max(1, project.duration))
        sequences = [s.id for s in project.sequences]
        name, args = rng.choice([
            ("split", {"frame": frame}),
            ("set_speed", {"clip_ids": [some], "speed": Fraction(rng.randrange(1, 80), 20),
                           "speed_end": Fraction(rng.randrange(1, 80), 20),
                           "ripple": rng.random() < 0.5}),
            ("set_transition", {"clip_ids": [some], "length": rng.randrange(1, 60)}),
            ("add_title", {"start": frame}),
            ("toggle_key", {"clip_ids": [some], "name": "opacity", "frame": frame}),
            ("toggle_keys", {"clip_ids": [some], "frame": frame}),
            ("set_look", {"clip_ids": [some], "frame": frame, "opacity": rng.random()}),
            ("add_zone", {"clip_ids": [some, rng.choice(clips)], "x": rng.random()}),
            ("set_look", {"clip_ids": [some], "frame": frame, "zone1.x": rng.random()}),
            ("toggle_key", {"clip_ids": [some], "name": ["zone1.x", "zone1.y"], "frame": frame}),
            ("remove_zone", {"clip_ids": [some], "zone": rng.randrange(1, 4)}),
            ("nest", {"clip_ids": [some, rng.choice(clips)]}),
            ("open_sequence", {"sequence_id": rng.choice(sequences)}),
            ("move_clip", {"clip_id": some, "start": rng.randrange(400)}),
            ("trim_clip", {"clip_id": some, "edge": rng.choice(["start", "end"]),
                           "frame": frame, "ripple": rng.random() < 0.5}),
            ("delete_clips", {"clip_ids": [some], "ripple": rng.random() < 0.5}),
        ])  # fmt: skip
        try:
            engine.run(name, **args)
        except ProjectError as error:
            assert str(error) not in (
                "Deux clips se chevauchent", "Identifiants incohérents", "Séquences incohérentes",
                "Images clés incohérentes", "Ancrage incohérent", "Animation invalide",
                "Zones incohérentes",
            ), (name, args)  # fmt: skip
        low, high = trim_limits(engine.project, *(
            (rng.choice(engine.project.clips), "end") if engine.project.clips
            else (None, "")
        )) if engine.project.clips else (0, 0)  # fmt: skip
        assert low <= high
    replayed = Engine(engine._steps[0].project)
    for name, args in engine.journal():
        replayed.run(name, **args)
    assert replayed.project == engine.project
    assert from_dict(json.loads(json.dumps(to_dict(engine.project)))) == engine.project


def test_keys_move_ease_and_disappear_together(engine):
    clip = add(engine)
    for frame in (10, 40):
        engine.run("toggle_keys", clip_ids=[clip.id], frame=frame)
    engine.run("set_look", clip_ids=[clip.id], frame=40, scale=2)

    def places():
        return {tuple(k.at for k in a.keys) for a in main(engine)[0].animations}

    engine.run("move_keys", keys=[[clip.id, 40]], delta=20)
    assert places() == {(10, 60)} and main(engine)[0].look_at(60).scale == 2
    engine.run("ease_keys", keys=[[clip.id, 10]], ease=[])
    assert main(engine)[0].look_at(59).scale == 1
    engine.run("move_keys", keys=[[clip.id, 10], [clip.id, 60]], delta=5)
    assert places() == {(15, 65)}
    for keys, delta in (([[clip.id, 65]], 40), ([[clip.id, 15]], -16), ([[clip.id, 3]], 1)):
        with pytest.raises(ProjectError):
            engine.run("move_keys", keys=keys, delta=delta)
    engine.run("move_keys", keys=[[clip.id, 65]], delta=-50)  # remplace celle qui s'y trouve
    assert places() == {(15,)}
    engine.run("delete_keys", keys=[[clip.id, 15]])
    assert not main(engine)[0].animations and main(engine)[0].look.scale == 2


def copies(engine, clips):
    project = engine.project
    return [
        clip_to_dict(c)
        | {"main": c.track_id == project.main_track.id, "kind": project.get_track(c.track_id).kind}
        for c in clips
    ]


def test_paste_keeps_links_anchors_and_settings(engine):
    clip = add(engine)
    engine.run("add_title", start=20, length=30, text="Bonjour")
    engine.run("set_look", clip_ids=[clip.id], scale=1.5)
    before = {c.id for c in engine.project.clips}
    engine.run("paste_clips", clips=copies(engine, engine.project.clips), start=100)
    new = [c for c in engine.project.clips if c.id not in before]
    picture = next(c for c in new if c.track_id == engine.project.main_track.id)
    title = next(c for c in new if c.title)
    assert (picture.start, picture.look.scale, title.start) == (100, 1.5, 120)
    assert title.anchor == picture.id and len(new) == len(before)
    assert len(engine.project.partners(picture)) == len(engine.project.partners(clip))


def test_paste_in_the_middle_pushes_what_follows(engine):
    first, second = add(engine, 50), add(engine, 50)
    engine.run("paste_clips", clips=copies(engine, [first]), start=50)
    assert [(c.start, c.length) for c in main(engine)] == [(0, 50), (50, 50), (100, 50)]
    assert main(engine)[2].id == second.id
    with pytest.raises(ProjectError):
        engine.run("paste_clips", clips=[], start=0)


def test_paste_look_copies_settings_and_keys(engine):
    first, second = add(engine, 50), add(engine, 50)
    engine.run("set_look", clip_ids=[first.id], fade_in=0.5, x=0.2)
    engine.run("toggle_key", clip_ids=[first.id], name="scale", frame=5)
    source = clip_to_dict(engine.project.get_clip(first.id))
    engine.run("paste_look", clip_ids=[second.id], source=source)
    a, b = main(engine)
    assert (a.look, a.animations) == (b.look, b.animations) and b.start == 50


def test_paste_look_can_keep_to_the_colors(engine):
    first, second = add(engine, 50), add(engine, 50)
    values = {"lift_x": 0.2, "curve": [[0, 0], [0.5, 0.6], [1, 1]], "x": 0.3, "tint": 0.1}
    engine.run("set_look", clip_ids=[first.id], **values)
    engine.run("toggle_key", clip_ids=[first.id], name=["gain_x", "scale"], frame=5)
    engine.run("set_look", clip_ids=[second.id], y=0.4, saturation=0.0)
    engine.run("toggle_key", clip_ids=[second.id], name=["y", "gamma"], frame=60)
    source = clip_to_dict(engine.project.get_clip(first.id))
    engine.run("paste_look", clip_ids=[second.id], source=source, color=True)
    a, b = main(engine)
    assert b.look.color == a.look.color and (b.look.x, b.look.y) == (0, 0.4)
    assert [a.name for a in b.animations] == ["y", "gain_x"]


def test_color_settings_are_checked_and_kept(engine, tmp_path):
    clip = add(engine, 50)
    for wrong in (
        {"curve": [[0, 0], [0, 1]]},  # deux sorties pour une entrée
        {"curve": [[0.5, 0], [0.2, 1]]},
        {"curve_red": [[0, 0], [1, 1.2]]},
        {"curve_red": [[0, float("nan")]]},
        {"hue_hue": [0.1, 0.2]},
        {"hue_luma": [[i / 40, 0] for i in range(40)]},
        {"lift": 1.5},
        {"lut_amount": -0.1},
    ):
        with pytest.raises(ProjectError):
            engine.run("set_look", clip_ids=[clip.id], **wrong)
    values = {
        "curve": [[0, 0.1], [1, 1]],
        "hue_hue": [[0.3, 0.6]],
        "gain_y": -0.2,
        "lut": "/a.cube",
    }
    engine.run("set_look", clip_ids=[clip.id], **values)
    assert clip_to_dict(main(engine)[0])["look"] == {
        "gain_y": -0.2, "curve": ((0, 0.1), (1, 1)), "hue_hue": ((0.3, 0.6),), "lut": "/a.cube",
    }  # fmt: skip
    save(engine.project, tmp_path / "a.scut")
    assert load(tmp_path / "a.scut") == engine.project


def test_a_screen_is_checked_kept_and_animated(engine, tmp_path):
    first, second = add(engine, 50), add(engine, 50)
    for wrong in (
        {"screen": "vert"},
        {"screen": "#808080"},
        {"screen": 3},
        {"screen": None},
        {"screen_soft": 1.5},
        {"screen_spill": -0.1},
    ):
        with pytest.raises(ProjectError):
            engine.run("set_look", clip_ids=[first.id], **wrong)
    engine.run("set_look", clip_ids=[first.id, second.id], screen="#46b955", screen_soft=0.3)
    engine.run("toggle_key", clip_ids=[first.id], name="screen_clean", frame=0)
    engine.run("set_look", clip_ids=[first.id], frame=40, screen_clean=0.45)
    with pytest.raises(ProjectError):
        engine.run("toggle_key", clip_ids=[first.id], name="screen", frame=0)
    first, second = main(engine)
    assert second.look.cutout == ("#46b955", 0.05, 0.1, 1.0, 0.0, 0.3, "")
    assert first.look_at(20).cutout[1] == pytest.approx(0.25) and first.look_at(20).screen_soft
    save(engine.project, tmp_path / "a.scut")
    assert load(tmp_path / "a.scut") == engine.project
    engine.run("set_look", clip_ids=[first.id, second.id], screen="")
    assert all(clip.look.cutout is None for clip in main(engine))
    # Un collage de l'étalonnage laisse le fond de chaque clip comme il est.
    engine.run("set_look", clip_ids=[second.id], screen="#46b955")
    source = clip_to_dict(engine.project.get_clip(first.id))
    engine.run("paste_look", clip_ids=[second.id], source=source, color=True)
    assert main(engine)[1].look.screen == "#46b955"
    engine.run("paste_look", clip_ids=[second.id], source=source)
    assert main(engine)[1].look.screen == ""


def test_the_values_of_a_wheel_are_animated_together(engine):
    clip, names = add(engine, 50), ["lift_x", "lift_y", "lift"]
    engine.run("set_look", clip_ids=[clip.id], lift_x=0.2)
    engine.run("toggle_key", clip_ids=[clip.id], name="lift_x", frame=10)
    engine.run("toggle_key", clip_ids=[clip.id], name=names, frame=10)  # complète
    assert [a.name for a in main(engine)[0].animations] == names
    engine.run("set_look", clip_ids=[clip.id], frame=30, lift_x=0.4, lift_y=0.1)
    engine.run("clear_keys", clip_ids=[clip.id], name=names, frame=30)
    look = main(engine)[0].look
    assert not main(engine)[0].animations and (look.lift_x, look.lift_y) == (0.4, 0.1)
    with pytest.raises(ProjectError):
        engine.run("toggle_key", clip_ids=[clip.id], name=["lift", "curve"], frame=0)


# --- Zones d'étalonnage


def zones(engine):
    return [clip.look.zones for clip in main(engine)]


def test_a_zone_is_set_on_the_whole_selection(engine):
    first, second = add(engine, 50), add(engine, 50)
    engine.run("add_zone", clip_ids=[first.id], shape="gradient", exposure=-1)
    engine.run("add_zone", clip_ids=[first.id, second.id], x=0.2, curve=[[0, 0.1], [1, 1]])
    assert engine.undo_label == "Ajouter une zone"
    # Le même numéro partout, pour les régler ensemble.
    assert [[zone.id for zone in found] for found in zones(engine)] == [[1, 2], [2]]
    both = [first.id, second.id]
    engine.run("set_look", clip_ids=both, **{"zone2.saturation": 0.4, "zone2.invert": True})
    assert all(found[-1].saturation == 0.4 and found[-1].invert for found in zones(engine))
    engine.run("set_look", clip_ids=[second.id], **{"zone2.x": 0.5, "zone2.rotation": 350})
    changes = {"zone2.x": 0.1, "zone2.rotation": 20, "zone2.width": -9, "exposure": 0.5}
    engine.run("adjust_look", clip_ids=both, **changes)
    (gradient, a), (b,) = zones(engine)
    assert gradient == Zone(shape="gradient", exposure=-1)
    assert (a.x, b.x, a.rotation, b.rotation) == (0.3, 0.6, 20, 10) and a.width == b.width == 0.01
    assert [clip.look.exposure for clip in main(engine)] == [0.5, 0.5]
    with pytest.raises(ProjectError, match="Zone introuvable"):  # le deuxième ne l'a pas
        engine.run("set_look", clip_ids=both, **{"zone1.exposure": 1})
    engine.run("remove_zone", clip_ids=both, zone=1)
    engine.run("remove_zone", clip_ids=both, zone=2)
    assert zones(engine) == [(), ()]
    with pytest.raises(ProjectError, match="Zone introuvable"):
        engine.run("remove_zone", clip_ids=both, zone=2)
    engine.undo()
    engine.undo()
    assert zones(engine) == [(gradient, a), (b,)]


def test_zone_settings_are_checked(engine, tmp_path):
    clip = add(engine, 50)
    engine.run("add_zone", clip_ids=[clip.id])
    for wrong in (
        "zone2.x", "zone0.x", "zone01.x", "zone1.", "zone1.id", "zone1.scale", "zone1.zones",
        "zone1.nope", "zone.x", "zone1.x.y", "x.zone1",
    ):  # fmt: skip
        for command in ("set_look", "adjust_look"):
            with pytest.raises(ProjectError):
                engine.run(command, clip_ids=[clip.id], **{wrong: 0.1})
        with pytest.raises(ProjectError):
            engine.run("toggle_key", clip_ids=[clip.id], name=wrong, frame=0)
    for name, value in (
        ("width", 0), ("soft", 1.1), ("hue_width", 0.6), ("amount", -0.1), ("x", float("nan")),
        ("shape", "étoile"), ("curve", [[0, 0], [0, 1]]), ("lift", 2),
    ):  # fmt: skip
        with pytest.raises(ProjectError):
            engine.run("set_look", clip_ids=[clip.id], **{f"zone1.{name}": value})
        with pytest.raises(ProjectError):
            engine.run("add_zone", clip_ids=[clip.id], **{name: value})
    for wrong in ([{"id": 1}, {"id": 1}], [{"id": 0}], [{"nope": 1}], [3], 3):
        with pytest.raises(ProjectError):
            engine.run("set_look", clip_ids=[clip.id], zones=wrong)
    for _ in range(MOST_ZONES - 1):
        engine.run("add_zone", clip_ids=[clip.id])
    with pytest.raises(ProjectError, match="au plus"):
        engine.run("add_zone", clip_ids=[clip.id])
    engine.run("set_look", clip_ids=[clip.id], **{"zone8.hue": 0.6, "zone8.lut": "/a.cube"})
    saved = clip_to_dict(main(engine)[0])["look"]["zones"]
    assert saved[0] == {"id": 1} and saved[7] == {"id": 8, "hue": 0.6, "lut": "/a.cube"}
    assert engine.project.luts == {"/a.cube"}
    save(engine.project, tmp_path / "a.scut")
    assert load(tmp_path / "a.scut") == engine.project


def test_a_zone_is_animated_like_a_clip(engine):
    clip, place = add(engine, 100), ["zone1.x", "zone1.y"]
    engine.run("add_zone", clip_ids=[clip.id], x=0.25)
    engine.run("toggle_key", clip_ids=[clip.id], name=place, frame=10)
    engine.run("set_look", clip_ids=[clip.id], frame=50, **{"zone1.x": 0.75, "zone1.exposure": 1})
    engine.run("ease_keys", keys=[[clip.id, 10]], ease=[0, 0, 1, 1])
    now = main(engine)[0]
    assert now.look_at(30).zone(1) == Zone(x=0.5, exposure=1)
    engine.run("adjust_look", clip_ids=[clip.id], frame=30, **{"zone1.x": 0.1, "zone1.y": 0.2})
    assert main(engine)[0].look_at(30).zone(1) == Zone(x=0.6, y=0.2, exposure=1)
    engine.undo()
    engine.run("split", frame=30)
    left, right = main(engine)
    assert left.look_at(20) == now.look_at(20) and right.look_at(40) == now.look_at(40)
    engine.run("clear_keys", clip_ids=[right.id], name="zone1.x", frame=40)
    assert [a.name for a in main(engine)[1].animations] == ["zone1.y"]
    assert main(engine)[1].look.zone(1).x == pytest.approx(0.625)
    engine.run("move_keys", keys=[[left.id, 10]], delta=-5)
    engine.run("delete_keys", keys=[[left.id, 5]])
    engine.run("remove_zone", clip_ids=[left.id, right.id], zone=1)
    assert all(not c.animations and not c.look.zones for c in main(engine))


def test_colors_are_pasted_with_their_zones(engine):
    first, second = add(engine, 50), add(engine, 50)
    engine.run("add_zone", clip_ids=[first.id], shape="rectangle")
    engine.run("toggle_key", clip_ids=[first.id], name=["zone1.amount", "x"], frame=5)
    for _ in range(3):
        engine.run("add_zone", clip_ids=[second.id])
    engine.run("toggle_key", clip_ids=[second.id], name=["zone3.x", "y"], frame=60)
    source = clip_to_dict(engine.project.get_clip(first.id))
    engine.run("paste_look", clip_ids=[second.id], source=source, color=True)
    a, b = main(engine)
    assert a.look.zones == b.look.zones and [n.name for n in b.animations] == ["y", "zone1.amount"]
    # Remplacer toutes les zones ne garde pas les images clés de zones disparues.
    engine.run("set_look", clip_ids=[second.id], zones=[{"id": 7, "tint": 0.2}])
    assert [n.name for n in main(engine)[1].animations] == ["y"]
    assert main(engine)[1].look.zones == (Zone(id=7, tint=0.2),)
    for zones in ([], [{"id": 2}]):  # une image clé sans sa zone rend le projet incohérent
        broken = clip_to_dict(engine.project.get_clip(first.id))
        broken["look"]["zones"] = zones
        with pytest.raises(ProjectError):
            engine.run("paste_look", clip_ids=[second.id], source=broken)


def test_markers(engine, tmp_path):
    for frame in (50, 10):
        engine.run("toggle_marker", frame=frame)
    engine.run("set_marker", frame=10, to=20, name=" Intro ")
    assert [(m.at, m.name) for m in engine.project.markers] == [(20, "Intro"), (50, "")]
    engine.run("toggle_marker", frame=50)
    save(engine.project, tmp_path / "a.scut")
    assert load(tmp_path / "a.scut") == engine.project
    engine.run("add_sequence", name="Autre")
    engine.run("open_sequence", sequence_id=engine.project.media[-1].id)
    assert not engine.project.shown_markers
    engine.run("toggle_marker", frame=3)
    engine.run("open_sequence", sequence_id=0)
    assert [m.at for m in engine.project.shown_markers] == [20]
    engine.run("remove_media", media_id=engine.project.media[-1].id)
    assert len(engine.project.markers) == 1


# --- Plusieurs clips à la fois


@pytest.fixture
def four(engine):
    """Quatre plans sonores de 50 images, collés, et un titre sur le deuxième et le quatrième."""
    for _ in range(4):
        engine.run("add_clip", media_id=MEDIA, length=50, source_in="2")
    engine.run("add_title", start=60, length=20)
    track = engine.project.tracks_of(VIDEO)[1].id
    engine.run("add_title", start=160, length=20, track_id=track)
    return engine


def titles(engine):
    return [c for c in engine.project.clips if c.title]


def in_step(project):
    """Chaque son montre le même instant que son image, où qu'ils soient."""
    clips = [c for c in project.clips if c.link and c.speed == c.speed_end == 1]
    begins = {}
    for c in clips:
        begins.setdefault(c.link, set()).add(c.source_in - Fraction(c.start) / project.fps)
    return all(len(values) == 1 for values in begins.values())


def order(engine):
    """Rang d'origine de chaque plan principal, avec son début."""
    first = min(c.id for c in engine.project.clips)
    return [((c.id - first) // 2, c.start) for c in main(engine)]


def move(engine, clip, start, others, **values):
    engine.run("move_clip", clip_id=clip.id, start=start, others=[c.id for c in others], **values)
    assert in_step(engine.project)


def test_a_selection_keeps_its_gaps(four):
    first, second = titles(four)
    move(four, first, first.start - 40, [second])
    assert [c.start for c in titles(four)] == [20, 120]
    assert [c.anchor for c in titles(four)] == [ids(four)[0], ids(four)[2]]  # le plan dessous
    move(four, titles(four)[1], 0, titles(four)[:1])  # s'arrête au début du montage
    assert [c.start for c in titles(four)] == [0, 100]
    four.undo()
    four.undo()
    assert [c.start for c in titles(four)] == [60, 160]


def test_a_selection_changes_rank_as_one(four):
    a, b, c, d = main(four)
    move(four, a, c.start + 30, [b])  # tenu par le premier, passé la moitié du troisième
    assert order(four) == [(2, 0), (0, 50), (1, 100), (3, 150)]
    assert [t.start for t in titles(four)] == [110, 160]  # chacun suit son plan
    four.undo()
    move(four, b, d.start + 30, [a])  # tenu par le second
    assert order(four) == [(2, 0), (3, 50), (0, 100), (1, 150)]
    four.undo()
    move(four, d, 10, [c])
    assert order(four) == [(2, 0), (3, 50), (0, 100), (1, 150)]
    four.undo()
    before = four.project
    move(four, b, b.start + 20, [a])  # pas assez loin : rien ne change
    assert four.project is before


def test_scattered_clips_gather_where_they_are_dropped(four):
    a, b, c, d = main(four)
    move(four, d, b.start + 10, [a])
    assert order(four) == [(0, 0), (3, 50), (1, 100), (2, 150)]
    four.undo()
    move(four, a, d.end, [c])  # contre le dernier
    assert order(four) == [(1, 0), (3, 50), (0, 100), (2, 150)]
    four.undo()
    move(four, a, d.end + 60, [c])  # plus loin il y a la place : l'écart reste
    assert order(four) == [(1, 50), (3, 150), (0, 260), (2, 360)]
    four.undo()
    before = four.project
    move(four, a, 20, [c])
    assert four.project is before


def test_a_gap_travels_with_its_neighbours(four):
    a, b, c, d = main(four)
    four.run("trim_clip", clip_id=a.id, edge="end", frame=40)  # un trou de 10 entre a et b
    move(four, a, c.start + 30, [b])
    assert order(four) == [(2, 0), (0, 50), (1, 100), (3, 150)]


def test_a_selection_goes_up_and_down_the_tracks(four):
    main_track, upper = (t.id for t in four.project.tracks_of(VIDEO))
    a, b, c, d = main(four)
    first, second = titles(four)
    for held, target in ((a, upper), (first, 0)):  # chacun monte d'une piste, quitte à en créer
        move(four, held, held.start, [a if held is first else first], track_id=target)
        assert order(four) == [(1, 50), (2, 100), (3, 150)]  # le plan laisse sa place vide
        tracks = [t.id for t in four.project.tracks_of(VIDEO)]
        places = [four.project.get_clip(i).track_id for i in (a.id, first.id, second.id)]
        assert len(tracks) == 3 and places == [tracks[1], tracks[2], tracks[1]]
        four.undo()
    # Les titres descendent, se collent, et la suite s'écarte.
    move(four, first, c.start, [second], track_id=main_track)
    assert [(c.start, c.length, bool(c.title)) for c in main(four)] == [
        (0, 50, False),
        (50, 50, False),
        (100, 20, True),
        (120, 20, True),
        (140, 50, False),
        (190, 50, False),
    ]
    assert four.project.tracks_of(VIDEO)[1:] == [] and not any(c.anchor for c in titles(four))


def test_a_selection_is_trimmed_by_the_same_amount(four):
    a, b, c, d = main(four)
    options = {"edge": "end", "others": [b.id, c.id]}
    four.run("trim_clip", clip_id=a.id, frame=40, ripple=True, **options)
    assert starts(four) == [(a.id, 0), (b.id, 40), (c.id, 80), (d.id, 120)]
    assert [c.length for c in main(four)] == [40, 40, 40, 50] and in_step(four.project)
    assert [t.start for t in titles(four)] == [50, 130]
    four.undo()
    four.run("trim_clip", clip_id=a.id, frame=40, **options)
    assert starts(four) == [(a.id, 0), (b.id, 50), (c.id, 100), (d.id, 150)]
    four.undo()
    four.run("trim_clip", clip_id=b.id, edge="start", frame=70, ripple=True, others=[d.id])
    assert starts(four) == [(a.id, 0), (b.id, 50), (c.id, 80), (d.id, 130)]
    assert [t.start for t in titles(four)] == [50, 130] and in_step(four.project)
    four.undo()
    # Chacun s'arrête à sa propre limite.
    first, second = titles(four)
    four.run("trim_clip", clip_id=first.id, edge="end", frame=95, others=[second.id])
    four.run("trim_clip", clip_id=first.id, edge="end", frame=61, others=[a.id])
    assert [t.length for t in titles(four)] == [1, 35] and main(four)[0].length == 16


def test_looks_change_from_what_each_clip_has(four):
    first, second = titles(four)
    four.run("set_look", clip_ids=[second.id], scale=2, x=0.3, rotation=350)
    four.run("toggle_key", clip_ids=[first.id], name="scale", frame=first.start)
    values = {"scale": 0.5, "x": 0.1, "rotation": 20}
    four.run("adjust_look", clip_ids=[first.id, second.id], frame=second.start, **values)
    first, second = titles(four)
    assert (second.look.scale, second.look.x, second.look.rotation) == (1, 0.4, 10)
    assert first.look.x == 0.1 and first.look_at(first.start).scale == 0.5  # toute la courbe
    four.run("adjust_look", clip_ids=[first.id], frame=first.start + 10, scale=3)
    [animation] = titles(four)[0].animations
    assert [(k.at, k.value) for k in animation.keys] == [(0, 0.5), (10, 1.5)]
    four.run("adjust_look", clip_ids=[first.id, second.id], opacity=-3)
    assert [t.look.opacity for t in titles(four)] == [0, 0]
    with pytest.raises(ProjectError):
        four.run("adjust_look", clip_ids=[first.id], flip_h=1)


def test_media_are_added_one_after_the_other(layered):
    image, sound = [m.id for m in layered.project.media][1:]
    layered.run("add_clips", media_ids=[MEDIA, sound, image], start=100)
    lengths = [c.length for c in main(layered)]
    assert lengths == [100, 300, 150, 100]
    assert [c.start for c in by_media(layered, "s")] == [100, 600]
    known = {t.id for t in layered.project.tracks_of(VIDEO)}
    layered.run("add_clips", media_ids=[image, image], start=400, track_id=0)
    [new] = [t.id for t in layered.project.tracks_of(VIDEO) if t.id not in known]
    assert [c.start for c in layered.project.on_track(new)] == [400, 550]


def test_a_leading_sound_stays_in_step_at_the_very_start(four):
    a, b, *_ = main(four)
    four.run("trim_clip", clip_id=b.id, edge="start", frame=60, ripple=True, linked=False)
    [sound] = four.project.partners(four.project.get_clip(b.id))
    assert sound.start == 40 and in_step(four.project)  # le son arrive avant l'image
    whole = sorted(four.project.with_partners({a.id}))
    four.run("delete_clips", clip_ids=whole, ripple=True)
    [sound] = four.project.partners(four.project.get_clip(b.id))
    assert sound.start == 0 and in_step(four.project)


@pytest.mark.parametrize("seed", range(6))
def test_random_selections_stay_valid_and_in_step(four, seed):
    rng, moved = random.Random(seed), 0
    four.run("add_media", path="/s", name="s", duration="9", has_video=False, has_audio=True)
    sound = four.project.media[-1].id
    for start in (0, 90):
        four.run("add_clip", media_id=sound, start=start, length=60, track_id=0)
    for _ in range(250):
        project = four.project
        clips = project.clips
        held = rng.choice(clips)
        others = [c.id for c in rng.sample(clips, rng.randrange(len(clips))) if c.id != held.id]
        kind = project.get_track(held.track_id).kind
        name, args = rng.choice([
            ("move_clip", {"start": max(0, held.start + rng.randrange(-150, 150)),
                           "track_id": rng.choice([None, None, 0,
                                                   *(t.id for t in project.tracks_of(kind))]),
                           "anchored": rng.random() < 0.8}),
            ("trim_clip", {"edge": rng.choice(["start", "end"]),
                           "frame": rng.randrange(held.start - 9, held.end + 9),
                           "ripple": rng.random() < 0.6, "linked": rng.random() < 0.7}),
        ])  # fmt: skip
        try:
            result = four.run(name, clip_id=held.id, others=others, **args)
        except ProjectError as error:
            assert str(error) == "Impossible de rogner aussi loin"
            continue
        moved += result is not project
        assert in_step(result), (name, args)
        assert {c.id for c in result.clips} == {c.id for c in clips}
        if name == "move_clip":
            assert all(result.get_clip(c.id).length == c.length for c in clips if not c.link)
            # Les plans choisis gardent leur ordre, et les autres le leur.
            group = project.with_partners({held.id, *others})
            home = project.main_track.id
            stayed = {c.id for c in project.on_track(home)} & {c.id for c in result.on_track(home)}
            for part in (stayed & group, stayed - group):
                before = [c.id for c in project.on_track(home) if c.id in part]
                assert before == [c.id for c in result.on_track(home) if c.id in part]
    assert moved > 100


def test_a_selection_of_a_thousand_clips_stays_quick():
    """Un geste recalcule tout le montage à chaque mouvement de la souris."""
    engine = Engine()
    engine.run("add_media", path="/a", name="a", duration="9999", has_video=True, has_audio=True)
    title, clips = title_from({"text": "a"}), []
    video, audio = engine.project.tracks[0].id, engine.project.tracks[1].id
    for i in range(1000):
        number, start = 10 + 3 * i, 60 * i
        clips += [
            Clip(number, MEDIA, video, start, 60, link=number),
            Clip(number + 1, MEDIA, audio, start, 60, link=number),
        ]
        if i % 3 == 0:
            clips.append(Clip(number + 2, 0, 5, start, 40, anchor=number, title=title))
    tracks = (engine.project.tracks[0], Track(5, VIDEO), engine.project.tracks[1])
    project = replace(engine.project, tracks=tracks, next_id=9000).with_clips(clips)
    engine.reset(project)
    chosen = [c.id for c in main(engine)[::2]]
    begin = time.perf_counter()
    engine.preview("move_clip", clip_id=chosen[0], start=30_000, others=chosen[1:])
    engine.preview("trim_clip", clip_id=chosen[0], edge="end", frame=50, ripple=True, others=chosen)
    assert (
        time.perf_counter() - begin < 2
    )  # environ 0,1 s, avec de la marge pour les machines lentes


def test_lookups_agree_with_a_full_scan():
    """Les recherches rapides des longs montages répondent comme un parcours de tous les clips."""
    rng = random.Random(7)
    tracks = (Track(2, VIDEO), Track(3, VIDEO), Track(4, AUDIO))
    clips = []
    for track in tracks:
        at = 0
        for _ in range(40):
            mix = None
            if rng.random() < 0.6:
                align = rng.choice(("center", "before", "after"))
                mix = Transition("dissolve", rng.randint(2, 40), align=align)
            clip = Clip(10 + len(clips), 1, track.id, at, rng.randint(1, 30), transition=mix)
            clips.append(clip)
            at = clip.end + rng.choice((0, 0, 0, 9))
    media = Media(1, "/a", "a", Fraction(100), True, True)
    project = Project(media=(media,), tracks=tracks, next_id=500).with_clips(clips)
    check(project)
    for frame in (Fraction(i, 2) for i in range(-2, 2 * project.duration + 4)):
        shown = [c for c in project.clips if c.start <= frame < c.end]
        assert project.clips_at(frame) == shown
        soon = [c for c in project.clips if frame < c.start <= frame + 12]
        assert list(project.starting(frame, frame + 12)) == soon
        for track in tracks:
            mixes = [project.mix_into(c) for c in project.on_track(track.id)]
            active = [m for m in mixes if m and m.start <= frame < m.end]
            assert [project.mix_at(track.id, frame)] == (active or [None])
    assert project.find_clip(10) == clips[0] and project.find_clip(9) is None
