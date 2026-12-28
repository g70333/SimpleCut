"""Son posé dans l'espace : ce que la caméra en entend, et l'effet Doppler."""

import wave

import numpy as np
import pytest

from simplecut.core.commands import Engine
from simplecut.core.model import AUDIO, ProjectError, from_dict, to_dict
from simplecut.core.storage import load, save
from simplecut.media.placed import SPEED, path_of
from simplecut.media.source import probe
from simplecut.media.timeline import TimelineAudio
from simplecut.render import space

RATE = 48000


@pytest.fixture
def tone(tmp_path):
    """Un son de 440 Hz, le même des deux côtés, pendant quatre secondes."""
    path = tmp_path / "note.wav"
    data = 0.25 * np.sin(2 * np.pi * 440 * np.arange(4 * RATE) / RATE)
    with wave.open(str(path), "wb") as file:
        file.setnchannels(2)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes((np.stack([data, data], axis=1) * 32767).astype("<i2").tobytes())
    return str(path)


@pytest.fixture
def scene(tone):
    """Une scène ouverte de quatre secondes, sa caméra, et la source au milieu du cadre."""
    engine = Engine()
    engine.run("add_scene", seconds=4)
    engine.run("open_sequence", sequence_id=engine.project.media[-1].id)
    engine.run("add_media", **probe(tone))
    engine.run("add_sources", media_ids=[engine.project.media[-1].id])
    return engine


def source(engine):
    return next(c for c in engine.project.clips if c.look.placed)


def camera(engine):
    return next(c for c in engine.project.clips if c.rig == "camera")


def animate(engine, clip, name, keys):
    engine.run("set_look", clip_ids=[clip.id], **{name: keys[0][1]})
    engine.run("toggle_key", clip_ids=[clip.id], name=name, frame=clip.start)
    for at, value, _ease in keys:
        engine.run("set_look", clip_ids=[clip.id], frame=clip.start + at, **{name: value})
    for at, _value, ease in keys:
        engine.run("set_key", clip_id=clip.id, name=name, at=at, ease=ease)


def mixed(engine, start, count):
    audio = TimelineAudio()
    try:
        parts = [audio.read(engine.project, start + at, 1024) for at in range(0, count, 1024)]
        return np.concatenate(parts)
    finally:
        audio.close()


def force(data):
    return np.sqrt((data**2).mean(axis=0))


def pitch(data):
    """Hauteur moyenne, d'après les passages par zéro."""
    line = data.sum(axis=1)
    rises = np.flatnonzero((line[:-1] < 0) & (line[1:] >= 0))
    exact = rises + line[rises] / (line[rises] - line[rises + 1])
    return (len(exact) - 1) / (exact[-1] - exact[0]) * RATE


def test_in_the_middle_of_the_frame_it_sounds_like_any_clip(scene):
    placed = mixed(scene, 24000, 8192)
    scene.run("set_look", clip_ids=[source(scene).id], placed=False)
    assert placed == pytest.approx(mixed(scene, 24000, 8192), abs=1e-4)


def test_volume_and_side_follow_the_camera(scene):
    clip, eye = source(scene), camera(scene)
    near = force(mixed(scene, 24000, 8192))
    scene.run("set_look", clip_ids=[clip.id], z=10)
    far = force(mixed(scene, 24000, 8192))
    assert far[0] == pytest.approx(far[1]) and far[0] < near[0] / 5
    scene.run("set_look", clip_ids=[eye.id], z=10)  # la caméra l'a rejoint
    assert force(mixed(scene, 24000, 8192)) == pytest.approx(near, rel=1e-3)
    scene.run("set_look", clip_ids=[clip.id], x=2)
    left, right = force(mixed(scene, 24000, 8192))
    assert right > 3 * left
    scene.run("set_look", clip_ids=[eye.id], turn_y=180)  # elle lui tourne le dos
    left, right = force(mixed(scene, 24000, 8192))
    assert left > 3 * right


@pytest.mark.parametrize("speakers", [6, 8])
def test_behind_the_camera_the_back_speakers_play(scene, speakers):
    scene.run("set_speakers", speakers=speakers)
    scene.run("set_look", clip_ids=[source(scene).id], z=-6)
    levels = force(mixed(scene, 24000, 8192))
    assert levels[4:6].min() > 0 and levels[:4].max() == 0


def test_a_passing_sound_is_higher_then_lower(scene):
    clip = source(scene)
    linear = [0, 0, 1, 1]
    last = clip.length - 1
    keys = [[0, -20, linear], [last, 20, linear]]
    animate(scene, clip, "z", keys)
    rate = 40 / (last / float(scene.project.fps)) / SPEED
    before, after = mixed(scene, 24000, 24576), mixed(scene, 130000, 24576)
    assert pitch(before) == pytest.approx(440 * (1 + rate), rel=1e-3)
    assert pitch(after) == pytest.approx(440 * (1 - rate), rel=1e-3)
    scene.run("set_look", clip_ids=[clip.id], doppler=0)
    assert pitch(mixed(scene, 24000, 24576)) == pytest.approx(440, rel=1e-4)


def test_playing_from_the_middle_gives_the_same_sound(scene):
    ease = [0.42, 0, 0.58, 1]
    clip = source(scene)
    keys = [[0, -3, ease], [clip.length - 1, 3, ease]]
    animate(scene, clip, "x", keys)
    whole = mixed(scene, 0, 96 * 1024)
    assert mixed(scene, 48 * 1024, 48 * 1024) == pytest.approx(whole[48 * 1024 :], abs=1e-5)
    jumps = np.abs(np.diff(whole, axis=0)).max()
    assert jumps < 0.25 * 2 * np.pi * 440 / RATE * 2, "aucun claquement"


def test_the_path_is_what_the_picture_shows(scene):
    """Même place et même œil que l'image, instant par instant, caméras coupées comprises."""
    clip, eye = source(scene), camera(scene)
    ease, last = [0.42, 0, 0.58, 1], clip.length - 1
    for name, end in {
        "x": 1,
        "z": 4,
        "turn_y": 50,
        "turn_x": 20,
        "rotation": 30,
        "lens": 80,
    }.items():
        keys = [[0, 40 if name == "lens" else 0, ease], [last, end, ease]]
        animate(scene, eye, name, keys)
    scene.run("set_look", clip_ids=[clip.id], x=0.5, y=-0.5, z=3)
    path, size = path_of(scene.project, source(scene)), (scene.project.width, scene.project.height)
    for frame in (0, 17, last // 2, last):
        look = camera(scene).look_at(frame)
        spot = np.array(scene.project.place_of(source(scene), frame)) * [size[0], size[1], size[1]]
        apart = (spot - space.eye(size, look)) / size[1]
        away = np.linalg.norm(apart)
        right, _down, _ahead = (space.turned(look) @ space.spun(look.rotation)).T @ apart
        assert path.levels[frame] == pytest.approx(min(1, 1.5 / away))
        assert (path.gains[frame, 1] > path.gains[frame, 0]) == (right > 0)


def test_a_camera_cut_is_not_a_movement(scene):
    clip = source(scene)
    scene.run("split", clip_ids=[camera(scene).id], frame=clip.length // 2)
    second = [c for c in scene.project.clips if c.rig == "camera"][-1]
    scene.run("set_look", clip_ids=[second.id], z=30)
    path = path_of(scene.project, source(scene))
    assert path.delays is None and path.levels[0] > path.levels[-1]


def test_an_attached_sound_goes_with_its_object(scene):
    scene.run("add_slot")
    held = scene.project.clips[[c.rig for c in scene.project.clips].index("slot")]
    clip = source(scene)
    scene.run("set_look", clip_ids=[clip.id], x=1)
    scene.run("carry_sounds", clip_ids=[clip.id], to=held.id)
    keys = [[0, 0, [0, 0, 1, 1]], [held.length - 1, 10, [0, 0, 1, 1]]]
    animate(scene, held, "z", keys)
    last = held.length - 1
    assert scene.project.place_of(source(scene), 0) == (0, 0, 0)
    assert scene.project.place_of(source(scene), last) == (0, 0, 10)
    scene.run("split", clip_ids=[held.id], frame=last // 2)
    assert scene.project.place_of(source(scene), last)[2] == pytest.approx(10)
    assert path_of(scene.project, source(scene)).levels[-1] < 0.2
    scene.run("carry_sounds", clip_ids=[clip.id])
    assert source(scene).carrier == 0 and source(scene).look.placed


def test_what_a_sound_refuses(scene):
    clip = source(scene)
    with pytest.raises(ProjectError):
        scene.run("carry_sounds", clip_ids=[clip.id], to=camera(scene).id)
    with pytest.raises(ProjectError):
        scene.run("carry_sounds", clip_ids=[camera(scene).id], to=0)


def test_it_is_saved_and_a_lost_object_lets_go(scene, tmp_path):
    scene.run("add_slot")
    held = next(c for c in scene.project.clips if c.rig == "slot")
    scene.run("carry_sounds", clip_ids=[source(scene).id], to=held.id)
    save(scene.project, tmp_path / "a.scut")
    again = load(tmp_path / "a.scut")
    assert again == scene.project == from_dict(to_dict(scene.project))
    scene.run("delete_clips", clip_ids=[held.id])
    assert source(scene).carrier == 0


def test_a_scene_in_the_montage_keeps_its_place(scene):
    scene.run("set_look", clip_ids=[source(scene).id], x=2)
    inside = mixed(scene, 24000, 8192)
    number = scene.project.current
    scene.run("open_sequence", sequence_id=0)
    scene.run("add_clips", media_ids=[number])
    assert any(scene.project.get_track(c.track_id).kind == AUDIO for c in scene.project.clips)
    assert mixed(scene, 24000, 8192) == pytest.approx(inside, abs=1e-4)
