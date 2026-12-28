"""Rythme d'une musique, sons qui claquent, et montage calé dessus."""

import wave

import numpy as np
import pytest

from simplecut.core.commands import Engine
from simplecut.core.model import ProjectError
from simplecut.media import reaction, rhythm
from simplecut.media.loudness import Loudness, measure
from simplecut.media.source import SAMPLE_RATE, probe
from simplecut.script.api import Clip, Project, Session
from simplecut.script.examples import EXAMPLES
from simplecut.script.runner import execute

RATE = SAMPLE_RATE


def write_sound(path, data):
    with wave.open(str(path), "wb") as file:
        file.setnchannels(2)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes((np.clip(np.repeat(data, 2), -1, 1) * 32767).astype("<i2").tobytes())
    return str(path)


def drums(pace, bars=8, offset=0.4):
    """Grosse caisse, caisse claire et cymbale. Renvoie le son et l'instant de chaque temps."""
    noise, beat = np.random.default_rng(1), 60 / pace
    t = np.arange(RATE // 4) / RATE
    kick = 0.8 * np.sin(2 * np.pi * (50 * t + 6 * (1 - np.exp(-t * 30)))) * np.exp(-t * 14)
    snare = 0.4 * noise.normal(size=len(t)) * np.exp(-t * 25)
    hat = 0.1 * noise.normal(size=len(t)) * np.exp(-t * 90)
    times = offset + beat * np.arange(bars * 4)
    data = np.zeros(int((times[-1] + 1) * RATE))
    for index, time in enumerate(times):
        # Un seul coup grave par mesure : c'est lui qui en marque le début.
        for sound, at in ((snare if index % 4 else kick, time), (hat, time + beat / 2)):
            first = int(at * RATE)
            data[first : first + len(sound)] += sound
    return data, times


@pytest.fixture(scope="module")
def music(tmp_path_factory):
    data, times = drums(120)
    return write_sound(tmp_path_factory.mktemp("rhythm") / "musique.wav", data), times


@pytest.mark.parametrize("pace", [84, 100, 128, 150])
def test_beats_fall_on_the_drums(tmp_path, pace):
    data, times = drums(pace)
    found = rhythm.beats(rhythm.hear(write_sound(tmp_path / "a.wav", data)))
    assert len(found) == pytest.approx(len(times), abs=1)
    assert np.abs(found[:, None] - times).min(axis=1).max() < 0.03


def test_silence_noise_and_short_sounds_have_no_beat(tmp_path):
    noise = np.random.default_rng(2).normal(size=RATE * 8) * 0.05
    for data in (np.zeros(RATE * 4), noise, np.zeros(200)):
        heard = rhythm.hear(write_sound(tmp_path / "a.wav", data))
        assert not len(rhythm.beats(heard))
        assert np.isfinite(heard.attacks).all()
    assert not len(rhythm.hits(rhythm.hear(write_sound(tmp_path / "b.wav", np.zeros(RATE)))))


def test_levels_tell_low_sounds_from_high_ones(tmp_path):
    t = np.arange(RATE * 2) / RATE
    data = np.where(t < 1, np.sin(2 * np.pi * 60 * t), np.sin(2 * np.pi * 6000 * t)) * 0.5
    levels = rhythm.hear(write_sound(tmp_path / "a.wav", data)).levels
    assert levels["low"][50] == pytest.approx(0.5 / np.sqrt(2), rel=0.05)  # sa puissance
    assert levels["high"][150] == pytest.approx(0.5 / np.sqrt(2), rel=0.05)
    assert levels["low"][150] < 0.01 and levels["high"][50] < 0.01
    assert len(levels["all"]) >= 200


def test_hits_are_found_in_a_noisy_scene(tmp_path):
    noise, times = np.random.default_rng(3), [0.5, 1.1, 1.9, 2.0, 3.3]
    data = noise.normal(size=RATE * 4) * 0.004
    burst = noise.normal(size=RATE // 5) * np.exp(-np.arange(RATE // 5) / 2000) * 0.5
    for time in times:
        data[int(time * RATE) :][: len(burst)] += burst
    heard = rhythm.hear(write_sound(tmp_path / "a.wav", data))
    found = rhythm.hits(heard)
    # Deux coups trop proches n'en font qu'un.
    assert found == pytest.approx([0.5, 1.1, 1.9, 3.3], abs=0.04)
    assert len(rhythm.hits(heard, 1)) >= len(found) >= len(rhythm.hits(heard, 0))


def test_one_beat_in_four_starts_on_the_bar(music):
    path, times = music
    heard = rhythm.hear(path)
    beats = rhythm.beats(heard)
    assert rhythm.counted(heard, beats, 4) == pytest.approx(times[::4], abs=0.03)
    assert rhythm.counted(heard, beats, 4, 1)[0] == pytest.approx(times[1], abs=0.03)
    assert len(rhythm.counted(heard, beats, 0.5)) == 2 * len(beats) - 1


@pytest.fixture
def song(engine, music):
    """Un rush de quatre secondes, et la musique dessous."""
    engine.run("add_clip", media_id=engine.project.media[0].id)
    engine.run("add_media", **probe(music[0]))
    engine.run("add_clip", media_id=engine.project.media[-1].id, start=0, track_id=0)
    project = Project(Session(engine))
    [track] = project.timeline.audio[1:]
    return project, project.timeline.video[0].clips[0], track.clips[0]


def test_a_script_cuts_marks_and_moves_on_the_beat(song, music):
    project, shot, sound = song
    beats = sound.beats()
    assert beats[:4] == pytest.approx(music[1][:4], abs=0.04)
    project.timeline.mark(beats[:5], "temps")
    project.timeline.mark(beats[0])  # déjà là : rien de plus
    assert len(project.timeline.markers) == 5


def test_markers_are_added_once_and_cleared_together(engine):
    engine.run("add_markers", frames=[30, 60, 30])
    assert [m.at for m in engine.project.shown_markers] == [30, 60]
    with pytest.raises(ProjectError):
        engine.run("add_markers", frames=[60])
    engine.run("clear_markers")
    with pytest.raises(ProjectError):
        engine.run("clear_markers")


def test_beats_follow_the_place_the_trim_and_the_speed(song, music):
    _project, _shot, sound = song
    sound.move(1)
    assert sound.beats()[0] == pytest.approx(music[1][0] + 1, abs=0.04)
    sound.trim(start=2.2)
    assert sound.beats()[0] >= 2.2
    sound.speed = 2
    gaps = np.diff(sound.beats())
    assert np.median(gaps) == pytest.approx(0.25, abs=0.02)


def test_many_cuts_are_one_step_and_keep_the_sound_linked(engine):
    engine.run("add_clip", media_id=engine.project.media[0].id)
    picture, sound = engine.project.clips
    engine.run("split_at", frames=[90, 30, 30, 0, 500], clip_ids=[picture.id])
    main = engine.project.on_track(engine.project.main_track.id)
    assert [(c.start, c.end) for c in main] == [(0, 30), (30, 90), (90, 120)]
    assert main[0].id == picture.id and len(engine.project.clips) == 6
    assert all(len(engine.project.partners(c)) == 1 for c in main)
    engine.undo()
    assert engine.project.clips == (picture, sound)
    with pytest.raises(ProjectError):
        engine.run("split_at", frames=[0, 120], clip_ids=[picture.id])


def test_a_setting_follows_the_sound(song, music):
    _project, shot, sound = song
    shot.react(sound, "scale", 1.2, "low", release=0.2)
    keys = shot._data.animation("scale")
    beat = round(music[1][4] * 30)  # la deuxième grosse caisse
    assert keys.value_at(beat + 1) > 1.15 and keys.value_at(beat - 3) < 1.03
    assert all(1 <= key.value <= 1.2 for key in keys.keys)
    assert len(keys.keys) < shot._data.length  # les images inutiles sont retirées
    before = shot._data
    shot.react(sound, "scale", 1.2, "low", release=0.2)  # relancer ne s'ajoute pas
    assert shot._data == before
    with pytest.raises(ProjectError):
        shot.react(sound, "scale", 1.2, "basses")
    with pytest.raises(ProjectError):
        shot.react(sound, "font", 1.2)


def test_a_reaction_stays_within_limits_and_out_of_reach_is_still(song):
    project, shot, sound = song
    shot.react(sound, "opacity", -3)
    assert all(0 <= key.value <= 1 for key in shot._data.animation("opacity").keys)
    sound.move(10)
    clip, heard = sound._hearing()
    _id, _name, keys = reaction.reaction(
        project._session.model, clip, heard, shot._data, "exposure", 2.0
    )
    assert {value for _at, value in keys} == {0.0}


def test_a_nested_sequence_has_no_sound_to_hear(engine):
    engine.run("add_clip", media_id=engine.project.media[0].id)
    engine.run("nest", clip_ids=[c.id for c in engine.project.clips])
    clip = Clip(Session(engine), engine.project.clips[0].id)
    with pytest.raises(ProjectError):
        clip.beats()


def test_a_take_goes_to_its_own_track(video):
    engine = Engine()
    engine.run("add_media", **probe(video))
    engine.run("add_clip", media_id=engine.project.media[0].id)
    take = {"path": "/tmp/Voix 1.wav", "name": "Voix 1.wav", "duration": "2.5"}
    engine.run("add_take", **take, start=30, length=60, source_in="0.25")
    track = engine.project.tracks[-1]
    [clip] = engine.project.on_track(track.id)
    assert track.name == "Voix" and (clip.start, clip.length) == (30, 60)
    assert clip.source_in * 4 == 1 and clip.anchor
    engine.run("add_take", **take, start=120, length=60)
    assert len(engine.project.on_track(track.id)) == 2
    engine.run("add_take", **take, start=40, length=60)  # la place est prise
    assert len(engine.project.tracks) == 4
    engine.undo()
    assert len(engine.project.tracks) == 3


def test_running_loudness_agrees_with_the_whole_measure():
    noise = np.random.default_rng(4).normal(size=(RATE * 6, 2)).astype(np.float32) * 0.05
    noise[RATE * 2 : RATE * 3] = 0  # un silence ne compte pas
    meter = Loudness()
    assert meter.now[1] == -np.inf
    for start in range(0, len(noise), 1024):
        now, whole = meter.hear(noise[start : start + 1024])
    assert whole == pytest.approx(measure(lambda a, n: noise[a : a + n], len(noise)), abs=0.1)
    assert now == pytest.approx(whole, abs=0.5)
    for _ in range(200):
        now, whole = meter.hear(np.zeros((1024, 2), np.float32))
    assert now == -np.inf and whole > -40


@pytest.mark.parametrize("name", ["Couper au rythme de la musique", "L'image bat avec les basses"])
def test_the_examples_change_the_shots(song, name):
    project, shot, sound = song
    before = project._session.model.clips
    execute(EXAMPLES[name], Session(project._session.engine, [sound._id]))
    after = project._session.model.clips
    assert len(after) > len(before) or shot._data.animation("aberration")


def test_many_cuts_in_an_animated_shot_change_nothing_to_see(song):
    project, shot, sound = song
    engine = project._session.engine
    values = np.random.default_rng(5).random(3600)
    engine.run("add_title", start=0, length=3600)
    title = next(c for c in engine.project.clips if c.title)
    moves = [[title.id, "opacity", [[at, value] for at, value in enumerate(values.tolist())]]]
    engine.run("follow", moves=moves)
    engine.run("split_at", frames=list(range(15, 3600, 15)), clip_ids=[title.id])
    pieces = [c for c in engine.project.clips if c.title]
    assert len(pieces) == 240 and pieces[0].id == title.id
    assert max(len(c.animation("opacity").keys) for c in pieces) < 400
    for piece in pieces[::20]:
        seen = [piece.look_at(f).opacity for f in range(piece.start, piece.end)]
        assert seen == pytest.approx(values[piece.start : piece.end].tolist())
