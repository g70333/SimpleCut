"""Effets sonores : le son qu'ils donnent, et la console."""

from fractions import Fraction

import numpy as np
import pytest

from simplecut.core.commands import Engine
from simplecut.core.model import (
    SOUND_PART,
    ProjectError,
    Sound,
    from_dict,
    in_zone,
    part_of,
    to_dict,
)
from simplecut.core.sounds import CHAINS, SOUNDS
from simplecut.core.storage import load, save
from simplecut.media.sounds import STAGES, Rack, tail
from simplecut.media.source import SAMPLE_RATE as SR
from simplecut.media.timeline import TimelineAudio

LONG = 2 * SR


def tone(frequency, seconds=2.0, level=0.3):
    return level * np.sin(2 * np.pi * frequency * np.arange(int(seconds * SR)) / SR)


def source(*sides):
    data = np.stack(sides if len(sides) == 2 else sides * 2, axis=1).astype(np.float32)

    def get(start, count):
        output = np.zeros((count, 2), np.float32)
        low, high = max(start, 0), min(start + count, len(data))
        if low < high:
            output[low - start : high - start] = data[low:high]
        return output

    return get


def heard(get, *sounds, start=0, count=LONG, curves=None):
    return Rack().read(tuple(sounds), curves or {}, get, start, count)


def effect(kind, **values):
    return Sound(kind=kind, **{**SOUNDS[kind].start, **values})


def peak(data):
    """Fréquence la plus forte de la voie gauche."""
    spectrum = np.abs(np.fft.rfft(data[:, 0] * np.hanning(len(data))))
    return np.argmax(spectrum) * SR / len(data)


def level(data):
    return 20 * np.log10(np.sqrt((data**2).mean()) + 1e-9)


VOICE = tone(140) * (0.6 + 0.4 * np.sin(np.arange(LONG) / 4000)) + tone(420, level=0.1)


@pytest.mark.parametrize("kind", SOUNDS)
def test_every_effect_gives_the_same_sound_from_anywhere(kind):
    get = source(VOICE, VOICE * 0.5 + tone(700, level=0.05))
    for mode in SOUNDS[kind].modes or ("",):
        curve = ((0.2, 0.8), (0.7, 0.3)) if kind == "eq" else ()
        sound = effect(kind, mode=mode, curve=curve)
        rack = Rack()
        state = object()
        whole = np.concatenate(
            [rack.read((sound,), {}, get, i, 1024, state, i > 0) for i in range(0, LONG, 1024)]
        )[:LONG]
        part = heard(get, sound, start=50_001, count=7000)
        assert np.abs(part - whole[50_001:57_001]).max() < 1e-5
        assert np.isfinite(whole).all() and whole.dtype == np.float32
        assert np.abs(whole).max() < 1.2 and level(whole) > level(get(0, LONG)) - 20
        if kind not in ("place", "limiter", "gate"):  # sans fichier, ou rien à retenir
            assert np.abs(whole - get(0, LONG)).max() > 0.01


def test_the_catalogue_matches_the_engine():
    assert set(SOUNDS) == set(STAGES)
    engine = Engine()
    for _label, _group, chain in CHAINS.values():
        engine.run("set_sounds", track_id=0, sounds=chain)
        assert [s.kind for s in engine.project.master.sounds] == [s["kind"] for s in chain]


def test_reverb_and_echo_ring_after_the_sound():
    click = np.zeros(LONG)
    click[1000] = 0.9
    echo = heard(source(click), effect("echo", time=0.25, feedback=0.5, damp=0.0, mix=0.5))
    for number in (1, 2, 3):
        place = 1000 + number * SR // 4
        assert np.argmax(np.abs(echo[place - 50 : place + 50, 0])) == 50
    first, second = (np.abs(echo[1000 + n * SR // 4, 0]) for n in (1, 2))
    assert 0.4 < second / first < 0.6
    sides = heard(source(click), effect("echo", time=0.25, width=1.0, damp=0.0, mix=0.5))
    assert abs(sides[1000 + SR // 4, 1]) < 1e-3 < abs(sides[1000 + SR // 4, 0])
    assert abs(sides[1000 + SR // 2, 0]) < 1e-3 < abs(sides[1000 + SR // 2, 1])
    room = heard(source(click), effect("reverb", size=1.0, mix=1.0))
    early, late = level(room[2000:8000]), level(room[SR - 6000 : SR])
    assert early > late + 25  # s'éteint en une seconde
    assert tail((effect("reverb", size=1.0),)) > 1
    assert tail((effect("reverb", on=False),)) == 0


def test_pitch_moves_the_note_and_keeps_the_duration():
    for semitones in (-12, -5, 7, 12):
        out = heard(source(tone(440)), effect("pitch", semitones=semitones, formant=semitones))
        assert peak(out[SR // 2 :]) == pytest.approx(440 * 2 ** (semitones / 12), rel=0.01)
        assert level(out[SR // 4 : -SR // 4]) == pytest.approx(level(tone(440)), abs=1.5)


def test_filters_and_equalizer():
    low, high = tone(100), tone(6000)
    keep = effect("filter", mode="low", cutoff=700.0, resonance=0.0)
    assert level(heard(source(low), keep)) > level(low) - 1
    assert level(heard(source(high), keep)) < level(high) - 50
    keep = effect("filter", mode="high", cutoff=700.0, resonance=0.0)
    assert level(heard(source(low), keep)) < level(low) - 50
    # 1 kHz est à 0,566 de la largeur ; tout en haut, c'est 24 dB de plus.
    x = np.log(1000 / 20) / np.log(1000)
    curve = effect("eq", curve=((x - 0.02, 0.75), (x + 0.02, 0.75)))
    assert level(heard(source(tone(1000)), curve)) == pytest.approx(level(tone(1000)) + 12, abs=0.3)


def test_dynamics():
    loud, soft = tone(300, level=0.8), tone(300, level=0.01)
    get = source(np.concatenate([soft, loud]))
    squeeze = effect("compressor", threshold=-30.0, ratio=10.0, gain=0.0)
    out = heard(get, squeeze, count=2 * LONG)
    assert level(out[SR : 2 * SR - 2000]) == pytest.approx(level(soft), abs=0.3)
    assert -32 < level(out[3 * SR :]) + 3 < -24
    out = heard(get, effect("gate", threshold=-30.0), count=2 * LONG)
    assert level(out[SR : 2 * SR - 2000]) < -90
    assert level(out[3 * SR :]) == pytest.approx(level(loud), abs=0.1)
    out = heard(get, effect("limiter", threshold=-12.0, gain=6.0), count=2 * LONG)
    assert np.abs(out).max() <= 10 ** (-12 / 20) + 1e-6


def test_around_the_head():
    noise = np.random.default_rng(1).standard_normal(LONG) * 0.1
    right = heard(source(noise), effect("around", angle=90.0, distance=0.0))
    assert level(right[:, 1]) > level(right[:, 0]) + 5
    left = heard(source(noise), effect("around", angle=-90.0, distance=0.0))
    assert level(left[:, 0]) == pytest.approx(level(right[:, 1]), abs=0.1)
    # L'oreille la plus loin entend 0,65 ms plus tard.
    a, b = right[SR : SR + 9600, 1], right[SR : SR + 9600, 0]
    lag = np.argmax(np.correlate(b, a, "full")) - (len(a) - 1)
    assert 25 <= lag <= 36
    far = heard(source(noise), effect("around", angle=90.0, distance=1.0))
    assert level(far) < level(right) - 10


def test_an_animated_setting_moves_during_the_sound():
    get = source(np.random.default_rng(1).standard_normal(LONG) * 0.1)
    curves = {"sound1.cutoff": lambda places: np.interp(places, [0, LONG], [200, 15000])}
    out = heard(get, effect("filter", mode="low"), curves=curves)
    assert level(out[-SR // 4 :]) > level(out[: SR // 4]) + 8


# --- Commandes


@pytest.fixture
def engine(sound_file):
    engine = Engine()
    engine.run(
        "add_media", path=sound_file, name="note", duration="4", has_video=False, has_audio=True
    )
    engine.run("add_clip", media_id=engine.project.media[0].id, start=0)
    return engine


@pytest.fixture
def sound_file(tmp_path):
    import wave

    path = str(tmp_path / "note.wav")
    with wave.open(path, "wb") as file:
        file.setnchannels(2), file.setsampwidth(2), file.setframerate(SR)
        data = (tone(440, 4.0)[:, None] * [1, 1] * 32767).astype("<i2")
        file.writeframes(data.tobytes())
    return path


def only(engine):
    [clip] = engine.project.clips
    return clip


def test_names():
    assert part_of("sound3.mix") == (SOUND_PART + 3, "mix")
    assert in_zone(SOUND_PART + 3, "mix") == "sound3.mix"


def test_sounds_of_a_clip(engine):
    clip = only(engine).id
    engine.run("add_sound", kind="reverb", clip_ids=[clip])
    engine.run("add_sound", kind="filter", clip_ids=[clip], cutoff=300)
    assert [(s.id, s.kind) for s in only(engine).look.sounds] == [(1, "reverb"), (2, "filter")]
    engine.run("set_look", clip_ids=[clip], **{"sound2.cutoff": 500, "sound1.on": False})
    assert only(engine).look.setting("sound2.cutoff") == 500
    engine.run("move_sound", sound=2, to=0, clip_ids=[clip])
    assert [s.id for s in only(engine).look.sounds] == [2, 1]
    engine.run("toggle_key", clip_ids=[clip], name="sound2.cutoff", frame=0)
    engine.run("set_look", clip_ids=[clip], frame=30, **{"sound2.cutoff": 5000})
    assert only(engine).look_at(15).setting("sound2.cutoff") == pytest.approx(2750)
    assert from_dict(to_dict(engine.project)) == engine.project
    engine.run("remove_sound", sound=2, clip_ids=[clip])
    assert not only(engine).animations and [s.id for s in only(engine).look.sounds] == [1]
    for wrong in (
        lambda: engine.run("add_sound", kind="nothing", clip_ids=[clip]),
        lambda: engine.run("add_sound", kind="reverb"),
        lambda: engine.run("add_sound", kind="reverb", clip_ids=[clip], size=99),
        lambda: engine.run("set_look", clip_ids=[clip], **{"sound9.mix": 1}),
        lambda: engine.run("toggle_key", clip_ids=[clip], name="sound1.size", frame=0),
        lambda: engine.run("remove_sound", sound=5, clip_ids=[clip]),
    ):
        with pytest.raises(ProjectError):
            wrong()


def test_the_console_is_saved_with_the_project(engine, sound_file, tmp_path):
    track = only(engine).track_id
    engine.run("set_strip", track_id=track, volume=-6, pan=0.5)
    engine.run("set_track", track_id=track, name=" Voix ", solo=True)
    engine.run("add_sound", kind="place", track_id=track, file=sound_file)
    engine.run("set_sounds", track_id=0, sounds=CHAINS["glue"][2])
    engine.run("set_strip", track_id=0, **{"sound2.threshold": -3})
    assert engine.project.master.sounds[1].threshold == -3
    assert engine.project.places == {sound_file}
    path = tmp_path / "montage.scut"
    save(engine.project, path)
    assert load(path) == engine.project
    assert engine.project.get_track(track).name == "Voix"
    with pytest.raises(ProjectError):
        engine.run("set_strip", track_id=engine.project.main_track.id, volume=1)


# --- Mixage


def mixed(project, start=0, count=SR, blocks=1024):
    audio = TimelineAudio()
    parts = [audio.read(project, i, blocks) for i in range(start, start + count, blocks)]
    audio.close()
    return np.concatenate(parts)[:count]


def test_volume_and_pan_of_tracks_and_output(engine):
    before = mixed(engine.project)
    engine.run("set_strip", track_id=only(engine).track_id, volume=-6, pan=1)
    engine.run("set_strip", track_id=0, volume=-6)
    after = mixed(engine.project)
    assert not after[:, 0].any()
    assert level(after[:, 1]) == pytest.approx(level(before[:, 1]) - 12, abs=0.05)


def test_an_echo_goes_on_after_the_clip(engine):
    clip = only(engine)
    engine.run("trim_clip", clip_id=clip.id, edge="end", frame=30)
    assert not mixed(engine.project, start=SR + 4800).any()
    engine.run("add_sound", kind="reverb", clip_ids=[clip.id], size=2)
    ringing = mixed(engine.project, start=SR + 4800)
    assert level(ringing[:4800]) > -45 and level(ringing[:4800]) > level(ringing[-4800:]) + 10
    engine.run("set_sounds", clip_ids=[clip.id], sounds=[])
    assert not mixed(engine.project, start=SR + 4800).any()
    engine.run("add_sound", kind="reverb", track_id=clip.track_id, size=2)
    assert level(mixed(engine.project, start=SR + 4800)[:4800]) > -45


def test_solo_and_levels(engine, sound_file):
    first = only(engine)
    engine.run("add_clip", media_id=first.media_id, start=0, track_id=0)
    tracks = [t.id for t in engine.project.tracks if t.kind == "audio"]
    assert len(tracks) == 2
    both = mixed(engine.project)
    engine.run("set_track", track_id=tracks[1], solo=True)
    engine.run("set_strip", track_id=tracks[1], volume=-6)
    audio = TimelineAudio()
    alone = audio.read(engine.project, 0, SR)
    assert set(audio.levels) == {tracks[1]}
    assert audio.levels[tracks[1]][0] == pytest.approx(0.15, abs=0.01)
    assert level(alone) == pytest.approx(level(both) - 12, abs=0.1)
    audio.close()


def test_a_change_during_playback_is_heard_and_a_jump_forgets_the_old_sound(engine):
    clip = only(engine)
    engine.run("add_sound", kind="filter", clip_ids=[clip.id], cutoff=10000, resonance=0)
    audio = TimelineAudio()
    for i in range(20):
        audio.read(engine.project, i * 1024, 1024)
    engine.run("set_look", clip_ids=[clip.id], **{"sound1.cutoff": 40})
    late = [audio.read(engine.project, i * 1024, 1024) for i in range(20, 60)]
    assert level(late[-1]) < -50
    again = audio.read(engine.project, 10 * 1024, 1024)  # gardé avec l'ancien réglage
    assert np.abs(again - mixed(engine.project, 10 * 1024, 1024)).max() < 1e-6
    audio.close()


def test_sequences_keep_their_own_output(engine):
    engine.run("nest", clip_ids=[only(engine).id])
    inside = next(m.id for m in engine.project.media if m.is_sequence)
    before = mixed(engine.project)
    engine.run("open_sequence", sequence_id=inside)
    engine.run("set_strip", track_id=0, volume=-6)
    engine.run("open_sequence")
    assert engine.project.master.volume == 0
    assert level(mixed(engine.project)) == pytest.approx(level(before) - 6, abs=0.1)
    assert engine.project.fps == Fraction(30)
