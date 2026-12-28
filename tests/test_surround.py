"""Son surround : où va chaque voie, du fichier lu jusqu'au fichier exporté."""

import av
import numpy as np
import pytest

from simplecut.core.commands import Engine
from simplecut.core.model import Look, ProjectError, Sound, from_dict, to_dict
from simplecut.core.sounds import SOUNDS
from simplecut.core.storage import load, save
from simplecut.export.convert import conversion, read
from simplecut.export.job import Settings, describe, run
from simplecut.media import loudness
from simplecut.media.sounds import Rack
from simplecut.media.source import SAMPLE_RATE as SR
from simplecut.media.source import AudioReader, count_voices, probe
from simplecut.media.surround import (
    LAYOUTS,
    NAMES,
    SUB,
    angles,
    fold,
    full,
    headphones,
    matrix,
    toward,
)
from simplecut.media.timeline import TimelineAudio
from simplecut.script.api import Session

L, R, C, BL, BR, SL, SR_ = 0, 1, 2, 4, 5, 6, 7


def tones(channels, seconds=2.0):
    """Une note par voie, toutes différentes. Celle du caisson est grave."""
    t = np.arange(int(seconds * SR)) / SR
    notes = [60 if i == SUB else 300 + 100 * i for i in range(channels)]
    return np.stack([0.3 * np.sin(2 * np.pi * n * t) for n in notes], axis=1).astype(np.float32)


def write(path, data):
    import av

    layout = NAMES[data.shape[1]]
    with av.open(str(path), "w") as container:
        stream = container.add_stream("pcm_s16le", rate=SR, layout=layout)
        whole = (data * 32767).astype(np.int16).reshape(1, -1)
        frame = av.AudioFrame.from_ndarray(whole, "s16", layout)
        frame.sample_rate = SR
        container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    return str(path)


def notes(data):
    """Note la plus forte de chaque voie, 0 si elle se tait."""
    spectrum = np.abs(np.fft.rfft(data, axis=0))
    found = spectrum.argmax(axis=0) * SR / len(data)
    return [round(f / 10) * 10 if np.abs(d).max() > 0.02 else 0
            for f, d in zip(found, data.T, strict=True)]  # fmt: skip


def force(data):
    return np.sqrt((data**2).mean(axis=0))


def montage(path, speakers=8, **look):
    engine = Engine()
    engine.run("add_media", **probe(path))
    engine.run("set_speakers", speakers=speakers)
    engine.run("add_clip", media_id=engine.project.media[0].id)
    [clip] = engine.project.clips
    if look:
        engine.run("set_look", clip_ids=[clip.id], **look)
    return engine, clip.id


def mixed(engine, start=8000, count=24000):
    source = TimelineAudio(lambda path: pytest.fail(path))
    data = source.read(engine.project, start, count)
    source.close()
    return data


@pytest.fixture
def stereo(tmp_path):
    return write(tmp_path / "stereo.wav", tones(2))


@pytest.fixture
def eight(tmp_path):
    return write(tmp_path / "huit.wav", tones(8))


# --- Calcul des places


@pytest.mark.parametrize("channels", [6, 8])
def test_a_sound_goes_to_its_two_nearest_speakers(channels):
    turn = np.arange(-720, 721, 1.0)
    gains = toward(turn, channels)
    assert np.allclose((gains**2).sum(axis=1), 1)  # il ne s'éteint pas en tournant
    assert ((gains > 1e-6).sum(axis=1) <= 2).all() and not gains[:, SUB].any()
    assert np.abs(np.diff(gains, axis=0)).max() < 0.06  # ni ne saute
    for channel in full(channels):
        assert toward(angles(channels)[channel], channels)[0, channel] == pytest.approx(1)


def test_the_middle_plays_everywhere_and_the_center_can_be_left_out():
    assert np.allclose(np.delete(toward(40, 8, reach=0)[0], SUB), 1 / np.sqrt(7))
    assert np.allclose(toward(0, 8, reach=-1), toward(180, 8))
    phantom = toward(0, 8, center=0)[0]
    assert phantom[L] == pytest.approx(phantom[R]) == pytest.approx(np.sqrt(0.5))
    assert phantom[C] == 0


def test_a_neutral_look_changes_nothing():
    for speakers in (6, 8):
        assert np.array_equal(matrix([Look()], 2, speakers)[0], np.eye(2, speakers))
        assert np.array_equal(matrix([Look()], speakers, speakers)[0], np.eye(speakers))
    point = matrix([Look(spread=0)], 2, 8)[0]
    assert np.allclose(point[:, C], np.sqrt(0.5)) and np.count_nonzero(point) == 2


# --- Fichiers


@pytest.mark.parametrize(
    ("voices", "speakers", "expected"),
    [
        (8, 8, [300, 400, 500, 60, 700, 800, 900, 1000]),
        (6, 6, [300, 400, 500, 60, 700, 800]),
        (6, 8, [300, 400, 500, 60, 0, 0, 700, 800]),  # le 5.1 n'a que des côtés
        (2, 8, [300, 400]),
    ],
)
def test_each_voice_of_a_file_finds_its_speaker(tmp_path, voices, speakers, expected):
    reader = AudioReader(write(tmp_path / "a.wav", tones(voices)), speakers)
    assert reader.channels == len(expected)
    assert notes(reader.read(8000, 24000)) == expected
    late = reader.read(40000, 9600)
    reader.read(0, 100)
    assert np.allclose(reader.read(40000, 9600), late, atol=1e-4)  # après un saut
    reader.close()


def test_seven_one_becomes_five_one_or_stereo(eight):
    data = tones(8)
    five = fold(data, 6)
    assert np.allclose(five[:, 4], (data[:, BL] + data[:, SL]) * np.sqrt(0.5), atol=1e-5)
    two = fold(data, 2)
    left = data[:, L] + (data[:, C] + data[:, BL] + data[:, SL]) * np.sqrt(0.5)
    assert np.allclose(two[:, 0], left, atol=1e-5)
    assert fold(data[:, :2], 8).shape == (len(data), 8)


# --- Mixage


def test_stereo_stays_in_front_until_it_is_moved(stereo):
    engine, clip = montage(stereo)
    data = mixed(engine)
    assert notes(data) == [300, 400, 0, 0, 0, 0, 0, 0]
    engine.run("set_speakers", speakers=2)
    assert np.allclose(mixed(engine), data[:, :2], atol=1e-6)
    engine.run("set_speakers", speakers=8)
    engine.run("set_look", clip_ids=[clip], around=-90, spread=0)
    behind = force(mixed(engine))
    assert behind.argmax() == SL and np.delete(behind, SL).max() < 1e-6


def test_a_moving_sound_goes_around(stereo):
    engine, clip = montage(stereo, spread=0)
    engine.run("travel", clip_ids=[clip], around=[0, 360])
    turning = mixed(engine, 0, 2 * SR)
    loudest = [int(force(part).argmax()) for part in np.array_split(turning, 48)]
    order = [c for i, c in enumerate(loudest) if not i or c != loudest[i - 1]]
    assert order == [C, R, SR_, BR, BL, SL, L, C]
    assert np.abs(np.diff(turning, axis=0)).max() < 0.05  # aucun claquement
    whole = np.sqrt((turning**2).sum(axis=1).reshape(-1, 4800).mean(axis=1))
    assert whole.max() / whole.min() < 1.1


def test_only_lows_reach_the_sub(tmp_path):
    t = np.arange(2 * SR) / SR
    both = 0.3 * np.sin(2 * np.pi * 50 * t) + 0.3 * np.sin(2 * np.pi * 1000 * t)
    path = write(tmp_path / "a.wav", np.stack([both, both], axis=1).astype(np.float32))
    engine, _clip = montage(path, sub=1)
    data = mixed(engine)
    spectrum = np.abs(np.fft.rfft(data[:, SUB] * np.hanning(len(data))))
    low, high = (spectrum[round(f * len(data) / SR)] for f in (50, 1000))
    assert low > 1000 * high
    assert force(data)[SUB] == pytest.approx(0.3 / np.sqrt(2), rel=0.05)
    assert np.allclose(data[:, :2], mixed(montage(path)[0])[:, :2], atol=1e-6)


def test_a_track_and_the_output_turn_too(eight):
    engine, clip = montage(eight)
    track = engine.project.get_clip(clip).track_id
    assert notes(mixed(engine)) == [300, 400, 500, 60, 700, 800, 900, 1000]
    engine.run("set_strip", track_id=track, around=90)
    data = mixed(engine)
    heard = notes(data)
    assert heard[SR_] == 500 and heard[C] == 900 and heard[SUB] == 60
    engine.run("set_strip", track_id=track, around=0, pan=-1)
    engine.run("set_strip", track_id=0, volume=-6)
    data = force(mixed(engine))
    assert not data[[R, BR, SR_]].any()
    assert data[C] == pytest.approx(0.3 / np.sqrt(2) * 10 ** (-6 / 20), rel=0.02)


def test_a_reverb_answers_from_all_around(stereo):
    engine, clip = montage(stereo, spread=0)
    engine.run("add_sound", clip_ids=[clip], kind="reverb", mix=0.5)
    data = force(mixed(engine))
    assert data[[BL, BR, SL, SR_]].min() > 0.01 and data[SUB] == 0
    # Un effet d'avant reste sur le son d'origine : tout sort encore d'un point.
    engine.run("set_sounds", clip_ids=[clip], sounds=[{"kind": "chorus"}])
    assert np.count_nonzero(force(mixed(engine)) > 1e-6) == 1


@pytest.mark.parametrize("kind", sorted(SOUNDS))
def test_every_effect_works_on_eight_voices(kind, tmp_path):
    data = tones(8)
    file = write(tmp_path / "lieu.wav", tones(2, 0.2)) if kind == "place" else ""

    def get(start, count):
        inside = np.zeros((count, 8), np.float32)
        low, high = max(0, start), min(len(data), start + count)
        if low < high:
            inside[low - start : high - start] = data[low:high]
        return inside

    sound = Sound(kind=kind, **SOUNDS[kind].start, file=file)
    whole = Rack().read((sound,), {}, get, 9000, 20000, channels=8)
    assert whole.shape == (20000, 8) and np.isfinite(whole).all() and whole.any()
    rack = Rack()
    parts = [rack.read((sound,), {}, get, at, 5000, channels=8) for at in range(9000, 29000, 5000)]
    assert np.allclose(np.concatenate(parts), whole, atol=1e-4)


def test_a_sequence_keeps_its_voices(eight):
    engine, clip = montage(eight)
    linked = [c.id for c in engine.project.clips]
    engine.run("nest", clip_ids=linked)
    assert notes(mixed(engine)) == [300, 400, 500, 60, 700, 800, 900, 1000]


# --- Écoute et mesure


def test_headphones_tell_left_from_right():
    noise = np.random.default_rng(1).standard_normal(SR).astype(np.float32) * 0.1

    def ears(channel):
        def get(start, count):
            data = np.zeros((count, 8), np.float32)
            data[:, channel] = noise[start : start + count]
            return data

        whole = headphones(get, 4096, 8192)
        parts = [headphones(get, at, 1024) for at in range(4096, 12288, 1024)]
        assert np.allclose(np.concatenate(parts), whole, atol=1e-5)
        return force(whole)

    for channel, speaker in enumerate(LAYOUTS[8]):
        left, right = ears(channel)
        if not speaker.angle:
            assert left == pytest.approx(right, rel=0.1)
        else:
            assert (right > 1.4 * left) if speaker.angle > 0 else (left > 1.4 * right)


def test_the_sub_does_not_count_in_the_loudness():
    t = np.arange(4 * SR) / SR
    wave = (0.2 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)

    def measured(*channels):
        data = np.zeros((len(wave), 8), np.float32)
        data[:, list(channels)] = wave[:, None]

        def get(start, count):
            part = data[start : start + count]
            return np.pad(part, ((0, count - len(part)), (0, 0)))

        meter = loudness.Loudness()
        for start in range(0, len(data) - 1024, 1024):
            now = meter.hear(data[start : start + 1024])
        found = loudness.measure(get, len(data))
        assert now[1] == pytest.approx(found if found is not None else -np.inf, abs=0.1)
        return found

    assert measured(SUB) is None
    assert measured(C) == pytest.approx(measured(BL), abs=0.01)
    assert measured(SL) == pytest.approx(measured(C) + 1.5, abs=0.02)


# --- Export et projet


@pytest.mark.parametrize(
    ("format", "speakers", "voices"),
    [("son-wav", "", 8), ("son-m4a", "", 8), ("son-flac", "5.1", 6), ("son-opus", "7.1", 8),
     ("son-ac3", "", 6), ("son-mp3", "", 2), ("son-wav", "headphones", 2)],
)  # fmt: skip
def test_export(tmp_path, eight, format, speakers, voices):
    engine, _clip = montage(eight)
    settings = Settings(format, speakers=speakers)
    output = tmp_path / f"film.{settings.kind.extension}"
    run(describe(engine.project, str(output), settings))
    assert count_voices(str(output)) == voices
    reader = AudioReader(str(output), voices)
    heard = notes(reader.read(8000, 24000))
    reader.close()
    if voices > 2:
        assert heard[:4] == [300, 400, 500, 60]
        assert voices < 8 or heard[4:] == [700, 800, 900, 1000]


def test_a_film_for_a_home_cinema_speaks_dolby(opengl, tmp_path, eight):
    engine, _clip = montage(eight)
    engine.run("add_title", text="Film", start=0)
    output = tmp_path / "film.mp4"
    run(describe(engine.project, str(output), Settings("mp4-h264-dolby", hardware=False)))
    with av.open(str(output)) as container:
        assert container.streams.audio[0].codec_context.name == "ac3"
    reader = AudioReader(str(output), 6)
    assert notes(reader.read(8000, 24000))[:4] == [300, 400, 500, 60]
    reader.close()


def test_export_refuses_unknown_voices_and_never_invents_any(stereo, tmp_path):
    with pytest.raises(ProjectError):
        Settings(speakers="9.1")
    engine, _clip = montage(stereo, speakers=2)
    output = tmp_path / "a.wav"
    run(describe(engine.project, str(output), Settings("son-wav", speakers="7.1")))
    assert count_voices(str(output)) == 2


def test_converting_keeps_the_voices(eight, tmp_path):
    output = tmp_path / "a.flac"
    run(conversion(read(eight), str(output), Settings("son-flac")))
    assert count_voices(str(output)) == 8


def test_the_project_remembers_everything(stereo, tmp_path):
    engine, clip = montage(stereo, around=120, reach=0.5, spread=2, center=0.3, sub=0.4)
    engine.run("set_strip", track_id=0, sub=0.2)
    assert from_dict(to_dict(engine.project)) == engine.project
    save(engine.project, tmp_path / "a.scut")
    assert load(tmp_path / "a.scut") == engine.project
    old = to_dict(engine.project)
    del old["speakers"]
    assert from_dict(old | {"version": 18}).speakers == 2
    with pytest.raises(ProjectError):
        engine.run("set_speakers", speakers=4)
    with pytest.raises(ProjectError):
        engine.run("travel", clip_ids=[clip], fade_in=[0, 1])


def test_scripts(stereo):
    engine, _clip = montage(stereo, speakers=2)
    session = Session(engine)
    from simplecut.script.api import Project

    project = Project(session)
    project.speakers = 8
    [sound] = project.timeline.audio[0].clips
    sound.set(around=90, sub=0.5)
    sound.animate("around", 0, 360, ease="Linéaire")
    project.timeline.audio[0].reach = 0.5
    assert engine.project.speakers == 8 and project.timeline.audio[0].reach == 0.5
    with pytest.raises(ProjectError):
        project.speakers = 5


@pytest.mark.parametrize("format", ["mp4-h264", "mkv-h264", "webm-vp9"])
def test_a_film_carries_its_surround(opengl, tmp_path, eight, format):
    engine, _clip = montage(eight)
    engine.run("add_title", text="Film", start=0)
    settings = Settings(format, short_side=144, hardware=False)
    output = tmp_path / f"film.{settings.kind.extension}"
    run(describe(engine.project, str(output), settings))
    reader = AudioReader(str(output), 8)
    heard = notes(reader.read(8000, 24000))
    reader.close()
    assert heard == [300, 400, 500, 60, 700, 800, 900, 1000]
