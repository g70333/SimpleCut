"""Son : traitement d'un clip, musique sous la voix, volume visé à l'export."""

import re
import shutil
import subprocess
import wave

import av
import numpy as np
import pytest

from simplecut.core.commands import Engine
from simplecut.core.model import ProjectError, from_dict, to_dict
from simplecut.export.job import Settings, describe, run
from simplecut.media import loudness
from simplecut.media.source import SAMPLE_RATE, probe
from simplecut.media.timeline import TimelineAudio

SECONDS = 12


def record(path, sound):
    data = (np.clip(np.stack([sound, sound], 1), -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as file:
        file.setnchannels(2)
        file.setsampwidth(2)
        file.setframerate(SAMPLE_RATE)
        file.writeframes(data.tobytes())
    return str(path)


def tone(frequency, level=0.2):
    return level * np.sin(2 * np.pi * frequency * np.arange(SECONDS * SAMPLE_RATE) / SAMPLE_RATE)


def spoken():
    """Une voix qui parle de 4 s à 7 s, avec un léger souffle tout du long."""
    t = np.arange(SECONDS * SAMPLE_RATE) / SAMPLE_RATE
    hiss = 0.004 * np.random.default_rng(1).standard_normal(len(t))
    return (tone(300) + tone(1200, 0.1)) * ((t >= 4) & (t < 7)) + hiss


@pytest.fixture
def engine(tmp_path):
    """Une voix, et une musique dessous."""
    engine = Engine()
    engine.run("set_format", fps="30", width=320, height=180)
    for name, sound in (("voix", spoken()), ("musique", tone(5000))):
        engine.run("add_media", **probe(record(tmp_path / f"{name}.wav", sound)))
        engine.run("add_clip", media_id=engine.project.media[-1].id, start=0)
    return engine


def clips(engine):
    names = {m.id: m.name for m in engine.project.media}
    return {names[c.media_id][:4]: c for c in engine.project.clips}


def heard(project, first=0.0, last=SECONDS, block=1024):
    source = TimelineAudio(lambda path: pytest.fail(path))
    first, last = round(first * SAMPLE_RATE), round(last * SAMPLE_RATE)
    parts = [source.read(project, s, min(block, last - s)) for s in range(first, last, block)]
    source.close()
    return np.concatenate(parts)


def level(sound, first, last):
    part = sound[round(first * SAMPLE_RATE) : round(last * SAMPLE_RATE)]
    return 10 * np.log10((part**2).mean() + 1e-12)


def band(sound, frequency, first, last):
    """Niveau autour d'une fréquence, en décibels."""
    part = sound[round(first * SAMPLE_RATE) : round(last * SAMPLE_RATE), 0]
    power = np.abs(np.fft.rfft(part * np.hanning(len(part)))) ** 2
    at = round(frequency * len(part) / SAMPLE_RATE)
    return 10 * np.log10(power[at - 5 : at + 6].sum() + 1e-12)


def only(engine, name, **look):
    """La voix ou la musique seule, avant puis après ces réglages."""
    other = next(c for n, c in clips(engine).items() if n != name)
    engine.run("set_look", clip_ids=[other.id], volume=-60)
    before = heard(engine.project)
    engine.run("set_look", clip_ids=[clips(engine)[name].id], **look)
    return before, heard(engine.project)


def test_neutral_settings_change_nothing(engine):
    look = clips(engine)["voix"].look
    assert not look.treated and not look.duck and not look.voice


def test_the_equalizer_reaches_the_right_notes(engine):
    before, after = only(engine, "voix", bass=6.0, treble=-6.0)
    assert band(after, 300, 4.5, 6.5) - band(before, 300, 4.5, 6.5) == pytest.approx(3, abs=1)
    before, after = only(engine, "voix", bass=0.0, treble=0.0, low_cut=600.0)
    assert band(after, 300, 4.5, 6.5) - band(before, 300, 4.5, 6.5) < -20
    assert band(after, 1200, 4.5, 6.5) == pytest.approx(band(before, 1200, 4.5, 6.5), abs=0.5)


def test_noise_goes_and_the_voice_stays(engine):
    before, after = only(engine, "voix", denoise=0.6)
    assert level(after, 1, 3) < level(before, 1, 3) - 12
    assert level(after, 4.5, 6.5) == pytest.approx(level(before, 4.5, 6.5), abs=0.5)


def test_the_compressor_brings_levels_together(engine):
    before, after = only(engine, "voix", compress=0.8)
    gap = [level(s, 4.5, 6.5) - level(s, 1, 3) for s in (before, after)]
    assert gap[1] < gap[0] - 8 and np.abs(after).max() <= 1


def test_the_sound_is_the_same_wherever_reading_starts(engine):
    engine.run("set_look", clip_ids=[clips(engine)["voix"].id], voice=True, low_cut=80, denoise=0.5,
               compress=0.5, treble=3)  # fmt: skip
    engine.run("set_look", clip_ids=[clips(engine)["musi"].id], duck=12)
    whole = heard(engine.project)
    part = heard(engine.project, 6.21, 8.0, block=700)
    start = round(6.21 * SAMPLE_RATE)
    assert np.abs(whole[start:][: len(part)] - part).max() < 1e-4


def test_an_edited_clip_is_not_heard_as_before(engine):
    """Ce qui est gardé d'avance ne survit pas à un clip rogné ou réglé autrement."""
    voice = clips(engine)["voix"]
    engine.run("set_look", clip_ids=[voice.id], treble=3)
    source = TimelineAudio()
    source.read(engine.project, 0, 48000)
    engine.run("trim_clip", clip_id=voice.id, edge="start", frame=120)
    engine.run("move_clip", clip_id=voice.id, start=0)
    changed = source.read(engine.project, 0, 48000)
    source.close()
    assert np.abs(changed - heard(engine.project, 0, 1)).max() < 1e-4
    assert level(changed, 0.2, 0.8) > -20


@pytest.mark.parametrize("marked", [True, False])
def test_music_goes_down_under_the_voice(engine, marked):
    voice, music = clips(engine)["voix"], clips(engine)["musi"]
    engine.run("set_look", clip_ids=[music.id], duck=12)
    if marked:
        engine.run("set_look", clip_ids=[voice.id], voice=True)
    sound = heard(engine.project)
    normal = band(heard(engine.project, 0, 2), 5000, 0.5, 1.5)
    assert band(sound, 5000, 5, 6) == pytest.approx(normal - 12, abs=0.3)  # sous la voix
    assert band(sound, 5000, 9, 10) == pytest.approx(normal, abs=0.3)  # remontée
    assert band(sound, 5000, 3.85, 3.95) < band(sound, 5000, 2, 2.1) - 3  # déjà en chemin
    engine.run("set_look", clip_ids=[voice.id], volume=-60)
    assert band(heard(engine.project, 4, 7), 5000, 1, 2) == pytest.approx(normal, abs=0.3)


def test_only_marked_voices_lower_the_music(engine):
    voice, music = clips(engine)["voix"], clips(engine)["musi"]
    engine.run("set_look", clip_ids=[music.id], duck=12)
    engine.run("add_clip", media_id=voice.media_id, start=600)
    far = max(engine.project.clips, key=lambda c: c.start)
    engine.run("set_look", clip_ids=[far.id], voice=True)
    sound = heard(engine.project)
    assert band(sound, 5000, 5, 6) == pytest.approx(band(sound, 5000, 1, 2), abs=0.3)


def test_settings_are_saved_and_checked(engine):
    voice = clips(engine)["voix"]
    engine.run("set_look", clip_ids=[voice.id], voice=True, denoise=0.4, duck=6)
    assert from_dict(to_dict(engine.project)) == engine.project
    for wrong in ({"denoise": 2}, {"bass": 40}, {"duck": -3}):
        with pytest.raises(ProjectError):
            engine.run("set_look", clip_ids=[voice.id], **wrong)
    with pytest.raises(ProjectError):
        engine.run("toggle_key", clip_ids=[voice.id], name="denoise", frame=0)
    with pytest.raises(ProjectError):
        Settings(loudness=3)


def test_loudness_is_that_of_the_standard():
    """Repère de la recommandation : un son à 997 Hz, à −20 dB de crête sur les deux voies."""
    sound = np.stack([tone(997, 0.1)] * 2, 1).astype(np.float32)

    def get(start, count):
        part = sound[start : start + count]
        return np.pad(part, ((0, count - len(part)), (0, 0)))

    assert loudness.measure(get, len(sound)) == pytest.approx(-20, abs=0.1)
    assert loudness.measure(lambda a, n: np.zeros((n, 2)), 48000) is None


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="commande ffmpeg absente")
@pytest.mark.parametrize("target", [-14, -23])
def test_the_export_reaches_the_wanted_loudness(engine, tmp_path, target):
    path = str(tmp_path / "a.wav")
    run(describe(engine.project, path, Settings("son-wav", loudness=target)))
    told = subprocess.run(
        ["ffmpeg", "-i", path, "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    ).stderr  # fmt: skip
    assert float(re.findall(r"I:\s+(-?[\d.]+)", told)[-1]) == pytest.approx(target, abs=0.3)
    assert float(re.findall(r"Peak:\s+(-?[\d.]+)", told)[-1]) <= -0.5


def test_peaks_are_held_without_being_cut():
    sound = np.stack([tone(200, 0.9)] * 2, 1).astype(np.float32)
    sound[: 5 * SAMPLE_RATE] *= 0.1

    def get(start, count):
        index = np.arange(start, start + count)
        inside = (index >= 0) & (index < len(sound))
        return np.where(inside[:, None], sound[np.clip(index, 0, len(sound) - 1)], 0)

    loud = np.concatenate([loudness.limited(get, s, 1000, 4.0) for s in range(0, 480000, 1000)])
    assert np.abs(loud).max() <= loudness.CEILING
    assert (np.abs(loud) > loudness.CEILING * 0.9999).mean() < 0.01  # aucun plateau
    assert np.abs(loud[: 4 * SAMPLE_RATE] - 4 * sound[: 4 * SAMPLE_RATE]).max() < 1e-4


def test_a_sound_file_reaches_it_too(engine, tmp_path):
    path = str(tmp_path / "a.mp3")
    run(describe(engine.project, path, Settings("son-mp3", loudness=-16)))
    with av.open(path) as file:
        assert float(file.duration / av.time_base) == pytest.approx(SECONDS, abs=0.1)
