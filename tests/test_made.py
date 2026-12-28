"""Fabrique de sons : les recettes, ce qu'elles donnent, et leur place dans un montage."""

import json
from fractions import Fraction

import numpy as np
import pytest

from simplecut.core.commands import Engine
from simplecut.core.made import (
    MADE,
    MADE_LIMITS,
    RATE,
    defaults,
    is_made,
    read_recipe,
    recipe,
    samples,
)
from simplecut.core.model import AUDIO, ProjectError, from_dict, to_dict
from simplecut.core.storage import load, save
from simplecut.export.job import Settings, describe, run
from simplecut.media.made import MAKERS, make, stored
from simplecut.media.source import AudioReader, read_peaks
from simplecut.media.timeline import TimelineAudio
from simplecut.server.session import _with_paths
from simplecut.server.tasks import repath
from simplecut.speech.captions import spoken


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "data"))
    return tmp_path / "data" / "sounds"


def brief(kind, **more):
    """La recette d'un son court, pour que les tests restent rapides."""
    return recipe(kind, **{"length": min(defaults(kind)["length"], 3.0)} | more)


def level(data):
    return 20 * np.log10(np.sqrt((data.astype(float) ** 2).mean()) + 1e-9)


# --- Recettes


def test_a_recipe_only_keeps_what_was_changed():
    assert recipe("boom") == recipe("boom", **defaults("boom"))
    path = recipe("boom", pitch=-3, variation=12)
    assert is_made(path) and not is_made("/films/fabrique.wav")
    kind, settings = read_recipe(path)
    assert (kind, settings["pitch"], settings["variation"]) == ("boom", -3, 12)
    assert settings["length"] == defaults("boom")["length"]
    assert (
        samples("boom", {"length": 1}) % 1024 == 0 and samples("wind", {"length": 7.4}) == 7 * RATE
    )


@pytest.mark.parametrize("bad", [
    "fabrique:", "fabrique:[1,2]", 'fabrique:["boom"]', 'fabrique:["magie",{}]',
    'fabrique:["boom",{"length":1e9}]', 'fabrique:["boom",{"length":NaN}]',
    'fabrique:["boom",{"length":true}]', 'fabrique:["boom",{"tours":2}]', "fabrique:" + "[" * 9999,
])  # fmt: skip
def test_a_broken_recipe_is_refused(bad):
    with pytest.raises(ValueError):
        read_recipe(bad)
    with pytest.raises(OSError):
        AudioReader(bad)


def test_the_catalogue_is_complete():
    assert MAKERS.keys() == MADE.keys()
    for kind, about in MADE.items():
        assert set(about.settings) <= MADE_LIMITS.keys(), kind
        assert recipe(kind, **defaults(kind)) == recipe(kind)


# --- Sons


@pytest.mark.parametrize("kind", MADE)
def test_every_sound_is_clean_and_repeatable(kind):
    path = brief(kind)
    data = make(path)
    assert data.shape == (samples(*read_recipe(path)), 2) and data.dtype == np.float32
    assert np.isfinite(data).all() and np.abs(data).max() <= 0.9 and level(data) > -55
    assert np.array_equal(data, make(path))
    assert not np.array_equal(data, make(brief(kind, variation=7))) or kind == "beep"
    assert np.abs(data.mean(axis=0)).max() < 0.02
    step = np.abs(data[0] - data[-1]).max()  # la boucle, ou le bord, ne claque pas
    assert step <= max(0.01, np.abs(np.diff(data, axis=0)).max())


@pytest.mark.parametrize("kind", MADE)
def test_every_setting_can_go_to_its_ends(kind):
    known = [n for n in MADE[kind].settings if n != "length"]
    for index in (0, 1):
        settings = {name: MADE_LIMITS[name][index] for name in known}
        data = make(brief(kind, **settings))
        assert np.isfinite(data).all() and 0 < np.abs(data).max() <= 0.9
    for length in (0.05, 0.4):
        assert np.isfinite(make(recipe(kind, length=length))).all()


def test_settings_change_the_sound():
    def middle(path):
        power = np.abs(np.fft.rfft(make(path).mean(axis=1))) ** 2
        return np.searchsorted(np.cumsum(power) / power.sum(), 0.5) / len(power)

    assert middle(recipe("whoosh", pitch=12)) > 1.5 * middle(recipe("whoosh", pitch=-12))
    assert middle(recipe("beep", pitch=12)) == pytest.approx(2 * middle(recipe("beep")), rel=0.01)
    riser = np.array_split(make(recipe("riser")), 4)
    assert level(riser[3]) > level(riser[0]) + 15
    boom = np.array_split(make(recipe("boom")), 4)
    assert level(boom[0]) > level(boom[3]) + 15


def test_a_sound_is_kept_in_a_file_and_read_like_any_other(folder):
    path = recipe("boom")
    first = stored(path)
    assert stored(path) == first and [f.suffix for f in folder.iterdir()] == [".wav"]
    reader = AudioReader(path)
    data = make(path)
    assert np.array_equal(reader.read(0, 5000), data[:5000])
    reader.close()
    assert len(read_peaks(path)) >= len(data) * 100 // RATE


# --- Dans le montage


@pytest.fixture
def engine():
    return Engine()


def sounds(engine):
    return [c for c in engine.project.clips if engine.project.get_track(c.track_id).kind == AUDIO]


def test_a_made_sound_is_a_clip_like_any_other(engine, tmp_path):
    engine.run("add_made", kind="boom", start=30, pitch=-2)
    [clip] = sounds(engine)
    media = engine.project.source(clip)
    assert clip.start == 30 and media.name == "Impact grave" and media.is_made
    assert clip.length == engine.project.max_length(media)
    engine.run("add_made", kind="boom", pitch=-2)
    assert len(engine.project.media) == 1 and len(sounds(engine)) == 2
    with pytest.raises(ProjectError, match="Réglage inconnu"):
        engine.run("add_made", kind="boom", tours=3)
    with pytest.raises(ProjectError, match="Son inconnu"):
        engine.run("add_made", kind="magie")

    save(engine.project, tmp_path / "montage.scut")
    assert load(tmp_path / "montage.scut") == engine.project
    assert from_dict(json.loads(json.dumps(to_dict(engine.project)))) == engine.project
    mixer = TimelineAudio()
    at = 30 * RATE // 30
    assert not mixer.read(engine.project, 0, at - 10).any()
    assert np.abs(mixer.read(engine.project, at, 9000)).max() > 0.3
    mixer.close()
    assert not spoken(engine.project)


def test_a_repeated_ambience_never_jumps(engine):
    for _ in range(2):
        engine.run("add_made", kind="wind", length=4)
    first, second = sounds(engine)
    assert first.length == 4 * engine.project.fps and second.start == first.end
    mixer = TimelineAudio()
    data = mixer.read(engine.project, 3 * RATE, 2 * RATE)
    mixer.close()
    steps = np.abs(np.diff(data, axis=0)).max(axis=1)
    assert steps[RATE - 3 : RATE + 3].max() <= np.percentile(steps, 99.9)


def test_settings_follow_the_clip_and_leave_the_others_alone(engine):
    for start in (0, 300):
        engine.run("add_made", kind="whoosh", start=start)
    first, second = sounds(engine)
    engine.run("set_made", clip_ids=[first.id], length=2.0, pitch=5)
    changed, other = sounds(engine)
    assert engine.project.source(other).path == recipe("whoosh") and other == second
    assert read_recipe(engine.project.source(changed).path)[1]["pitch"] == 5
    assert changed.length == engine.project.max_length(engine.project.source(changed)) > 55
    engine.run("set_made", clip_ids=[first.id, second.id], length=20.0)
    changed, other = sounds(engine)
    assert changed.end == other.start and other.length > 590  # sans recouvrir le suivant
    engine.run("set_made", clip_ids=[first.id], kind="boom", length=0.5, density=1)
    media = engine.project.source(sounds(engine)[0])
    assert media.name == "Impact grave" and sounds(engine)[0].length == 15
    engine.undo()
    assert engine.project.source(sounds(engine)[0]).name == "Passage"


def test_a_trimmed_sound_keeps_its_place(engine):
    engine.run("add_made", kind="riser", start=0)
    [clip] = sounds(engine)
    engine.run("trim_clip", clip_id=clip.id, edge="end", frame=60)
    engine.run("set_made", clip_ids=[clip.id], length=8.0)
    assert sounds(engine)[0].length == 60
    engine.run("set_made", clip_ids=[clip.id], length=1.0)
    assert sounds(engine)[0].length == 30
    engine.run("trim_clip", clip_id=clip.id, edge="start", frame=20)
    engine.run("set_made", clip_ids=[clip.id], length=0.3)
    [clip] = sounds(engine)
    assert clip.source_in == Fraction(0) and clip.length >= 1


def test_a_real_file_is_not_a_made_sound(engine, video):
    from simplecut.media.source import probe

    engine.run("add_media", **probe(video))
    engine.run("add_clip", media_id=engine.project.media[0].id)
    with pytest.raises(ProjectError, match="fabriqué"):
        engine.run("set_made", clip_ids=[sounds(engine)[0].id], pitch=1)


def test_recipes_travel_without_a_file(engine):
    engine.run("add_made", kind="boom")
    data = to_dict(engine.project)
    assert repath(data, lambda path: "autre")["media"][0]["path"] == recipe("boom")
    given = {"path": recipe("boom"), "lut": "/a.cube"}
    assert _with_paths(given, lambda path: "autre") == {"path": recipe("boom"), "lut": "autre"}


def test_made_sounds_are_exported(engine, tmp_path):
    engine.run("add_made", kind="coin")
    output, settings = tmp_path / "son.wav", Settings(format="son-wav")
    run(describe(engine.project, str(output), settings))
    reader = AudioReader(str(output))
    assert np.abs(reader.read(0, 9000)).max() > 0.2
    reader.close()
