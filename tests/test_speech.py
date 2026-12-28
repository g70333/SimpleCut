"""Transcription et sous-titres, avec un faux modèle : le vrai pèse plus d'un gigaoctet."""

import inspect
import os
import subprocess
import sys
import time

import numpy as np
import pytest

from simplecut.core.model import ProjectError
from simplecut.script.api import Project as ScriptProject
from simplecut.script.api import Session
from simplecut.speech import transcript as speech
from simplecut.speech.captions import cues, source_times, subtitle_track, to_srt, to_vtt
from simplecut.speech.transcript import Transcript, Word


def said(*words):
    return Transcript("fr", tuple(Word(a, b, text) for a, b, text in words))


def test_words_keep_the_times_of_the_file(fake, video):
    steps = []
    result = speech.transcribe(video, progress=lambda done, total: steps.append(done / total))
    assert [w.text for w in result.words] == ["mot0", "mot1", "mot2", "mot3"]
    for second, word in enumerate(result.words):
        assert word.start == pytest.approx(second, abs=0.03)
    assert steps == sorted(steps) and steps[-1] > 0.6
    assert speech.recall(video, "turbo") == result


def test_a_changed_file_is_transcribed_again(fake, tmp_path, video):
    path = tmp_path / "copie.mp4"
    path.write_bytes(open(video, "rb").read())
    speech.transcribe(str(path))
    assert speech.recall(str(path), "turbo") and not speech.recall(str(path), "turbo", "en")
    os.utime(path, (time.time() + 10, time.time() + 10))
    assert speech.recall(str(path), "turbo") is None
    path.unlink()
    assert speech.recall(str(path), "turbo") is None


def test_without_a_model_the_message_says_what_to_do(fake, video):
    with pytest.raises(ProjectError, match="Sous-titres"):
        speech.transcribe(video, "small")


def test_real_library_accepts_our_arguments():
    whisper = pytest.importorskip("faster_whisper").WhisperModel
    inspect.signature(whisper.__init__).bind(None, "x", device="cuda", compute_type="int8")
    inspect.signature(whisper.transcribe).bind(
        None, np.zeros(1), language=None, word_timestamps=True, vad_filter=True
    )
    hub = pytest.importorskip("huggingface_hub")
    inspect.signature(hub.snapshot_download).bind("a/b", allow_patterns=["x"], local_dir="y")


# --- Sous-titres


@pytest.fixture
def montage(engine):
    engine.run("add_clip", media_id=engine.project.media[0].id)
    return engine


def shown(engine, transcript, style="sentences"):
    fps = float(engine.project.fps)
    found = cues(engine.project, lambda _path: transcript, style)
    assert all(a.end <= b.start for a, b in zip(found, found[1:], strict=False))
    return [(c.text, round(c.start / fps, 1), round(c.end / fps, 1)) for c in found]


def test_sentences_break_at_stops_and_pauses(montage):
    words = said(
        (0.1, 0.3, "Bonjour."), (0.4, 0.6, "Ça"), (0.6, 0.9, "va"), (2.0, 2.2, "bien"),
        (2.2, 2.4, "?"),
    )  # fmt: skip
    assert shown(montage, words) == [
        ("Bonjour.", 0.1, 0.4), ("Ça va", 0.4, 1.2), ("bien ?", 2.0, 2.7)
    ]  # fmt: skip
    assert [t for t, *_ in shown(montage, words, "word")] == ["Bonjour.", "Ça", "va", "bien", "?"]


def test_long_text_is_balanced_on_two_lines(montage):
    parts = "voici une phrase assez longue pour demander deux lignes dans la vidéo".split()
    words = said(*((i / 5, i / 5 + 0.2, text) for i, text in enumerate(parts)))
    ((text, *_),) = shown(montage, words)
    first, second = text.split("\n")
    assert abs(len(first) - len(second)) < 10 and max(len(first), len(second)) <= 42


def test_subtitles_follow_cuts_and_speed(montage):
    words = said((0.5, 0.7, "un"), (1.5, 1.7, "deux"), (2.5, 2.7, "trois"), (3.5, 3.7, "quatre"))
    clip = montage.project.on_track(montage.project.main_track.id)[0]
    montage.run("split", frame=30)
    middle = montage.project.clip_at(40)
    montage.run("split", frame=60)
    ids = montage.project.with_partners({middle.id})
    montage.run("delete_clips", clip_ids=sorted(ids), ripple=True)
    assert [(t, a) for t, a, _ in shown(montage, words)] == [
        ("un", 0.5), ("trois", 1.5), ("quatre", 2.5)
    ]  # fmt: skip
    montage.run("set_speed", clip_ids=[montage.project.clip_at(40).id], speed=2)
    assert [(t, a) for t, a, _ in shown(montage, words, "word")][1:] == [
        ("trois", 1.3), ("quatre", 1.7)
    ]  # fmt: skip
    montage.run("set_track", track_id=montage.project.tracks_of("audio")[0].id, enabled=False)
    assert shown(montage, words) == [] and clip


def test_subtitles_are_placed_replaced_and_exported(montage):
    montage.run("add_subtitles", cues=[[0, 30, "Un"], [30, 75, "Deux\n\nlignes"]], size=50)
    first = subtitle_track(montage.project)
    assert [c.title.text for c in first] == ["Un", "Deux\n\nlignes"]
    assert all(c.anchor and c.look.y > 0.3 and c.title.size == 50 for c in first)
    assert to_srt(first, montage.project.fps) == (
        "1\n00:00:00,000 --> 00:00:01,000\nUn\n\n2\n00:00:01,000 --> 00:00:02,500\nDeux\nlignes\n"
    )
    assert to_vtt(first, montage.project.fps).startswith("WEBVTT\n\n1\n00:00:00.000 -->")
    tracks = len(montage.project.tracks)
    montage.run("add_subtitles", cues=[[0, 9, "Un"]], replaced=[c.id for c in first])
    assert len(subtitle_track(montage.project)) == 1 and len(montage.project.tracks) == tracks
    with pytest.raises(ProjectError):
        montage.run("add_subtitles", cues=[])


def test_script_makes_subtitles(fake, montage):
    timeline = ScriptProject(Session(montage)).timeline
    made = timeline.add_subtitles("word", size=70)
    assert [c.text for c in made] == ["mot0", "mot1", "mot2", "mot3"]
    assert timeline.clips[0].media.transcribe()[1].text == "mot1"


def test_job_survives_a_crash_report(fake, tmp_path, video):
    """Sans module ni modèle utilisable, le processus répond une erreur lisible."""
    job = tmp_path / "job.json"
    job.write_text(
        '{"files": ["absent.mp4"], "model": "turbo", "language": "", "device": "cpu"}', "utf-8"
    )
    result = subprocess.run(
        [sys.executable, "-m", "simplecut", "speech-job", str(job)], capture_output=True, timeout=60
    )
    assert b'"error"' in result.stdout and result.returncode == 1


def test_fast_times_match_the_exact_ones(montage):
    montage.run("split", frame=17)
    clip = montage.project.clip_at(40)
    montage.run("set_speed", clip_ids=[clip.id], speed="1/2", speed_end=3)
    clip = montage.project.clip_at(40)
    fps = montage.project.fps
    exact = [float(clip.source_time(f, fps)) for f in range(clip.start, clip.end + 1)]
    assert source_times(clip, fps) == pytest.approx(exact)
