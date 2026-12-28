"""x264, x265, VP8 et VP9 dans un programme à part, comme avec l'installateur Windows."""

import shutil
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
from conftest import read_number

from simplecut.core.model import ProjectError
from simplecut.export import outside
from simplecut.export.estimate import estimate
from simplecut.export.job import Settings, describe, run
from simplecut.media.source import SAMPLE_RATE, AudioReader, VideoReader, probe


@pytest.fixture
def without(monkeypatch):
    """PyAV sans ces encodeurs, et rien de téléchargé."""
    known = av.codec.codecs_available - outside.ENCODERS
    monkeypatch.setattr(av.codec, "codecs_available", known)
    monkeypatch.setattr(outside, "program", lambda: None)


@pytest.fixture
def program(without, monkeypatch):
    found = outside.folder() / "imageio_ffmpeg" / "binaries"
    path = next(found.glob("ffmpeg-*"), None) or shutil.which("ffmpeg")
    if not path:
        pytest.skip("commande ffmpeg absente")
    monkeypatch.setattr(outside, "program", lambda: Path(path))


def film(engine):
    engine.run("add_clip", media_id=engine.project.media[0].id, length=45)
    return engine.project


def test_a_format_says_what_to_download(without, opengl, engine, tmp_path):
    with pytest.raises(ProjectError, match="à télécharger"):
        run(describe(film(engine), str(tmp_path / "a.webm"), Settings(format="webm-vp9")))
    assert outside.separate() and not list(tmp_path.glob("a.*"))


@pytest.mark.parametrize(
    "key, name, codec",
    [
        ("mp4-h264", "a.mp4", "h264"),
        ("mp4-h265-10", "a.mp4", "hevc"),
        ("webm-vp9", "a.webm", "vp9"),
        ("webm-vp8", "a.webm", "vp8"),
        ("flv", "a.flv", "h264"),
        ("mkv-h264-lossless", "a.mkv", "h264"),
    ],
)
def test_the_file_is_the_same_as_inside(program, opengl, engine, tmp_path, key, name, codec):
    path, project = str(tmp_path / name), film(engine)
    task = describe(project, path, Settings(format=key, hardware=False))
    guess = estimate(task)
    run(task)
    assert guess.size == pytest.approx(Path(path).stat().st_size, rel=0.35, abs=6000)
    with av.open(path) as container:
        stream = container.streams.video[0]
        assert stream.codec_context.name.removeprefix("lib").startswith(codec[:3])
        if key == "mp4-h265-10":
            assert stream.codec_context.codec_tag == "hvc1"
            assert stream.codec_context.pix_fmt == "yuv420p10le"
        assert sum(1 for _ in container.decode(stream)) == 45
    info, reader = probe(path), VideoReader(path)
    assert Fraction(info["duration"]) == pytest.approx(1.5, abs=0.12)
    for index in (0, 1, 17, 44):  # vers la fin de chaque image : le FLV décale tout de 21 ms
        luma = reader.picture_at(Fraction(5 * index + 4, 150)).planes[0]
        luma = luma >> 2 if luma.dtype == np.uint16 else luma
        assert read_number(luma) == index
    reader.close()
    sound = np.abs(AudioReader(path).read(0, SAMPLE_RATE * 3 // 2)).max(axis=1)
    starts = np.flatnonzero(sound > 0.2)
    # Un bloc d'AAC, 1024 échantillons, que le FLV et les vieux FFmpeg laissent au début.
    assert starts[0] < 1100 and abs(starts[starts > 24_000][0] - SAMPLE_RATE) < 1100
    assert [f.name for f in tmp_path.glob("a.*")] == [name]


def test_transparency_goes_through(program, opengl, engine, tmp_path):
    path = str(tmp_path / "a.webm")
    engine.run("add_clip", media_id=engine.project.media[0].id, length=10)
    engine.run("set_look", clip_ids=[engine.project.clips[0].id], scale=0.5)
    run(describe(engine.project, path, Settings(format="webm-vp9", alpha=True, hardware=False)))
    with av.open(path) as container:
        assert container.streams.video[0].metadata.get("alpha_mode") == "1"


def test_its_failure_is_told_and_leaves_nothing(program, opengl, engine, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "simplecut.export.job._Render._options", lambda *_: {"crf": "zut"}, raising=False
    )
    with pytest.raises(ProjectError, match="L'encodage"):
        run(describe(film(engine), str(tmp_path / "a.mp4"), Settings(hardware=False)))
    assert not list(tmp_path.glob("a.*"))
