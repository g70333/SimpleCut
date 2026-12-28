"""Proxies : mêmes instants et mêmes couleurs que l'original, et jamais à l'export."""

import json
import shutil
import subprocess
from dataclasses import replace
from fractions import Fraction

import av
import numpy as np
import pytest
from conftest import add_h264, read_number, texture, write_video

from simplecut.core.commands import Engine
from simplecut.core.model import Media, ProjectError
from simplecut.media import proxy
from simplecut.media.proxy import ProxyReader, make, suits
from simplecut.media.source import VideoReader, probe
from simplecut.media.timeline import TimelineVideo
from simplecut.playback.player import Player

SECONDS = Fraction(2)


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "data"))


@pytest.fixture
def small(monkeypatch):
    """Des proxies de 90 lignes, pour des rushs de 180."""
    monkeypatch.setattr(proxy, "SHORT", 90)


def numbered(picture):
    """Numéro écrit par `write_video`, quelle que soit la taille de l'image."""
    luma = picture.planes[0]
    factor = 180 // luma.shape[0]
    return read_number(luma.repeat(factor, axis=0).repeat(factor, axis=1))


def test_every_instant_shows_the_same_picture(video, small):
    told = []
    path = make(video, SECONDS, told.append)
    assert told == sorted(told) and told[-1] > 0.9
    light = ProxyReader(path)
    for frame in (0, 1, 2, 30, 59, 7, 45):
        picture = light.picture_at(frame / Fraction(30))
        assert picture.size == (160, 90) and numbered(picture) == frame
    light.close()
    assert make(video, SECONDS, lambda _: pytest.fail("déjà fait")) == path == proxy.find(video)


def test_uneven_times_are_kept(tmp_path, small):
    """Une capture d'écran : cadence variable, et une image qui commence après zéro."""
    path = str(tmp_path / "a.mkv")
    times = [0, 40, 90, 400, 410, 900, 1700]
    with av.open(path, "w") as output:
        stream = add_h264(output, 10)
        stream.width, stream.height, stream.pix_fmt = 320, 180, "yuv420p"
        stream.codec_context.time_base = Fraction(1, 1000)
        for i, time in enumerate(times):
            frame = av.VideoFrame.from_ndarray(np.full((180, 320, 3), 30 * i, np.uint8), "rgb24")
            frame.pts, frame.time_base = time, Fraction(1, 1000)
            output.mux(stream.encode(frame))
        output.mux(stream.encode(None))
    full, light = VideoReader(path), ProxyReader(make(path, SECONDS))
    for millisecond in range(0, 1900, 23):
        a, b = (r.picture_at(Fraction(millisecond, 1000)) for r in (full, light))
        assert a.planes[0].mean() == pytest.approx(b.planes[0].mean(), abs=2), millisecond
    full.close()
    light.close()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="commande ffmpeg absente")
@pytest.mark.parametrize(
    "options",
    [
        ("-pix_fmt", "yuv420p"),
        ("-pix_fmt", "yuv422p10le", "-colorspace", "bt2020nc"),
        ("-vf", "scale=out_range=pc", "-pix_fmt", "yuvj420p", "-colorspace", "bt709"),
        ("-vf", "setsar=4/3", "-pix_fmt", "yuv420p"),
        ("turn",),
    ],
)
def test_colours_and_shape_are_those_of_the_original(tmp_path, small, options):
    from PIL import Image

    Image.fromarray(texture(322, 182)).save(tmp_path / "a.png")
    path = str(tmp_path / "a.mp4")
    if options == ("turn",):
        first = str(tmp_path / "b.mp4")
        ffmpeg("-i", tmp_path / "a.png", "-pix_fmt", "yuv420p", first)
        ffmpeg("-display_rotation", "90", "-i", first, "-c", "copy", path)
    else:
        ffmpeg("-i", tmp_path / "a.png", *options, path)
    full, light = VideoReader(path), ProxyReader(make(path, Fraction(1, 25)))
    a, b = full.picture_at(Fraction(0)), light.picture_at(Fraction(0))
    full.close()
    light.close()
    assert (a.matrix, a.full_range, a.rotation) == (b.matrix, b.full_range, b.rotation)
    shapes = [p.size[0] * p.pixel_aspect / p.size[1] for p in (a, b)]
    assert shapes[0] == pytest.approx(shapes[1], rel=1e-6)
    for one, two in zip(a.planes, b.planes, strict=True):
        assert one.mean() == pytest.approx(two.mean(), abs=1)
        assert one.std() == pytest.approx(
            two.std(), rel=0.15
        )  # la réduction gomme un peu les détails


def ffmpeg(*arguments):
    subprocess.run(["ffmpeg", "-v", "error", *map(str, arguments)], check=True)


def test_which_media_deserve_one():
    media = Media(1, "a.mp4", "a", Fraction(3), True, True, 3840, 2160, Fraction(60))
    assert suits(media) and suits(replace(media, width=1080, height=1920))
    assert not suits(replace(media, width=960, height=540))
    assert not suits(replace(media, is_image=True))
    assert not suits(replace(media, has_video=False, width=None, height=None))


def test_the_job_answers_in_lines(video, small, tmp_path, capsys):
    place = tmp_path / "tâche.json"
    place.write_text(json.dumps({"path": video, "seconds": "1/2"}), encoding="utf-8")
    assert proxy.run_task(str(place)) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines[0] == {"percent": 0} and lines[-1] == {"proxy": proxy.find(video)}
    place.write_text(json.dumps({"path": "/absent.mp4", "seconds": "1"}), encoding="utf-8")
    assert proxy.run_task(str(place)) == 1
    assert "introuvable" in json.loads(capsys.readouterr().out)["error"]


def test_a_changed_file_needs_another_one(tmp_path, small):
    path = write_video(tmp_path / "a.mp4", seconds=1)
    make(path, Fraction(1))
    assert proxy.find(path)
    write_video(path, seconds=2)
    assert proxy.find(path) is None
    make(path, SECONDS)
    proxy.remove(path)
    assert proxy.find(path) is None
    with pytest.raises(ProjectError):
        make(str(tmp_path / "absent.mp4"), SECONDS)


@pytest.fixture
def montage(video, small):
    """Le rush, seul puis dans une séquence."""
    engine = Engine()
    engine.run("add_media", **probe(video))
    engine.run("set_format", fps="30", width=320, height=180)
    engine.run("add_clip", media_id=engine.project.media[0].id)
    return engine, {engine.project.media[0].path: make(video, Fraction(4))}


def test_the_preview_reads_them_even_in_a_sequence(montage):
    engine, proxies = montage
    errors = []
    source = TimelineVideo(errors.append)

    def seen(frame):
        [(_clip, picture)] = source.layers(engine.project, frame)
        return picture.layers[0][1] if hasattr(picture, "layers") else picture

    assert seen(10).size == (320, 180)
    source.proxies = proxies
    assert seen(10).size == (160, 90) and numbered(seen(33)) == 33
    source.proxies = {}
    assert seen(10).size == (320, 180)
    source.proxies = proxies
    engine.run("nest", clip_ids=[c.id for c in engine.project.clips])
    assert seen(20).size == (160, 90) and numbered(seen(20)) == 20
    source.proxies = dict.fromkeys(proxies, "/absent.mp4")
    assert seen(21).size == (320, 180) and not errors  # l'original prend le relais
    source.close()


def test_the_player_switches_at_once(montage):
    import time

    engine, proxies = montage
    player = Player(engine.project)

    def shown():
        limit = time.monotonic() + 10
        while time.monotonic() < limit:
            fresh, layers = player.update()
            if fresh and player.settled:
                return layers[0][1].size
            time.sleep(0.005)
        raise AssertionError("aucune image")

    try:
        player.seek(12)
        assert shown() == (320, 180)
        player.set_proxies(proxies)
        assert shown() == (160, 90) and player.frame == 12
        player.set_proxies({})
        assert shown() == (320, 180)
    finally:
        player.close()
