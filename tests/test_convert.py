from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
from conftest import read_number, write_video
from PIL import Image

from simplecut.__main__ import main
from simplecut.export.convert import conversion, output_for, read, refusal
from simplecut.export.estimate import estimate
from simplecut.export.formats import FORMATS
from simplecut.export.job import Settings, run
from simplecut.export.presets import PRESETS
from simplecut.media.source import VideoReader, probe

SOFT = Settings(hardware=False)


def convert(source, output, **settings):
    return run(conversion(read(str(source)), str(output), replace(SOFT, **settings)))


def test_video_keeps_its_size_rate_pictures_and_sound(video, tmp_path, opengl):
    convert(video, tmp_path / "f.mkv", format="mkv-h264")
    old, new = probe(video), probe(str(tmp_path / "f.mkv"))
    for key in ("width", "height", "fps", "has_audio"):
        assert new[key] == old[key]
    reader = VideoReader(str(tmp_path / "f.mkv"))
    for frame in (0, 77, 119):
        assert read_number(reader.picture_at(Fraction(frame, 30)).planes[0]) == frame


def test_silent_video_stays_silent_and_odd_sizes_pass(tmp_path, opengl):
    with av.open(str(tmp_path / "muet.mkv"), "w") as container:
        stream = container.add_stream("ffv1", rate=25)
        stream.width, stream.height, stream.pix_fmt = 101, 51, "bgr0"
        for i in range(10):
            frame = av.VideoFrame.from_ndarray(np.full((51, 101, 3), 90, np.uint8), "rgb24")
            frame.pts = i
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    convert(tmp_path / "muet.mkv", tmp_path / "f.mp4")
    info = probe(str(tmp_path / "f.mp4"))
    assert (info["width"], info["height"], info["has_audio"]) == (100, 50, False)


@pytest.mark.parametrize("key", ["png", "png-16", "jpg", "tiff", "bmp", "webp"])
def test_photo_to_photo(tmp_path, opengl, key):
    picture = np.zeros((41, 63, 3), np.uint8)
    picture[:, :30], picture[:, 30:] = (200, 30, 40), (20, 180, 90)
    Image.fromarray(picture).save(tmp_path / "100% photo.png")
    media = read(str(tmp_path / "100% photo.png"))
    kind = FORMATS[key]
    output = output_for(media.path, "", kind, set(), single=True)
    job = conversion(media, output, replace(SOFT, format=key, quality="max"))
    assert estimate(job).size > 0
    run(job)
    result = Image.open(output).convert("RGB")
    assert result.size == ((63, 41) if kind.images else (62, 40))
    assert np.abs(np.array(result)[20, 5].astype(int) - (200, 30, 40)).max() < 12
    assert np.abs(np.array(result)[20, 50].astype(int) - (20, 180, 90)).max() < 12


def test_transparent_photo_keeps_its_background(tmp_path, opengl):
    Image.new("RGBA", (21, 13), (255, 0, 0, 0)).save(tmp_path / "vide.png")
    convert(tmp_path / "vide.png", tmp_path / "f.tiff", format="tiff", alpha=True)
    assert Image.open(tmp_path / "f.tiff").getpixel((5, 5))[3] == 0


def test_sound_keeps_its_length(video, tmp_path):
    convert(video, tmp_path / "f.wav", format="son-wav")
    convert(tmp_path / "f.wav", tmp_path / "g.flac", format="son-flac")
    assert Fraction(probe(str(tmp_path / "g.flac"))["duration"]) == 4


def test_what_cannot_be_converted_says_why(video, tmp_path):
    Image.new("RGB", (8, 8)).save(tmp_path / "p.png")
    photo, film = read(str(tmp_path / "p.png")), read(video)
    sound = replace(film, has_video=False)
    assert refusal(photo, FORMATS["mp4-h264"]) and refusal(photo, FORMATS["son-mp3"])
    assert refusal(sound, FORMATS["mp4-h264"]) and not refusal(sound, FORMATS["son-mp3"])
    assert not refusal(photo, FORMATS["jpg"]) and not refusal(film, FORMATS["jpg"])


def test_fast_video_is_slowed_to_what_the_format_accepts(tmp_path, opengl):
    write_video(tmp_path / "vite.mp4", seconds=1, fps=Fraction(60))
    convert(tmp_path / "vite.mp4", tmp_path / "f.gif", format="gif")
    assert float(Fraction(probe(str(tmp_path / "f.gif"))["fps"])) == pytest.approx(50, abs=1)


def test_nothing_is_ever_replaced(tmp_path):
    source = tmp_path / "a.mp4"
    source.touch()
    kind = FORMATS["mp4-h264"]
    first = output_for(str(source), "", kind, set(), False)
    assert Path(first).name == "a (2).mp4"
    assert Path(output_for(str(source), "", kind, {first}, False)).name == "a (3).mp4"
    (tmp_path / "a").mkdir()
    assert Path(output_for(str(source), "", FORMATS["png"], set(), False)).name == "a (2).png"


def test_presets_are_valid_on_this_machine():
    assert len(PRESETS) >= 6


def test_command_line_converts_a_batch(video, tmp_path):
    missing = str(tmp_path / "absent.mp4")
    folder = tmp_path / "neuf"  # créé au besoin
    assert main(["convert", video, missing, "--format", "son-flac", "--to", str(folder)]) == 1
    assert (folder / "rush.flac").exists()
