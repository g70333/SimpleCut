import random
from fractions import Fraction

import av
import numpy as np
import pytest
from conftest import read_number, write_video
from PIL import Image

from simplecut.core.model import ProjectError
from simplecut.media.source import (
    AudioReader,
    ImageReader,
    VideoReader,
    _whole_frames,
    probe,
    read_peaks,
)


def test_probe(video):
    info = probe(video)
    assert (info["width"], info["height"], info["fps"]) == (320, 180, "30")
    assert Fraction(info["duration"]) == 4


def test_rounded_duration_keeps_the_last_frame():
    rate = Fraction(30000, 1001)
    assert _whole_frames(Fraction(2969, 1000), rate) == 89 / rate
    assert _whole_frames(Fraction(298, 100), rate) == Fraction(298, 100)


@pytest.mark.parametrize("fps", [Fraction(30), Fraction(24000, 1001), Fraction(60)])
@pytest.mark.parametrize("extension", ["mp4", "mkv"])
def test_every_frame_is_exact(tmp_path, fps, extension):
    path = write_video(tmp_path / f"v.{extension}", seconds=3, fps=fps)
    count = int(3 * fps)
    reader = VideoReader(path)
    order = list(range(count)) + random.Random(2).sample(range(count), 40)
    for i in order:
        assert read_number(reader.picture_at(i / fps).planes[0]) == i
    assert read_number(reader.picture_at(Fraction(50)).planes[0]) == count - 1
    reader.close()


def test_audio_is_the_same_after_a_jump(video):
    whole = AudioReader(video)
    reference = np.concatenate([whole.read(i, 1000) for i in range(0, 190_000, 1000)])
    level = np.abs(reference).max(axis=1)
    assert np.argmax(level > 0.2) < 60
    assert abs(int(np.argmax(level[47_000:] > 0.2)) - 1_000) < 60
    jumping = AudioReader(video)
    for start in random.Random(3).sample(range(180_000), 40):
        assert np.allclose(jumping.read(start, 3000), reference[start : start + 3000], atol=1e-3)


def test_audio_past_the_end_is_silent(video):
    reader = AudioReader(video)
    assert not reader.read(48_000 * 60, 500).any()
    assert reader.read(0, 500).shape == (500, 2)


def test_unreadable_files(tmp_path):
    bad = tmp_path / "faux.mp4"
    bad.write_bytes(b"rien" * 100)
    for path in (bad, tmp_path / "absent.mp4"):
        with pytest.raises(ProjectError):
            probe(str(path))
    with pytest.raises(ProjectError):
        probe("http://127.0.0.1:9/a.mp4")


def test_photo_keeps_its_transparency(tmp_path):
    path = tmp_path / "logo.png"
    Image.new("RGBA", (64, 32), (200, 100, 50, 128)).save(path)
    info = probe(str(path))
    assert info["is_image"] and (info["width"], info["height"]) == (64, 32)
    assert not info["has_audio"] and "fps" not in info
    picture = ImageReader(str(path)).picture_at(Fraction(99))
    assert picture.planes[0].shape == (32, 64, 4)
    assert tuple(picture.planes[0][5, 5]) == (200, 100, 50, 128)


@pytest.mark.parametrize("extension", ["jpg", "bmp", "webp", "gif", "tiff"])
def test_photo_formats(tmp_path, extension):
    path = tmp_path / f"photo.{extension}"
    Image.new("RGB", (64, 32), (200, 100, 50)).save(path)
    assert probe(str(path))["is_image"]
    assert ImageReader(str(path)).picture_at(Fraction(0)).size == (64, 32)


def test_thumbnails_and_waveform(video):
    reader = VideoReader(video)
    exact = reader.thumbnail(Fraction(47, 30), 180, exact=True)
    assert exact.shape == (180, 320, 3) and read_number(exact[..., 0]) == 47
    quick = reader.thumbnail(Fraction(100, 30), 45, exact=False)
    assert quick.shape == (45, 80, 3)
    peaks = read_peaks(video)
    assert abs(len(peaks) - 400) <= 100
    assert peaks[102] > 100 and peaks[150] < 5


@pytest.mark.parametrize("rate", [44_100, 48_000])
def test_hole_in_the_sound_becomes_silence(tmp_path, rate):
    """Un son coupé entre 1 s et 2 s ne doit pas avancer la suite."""
    path = tmp_path / "trou.mkv"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("pcm_s16le", rate=rate, layout="mono")
        for start in range(0, 4 * rate, rate // 100):
            if rate <= start < 2 * rate:
                continue
            t = np.arange(start, start + rate // 100) / rate
            tone = (16_000 * np.sin(2 * np.pi * 1000 * t)).astype(np.int16)
            frame = av.AudioFrame.from_ndarray(tone.reshape(1, -1), "s16", "mono")
            frame.sample_rate, frame.pts = rate, start
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    level = np.abs(AudioReader(str(path)).read(0, 48_000 * 4)).max(axis=1)
    assert level[60_000:90_000].max() < 0.01
    assert level[2_000:46_000].max() > 0.2 and level[100_000:190_000].max() > 0.2
