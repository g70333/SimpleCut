from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
from PIL import Image, ImageSequence

from simplecut.export.formats import CARDS, FORMATS, output_size
from simplecut.export.job import Settings, describe, run
from simplecut.export.outside import usable
from simplecut.media.source import AudioReader, probe

pytestmark = pytest.mark.usefixtures("opengl")


@pytest.fixture
def short(engine):
    """Demi-seconde, qui commence par un flash blanc et un bip."""
    engine.run("add_clip", media_id=engine.project.media[0].id, length=15)
    return engine.project


def read_frames(path):
    if path.suffix == ".webp":  # FFmpeg ne sait pas relire les WebP animés
        with Image.open(path) as image:
            return [np.asarray(f.convert("RGBA")) for f in ImageSequence.Iterator(image)]
    with av.open(str(path)) as container:
        return [f.to_ndarray(format="rgba") for f in container.decode(video=0)]


@pytest.mark.parametrize("key", FORMATS)
def test_every_format_can_be_read_back(short, tmp_path, key):
    kind = FORMATS[key]
    if kind.encoders and not any(e not in CARDS and usable(e) for e in kind.encoders):
        pytest.skip("encodeur absent de cette installation")
    settings = Settings(format=key, hardware=False, fps="25" if kind.encoders else "")
    result = run(describe(short, str(tmp_path / f"film.{kind.extension}"), settings))
    output = Path(result["output"])
    if kind.images:
        files = sorted(output.iterdir())
        assert len(files) == 13
        output = files[0]
    assert not list(tmp_path.glob(".*"))
    if kind.encoders:
        frames = [f[..., :3] for f in read_frames(output)]
        assert len(frames) == (1 if kind.images else 13)
        assert frames[0].shape == (180, 320, 3)
        # Le haut de l'image porte des repères noirs ; on regarde le blanc, puis le gris.
        assert abs(int(frames[0][100].mean()) - 235) < 8
        if not kind.images:
            assert abs(int(frames[-1][100].mean()) - 60) < 8
    if kind.audio:
        sound = np.abs(AudioReader(str(output)).read(0, 24_000)).max(axis=1)
        assert sound[1_000:4_500].max() > 0.3 and sound[8_000:20_000].max() < 0.05


@pytest.mark.parametrize("key", ["png", "png-16", "apng", "webp", "webm-vp9", "mov-prores-4444"])
def test_transparency_is_kept(short, tmp_path, engine, key):
    clip = short.clips[0].id
    engine.run("set_look", clip_ids=[clip], scale=0.5)
    kind = FORMATS[key]
    path = tmp_path / f"film.{kind.extension}"
    result = run(describe(engine.project, str(path), Settings(format=key, alpha=True)))
    output = Path(result["output"])
    output = min(output.iterdir()) if kind.images else output
    if key == "webm-vp9":  # le décodeur natif ignore l'alpha, on vérifie qu'il est annoncé
        with av.open(str(output)) as container:
            metadata = {k.lower(): v for k, v in container.streams.video[0].metadata.items()}
            assert metadata.get("alpha_mode") == "1"
        return
    alpha = read_frames(output)[0][..., 3]
    assert alpha[5, 5] == 0 and alpha[90, 160] > 250


@pytest.mark.parametrize("fps, count", [("60", 30), ("24000/1001", 12), ("12", 6)])
def test_frame_rate_can_change(short, tmp_path, fps, count):
    path = tmp_path / "film.mp4"
    run(describe(short, str(path), Settings(fps=fps, hardware=False)))
    with av.open(str(path)) as container:
        assert container.streams.video[0].average_rate == Fraction(fps)
        assert sum(1 for _ in container.decode(video=0)) == count


def test_sizes():
    assert output_size(1920, 1080, 480) == (854, 480)
    assert output_size(1920, 1080, 8640) == (15360, 8640)
    assert output_size(1080, 1920, 720) == (720, 1280)
    assert output_size(2560, 1080, 0) == (2560, 1080)


def test_impossible_settings_are_explained(short, tmp_path):
    with pytest.raises(ValueError, match="50 images"):
        Settings(format="gif", fps="60")
    with pytest.raises(ValueError, match="refuse"):
        run(describe(short, str(tmp_path / "a.mpg"), Settings(format="mpg-mpeg2", fps="17")))
    full = tmp_path / "film"
    full.mkdir()
    (full / "a.txt").write_text("à garder")
    with pytest.raises(ValueError, match="pas vide"):
        run(describe(short, str(tmp_path / "film.png"), Settings(format="png")))
    assert (full / "a.txt").read_text() == "à garder"


@pytest.mark.parametrize("rate", ["12", "15", "24000/1001", "165", "360"])
def test_exported_frame_rate_is_read_back(short, tmp_path, rate):
    path = tmp_path / "film.mkv"
    run(describe(short, str(path), Settings(format="mkv-h264", hardware=False, fps=rate)))
    assert probe(str(path))["fps"] == rate
