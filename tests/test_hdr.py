"""Vidéos HDR : converties vers les couleurs d'un écran ordinaire, partout de la même façon."""

import shutil
import subprocess
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from PIL import Image

from simplecut.core.model import Clip, Look, Media, Project
from simplecut.export.job import create_context
from simplecut.media import proxy
from simplecut.media.hdr import to_sdr
from simplecut.media.source import VideoReader
from simplecut.motion.follow import luminance
from simplecut.render.compositor import Compositor

CODES = {"pq": "smpte2084", "hlg": "arib-std-b67"}
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="commande ffmpeg absente")


def shades(width, height):
    """Des couleurs douces, que la chrominance réduite de moitié ne change pas."""
    dots = np.random.default_rng(3).integers(40, 215, (6, 8, 3), np.uint8)
    return np.asarray(Image.fromarray(dots).resize((width, height), Image.Resampling.BICUBIC))


@pytest.fixture(params=["pq", "hlg"])
def video(request, tmp_path):
    """Une image fixe, dont les couleurs sont prises pour des codes HDR."""
    Image.fromarray(shades(320, 180)).save(tmp_path / "a.png")
    path = str(tmp_path / "a.mp4")
    tags = ["-colorspace", "bt2020nc", "-color_primaries", "bt2020", "-color_range", "tv"]
    shape = "scale=out_color_matrix=bt2020:out_range=tv,format=yuv420p10le"
    trc = f"color_trc={CODES[request.param]}"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-loop", "1", "-t", "0.2", "-i", tmp_path / "a.png", "-vf"]
        + [f"{shape},setparams={trc}", "-crf", "4", *tags, "-color_trc", CODES[request.param]]
        + [path],
        check=True,
    )  # fmt: skip
    return path, request.param


def render(context, picture, **look):
    media = Media(3, "/a", "a", Fraction(9), True, False)
    clip = Clip(4, 3, 1, 0, 90, look=Look(**look))
    project = Project(width=320, height=180, media=(media,), clips=(clip,), next_id=5)
    target = Compositor(context).render(project, [(4, picture)], 0)
    return np.frombuffer(target.read(components=3, alignment=1), np.uint8).reshape(180, 320, 3)


@pytest.fixture
def context(opengl):
    context = create_context()
    yield context
    context.release()


def test_greys_follow_the_standards():
    """Repères des recommandations BT.2100 et BT.2408."""
    gray = lambda code, kind: float(to_sdr(np.full((1, 3), code), kind)[0, 0])  # noqa: E731
    for kind in ("pq", "hlg"):
        steps = [gray(code, kind) for code in np.linspace(0, 1, 200)]
        assert steps[0] == 0 and np.all(np.diff(steps) >= -1e-6)
        assert np.abs(np.diff(steps)).max() < 0.03  # aucune marche
    # Un gris moyen de 18 %, à 26 nits : la même lumière sur un écran ordinaire.
    assert gray(0.38, "pq") == pytest.approx((26 / 203) ** (1 / 2.4), abs=0.01)
    assert gray(0.38, "hlg") == pytest.approx((26 / 203) ** (1 / 2.4), abs=0.01)
    # Le blanc de référence garde de la place pour les reflets, et 1000 nits touchent le blanc.
    assert 0.8 < gray(0.58, "pq") < 0.95 and gray(0.75, "hlg") == pytest.approx(
        gray(0.58, "pq"), abs=0.01
    )
    assert gray(0.7518, "pq") == pytest.approx(1, abs=0.002) == gray(1.0, "hlg")


@pytest.mark.parametrize("kind", ["pq", "hlg"])
def test_a_neutral_stays_neutral_and_a_colour_is_kept(kind):
    white = to_sdr(np.linspace(0, 1, 20)[:, None].repeat(3, 1), kind)
    assert np.ptp(white, axis=1).max() < 0.005
    red = to_sdr(np.array([[0.5, 0.45, 0.45]]), kind)[0]
    assert red[0] > red[1] + 0.05 and red[1] == pytest.approx(red[2], abs=0.1)


@needs_ffmpeg
def test_preview_thumbnails_and_proxies_agree(video, context, tmp_path, monkeypatch):
    path, kind = video
    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "data"))
    reader = VideoReader(path)
    picture = reader.picture_at(Fraction(0))
    assert picture.transfer == kind and picture.matrix == "bt2020"
    assert picture.planes[0].dtype == np.uint16 and picture.planes[0].max() < 1024
    seen = render(context, picture).astype(float)
    expected = 255 * to_sdr(shades(320, 180) / 255, kind)
    assert np.abs(seen - expected).mean() < 3
    small = reader.thumbnail(Fraction(0), 180, True).astype(float)
    assert np.abs(small - seen).mean() < 3
    assert luminance(picture).max() <= 255
    reader.close()
    light = proxy.ProxyReader(proxy.make(path, Fraction(1, 5)))
    copied = light.picture_at(Fraction(0))
    assert copied.planes[0].dtype == np.uint16  # pas de marches dans les dégradés
    copy = render(context, copied).astype(float)
    light.close()
    assert np.abs(copy - seen).mean() < 3


@needs_ffmpeg
def test_a_cut_out_layer_is_converted_too(video, context):
    path, _kind = video
    reader = VideoReader(path)
    picture = reader.picture_at(Fraction(0))
    reader.close()
    plain = render(context, picture).astype(float)
    # Un sujet détouré, gardé en entier : ce chemin lit l'image autrement.
    whole = replace(picture, mask=np.full((90, 160), 255, np.uint8))
    kept = render(context, whole, subject="/masque.mp4").astype(float)
    assert np.abs(plain - kept).mean() < 3
