"""Photos des téléphones et des appareils : HEIC, et grandes photos JPEG."""

from fractions import Fraction

import numpy as np
import pillow_heif
import pytest
from PIL import Image, ImageCms

from simplecut.core.model import ProjectError
from simplecut.media import heic
from simplecut.media.source import ImageReader, VideoReader, probe

pytestmark = pytest.mark.skipif(
    not pillow_heif.libheif_info()["HEIF"], reason="cette installation ne sait que lire le HEIC"
)


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "data"))


def write(path, picture, **options) -> str:
    pillow_heif.from_pillow(picture).save(path, quality=95, **options)
    return str(path)


def seen(path) -> np.ndarray:
    reader = VideoReader(path)
    found = reader.thumbnail(Fraction(0), 90, True)
    reader.close()
    return found


def test_a_heic_photo_is_read_once_and_kept(tmp_path):
    path = write(tmp_path / "IMG_0001.HEIC", Image.new("RGB", (320, 180), (200, 60, 30)))
    assert not heic.known(path)
    info = probe(path)
    assert (info["width"], info["height"], info["is_image"]) == (320, 180, True)
    assert info["path"] == path and info["name"] == "IMG_0001.HEIC"
    assert heic.known(path) == heic.stored(path)
    assert np.abs(seen(path).mean((0, 1)) - (200, 60, 30)).max() < 4
    assert ImageReader(path).picture_at(Fraction(0)) is not None


def test_transparency_is_kept(tmp_path):
    path = write(tmp_path / "logo.heif", Image.new("RGBA", (64, 64), (0, 255, 0, 128)))
    assert heic.stored(path).endswith(".png")
    assert len(ImageReader(path).picture_at(Fraction(0)).planes) == 1


def test_the_colours_of_the_phone_become_those_of_the_montage(tmp_path):
    """Avec un profil où rouge et vert sont échangés, l'erreur sauterait aux yeux."""
    space = ImageCms.createProfile("sRGB")
    data = bytearray(ImageCms.ImageCmsProfile(space).tobytes())
    count = int.from_bytes(data[128:132], "big")
    tags = {bytes(data[132 + 12 * i : 136 + 12 * i]): 132 + 12 * i for i in range(count)}
    red, green = tags[b"rXYZ"] + 4, tags[b"gXYZ"] + 4
    data[red : red + 8], data[green : green + 8] = data[green : green + 8], data[red : red + 8]
    picture = Image.new("RGB", (64, 64), (220, 40, 40))
    path = write(tmp_path / "p3.heic", picture, icc_profile=bytes(data))
    found = seen(path).mean((0, 1))
    assert found[1] > 200 and found[0] < 60


def test_a_damaged_photo_is_refused(tmp_path):
    path = tmp_path / "casse.heic"
    path.write_bytes(b"rien")
    with pytest.raises(ProjectError, match="Lecture impossible"):
        probe(str(path))


@pytest.mark.parametrize("name", ["photo.jpg", "photo.JPEG", "photo.png"])
def test_a_large_photo_is_seen(tmp_path, name):
    """FFmpeg n'ouvre pas une grande photo JPEG comme une petite."""
    path = tmp_path / name
    Image.new("RGB", (4000, 3000), (200, 60, 30)).save(path)
    assert np.abs(seen(str(path)).mean((0, 1)) - (200, 60, 30)).max() < 4


def test_a_large_photo_taken_upright_is_upright(tmp_path):
    path, exif = tmp_path / "debout.jpg", Image.Exif()
    exif[274] = 6
    picture = Image.new("RGB", (4000, 3000), "blue")
    picture.paste("red", (0, 0, 2000, 3000))  # la gauche, qui doit se retrouver en haut
    picture.save(path, exif=exif)
    info = probe(str(path))
    assert (info["width"], info["height"]) == (3000, 4000)
    found = seen(str(path))
    assert found[5].mean(0)[0] > 200 and found[-5].mean(0)[2] > 200
