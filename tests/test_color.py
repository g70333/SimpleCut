"""Étalonnage : le calcul de la carte graphique comparé à la même formule écrite avec NumPy."""

import colorsys
import random
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from conftest import texture
from PIL import Image

from simplecut.core.model import WHEELS, Clip, Look, Media, Project, ProjectError, Zone
from simplecut.export.job import Settings, create_context, describe, run
from simplecut.media.source import ImageReader, Picture, VideoReader
from simplecut.render.compositor import Compositor, scene_at
from simplecut.render.cube import load_cube
from simplecut.render.grade import (
    balance,
    curve,
    hue_table,
    neutral_balance,
    tone_table,
    wheels,
)
from simplecut.render.scopes import WIDTH, Scopes, chroma

LUMA = np.array([0.2126, 0.7152, 0.0722])
SOFT = 'TITLE "Essai"\n# un commentaire\nLUT_3D_SIZE {}\n'


@pytest.fixture
def compositor(opengl):
    context = create_context()
    yield Compositor(context)
    context.release()


def graded(compositor, image, look):
    """`image` étalonnée par la carte graphique, sur 16 bits, entre 0 et 1."""
    height, width = image.shape[:2]
    picture = Picture((np.dstack([image, np.full((height, width), 255, np.uint8)]),))
    media = Media(3, "/a", "a", Fraction(9), True, False)
    clip = Clip(4, 3, 1, 0, 90, look=look)
    project = Project(width=width, height=height, media=(media,), clips=(clip,), next_id=5)
    target = compositor.draw(scene_at(project, [(4, picture)], 0), (width, height), deep=True)
    data = np.frombuffer(target.read(components=3, alignment=1, dtype="nu2"), np.uint16)
    return data.reshape(height, width, 3) / 65535


def write_cube(path, change, side=17, low=0.0, high=1.0, header=SOFT):
    """Enregistre une LUT : `change` reçoit et rend des couleurs."""
    axis = np.linspace(low, high, side)
    blue, green, red = np.meshgrid(axis, axis, axis, indexing="ij")
    values = change(np.stack([red, green, blue], axis=-1)).reshape(-1, 3)
    text = header.format(side) + "\n".join(" ".join(f"{v:.6f}" for v in line) for line in values)
    path.write_text(text + "\n", encoding="utf-8")
    return str(path)


def by_hue(seen, table):
    result = seen.copy()
    for spot in np.ndindex(seen.shape[:-1]):
        color = seen[spot]
        low, reach = color.min(), color.max() - color.min()
        if reach < 1e-4:
            continue
        hue = colorsys.rgb_to_hsv(*((color - low) / reach))[0]
        place = hue * len(table) - 0.5
        first, part = int(np.floor(place)), place - np.floor(place)
        change = table[first % len(table)] * (1 - part) + table[(first + 1) % len(table)] * part
        turned = low + reach * np.array(colorsys.hsv_to_rgb((hue + change[0]) % 1, 1, 1))
        luma = color @ LUMA
        turned = (luma + (turned - turned @ LUMA) * change[1]) * change[2]
        t = np.clip((reach - 0.02) / 0.1, 0, 1)
        result[spot] += (turned - color) * t * t * (3 - 2 * t)
    return result


def expected(image, look):
    seen = image / 255
    rgb = seen**2.4 * np.array(balance(look.temperature, look.tint)) * 2**look.exposure
    seen = rgb ** (1 / 2.4)
    luma = seen @ LUMA
    dark, light = 1 - np.minimum(luma, 1), np.minimum(luma, 1)
    target = luma + look.shadows * 0.875 * luma * dark**2
    target = target + look.highlights * 0.35 * luma**2 * (1 - 0.4 * light)
    seen = seen * (np.maximum(target, 0) / np.maximum(luma, 1e-4))[..., None]
    slope = 1 + look.contrast * (1.5 if look.contrast > 0 else 1)
    seen = (seen - 0.45) * slope + 0.45
    w = {name: np.array(value) for name, value in wheels(look).items()}
    if any(getattr(look, f"{n}{part}") for n in WHEELS for part in ("", "_x", "_y")):
        moved = (seen + w["lift"] * (1 - seen)) * w["gain"] + w["offset"]
        seen = np.maximum(moved, 0) ** w["power"]
    tones = look.curve, look.curve_red, look.curve_green, look.curve_blue
    if any(tones):
        table, inside = tone_table(*tones)[0], np.clip(seen, 0, 1)
        entry = np.linspace(0, 1, len(table))
        found = [np.interp(inside[..., i], entry, table[:, i]) for i in range(3)]
        seen = np.stack(found, axis=-1) + seen - inside
    turns = look.hue_hue, look.hue_saturation, look.hue_luma
    if any(turns):
        seen = by_hue(seen, hue_table(*turns)[0])
    gray = (seen @ LUMA)[..., None]
    seen = gray + (seen - gray) * look.saturation
    return np.clip(seen, 0, 1)


def points(rng, count):
    places = sorted(rng.sample(range(101), count))
    return tuple((x / 100, round(rng.random(), 3)) for x in places)


def test_the_graphics_card_follows_the_formula(compositor):
    rng, image = random.Random(3), texture(64, 36)
    for _ in range(25):
        look = Look(
            exposure=rng.uniform(-1, 1),
            contrast=rng.uniform(-0.6, 0.6),
            highlights=rng.uniform(-1, 1),
            shadows=rng.uniform(-1, 1),
            saturation=rng.uniform(0, 2),
            temperature=rng.uniform(-1, 1),
            tint=rng.uniform(-1, 1),
        )
        if rng.random() < 0.7:
            names = [f"{w}{part}" for w in WHEELS for part in ("", "_x", "_y")]
            look = replace(look, **{n: rng.uniform(-0.6, 0.6) for n in names})
        for name in ("curve", "curve_red", "curve_green", "curve_blue"):
            if rng.random() < 0.4:
                look = replace(look, **{name: points(rng, rng.randint(1, 6))})
        for name in ("hue_hue", "hue_saturation", "hue_luma"):
            if rng.random() < 0.4:
                look = replace(look, **{name: points(rng, rng.randint(1, 6))})
        gap = np.abs(graded(compositor, image, look) - expected(image, look))
        assert np.percentile(gap, 99.5) < 0.8 / 255 and gap.max() < 4 / 255, look


def test_curves_are_smooth_and_stay_between_their_points():
    at = np.linspace(0, 1, 1001)
    assert np.allclose(curve(((0, 0), (1, 1)), at), at)
    shape = ((0.1, 0.2), (0.3, 0.8), (0.6, 0.8), (0.9, 0.4))
    found = curve(shape, at)
    assert np.allclose(np.interp([x for x, _ in shape], at, found), [y for _, y in shape])
    assert found.min() >= 0.2 - 1e-9 and found.max() <= 0.8 + 1e-9
    assert (np.diff(found[100:301]) >= -1e-12).all() and (np.diff(found[600:901]) <= 1e-12).all()
    assert (found[:100] == 0.2).all() and (found[901:] == 0.4).all()
    assert (curve(((0.5, 0.3),), at) == 0.3).all()
    ends = ((0, 0.9), (0.5, 0.5), (1, 0.9))  # le rouge donné aux deux bouts
    assert np.allclose(curve(ends, at, around=True), curve(ends[:2], at, around=True))
    around = curve(((0.05, 0.9), (0.5, 0.5), (0.95, 0.7)), at, around=True)
    assert around[0] == pytest.approx(around[-1]) and 0.7 < around[0] < 0.9


def test_wheels_pull_toward_their_color(compositor):
    """Vers le haut, une roue tire vers le rouge, comme le vecteurscope. Elle garde la lumière."""
    gray = np.full((8, 8, 3), 128, np.uint8)
    dark, light = np.full((8, 8, 3), 30, np.uint8), np.full((8, 8, 3), 225, np.uint8)

    def change(image, **look):
        return (graded(compositor, image, Look(**look))[4, 4] - image[4, 4] / 255) * 255

    for name in WHEELS:
        red, blue = change(gray, **{f"{name}_y": 0.5}), change(gray, **{f"{name}_x": 0.5})
        assert red[0] > 4 and red[1] < -0.5 and abs(red @ LUMA) < 1.5
        assert blue[2] > 4 and abs(blue[0]) < 1 and abs(blue @ LUMA) < 1.5
    assert change(dark, lift=0.5).mean() > 4 * change(light, lift=0.5).mean() > 0
    assert change(light, gain=0.1).mean() > 4 * change(dark, gain=0.1).mean() > 0
    assert change(gray, gamma=0.3).mean() > max(
        change(dark, gamma=0.3).mean(), change(light, gamma=0.3).mean()
    )


def test_hue_curves_only_touch_their_color(compositor):
    image = np.array([[(200, 40, 40), (40, 60, 200), (120, 120, 120)]], np.uint8).repeat(4, 0)
    near_red = ((0.0, 0.0), (0.15, 0.5), (0.85, 0.5))
    result = graded(compositor, image, Look(hue_saturation=near_red))[2] * 255
    assert result[0].max() - result[0].min() < 2  # le rouge n'a plus de couleur
    assert np.abs(result[1:] - image[0, 1:]).max() < 1
    to_green = ((0.0, 0.5 + 1 / 3), (0.15, 0.5), (0.85, 0.5))
    pale = np.full((4, 4, 3), (150, 110, 110), np.uint8)
    result = graded(compositor, pale, Look(hue_hue=to_green))[2, 2] * 255
    assert result.argmax() == 1 and result @ LUMA == pytest.approx(pale[0, 0] @ LUMA, abs=0.5)


def test_color_tables(compositor, tmp_path):
    image = texture(64, 36, seed=5)
    plain = write_cube(tmp_path / "neutre.cube", lambda c: c)
    assert np.abs(graded(compositor, image, Look(lut=plain)) * 255 - image).max() < 1
    swap = write_cube(tmp_path / "échange.cube", lambda c: c[..., ::-1], 5)
    result = graded(compositor, image, Look(lut=swap)) * 255
    assert np.abs(result - image[..., ::-1]).max() < 1
    half = graded(compositor, image, Look(lut=swap, lut_amount=0.5)) * 255
    assert np.abs(half - (image / 2 + image[..., ::-1] / 2)).max() < 1
    # Un cube dont les entrées vont de -1 à 2, comme pour des images à grande dynamique.
    header = "LUT_3D_SIZE {}\r\nDOMAIN_MIN -1 -1 -1\r\nDOMAIN_MAX 2 2 2\r\n"
    wide = write_cube(tmp_path / "large.cube", lambda c: c / 2 + 0.25, 25, -1, 2, header)
    result = graded(compositor, image, Look(lut=wide))
    assert np.abs(result - (image / 510 + 0.25)).max() < 1 / 255
    # Une courbe par couleur, puis un cube.
    ramp = np.linspace(0, 1, 256)
    lines = "\n".join(f"{v**2:.6f} {v:.6f} {1 - v:.6f}" for v in ramp)
    (tmp_path / "courbe.cube").write_text("LUT_1D_SIZE 256\n" + lines)
    result = graded(compositor, image, Look(lut=str(tmp_path / "courbe.cube")))
    wanted = image / 255
    wanted = np.stack([wanted[..., 0] ** 2, wanted[..., 1], 1 - wanted[..., 2]], axis=-1)
    assert np.abs(result - wanted).max() < 1 / 255
    both = open(swap, encoding="utf-8").read().split("LUT_3D_SIZE 5\n")[1]
    both = f"LUT_1D_SIZE 256\nLUT_3D_SIZE 5\n{lines}\n{both}"
    (tmp_path / "deux.cube").write_text(both)
    result = graded(compositor, image, Look(lut=str(tmp_path / "deux.cube")))
    assert np.abs(result - wanted[..., ::-1]).max() < 1 / 255


@pytest.mark.parametrize(
    "text",
    [
        "",
        "bonjour",
        "LUT_3D_SIZE 2\n0 0 0\n1 1 1\n",
        "LUT_3D_SIZE 1000\n",
        "LUT_1D_SIZE 2\n0 0\n1 1",
    ],
)
def test_broken_tables_are_refused(tmp_path, text):
    (tmp_path / "a.cube").write_text(text)
    with pytest.raises(ProjectError, match="LUT illisible"):
        load_cube(str(tmp_path / "a.cube"))
    with pytest.raises(ProjectError, match="LUT introuvable"):
        load_cube(str(tmp_path / "b.cube"))


HEAVY = Look(
    exposure=0.3,
    contrast=0.2,
    temperature=0.2,
    lift_x=0.15,
    gamma_y=0.1,
    gain_x=-0.1,
    curve=((0, 0.05), (0.3, 0.25), (0.8, 0.9), (1, 1)),
    curve_blue=((0, 0), (0.5, 0.45), (1, 1)),
    hue_saturation=((0, 0.7), (0.3, 0.5), (0.6, 0.3)),
    saturation=1.2,
)


def test_the_export_looks_like_the_preview(opengl, tmp_path):
    """Même image à un niveau près sans perte, et sans différence visible en H.264."""
    warm = write_cube(tmp_path / "chaud.cube", lambda c: c ** (0.8, 1.0, 1.3), 9)
    colors = np.random.default_rng(8).integers(20, 235, (5, 7, 3)).astype(np.uint8)
    original = Image.fromarray(colors).resize((320, 180), Image.BICUBIC)
    original.save(tmp_path / "photo.png")
    media = Media(
        3, str(tmp_path / "photo.png"), "", Fraction(5), True, False, 320, 180, None, True
    )
    zones = (
        Zone(id=1, x=-0.2, width=0.4, rotation=20, exposure=0.8, lut=warm),
        Zone(id=2, shape="gradient", y=0.3, tint=0.5, amount=0.7),
        Zone(id=3, shape="all", hue=0.6, hue_width=0.15, saturation=0.2),
    )
    look = replace(HEAVY, lut=warm, lut_amount=0.8, zones=zones)
    clip = Clip(4, 3, 1, 0, 3, look=look)
    project = Project(width=320, height=180, media=(media,), clips=(clip,), next_id=5)
    video = tmp_path / "film.mp4"
    run(describe(project, str(tmp_path / "images.png"), Settings("png")))
    run(describe(project, str(video), Settings("mp4-h264", "max", hardware=False)))
    exact = Image.open(sorted((tmp_path / "images").iterdir())[0]).convert("RGB")
    context = create_context()
    compositor = Compositor(context)

    def seen(project, reader):
        target = compositor.render(project, [(4, reader.picture_at(Fraction(0)))], 0)
        data = np.frombuffer(target.read(components=3, alignment=1), np.uint8)
        return data.reshape(180, 320, 3).astype(int)

    shown = seen(project, ImageReader(media.path))
    reader = VideoReader(str(video))
    encoded = seen(project.with_clips([replace(clip, look=Look())]), reader)
    reader.close()
    context.release()
    assert np.abs(shown - np.asarray(original)).mean() > 15  # bien étalonnée
    assert np.abs(shown - np.asarray(exact)).max() <= 1
    gap = encoded - shown
    assert np.abs(gap).mean() < 1.5 and np.abs(gap.mean(axis=(0, 1))).max() < 0.6
    (tmp_path / "chaud.cube").unlink()
    with pytest.raises(ProjectError, match="LUT introuvable"):
        run(describe(project, str(video), Settings()))
    assert video.exists()


def test_the_balance_of_a_picked_color_makes_it_gray(compositor):
    for color in ((150, 128, 110), (105, 120, 140), (110, 128, 120), (128, 128, 128)):
        temperature, tint = neutral_balance(tuple(c / 255 for c in color))
        look = Look(temperature=temperature, tint=tint)
        result = graded(compositor, np.full((8, 8, 3), color, np.uint8), look)[4, 4] * 255
        assert result.max() - result.min() < 0.5, color


@pytest.fixture
def scopes(compositor):
    return Scopes(compositor._ctx)


def measured(scopes, image, *kinds, zoom=1.0):
    image = np.dstack([image, np.full(image.shape[:2], 255, np.uint8)])
    texture = scopes._ctx.texture(image.shape[1::-1], 4, image.tobytes())
    scopes.measure(texture, kinds, zoom)
    results = scopes.collect()
    texture.release()
    return results


def test_scopes_put_a_flat_color_where_it_belongs(scopes):
    color = 40, 130, 220
    image = np.full((90, 160, 3), color, np.uint8)
    found = measured(scopes, image, "luma", "rgb", "parade", "vector", "histogram")
    counts = found["histogram"]
    assert [int(c.argmax()) for c in counts.T] == list(color)
    assert (counts.max(axis=0) == WIDTH * 288).all()  # aucun point perdu ni compté deux fois
    lit = {kind: data[..., :3].max(axis=2) > 60 for kind, data in found.items() if data.ndim == 3}
    rows = {kind: sorted(255 - np.flatnonzero(lit[kind].any(axis=1))) for kind in lit}
    assert rows["rgb"] == rows["parade"] == list(color)
    assert rows["luma"] == [round(float(np.dot(color, LUMA)))]
    for part, level in enumerate(color):  # trois tiers, un par couleur
        third = lit["parade"][255 - level]
        assert third[part * 170 : part * 170 + 170].all() and third.sum() == 170
    [[y, x]] = np.argwhere(lit["vector"])
    right, up = chroma(*(c / 255 for c in color))
    assert (x, y) == (int(256 * (0.5 + right)), int(256 * (0.5 - up)))
    [[y, x]] = np.argwhere(measured(scopes, image, "vector", zoom=2)["vector"][..., :3].max(2) > 60)
    assert (x, y) == (int(256 * (0.5 + 2 * right)), int(256 * (0.5 - 2 * up)))


def test_scopes_keep_left_and_right(scopes):
    image = np.zeros((90, 160, 3), np.uint8)
    image[:, 80:] = 255
    trace = measured(scopes, image, "luma")["luma"][..., 0] > 60
    assert trace[255, :255].all() and trace[0, 255:].all() and trace.sum() == WIDTH
