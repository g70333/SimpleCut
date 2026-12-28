"""Fond vert : un sujet dont la transparence exacte est connue, filmé, puis retrouvé."""

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter
from test_color import compositor  # noqa: F401
from test_zones import shape_part

from simplecut.core.model import (
    AUDIO,
    CUTOUT_FIELDS,
    Clip,
    Look,
    Media,
    Project,
    ProjectError,
    Track,
    Zone,
    check_look,
)
from simplecut.export.job import Settings, describe, run
from simplecut.media.source import ImageReader, Picture
from simplecut.media.timeline import Nested
from simplecut.render import cutout
from simplecut.render.compositor import MATTE, scene_at
from simplecut.render.cutout import find_screen

WIDTH, HEIGHT, FINE = 320, 180, 4  # taille des images, et finesse du dessin du sujet
GREEN, BLUE = (70, 185, 85), (40, 70, 200)
SKIN, BROWN = (205, 150, 125), (58, 38, 28)
SCREENS = {"vert": GREEN, "bleu": BLUE, "magenta": (200, 50, 180), "cyan": (40, 180, 190)}


def linear(rgb):
    return (np.asarray(rgb, float) / 255) ** 2.4


def encoded(values):
    return np.clip(values, 0, 1) ** (1 / 2.4) * 255


def drawn(draw, opacity=1.0):
    """Part de chaque pixel que couvre un dessin."""
    image = Image.new("L", (WIDTH * FINE, HEIGHT * FINE))
    draw(ImageDraw.Draw(image))
    fine = np.asarray(image, float).reshape(HEIGHT, FINE, WIDTH, FINE)
    return fine.mean(axis=(1, 3)) / 255 * opacity


def box(left, top, right, bottom):
    return [side * FINE for side in (left, top, right, bottom)]


def moving(part):
    """Flou de mouvement horizontal."""
    return sum(np.roll(part, shift, axis=1) for shift in range(-7, 8)) / 15


def hair(draw):
    for turn in np.linspace(-1.3, 1.3, 40):
        far = 62 + 6 * np.sin(9 * turn)
        ends = [(160 + r * np.sin(turn), 92 - r * np.cos(turn)) for r in (40, far)]
        draw.line([(x * FINE, y * FINE) for x, y in ends], fill=255, width=FINE)


def subject():
    """Couleur linéaire prémultipliée, et opacité."""
    shapes = [
        ((128, 128, 128), drawn(lambda d: d.rectangle(box(70, 125, 120, 180), fill=255))),
        ((18, 18, 20), drawn(lambda d: d.rectangle(box(120, 125, 160, 180), fill=255))),
        ((235, 235, 232), drawn(lambda d: d.rectangle(box(160, 125, 200, 180), fill=255))),
        ((190, 60, 50), drawn(lambda d: d.rectangle(box(200, 125, 250, 180), fill=255))),
        (BROWN, drawn(hair)),
        (SKIN, drawn(lambda d: d.ellipse(box(122, 50, 198, 135), fill=255))),
        (SKIN, moving(drawn(lambda d: d.ellipse(box(30, 60, 60, 90), fill=255)))),
        ((230, 235, 240), drawn(lambda d: d.rectangle(box(262, 90, 292, 150), fill=255), 0.35)),
    ]
    color, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH, 1))
    for shade, part in shapes:
        part = part[..., None]
        color = linear(shade) * part + color * (1 - part)
        alpha = part + alpha * (1 - part)
    return color, alpha


COLOR, ALPHA = subject()


def planes(image):
    """RVB vers 4:2:0 : la chrominance est moyennée sur deux lignes, et calée à gauche."""
    rgb = image.astype(float) / 255
    luma = rgb @ (0.2126, 0.7152, 0.0722)
    blue, red = (rgb[..., 2] - luma) / 1.8556, (rgb[..., 0] - luma) / 1.5748

    def half(plane):
        wide = np.pad(plane, ((0, 0), (1, 1)), mode="edge")
        wide = (wide[:, :-2] + 2 * wide[:, 1:-1] + wide[:, 2:]) / 4
        return (wide[0::2, 0::2] + wide[1::2, 0::2]) / 2

    parts = (luma, 219, 16), (half(blue), 224, 128), (half(red), 224, 128)
    return tuple(np.uint8(np.clip(p * scale + base + 0.5, 0, 255)) for p, scale, base in parts)


def filmed(screen=GREEN, bounce=0.0, noise=1.2):
    """Ce que voit la caméra : le sujet devant un fond éclairé de travers, avec son reflet."""
    rng = np.random.default_rng(5)
    y, x = np.mgrid[:HEIGHT, :WIDTH]
    light = 1 - 0.45 * np.clip(np.hypot((x / WIDTH - 0.35) * 1.3, y / HEIGHT - 0.4), 0, 1)
    shade = Image.fromarray(np.uint8(ALPHA[..., 0] * 255)).filter(ImageFilter.GaussianBlur(6))
    light[6:, 13:] *= 1 - 0.4 * np.asarray(shade, float)[:-6, :-13] / 255
    back = linear(screen) * light[..., None]
    lit = COLOR * (1 + bounce * linear(screen)) + ALPHA * 0.35 * bounce * linear(screen)
    seen = encoded(lit + (1 - ALPHA) * back) + rng.normal(0, noise, COLOR.shape)
    return np.uint8(np.clip(seen, 0, 255).round())


def project_of(look, width=WIDTH, height=HEIGHT, **values):
    media = Media(3, "/a", "a", Fraction(9), True, False)
    clip = Clip(4, 3, 1, 0, 90, look=look)
    return Project(width=width, height=height, media=(media,), clips=(clip,), next_id=5, **values)


def cut(compositor, picture, look, revealed=None):  # noqa: F811
    """Couleur linéaire prémultipliée et opacité de ce qui reste."""
    project = project_of(look)
    scene = scene_at(project, [(4, picture)], 0, revealed)
    canvas = compositor.compose(scene, (WIDTH, HEIGHT), alpha=True)
    data = np.frombuffer(canvas.read(components=4, dtype="f4"), np.float32)
    return np.split(data.reshape(HEIGHT, WIDTH, 4).astype(float), [3], axis=2)


def missed(color, alpha, back):
    """Écart, sur 255, entre ce qui est incrusté sur une couleur et ce qui devrait l'être."""
    back = linear(back)
    gap = encoded(color + (1 - alpha) * back) - encoded(COLOR + (1 - ALPHA) * back)
    return np.abs(gap).mean(axis=2)


def solid(part=ALPHA[..., 0], margin=5):
    """Là où rien d'autre que le sujet n'est à moins de deux pixels."""
    full = Image.fromarray(np.uint8(part > 0.999) * 255)
    return np.asarray(full.filter(ImageFilter.MinFilter(margin))) == 255


def clear():
    """Là où rien du sujet n'est à moins de quatre pixels."""
    return solid(1 - ALPHA[..., 0], 9)


@pytest.mark.parametrize("name", SCREENS)
def test_a_subject_is_cut_out(compositor, name):  # noqa: F811
    """Cheveux, flou de mouvement et vêtements compris, sans trou, sans reste et sans reflet."""
    for bounce, limit in ((0.0, 1.9), (0.1, 3.3)):
        image = filmed(SCREENS[name], bounce)
        color, alpha = cut(compositor, Picture(planes(image)), Look(screen=find_screen(image)))
        assert alpha[clear()].max() == 0 and color[clear()].max() == 0
        assert alpha[solid()].min() > 0.7 and alpha[solid()].mean() > 0.999
        backs = ((128, 40, 160), (250, 250, 250), (5, 5, 5))
        assert np.mean([missed(color, alpha, back) for back in backs]) < limit
        strands, blurred = np.s_[25:60, 95:225], np.s_[60:90, 22:68]
        assert alpha[strands].mean() == pytest.approx(ALPHA[strands].mean(), rel=0.45)
        assert alpha[blurred].mean() == pytest.approx(ALPHA[blurred].mean(), rel=0.08)
        gray, skin = (encoded(color[place].mean(axis=(0, 1))) for place in
                      (np.s_[138:178, 74:116], np.s_[70:120, 140:180]))  # fmt: skip
        assert np.abs(gray - 128).max() < 2 and np.abs(skin - SKIN).max() < 9
    # Sans rien retirer du reflet, le gris reste teinté.
    look = Look(screen=find_screen(image), screen_spill=0)
    tinted = encoded(cut(compositor, Picture(planes(image)), look)[0][158, 95])
    assert tinted.max() - tinted.min() > 4


def test_an_image_already_in_color_is_cut_out(compositor):  # noqa: F811
    """Une image RVBA a tous ses détails de couleur, et parfois déjà des parties transparentes."""
    image = filmed(noise=0.5)
    cover = np.full((HEIGHT, WIDTH), 255, np.uint8)
    cover[:, :160] = 128
    look = Look(screen=find_screen(image))
    color, alpha = cut(compositor, Picture((np.dstack([image, cover]),)), look)
    assert missed(color, alpha, (128, 40, 160))[:, 162:].mean() < 1.2
    half = solid()[:, :158]
    assert alpha[:, :158][half].mean() == pytest.approx(128 / 255, abs=0.004)
    assert alpha[clear()].max() == 0


def test_settings_go_the_right_way(compositor):  # noqa: F811
    picture = Picture(planes(filmed(noise=0)))

    def kept(**values):
        return cut(compositor, picture, Look(screen="#46b955", **values))[1][..., 0]

    usual, glass = kept(), np.s_[95:145, 266:288]
    assert usual[glass].mean() == pytest.approx(0.35, abs=0.08)
    assert kept(screen_clean=0.6)[glass].max() == 0
    assert kept(screen_solid=0.8)[glass].min() == 1
    assert set(np.unique(kept(screen_clean=1, screen_solid=1))) <= {0, 1}
    edge = np.s_[150, 60:80]  # bord gauche du gris, à 70 pixels
    assert usual[edge][:8].max() < 0.05 and usual[edge][12:].min() > 0.95
    tight = kept(screen_shrink=1)
    assert tight[edge].sum() < usual[edge].sum() - 1.5 and tight[solid(margin=15)].min() > 0.9
    soft = kept(screen_soft=1)
    ramp = np.flatnonzero((soft[edge] > 0.03) & (soft[edge] < 0.97))
    assert len(ramp) >= 4 and (np.diff(soft[edge]) > -0.01).all()
    assert soft[solid(margin=15)].min() > 0.9 and soft[clear()].mean() < 0.02


def test_the_color_of_a_screen_is_found():
    for name, screen in SCREENS.items():
        image = filmed(screen, 0.1, noise=4)
        found = [int(find_screen(image)[i : i + 2], 16) for i in (1, 3, 5)]
        ratio = np.array(found) / screen
        assert 0.75 < ratio.min() and ratio.max() < 1.05, name  # la même, un peu à l'ombre
    # Un tissu vert dans la pièce ne passe pas avant un fond bleu.
    image = filmed(BLUE)
    image[130:170, 80:110] = GREEN
    assert find_screen(image).startswith("#2") and find_screen(image / 255) == find_screen(image)
    rng = np.random.default_rng(3)
    room = np.uint8(rng.normal((150, 145, 138), 12, (HEIGHT, WIDTH, 3)).clip(0, 255))
    assert find_screen(room) is None
    hidden = np.dstack([np.full_like(room, GREEN), np.zeros((HEIGHT, WIDTH), np.uint8)])
    assert find_screen(hidden) is None
    room[:, :60] = GREEN  # le fond ne couvre qu'un côté
    assert find_screen(room) == "#46b955"


def test_the_matte_can_be_shown(compositor):  # noqa: F811
    picture, look = Picture(planes(filmed())), Look(screen="#46b955", exposure=2)
    alpha = cut(compositor, picture, look)[1]
    shown, opaque = cut(compositor, picture, look, {4: MATTE})
    assert opaque.min() > 0.999 and np.ptp(shown, axis=2).max() == 0
    assert np.abs(encoded(shown[..., :1]) / 255 - alpha).max() < 0.015
    assert np.abs(cut(compositor, picture, look)[1] - alpha).max() == 0  # et n'en laisse rien
    zoned = replace(look, zones=(Zone(shape="rectangle", width=0.5, height=2, soft=0, erase=1),))
    shown = cut(compositor, picture, zoned, {4: MATTE})[0]  # ce qu'une zone efface y est aussi
    assert shown[:, 82:238].max() == 0 and shown[130:170, 242:248].min() > 0.99
    # Sans fond retiré, il n'y a pas de masque à montrer.
    plain, revealed = (cut(compositor, picture, Look(), {4: n})[0] for n in (0, MATTE))
    assert (plain == revealed).all()


def test_a_zone_erases_its_part(compositor):  # noqa: F811
    gray = Picture((np.full((HEIGHT, WIDTH, 4), (100, 100, 100, 255), np.uint8),))
    for zone in (
        Zone(erase=1, width=0.5, soft=0.4),
        Zone(erase=1, invert=True, shape="rectangle", rotation=20, soft=0.3),
        Zone(erase=0.7, amount=0.5, x=0.2, shape="gradient", height=0.4),
        Zone(erase=1, amount=0),
    ):
        part = shape_part(zone, WIDTH, HEIGHT)
        part = (1 - part if zone.invert else part) * zone.amount * zone.erase
        color, alpha = cut(compositor, gray, Look(zones=(zone,)))
        assert np.abs(alpha[..., 0] - (1 - part)).max() < 0.01, zone
        assert np.abs(color - linear((100, 100, 100)) * alpha).max() < 0.002
        if zone.amount:  # montrer la zone ne l'efface pas
            shown, opaque = cut(compositor, gray, Look(zones=(zone,)), {4: zone.id})
            assert opaque.min() > 0.999 and shown.min() > 0
    # Le ménage autour du sujet s'ajoute au retrait du fond.
    image = filmed()
    image[20:50, 5:40] = (120, 90, 60)  # un projecteur
    look = Look(screen="#46b955")
    mask = Zone(shape="rectangle", x=0.1, width=0.72, height=1, soft=0, invert=True, erase=1)
    dirty = cut(compositor, Picture(planes(image)), look)[1]
    clean = cut(compositor, Picture(planes(image)), replace(look, zones=(mask,)))[1]
    assert dirty[25:45, 10:35].min() > 0.95 and clean[:, :70].max() == 0
    assert (clean[:, 90:] == dirty[:, 90:]).all()


def test_a_sequence_is_cut_out_like_an_image(compositor):  # noqa: F811
    picture, look = Picture(planes(filmed())), Look(screen="#46b955")
    direct = np.dstack(cut(compositor, picture, look))
    inner = project_of(look)
    nested = Nested(inner, [(4, picture)], Fraction(0))
    assert np.abs(np.dstack(cut(compositor, nested, Look())) - direct).max() < 0.002
    # Ou l'inverse : le fond est retiré de la séquence entière.
    nested = Nested(project_of(Look()), [(4, picture)], Fraction(0))
    color, alpha = cut(compositor, nested, look)
    assert missed(color, alpha, (128, 40, 160)).mean() < 1.5 and alpha[clear()].max() == 0


def test_the_cut_is_made_once_per_image(compositor, monkeypatch):  # noqa: F811
    """Étalonner ou déplacer ne recalcule rien, et un fond remis en place ne coûte plus rien."""
    done, real = [], cutout.Cutout.apply
    monkeypatch.setattr(cutout.Cutout, "apply", lambda *a: done.append(1) or real(*a))
    picture, look = Picture(planes(filmed())), Look(screen="#46b955")
    first = cut(compositor, picture, look)
    for change in ({"exposure": 1.0}, {"x": 0.2}, {"zones": (Zone(erase=1),)}, {}):
        again = cut(compositor, picture, replace(look, **change))
    assert len(done) == 1 and all((a == b).all() for a, b in zip(first, again, strict=True))
    cut(compositor, picture, replace(look, screen_soft=0.5))
    cut(compositor, Picture(planes(filmed(noise=2))), replace(look, screen_soft=0.5))
    assert len(done) == 3
    color, alpha = cut(compositor, picture, Look())
    assert (
        len(done) == 3
        and alpha.min() > 0.999
        and all(s.cut is None for s in compositor._used.values())
    )


def test_the_export_is_cut_out_like_the_preview(compositor, tmp_path):  # noqa: F811
    Image.fromarray(filmed()).save(tmp_path / "sujet.png")
    Image.new("RGB", (WIDTH, HEIGHT), (128, 40, 160)).save(tmp_path / "decor.png")
    media = tuple(
        Media(n, str(tmp_path / f"{name}.png"), "", Fraction(5), True, False, WIDTH, HEIGHT,
              None, True)
        for n, name in ((3, "decor"), (4, "sujet"))
    )  # fmt: skip
    look = Look(screen="#46b955", screen_soft=0.2, screen_shrink=0.3, exposure=0.2)
    clips = Clip(6, 3, 1, 0, 2), Clip(7, 4, 5, 0, 2, look=look)
    tracks = Track(1, "video"), Track(5, "video"), Track(2, AUDIO)
    project = Project(
        width=WIDTH, height=HEIGHT, media=media, tracks=tracks, clips=clips, next_id=8
    )
    layers = [
        (n, ImageReader(m.path).picture_at(Fraction(0))) for n, m in zip((6, 7), media, strict=True)
    ]
    target = compositor.render(project, layers, 0)
    shown = np.frombuffer(target.read(components=3, alignment=1), np.uint8)
    shown = shown.reshape(HEIGHT, WIDTH, 3).astype(int)
    assert np.abs(shown[clear()] - (128, 40, 160)).max() <= 1
    run(describe(project, str(tmp_path / "ensemble.png"), Settings("png")))
    first = sorted((tmp_path / "ensemble").iterdir())[0]
    assert np.abs(np.asarray(Image.open(first).convert("RGB")) - shown).max() <= 1
    # Seul, le sujet s'exporte avec sa transparence.
    alone = project.with_clips(clips[1:])
    run(describe(alone, str(tmp_path / "seul.png"), Settings("png", alpha=True)))
    seen = np.asarray(Image.open(sorted((tmp_path / "seul").iterdir())[0]))
    assert (
        seen.shape[2] == 4 and seen[clear()].max() == 0 and seen[solid(margin=15)][:, 3].min() > 230
    )


def test_a_screen_needs_a_vivid_color():
    for color in ("vert", "#46b95", "46b955", "#46b95g"):
        with pytest.raises(ProjectError, match="s'écrit #rrggbb"):
            check_look(Look(screen=color))
    for color in ("#808080", "#707f70", "#000000"):
        with pytest.raises(ProjectError, match="pas assez coloré"):
            check_look(Look(screen=color))
    for name in CUTOUT_FIELDS[1:]:
        with pytest.raises(ProjectError):
            check_look(Look(screen="#46b955", **{name: 1.1}))
    assert check_look(Look(screen="#46B955")).cutout and Look(screen_soft=0.5).cutout is None
