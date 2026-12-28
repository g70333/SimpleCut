"""Zones d'étalonnage : la part que la carte graphique étalonne, comparée à NumPy."""

import colorsys
import random
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from conftest import texture
from test_color import LUMA, compositor, expected, graded  # noqa: F401

from simplecut.core.model import (
    SHAPES,
    ZONE_LIMITS,
    Clip,
    Grade,
    Look,
    Media,
    Project,
    ProjectError,
    Zone,
)
from simplecut.media.source import Picture
from simplecut.render.compositor import scene_at
from simplecut.render.zone import key_around, key_with


def smooth(low, high, value):
    t = np.clip((value - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def shape_part(zone, width, height):
    """Part de la forme à chaque pixel. Les bords francs ne sont justes qu'à un pixel près."""
    rows, columns = np.mgrid[:height, :width]
    x = ((columns + 0.5) / width - 0.5 - zone.x) * width / height
    y = (rows + 0.5) / height - 0.5 - zone.y
    angle = np.radians(zone.rotation)
    along = np.cos(angle) * x + np.sin(angle) * y
    across = np.cos(angle) * y - np.sin(angle) * x
    half = zone.width / 2 * width / height, zone.height / 2
    if zone.shape == "ellipse":
        far = np.hypot(along / half[0], across / half[1])
        return 1 - smooth(1 - zone.soft, 1, far)
    if zone.shape == "rectangle":
        band = zone.soft * min(half)
        sides = (np.abs(along) - half[0], np.abs(across) - half[1])
        return np.prod([1 - smooth(-band, 0, side) for side in sides], axis=0)
    return 1 - smooth(-half[1], half[1], across) if zone.shape == "gradient" else np.ones(x.shape)


def key_part(zone, color):
    """Part d'une couleur, entre 0 et 1."""

    def among(value, low, high):
        soft = zone.key_soft
        return smooth(low - soft, low, value) * (1 - smooth(high, high + soft, value))

    hue, _, high = colorsys.rgb_to_hsv(*color)
    reach = high - min(color)
    away = abs((hue - zone.hue + 0.5) % 1 - 0.5)
    part = 1 - smooth(zone.hue_width, zone.hue_width + 0.5 * zone.key_soft, away)
    part *= smooth(0.02, 0.08, reach)
    part *= among(reach / max(high, 0.2), zone.vivid_low, zone.vivid_high)
    return part * among(np.dot(color, LUMA), zone.luma_low, zone.luma_high)


def test_shapes_follow_the_formula(compositor):  # noqa: F811
    """Sur un gris uni, une zone d'un diaphragme de plus montre directement sa forme."""
    rng, gray = random.Random(4), np.full((90, 160, 3), 100, np.uint8)
    base = (100 / 255) ** 2.4
    for index in range(24):
        zone = Zone(
            shape=list(SHAPES)[index % 4],
            x=rng.uniform(-0.5, 0.5),
            y=rng.uniform(-0.5, 0.5),
            width=rng.uniform(0.2, 1.2),
            height=rng.uniform(0.2, 1.2),
            rotation=rng.uniform(-180, 180),
            soft=rng.uniform(0.15, 1),
            invert=rng.random() < 0.3,
            amount=rng.uniform(0.3, 1),
            exposure=1,
        )
        part = shape_part(zone, 160, 90)
        part = (1 - part if zone.invert else part) * zone.amount
        found = graded(compositor, gray, Look(zones=(zone,)))[..., 0] ** 2.4 / base - 1
        assert np.abs(found - part).max() < 0.01, zone


def test_hard_edges_are_clean(compositor):  # noqa: F811
    gray = np.full((90, 160, 3), 100, np.uint8)
    for shape in ("ellipse", "rectangle"):
        zone = Zone(shape=shape, soft=0, height=0.5, width=0.4, saturation=1, exposure=1)
        found = graded(compositor, gray, Look(zones=(zone,)))[..., 0]
        low, high = found.min(), found.max()
        assert low == pytest.approx(100 / 255, abs=0.002) and high > low + 0.1
        between = (found > low + 0.01) & (found < high - 0.01)
        assert 0 < between.sum() < 250  # un pixel de transition, tout autour


def test_colors_are_chosen_by_hue_saturation_and_luminosity(compositor):  # noqa: F811
    rng = random.Random(9)
    for _ in range(12):
        zone = Zone(
            shape="all",
            hue=rng.random(),
            hue_width=rng.uniform(0.02, 0.3),
            vivid_low=rng.uniform(0, 0.4),
            vivid_high=rng.uniform(0.5, 1),
            luma_low=rng.uniform(0, 0.4),
            luma_high=rng.uniform(0.5, 1),
            key_soft=rng.uniform(0.02, 0.3),
            exposure=-1,
        )
        for _ in range(20):
            color = np.array([rng.randrange(20, 256) for _ in range(3)], np.uint8)
            image = np.full((6, 6, 3), color, np.uint8)
            found = graded(compositor, image, Look(zones=(zone,)))[3, 3]
            wanted = (color / 255) ** 2.4 * (1 - 0.5 * key_part(zone, color / 255))
            assert np.abs(found - wanted ** (1 / 2.4)).max() < 1.5 / 255, (zone, color)


def test_the_pipette_selects_what_was_clicked():
    sky, skin, gray = (0.35, 0.55, 0.85), (0.8, 0.6, 0.5), (0.5, 0.5, 0.51)
    for color in (sky, skin, gray):
        zone = Zone(shape="all", **key_around(color))
        assert key_part(zone, color) > 0.98 or color is gray
        others = [c for c in (sky, skin, (0.2, 0.7, 0.2), (0.9, 0.9, 0.92)) if c is not color]
        assert max(key_part(zone, c) for c in others) < 0.02
    zone = Zone(shape="all", **key_around(gray))
    assert zone.hue_width == 0.5 and zone.luma_low < 0.5 < zone.luma_high


def test_picked_colors_add_up():
    red, orange, pink = (0.8, 0.2, 0.2), (0.8, 0.45, 0.2), (0.7, 0.25, 0.4)
    assert key_with(Zone(), red) == key_around(red)  # la première
    zone = Zone(**key_with(Zone(**key_around(orange)), pink))
    assert min(key_part(zone, c) for c in (red, orange, pink)) > 0.98  # le rouge est entre les deux
    assert zone.hue_width < 0.15 and key_part(zone, (0.2, 0.5, 0.8)) == 0
    assert key_with(zone, red) == {name: getattr(zone, name) for name in key_around(red)}
    with pytest.raises(ProjectError, match="gris"):
        key_with(zone, (0.5, 0.5, 0.5))
    rng = random.Random(6)
    for _ in range(200):
        zone, taken = Zone(), []
        for _ in range(4):
            color = colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.3, 1), rng.uniform(0.3, 1))
            zone, taken = Zone(**key_with(zone, color)), [*taken, color]
            assert min(key_part(zone, c) for c in taken) > 0.98
        assert all(low <= getattr(zone, n) <= high for n, (low, high) in ZONE_LIMITS.items())


def test_zones_work_one_after_the_other(compositor):  # noqa: F811
    """Chacune part du résultat de la précédente, mais choisit ses couleurs dans l'original."""
    image = (texture(64, 36) * 0.5 + 60).astype(np.uint8)  # rien ne sature entre deux zones
    look = Look(contrast=0.3, saturation=0.4)
    first = Zone(id=1, shape="all", temperature=0.5, lift=0.2)
    second = Zone(id=5, shape="all", gain=-0.3, curve=((0, 0.1), (1, 0.9)), saturation=1.5)
    found = graded(compositor, image, replace(look, zones=(first, second)))
    step = image
    for part in (look, first, second):
        step = expected(step, part) * 255
    assert np.abs(found - step / 255).max() < 3 / 255
    # Le rouge devenu gris reste choisi par sa couleur d'origine.
    red = np.full((6, 6, 3), (200, 40, 40), np.uint8)
    zone = Zone(shape="all", exposure=-1, **key_around((200 / 255, 40 / 255, 40 / 255)))
    plain = graded(compositor, red, Look(saturation=0))[3, 3]
    darker = graded(compositor, red, Look(saturation=0, zones=(zone,)))[3, 3]
    assert np.allclose((darker / plain) ** 2.4, 0.5, atol=0.01)


def test_a_zone_that_does_nothing_costs_nothing(compositor):  # noqa: F811
    image = texture(64, 36)
    look = Look(exposure=0.3)
    zones = Zone(id=1), Zone(id=2, exposure=1, amount=0.0)
    assert not any(z.acts for z in zones) and Zone(exposure=1).acts
    before = graded(compositor, image, look)
    assert np.array_equal(before, graded(compositor, image, replace(look, zones=zones)))
    assert all(slot.spare is None for slot in compositor._used.values())


def corner(image):
    """Quart de l'image le plus clair : (droite, bas)."""
    height, width = image.shape[:2]
    means = {
        (right, low): image[low * height // 2 :, right * width // 2 :][
            : height // 2, : width // 2
        ].mean()
        for right in (0, 1)
        for low in (0, 1)
    }
    return max(means, key=means.get)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_a_zone_follows_its_picture(compositor, rotation):  # noqa: F811
    """Placée en haut à gauche de l'image vue à l'endroit, quelle que soit la rotation du fichier.
    Elle suit l'image retournée, déplacée ou agrandie."""
    size = (80, 60) if rotation % 180 == 0 else (60, 80)
    plane = np.full((size[1], size[0], 4), (90, 90, 90, 255), np.uint8)
    picture = Picture((plane,), rotation=rotation)
    media = Media(3, "/a", "a", Fraction(9), True, False)
    zone = Zone(x=-0.25, y=-0.25, width=0.4, height=0.4, exposure=2)

    def shown(**values):
        clip = Clip(4, 3, 1, 0, 90, look=Look(zones=(zone,), **values))
        project = Project(width=80, height=60, media=(media,), clips=(clip,), next_id=5)
        target = compositor.draw(scene_at(project, [(4, picture)], 0), (80, 60))
        return np.frombuffer(target.read(components=1, alignment=1), np.uint8).reshape(60, 80)

    assert corner(shown()) == (0, 0)
    assert corner(shown(flip_h=True)) == (1, 0) and corner(shown(flip_v=True)) == (0, 1)
    moved = shown(x=0.5, y=0.5)
    assert corner(moved) == (1, 1)
    bright = np.argwhere(shown(scale=2.0, x=0.5, y=0.5) > 150).mean(axis=0)
    assert bright == pytest.approx((30, 40), abs=1.5)  # au milieu, deux fois plus grande


def test_the_extent_of_a_zone_can_be_shown(compositor):  # noqa: F811
    image = np.full((60, 80, 3), (200, 60, 60), np.uint8)
    media = Media(3, "/a", "a", Fraction(9), True, False)
    after = Zone(id=2, shape="all", exposure=-3)
    clip = Clip(4, 3, 1, 0, 90, look=Look(zones=(Zone(id=1, soft=0.2, amount=0.3), after)))
    project = Project(width=80, height=60, media=(media,), clips=(clip,), next_id=5)
    picture = Picture((np.dstack([image, np.full((60, 80), 255, np.uint8)]),))
    target = compositor.render(project, [(4, picture)], 0, {4: 1})
    data = np.frombuffer(target.read(components=3, alignment=1), np.uint8).reshape(60, 80, 3)
    assert np.abs(data[30, 40].astype(int) - image[0, 0]).max() <= 1  # intact dedans
    assert data[2, 2].max() == data[2, 2].min() < 70  # gris et sombre dehors
    target = compositor.render(project, [(4, picture)], 0)
    assert target.read(components=3, viewport=(2, 2, 1, 1))[0] < 90  # rien n'en reste ensuite


def test_a_zone_holds_every_grading_setting():
    names = {name for name in Grade.__dataclass_fields__}
    assert names <= set(Zone.__dataclass_fields__)


def test_a_zone_blurs_only_what_it_takes(compositor):  # noqa: F811
    image = np.zeros((180, 320, 3), np.uint8)
    image[:, ::8] = image[:, 1::8] = image[:, 2::8] = image[:, 3::8] = 200  # rayures
    zone = Zone(shape="rectangle", width=0.5, height=1, soft=0, blur=0.5)
    seen = graded(compositor, image, Look(zones=(zone,)))
    plain = graded(compositor, image, Look())
    assert np.abs(seen[:, :78] - plain[:, :78]).max() < 0.004  # rien ne déborde
    inside = seen[60:120, 120:200]
    assert np.ptp(inside) < 0.02 < np.ptp(plain[60:120, 120:200])
    half = replace(zone, amount=0.5)
    mixed = graded(compositor, image, Look(zones=(half,)))[60:120, 120:200]
    assert np.ptp(inside) < np.ptp(mixed) < np.ptp(plain[60:120, 120:200])
    # Le flou passe avant l'étalonnage de la zone, et ne change pas une image unie.
    flat = np.full((180, 320, 3), 120, np.uint8)
    look = Look(zones=(replace(zone, exposure=0.5),))
    same = Look(zones=(replace(zone, exposure=0.5, blur=0),))
    assert np.abs(graded(compositor, flat, look) - graded(compositor, flat, same)).max() <= 1


def test_a_blurred_zone_keeps_transparent_edges_clean(compositor):  # noqa: F811
    """Le noir caché sous le transparent ne bave pas sur ce qui se voit."""
    image = np.zeros((180, 320, 4), np.uint8)
    image[:, 160:] = (200, 200, 200, 255)
    media = Media(3, "/a", "a", Fraction(9), True, False)
    clip = Clip(4, 3, 1, 0, 90, look=Look(zones=(Zone(shape="all", blur=1),)))
    project = Project(width=320, height=180, media=(media,), clips=(clip,), next_id=5)
    scene = scene_at(project, [(4, Picture((image,)))], 0)
    target = compositor.draw(scene, (320, 180), deep=True)
    data = np.frombuffer(target.read(components=3, alignment=1, dtype="nu2"), np.uint16)
    seen = data.reshape(180, 320, 3)[90, :, 0] / 65535
    assert seen[:156].max() < 0.01 and np.abs(seen[164:310] - 200 / 255).max() < 0.01
