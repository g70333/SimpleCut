"""Effets visuels : ce que la carte graphique en fait, et leurs images clés."""

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from conftest import texture
from test_color import compositor  # noqa: F401

from simplecut.core.commands import Engine
from simplecut.core.effects import EFFECTS
from simplecut.core.model import (
    VIDEO,
    Clip,
    Look,
    Media,
    Project,
    ProjectError,
    Track,
)
from simplecut.media.source import Picture
from simplecut.media.timeline import Nested
from simplecut.render.compositor import scene_at
from simplecut.script.api import Project as ScriptProject
from simplecut.script.api import Session

WIDTH, HEIGHT = 320, 180


def opaque(image):
    return np.dstack([image, np.full(image.shape[:2], 255, np.uint8)])


def label():
    """Un pavé blanc sur du transparent, comme un titre."""
    image = np.zeros((HEIGHT, WIDTH, 4), np.uint8)
    image[70:110, 120:200] = 255
    return image


def scene(*layers, frame=10):
    """Des images et leurs réglages, de bas en haut."""
    media = tuple(Media(20 + i, f"/{i}", "", Fraction(9), True, False) for i in range(len(layers)))
    tracks = tuple(Track(1 + i, VIDEO) for i in range(len(layers)))
    clips = tuple(Clip(40 + i, 20 + i, 1 + i, 0, 90, look=k) for i, (_, k) in enumerate(layers))
    project = Project(
        width=WIDTH, height=HEIGHT, media=media, tracks=tracks, clips=clips, next_id=90
    )
    return project, [(40 + i, Picture((image,))) for i, (image, _look) in enumerate(layers)], frame


def drawn(compositor, *layers, frame=10, size=(WIDTH, HEIGHT), **more):  # noqa: F811
    target = compositor.draw(scene_at(*scene(*layers, frame=frame)), size, deep=True, **more)
    data = np.frombuffer(target.read(components=3, alignment=1, dtype="nu2"), np.uint16)
    return data.reshape(target.height, target.width, 3) / 65535


@pytest.fixture
def photo():
    return opaque(texture(WIDTH, HEIGHT))


@pytest.mark.parametrize("name", EFFECTS)
def test_each_effect_starts_from_the_plain_image(compositor, photo, name):  # noqa: F811
    if name == "outline":  # il lui faut des contours nets
        photo = np.where(photo > 127, 220, 40).astype(np.uint8)
        photo[..., 3] = 255
    plain = drawn(compositor, (photo, Look()))
    weak = drawn(compositor, (photo, Look(**{name: 1e-3})))
    strong = drawn(compositor, (photo, Look(**{name: 0.8})))
    assert np.abs(strong - plain).mean() > 0.01
    if name == "pixelate":  # au moins un pavé de quelques pixels
        return
    assert np.abs(weak - plain).mean() < 0.01


def test_a_flat_image_stays_flat(compositor):  # noqa: F811
    flat = opaque(np.full((HEIGHT, WIDTH, 3), 120, np.uint8))
    names = ("blur", "sharpen", "pixelate", "fringe", "glitch", "shake", "aberration", "bulge")
    names += ("bokeh", "tilt", "motion", "zoom_blur", "outline")
    seen = drawn(compositor, (flat, Look(**dict.fromkeys(names, 0.7))))
    assert np.abs(seen - 120 / 255).max() < 0.004  # bords du cadre compris


def test_lens_effects_grow_towards_the_edges(compositor, photo):  # noqa: F811
    plain = drawn(compositor, (photo, Look()))
    for name in ("aberration", "vignette", "zoom_blur", "tilt"):
        gap = np.abs(drawn(compositor, (photo, Look(**{name: 0.8}))) - plain)
        assert gap[80:100, 150:170].mean() < 0.3 * gap[2:22, 2:22].mean(), name


def test_a_bulged_image_stays_in_place(compositor):  # noqa: F811
    """Centre fixe, coins gardés s'il est bombé, et aucune zone vide dans les deux sens."""
    rows, columns = np.mgrid[:HEIGHT, :WIDTH]
    ramp = np.dstack([columns / WIDTH, rows / HEIGHT, np.ones_like(rows)])
    picture = opaque((ramp * 255).round().astype(np.uint8))
    for bulge in (1.0, -1.0):
        seen = drawn(compositor, (picture, Look(bulge=bulge)))
        assert seen[90, 160, :2] == pytest.approx((0.5, 0.5), abs=0.01)
        assert seen[..., 2].min() > 0.99
        across = np.diff(seen[90, :, 0])
        assert across.min() > -0.005  # rien ne se replie
        middle, side = across[150:170].mean(), across[5:25].mean()
        assert middle < side if bulge > 0 else middle > side
    assert drawn(compositor, (picture, Look(bulge=1.0)))[0, 0, :2].max() < 0.02


def test_motion_blur_has_a_direction(compositor):  # noqa: F811
    def stripes(axis):
        image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        image[(np.indices((HEIGHT, WIDTH))[axis] // 6) % 2 == 0] = 220
        return opaque(image)

    def contrast(axis, angle):
        look = Look(motion=0.5, motion_angle=angle)
        return drawn(compositor, (stripes(axis), look))[60:120, 100:220].std()

    assert contrast(0, 0) > 5 * contrast(1, 0)  # à l'horizontale, les lignes restent
    assert contrast(1, 90) > 5 * contrast(0, 90)


def test_lights_spread_each_in_their_own_way(compositor):  # noqa: F811
    lamp = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    lamp[40:46, 60:66] = 255
    lamp = opaque(lamp)
    flare = drawn(compositor, (lamp, Look(flare=1)))
    assert flare[43, 100, 2] > flare[43, 100, 0] > 0 and flare[70, 63].max() < 0.02
    red = drawn(compositor, (lamp, Look(halation=1)))
    assert red[43, 69, 0] > 2 * red[43, 69, 2]
    rays = drawn(compositor, (lamp, Look(rays=1)))  # loin du centre, donc en haut à gauche
    assert rays[36, 51].max() > 0.05 > rays[52, 75].max()


def test_the_glow_of_a_title_lights_what_is_around(compositor):  # noqa: F811
    dark = opaque(np.full((HEIGHT, WIDTH, 3), 40, np.uint8))
    plain = drawn(compositor, (dark, Look()), (label(), Look()))
    lit = drawn(compositor, (dark, Look()), (label(), Look(glow=0.8)))
    assert lit[64, 160, 0] > plain[64, 160, 0] + 0.1  # juste au-dessus du texte
    assert np.abs(lit[5] - plain[5]).max() < 0.02  # loin de lui, rien
    assert lit[90, 160, 0] == pytest.approx(1, abs=0.01)


def test_nothing_is_left_of_the_previous_image(compositor, photo):  # noqa: F811
    """Un flou travaille sur des réductions de l'image : jamais sur celles d'avant."""
    dark = opaque(np.full((HEIGHT, WIDTH, 3), 40, np.uint8))
    layers = (dark, Look()), (label(), Look(glow=0.8))
    alone = drawn(compositor, *layers)
    for look in (Look(blur=0.9), Look(pixelate=0.9), Look(blur=0.5, glow=1, sharpen=1),
                 Look(**{name: 0.7 for name in EFFECTS})):  # fmt: skip
        drawn(compositor, (photo, look))
        assert np.array_equal(drawn(compositor, *layers), alone)


def test_opacity_counts_once(compositor, photo):  # noqa: F811
    clear = Look(opacity=0.5)
    plain = drawn(compositor, (photo, clear))
    seen = drawn(compositor, (photo, replace(clear, sharpen=1e-6)))
    assert np.abs(seen - plain).max() < 0.004


def test_only_moving_effects_change_with_time(compositor, photo):  # noqa: F811
    for name in EFFECTS:
        look = Look(**{name: 0.7})
        first, later = (scene_at(*scene((photo, look), frame=f)) for f in (10, 40))
        moving = name in ("glitch", "grain", "shake")
        layers = [(s.layers[0].look, s.layers[0].clock) for s in (first, later)]
        assert (layers[0] != layers[1]) == moving
    look = Look(grain=0.7, glitch=0.5)
    again = [drawn(compositor, (photo, look), frame=10) for _ in range(2)]
    assert np.array_equal(*again)  # l'export refait ce que montre l'aperçu


def test_a_shaken_image_never_shows_its_edges(compositor):  # noqa: F811
    white = opaque(np.full((HEIGHT, WIDTH, 3), 255, np.uint8))
    for frame in range(0, 90, 3):
        assert drawn(compositor, (white, Look(shake=1)), frame=frame).min() > 0.98


def test_a_larger_export_looks_the_same(compositor, photo):  # noqa: F811
    look = Look(blur=0.4, glow=0.5, fringe=0.5)
    small = drawn(compositor, (photo, look))
    large = drawn(compositor, (photo, look), size=(3 * WIDTH, 3 * HEIGHT))
    reduced = large.reshape(HEIGHT, 3, WIDTH, 3, 3).mean(axis=(1, 3))
    assert np.abs(reduced - small).mean() < 0.01


def test_effects_reach_nested_sequences(compositor, photo):  # noqa: F811
    look = Look(glow=0.6, pixelate=0.4)
    inner, layers, frame = scene((photo, look))
    flat = drawn(compositor, (photo, look))
    outer, _layers, _frame = scene((photo, Look()))
    nested = [(40, Nested(inner, layers, frame))]
    target = compositor.draw(scene_at(outer, nested, 0), (WIDTH, HEIGHT), deep=True)
    data = np.frombuffer(target.read(components=3, alignment=1, dtype="nu2"), np.uint16)
    assert np.abs(data.reshape(flat.shape) / 65535 - flat).max() < 0.01


# --- Coups


@pytest.fixture
def clip(engine):
    engine.run("add_clip", media_id=engine.project.media[0].id)
    main = engine.project.main_track.id
    return next(c for c in engine.project.clips if c.track_id == main)


def shake(engine, clip, frame):
    return round(engine.project.get_clip(clip.id).look_at(frame).shake, 6)


def test_a_pulse_rises_at_once_and_fades(engine: Engine, clip):
    engine.run("pulse", clip_ids=[clip.id], frame=30, length=12, shake=0.8)
    values = [shake(engine, clip, f) for f in range(28, 45)]
    assert values[:3] == [0, 0, 0.8] and values[14:] == [0, 0, 0]
    assert values[2:15] == sorted(values[2:15], reverse=True)
    engine.run("pulse", clip_ids=[clip.id], frame=60, length=12, shake=0.5)
    assert [shake(engine, clip, f) for f in (30, 50, 59, 60, 72)] == [0.8, 0, 0, 0.5, 0]
    engine.run("pulse", clip_ids=[clip.id], frame=0, length=5, shake=2)  # borné
    assert shake(engine, clip, 0) == 1 and shake(engine, clip, 30) == 0.8
    engine.undo()
    engine.undo()
    engine.undo()
    assert not engine.project.get_clip(clip.id).animations


def test_a_pulse_adds_to_what_is_there(engine, clip):
    engine.run("set_look", clip_ids=[clip.id], shake=0.2)
    engine.run("pulse", clip_ids=[clip.id], frame=30, length=10, shake=0.5)
    assert [shake(engine, clip, f) for f in (0, 30, 40, 90)] == pytest.approx([0.2, 0.7, 0.2, 0.2])
    with pytest.raises(ProjectError):
        engine.run("pulse", clip_ids=[clip.id], frame=30, length=10, fade_in=1)
    with pytest.raises(ProjectError):
        engine.run("pulse", clip_ids=[clip.id], frame=30, length=0, shake=1)


def test_scripts_use_effects(engine, clip):
    plan = ScriptProject(Session(engine)).timeline.video[0].clips[0]
    plan.glow = 0.4
    plan.pulse(1, 0.5, shake=0.9, fringe=0.8)
    assert plan.glow == 0.4 and plan.keys("shake")[1.0] == 0.9 and plan.keys("fringe")
    with pytest.raises(ProjectError):
        plan.pulse(1, tremble=1)
