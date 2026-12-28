"""Marionnette : pose des points, image tordue, morceau détaché, images clés et fichier."""

import json
import math
from fractions import Fraction

import numpy as np
import pytest
from PIL import Image, ImageDraw
from test_effects import compositor, shot  # noqa: F401

from simplecut.core import motions, puppet
from simplecut.core.model import Clip, Media, Pin, Project, ProjectError, from_dict, to_dict
from simplecut.core.storage import load, save
from simplecut.export.job import Settings, create_context, describe, run
from simplecut.matting import pose
from simplecut.media.source import VideoReader
from simplecut.render.compositor import Compositor
from simplecut.render.puppet import Mesh, refilled

RED, BLUE = (255, 0, 0, 255), (0, 0, 255, 255)


def add_picture(engine, tmp_path, draw, size=(320, 180)):
    path, picture = tmp_path / "corps.png", Image.new("RGBA", size)
    draw(ImageDraw.Draw(picture))
    picture.save(path)
    engine.run("add_media", path=str(path), name="corps", duration=5, has_video=True,
               has_audio=False, width=size[0], height=size[1], is_image=True)  # fmt: skip
    engine.run("add_clip", media_id=engine.project.media[-1].id, length=60)
    return engine.project.clips[-1].id


@pytest.fixture
def arm(engine, tmp_path):
    """Un bras bleu tendu à droite d'un corps rouge, avec épaule, coude et main."""

    def draw(on):
        on.rectangle((80, 60, 140, 179), fill=RED)
        on.rectangle((140, 80, 280, 99), fill=BLUE)

    clip = add_picture(engine, tmp_path, draw)
    for x, y, parent in ((110, 170, 0), (110, 90, 1), (200, 90, 2), (270, 90, 3)):
        engine.run("add_pin", clip_id=clip, x=x / 320, y=y / 180, parent=parent)
    return clip


def look(engine, clip, frame=0):
    return engine.project.get_clip(clip).look_at(frame)


def test_bones_keep_their_length():
    pins = (Pin(1, home_x=0.2), Pin(2, 1, home_x=0.4), Pin(3, 2, home_x=0.6))
    bent = (pins[0], Pin(2, 1, home_x=0.4, turn=90), Pin(3, 2, home_x=0.6, turn=-90, stretch=2))
    now = puppet.pose(bent, 1.0)
    assert now[2] == pytest.approx((0.2, 0.7, 90))
    assert now[3] == pytest.approx((0.6, 0.7, 0))


def test_a_dragged_hand_bends_the_elbow():
    pins = (Pin(1, home_x=0.1), Pin(2, 1, home_x=0.4), Pin(3, 2, home_x=0.7, home_y=0.52))
    rest = puppet.pose(pins, 1.0)
    for goal in ((0.4, 0.8), (0.3, 0.2), (0.1, 0.9), (-0.2, 0.5)):
        values = puppet.moved(pins, 1.0, 3, goal)
        assert set(values) == {2, 3}
        moved = tuple(Pin(p.id, p.parent, "", p.home_x, p.home_y, **values.get(p.id, {}))
                      for p in pins)  # fmt: skip
        now = puppet.pose(moved, 1.0)
        assert now[3][:2] == pytest.approx(goal, abs=1e-3)
        assert math.dist(now[1][:2], now[2][:2]) == pytest.approx(0.3, abs=1e-6)
        assert math.dist(now[2][:2], now[3][:2]) == pytest.approx(
            math.dist(rest[2][:2], rest[3][:2]), abs=1e-6
        )
    # Trop loin : le bras se tend dans cette direction.
    values = puppet.moved(pins, 1.0, 3, (3, 0.5))
    assert abs(values[2]["turn"]) < 1 and set(values) == {2, 3}
    assert set(puppet.moved(pins, 1.0, 2, (0.1, 0.9))) == {2}
    assert puppet.moved(pins, 1.0, 1, (0.3, 0.6)) == {1: {"x": 0.2, "y": 0.1}}


def test_the_rest_pose_changes_nothing(engine, arm, compositor):  # noqa: F811
    bent = shot(compositor, engine.project, 0)
    engine.run("clear_puppet", clip_id=arm)
    assert np.abs(bent - shot(compositor, engine.project, 0)).max() <= 1


def test_the_arm_goes_down_and_the_body_stays(engine, arm, compositor):  # noqa: F811
    before = shot(compositor, engine.project, 0)
    engine.run("pose_puppet", clip_id=arm, values={3: {"turn": 90}})
    after = shot(compositor, engine.project, 0)
    # Le bras tourne autour de l'épaule, en (110, 90) : la main était à 160 pixels.
    assert after[90, 250].max() < 5 and before[90, 250, 2] > 250
    engine.run("pose_puppet", clip_id=arm, values={3: {"turn": 0}, 4: {"turn": 90}})
    after = shot(compositor, engine.project, 0)
    assert after[145, 200, 2] > 250  # l'avant-bras descend du coude
    assert after[90, 170, 2] > 250 and after[90, 250].max() < 5
    assert np.abs(after[100:, 82:135] - before[100:, 82:135]).max() < 40
    width = (after[140, :, 2] > 128).sum()
    assert 17 <= width <= 24  # il garde sa largeur


def test_only_the_near_part_is_twisted():
    cells = np.ones((40, 40), bool)
    pins = (Pin(1, home_x=0.2, home_y=0.5), Pin(2, home_x=0.8, home_y=0.5))
    mesh = Mesh(cells, 1.0, pins, list(pins))
    assert np.abs(mesh.bend(pins) - mesh.rest).max() < 1e-6
    places = mesh.bend((pins[0], Pin(2, home_x=0.8, home_y=0.5, x=0.1)))
    moved = np.linalg.norm(places - mesh.rest, axis=1)
    assert moved[np.argmin(np.hypot(*(mesh.rest - (0.8, 0.5)).T))] == pytest.approx(0.1, abs=0.01)
    assert moved[np.argmin(np.hypot(*(mesh.rest - (0.2, 0.5)).T))] < 0.01
    # Une île sans point reste où elle est.
    cells[:, 20:22] = False
    mesh = Mesh(cells, 1.0, pins[:1], [pins[0]])
    places = mesh.bend((Pin(1, home_x=0.2, home_y=0.5, y=0.3),))
    far = mesh.rest[:, 0] > 0.6
    assert np.abs((places - mesh.rest)[far]).max() < 1e-3


def test_poses_become_keys(engine, arm):
    run = engine.run
    run("pose_puppet", clip_id=arm, values={3: {"turn": 40}}, frame=0)
    run("pose_puppet", clip_id=arm, values={4: {"turn": 30}}, frame=20)
    assert look(engine, arm, 0).pins[3].turn == pytest.approx(
        0, abs=1e-6
    )  # la première pose n'a pas changé
    assert look(engine, arm, 20).pins[2].turn == 40 and look(engine, arm, 20).pins[3].turn == 30
    run("pose_puppet", clip_id=arm, values={3: {"turn": 0}}, frame=40)
    clip = engine.project.get_clip(arm)
    assert all([k.at for k in a.keys] == [0, 20, 40] for a in clip.animations)
    run("remove_pins", clip_id=arm, pins=[3])
    clip = engine.project.get_clip(arm)
    assert [a.name for a in clip.animations] == ["pin4.turn"] and clip.look.pins[2].parent == 2
    engine.undo()
    assert len(engine.project.get_clip(arm).animations) == 2
    with pytest.raises(ProjectError, match="s'anime pas"):
        run("pose_puppet", clip_id=arm, values={3: {"home_x": 0}}, frame=0)


def test_a_puppet_is_saved(engine, arm, tmp_path):
    engine.run("pose_puppet", clip_id=arm, values={3: {"turn": 40}}, frame=5)
    engine.run("add_piece", clip_id=arm, outline=[(0.5, 0.4), (0.9, 0.4), (0.9, 0.6)])
    assert from_dict(to_dict(engine.project)) == engine.project
    save(engine.project, tmp_path / "a.scut")
    assert load(tmp_path / "a.scut") == engine.project
    with pytest.raises(ProjectError, match="mal reliés"):
        loop = [{"id": 1, "parent": 2}, {"id": 2, "parent": 1}]
        engine.run("set_look", clip_ids=[arm], pins=loop)
    with pytest.raises(ProjectError, match="contour"):
        engine.run("add_piece", clip_id=arm, outline=[(0, 0), (1, 1)])


def test_a_skeleton_replaces_the_points(engine, arm):
    engine.run("add_skeleton", clip_id=arm, box=[0.25, 0, 0.75, 1])
    pins = engine.project.get_clip(arm).look.pins
    assert len(pins) == 16 and {p.name for p in pins} >= {"Tête", "Main gauche", "Pied droit"}
    assert all(0.25 <= p.home_x <= 0.75 for p in pins)
    engine.run("place_pins", clip_id=arm, places={4: (0.6, 0.1)})
    assert engine.project.get_clip(arm).look.pins[3].home_x == 0.6


def test_a_detached_arm_leaves_the_body_whole(engine, tmp_path, compositor):  # noqa: F811
    """Un bras bleu sur un corps rouge : il s'écarte, et le corps se rebouche en rouge."""

    def draw(on):
        on.rectangle((60, 20, 200, 179), fill=RED)
        on.rectangle((110, 60, 129, 150), fill=BLUE)

    clip = add_picture(engine, tmp_path, draw)
    for x, y, parent in ((80, 160, 0), (80, 40, 1), (120, 66, 2), (120, 145, 3)):
        engine.run("add_pin", clip_id=clip, x=x / 320, y=y / 180, parent=parent)
    before = shot(compositor, engine.project, 0)
    edge = [(107, 57), (132, 57), (132, 153), (107, 153)]
    engine.run("add_piece", clip_id=clip, outline=[(x / 320, y / 180) for x, y in edge])
    rest = shot(compositor, engine.project, 0)
    assert np.abs(rest - before).max() <= 6
    engine.run("pose_puppet", clip_id=clip, values={4: {"turn": -90}})
    after = shot(compositor, engine.project, 0)
    assert after[66, 180, 2] > 240 and after[66, 180, 0] < 15  # le bras passe devant
    assert after[120, 120, 0] > 240 and after[120, 120, 2] < 15  # dessous, du rouge
    assert np.abs(after[110:, 62:198] - (255, 0, 0)).max() < 25  # le corps ne s'est pas tordu


def test_holes_take_the_colours_around():
    picture = np.zeros((32, 48, 4), "f4")
    picture[:] = (0.2, 0.4, 0.6, 1)
    hidden = np.zeros((32, 48), "f4")
    hidden[8:24, 10:30] = 1
    picture[hidden > 0] = (1, 0, 0, 1)
    assert np.abs(refilled(picture, hidden) - (0.2, 0.4, 0.6, 1)).max() < 1e-3


def test_a_puppet_follows_flips_and_nesting(engine, arm, compositor):  # noqa: F811
    engine.run("pose_puppet", clip_id=arm, values={4: {"turn": 90}})
    straight = shot(compositor, engine.project, 0)
    engine.run("set_look", clip_ids=[arm], flip_h=True)
    flipped = shot(compositor, engine.project, 0)
    assert (np.abs(flipped[:, ::-1] - straight).max(axis=2) > 40).mean() < 0.005  # aux bords
    engine.run("set_look", clip_ids=[arm], flip_h=False)
    engine.run("nest", clip_ids=[arm])
    assert np.abs(shot(compositor, engine.project, 0) - straight).max() <= 3


def test_the_export_shows_the_same_movement(opengl, engine, arm, tmp_path):
    engine.run("pose_puppet", clip_id=arm, values={4: {"turn": 0}}, frame=0)
    engine.run("pose_puppet", clip_id=arm, values={4: {"turn": 90}}, frame=30)
    output = tmp_path / "film.mkv"
    run(describe(engine.project, str(output), Settings("mkv-ffv1", hardware=False)))
    exported, context = VideoReader(str(output)), create_context()
    drawing = Compositor(context)
    media = Media(3, "/a", "a", Fraction(9), True, False)
    film = Project(width=320, height=180, media=(media,), clips=(Clip(4, 3, 1, 0, 9),), next_id=5)
    for frame in (0, 15, 30):
        wanted = shot(drawing, engine.project, frame)
        target = drawing.render(film, [(4, exported.picture_at(Fraction(frame, 30)))], 0)
        seen = np.frombuffer(target.read(components=3, alignment=1), np.uint8)
        assert np.abs(seen.reshape(180, 320, 3).astype(int) - wanted).mean() < 3, frame
    context.release()


def body(offset=0.0):
    """Les 33 points d'un modèle, pour un corps debout vu de face, dans une image de côté 1."""
    points = np.full((33, 3), 1.0)
    places = {0: (0.5, 0.1), 7: (0.55, 0.1), 8: (0.45, 0.1), 11: (0.6, 0.25), 12: (0.4, 0.25),
              13: (0.7, 0.4), 14: (0.3, 0.4), 23: (0.56, 0.55), 24: (0.44, 0.55), 25: (0.56, 0.75),
              26: (0.44, 0.75), 27: (0.56, 0.95), 28: (0.44, 0.95), 31: (0.56, 0.95),
              32: (0.44, 0.95)}  # fmt: skip
    places |= {i: (0.8 if i % 2 else 0.2, 0.55) for i in range(15, 23)}
    for index, place in places.items():
        points[index, :2] = place[0], place[1] + offset
    return points


def test_model_points_become_joints():
    found = pose.joints(body())
    assert set(found) == set(puppet.NAMES)
    assert found["Main gauche"] == pytest.approx((0.2, 0.55))
    assert found["Bassin"] == pytest.approx((0.5, 0.55)) and found["Tête"][1] < found["Cou"][1]
    swapped = body()
    swapped[:, 0] = 1 - swapped[:, 0]  # vu de dos
    assert pose.joints(swapped)["Main gauche"] == pytest.approx((0.2, 0.55))
    bust = pose.joints(body(0.5))
    assert "Coude gauche" in bust and not {"Main gauche", "Genou droit", "Pied droit"} & set(bust)
    assert bust["Bassin"][1] == 1.0


def test_a_joint_search_reads_around_the_figure():
    picture = np.zeros((400, 200, 4), np.uint8)
    picture[100:300, 50:150] = 255
    seen = []

    def read(square):
        light = np.argwhere(square.mean(axis=2) > 200)
        (top, left), (bottom, right) = light.min(axis=0), light.max(axis=0) + 1
        seen.append((left, top, right, bottom))
        points = body()
        points[:, :2] = points[:, :2] * (right - left, bottom - top) + (left, top)
        return points, 0.9 if bottom - top > 100 else 0.1

    found = pose.find(picture, read)
    assert found["Bassin"] == pytest.approx((0.5, 0.25 + 0.55 / 2), abs=0.02)
    assert found["Épaule gauche"][0] == pytest.approx(0.25 + 0.4 / 2, abs=0.02)
    with pytest.raises(ProjectError, match="Aucun corps"):
        pose.find(picture, lambda square: (body(), 0.1))


def test_missing_joints_link_to_the_ones_before(engine, arm):
    joints = {"Bassin": (0.5, 0.9), "Cou": (0.5, 0.4), "Main gauche": (0.2, 0.6)}
    engine.run("add_skeleton", clip_id=arm, joints=joints)
    pins = engine.project.get_clip(arm).look.pins
    assert [(p.name, p.parent) for p in pins] == [("Bassin", 0), ("Cou", 1), ("Main gauche", 1)]
    with pytest.raises(ProjectError, match="inconnue"):
        engine.run("add_skeleton", clip_id=arm, joints={"Aile": (0, 0)})


def direction(engine, clip, name, frame):
    """Vers où pointe un os à cet instant."""
    pins = look(engine, clip, frame).pins
    pin = next(p for p in pins if p.name == name)
    now = puppet.pose(pins, 16 / 9)
    (x, y, _a), (to_x, to_y, _b) = now[pin.parent], now[pin.id]
    return math.degrees(math.atan2(to_y - y, to_x - x))


def test_a_motion_goes_to_a_figure_that_stands_differently(engine, arm):
    run = engine.run
    run("add_skeleton", clip_id=arm, box=[0.2, 0, 0.8, 1])
    elbow = next(p.id for p in look(engine, arm).pins if p.name == "Coude gauche")
    run("pose_puppet", clip_id=arm, values={elbow: {"turn": 0}}, frame=10)
    run("pose_puppet", clip_id=arm, values={elbow: {"turn": 80}}, frame=20)
    motion = json.loads(json.dumps(motions.record(engine.project.get_clip(arm), 16 / 9, 30)))
    assert motion["length"] == pytest.approx(1 / 3)
    run("add_clip", media_id=engine.project.media[-1].id, start=60, length=60)
    other = max(c.id for c in engine.project.clips)
    joints = {"Bassin": (0.5, 0.6), "Torse": (0.5, 0.3), "Épaule gauche": (0.4, 0.2),
              "Coude gauche": (0.2, 0.2), "Main gauche": (0.05, 0.2)}  # fmt: skip
    run("add_skeleton", clip_id=other, joints=joints)
    run("add_motion", clip_id=other, motion=motion, frame=70)
    for ours, theirs in ((10, 70), (15, 75), (20, 80)):
        gap = direction(engine, arm, "Coude gauche", ours)
        gap -= direction(engine, other, "Coude gauche", theirs)
        assert (gap + 180) % 360 - 180 == pytest.approx(0, abs=0.01)
    run("add_motion", clip_id=other, motion=motion, frame=70, repeat=True)
    keys = engine.project.get_clip(other).animations[0].keys
    assert keys[0].at == 10 and keys[-1].at >= 60
    for broken in ({}, {"length": "x", "size": 1, "bones": {}}, motion | {"bones": 3}):
        with pytest.raises(ProjectError, match="illisible"):
            run("add_motion", clip_id=other, motion=broken)
    run("name_pin", clip_id=other, pin=1, name="Torse")
    assert [p.name for p in look(engine, other).pins][:2] == ["Torse", ""]
    run("clear_puppet", clip_id=other)
    with pytest.raises(ProjectError):
        run("add_motion", clip_id=other, motion=motion)


@pytest.mark.parametrize("name", motions.BUILT)
def test_ready_made_motions_loop(engine, arm, name):
    engine.run("add_skeleton", clip_id=arm, box=[0.2, 0, 0.8, 1])
    motion = motions.BUILT[name]
    assert {bone for bone in motion["bones"]} <= set(puppet.NAMES)
    engine.run("add_motion", clip_id=arm, motion=motion, frame=0, repeat=True)
    for animation in engine.project.get_clip(arm).animations:
        end = animation.value_at(round(motion["length"] * 30))
        assert end == pytest.approx(animation.value_at(0))
