"""Scènes 3D : couches réparties, emplacement vidéo, clip filmé, et calques qui se croisent."""

from fractions import Fraction

import numpy as np
import pytest
from PIL import Image
from test_effects import compositor, flats, shot  # noqa: F401

from simplecut.core.model import Look, ProjectError, from_dict, to_dict
from simplecut.core.storage import load, save
from simplecut.export.job import Settings, describe, run
from simplecut.media.timeline import TimelineVideo
from simplecut.render import order, space


@pytest.fixture
def scene(engine, tmp_path):
    """Une scène ouverte, avec quatre photos unies à y ranger. Donne son numéro et les photos."""
    ids = []
    for i, color in ((10, "blue"), (2, "lime"), (1, "red"), (3, "white")):
        path = tmp_path / f"décor {i}.png"
        Image.new("RGB", (320, 180), color).save(path)
        engine.run("add_media", path=str(path), name=path.name, duration=5, has_video=True,
                   has_audio=False, width=320, height=180, is_image=True)  # fmt: skip
        ids.append(engine.project.media[-1].id)
    engine.run("add_scene", seconds=2)
    number = engine.project.media[-1].id
    engine.run("open_sequence", sequence_id=number)
    return number, ids


def layers(engine):
    return [c for c in engine.project.clips if c.rig in ("", "slot")]


def test_layers_go_behind_each_other(engine, scene):
    _number, ids = scene
    engine.run("add_layers", media_ids=ids)
    engine.run("add_slot")
    found = layers(engine)
    assert [c.look.z for c in found] == [0, 0.5, 1, 1.5, 2] and found[-1].rig == "slot"
    assert all(c.look.space and c.look.near and c.length == 60 and c.start == 0 for c in found)
    assert len({c.track_id for c in found}) == 5
    engine.undo()
    assert len(layers(engine)) == 4


def test_layers_are_spread(engine, scene):
    _number, ids = scene
    engine.run("add_layers", media_ids=ids)
    clips = [c.id for c in layers(engine)]

    def names():
        ranked = sorted(layers(engine), key=lambda c: c.look.z)
        return [engine.project.source(c).name.split()[1].split(".")[0] for c in ranked]

    engine.run("spread_depth", clip_ids=clips, gap=2)
    assert names() == ["1", "2", "3", "10"]
    assert sorted(c.look.z for c in layers(engine)) == [0, 2, 4, 6]
    engine.run("spread_depth", clip_ids=clips, first=1, gap=2, chance=1, seed=3, order="random")
    places, shuffled = sorted(c.look.z for c in layers(engine)), names()
    assert places[0] == 1 and places != [1, 3, 5, 7] and shuffled != ["1", "2", "3", "10"]
    assert all(abs(z - w) <= 1 for z, w in zip(places, (1, 3, 5, 7), strict=True))
    engine.run("spread_depth", clip_ids=clips, gap=1, order="depth")
    assert names() == shuffled
    with pytest.raises(ProjectError, match="trop loin"):
        engine.run("spread_depth", clip_ids=clips, gap=60)


def test_a_clip_is_filmed_in_a_scene(engine, flats, scene, compositor, tmp_path):  # noqa: F811
    number, _ids = scene
    engine.run("open_sequence")
    clip = engine.project.clips[0]
    before = shot(compositor, engine.project, 5)
    with pytest.raises(ProjectError, match="pas d'emplacement"):
        engine.run("film", clip_ids=[clip.id], scene_id=number)
    engine.run("open_sequence", sequence_id=number)
    engine.run("add_slot")
    empty = shot(compositor, engine.project, 5)[90, 160]
    assert len(set(empty)) == 1 and 60 < empty[0] < 120  # gris tant que rien ne le remplit
    engine.run("open_sequence")
    engine.run("film", clip_ids=[clip.id], scene_id=number)
    filmed = next(c for c in engine.project.clips if c.fill)
    assert (filmed.start, filmed.length, filmed.media_id) == (clip.start, clip.length, number)
    assert np.abs(shot(compositor, engine.project, 5).astype(int) - before).max() <= 3
    # La scène dure 2 secondes : sa dernière image tient jusqu'au bout d'un clip plus long.
    inside = engine.project.inside(filmed)
    assert inside.duration >= filmed.length and all(c.rig != "slot" for c in inside.clips)
    assert from_dict(to_dict(engine.project)) == engine.project
    save(engine.project, tmp_path / "a.scut")
    assert load(tmp_path / "a.scut") == engine.project
    with pytest.raises(ProjectError, match="utilisé"):
        engine.run("remove_media", media_id=filmed.fill)
    engine.run("unfilm", clip_ids=[filmed.id])
    assert not any(c.fill for c in engine.project.clips)
    assert np.abs(shot(compositor, engine.project, 5).astype(int) - before).max() <= 3


def test_a_scene_cannot_contain_itself(engine, scene):
    number, ids = scene
    engine.run("add_slot")
    engine.run("open_sequence")
    engine.run("add_clip", media_id=ids[0], start=0, track_id=0, length=30)
    clip = engine.project.clips[-1].id
    engine.run("film", clip_ids=[clip], scene_id=number)
    inner = next(c.fill for c in engine.project.clips if c.fill)
    engine.run("open_sequence", sequence_id=inner)
    with pytest.raises(ProjectError, match="se contenir"):
        engine.run("add_clip", media_id=number, start=100, track_id=0)
        engine.run("open_sequence", sequence_id=number)
        engine.run("add_clip", media_id=inner, start=100, track_id=0)


def test_crossing_layers_go_through_each_other(engine, scene, compositor):  # noqa: F811
    """Deux écrans en croix : chacun passe devant l'autre d'un côté."""
    _number, (blue, _lime, red, _white) = scene
    engine.run("add_layers", media_ids=[blue, red])
    one, two = layers(engine)
    engine.run("set_look", clip_ids=[one.id, two.id], z=0.5)
    engine.run("set_look", clip_ids=[one.id], turn_y=40)
    engine.run("set_look", clip_ids=[two.id], turn_y=-40)
    picture = shot(compositor, engine.project, 0)
    # Pivot positif : le côté droit s'éloigne. Le bleu est donc devant à gauche.
    assert picture[90, 120, 2] > 200 > picture[90, 120, 0] + 150
    assert picture[90, 200, 0] > 200 > picture[90, 200, 2] + 150
    middle = picture[90, 110:210].astype(int)
    assert (middle.max(axis=1) > 180).all()  # pas de fente noire le long de la coupe
    # À demi transparents, chaque pixel reçoit les deux calques une fois, coupe comprise.
    engine.run("set_look", clip_ids=[one.id, two.id], opacity=0.5)
    row = shot(compositor, engine.project, 0)[90, 130:190].astype(int)
    assert (np.abs(np.diff(row, axis=0)).max(axis=1) > 12).sum() <= 2


def test_a_layer_fades_near_the_camera(engine, scene, compositor):  # noqa: F811
    _number, (_blue, _lime, red, white) = scene
    engine.run("add_layers", media_ids=[red, white])
    camera = next(c for c in engine.project.clips if c.rig == "camera").id
    assert shot(compositor, engine.project, 0)[90, 160].tolist() == pytest.approx(
        [255, 0, 0], abs=3
    )
    reach = space.distance(Look().lens)
    engine.run("set_look", clip_ids=[camera], z=reach - 0.15)  # à 0,15 de la couche rouge
    red_part = shot(compositor, engine.project, 0)[90, 160]
    assert red_part[1] > 100  # le blanc se voit au travers
    engine.run("set_look", clip_ids=[layers(engine)[0].id], near=0)
    assert shot(compositor, engine.project, 0)[90, 160, 1] < 5


def test_the_order_holds_from_every_side():
    """Vingt couches de travers : aucun morceau n'est derrière un autre dessiné après lui."""
    size, dice = (1920, 1080), np.random.default_rng(1)
    looks = [
        Look(x=x, z=z, turn_x=a, turn_y=b, space=True, scale=0.6)
        for x, z, a, b in dice.uniform((-0.4, 0, -60, -60), (0.4, 2, 60, 60), (20, 4))
    ]
    for camera in (None, Look(turn_y=120, z=1), Look(turn_x=-70, x=0.2)):
        pieces = [
            order.piece(i, space.from_eye(look, size, camera), (500, 280), False)
            for i, look in enumerate(looks)
        ]
        found = order.ordered(pieces, size[1])
        assert len(found) > len(pieces)
        planes = [(p.normal, p.normal @ p.center) for p in found]
        for _ in range(400):
            way = np.array([*dice.uniform(-0.8, 0.8, 2), 1.0])
            depths = []
            for p, (normal, away) in zip(found, planes, strict=True):
                at = away / (normal @ way) if abs(normal @ way) > 1e-9 else -1
                if at <= 0:
                    continue
                x, y = np.linalg.lstsq(p.frame[:, :2], at * way - p.center, rcond=None)[0]
                local = (x + 1) / 2, (y + 1) / 2
                inside = all(0 <= v <= 1 for v in local)
                if inside and all(a * local[0] + b * local[1] + c >= 1 for a, b, c in p.cuts):
                    depths.append(at)
            assert depths == sorted(depths, reverse=True)


def test_big_photos_are_reduced_in_a_scene(engine, scene, tmp_path):
    path = tmp_path / "grand.png"
    Image.new("RGBA", (3000, 1500), (0, 255, 0, 128)).save(path)
    engine.run("add_media", path=str(path), name="g", duration=5, has_video=True, has_audio=False,
               width=3000, height=1500, is_image=True)  # fmt: skip
    engine.run("add_layers", media_ids=[engine.project.media[-1].id])
    video = TimelineVideo()
    [(_clip, picture)] = video.layers(engine.project, 0)
    side = max(engine.project.width, engine.project.height)
    assert side <= max(picture.size) <= 1.3 * side
    video.close()


def test_a_filmed_clip_is_exported(opengl, engine, flats, scene, tmp_path):  # noqa: F811
    number, ids = scene
    engine.run("add_slot")
    engine.run("add_layers", media_ids=[ids[2]])
    engine.run("set_look", clip_ids=[layers(engine)[-1].id], x=0.6, z=0)
    engine.run("open_sequence")
    clip = engine.project.clips[0]
    engine.run("film", clip_ids=[clip.id], scene_id=number)
    path = str(tmp_path / "film.mp4")
    task = describe(engine.project, path, Settings(short_side=180, hardware=False))
    run(task, lambda *_message: None)
    from simplecut.media.source import VideoReader

    reader = VideoReader(path)
    assert reader.picture_at(Fraction(1, 5)) is not None
    reader.close()
