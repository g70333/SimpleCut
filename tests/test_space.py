"""Clips dans l'espace : perspective, caméra et lumières."""

import numpy as np
import pytest
from PIL import Image
from test_effects import compositor, flats, shot  # noqa: F401

from simplecut.core.model import Look, ProjectError, from_dict, to_dict
from simplecut.export.job import Settings, describe, run
from simplecut.render import space

SIZE = 1920, 1080


def seen(look, x, y, camera=None):
    """Où se voit un point du clip."""
    x, y, w = space.plane(look, SIZE, camera) @ (x, y, 1)
    return x / w, y / w


def test_a_flat_clip_stays_where_it_was():
    assert seen(Look(), 400, -300) == pytest.approx((1360, 240))
    assert seen(Look(x=0.1, rotation=90), 100, 0) == pytest.approx((1152, 640))
    assert Look().flat and not Look(turn_x=1).flat and not Look(space=True).flat


def test_turns_and_depth_follow_perspective():
    pivot = Look(turn_y=40)
    near, far = seen(pivot, -500, -300), seen(pivot, 500, -300)
    assert 540 - near[1] > 300 > 540 - far[1] and 960 - near[0] > far[0] - 960
    tipped = Look(turn_x=40)
    assert seen(tipped, 300, -300)[0] < 1260 < seen(tipped, 300, 300)[0]
    assert seen(Look(z=1), 500, 0)[0] < 1460 < seen(Look(z=-0.5), 500, 0)[0]


def test_the_camera_only_moves_what_is_in_space():
    camera = Look(x=0.1, z=0.3, turn_y=20, lens=60)
    assert seen(Look(x=0.2), 50, 50, camera) == seen(Look(x=0.2), 50, 50)
    inside = Look(x=0.2, space=True)
    assert seen(inside, 50, 50, camera) != pytest.approx(seen(inside, 50, 50))
    # Caméra et clip bougés pareil : rien ne change à l'image.
    place = {"x": 0.3, "y": -0.2, "z": 0.8, "turn_x": 15.0, "turn_y": 30.0, "rotation": 10.0}
    assert seen(Look(**place, space=True), 200, 90, Look(**place)) == pytest.approx((1160, 630))
    assert space.eye(SIZE, None)[2] == pytest.approx(-1080 * space.distance(40))


@pytest.fixture
def wall(engine, flats):  # noqa: F811
    """Un plan rouge dans l'espace."""
    return engine.project.clips[0].id


def add(engine, kind, seen=(), **values):
    engine.run("add_rig", kind=kind, start=0, length=80, seen=list(seen), **values)
    return max(c.id for c in engine.project.clips if c.rig == kind)


def test_rigs_are_added_saved_and_checked(engine, wall):
    camera, light = add(engine, "camera", [wall], z=0.2), add(engine, "light")
    second = engine.project.get_clip(light)
    assert engine.project.get_clip(wall).look.space
    assert engine.project.get_clip(camera).track_id != second.track_id
    found, lights = engine.project.rigs_at(5)
    assert found.id == camera and [c.id for c in lights] == [light]
    assert engine.project.source(found).name == "Caméra"
    assert from_dict(to_dict(engine.project)) == engine.project
    engine.run("add_rig", kind="light", start=100, length=5, seen=[])
    assert engine.project.clips[-1].track_id == second.track_id  # la même piste, si elle est libre
    assert not engine.project.rigs_at(90)[1]
    for wrong in ({"kind": "drone"}, {"kind": "light", "light_color": "rouge"}):
        with pytest.raises(ProjectError):
            engine.run("add_rig", start=0, length=5, seen=[], **wrong)


def test_a_turned_clip_shrinks_on_its_far_side(compositor, engine, wall):  # noqa: F811
    assert shot(compositor, engine.project, 5)[..., 0].min() > 250
    engine.run("set_look", clip_ids=[wall], turn_y=50)
    red = shot(compositor, engine.project, 5)[..., 0] > 120
    columns = red.sum(axis=0)
    filled = np.flatnonzero(columns)
    left, right = columns[filled[0] + 3], columns[filled[-1] - 3]
    assert left > 1.3 * right and filled[-1] < red.shape[1] - 10


def test_the_camera_moves_back(compositor, engine, wall):  # noqa: F811
    camera = add(engine, "camera", [wall], z=-1.0)
    away = (shot(compositor, engine.project, 5)[..., 0] > 120).mean()
    assert 0.2 < away < 0.5
    engine.run("set_look", clip_ids=[wall], space=False)
    assert (shot(compositor, engine.project, 5)[..., 0] > 120).all()
    engine.run("set_look", clip_ids=[wall], space=True)
    engine.run("toggle_key", clip_ids=[camera], name="z", frame=0)
    engine.run("set_look", clip_ids=[camera], frame=20, z=0.0)
    parts = [(shot(compositor, engine.project, f)[..., 0] > 120).mean() for f in (0, 10, 20)]
    assert parts == sorted(parts) and parts[-1] == 1


def test_near_clips_hide_far_ones(compositor, engine, wall):  # noqa: F811
    blue = engine.project.media[-1].id
    engine.run("add_clip", media_id=blue, start=0, length=40, track_id=0)
    top = engine.project.clips[-1].id
    top = next(c.id for c in engine.project.clips if c.media_id == blue and c.start == 0)
    engine.run("set_look", clip_ids=[wall, top], space=True)
    assert shot(compositor, engine.project, 5)[90, 160, 2] > 200
    engine.run("set_look", clip_ids=[top], z=1.0)
    middle = shot(compositor, engine.project, 5)
    assert middle[middle.shape[0] // 2, middle.shape[1] // 2, 0] > 200


def test_a_light_falls_off_and_colors(compositor, engine, wall):  # noqa: F811
    light = add(engine, "light", [wall], x=-0.4, y=0.0, z=-0.4, light_reach=0.5, light_fill=0.0)
    picture = shot(compositor, engine.project, 5)[..., 0]
    middle = picture[picture.shape[0] // 2]
    assert middle[len(middle) // 10] > 150 and middle[-1] < 60
    engine.run("set_look", clip_ids=[light], light_color="#0000ff")
    assert shot(compositor, engine.project, 5)[..., 0].max() < 5  # du rouge sous du bleu
    engine.run("set_look", clip_ids=[wall], space=False)
    assert shot(compositor, engine.project, 5)[..., 0].min() > 250


def test_the_back_of_a_clip_is_lit_from_behind(compositor, engine, wall):  # noqa: F811
    add(engine, "light", [wall], x=0.0, y=0.0, z=0.8, light_fill=0.0, light_power=4.0)
    assert shot(compositor, engine.project, 5)[..., 0].max() < 5
    add(engine, "camera", turn_y=180)
    assert shot(compositor, engine.project, 5)[..., 0].max() > 150


def test_export_matches_the_preview(compositor, engine, wall, tmp_path):  # noqa: F811
    add(engine, "camera", [wall], z=-0.3, turn_y=30, turn_x=-10)
    add(engine, "light", [wall], x=0.2, light_color="#ffc080")
    look = shot(compositor, engine.project, 5)
    run(describe(engine.project, str(tmp_path / "scene.png"), Settings("png")))
    made = np.asarray(Image.open(sorted((tmp_path / "scene").iterdir())[5]).convert("RGB"))
    assert abs(made.astype(int) - look).max() < 3 and look.std() > 20
