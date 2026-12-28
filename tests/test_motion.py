"""Suivi : un objet dont le mouvement exact est connu, retrouvé puis donné à un titre."""

import json
import math
from fractions import Fraction

import av
import numpy as np
import pytest
from conftest import add_h264, texture
from PIL import Image

from simplecut.core.commands import Engine
from simplecut.core.model import ProjectError, to_dict
from simplecut.media.source import probe
from simplecut.motion import follow
from simplecut.motion.follow import Request, around, attached, framed, simplified, span, trace
from simplecut.script.api import Project as ScriptProject
from simplecut.script.api import Session

WIDTH, HEIGHT, COUNT, SIDE = 480, 270, 60, 60


def truth(i):
    """Centre en pixels, taille et angle de l'objet sur l'image `i`."""
    return 130 + 3.5 * i, 135 + 45 * math.sin(i / 9), 1 + i / 100, 0.6 * math.sin(i / 20)


def in_image(i):
    x, y, _size, _turn = truth(i)
    return (x - WIDTH / 2) / HEIGHT, (y - HEIGHT / 2) / HEIGHT


@pytest.fixture(scope="module")
def film(tmp_path_factory):
    """L'objet passe devant un décor fixe."""
    path = str(tmp_path_factory.mktemp("motion") / "objet.mp4")
    decor, thing = texture(WIDTH, HEIGHT, 1), Image.fromarray(texture(SIDE, SIDE, 2))
    mask = Image.new("L", thing.size, 255)
    with av.open(path, "w") as container:
        video = add_h264(container, 14)
        video.width, video.height, video.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        for i in range(COUNT):
            x, y, size, turn = truth(i)
            c, s = math.cos(turn) / size, math.sin(turn) / size
            # De l'image vers l'objet, comme le demande Pillow.
            back = (c, s, SIDE / 2 - c * x - s * y, -s, c, SIDE / 2 + s * x - c * y)
            image = Image.fromarray(decor)
            warp = {"size": image.size, "method": Image.AFFINE, "data": back}
            drawn = thing.transform(resample=Image.BICUBIC, **warp)
            image.paste(drawn, (0, 0), mask.transform(resample=Image.BILINEAR, **warp))
            frame = av.VideoFrame.from_image(image)
            frame.pts, frame.time_base = i, Fraction(1, 30)
            container.mux(video.encode(frame))
        container.mux(video.encode(None))
    return path


@pytest.fixture
def studio(film):
    """Le film sur la piste principale, dans un cadre deux fois plus grand."""
    engine = Engine()
    engine.run("add_media", **probe(film))
    engine.run("set_format", fps="30", width=2 * WIDTH, height=2 * HEIGHT)
    engine.run("add_clip", media_id=engine.project.media[0].id, start=0)
    return engine


def add_title(engine, start=0, length=COUNT):
    engine.run("add_title", text="Ici", start=start, length=length)
    return next(c for c in engine.project.clips if c.title)


def wanted(engine, frame, first=0, last=COUNT):
    x, y = in_image(frame)
    size = 0.9 * SIDE * truth(frame)[2] / HEIGHT
    return Request(engine.project.clips[0].id, frame, x, y, size, size, first, last)


def test_the_path_is_found_forwards_and_backwards(studio):
    parts = []
    path = trace(studio.project, wanted(studio, 25), parts.append)
    assert len(path) == COUNT and all(spot.seen for spot in path)
    assert parts == sorted(parts) and parts[-1] == 1
    for i, spot in enumerate(path):
        x, y = in_image(i)
        assert math.hypot(spot.x - x, spot.y - y) * HEIGHT < 0.6
        assert spot.size == pytest.approx(truth(i)[2] / truth(25)[2], rel=0.02)
        assert spot.turn == pytest.approx(truth(i)[3] - truth(25)[3], abs=0.02)


@pytest.mark.parametrize(
    "look",
    [
        {},
        {"x": 0.1, "y": -0.05, "scale": 0.6, "rotation": 30},
        {"scale": 1.4, "flip_h": True, "rotation": -20},
    ],
)
def test_a_title_keeps_its_place_on_the_object(studio, look):
    """Le clip suivi peut être déplacé, tourné ou retourné : le titre va où l'on voit l'objet."""
    clip, title = studio.project.clips[0], add_title(studio)
    if look:
        studio.run("set_look", clip_ids=[clip.id], **look)

    def seen(i, dx=0.0, dy=0.0):
        """Point du cadre où l'on voit un point de l'objet, en pixels du projet."""
        x, y, size, turn = truth(i)
        x += size * (dx * math.cos(turn) - dy * math.sin(turn)) - WIDTH / 2
        y += size * (dx * math.sin(turn) + dy * math.cos(turn)) - HEIGHT / 2
        x, scale = -x if look.get("flip_h") else x, 2 * look.get("scale", 1)
        a = math.radians(look.get("rotation", 0))
        return (
            WIDTH * (1 + 2 * look.get("x", 0)) + scale * (x * math.cos(a) - y * math.sin(a)),
            HEIGHT * (1 + 2 * look.get("y", 0)) + scale * (x * math.sin(a) + y * math.cos(a)),
        )

    x, y = seen(20, 0, -40)  # au-dessus de l'objet
    place = {"x": x / (2 * WIDTH) - 0.5, "y": y / (2 * HEIGHT) - 0.5}
    studio.run("set_look", clip_ids=[title.id], **place)
    project = studio.project
    title = project.get_clip(title.id)
    ask = wanted(studio, 20)
    moves = attached(project, title, 0, ask, trace(project, ask, lambda _part: None))
    studio.run("follow", moves=moves)
    title = studio.project.get_clip(title.id)
    for i in range(COUNT):
        now, (x, y) = title.look_at(i), seen(i, 0, -40)
        gap = math.hypot((now.x + 0.5) * 2 * WIDTH - x, (now.y + 0.5) * 2 * HEIGHT - y)
        assert gap < 3, i
        assert now.scale == pytest.approx(truth(i)[2] / truth(20)[2], rel=0.02)
        sense = -1 if look.get("flip_h") else 1
        turned = math.degrees(sense * (truth(i)[3] - truth(20)[3]))
        assert now.rotation == pytest.approx(turned, abs=1.2)
    assert len(title.animation("x").keys) < COUNT
    studio.undo()
    assert not studio.project.get_clip(title.id).animations


def test_size_and_rotation_can_be_left_alone(studio):
    title, ask = add_title(studio, 10, 20), wanted(studio, 15, 10, 30)
    path = trace(studio.project, ask, lambda _part: None)
    moves = attached(studio.project, title, 0, ask, path, size=False, turn=False)
    assert [name for _id, name, _keys in moves] == ["x", "y"]
    assert [moves[0][2][0][0], moves[0][2][-1][0]] == [0, 19]
    assert span(studio.project, studio.project.clips[0], [title]) == (10, 30)


def test_a_zone_follows_what_it_surrounds(studio):
    clip = studio.project.clips[0]
    x, y = in_image(30)
    settings = {"shape": "ellipse", "x": x * HEIGHT / WIDTH, "y": y, "width": 0.15, "height": 0.25}
    studio.run("add_zone", clip_ids=[clip.id], **settings, blur=0.5)
    clip = studio.project.clips[0]
    ask = around(studio.project, clip, 1, 30)
    assert (ask.x, ask.y) == (pytest.approx(x), pytest.approx(y)) and ask.last == COUNT
    path = trace(studio.project, ask, lambda _part: None)
    studio.run("follow", moves=attached(studio.project, clip, 1, ask, path))
    clip = studio.project.clips[0]
    for i in range(COUNT):
        zone, (x, y) = clip.look_at(i).zone(1), in_image(i)
        assert math.hypot(zone.x * WIDTH / HEIGHT - x, zone.y - y) * HEIGHT < 2
        assert zone.width == pytest.approx(0.15 * truth(i)[2] / truth(30)[2], rel=0.04)


def test_scripts_follow_too(studio):
    timeline = ScriptProject(Session(studio)).timeline
    clip, title = timeline.clips[0], timeline.title("Ici", 0, 2)
    x, y = in_image(15)
    title.follow(clip, 0.5, (x * HEIGHT / WIDTH, y, 0.11, 0.2), size=False)
    assert title.keys("x") and title.keys("rotation") and not title.keys("scale")
    away = list(title.keys("x").values())
    assert away[-1] - away[0] == pytest.approx(3.5 * (COUNT - 1) / WIDTH, abs=0.02)
    zone = clip.add_zone(shape="all", blur=1)
    with pytest.raises(ProjectError):
        zone.follow(0.5)  # n'entoure rien
    with pytest.raises(ProjectError):
        clip.follow(clip, 0.5, (0, 0, 0.1, 0.1))
    zone.follow(0.5, (x * HEIGHT / WIDTH, y, 0.11, 0.2))
    assert zone.keys("x")


def test_a_rectangle_of_the_screen_becomes_one_of_the_image(studio):
    clip = studio.project.clips[0]
    corners = (0, 0), (WIDTH, 2 * HEIGHT)
    box = framed(studio.project, clip, 0, *corners)
    assert box == pytest.approx((-WIDTH / HEIGHT / 4, 0, WIDTH / HEIGHT / 2, 1))
    studio.run("set_look", clip_ids=[clip.id], flip_h=True)
    box = framed(studio.project, studio.project.clips[0], 0, *corners)
    assert box[0] == pytest.approx(WIDTH / HEIGHT / 4)


def test_what_cannot_be_followed_is_refused(studio):
    title = add_title(studio)
    clip = studio.project.clips[0].id
    for ask in (
        Request(title.id, 5, 0, 0, 0.2, 0.2, 0, COUNT),
        Request(clip, 5, 0, 0, 0.2, 0.2, 0, COUNT + 1),
        Request(clip, 5, 0, 0, 0, 0.2, 0, COUNT),
    ):
        with pytest.raises(ProjectError):
            trace(studio.project, ask, lambda _part: None)


def test_straight_moves_need_two_keys():
    ramp = np.linspace(0, 50, 100)
    assert simplified(np.stack([ramp, -ramp], axis=1)) == [0, 99]
    bend = np.where(np.arange(100) < 40, 0, np.arange(100) - 40.0)
    assert simplified(bend[:, None])[1] in (40, 41)


def test_the_job_answers_in_lines(studio, tmp_path, capsys):
    path = tmp_path / "job.json"
    path.write_text(json.dumps(follow.job(to_dict(studio.project), wanted(studio, 5, 0, 12))))
    assert follow.run_task(str(path)) == 0
    *steps, last = map(json.loads, capsys.readouterr().out.splitlines())
    assert steps[-1] == {"percent": 100} and len(last["path"]) == 12
    path.write_text(json.dumps(follow.job(to_dict(studio.project), wanted(studio, 5, 0, 99))))
    assert follow.run_task(str(path)) == 1
    assert json.loads(capsys.readouterr().out)["error"]
