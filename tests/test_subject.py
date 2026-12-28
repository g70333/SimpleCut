"""Sujet détouré sans fond vert, avec un faux modèle : le calcul du masque et son rendu."""

import hashlib
import json
import shutil
import subprocess
from dataclasses import replace
from fractions import Fraction

import av
import numpy as np
import pytest
from conftest import add_h264, read_number
from PIL import Image
from test_color import compositor  # noqa: F401
from test_cutout import cut, encoded, linear

from simplecut.core.commands import Engine
from simplecut.core.model import Look, ProjectError, check_look
from simplecut.core.storage import load, save
from simplecut.export.job import Settings, describe, run
from simplecut.matting import engine as models
from simplecut.matting import subject
from simplecut.media.source import Picture, VideoReader, probe
from simplecut.media.timeline import TimelineVideo
from simplecut.render.compositor import MATTE
from simplecut.script.api import Project as ScriptProject
from simplecut.script.api import Session

FPS = Fraction(30)


def light(image):
    return (image.mean(axis=2) > 128).astype(np.float32)


def make(path, spans, predict=light, told=lambda part: None):
    return subject.isolate(str(path), spans, "fast", lambda: predict, told)


def seen(path, frame):
    reader = VideoReader(path)
    try:
        return reader.picture_at(frame / FPS).planes[0]
    finally:
        reader.close()


def filmed(path, images):
    """Une vidéo sans perte visible."""
    with av.open(str(path), "w") as output:
        stream = add_h264(output, 1)
        stream.height, stream.width = images[0].shape[:2]
        stream.pix_fmt = "yuv420p"
        for image in images:
            output.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        output.mux(stream.encode(None))
    return str(path)


# --- Le masque


def test_every_picture_gets_its_own_mask(video, matting):
    parts = []
    spans = [(Fraction(1, 3), Fraction(1)), (Fraction(2), Fraction(5, 2))]
    path = make(video, spans, told=parts.append)
    reader = VideoReader(path)
    for frame in range(120):
        mask = reader.picture_at(frame / FPS).planes[0]
        if 10 <= frame <= 30 or 60 <= frame <= 75:
            assert read_number(mask) == frame and mask[100:].mean() == pytest.approx(
                255 * (frame % 30 < 3), abs=3
            )
        else:  # rien n'est analysé : l'image reste entière
            assert mask.min() > 250
    reader.close()
    assert parts == sorted(parts) and 0 <= parts[0] < 0.1 and parts[-1] > 0.95


def test_a_mask_is_computed_once(video, matting):
    spans = [(Fraction(0), Fraction(1, 5))]
    path = make(video, spans)

    def never():
        raise AssertionError("déjà fait")

    assert subject.isolate(video, spans, "fast", never) == path
    assert subject.place(video, spans, "precise") != subject.place(video, spans, "fast")


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="commande ffmpeg absente")
@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_the_model_sees_the_picture_upright(tmp_path, matting, rotation):
    image = np.full((180, 320, 3), 40, np.uint8)
    plain, turned = filmed(tmp_path / "a.mp4", [image] * 4), str(tmp_path / "b.mp4")
    command = ["ffmpeg", "-v", "error", "-display_rotation", str(rotation), "-i", plain]
    subprocess.run([*command, "-c", "copy", turned], check=True)

    def top(image):  # le sujet est toujours en haut de ce qu'on lui montre
        found = np.zeros(image.shape[:2], np.float32)
        found[:512] = 1
        return found

    mask = seen(make(turned, [(Fraction(0), Fraction(1, 10))], top), 1)
    upright = np.rot90(mask, rotation // 90)
    half = upright.shape[0] // 2
    assert upright[: half - 4].min() > 250 and upright[half + 4 :].max() < 5


def test_a_flicker_disappears_but_a_movement_stays(tmp_path, matting):
    images = []
    for i in range(9):
        image = np.full((180, 320, 3), 20, np.uint8)
        image[40:140, 40:120] = 220  # immobile, mais le modèle le rate une fois
        image[60:100, 160 + 16 * i : 168 + 16 * i] = 220  # plus rapide que sa largeur
        images.append(image)
    calls = []

    def predict(image):
        calls.append(1)
        found = light(image)
        if len(calls) == 5:
            found[:, :448] = 0
        return found

    path = make(filmed(tmp_path / "a.mp4", images), [(Fraction(0), Fraction(1))], predict)
    for i in range(9):
        mask = seen(path, i)
        assert mask[50:130, 50:110].min() > 240, i
        assert mask[70:90, 162 + 16 * i : 166 + 16 * i].min() > 200, i
    assert len(calls) == 9


def test_repeated_pictures_are_not_computed_again(tmp_path, matting):
    calls = []

    def predict(image):
        calls.append(1)
        return light(image)

    path = str(tmp_path / "photo.png")
    Image.new("RGB", (301, 181), (230, 230, 230)).save(path)
    assert seen(make(path, [(Fraction(0), Fraction(0))], predict), 0).min() > 250
    still = filmed(tmp_path / "a.mp4", [np.full((180, 320, 3), 90, np.uint8)] * 20)
    calls.clear()
    make(still, [(Fraction(0), Fraction(1))], predict)
    assert len(calls) < 5


def test_what_must_be_analysed(engine):
    [media] = engine.project.media
    engine.run("add_clip", media_id=media.id, start=0)
    clip = next(c for c in engine.project.clips if engine.project.get_track(c.track_id).id == 1)
    engine.run("split", frame=60, clip_ids=[clip.id])
    first, last = (c for c in engine.project.clips if c.track_id == clip.track_id)
    project = engine.project
    assert subject.passages(project, [first]) == {media.path: [(0, 3)]}
    assert subject.passages(project, [last]) == {media.path: [(1, 4)]}
    assert subject.passages(project, [last, first]) == {media.path: [(0, 4)]}
    sound = next(c for c in project.clips if c.track_id != clip.track_id)
    with pytest.raises(ProjectError, match="clip vidéo"):
        subject.passages(project, [sound])


def test_the_job_answers_in_lines(video, matting, tmp_path, capsys):
    task = {"files": [{"path": video, "spans": [["0", "1/5"]]}], "model": "fast", "device": "auto"}
    place = tmp_path / "tâche.json"
    place.write_text(json.dumps(task), encoding="utf-8")
    assert subject.run_task(str(place)) == 0
    *steps, last = map(json.loads, capsys.readouterr().out.splitlines())
    assert {s["step"] for s in steps} == {"start", "subject"}
    assert read_number(seen(last["masks"][video], 4)) == 4
    place.write_text(json.dumps(task | {"model": "?"}), encoding="utf-8")
    assert subject.run_task(str(place)) == 1
    assert "Pr\\u00e9cision inconnue" in capsys.readouterr().out


def test_a_download_resumes_and_is_checked(tmp_path, monkeypatch):
    data = bytes(range(256)) * 40
    (tmp_path / "source").mkdir()
    (tmp_path / "source" / "m.onnx").write_bytes(data)
    monkeypatch.setattr(models, "_RELEASE", (tmp_path / "source").as_uri() + "/")
    good = replace(
        models.MODELS["fast"],
        file="m.onnx", weight=len(data), digest=hashlib.sha256(data).hexdigest(),
    )  # fmt: skip
    target, told = tmp_path / "models" / "m.onnx", []
    models._download(good, target, told.append)
    assert target.read_bytes() == data and told
    target.unlink()
    target.with_suffix(".part").write_bytes(data)  # tout était là, sauf la vérification
    models._download(good, target, told.append)
    assert target.read_bytes() == data
    target.unlink()
    with pytest.raises(ProjectError, match="abîmé"):
        models._download(replace(good, digest="0" * 64), target, told.append)
    assert not target.exists() and not target.with_suffix(".part").exists()
    with pytest.raises(ProjectError, match="Téléchargement impossible"):
        models._download(replace(good, file="absent.onnx"), target, told.append)


# --- Le rendu

BACK, FRONT = np.array([30, 160, 60]), np.array([200, 60, 50])


def ramp():
    """Un sujet rouge devant un décor vert, avec un bord progressif au milieu, et son masque."""
    part = np.clip((np.arange(320) - 150) / 20, 0, 1)
    mixed = linear(FRONT) * part[:, None] + linear(BACK) * (1 - part[:, None])
    rgba = np.concatenate([mixed ** (1 / 2.4) * 255, np.full((320, 1), 255)], axis=1)
    image = np.repeat((rgba + 0.5).astype(np.uint8)[None], 180, axis=0)
    mask = np.repeat((part * 255 + 0.5).astype(np.uint8)[None], 180, axis=0)
    return Picture((image,), mask=mask), part


def drawn(compositor, picture, look, revealed=None):  # noqa: F811
    """Une ligne de ce qui reste : couleur encodée pour l'écran, et opacité de 0 à 1."""
    color, alpha = cut(compositor, picture, look, revealed)
    return np.concatenate([encoded(color / np.maximum(alpha, 1e-3)), alpha], axis=2)[90]


def test_the_edge_loses_the_colours_of_the_background(compositor):  # noqa: F811
    picture, part = ramp()
    exact = Look(subject="m.mp4", screen_clean=0, screen_solid=0)
    row = drawn(compositor, picture, exact)
    assert abs(row[:, 3] - part).max() < 0.02
    edge = (part > 0.2) & (part < 0.8)
    kept = drawn(compositor, picture, replace(exact, screen_spill=0))
    clean, dirty = (abs(r[edge, :3] - FRONT).max(axis=1).mean() for r in (row, kept))
    assert clean < 12 and dirty > 40
    assert abs(row[part == 1][:, :3] - FRONT).max() < 3  # le sujet lui-même ne change pas
    plain = drawn(compositor, picture, Look())
    assert plain[:, 3].min() > 0.99  # sans réglage, le masque ne sert à rien
    matte = drawn(compositor, picture, exact, {4: MATTE})
    assert abs(matte[:, 0] / 255 - part).max() < 0.02


def test_a_green_screen_and_a_mask_add_up(compositor):  # noqa: F811
    picture, _part = ramp()
    mask = np.zeros_like(picture.mask)
    mask[:, :250] = 255
    look = Look(screen="#1ea03c", subject="m.mp4")
    row = drawn(compositor, replace(picture, mask=mask), look)
    assert row[50, 3] == 0 and row[200, 3] == 1 and row[300, 3] == 0


# --- Dans un projet


@pytest.fixture
def isolated(video, tmp_path, matting):
    """Un rush détouré par un script, au-dessus de rien."""
    engine = Engine()
    engine.run("add_media", **probe(video))
    engine.run("set_format", fps="30", width=320, height=180)
    script = ScriptProject(Session(engine))
    script.timeline.add(script.media[0][1:2])
    clip = script.timeline.video[0].clips[0]
    clip.isolate("fast", screen_soft=0.1)
    return engine, clip


def test_scripts_isolate_too(isolated):
    engine, clip = isolated
    layers = TimelineVideo()
    for frame in (0, 1, 20):
        [(_id, picture)] = layers.layers(engine.project, frame)
        assert read_number(picture.mask) == 30 + frame
    [(_id, again)] = layers.layers(engine.project, 20)
    assert again is picture  # rien à renvoyer à la carte graphique
    clip.subject = ""
    [(_id, picture)] = layers.layers(engine.project, 20)
    assert picture.mask is None
    layers.close()
    assert clip._data.look.screen_soft == 0.1 and clip._data.look.cutout is None


def test_the_project_finds_its_masks_again(isolated, tmp_path, opengl):
    engine, _clip = isolated
    [mask] = engine.project.masks
    save(engine.project, tmp_path / "a.scut")
    assert load(tmp_path / "a.scut") == engine.project
    moved = tmp_path / "ailleurs"
    moved.mkdir()
    (tmp_path / "data").rename(moved / "data")
    (tmp_path / "a.scut").rename(moved / "a.scut")
    [found] = load(moved / "a.scut").masks
    assert found != mask and found.startswith(str(moved))
    with pytest.raises(ProjectError, match="à nouveau"):
        run(describe(engine.project, str(tmp_path / "a.mp4"), Settings()), lambda *_: None)
    errors = []
    [(_id, picture)] = TimelineVideo(errors.append).layers(engine.project, 0)
    assert picture.mask is None and errors == [mask]  # l'image reste, avec un message


def test_wrong_values_are_refused():
    with pytest.raises(ProjectError):
        check_look(Look(subject=3))
