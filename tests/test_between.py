"""Images intermédiaires d'un ralenti, avec un faux modèle : lesquelles, à quel instant, et où."""

import io
import json
import tarfile
from fractions import Fraction

import av
import numpy as np
import pytest
from conftest import add_h264

from simplecut.core.commands import Engine
from simplecut.core.model import Look, ProjectError, check_look, clip_to_dict
from simplecut.core.storage import load, save
from simplecut.export.job import Settings, check
from simplecut.matting import engine as models
from simplecut.media import between
from simplecut.media.source import VideoReader, probe
from simplecut.media.timeline import TimelineVideo
from simplecut.script.api import Project as ScriptProject
from simplecut.script.api import Session

WIDTH, HEIGHT = 128, 96


def mix(before, after, part):
    return before * (1 - part) + after * part


def filmed(path, levels):
    """Une image unie par niveau de gris."""
    with av.open(str(path), "w") as output:
        stream = add_h264(output, 1)
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        for level in levels:
            image = np.full((HEIGHT, WIDTH, 3), level, np.uint8)
            output.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        output.mux(stream.encode(None))
    return str(path)


def slowed(path, speed="1/4"):
    engine = Engine()
    engine.run("add_media", **probe(path))
    engine.run("add_clip", media_id=engine.project.media[0].id, start=0)
    [clip] = engine.project.clips
    engine.run("set_speed", clip_ids=[clip.id], speed=speed)
    return engine, engine.project.clips[0]


def levels(engine, count):
    """Luminosité de chaque image de la timeline, de 0 à 255."""
    timeline = TimelineVideo(lambda path: pytest.fail(path))
    try:
        found = [timeline.layers(engine.project, f)[0][1] for f in range(count)]
        return [(float(p.planes[0].mean()) - 16) * 255 / 219 for p in found]
    finally:
        timeline.close()


def fill(engine, clip, blend=mix):
    [one] = between.job(engine.project, [clip])["files"]
    made = between.fill(one["path"], between.passages_of(one), lambda: blend)
    engine.run("set_look", clip_ids=[clip.id], between=made)
    return engine.project.get_clip(clip.id)


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "data"))


@pytest.fixture
def rising(tmp_path):
    """Chaque image est plus claire de 16 niveaux."""
    return filmed(tmp_path / "clair.mp4", range(40, 200, 16))


def test_a_slow_clip_shows_a_new_picture_each_time(rising):
    engine, clip = slowed(rising)
    assert levels(engine, 8) == pytest.approx([40] * 4 + [56] * 4, abs=2)
    clip = fill(engine, clip)
    assert between.current(engine.project, clip)
    expected = [40 + 4 * f for f in range(36)] + [184] * 4  # rien après la dernière image
    assert levels(engine, 40) == pytest.approx(expected, abs=2)


def test_only_the_slow_part_of_a_curve_is_computed(rising):
    engine, clip = slowed(rising, 1)
    points = [[0, 1], [0.39, 1], [0.4, 0.25], [0.6, 0.25], [0.61, 1], [1, 1]]
    engine.run("set_speed_curve", clip_ids=[clip.id], points=points, smooth=False)
    [clip] = engine.project.clips
    [run] = between.runs(engine.project, clip)
    assert 0.09 < run[0] < 0.14 and 0.19 < run[-1] < 0.24
    fill(engine, clip)
    shown = levels(engine, clip.length)
    exact = [40 + 16 * 30 * float(clip.source_time(f, Fraction(30))) for f in range(clip.length)]
    slow = [i for i in range(clip.length) if run[0] <= clip.source_time(i, Fraction(30)) < run[-1]]
    assert len(slow) >= 7
    assert [shown[i] for i in slow] == pytest.approx([exact[i] for i in slow], abs=2)


def test_nothing_to_add_at_full_speed(rising):
    engine, clip = slowed(rising, 1)
    assert not between.suits(engine.project, clip)
    with pytest.raises(ProjectError, match="ne répète aucune image"):
        between.job(engine.project, [clip])


def test_a_new_speed_is_noticed_and_a_cut_is_not(rising):
    engine, clip = slowed(rising)
    clip = fill(engine, clip)
    engine.run("split", clip_ids=[clip.id], frame=17)
    first, second = engine.project.clips
    assert between.current(engine.project, first) and between.current(engine.project, second)
    engine.run("set_speed", clip_ids=[first.id], speed="1/5")
    assert not between.current(engine.project, engine.project.get_clip(first.id))


def test_repeated_pictures_are_passed_over(tmp_path):
    """Un jeu à 15 images par seconde, filmé à 30."""
    engine, clip = slowed(filmed(tmp_path / "a.mp4", [40, 40, 72, 72, 104, 104]))
    fill(engine, clip)
    assert levels(engine, 16) == pytest.approx([40 + 4 * f for f in range(16)], abs=2)


def test_a_cut_is_never_blended(tmp_path):
    engine, clip = slowed(filmed(tmp_path / "a.mp4", [40, 44, 200, 204]))
    fill(engine, clip)
    assert levels(engine, 12)[4:8] == pytest.approx([44] * 4, abs=2)


def test_the_mask_of_a_subject_follows(tmp_path, rising):
    engine, clip = slowed(rising)
    mask = filmed(tmp_path / "masque.mp4", range(200, 40, -16))
    [one] = between.job(engine.project, [clip])["files"]
    made = between.fill(mask, between.passages_of(one), lambda: mix, mask=True)
    engine.run("set_look", clip_ids=[clip.id], subject=made)
    reader = VideoReader(made)
    seen = [reader.picture_at(Fraction(f, 120)).planes[0].mean() for f in range(32)]
    reader.close()
    assert np.diff(seen) == pytest.approx([-4 * 219 / 255] * 31, abs=1.5)
    assert between.current(engine.project, engine.project.clips[0])


def test_a_mask_is_kept_outside_the_slow_part(tmp_path):
    mask = filmed(tmp_path / "masque.mp4", range(200, 40, -16))
    run = [Fraction(n, 120) for n in range(12, 21)]
    made = between.fill(mask, [run], lambda: mix, mask=True)
    before, after = VideoReader(mask), VideoReader(made)
    for frame in (0, 1, 2, 5, 6, 9):
        old, new = (r.picture_at(Fraction(frame, 30)).planes[0].mean() for r in (before, after))
        assert new == pytest.approx(old, abs=1.5)
    before.close()
    after.close()


def test_another_file_never_shows_these_pictures(tmp_path, rising):
    engine, clip = slowed(rising)
    clip = fill(engine, clip)
    other = filmed(tmp_path / "autre.mp4", [90, 90, 90, 90, 91])
    engine.run("add_media", **probe(other))
    engine.run("add_clip", media_id=engine.project.media[1].id, start=clip.end)
    second = engine.project.clips[1]
    engine.run("set_look", clip_ids=[second.id], between=clip.look.between)
    timeline = TimelineVideo()
    picture = timeline.layers(engine.project, second.start)[0][1]
    timeline.close()
    assert (picture.planes[0].mean() - 16) * 255 / 219 == pytest.approx(90, abs=2)
    model = clip_to_dict(engine.project.get_clip(clip.id))
    engine.run("set_look", clip_ids=[second.id], between="")
    engine.run("paste_look", clip_ids=[second.id], source=model)
    assert not engine.project.get_clip(second.id).look.between


def test_colors_come_back_as_they_were():
    dice = np.random.default_rng(2)
    for transfer, kind, top in (("", "yuv420p", 255), ("pq", "yuv420p10le", 1023)):
        for full in (True, False):
            colors = between._Colors(3840)
            colors.about = {"transfer": transfer, "full_range": full}
            frame = av.VideoFrame(64, 48, kind)
            planes = []
            for plane, spread in zip(frame.planes, (0.2, 0.05, 0.05), strict=True):
                kept = np.uint16 if transfer else np.uint8
                size = plane.height, plane.line_size // kept().itemsize
                planes.append((dice.uniform(0.5 - spread, 0.5 + spread, size) * top).astype(kept))
                plane.update(planes[-1])
            back = colors.write(colors.read(frame))
            for plane, data in zip(back.planes, planes, strict=True):
                found = np.frombuffer(plane, data.dtype).reshape(data.shape)[:, : plane.width]
                assert abs(found.astype(int) - data[:, : plane.width]).max() <= 1


def test_too_large_a_picture_is_computed_smaller(rising, monkeypatch):
    monkeypatch.setattr(between, "_LONGEST", (128, 64))
    engine, clip = slowed(rising)

    def small(before, after, part):
        if before.shape[2] > 64:
            raise between._TooBig("mémoire insuffisante")
        return mix(before, after, part)

    clip = fill(engine, clip, small)
    timeline = TimelineVideo()
    picture = timeline.layers(engine.project, 1)[0][1]
    timeline.close()
    assert picture.size == (64, 48) and picture.pixel_aspect == pytest.approx(1)


def test_the_project_keeps_them_and_an_export_needs_them(tmp_path, rising):
    engine, clip = slowed(rising)
    clip = fill(engine, clip)
    save(engine.project, tmp_path / "p.scut")
    project = load(tmp_path / "p.scut")
    assert project.clips[0].look.between == clip.look.between
    check(project, tmp_path / "s.mp4", Settings("mp4-h264").kind)
    (tmp_path / "data" / "between").rename(tmp_path / "ailleurs")
    with pytest.raises(ProjectError, match="introuvables"):
        check(project, tmp_path / "s.mp4", Settings("mp4-h264").kind)
    with pytest.raises(ProjectError):
        check_look(Look(between=3))


def test_the_whole_task_in_another_process(tmp_path, rising, monkeypatch, capsys):
    monkeypatch.setattr(models, "prepare", lambda name, progress: progress("model", 50))
    monkeypatch.setattr(between, "load", lambda device: mix)
    engine, clip = slowed(rising)
    task = tmp_path / "job.json"
    task.write_text(json.dumps(between.job(engine.project, [clip])), encoding="utf-8")
    assert between.run_task(str(task)) == 0
    messages = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert {"step": "between", "percent": 100} in messages
    [[made, mask]] = messages[-1]["made"]
    assert mask == "" and made == str(between.place(rising, between.runs(engine.project, clip)))
    project = ScriptProject(Session(engine))
    video = project.timeline.clips[0]
    video.fill_slow_motion()
    assert video.between == made


def test_the_model_is_taken_out_of_its_archive(tmp_path, monkeypatch):
    from dataclasses import replace
    from hashlib import sha256

    content = io.BytesIO()
    with tarfile.open(fileobj=content, mode="w:gz") as archive:
        info = tarfile.TarInfo("package/modele.onnx")
        info.size = 5
        archive.addfile(info, io.BytesIO(b"poids"))
    data = content.getvalue()
    (tmp_path / "paquet.tgz").write_bytes(data)
    model = replace(
        models._model("between"), weight=len(data), digest=sha256(data).hexdigest(),
        source=tmp_path.as_uri() + "/", inside="package/modele.onnx", archive="paquet.tgz",
    )  # fmt: skip
    monkeypatch.setattr(models.urllib.request, "urlopen", _answer(data))
    place = tmp_path / "modeles" / "modele.onnx"
    models._download(model, place, lambda percent: None)
    assert place.read_bytes() == b"poids" and list(place.parent.iterdir()) == [place]


def _answer(data):
    class Answer(io.BytesIO):
        status = 200

    return lambda request, timeout: Answer(data)
