"""Le moteur d'export : plans YUV, étapes en parallèle, images identiques et durée prévue."""

import threading
from fractions import Fraction

import av
import numpy as np
import pytest
from conftest import add_h264, read_number, texture

from simplecut.core.model import Clip, Look, Media, Project, ProjectError
from simplecut.export import job
from simplecut.export.estimate import _Pace, estimate
from simplecut.export.formats import FORMATS
from simplecut.export.job import Settings, create_context, describe, run
from simplecut.media.source import Picture, VideoReader
from simplecut.media.timeline import TimelineVideo
from simplecut.render.compositor import Compositor, scene_at
from simplecut.render.planar import Planar

SOFTWARE = Settings(hardware=False)


def exact_planes(color, alpha, layout, full, jpeg):
    """Les plans attendus, calculés avec NumPy à partir de couleurs entre 0 et 1."""
    bits = layout.components[0].bits
    scale, top = 1 << (bits - 8), (1 << bits) - 1
    kr, kb = (0.299, 0.114) if jpeg else (0.2126, 0.0722)
    low, span, wide = (0, top, top) if full else (16 * scale, 219 * scale, 224 * scale)

    def luma(rgb):
        return rgb @ np.array([kr, 1 - kr - kb, kb])

    def code(value):
        return np.clip(np.floor(value + 0.5), 0, top)

    height, width = alpha.shape
    step_x, step_y = (3 - f(2) for f in (layout.chroma_width, layout.chroma_height))
    near = [(0, 1)] if step_x == 1 else [(0, 1), (1, 1)] if jpeg else [(-1, 1), (0, 2), (1, 1)]
    rows, columns = np.arange(0, height, step_y), np.arange(0, width, step_x)
    total = weights = 0
    for down in range(step_y):
        for right, weight in near:
            spots = np.ix_((rows + down).clip(0, height - 1), (columns + right).clip(0, width - 1))
            weight = weight * np.maximum(alpha[spots], 0.001)[..., None]
            total, weights = total + color[spots] * weight, weights + weight
    mean = total / weights
    blue, red = ((mean[..., i] - luma(mean)) / (2 - 2 * k) for i, k in ((2, kb), (0, kr)))
    planes = [low + span * luma(color), 128 * scale + wide * blue, 128 * scale + wide * red]
    return [code(p) for p in (*planes, alpha * top)]


@pytest.mark.parametrize(
    "pixels, full, jpeg",
    [
        ("yuv420p", False, False),
        ("yuv422p10le", False, False),
        ("yuv444p10le", False, False),
        ("yuvj422p", True, True),
        ("yuva420p", False, True),
        ("yuva444p10le", False, False),
    ],
)
def test_planes_match_an_exact_conversion(opengl, pixels, full, jpeg):
    width, height = 163, 91  # impairs : les bords comptent aussi
    color, alpha = texture(width, height) / 255, np.ones((height, width))
    if "yuva" in pixels:
        alpha *= np.linspace(-0.3, 1.3, width).clip(0, 1)
    linear = np.dstack([color**2.4 * alpha[..., None], alpha])
    context = create_context()
    canvas = context.framebuffer([context.texture((width, height), 4, dtype="f4")])
    canvas.color_attachments[0].write(linear.astype(np.float32).tobytes())
    frame = av.VideoFrame(width, height, pixels)
    Planar(context).write(canvas, frame, full, jpeg)
    color = np.where(alpha[..., None] > 0, color, 0)
    kind = np.uint8 if frame.format.components[0].bits == 8 else np.uint16
    expected = exact_planes(color, alpha, frame.format, full, jpeg)
    for plane, wanted in zip(frame.planes, expected, strict=False):
        found = np.frombuffer(plane, kind).reshape(plane.height, -1)[:, : plane.width]
        difference = np.abs(found.astype(int) - wanted)
        assert difference.max() <= 1 and (difference > 0).mean() < 0.02
    context.release()


def test_a_piece_is_drawn_like_in_the_whole_picture(opengl):
    """L'estimation n'encode qu'un morceau des très grandes images."""
    picture = Picture((np.dstack([texture(320, 180), np.full((180, 320), 255, np.uint8)]),))
    media = Media(3, "/a", "a", Fraction(9), True, False)
    clip = Clip(4, 3, 1, 0, 90, look=Look(scale=0.8, rotation=20, x=0.1))
    project = Project(width=320, height=180, media=(media,), clips=(clip,), next_id=5)
    scene = scene_at(project, [(4, picture)], 0)
    context = create_context()
    compositor = Compositor(context)

    def pixels(window=None):
        target = compositor.draw(scene, (1280, 720), window=window)
        data = np.frombuffer(target.read(components=3, alignment=1), np.uint8)
        return data.reshape(target.height, target.width, 3).astype(int)

    whole = pixels()
    for x, y in ((0, 0), (500, 300), (960, 540)):
        assert np.abs(pixels((x, y, 320, 180)) - whole[y : y + 180, x : x + 320]).max() <= 2
    context.release()


def test_identical_pictures_are_computed_once(opengl, engine, tmp_path, monkeypatch):
    painted, paint = [], job._Painter.paint
    monkeypatch.setattr(job._Painter, "paint", lambda *a: painted.append(1) or paint(*a))
    engine.run("add_clip", media_id=engine.project.media[0].id, length=20)
    output, steps = tmp_path / "film.mp4", []
    settings = Settings(fps="120", hardware=False)
    run(describe(engine.project, str(output), settings), lambda *step: steps.append(step))
    assert len(painted) == 20 and steps == [(i + 1, 80) for i in range(80)]
    reader = VideoReader(str(output))
    pictures = [reader.picture_at(Fraction(i, 120)) for i in range(80)]
    assert [read_number(p.planes[0]) for p in pictures] == [i // 4 for i in range(80)]


@pytest.mark.parametrize("step", ["lire", "encoder"])
def test_a_failure_stops_every_step(opengl, engine, tmp_path, monkeypatch, step):
    def fail(*_):
        raise ProjectError("panne")

    layers = TimelineVideo.layers

    def layers_at_first(self, project, time):
        return layers(self, project, time) if time < 30 else fail()

    if step == "lire":
        monkeypatch.setattr(TimelineVideo, "layers", layers_at_first)
    else:
        monkeypatch.setattr(job._Render, "_sound", fail)
    engine.run("add_clip", media_id=engine.project.media[0].id)
    before = set(threading.enumerate())
    with pytest.raises(ProjectError, match="panne"):
        run(describe(engine.project, str(tmp_path / "film.mp4"), SOFTWARE))
    assert not list(tmp_path.iterdir())
    assert set(threading.enumerate()) <= before


def test_very_large_exports_use_faster_settings():
    for key in ("mp4-h264", "mp4-h265", "mp4-av1"):
        kind = FORMATS[key]
        usual, large = (kind.options("processeur", 2, side) for side in (3840, 7680))
        assert usual["preset"] != large["preset"] and usual["crf"] == large["crf"]
        card = kind.encoders[0]
        assert kind.options(card, 2, 3840) == kind.options(card, 2, 7680)


def test_cards_through_windows_get_the_pixels_they_take(opengl, engine, tmp_path, monkeypatch):
    """Les encodeurs de Windows n'existent pas ici : x264 joue leur rôle, avec leurs pixels."""
    if "libx264" not in av.codec.codecs_available:
        pytest.skip("x264 absent de cette installation")
    engine.run("add_clip", media_id=engine.project.media[0].id, length=20)
    create = av.CodecContext.create
    monkeypatch.setattr(job._Render, "_options", lambda *_: {"crf": "10"})
    monkeypatch.setattr(job._Render, "_crew", lambda *_: 0)
    render = job._Render(engine.project, SOFTWARE, lambda *_: None)
    context = create("libx264", "w")
    render._configure(context, "h264_mf")
    assert context.pix_fmt == "nv12"
    configure = job._Render._configure
    monkeypatch.setattr(
        job._Render, "_configure", lambda self, target, _encoder: configure(self, target, "h264_mf")
    )
    path = tmp_path / "film.mp4"
    run(describe(engine.project, str(path), SOFTWARE))
    reader = VideoReader(str(path))
    for index in (0, 7, 19):
        assert read_number(reader.picture_at(Fraction(index, 30)).planes[0]) == index
    reader.close()


def test_expected_duration_follows_the_slowest_step(monkeypatch):
    monkeypatch.setattr("os.cpu_count", lambda: 8)
    pace = _Pace()
    for _ in range(10):
        pace.add(0.002, 0.001, 0.004)
    assert pace.picture() == pytest.approx(0.004)
    pace.zoom = 9.0  # l'export est neuf fois plus grand que les extraits
    assert pace.picture() == pytest.approx(0.036)
    pace.busy = 10 * 0.8  # le processeur entier y passe
    assert pace.picture() == pytest.approx(0.9)


def test_enlarged_video_is_estimated_at_its_real_scale(opengl, engine, tmp_path, monkeypatch):
    """Agrandie, une petite source devient lisse : la réduire pour l'estimer fausserait tout."""
    monkeypatch.setattr("simplecut.export.estimate._MOST_PIXELS", 960 * 540)
    source = tmp_path / "texture.mp4"
    image = texture(340, 200)
    with av.open(str(source), "w") as container:
        stream = add_h264(container, 10)
        stream.width, stream.height, stream.pix_fmt = 320, 180, "yuv420p"
        for i in range(12):
            part = np.ascontiguousarray(image[i : i + 180, i : i + 320])
            container.mux(stream.encode(av.VideoFrame.from_ndarray(part, "rgb24")))
        container.mux(stream.encode(None))
    engine.run("add_media", path=str(source), name="texture", duration="2/5", has_video=True,
               has_audio=False, width=320, height=180)  # fmt: skip
    engine.run("add_clip", media_id=engine.project.media[-1].id)
    output = tmp_path / "film.mp4"
    task = describe(engine.project, str(output), Settings(short_side=1080, hardware=False))
    guess = estimate(task)
    run(task)
    assert guess.size == pytest.approx(output.stat().st_size, rel=0.4)
