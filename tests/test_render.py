import json
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from conftest import read_number

from simplecut.core.model import Clip, Look, Media, Project, Track
from simplecut.export.job import Settings, create_context, describe, run
from simplecut.media.source import SAMPLE_RATE, AudioReader, Picture, VideoReader, probe
from simplecut.media.timeline import TimelineAudio
from simplecut.render.compositor import Compositor

SOFTWARE = Settings(hardware=False, quality="high")
MEDIA = 3


def show(compositor, picture, width, height, **look):
    """Rend une seule image source dans un cadre donné."""
    media = Media(3, "/a", "a", Fraction(9), True, False)
    clip = Clip(4, 3, 1, 0, 90, look=Look(**look))
    project = Project(width=width, height=height, media=(media,), clips=(clip,), next_id=5)
    return pixels(compositor.render(project, [(4, picture)], 0)).astype(int)


def flat(*rgba, size=(160, 90)):
    data = np.empty((size[1], size[0], 4), np.uint8)
    data[:] = rgba
    return Picture((data,))


@pytest.fixture
def compositor(opengl):
    context = create_context()  # un par test : l'export en ouvre d'autres, qui prennent sa place
    yield Compositor(context)
    context.release()


def ffmpeg(*arguments):
    return subprocess.run(["ffmpeg", "-v", "error", *arguments], check=True, capture_output=True)


def pixels(target):
    width, height = target.size
    return np.frombuffer(target.read(components=3, alignment=1), np.uint8).reshape(height, width, 3)


COLOR = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="commande ffmpeg absente")
@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_picture_matches_ffmpeg(compositor, tmp_path, rotation):
    """Couleurs et sens de l'image comparés à FFmpeg, y compris pour une vidéo de téléphone."""
    plain, path = tmp_path / "p.mp4", tmp_path / "v.mp4"
    tags = ["-colorspace", "bt709", "-color_range", "tv", "-crf", "5"]
    source = "testsrc2=size=1280x720:duration=0.2"
    ffmpeg("-f", "lavfi", "-i", source, "-vf", COLOR, *tags, plain)
    ffmpeg("-display_rotation", str(rotation), "-i", plain, "-c", "copy", path)
    info = probe(str(path))
    size = info["width"], info["height"]
    assert size == ((720, 1280) if rotation % 180 else (1280, 720))
    raw = ffmpeg("-i", path, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-").stdout
    expected = np.frombuffer(raw, np.uint8).reshape(size[1], size[0], 3).astype(int)
    picture = VideoReader(str(path)).picture_at(Fraction(0))
    result = show(compositor, picture, *size)
    assert np.abs(result - expected).mean() < 2.5


def test_letterbox(compositor, video):
    picture = VideoReader(video).picture_at(Fraction(0))
    result = show(compositor, picture, 320, 320)
    assert result[:68].max() == 0 and result[-68:].max() == 0
    assert result[150].min() > 200


def test_untouched_colors_come_out_intact(compositor):
    ramp = np.zeros((16, 256, 4), np.uint8)
    ramp[..., 0], ramp[..., 1], ramp[..., 2] = np.arange(256), np.arange(256)[::-1], 77
    ramp[..., 3] = 255
    result = show(compositor, Picture((ramp,)), 256, 16)
    assert np.abs(result - ramp[..., :3]).max() <= 1
    # Le même passage par l'étalonnage, avec un réglage imperceptible, ne doit rien décaler.
    result = show(compositor, Picture((ramp,)), 256, 16, exposure=1e-6)
    assert np.abs(result - ramp[..., :3]).max() <= 1


def test_color_controls_go_the_right_way(compositor):
    def mean(value=110, **look):
        return show(compositor, flat(value, value, value, 255), 160, 90, **look)[45, 80]

    base = mean()
    assert (mean(exposure=1) > base + 20).all() and (mean(exposure=-1) < base - 20).all()
    warm, cold = mean(temperature=0.5), mean(temperature=-0.5)
    assert warm[0] > base[0] and warm[2] < base[2]
    assert cold[0] < base[0] and cold[2] > base[2]
    assert mean(tint=0.5)[1] < base[1] < mean(tint=-0.5)[1]
    assert (mean(40, shadows=1) > mean(40) + 8).all()
    assert (mean(220, highlights=-1) < mean(220) - 20).all()
    assert (mean(40, shadows=1) - mean(40) > mean(220, shadows=1) - mean(220)).all()
    assert (mean(60, contrast=0.5) < 60).all() and (mean(200, contrast=0.5) > 200).all()
    red = show(compositor, flat(200, 50, 50, 255), 160, 90, saturation=0)[45, 80]
    assert red.max() - red.min() <= 1


def test_placement(compositor):
    white = flat(255, 255, 255, 255)

    def box(**look):
        lit = show(compositor, white, 160, 90, **look).max(axis=2) > 128
        rows, columns = np.flatnonzero(lit.any(axis=1)), np.flatnonzero(lit.any(axis=0))
        return columns[0], rows[0], columns[-1] + 1, rows[-1] + 1

    assert box() == (0, 0, 160, 90)
    assert box(scale=0.5) == (40, 22, 120, 67)
    assert box(scale=0.2, x=0.25, y=-0.2) == (104, 18, 136, 36)
    assert box(crop_left=0.25, crop_bottom=0.5) == (40, 0, 160, 45)
    left, top, right, bottom = box(scale=0.5, rotation=90)
    assert right - left in (44, 45, 46) and bottom - top == 80
    corner = np.zeros((90, 160, 4), np.uint8)
    corner[:45, :80] = 255
    half = show(compositor, Picture((corner,)), 160, 90, rotation=20, scale=0.6)
    turned = np.argwhere(half.max(axis=2) > 128).mean(axis=0)
    assert turned[0] < 40 and turned[1] < 80  # sens horaire : le coin monte vers la droite
    flipped = show(compositor, Picture((corner,)), 160, 90, flip_h=True)
    assert flipped[10, 150].min() > 250 and flipped[10, 10].max() < 5


def test_layers_blend_with_transparency(compositor):
    media = Media(3, "/a", "a", Fraction(9), True, False, is_image=True)
    tracks = (Track(1, "video"), Track(5, "video"), Track(2, "audio"))
    clips = (Clip(4, 3, 1, 0, 90), Clip(6, 3, 5, 0, 90, look=Look(scale=0.5, opacity=0.5)))
    project = Project(width=160, height=90, media=(media,), tracks=tracks, clips=clips, next_id=7)
    layers = [(4, flat(255, 0, 0, 255)), (6, flat(0, 0, 255, 255))]
    image = pixels(compositor.render(project, layers, 0))
    assert tuple(image[5, 5]) == (255, 0, 0)
    assert abs(int(image[45, 80, 0]) - int(image[45, 80, 2])) <= 1 and image[45, 80, 0] > 150
    clear = pixels(compositor.render(project, [layers[0], (6, flat(0, 0, 255, 0))], 0))
    assert tuple(clear[45, 80]) == (255, 0, 0)


def test_sound_is_mixed_with_volume_pan_and_fades(engine):
    def level(start=0, count=4000):
        mix = TimelineAudio().read(engine.project, start, count)
        return np.abs(mix).max(axis=0)

    engine.run("add_clip", media_id=MEDIA)
    sound = engine.project.partners(engine.project.clip_at(0))[0]
    full = level()
    engine.run("set_look", clip_ids=[sound.id], volume=-6.0206, pan=1)
    assert np.allclose(level(), [0, full[1] / 2], atol=0.01)
    engine.run("set_look", clip_ids=[sound.id], volume=0, pan=0, fade_in=2)
    assert level().max() < 0.05 and level(SAMPLE_RATE).max() < full.max() * 0.6
    engine.run("set_look", clip_ids=[sound.id], volume=-60, fade_in=0)
    assert level().max() == 0
    engine.undo()
    engine.run("set_track", track_id=sound.track_id, enabled=False)
    assert level().max() == 0


def test_export_matches_preview_and_stays_in_sync(request, opengl, engine, tmp_path):
    engine.run("add_clip", media_id=MEDIA)
    engine.run("split", frame=45)
    engine.run("split", frame=75)
    engine.run(
        "delete_clips",
        clip_ids=engine.project.with_partners([engine.project.clip_at(50).id]),
        ripple=True,
    )
    engine.run("add_clip", media_id=MEDIA, start=100, source_in=1, length=30)
    project = engine.project
    output = tmp_path / "sortie.mp4"
    seen = []
    run(describe(project, str(output), SOFTWARE), lambda done, total: seen.append((done, total)))
    compositor = request.getfixturevalue("compositor")  # seulement après l'export
    assert seen[-1] == (130, 130)
    assert [p.name for p in tmp_path.iterdir()] == ["sortie.mp4"]

    info = probe(str(output))
    assert Fraction(info["duration"]) == Fraction(130, 30)
    exported, sources = VideoReader(str(output)), VideoReader(project.media[0].path)
    for frame in range(130):
        clip = project.clip_at(frame)
        picture = exported.picture_at(Fraction(frame, 30))
        if clip is None:
            assert picture.planes[0].mean() < 18
            continue
        original = sources.picture_at(clip.source_time(frame, project.fps))
        assert read_number(picture.planes[0]) == read_number(original.planes[0])
        preview = show(compositor, original, 320, 180)
        final = show(compositor, picture, 320, 180)
        assert np.abs(preview - final).mean() < 3

    # La source bipe à 2 s et 3 s : après retrait de 30 images, on entend 1 s, 2 s, puis 100/30
    sound = np.abs(AudioReader(str(output)).read(0, 130 * 1600)).max(axis=1)
    for second in (1, 2, Fraction(100, 30)):
        expected = int(second * 48000)
        window = sound[expected - 2400 : expected + 2400]
        assert abs(int(np.argmax(window > 0.2)) - 2400) < 100
    assert sound[90 * 1600 + 200 : 100 * 1600 - 200].max() < 0.01


def test_export_never_overwrites_a_source(engine, video):
    engine.run("add_clip", media_id=MEDIA)
    with pytest.raises(ValueError, match="écraserait"):
        run(describe(engine.project, video, SOFTWARE))


def test_failed_export_keeps_the_old_file(engine, tmp_path):
    engine.run(
        "add_media",
        path=str(tmp_path / "absent.mp4"),
        name="absent",
        duration="1",
        has_video=True,
        has_audio=False,
    )
    engine.run("add_clip", media_id=engine.project.media[1].id)
    output = tmp_path / "sortie.mp4"
    output.write_bytes(b"ancien export")
    with pytest.raises(ValueError, match="introuvable"):
        run(describe(engine.project, str(output), SOFTWARE))
    assert output.read_bytes() == b"ancien export"


def test_separate_process_reports_errors(engine, tmp_path):
    """Sous Windows, l'application tourne avec pythonw, qui n'a pas de console."""
    job = tmp_path / "job.json"
    job.write_text(json.dumps(describe(engine.project, str(tmp_path / "a.mp4"), SOFTWARE)))
    windowed = Path(sys.executable).with_name("pythonw.exe")
    program = str(windowed) if windowed.exists() else sys.executable
    result = subprocess.run([program, "-m", "simplecut", "render-job", job], capture_output=True)
    assert result.returncode == 1
    assert json.loads(result.stdout) == {"error": "La timeline est vide"}
