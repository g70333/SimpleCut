"""Images clés, vitesse, transitions, titres et séquences, jusqu'aux pixels et au son."""

from fractions import Fraction

import numpy as np
import pytest
from conftest import read_number

from simplecut.core.model import TRANSITIONS, Title
from simplecut.export.job import Settings, create_context, describe, run
from simplecut.media.source import SAMPLE_RATE, VideoReader
from simplecut.media.timeline import TimelineAudio, TimelineVideo
from simplecut.media.title import draw_title, prepare
from simplecut.render.compositor import Compositor

MEDIA = 3


@pytest.fixture
def compositor(opengl):
    prepare()
    context = create_context()  # un par test : l'export en ouvre d'autres, qui prennent sa place
    yield Compositor(context)
    context.release()


@pytest.fixture
def flats(engine, tmp_path):
    """Un plan rouge puis un plan bleu, de 40 images chacun."""
    from PIL import Image

    for name, color in (("rouge", (255, 0, 0)), ("bleu", (0, 0, 255))):
        path = tmp_path / f"{name}.png"
        Image.new("RGB", (320, 180), color).save(path)
        engine.run("add_media", path=str(path), name=name, duration="5", has_video=True,
                   has_audio=False, width=320, height=180, is_image=True)  # fmt: skip
        engine.run("add_clip", media_id=engine.project.media[-1].id, length=40)
    return engine


def shot(compositor, project, frame, video=None):
    video = video or TimelineVideo()
    target = compositor.render(project, video.layers(project, frame), frame)
    data = np.frombuffer(target.read(components=3, alignment=1), np.uint8)
    return data.reshape(project.height, project.width, 3).astype(int)


def tone(engine, tmp_path, seconds=4, frequency=440):
    import av

    path = tmp_path / "la.wav"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("pcm_s16le", rate=SAMPLE_RATE, layout="stereo")
        wave = np.sin(np.arange(seconds * SAMPLE_RATE) * 2 * np.pi * frequency / SAMPLE_RATE) * 0.5
        data = np.repeat((wave * 32767).astype(np.int16), 2).reshape(1, -1)
        block = av.AudioFrame.from_ndarray(data, "s16", "stereo")
        block.sample_rate = SAMPLE_RATE
        container.mux(stream.encode(block))
        container.mux(stream.encode(None))
    engine.run("add_media", path=str(path), name="la", duration=str(seconds), has_video=False,
               has_audio=True)  # fmt: skip
    engine.run("add_clip", media_id=engine.project.media[-1].id, start=0)
    return next(c for c in engine.project.clips if engine.project.source(c).name == "la")


def listen(project, count, blocks=1024, start=0):
    mix = TimelineAudio()
    parts = [mix.read(project, start + i, min(blocks, count - i)) for i in range(0, count, blocks)]
    mix.close()
    return np.concatenate(parts)


def pitch(sound):
    size = len(sound)
    spectrum = np.abs(np.fft.rfft(sound[:, 0] * np.hanning(size)))
    return np.argmax(spectrum) * SAMPLE_RATE / size


@pytest.mark.parametrize("kind", TRANSITIONS)
def test_every_transition_goes_from_one_shot_to_the_other(compositor, flats, kind):
    blue = flats.project.clip_at(50)
    flats.run("set_transition", clip_ids=[blue.id], kind=kind, length=20)
    images = [shot(compositor, flats.project, f) for f in range(29, 52)]
    assert np.abs(images[0][90, 160] - (255, 0, 0)).max() < 3
    assert np.abs(images[-1][90, 160] - (0, 0, 255)).max() < 3
    # Rien ne saute : le premier et le dernier pas restent proches des plans d'origine.
    assert np.abs(images[1] - images[0]).mean() < 60 and np.abs(images[-2] - images[-1]).mean() < 60
    middle = images[11]
    assert np.abs(middle - images[0]).mean() > 20 and np.abs(middle - images[-1]).mean() > 20


def test_transition_plays_the_hidden_part_of_each_shot(compositor, engine):
    engine.run("add_clip", media_id=MEDIA, length=40)
    engine.run("add_clip", media_id=MEDIA, source_in=2, length=40)
    second = engine.project.clip_at(50)
    engine.run("set_transition", clip_ids=[second.id], length=20)
    video = TimelineVideo()
    numbers = {}
    for frame in (29, 35, 45, 50):
        layers = video.layers(engine.project, frame)
        numbers[frame] = [read_number(p.planes[0]) for _, p in layers]
    assert numbers == {29: [29], 35: [35, 55], 45: [45, 65], 50: [70]}


def test_keyframes_move_the_picture(compositor, flats):
    clip = flats.project.clip_at(0)
    flats.run("toggle_key", clip_ids=[clip.id], name="x", frame=0)
    flats.run("set_look", clip_ids=[clip.id], frame=20, x=1)
    flats.run("set_key", clip_id=clip.id, name="x", at=0, ease=[0, 0, 1, 1])
    image = shot(compositor, flats.project, 10)
    assert image[90, 150].max() == 0 and image[90, 170, 0] == 255


def test_speed_picks_the_right_pictures(engine):
    engine.run("add_clip", media_id=MEDIA)
    clip = engine.project.clip_at(0)
    engine.run("set_speed", clip_ids=[clip.id], speed=2)
    video = TimelineVideo()
    seen = [read_number(video.layers(engine.project, f)[0][1].planes[0]) for f in (0, 10, 59)]
    assert seen == [0, 20, 118]
    engine.run("set_speed", clip_ids=[clip.id], speed="1/2")
    seen = [read_number(video.layers(engine.project, f)[0][1].planes[0]) for f in (0, 11, 200)]
    assert seen == [0, 5, 100]


@pytest.mark.parametrize(("speed", "keep", "expected"), [
    ("2", True, 440), ("1/2", True, 440), ("2", False, 880), ("1/2", False, 220),
])  # fmt: skip
def test_speed_and_pitch_of_the_sound(engine, tmp_path, speed, keep, expected):
    clip = tone(engine, tmp_path)
    engine.run("set_speed", clip_ids=[clip.id], speed=speed, keep_pitch=keep)
    sound = listen(engine.project, SAMPLE_RATE)
    assert pitch(sound) == pytest.approx(expected, rel=0.01)
    # Les raccords entre grains ne creusent ni ne gonflent le niveau.
    level = np.sqrt((sound[4800:, 0].reshape(-1, 480) ** 2).mean(axis=1))
    assert level.min() > 0.30 and level.max() < 0.40


def test_fast_sound_stays_in_sync(engine):
    engine.run("add_clip", media_id=MEDIA)
    engine.run("set_speed", clip_ids=[engine.project.clip_at(0).id], speed="3/2")
    sound = np.abs(listen(engine.project, 2 * SAMPLE_RATE + 9600)).max(axis=1)
    for beep in (1, 2, 3):
        place = int(beep / 1.5 * SAMPLE_RATE)
        found = place - 4800 + int(np.argmax(sound[place - 4800 : place + 4800] > 0.2))
        assert abs(found - place) < 0.03 * SAMPLE_RATE


def test_sound_crossfade_keeps_the_level(engine, tmp_path):
    clip = tone(engine, tmp_path)
    engine.run("split", frame=60)
    right = next(c for c in engine.project.clips if c.start == 60)
    engine.run("set_transition", clip_ids=[right.id], length=30)
    sound = listen(engine.project, 4 * SAMPLE_RATE)[:, 0]
    level = np.sqrt((sound[:182_400].reshape(-1, 4800) ** 2).mean(axis=1))
    assert level.min() > 0.33 and level.max() < 0.52
    engine.run("toggle_key", clip_ids=[clip.id], name="volume", frame=0)
    engine.run("set_look", clip_ids=[clip.id], frame=30, volume=-60)
    quiet = listen(engine.project, SAMPLE_RATE * 5 // 4)
    assert np.abs(quiet[:4000]).max() > 0.4 and np.abs(quiet[-6000:]).max() < 0.01


def test_titles_are_drawn_where_they_should_be(compositor, flats):
    flats.run("add_title", start=0, text="MOM", size=300, color="#00ff00")
    [title] = [c for c in flats.project.clips if c.title]

    def green():
        image = shot(compositor, flats.project, 5)
        rows, columns = np.nonzero((image[..., 1] > 200) & (image[..., 0] < 60))
        return rows.mean(), columns.mean(), len(rows)

    row, column, area = green()
    assert abs(row - 90) < 15 and abs(column - 160) < 8 and area > 500
    flats.run("set_look", clip_ids=[title.id], scale=0.5, y=0.25)
    row, _column, small = green()
    assert abs(row - 135) < 12 and small < area / 2
    flats.run("set_title", clip_ids=[title.id], text="", box=1, box_color="#00ff00")
    assert flats.project.source(flats.project.get_clip(title.id)).name == "Titre"


def test_title_options_change_the_drawing():
    prepare()
    plain = draw_title(Title("Été 日本"), 1080, 1.0).planes[0]
    assert plain[..., 3].max() == 255 and plain[0].max() == 0
    for options in ({"outline": 6.0}, {"shadow": 0.8}, {"box": 0.5}, {"align": "left"},
                    {"italic": True}):  # fmt: skip
        other = draw_title(Title("Été 日本\nb", **options), 1080, 1.0)
        same = draw_title(Title("Été 日本\nb"), 1080, 1.0)
        assert other.planes[0].tobytes() != same.planes[0].tobytes()
    big = draw_title(Title("Été 日本"), 1080, 2.0)
    assert big.natural == 0.5 and abs(big.size[0] - 2 * plain.shape[1]) < 20


def test_nesting_changes_nothing_on_screen(compositor, flats):
    blue = flats.project.clip_at(50)
    flats.run("set_transition", clip_ids=[blue.id], kind="dissolve", length=10)
    flats.run("set_look", clip_ids=[blue.id], scale=0.6, opacity=0.7, exposure=-0.5)
    frames = (5, 38, 42, 70)
    before = [shot(compositor, flats.project, f) for f in frames]
    flats.run("nest", clip_ids=[c.id for c in flats.project.clips])
    after = [shot(compositor, flats.project, f) for f in frames]
    assert all(np.abs(a - b).max() <= 2 for a, b in zip(before, after, strict=True))
    nested = flats.project.clip_at(0)
    flats.run("nest", clip_ids=[nested.id])  # et encore une fois
    flats.run("set_look", clip_ids=[flats.project.clip_at(0).id], saturation=0)
    gray = shot(compositor, flats.project, 5)[90, 160]
    assert gray.max() - gray.min() <= 1 and gray.max() > 50


def test_zones_reach_titles_and_sequences(compositor, flats):
    red, plain = flats.project.clip_at(5), shot(compositor, flats.project, 5)
    zone = {"x": 0.2, "width": 0.4, "soft": 0.3, "exposure": -1, "hue": 0.99, "hue_width": 0.05}
    flats.run("add_zone", clip_ids=[red.id], **zone)
    direct = shot(compositor, flats.project, 5)
    changed = np.argwhere(np.abs(direct - plain).max(axis=2) > 20)
    assert changed.min(axis=0)[1] > 160 and changed.max(axis=0)[1] < 290
    flats.undo()
    flats.run("nest", clip_ids=[red.id])
    flats.run("add_zone", clip_ids=[flats.project.clip_at(5).id], **zone)
    assert np.abs(shot(compositor, flats.project, 5) - direct).max() <= 2
    flats.undo()
    flats.run("add_title", start=0, length=40, text="MMMMMM", size=250)
    [title] = [clip for clip in flats.project.clips if clip.title]
    before = shot(compositor, flats.project, 5)
    half = {"shape": "rectangle", "x": -0.5, "width": 1, "height": 2, "soft": 0, "exposure": -3}
    flats.run("add_zone", clip_ids=[title.id], **half)
    gap = np.abs(shot(compositor, flats.project, 5) - before).max(axis=2)
    letters = before[..., 1] > 250
    assert gap[:, :158][letters[:, :158]].min() > 60 and gap[:, 162:].max() == 0
    assert gap[before[..., 1] == 0].max() == 0  # rien autour des lettres


def test_nested_sound_is_the_same(engine):
    engine.run("add_clip", media_id=MEDIA)
    before = listen(engine.project, 2 * SAMPLE_RATE)
    engine.run("nest", clip_ids=[engine.project.clip_at(0).id])
    assert np.allclose(before, listen(engine.project, 2 * SAMPLE_RATE), atol=1e-4)


def test_everything_survives_an_export(opengl, engine, tmp_path):
    engine.run("add_clip", media_id=MEDIA, length=60)
    engine.run("add_clip", media_id=MEDIA, length=60)
    first, second = engine.project.clip_at(0), engine.project.clip_at(70)
    engine.run("set_speed", clip_ids=[first.id], speed="1/2", speed_end="3/2")
    engine.run("set_transition", clip_ids=[second.id], kind="circle", length=20)
    engine.run("add_title", start=10, length=50, text="Fin", size=400)
    engine.run("nest", clip_ids=[second.id])
    output = tmp_path / "film.mkv"
    settings = Settings("mkv-ffv1", hardware=False)
    run(describe(engine.project, str(output), settings))
    exported = VideoReader(str(output))
    context = create_context()  # l'export a ouvert puis fermé le sien
    compositor = Compositor(context)
    for frame in (0, 20, 55, 90):
        picture = exported.picture_at(Fraction(frame, 30))
        expected = shot(compositor, engine.project, frame).mean()
        assert abs(expected - _seen(compositor, picture)) < 4, frame
    context.release()


def _seen(compositor, picture):
    from simplecut.core.model import Clip, Media, Project

    media = Media(3, "/a", "a", Fraction(9), True, False)
    project = Project(width=320, height=180, media=(media,), clips=(Clip(4, 3, 1, 0, 9),),
                      next_id=5)  # fmt: skip
    target = compositor.render(project, [(4, picture)], 0)
    return np.frombuffer(target.read(components=3, alignment=1), np.uint8).mean()


def test_transition_settings_change_the_picture(compositor, flats):
    blue = flats.project.clip_at(50)

    def middle(**values):
        flats.run("set_transition", clip_ids=[blue.id], length=20, **values)
        return shot(compositor, flats.project, 39)

    left = middle(kind="wipe", angle=180, soft=0)
    right = middle(kind="wipe", angle=0)
    assert left[90, 20, 0] > 250 and left[90, 300, 2] > 250  # le nouveau plan entre par la droite
    assert right[90, 20, 2] > 250 and right[90, 300, 0] > 250
    edge = lambda image: ((image[90, :, 0] > 20) & (image[90, :, 0] < 235)).sum()  # noqa: E731
    assert edge(middle(kind="wipe", soft=0.8)) > edge(right) + 40
    assert middle(kind="dip", color="#00ff00")[90, 160, 1] > 200
    late = middle(kind="wipe", angle=0, soft=0, ease=[0.9, 0, 1, 0.1])
    assert (late[90, :, 2] > 250).sum() < (right[90, :, 2] > 250).sum()
    big = middle(kind="circle", reverse=True, ease=[0, 0, 1, 1])
    assert big[90, 160, 0] > 250 and big[2, 2, 2] > 250


@pytest.mark.parametrize(
    "align, first, last", [("center", 30, 50), ("after", 40, 60), ("before", 20, 40)]
)
def test_transition_can_sit_beside_the_cut(flats, align, first, last):
    blue = flats.project.clip_at(50)
    flats.run("set_transition", clip_ids=[blue.id], kind="wipe", length=20, align=align)
    mixed = [f for f in range(80) if flats.project.mix_at(blue.track_id, f)]
    assert (mixed[0], mixed[-1] + 1) == (first, last)


def test_changing_one_setting_keeps_the_others(flats):
    blue = flats.project.clip_at(50)
    flats.run("set_transition", clip_ids=[blue.id], kind="wipe", length=12, angle=90, align="after")
    flats.run("set_transition", clip_ids=[blue.id], kind="wipe", soft=0.5)
    now = flats.project.get_clip(blue.id).transition
    assert (now.length, now.angle, now.align, now.soft) == (12, 90, "after", 0.5)
    flats.run("set_transition", clip_ids=[blue.id], kind="blur")
    now = flats.project.get_clip(blue.id).transition
    assert (now.length, now.align, now.amount) == (
        12,
        "after",
        TRANSITIONS["blur"].params["amount"],
    )


def test_transitions_of_older_projects_are_translated(flats):
    from simplecut.core.model import from_dict, to_dict

    blue = flats.project.clip_at(50)
    flats.run("set_transition", clip_ids=[blue.id], length=10)
    data = to_dict(flats.project) | {"version": 3}
    clip = next(c for c in data["sequences"][0]["clips"] if c["id"] == blue.id)
    for old, kind, angle in (("push-right", "push", 0), ("wipe-up", "wipe", 90)):
        clip["transition"] = {"kind": old, "length": 10}
        new = from_dict(data).get_clip(blue.id).transition
        assert (new.kind, new.angle, new.length) == (kind, angle, 10)
    clip["transition"] = {"kind": "white", "length": 10}
    assert from_dict(data).get_clip(blue.id).transition.color == "#ffffff"
