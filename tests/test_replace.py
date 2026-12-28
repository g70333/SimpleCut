"""Remplacement d'un plan par un autre média, sur place."""

import pytest

from simplecut.core.commands import Engine, cover
from simplecut.core.model import ProjectError


@pytest.fixture
def album():
    """Six photos dont une verticale, et deux vidéos de 1 et 20 s."""
    engine = Engine()
    for i in range(6):
        size = (3000, 4000) if i == 2 else (4000, 3000)
        photo(engine, f"{i}.jpg", *size)
    for name, seconds in (("court.mp4", 1), ("long.mp4", 20)):
        engine.run("add_media", path=f"/x/{name}", name=name, duration=seconds, has_video=True,
                   has_audio=True, width=1920, height=1080, fps="30")  # fmt: skip
    return engine


def photo(engine, name, width=4000, height=3000):
    engine.run("add_media", path=f"/x/{name}", name=name, duration=5, has_video=True,
               has_audio=False, width=width, height=height, is_image=True)  # fmt: skip
    return engine.project.media[-1].id


def test_a_picture_is_replaced_in_place(album):
    images = [m.id for m in album.project.media]
    for i, media in enumerate(images):
        album.run("add_clip", media_id=media, start=60 * i, length=30 if i == 6 else 60)
    shots = album.project.on_track(album.project.main_track.id)
    fills = cover(album.project, album.project.source(shots[2]))
    album.run("set_transition", clip_ids=[shots[2].id], kind="dissolve", length=10)
    for at, scale in ((0, fills), (59, fills * 1.08)):
        album.run("toggle_key", clip_ids=[shots[2].id], name="scale", frame=shots[2].start + at)
        album.run("set_key", clip_id=shots[2].id, name="scale", at=at, value=scale)
    shots = album.project.on_track(album.project.main_track.id)
    old = shots[2]
    album.run("replace_media", clip_id=old.id, media_id=images[0])
    new = album.project.get_clip(old.id)
    assert (new.start, new.length, new.transition) == (old.start, old.length, old.transition)
    assert new.media_id == images[0]
    fits = cover(album.project, album.project.source(new))
    assert [k.value for k in new.animation("scale").keys] == pytest.approx([fits, fits * 1.08])
    with pytest.raises(ProjectError, match="trop court"):
        album.run("replace_media", clip_id=shots[0].id, media_id=images[6])
    # Une vidéo sonore remplacée par une photo perd son son, et personne d'autre.
    long = shots[7]
    count = len(album.project.clips)
    album.run("replace_media", clip_id=long.id, media_id=images[1])
    assert len(album.project.clips) == count - 1 and not album.project.get_clip(long.id).link


def test_a_video_replaces_a_video_with_its_sound(album):
    images = [m.id for m in album.project.media]
    album.run("add_media", path="/x/b.mp4", name="b.mp4", duration=30, has_video=True,
              has_audio=True, width=1280, height=720, fps="30")  # fmt: skip
    new = album.project.media[-1].id
    album.run("add_clip", media_id=images[7], source_in=5, length=100)
    first = album.project.on_track(album.project.main_track.id)[0]
    album.run("replace_media", clip_id=first.id, media_id=new)
    assert [(c.media_id, c.source_in, c.length) for c in album.project.clips] == [(new, 0, 100)] * 2
    assert len({c.link for c in album.project.clips}) == 1
