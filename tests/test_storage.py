import shutil
import sqlite3
from contextlib import closing
from dataclasses import fields

import pytest

from simplecut.core import storage
from simplecut.core.model import Clip, Media, ProjectError, Track
from simplecut.core.storage import load, load_with_original, save


def test_round_trip(engine, tmp_path):
    engine.run("add_clip", media_id=3)
    engine.run("add_clip", media_id=3, start=9, track_id=0)
    engine.run("set_look", clip_ids=[engine.project.clips[0].id], flip_h=True, x=0.1)
    engine.run("split", frame=31)
    path = tmp_path / "montage été #1.scut"
    save(engine.project, path)
    save(engine.project, path)
    assert load(path) == engine.project
    save(engine.project, tmp_path / "copie.scut", original=path)
    assert load_with_original(tmp_path / "copie.scut")[1] == str(path)


def test_moved_folder_finds_its_media(engine, video, tmp_path):
    from dataclasses import replace

    old, new = tmp_path / "ancien", tmp_path / "nouveau"
    old.mkdir()
    shutil.copy(video, old / "rush.mp4")
    media = replace(engine.project.media[0], path=str(old / "rush.mp4"))
    save(replace(engine.project, media=(media,)), old / "p.scut")
    old.rename(new)
    assert load(new / "p.scut").media[0].path == str(new / "rush.mp4")


def test_moved_folder_finds_its_color_tables(engine, tmp_path):
    old, new = tmp_path / "ancien", tmp_path / "nouveau"
    (old / "luts").mkdir(parents=True)
    (old / "luts" / "a.cube").write_text("")
    engine.run("add_clip", media_id=3)
    [clip, *_] = engine.project.clips
    (old / "luts" / "b.cube").write_text("")
    engine.run("set_look", clip_ids=[clip.id], lut=str(old / "luts" / "a.cube"))
    engine.run("add_zone", clip_ids=[clip.id], lut=str(old / "luts" / "b.cube"))
    engine.run("add_zone", clip_ids=[clip.id])
    save(engine.project, old / "a.scut")
    assert load(old / "a.scut") == engine.project
    old.rename(new)
    assert load(new / "a.scut").luts == {str(new / "luts" / n) for n in ("a.cube", "b.cube")}


def test_other_files_are_neither_opened_nor_overwritten(engine, tmp_path):
    text = tmp_path / "notes.txt"
    text.write_text("important")
    other = tmp_path / "autre.db"
    with sqlite3.connect(other) as db:
        db.execute("CREATE TABLE t (a)")
    for path in (text, other):
        before = path.read_bytes()
        with pytest.raises(ProjectError):
            load(path)
        with pytest.raises(ProjectError):
            save(engine.project, path)
        assert path.read_bytes() == before


def test_cameras_and_lights_are_kept(engine, tmp_path):
    engine.run("add_rig", kind="camera", start=0, length=50, seen=[], z=0.2)
    engine.run("add_rig", kind="light", start=0, length=50, seen=[])
    path = tmp_path / "a.scut"
    save(engine.project, path)
    assert load(path) == engine.project
    with closing(sqlite3.connect(path)) as db, db:  # comme l'écrivait la version 1.6.1
        db.execute("ALTER TABLE clips DROP COLUMN rig")
    assert load(path) == engine.project


def test_nothing_is_left_out_of_the_file():
    for kind, columns in (
        (Media, storage._MEDIA),
        (Clip, storage._CLIPS),
        (Track, storage._TRACKS),
    ):
        assert {f.name for f in fields(kind)} <= set(columns)
