"""Fichier projet `.scut` : une base SQLite, écrite en une seule transaction.

Si l'application plante pendant la sauvegarde, SQLite garde la version précédente intacte.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .made import is_made
from .model import Project, ProjectError, from_dict, to_dict
from .reusable import without_lost_effects

APPLICATION_ID = 0x53435554  # "SCUT"
_MEDIA = (
    "id path name duration has_video has_audio width height fps "
    "is_image is_sequence is_scene effect"
).split()
_CLIPS = (
    "id media_id track_id start length source_in link anchor look "
    "speed speed_end ramp keep_pitch animations transition title rig fill carrier sequence"
).split()
_JSON = ("look", "animations", "transition", "title", "ramp")
_TRACKS = "id kind enabled name solo strip sequence".split()


def save(
    project: Project,
    path: str | Path,
    original: str | Path | None = None,
    cover: bytes | None = None,
) -> None:
    """`original` sert aux copies de récupération : le chemin du vrai fichier projet.
    `cover` : image JPEG montrée sur l'écran d'accueil. Sans elle, l'ancienne reste."""
    path = Path(path)
    if path.exists() and path.stat().st_size:
        _check_file(path)
    data = to_dict(project)
    kept = "version", "fps", "width", "height", "speakers", "next_id", "current"
    meta = {k: data[k] for k in kept}
    meta["markers"] = json.dumps(data["markers"])
    if original:
        meta["original"] = str(original)
    folder = path.resolve().parent
    meta["luts"] = json.dumps({lut: _relative(lut, folder) for lut in project.luts})
    meta["places"] = json.dumps({place: _relative(place, folder) for place in project.places})
    meta["masters"] = json.dumps({s["id"]: s["master"] for s in data["sequences"]})
    made = project.masks | project.fillings
    meta["masks"] = json.dumps({mask: _relative(mask, folder) for mask in made})
    try:
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(f"PRAGMA application_id = {APPLICATION_ID}")
            for table in ("meta", "media", "tracks", "clips"):
                db.execute(f"DROP TABLE IF EXISTS {table}")
            db.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute(f"CREATE TABLE media ({', '.join(_MEDIA)}, relative)")
            db.execute(f"CREATE TABLE clips ({', '.join(_CLIPS)})")
            db.execute(f"CREATE TABLE tracks ({', '.join(_TRACKS)}, position)")
            db.executemany("INSERT INTO meta VALUES (?, ?)", [(k, str(v)) for k, v in meta.items()])
            db.executemany(
                f"INSERT INTO media VALUES ({', '.join('?' * (len(_MEDIA) + 1))})",
                [
                    [
                        *(json.dumps(m[k]) if k == "effect" else m[k] for k in _MEDIA),
                        _relative(m["path"], folder),
                    ]
                    for m in data["media"]
                ],
            )
            if cover:
                db.execute("DROP TABLE IF EXISTS cover")
                db.execute("CREATE TABLE cover (image BLOB NOT NULL)")
                db.execute("INSERT INTO cover VALUES (?)", (cover,))
            for sequence in data["sequences"]:
                clips = [c | {"sequence": sequence["id"]} for c in sequence["clips"]]
                tracks = [t | {"sequence": sequence["id"]} for t in sequence["tracks"]]
                db.executemany(
                    f"INSERT INTO clips VALUES ({', '.join('?' * len(_CLIPS))})",
                    [[json.dumps(c[k]) if k in _JSON else c[k] for k in _CLIPS] for c in clips],
                )
                db.executemany(
                    f"INSERT INTO tracks VALUES ({', '.join('?' * (len(_TRACKS) + 1))})",
                    [
                        [*(json.dumps(t[k]) if k == "strip" else t[k] for k in _TRACKS), i]
                        for i, t in enumerate(tracks)
                    ],
                )
    except sqlite3.Error as error:
        raise ProjectError(f"Sauvegarde impossible : {error}") from error


def load(path: str | Path) -> Project:
    return load_with_original(path)[0]


def load_with_original(path: str | Path) -> tuple[Project, str | None]:
    path = Path(path).resolve()
    _check_file(path)
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            data = {row["key"]: row["value"] for row in db.execute("SELECT * FROM meta")}
            data["markers"] = json.loads(data.get("markers", "[]"))
            luts = json.loads(data.get("luts", "{}"))
            masks = json.loads(data.get("masks", "{}"))
            places = json.loads(data.get("places", "{}"))
            masters = json.loads(data.get("masters", "{}"))
            data["media"] = [dict(row) for row in db.execute("SELECT * FROM media")]
            clips = [dict(row) for row in db.execute("SELECT * FROM clips")]
            if data.get("version") == "1":
                data["clips"] = clips
            else:
                query = "SELECT * FROM tracks ORDER BY position"
                tracks = [dict(row) for row in db.execute(query)]
                for track in tracks:
                    track["strip"] = json.loads(track.get("strip") or "{}")
                for clip in clips:
                    clip.update({k: json.loads(clip[k]) for k in _JSON if k in clip})
                    if not clip.get("rig"):
                        clip["rig"] = _lost_rig(clip)
                if data.get("version") == "2":
                    data |= {"tracks": tracks, "clips": clips}
                else:
                    data["sequences"] = [
                        {
                            "id": number,
                            "tracks": [t for t in tracks if t["sequence"] == number],
                            "master": masters.get(str(number), {}),
                            "clips": [c for c in clips if c["sequence"] == number],
                        }
                        for number in sorted({t["sequence"] for t in tracks})
                    ]
            # Si le dossier du projet a été déplacé avec ses fichiers, on les retrouve à côté.
            for media in data["media"]:
                media["path"] = _found(media["path"], media["relative"], path.parent)
                media["effect"] = json.loads(media.get("effect") or "null")
            luts = {lut: _found(lut, near, path.parent) for lut, near in luts.items()}
            masks = {mask: _found(mask, near, path.parent) for mask, near in masks.items()}
            places = {place: _found(place, near, path.parent) for place, near in places.items()}
            racks = [*masters.values(), *(t["strip"] for t in data.get("tracks", ()))]
            racks += [t["strip"] for s in data.get("sequences", ()) for t in s["tracks"]]
            racks += [c["look"] for c in clips if isinstance(c.get("look"), dict)]
            for sound in (s for rack in racks for s in rack.get("sounds", ())):
                if sound.get("file") in places:
                    sound["file"] = places[sound["file"]]
            for clip in clips:
                look = clip.get("look")
                if isinstance(look, dict):
                    for name in ("subject", "between"):
                        if look.get(name) in masks:
                            look[name] = masks[look[name]]
                    for grade in (look, *look.get("zones", ()), *look.get("nodes", ())):
                        if grade.get("lut") in luts:
                            grade["lut"] = luts[grade["lut"]]
    except (sqlite3.Error, ValueError, TypeError, KeyError) as error:
        raise ProjectError(f"Projet illisible : {error}") from error
    return without_lost_effects(from_dict(data)), data.get("original")


@dataclass(frozen=True)
class Glimpse:
    """Ce que l'écran d'accueil dit d'un projet, lu sans l'ouvrir en entier."""

    seconds: float
    cover: bytes | None
    picture: tuple[str, Fraction, bool] | None  # fichier du premier plan, instant, est une photo


def glimpse(path: str | Path) -> Glimpse:
    path = Path(path).resolve()
    _check_file(path)
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            names = {n for (n,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            fps = Fraction(db.execute("SELECT value FROM meta WHERE key = 'fps'").fetchone()[0])
            columns = {row[1] for row in db.execute("PRAGMA table_info(clips)")}
            where = "WHERE sequence = 0" if "sequence" in columns else ""
            end = db.execute(f"SELECT MAX(start + length) FROM clips {where}").fetchone()[0] or 0
            row = db.execute("SELECT image FROM cover").fetchone() if "cover" in names else None
            first = db.execute(
                "SELECT media.path, media.relative, clips.source_in, media.is_image FROM clips "
                "JOIN media ON media.id = clips.media_id WHERE media.has_video AND media.path != ''"
                " ORDER BY clips.start LIMIT 1"
            ).fetchone()
    except (sqlite3.Error, ValueError, TypeError) as error:
        raise ProjectError(f"Projet illisible : {error}") from error
    picture = None
    if first:
        file, near, moment, still = first
        picture = _found(file, near, path.parent), Fraction(moment), bool(still)
    return Glimpse(float(end / fps), row[0] if row else None, picture)


def _lost_rig(clip: dict) -> str:
    """Jusqu'à la version 1.6.1, un projet enregistré ne disait pas ce qu'est une caméra ou une
    lumière. Ni média ni titre : c'en est une, et ses réglages disent laquelle."""
    if clip["media_id"] or clip.get("title"):
        return ""
    names = {*clip["look"], *(clip.get("animations") or {})}
    aside = clip["look"].get("x", 0) and clip["look"].get("y", 0) and "lens" not in names
    return "light" if aside or any(n.startswith("light_") for n in names) else "camera"


def _found(path: str, relative: str | None, folder: Path) -> str:
    if relative and not os.path.exists(path) and (folder / relative).exists():
        return os.path.normpath(folder / relative)
    return path


def _relative(path: str, folder: Path) -> str | None:
    if is_made(path):
        return None
    try:
        return Path(os.path.relpath(path, folder)).as_posix()
    except ValueError:  # autre lecteur sous Windows
        return None


def _check_file(path: Path) -> None:
    try:
        with open(path, "rb") as file:
            header = file.read(72)
    except OSError as error:
        raise ProjectError(f"Fichier inaccessible : {error.strerror}") from error
    valid = header.startswith(b"SQLite format 3\0")
    if not valid or header[68:72] != APPLICATION_ID.to_bytes(4, "big"):
        raise ProjectError("Ce fichier n'est pas un projet SimpleCut")
