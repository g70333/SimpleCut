"""Fichiers des effets enregistrés : une archive par effet, à garder ou à donner à quelqu'un.

`effet.json` dit ce que contient l'effet, `fichiers/` garde ses images, vidéos, sons et tables de
couleurs, `apercu/` de petites images pour le montrer. Une archive a pu être faite par quelqu'un
d'autre : elle ne peut ni choisir où l'on écrit, ni désigner un fichier de ce PC.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import secrets
import shutil
import sys
import zipfile
from contextlib import redirect_stdout
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ..core import reusable
from ..core.model import Clip, Media, ProjectError, Track
from ..server.tasks import repath
from ..speech.transcript import data_folder

SUFFIX = ".scfx"
_ABOUT, _FILES, _SHOTS = "effet.json", "fichiers/", "apercu/"
_FILE = re.compile(r"fichiers/\d{1,4}(\.[a-z0-9]{1,8})?")
_SHOT = re.compile(r"apercu/\d{2}\.jpg")
_MOST_ABOUT = 32 << 20  # octets
_MOST_FILES = 8 << 30
_COUNT = 24  # images de l'aperçu
_SHORT = 180  # leur petit côté


@dataclass(frozen=True)
class Saved:
    """Un effet de la bibliothèque, sans son contenu."""

    path: str
    changed: float
    source: str  # le même numéro après une mise à jour
    slot: bool  # il montre la vidéo sur laquelle on le pose
    seconds: float
    shots: tuple[bytes, ...]  # JPEG

    @property
    def name(self) -> str:
        return Path(self.path).stem


def folder() -> Path:
    return data_folder() / "effects"


def place(name: str) -> Path:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", name).strip(" .")
    if not name:
        raise ProjectError("Donner un nom à l'effet")
    return folder() / (name + SUFFIX)


def new_source() -> str:
    return secrets.token_hex(16)


def _failed(error: Exception) -> ProjectError:
    reason = getattr(error, "strerror", None) or error
    return ProjectError(f"Effet illisible : {reason}")


def _about(archive: zipfile.ZipFile) -> dict[str, Any]:
    if archive.getinfo(_ABOUT).file_size > _MOST_ABOUT:
        raise ProjectError("Effet illisible : sa description est trop longue")
    about = json.loads(archive.read(_ABOUT))
    if not isinstance(about, dict):
        raise ProjectError("Effet illisible")
    return about


_BROKEN = (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile, NotImplementedError,
           RuntimeError, EOFError, AttributeError)  # fmt: skip


def glance(path: str | Path) -> Saved:
    """De quoi montrer un effet dans la liste."""
    try:
        changed = os.path.getmtime(path)
        with zipfile.ZipFile(path) as archive:
            about = _about(archive)
            names = sorted(filter(_SHOT.fullmatch, archive.namelist()))[:_COUNT]
            small = [n for n in names if archive.getinfo(n).file_size < 1 << 20]
            shots = tuple(archive.read(name) for name in small)
        return Saved(str(path), changed, str(about["recipe"]["source"]), bool(about["slot"]),
                     float(about["seconds"]), shots)  # fmt: skip
    except _BROKEN as error:
        raise _failed(error) from error


def listed() -> list[Path]:
    try:
        return sorted(folder().glob(f"*{SUFFIX}"), key=lambda p: p.stem.casefold())
    except OSError:
        return []


def find(source: str) -> Path | None:
    """Le fichier de l'effet qui porte ce numéro."""
    for path in listed():
        try:
            with zipfile.ZipFile(path) as archive:
                if source and _about(archive)["recipe"]["source"] == source:
                    return path
        except (*_BROKEN, ProjectError):
            continue
    return None


# --- Lire


def read(path: str | Path) -> dict[str, Any]:
    """Le contenu d'un effet, prêt pour la commande `add_effect`. Ses fichiers sont posés dans un
    dossier de SimpleCut, où chacun n'est qu'une fois."""
    try:
        with zipfile.ZipFile(path) as archive:
            about = _about(archive)
            known: dict[str, str] = {}

            def out(name: str) -> str:
                if not isinstance(name, str) or not _FILE.fullmatch(name):
                    raise ProjectError("Effet illisible : il désigne un fichier hors de lui-même")
                if name not in known:
                    known[name] = _taken_out(archive, name)
                return known[name]

            project = repath(about["project"], out)
        content = {k: about[k] for k in ("version", "root", "recipe")} | {"project": project}
    except _BROKEN as error:
        raise _failed(error) from error
    reusable.read(content)
    return content


def _taken_out(archive: zipfile.ZipFile, name: str) -> str:
    if sum(i.file_size for i in archive.infolist()) > _MOST_FILES:
        raise ProjectError("Effet trop lourd : plus de 8 Go")
    target = folder() / "files"
    target.mkdir(parents=True, exist_ok=True)
    partial, digest = target / f"{os.getpid()}-{secrets.token_hex(4)}.part", hashlib.sha256()
    try:
        with archive.open(name) as source, open(partial, "wb") as file:
            while block := source.read(1 << 20):
                digest.update(block)
                file.write(block)
        found = target / (digest.hexdigest()[:32] + Path(name).suffix)
        if found.exists():
            partial.unlink()
        else:
            os.replace(partial, found)
    finally:
        partial.unlink(missing_ok=True)
    return str(found)


# --- Écrire


def write(content: dict[str, Any], path: str | Path, shots: list[bytes] = ()) -> None:
    """Range un effet et ses fichiers dans une archive."""
    known: dict[str, str] = {}

    def inside(file: str) -> str:
        if file not in known:
            if not os.path.isfile(file):
                raise ProjectError(f"Fichier introuvable : {file}")
            kind = Path(file).suffix.lower()
            if kind == ".gltf":
                raise ProjectError(
                    "Un objet .gltf dépend d'autres fichiers : l'enregistrer en .glb"
                )
            kind = kind if re.fullmatch(r"\.[a-z0-9]{1,8}", kind) else ""
            known[file] = f"{_FILES}{len(known) + 1}{kind}"
        return known[file]

    small, root, recipe = reusable.read(content)
    scene = small.opened(root)
    about = {k: content[k] for k in ("version", "root", "recipe")}
    about |= {"slot": reusable.has_slot(scene), "seconds": float(scene.duration / small.fps)}
    about["project"] = repath(content["project"], inside)
    path = Path(path)
    partial = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED) as archive:
            archive.writestr(_ABOUT, json.dumps(about, ensure_ascii=False), zipfile.ZIP_DEFLATED)
            for index, shot in enumerate(shots[:_COUNT]):
                archive.writestr(f"{_SHOTS}{index:02d}.jpg", shot)
            for file, name in known.items():
                archive.write(file, name)
        os.replace(partial, path)
    except OSError as error:
        raise ProjectError(f"Enregistrement impossible : {error.strerror or error}") from error
    finally:
        partial.unlink(missing_ok=True)


def bring(path: str | Path) -> Path:
    """Ajoute à la bibliothèque un effet reçu. S'il y était déjà, celui-ci le remplace."""
    source = glance(path).source
    read(path)
    target = find(source) or free(Path(path).stem)
    _copy(path, target)
    return target


def free(name: str) -> Path:
    target, rank = place(name), 2
    while target.exists():
        target, rank = place(f"{name} {rank}"), rank + 1
    return target


def give(path: str | Path, target: str | Path) -> None:
    _copy(path, Path(target))


def _copy(path: str | Path, target: Path) -> None:
    if target.exists() and os.path.samefile(path, target):
        return
    partial = target.with_name(f"{target.name}.{os.getpid()}.part")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, partial)
        os.replace(partial, target)
    except OSError as error:
        raise ProjectError(f"Copie impossible : {error.strerror or error}") from error
    finally:
        partial.unlink(missing_ok=True)


def rename(path: str | Path, name: str) -> Path:
    target = place(name)
    if target.exists() and not os.path.samefile(path, target):
        raise ProjectError("Un effet porte déjà ce nom")
    try:
        os.replace(path, target)
    except OSError as error:
        raise ProjectError(f"Impossible de renommer : {error.strerror or error}") from error
    return target


# --- Aperçu


def _landscape(size: tuple[int, int]):
    """Un paysage dessiné : l'aperçu ne montre jamais la vidéo de la personne."""
    from PIL import Image, ImageDraw

    width, height = size
    column = Image.new("RGB", (1, height))
    for y in range(height):
        part = y / height
        column.putpixel((0, y), tuple(round(a + (b - a) * part) for a, b in
                                      ((58, 236), (92, 178), (140, 132))))  # fmt: skip
    image = column.resize(size)
    draw, unit = ImageDraw.Draw(image), min(width, height)
    x, y, sun = width * 0.66, height * 0.42, unit * 0.1
    draw.ellipse((x - sun, y - sun, x + sun, y + sun), fill=(255, 236, 190))
    for base, tall, color in ((0.62, 0.2, (88, 92, 122)), (0.76, 0.14, (56, 66, 88)),
                              (0.9, 0.08, (30, 38, 52))):  # fmt: skip
        points = [(0, height)]
        for i in range(9):
            up = (0.35, 1.0, 0.5, 0.85, 0.2, 0.7, 1.0, 0.4, 0.75)[(i * 5 + round(base * 10)) % 9]
            points.append((width * i / 8, height * (base - tall * up)))
        draw.polygon([*points, (width, height)], fill=color)
    return image


def shots(content: dict[str, Any], picture: Path) -> list[bytes]:
    """De petites images de l'effet, du début à la fin. `picture` : où dessiner le paysage."""
    from fractions import Fraction

    from PIL import Image

    from ..export.job import create_context
    from ..media import title
    from ..media.timeline import TimelineVideo
    from ..render.compositor import Compositor, scene_at

    small, root, _recipe = reusable.read(content)
    size = small.width, small.height
    share = _SHORT / min(size)
    shown = max(2, round(size[0] * share)), max(2, round(size[1] * share))
    _landscape((shown[0] * 4, shown[1] * 4)).save(picture)
    first, total = small.next_id, small.opened(root).duration
    media = Media(first, str(picture), "Paysage", Fraction(5), True, False, shown[0] * 4,
                  shown[1] * 4, is_image=True)  # fmt: skip
    scene = replace(
        small,
        media=(*small.media, media),
        tracks=(Track(first + 1, "video"), Track(first + 2, "video"), Track(first + 3, "audio")),
        clips=(
            Clip(first + 4, first, first + 1, 0, total),
            Clip(first + 5, root, first + 2, 0, total, fill=first),
        ),
        next_id=first + 6,
    )
    if reusable.has_slot(small.opened(root)):
        scene = replace(scene, clips=scene.clips[1:])
    title.prepare()
    context = create_context()
    video, found = TimelineVideo(sharpness=share), []
    try:
        compositor = Compositor(context)
        for index in range(min(_COUNT, total)):
            frame = index * total // min(_COUNT, total)
            layers = video.layers(scene, frame)
            target = compositor.draw(scene_at(scene, layers, frame), shown, False, False,
                                     (0, 0, *shown))  # fmt: skip
            data = target.read(components=3, alignment=1)
            file = io.BytesIO()
            Image.frombytes("RGB", shown, data).save(file, "JPEG", quality=82)
            found.append(file.getvalue())
    finally:
        video.close()
        context.release()
    return found


def keep(content: dict[str, Any], path: str | Path) -> str:
    """Enregistre un effet avec son aperçu. Sans carte graphique, il n'a pas d'aperçu."""
    picture = folder() / f"{os.getpid()}.png"
    picture.parent.mkdir(parents=True, exist_ok=True)
    try:
        found = shots(content, picture)
    except Exception:  # l'effet compte plus que son aperçu
        found = []
    finally:
        picture.unlink(missing_ok=True)
    write(content, path, found)
    return str(path)


def run_task(path: str) -> int:
    """Utilisé par l'application : un seul message JSON, à la fin."""
    channel = sys.stdout
    try:
        with open(path, encoding="utf-8") as file:
            job = json.load(file)
        with redirect_stdout(sys.stderr):
            message = {"kept": keep(job["content"], job["path"])}
    except Exception as error:
        message = {"error": str(error) or type(error).__name__}
    channel.write(json.dumps(message) + "\n")
    channel.flush()
    return int("error" in message)
