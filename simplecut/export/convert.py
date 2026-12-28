"""Convertir un fichier, c'est exporter un montage d'un seul clip à la taille de ce fichier."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from pathlib import Path

from ..core.commands import Engine
from ..core.model import Media, Project
from ..media.source import count_voices, probe
from .formats import Format
from .job import Settings, describe

_SOUND_FPS = 100  # un son est coupé au centième de seconde


def read(path: str) -> Media:
    """Lit la description d'un fichier à convertir."""
    engine = Engine()
    engine.run("add_media", **probe(path))
    return engine.project.media[0]


def refusal(media: Media, kind: Format) -> str:
    """Pourquoi ce fichier ne peut pas prendre ce format, ou une chaîne vide."""
    if media.is_model:
        return "un objet 3D ne se convertit pas"
    if media.is_image and not kind.images and kind.key != "webp":
        return "une photo ne se convertit qu'en photo"
    if not media.has_video and kind.encoders:
        return "ce son n'a pas d'image"
    if not media.has_audio and not kind.encoders:
        return "ce fichier n'a pas de son"
    return ""


def conversion(media: Media, output: str, settings: Settings) -> dict:
    """Tâche d'export qui convertit `media`."""
    kind = settings.kind
    settings = replace(settings, still=media.is_image and kind.images, sound=media.has_audio)
    width, height = media.width or 16, media.height or 16
    if not settings.still:  # la plupart des vidéos exigent des dimensions paires
        width, height = (max(2, side - side % 2) for side in (width, height))
    fps = media.fps or Fraction(_SOUND_FPS)
    if media.is_image or not kind.encoders:
        settings = replace(settings, fps="")
    elif not settings.fps and fps > kind.max_rate:
        settings = replace(settings, fps=str(kind.max_rate))
    # Sans passer par `set_format`, qui refuse les tailles impaires : une photo peut en avoir une.
    voices = count_voices(media.path) if media.has_audio else 2
    speakers = 8 if voices > 6 else 6 if voices > 2 else 2
    engine = Engine(replace(Project(), fps=fps, width=width, height=height, speakers=speakers))
    engine.run("add_media", **probe(media.path))
    length = 1 if media.is_image else None
    engine.run("add_clip", media_id=engine.project.media[0].id, length=length)
    return describe(engine.project, output, settings)


def output_for(source: str, folder: str, kind: Format, taken: set[str], single: bool) -> str:
    """Nom libre à côté de la source ou dans `folder`. Rien n'est jamais remplacé.

    `taken` contient les noms déjà promis à d'autres tâches. `single` : un seul fichier, même
    pour un format d'images.
    """
    path = Path(source)
    parent = Path(folder) if folder else path.parent
    names = [path.stem, *(f"{path.stem} ({n})" for n in range(2, 10_000))]
    for name in names:
        output = parent / f"{name}.{kind.extension}"
        written = output if single or not kind.images else output.with_suffix("")
        if str(output) not in taken and not written.exists():
            return str(output)
    raise OSError("Aucun nom de fichier libre")
