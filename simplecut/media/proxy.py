"""Proxies : des copies légères des vidéos lourdes, dont seul l'aperçu se sert.

Elles ont les mêmes instants que l'original et les mêmes couleurs. L'export lit toujours l'original.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import av

from ..core.model import Media, ProjectError
from .source import Picture, VideoReader, has_alpha, hdr_transfer, small_yuv, turned
from .timed import TimedVideo

SHORT = 540  # petit côté d'un proxy, en pixels
HEAVY = 1440  # petit côté au-delà duquel un proxy est conseillé
_FORMAT = 2
_QUALITY = 20


@dataclass(frozen=True, slots=True)
class About:
    """Ce que la copie ne dit pas elle-même de l'original."""

    matrix: str
    full_range: bool
    transfer: str
    rotation: int
    pixel_aspect: float


def suits(media: Media) -> bool:
    """Vrai si un proxy de ce média aurait un sens."""
    if not media.has_video or media.is_image or media.is_sequence:
        return False
    return min(media.width or 0, media.height or 0) > SHORT


def place(path: str) -> Path:
    from ..speech.transcript import data_folder

    state = os.stat(path)
    parts = [os.path.abspath(path), state.st_size, state.st_mtime_ns, SHORT, _FORMAT]
    name = hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:32]
    return data_folder() / "proxies" / f"{name}.mp4"


def find(path: str) -> str | None:
    """Proxy déjà fait de ce fichier, s'il n'a pas changé depuis."""
    try:
        target = place(path)
    except OSError:
        return None
    return str(target) if target.exists() and target.with_suffix(".json").exists() else None


def remove(path: str) -> None:
    if found := find(path):
        Path(found).with_suffix(".json").unlink(missing_ok=True)
        try:
            os.unlink(found)
        except OSError:  # Windows garde un fichier encore ouvert : sans son texte, il ne sert plus
            pass


def make(
    path: str,
    seconds,
    progress: Callable[[float], None] = lambda part: None,
    target: Path | None = None,
) -> str:
    """Fabrique le proxy d'une vidéo de cette durée, et dit où il est : à sa place habituelle, ou
    à `target`."""
    if not target and (known := find(path)):
        return known
    try:
        target = target or place(path)
    except OSError as error:
        raise ProjectError(f"Fichier source introuvable : {path}") from error
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(f".{os.getpid()}.mp4")
    writer = reader = None
    try:
        reader = VideoReader(path)
        for time, frame in reader.frames(0, seconds):
            if frame is None:
                break
            if writer is None:
                if has_alpha(frame):
                    raise ProjectError("Une vidéo transparente ne peut pas avoir de proxy")
                scale = min(1.0, SHORT / min(frame.width, frame.height))
                size = tuple(max(2, round(n * scale / 2) * 2) for n in (frame.width, frame.height))
                hdr = frame.color_trc if hdr_transfer(frame) else 0
                writer = TimedVideo(str(partial), size, _QUALITY, gop=12, hdr=hdr)
                about = _describe(reader, frame, size)
                if time > 0:  # l'image peut commencer après le son
                    writer.put(0 * time, small_yuv(frame, *size)[0])
            writer.put(time, small_yuv(frame, *size)[0])
            progress(min(1.0, float(time / seconds)))
        if writer is None:
            raise ProjectError("Aucune image lisible dans ce fichier")
        writer.finish()
        writer.close()
        target.with_suffix(".json").write_text(json.dumps(asdict(about)), encoding="utf-8")
        os.replace(partial, target)
    except av.error.FFmpegError as error:
        raise ProjectError(f"Lecture impossible : {error.strerror or error}") from error
    finally:
        if reader:
            reader.close()
        if writer:
            writer.close()
        partial.unlink(missing_ok=True)
    return str(target)


def _describe(reader: VideoReader, frame, size: tuple[int, int]) -> About:
    _small, colors = small_yuv(frame, *size)
    # Les dimensions sont arrondies : la forme exacte de l'image passe par celle de ses pixels.
    aspect = reader.pixel_aspect(frame) * (frame.width / frame.height) / (size[0] / size[1])
    return About(**colors, rotation=turned(frame), pixel_aspect=aspect)


class ProxyReader(VideoReader):
    """Lit un proxy comme s'il était l'original."""

    def __init__(self, path: str):
        try:
            text = Path(path).with_suffix(".json").read_text(encoding="utf-8")
            self._about = asdict(About(**json.loads(text)))
        except (ValueError, TypeError) as error:
            raise OSError("Proxy abîmé") from error
        super().__init__(path)

    def _convert(self, frame) -> Picture:
        return replace(super()._convert(frame), **self._about)


# --- Dans un autre processus


def run_task(path: str) -> int:
    """Utilisé par l'application : fabrique un proxy, avec un message JSON par ligne."""
    from fractions import Fraction

    told = -1

    def send(**message) -> None:
        sys.stdout.write(json.dumps(message) + "\n")
        sys.stdout.flush()

    def progress(part: float) -> None:
        nonlocal told
        if int(100 * part) != told:
            told = int(100 * part)
            send(percent=told)

    try:
        with open(path, encoding="utf-8") as file:
            task = json.load(file)
        target = Path(task["target"]) if "target" in task else None
        send(proxy=make(task["path"], Fraction(task["seconds"]), progress, target))
    except Exception as error:  # tout doit remonter à l'interface
        send(error=str(error) or type(error).__name__)
        return 1
    return 0
