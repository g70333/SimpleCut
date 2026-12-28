"""Détoure un sujet sans fond vert : un modèle dit, image par image, où il se trouve.

Le résultat est une vidéo en gris, le masque, gardée sur le disque et lue en même temps que le
fichier d'origine : blanc pour le sujet, noir pour le décor. Elle a les mêmes instants que lui. Hors
des passages analysés elle est blanche, et l'image reste donc entière.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Callable, Iterable, Iterator
from contextlib import redirect_stdout
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from ..core.model import VIDEO, Clip, Project, ProjectError
from ..media.source import VideoReader, small_rgb
from ..media.timed import TimedVideo, gray_frame
from ..speech.transcript import data_folder
from . import engine
from .engine import SIDE, Predict

_FORMAT = 1
_LONGEST = 1920  # côté d'un masque, au plus
_MARGIN = Fraction(1)  # secondes analysées de chaque côté, pour rallonger un peu un clip ensuite
_QUALITY = 12
_STILL = 5  # écart de luminosité en dessous duquel rien n'a bougé
_CELL = 4  # pixels du masque, pour juger de ce mouvement sans voir le bruit
Span = tuple[Fraction, Fraction]


def check(project: Project, clip: Clip) -> None:
    media = None if clip.made else project.source(clip)
    if media is None or not media.has_video or project.get_track(clip.track_id).kind != VIDEO:
        raise ProjectError("Seul un clip vidéo ou une photo peut être détouré")
    if media.is_model:
        raise ProjectError("Un objet 3D n'a pas de fond : il n'y a rien à détourer")
    if media.is_sequence:
        raise ProjectError("Une séquence ne se détoure pas : l'ouvrir, et détourer ses clips")


def passages(project: Project, clips: Iterable[Clip]) -> dict[str, list[Span]]:
    """Ce qu'il faut analyser dans chaque fichier pour détourer ces clips."""
    found: dict[str, list[Span]] = {}
    for clip in clips:
        check(project, clip)
        media = project.source(clip)
        if media.is_image:
            found[media.path] = [(Fraction(0), Fraction(0))]
            continue
        first, last = (clip.source_time(f, project.fps) for f in (clip.start, clip.end))
        span = max(Fraction(0), first - _MARGIN), min(media.duration, last + _MARGIN)
        found.setdefault(media.path, []).append(span)
    return {path: _joined(spans) for path, spans in found.items()}


def _joined(spans: list[Span]) -> list[Span]:
    result: list[Span] = []
    for first, last in sorted(spans):
        if result and first <= result[-1][1]:
            result[-1] = result[-1][0], max(last, result[-1][1])
        else:
            result.append((first, last))
    return result


def place(path: str, spans: list[Span], model: str) -> Path:
    """Où se range le masque de ces passages. Un fichier modifié en a un autre."""
    try:
        state = os.stat(path)
    except OSError as error:
        raise ProjectError(f"Fichier source introuvable : {path}") from error
    times = [[str(first), str(last)] for first, last in spans]
    parts = [os.path.abspath(path), state.st_size, state.st_mtime_ns, model, times, _FORMAT]
    name = hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:32]
    return data_folder() / "masks" / f"{name}.mp4"


# --- Calcul


def isolate(
    path: str,
    spans: list[Span],
    model: str,
    predict: Callable[[], Predict],
    progress: Callable[[float], None] = lambda part: None,
) -> str:
    """Fait le masque d'un fichier, s'il ne l'est pas déjà, et dit où il est. `predict` donne le
    modèle, seulement s'il faut calculer."""
    target = place(path, spans, model)
    if target.exists():
        return str(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(f".{os.getpid()}.mp4")
    try:
        reader = VideoReader(path)
        try:
            _write(partial, reader, spans, predict(), progress)
        finally:
            reader.close()
        os.replace(partial, target)
    except av.error.FFmpegError as error:
        raise ProjectError(f"Lecture impossible : {error.strerror or error}") from error
    finally:
        partial.unlink(missing_ok=True)
    return str(target)


def _write(target: Path, reader: VideoReader, spans, predict: Predict, progress) -> None:
    total = float(sum(last - first for first, last in spans)) or 1.0
    passed, writer = 0.0, None
    try:
        for first, last in spans:
            for time, mask in _steady(_masks(reader, first, last, predict)):
                if writer is None:
                    size = mask.shape[1], mask.shape[0]
                    writer = TimedVideo(str(target), size, _QUALITY, gop=30)
                    blank = np.full(mask.shape, 255, np.uint8)
                    if time > 0:
                        writer.put(Fraction(0), gray_frame(blank))
                writer.put(time, gray_frame(blank if mask is None else mask))
                progress(min(1.0, (passed + float(max(first, min(time, last)) - first)) / total))
            passed += float(last - first)
        if writer is None:
            raise ProjectError("Aucune image lisible dans ce fichier")
        writer.finish()
    finally:
        if writer:
            writer.close()


def _gray(image: np.ndarray) -> av.VideoFrame:
    return av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="gray")


# Instant, masque, et luminosité de l'image à la taille du masque, réduite
Seen = tuple[Fraction, np.ndarray | None, np.ndarray | None]


def _masks(
    reader: VideoReader, first: Fraction, last: Fraction, predict: Predict
) -> Iterator[Seen]:
    known = mask = None
    for time, frame in reader.frames(first, last):
        if frame is None:  # première image d'après le passage
            yield time, None, None
            return
        factor = min(1.0, _LONGEST / max(frame.width, frame.height))
        width, height = (max(2, round(n * factor / 2) * 2) for n in (frame.width, frame.height))
        turns = round(frame.rotation / 90) % 4
        small = small_rgb(frame, SIDE, SIDE, interpolation="AREA")
        if known is None or not np.array_equal(small, known):  # un jeu répète souvent une image
            found = predict(np.ascontiguousarray(np.rot90(small, turns)))
            found = np.rot90((found * 255 + 0.5).astype(np.uint8), -turns)
            mask = _gray(found).reformat(width, height, interpolation="BICUBIC").to_ndarray()
            known = small
        rows, columns = height // _CELL, width // _CELL
        light = frame.reformat(columns, rows, "gray", interpolation="AREA").to_ndarray()
        yield time, mask, light.astype(np.int16)


def _steady(masks: Iterator[Seen]) -> Iterator[tuple[Fraction, np.ndarray | None]]:
    """Retire les sursauts d'une seule image, là où rien ne bouge."""
    before: Seen | None = None
    here = next(masks, None)
    while here is not None:
        after = next(masks, None)
        near = [one for one in (before, after) if one is not None and one[1] is not None]
        time, mask, light = here
        if len(near) == 2 and mask is not None:
            (_, a, dark), (_, b, clear) = near
            still = np.maximum(abs(light - dark), abs(light - clear)) < _STILL
            still = still.repeat(_CELL, axis=0).repeat(_CELL, axis=1)
            rows, columns = still.shape
            inside = mask[:rows, :columns]
            a, b = a[:rows, :columns], b[:rows, :columns]
            middle = np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), inside))
            mask = mask.copy()
            mask[:rows, :columns] = np.where(still, middle, inside)
        yield time, mask
        before, here = here, after


# --- Dans un autre processus


def job(project: Project, clips: Iterable[Clip], model: str, device: str = "auto") -> dict:
    files = [
        {"path": path, "spans": [[str(a), str(b)] for a, b in spans]}
        for path, spans in passages(project, clips).items()
    ]
    return {"files": files, "model": model, "device": device}


def run_task(path: str) -> int:
    """Utilisé par l'application : installe puis détoure, avec un message JSON par ligne."""
    channel = sys.stdout
    last = None

    def send(**message) -> None:
        channel.write(json.dumps(message) + "\n")
        channel.flush()

    def follow(step: str, percent: int) -> None:
        nonlocal last
        if (step, percent) != last:
            last = step, percent
            send(step=step, percent=percent)

    try:
        with open(path, encoding="utf-8") as file:
            task = json.load(file)
        files = [
            (one["path"], [(Fraction(a), Fraction(b)) for a, b in one["spans"]])
            for one in task["files"]
        ]
        with redirect_stdout(sys.stderr):  # rien d'autre que nos messages ne passe par là
            masks = isolate_all(files, task["model"], follow, task["device"])
        send(masks=masks)
    except Exception as error:  # tout doit remonter à l'interface
        send(error=str(error) or type(error).__name__)
        return 1
    return 0


def isolate_all(
    files: list[tuple[str, list[Span]]],
    model: str,
    progress: Callable[[str, int], None] = lambda step, percent: None,
    device: str = "auto",
) -> dict[str, str]:
    """Masque de chaque fichier, après avoir installé ce qui manque."""
    if model not in engine.MODELS:
        raise ProjectError(f"Précision inconnue : {model}. Choix : {', '.join(engine.MODELS)}")
    loaded: list[Predict] = []

    def predict() -> Predict:
        if not loaded:
            engine.prepare(model, progress)
            progress("start", -1)
            loaded.append(engine.load(model, device))
        return loaded[0]

    weights = [float(sum(b - a for a, b in spans)) or 0.1 for _path, spans in files]
    result, done = {}, 0.0
    for (path, spans), weight in zip(files, weights, strict=True):

        def told(part: float, done: float = done, weight: float = weight) -> None:
            progress("subject", int(100 * (done + part * weight) / sum(weights)))

        result[path] = isolate(path, spans, model, predict, told)
        done += weight
    return result
