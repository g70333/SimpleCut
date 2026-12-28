"""Images intermédiaires : un ralenti qui montre du nouveau à chaque image, au lieu de se répéter.

Chacune se calcule entre deux vraies images du fichier, qui se suivent. Le résultat est une vidéo
gardée sur le disque, avec une image pour chaque instant que montre le clip. Le montage la lit à la
place du fichier d'origine dans les passages lents, et lui seul ailleurs.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing, redirect_stdout
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import av
import numpy as np

from ..core.model import VIDEO, Clip, Project, ProjectError
from .source import _TOLERANCE, Picture, VideoReader, has_alpha, small_yuv, turned
from .timed import TimedVideo, gray_frame

_FORMAT = 1
_LONGEST = 3840, 1920  # plus grand côté des images calculées, puis si la mémoire manque
_QUALITY = 14
_ALIGN = 64  # les côtés que lit le modèle en sont des multiples
_NEAR = Fraction(1, 50)  # part d'un intervalle en dessous de laquelle une vraie image convient
_TWINS = 2  # images identiques qu'un jeu ou un écran répète entre deux nouvelles
_SAME, _CUT = 2, 25  # écarts de luminosité, sur 255 : le plus grand, et le moyen
_CELL = 4  # pixels, pour juger de ces écarts

# Poids du rouge et du bleu dans la lumière. Les mêmes à l'aller et au retour : ils n'ont pas à être
# ceux du fichier.
_RED, _BLUE = 0.2126, 0.0722

# Les instants d'un passage lent, dans le fichier. Le dernier n'est que sa fin.
Run = list[Fraction]
# De deux images RVB, de 0 à 1 et rangées par couleur, à celle qui est à cette part du chemin
Blend = Callable[[np.ndarray, np.ndarray, float], np.ndarray]


def suits(project: Project, clip: Clip) -> bool:
    """Vrai si ce clip montre plusieurs fois de suite la même image de son fichier."""
    if clip.made or clip.rig or project.get_track(clip.track_id).kind != VIDEO:
        return False
    media = project.source(clip)
    if not media.has_video or media.is_image or media.is_sequence or media.is_made:
        return False
    lowest = min((p.speed for p in clip.ramp), default=min(clip.speed, clip.speed_end))
    return bool(media.fps) and _repeats(lowest * media.fps / project.fps)


def _repeats(pictures: Fraction) -> bool:
    return 0 < pictures < Fraction(999, 1000)


def runs(project: Project, clip: Clip) -> list[Run]:
    """Les passages lents d'un clip, transitions comprises."""
    media, fps = project.source(clip), project.fps
    enter, after = project.mix_into(clip), project.neighbours(clip)[1]
    leave = project.mix_into(after) if after else None
    first = min(clip.start, int(enter.start)) if enter else clip.start
    last = max(clip.end, int(leave.end)) if leave else clip.end
    times = [min(media.duration, clip.seen_time(f, fps)) for f in range(first, last + 1)]
    found: list[Run] = []
    slow = False
    for here, following in zip(times, times[1:], strict=False):
        before, slow = slow, _repeats((following - here) * media.fps)
        if slow and not before:
            found.append([here])
        if slow:
            found[-1].append(following)
    return found


def place(path: str, passages: list[Run]) -> Path:
    """Où se range la vidéo de ces instants. Un fichier modifié en a une autre."""
    from ..speech.transcript import data_folder

    try:
        state = os.stat(path)
    except OSError as error:
        raise ProjectError(f"Fichier source introuvable : {path}") from error
    times = [[str(time) for time in run] for run in passages]
    parts = [os.path.abspath(path), state.st_size, state.st_mtime_ns, times, _FORMAT]
    name = hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:32]
    return data_folder() / "between" / f"{name}.mp4"


def current(project: Project, clip: Clip) -> bool:
    """Vrai si les images déjà calculées sont encore celles que montre le clip."""
    look = clip.look
    wanted = [time for run in runs(project, clip) for time in run[:-1]]
    return all(_holds(path, wanted) for path in (look.between, look.subject) if path)


def _holds(path: str, wanted: Run) -> bool:
    try:
        known = _instants(path, os.stat(path).st_mtime_ns)
    except (OSError, av.error.FFmpegError, IndexError):
        return False
    if not len(known) or not wanted:
        return not wanted
    times = np.array([float(time) for time in wanted])
    after = np.searchsorted(known, times).clip(1, max(1, len(known) - 1))
    near = np.minimum(abs(known[after - 1] - times), abs(known[after % len(known)] - times))
    return bool((near < float(_TOLERANCE)).all())


@lru_cache(64)
def _instants(path: str, _changed: int) -> np.ndarray:
    with av.open("file:" + path, options={"protocol_whitelist": "file"}) as container:
        stream = container.streams.video[0]
        times = [p.pts for p in container.demux(stream) if p.pts is not None]
        return np.sort(np.array(times, np.float64)) * float(stream.time_base)


class BetweenReader(VideoReader):
    """Lit ces images comme si elles étaient dans le fichier d'origine."""

    def __init__(self, path: str, source: str):
        super().__init__(path)
        try:
            about = json.loads(self._container.metadata["comment"])
            spans = [(Fraction(a), Fraction(b)) for a, b in about.pop("spans")]
            # Collés sur un autre clip, ces réglages ne lui montrent pas l'image du premier.
            self._spans = spans if about.pop("size") == os.path.getsize(source) else []
            self._about = about
        except (KeyError, ValueError, TypeError) as error:
            raise OSError("Images intermédiaires abîmées") from error

    def holds(self, time: Fraction) -> bool:
        return any(first - _TOLERANCE <= time < last for first, last in self._spans)

    def _convert(self, frame) -> Picture:
        return replace(super()._convert(frame), **self._about)


# --- Calcul


class _Colors:
    """Les images d'une vidéo, telles que le modèle les lit et les rend."""

    def __init__(self, longest: int):
        self._longest = longest
        self.about: dict = {}

    def plain(self, frame) -> av.VideoFrame:
        factor = min(1.0, self._longest / max(frame.width, frame.height))
        size = [max(2, round(n * factor / 2) * 2) for n in (frame.width, frame.height)]
        same = size == [frame.width, frame.height]
        yuv, colors = small_yuv(frame, *(() if same else size))
        if not self.about:
            self.about = colors | {"rotation": turned(frame)}
        return yuv

    def read(self, yuv) -> np.ndarray:
        # Sans FFmpeg, dont l'arrondi assombrirait ces images : le ralenti clignoterait.
        shift, dark, light, color, dtype, _kind = self._scale()
        levels = [
            np.frombuffer(p, dtype).reshape(p.height, -1)[:, : p.width].astype(np.float32)
            for p in yuv.planes
        ]
        gray = (levels[0] - dark) / light
        blue, red = ((c - shift).repeat(2, 0).repeat(2, 1) / color for c in levels[1:])
        r, b = gray + 2 * (1 - _RED) * red, gray + 2 * (1 - _BLUE) * blue
        return np.stack([r, (gray - _RED * r - _BLUE * b) / (1 - _RED - _BLUE), b]).clip(0, 1)

    def write(self, picture: np.ndarray) -> av.VideoFrame:
        shift, dark, light, color, dtype, kind = self._scale()
        r, g, b = picture.clip(0, 1)
        gray = _RED * r + (1 - _RED - _BLUE) * g + _BLUE * b
        planes = [gray * light + dark]
        for one, weight in ((b, _BLUE), (r, _RED)):
            wide = (one - gray) / (2 * (1 - weight))
            planes.append(
                (wide[::2, ::2] + wide[1::2, ::2] + wide[::2, 1::2] + wide[1::2, 1::2])
                * (color / 4) + shift
            )  # fmt: skip
        frame = av.VideoFrame(gray.shape[1], gray.shape[0], kind)
        for plane, data in zip(frame.planes, planes, strict=True):
            room = np.zeros((plane.height, plane.line_size // np.dtype(dtype).itemsize), dtype)
            room[:, : plane.width] = data + 0.5
            plane.update(room)
        return frame

    def _scale(self) -> tuple:
        """Milieu des couleurs, noir, étendue de la lumière et des couleurs, et comment les lire."""
        deep = bool(self.about["transfer"])
        unit = 4 if deep else 1
        dark, light, color = (
            (0, 256 - 1 / unit, 256 - 1 / unit) if self.about["full_range"] else (16, 219, 224)
        )
        kind = (np.uint16, "yuv420p10le") if deep else (np.uint8, "yuv420p")
        return 128 * unit, dark * unit, light * unit, color * unit, *kind


class _Levels:
    """Le masque d'un sujet détouré : des niveaux de gris, écrits tels quels."""

    about: dict = {"transfer": ""}

    def plain(self, frame) -> av.VideoFrame:
        return frame

    def read(self, frame) -> np.ndarray:
        data = np.frombuffer(frame.planes[0], np.uint8).reshape(frame.height, -1)
        return np.repeat(data[None, :, : frame.width], 3, axis=0) / np.float32(255)

    def write(self, picture: np.ndarray) -> av.VideoFrame:
        return gray_frame((picture.mean(axis=0).clip(0, 1) * 255 + 0.5).astype(np.uint8))


# Instant, image, et sa luminosité réduite
Seen = tuple[Fraction, av.VideoFrame, np.ndarray]


def _pairs(frames: Iterator) -> Iterator[tuple[Seen, Seen | None]]:
    """Deux images qui se suivent, et entre lesquelles calculer. Une seule s'il ne faut pas : rien
    ne bouge, le plan change, ou le fichier s'arrête."""

    def seen() -> Iterator[Seen]:
        for time, frame in frames:
            if frame is not None:
                size = max(1, frame.width // _CELL), max(1, frame.height // _CELL)
                light = frame.reformat(*size, "gray", interpolation="AREA").to_ndarray()
                yield time, frame, light.astype(np.int16)

    source, waiting = seen(), []

    def coming(index: int) -> Seen | None:
        while len(waiting) <= index and (one := next(source, None)):
            waiting.append(one)
        return waiting[index] if index < len(waiting) else None

    def gap(a: Seen, b: Seen | None) -> np.ndarray:
        return abs(a[2] - b[2]) if b else np.zeros(1)

    here, before = coming(0), 0.0
    while here:
        twins = 0
        while twins < _TWINS and (one := coming(1)) and gap(here, one).max() <= _SAME:
            waiting.pop(1)
            twins += 1
        after = coming(1)
        moved = gap(here, after)
        mean = float(moved.mean())
        later = [coming(i) for i in range(2, 3 + _TWINS)] if after else []
        usual = max([before, *(float(gap(after, one).mean()) for one in later)])
        useless = after is None or moved.max() <= _SAME or mean > max(_CUT, 4 * usual)
        yield here, None if useless else after
        before = mean
        waiting.pop(0)
        here = after


def _filled(
    reader: VideoReader, run: Run, colors: _Colors | _Levels, blend: Blend
) -> Iterator[tuple[Fraction, av.VideoFrame]]:
    """Chaque instant d'un passage, avec son image."""
    # Fermé avant le fichier, même en cas d'erreur : tant qu'il est ouvert, il le retient.
    with closing(reader.frames(run[0], run[0] + 10**9)) as frames:
        pairs = _pairs(frames)
        here, after = next(pairs, (None, None))
        if here is None:
            raise ProjectError("Aucune image lisible dans ce fichier")
        coming, ready = next(pairs, None), None
        for time in run[:-1]:
            while coming and coming[0][0] <= time + _TOLERANCE:
                (here, after), coming, ready = coming, next(pairs, None), None
            part = (time - here[0]) / (after[0] - here[0]) if after else Fraction(0)
            real = here if part < _NEAR else after if part > 1 - _NEAR else None
            if real:
                yield time, colors.plain(real[1])
                continue
            if ready is None:
                ready = [colors.read(colors.plain(one[1])) for one in (here, after)]
            yield time, colors.write(blend(*ready, float(part)))


def _write(
    target: Path, source: str, passages: list[Run], colors, blend: Blend,
    told: Callable[[], None], rest: bool,
) -> None:  # fmt: skip
    """`rest` : garde aussi ce qui est hors de ces passages."""
    reader, writer = VideoReader(source), None

    def pictures() -> Iterator[tuple[Fraction, av.VideoFrame]]:
        done = Fraction(0)
        for run in passages:
            if rest and run[0] > done:
                yield from _untouched(reader, done, run[0])
            for one in _filled(reader, run, colors, blend):
                yield one
                told()
            done = run[-1]
        if rest:
            yield from _untouched(reader, done, None)

    try:
        for time, frame in pictures():
            if writer is None:
                about = colors.about | {"size": os.path.getsize(source)}
                about["spans"] = [[str(run[0]), str(run[-1])] for run in passages]
                if not rest:
                    about["pixel_aspect"] = _aspect(reader, passages[0][0], frame)
                size, hdr = (frame.width, frame.height), about["transfer"]
                writer = TimedVideo(
                    str(target), size, _QUALITY, gop=12, hdr=_code(hdr), about=json.dumps(about)
                )
                if time > 0:
                    writer.put(Fraction(0), frame)
            writer.put(time, frame)
        writer.finish()
    finally:
        reader.close()
        if writer:
            writer.close()


def _code(transfer: str) -> int:
    from .hdr import TRANSFERS

    return next((code for code, name in TRANSFERS.items() if name == transfer), 0)


def _aspect(reader: VideoReader, time: Fraction, small) -> float:
    """Les dimensions sont arrondies : la forme exacte de l'image passe par celle des pixels."""
    other = VideoReader(reader._path)
    try:
        frame = next(other.frames(time, time))[1]
        ratio = other.pixel_aspect(frame)
        return ratio * (frame.width / frame.height) / (small.width / small.height)
    finally:
        other.close()


def _untouched(reader: VideoReader, first: Fraction, last: Fraction | None):
    for time, frame in reader.frames(first, first + 10**9 if last is None else last):
        if frame is not None and (last is None or time < last):
            yield max(first, time), frame


def fill(
    path: str,
    passages: list[Run],
    blend: Callable[[], Blend],
    told: Callable[[], None] = lambda: None,
    mask: bool = False,
) -> str:
    """Fait la vidéo de ces passages, si elle ne l'est pas déjà, et dit où elle est. `blend` donne
    le modèle, seulement s'il faut calculer. `mask` : le fichier est le masque d'un sujet."""
    target = place(path, passages)
    if target.exists():
        return str(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(f".{os.getpid()}.mp4")
    try:
        if not mask:
            _refuse_alpha(path)
        for longest in _LONGEST:
            try:
                colors = _Levels() if mask else _Colors(longest)
                _write(partial, path, passages, colors, blend(), told, mask)
                break
            except _TooBig:
                if longest == _LONGEST[-1] or mask:
                    raise
        os.replace(partial, target)
    except av.error.FFmpegError as error:
        raise ProjectError(f"Lecture impossible : {error.strerror or error}") from error
    finally:
        partial.unlink(missing_ok=True)
    return str(target)


def _refuse_alpha(path: str) -> None:
    reader = VideoReader(path)
    try:
        if has_alpha(next(reader.frames(Fraction(0), Fraction(0)))[1]):
            raise ProjectError("Une vidéo transparente ne peut pas avoir d'images intermédiaires")
    finally:
        reader.close()


class _TooBig(RuntimeError):
    pass


def load(device: str = "auto") -> Blend:
    """Le modèle, prêt à servir."""
    from ..matting import engine

    loaded = engine.session("between", device)
    names = [one.name for one in loaded.get_inputs()]

    def blend(before: np.ndarray, after: np.ndarray, part: float) -> np.ndarray:
        height, width = before.shape[1:]
        room = (0, 0), (0, -height % _ALIGN), (0, -width % _ALIGN)
        given = [np.pad(one, room, "edge")[None] for one in (before, after)]
        try:
            values = dict(zip(names, (*given, np.float32([part])), strict=True))
            found = loaded.run(None, values)[0][0, :3, :height, :width]
        except Exception as error:  # le module a ses propres erreurs, dont le manque de mémoire
            raise _TooBig(str(error)) from error
        if not np.isfinite(found).all():
            raise ArithmeticError("Réponse du modèle illisible")
        return found

    return blend


# --- Dans un autre processus


def job(project: Project, clips: Iterable[Clip], device: str = "auto") -> dict:
    """Ce qu'il faut calculer pour ces clips, dans l'ordre."""
    files = []
    for clip in clips:
        if not suits(project, clip) or not (passages := runs(project, clip)):
            raise ProjectError("Ce clip ne répète aucune image : il n'y a rien à ajouter")
        times = [[str(time) for time in run] for run in passages]
        mask = clip.look.subject
        files.append({"path": project.source(clip).path, "times": times, "mask": mask})
    return {"files": files, "device": device}


def passages_of(one: dict) -> list[Run]:
    """Les passages d'un fichier décrit par `job`."""
    found = [[Fraction(time) for time in run] for run in one["times"]]
    if not found or any(len(run) < 2 or run != sorted(run) or run[0] < 0 for run in found):
        raise ProjectError("Passages incohérents")
    return found


def places(one: dict) -> list[Path]:
    """Où iront les résultats : la vidéo, puis le masque s'il y en a un."""
    return [place(path, passages_of(one)) for path in (one["path"], one["mask"]) if path]


def fill_all(
    files: list[dict],
    progress: Callable[[str, int], None] = lambda step, percent: None,
    device: str = "auto",
) -> list[list[str]]:
    """Pour chaque fichier, sa vidéo et son masque, ou rien, après avoir installé ce qui manque."""
    from ..matting import engine

    loaded: list[Blend] = []
    total = sum(len(run) - 1 for one in files for run in one["times"] for _ in places(one))
    done = 0

    def blend() -> Blend:
        if not loaded:
            engine.prepare("between", progress)
            progress("start", -1)
            loaded.append(load(device))
        return loaded[0]

    def told() -> None:
        nonlocal done
        done += 1
        progress("between", min(100, 100 * done // total))

    result = []
    for one in files:
        passages, mask = passages_of(one), one["mask"]
        made = fill(one["path"], passages, blend, told)
        result.append([made, fill(mask, passages, blend, told, True) if mask else ""])
    return result


def run_task(path: str) -> int:
    """Utilisé par l'application : installe puis calcule, avec un message JSON par ligne."""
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
        with redirect_stdout(sys.stderr):  # rien d'autre que nos messages ne passe par là
            made = fill_all(task["files"], follow, task["device"])
        send(made=made)
    except Exception as error:  # tout doit remonter à l'interface
        send(error=str(error) or type(error).__name__)
        return 1
    return 0
