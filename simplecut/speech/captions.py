"""Des mots d'une transcription aux sous-titres du montage."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ..core.model import AUDIO, SILENCE, Clip, Project
from ..core.pace import travelled_all
from .transcript import Transcript, Word

_PAUSE = 0.6  # secondes de silence qui terminent un sous-titre
_LINGER = 0.3  # il reste un peu affiché après le dernier mot


@dataclass(frozen=True, slots=True)
class Style:
    label: str
    letters: int  # par ligne
    lines: int
    words: int  # au plus
    seconds: float


STYLES = {
    "sentences": Style("Phrases", 42, 2, 99, 6.0),
    "short": Style("Court, 4 mots", 24, 1, 4, 2.5),
    "word": Style("Mot par mot", 99, 1, 1, 2.0),
}


@dataclass(frozen=True, slots=True)
class Cue:
    start: int  # images de la timeline
    end: int
    text: str


def spoken(project: Project) -> list[Clip]:
    """Clips de son audibles, dans l'ordre du temps."""
    heard = {t.id for t in project.tracks_of(AUDIO) if t.id in project.playing}
    return [
        c
        for c in project.clips
        if c.track_id in heard
        and project.source(c).path
        and not project.source(c).is_made
        and (c.look.volume > SILENCE or c.animation("volume"))
    ]


def source_times(clip: Clip, fps: Fraction) -> np.ndarray:
    """`Clip.source_time` pour chaque image du clip et sa fin, d'un seul calcul."""
    passed = np.arange(clip.length + 1)
    if clip.ramp:
        return float(clip.source_in) + travelled_all(clip.ramp, passed) / float(fps)
    change = float(clip.speed_end - clip.speed) / clip.length
    average = float(clip.speed) + change * passed / 2
    return float(clip.source_in) + average * passed / float(fps)


def placed(project: Project, clip: Clip, transcript: Transcript) -> list[Word]:
    """Mots entendus dans ce clip, en images de la timeline. Vitesse variable comprise."""
    frames = np.arange(clip.start, clip.end + 1)
    times = source_times(clip, project.fps)
    found = []
    for word in transcript.words:
        middle = (word.start + word.end) / 2  # un mot coupé va du côté où il est le plus entendu
        if times[0] <= middle < times[-1]:
            start, end = np.interp((word.start, word.end), times, frames)
            found.append(Word(float(start), float(end), word.text))
    return found


def cues(
    project: Project,
    transcript_of: Callable[[str], Transcript | None],
    style: str = "sentences",
) -> list[Cue]:
    """Sous-titres du montage entier, sans chevauchement."""
    shape, fps, groups = STYLES[style], float(project.fps), []
    for clip in spoken(project):
        transcript = transcript_of(project.source(clip).path)
        if transcript is None:
            continue
        group: list[Word] = []
        for word in placed(project, clip, transcript):
            if group and _full(group, word, shape, fps):
                groups.append((group, clip.end))
                group = []
            group.append(word)
        if group:
            groups.append((group, clip.end))
    groups.sort(key=lambda g: g[0][0].start)
    result = []
    for index, (group, limit) in enumerate(groups):
        start, end = round(group[0].start), group[-1].end + _LINGER * fps
        if index + 1 < len(groups):
            limit = min(limit, round(groups[index + 1][0][0].start))
        if result:
            start = max(start, result[-1].end)
        end = min(limit, max(start + 1, round(end)))
        if end > start:
            result.append(Cue(start, end, _wrap([w.text for w in group], shape)))
    return result


def _full(group: list[Word], word: Word, shape: Style, fps: float) -> bool:
    """Faut-il commencer un nouveau sous-titre à ce mot ?"""
    text = " ".join([*(w.text for w in group), word.text])
    return (
        len(group) >= shape.words
        or word.start - group[-1].end > _PAUSE * fps
        or word.end - group[0].start > shape.seconds * fps
        or group[-1].text.endswith((".", "?", "!", "…"))
        or len(_lines(text.split(), shape.letters)) > shape.lines
    )


def _lines(words: list[str], letters: int) -> list[str]:
    lines = [""]
    for word in words:
        if lines[-1] and len(lines[-1]) + 1 + len(word) > letters:
            lines.append(word)
        else:
            lines[-1] = f"{lines[-1]} {word}".strip()
    return lines


def _wrap(words: list[str], shape: Style) -> str:
    """Répartit le texte en lignes de longueurs voisines, plus agréables à lire."""
    words = " ".join(words).split()
    if len(_lines(words, shape.letters)) < 2:
        return " ".join(words)
    cuts = range(1, len(words))
    halves = [(" ".join(words[:i]), " ".join(words[i:])) for i in cuts]
    return "\n".join(min(halves, key=lambda h: (max(map(len, h)), len(h[0]) - len(h[1]))))


# --- Fichiers


def subtitle_track(project: Project) -> list[Clip]:
    """Titres de la piste qui en contient le plus : celle des sous-titres."""
    tracks: dict[int, list[Clip]] = {}
    for clip in project.clips:
        if clip.title:
            tracks.setdefault(clip.track_id, []).append(clip)
    return max(tracks.values(), key=len, default=[])


def to_srt(clips: list[Clip], fps: Fraction, comma: str = ",") -> str:
    """Fichier .srt. YouTube et les lecteurs vidéo le lisent."""

    def stamp(frame: int) -> str:
        milliseconds = round(frame / fps * 1000)
        seconds, milliseconds = divmod(milliseconds, 1000)
        minutes, seconds = divmod(seconds, 60)
        hours, minutes = divmod(minutes, 60)
        return f"{hours:02}:{minutes:02}:{seconds:02}{comma}{milliseconds:03}"

    blocks = []
    for number, clip in enumerate(sorted(clips, key=lambda c: c.start), 1):
        # Une ligne vide terminerait le sous-titre.
        text = "\n".join(line for line in clip.title.text.splitlines() if line.strip())
        blocks.append(f"{number}\n{stamp(clip.start)} --> {stamp(clip.end)}\n{text}\n")
    return "\n".join(blocks)


def to_vtt(clips: list[Clip], fps: Fraction) -> str:
    return "WEBVTT\n\n" + to_srt(clips, fps, ".")
