"""Moteur de commandes : le seul endroit qui change un projet.

L'interface et les scripts, et plus tard l'IA, passent tous par `Engine.run`. Une commande est
un nom et des arguments simples, donc elle peut être enregistrée en JSON et rejouée.
"""

from __future__ import annotations

import math
import random
import re
from bisect import bisect_left, bisect_right, insort
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, fields, replace
from fractions import Fraction
from itertools import accumulate
from typing import TYPE_CHECKING, Any

from . import graph, motions, pace, puppet, reusable
from .made import MADE, defaults, read_recipe, recipe, samples
from .made import RATE as MADE_RATE
from .model import (
    AUDIO,
    COLOR_FIELDS,
    EASES,
    IMAGE_SECONDS,
    LIMITS,
    LINEAR,
    PIN_PART,
    RIGS,
    SMOOTH,
    SOUND_PART,
    SPEEDS,
    VIDEO,
    Animation,
    Clip,
    Key,
    Look,
    Marker,
    Media,
    Pin,
    Project,
    ProjectError,
    Recipe,
    Sequence,
    Sound,
    Strip,
    Track,
    check,
    check_look,
    clip_from_dict,
    in_zone,
    is_animated,
    is_sound,
    limits,
    look_from,
    node_from,
    part_of,
    sound_from,
    strip_from,
    title_from,
    transition_from,
    zone_from,
)
from .nodes import FIXED, NODES
from .sounds import SOUNDS

if TYPE_CHECKING:
    from .shared import Room

Command = tuple[str, dict[str, Any]]
_FAR = 1 << 40
_PLACEMENT = ["x", "y", "scale", "rotation", "opacity"]
_REGISTRY: dict[str, tuple[str, Callable[..., Project]]] = {}


def command(label: str):
    def register(function: Callable[..., Project]):
        _REGISTRY[function.__name__] = (label, function)
        return function

    return register


@dataclass(frozen=True, slots=True)
class _Step:
    label: str
    project: Project
    commands: tuple[Command, ...]


class Engine:
    """Exécute, enregistre, annule et rétablit les commandes."""

    def __init__(self, project: Project | None = None):
        self._listeners: list[Callable[[Project], None]] = []
        self.reset(project or Project())

    def reset(self, project: Project) -> None:
        self.room: Room | None = None
        self._steps = [_Step("", check(project), ())]
        self._position = 0
        self._saved: Project | None = project
        self._notify()

    @property
    def project(self) -> Project:
        if self.room:
            return self.room.project
        return self._steps[self._position].project

    @property
    def dirty(self) -> bool:
        return self.project is not self._saved

    def mark_saved(self) -> None:
        self._saved = self.project

    def mark_dirty(self) -> None:
        self._saved = None

    def subscribe(self, listener: Callable[[Project], None]) -> None:
        self._listeners.append(listener)

    def run(self, name: str, /, **args: Any) -> Project:
        return self.run_many([(name, args)])

    def run_many(self, commands: Iterable[Command], label: str | None = None) -> Project:
        """Exécute plusieurs commandes en une seule étape d'annulation, ou aucune en cas d'échec."""
        commands = tuple(commands)
        if self.room:
            return self._share(commands, label)
        project = self.project
        for name, args in commands:
            label = label or label_of(name)
            project = step(project, name, args)[0]
        if project == self.project:
            return self.project
        del self._steps[self._position + 1 :]
        self._steps.append(_Step(label or "", project, commands))
        self._position += 1
        self._notify()
        return project

    def adopt(self, project: Project, commands: Iterable[Command], label: str) -> None:
        """Reprend en une étape le résultat de commandes déjà exécutées par un autre moteur."""
        if check(project) == self.project:
            return
        if self.room:
            self._share(commands, label)
            return
        del self._steps[self._position + 1 :]
        self._steps.append(_Step(label, project, tuple(commands)))
        self._position += 1
        self._notify()

    def preview(self, name: str, /, **args: Any) -> Project:
        """Résultat d'une commande sans l'exécuter, pour montrer un glissement en cours."""
        return check(_prune(_REGISTRY[name][1](self.project, **args)), self.project)

    @property
    def undo_label(self) -> str | None:
        if self.room:
            return self.room.undo_label
        return self._steps[self._position].label if self._position else None

    @property
    def redo_label(self) -> str | None:
        if self.room:
            return self.room.redo_label
        following = self._position + 1
        return self._steps[following].label if following < len(self._steps) else None

    def undo(self) -> None:
        if self.undo_label is not None:
            if self.room:
                self.room.undo()
            else:
                self._position -= 1
            self._notify()

    def redo(self) -> None:
        if self.redo_label is not None:
            if self.room:
                self.room.redo()
            else:
                self._position += 1
            self._notify()

    def journal(self) -> list[Command]:
        """Commandes qui mènent de l'état d'ouverture à l'état actuel."""
        return [c for step in self._steps[1 : self._position + 1] for c in step.commands]

    # --- Montage à plusieurs : voir `shared`

    def join(self, room: Room) -> None:
        """Désormais, les actions passent par ce montage partagé."""
        self.room = room
        self._notify()

    def leave(self) -> None:
        """Garde le montage tel qu'il est, sans plus rien partager."""
        if self.room:
            project = self.project
            self._steps, self._position = [_Step("", project, ())], 0
            self.room = None
            self._notify()

    def refresh(self) -> None:
        """À appeler quand le montage partagé a changé."""
        self._notify()

    def _share(self, commands: tuple[Command, ...], label: str | None) -> Project:
        before = self.project
        if self.room.run(commands, label) is not before:
            self._notify()
        return self.project

    def _notify(self) -> None:
        for listener in self._listeners:
            listener(self.project)


def label_of(name: str) -> str:
    if name not in _REGISTRY:
        raise ProjectError(f"Commande inconnue : {name}")
    return _REGISTRY[name][0]


def step(project: Project, name: str, args: dict[str, Any], first: int = 0) -> tuple[Project, int]:
    """Exécute une commande. `first` : numéro de ce qu'elle créera, au lieu du suivant. Donne
    aussi le numéro libre après elle."""
    label_of(name)
    seen = replace(project, next_id=first) if first else project
    result = _prune(_REGISTRY[name][1](seen, **args))
    first = result.next_id
    if first < project.next_id:
        result = replace(result, next_id=project.next_id)
    return check(result, project), first


def measured(project: Project) -> Project:
    """Le projet, où la séquence ouverte a sa vraie durée comme média des autres."""
    return _measured(project)


TAKES = "Voix"  # piste où vont les enregistrements


# --- Commandes -----------------------------------------------------------------------------


@command("Importer un média")
def add_media(
    project: Project,
    path: str,
    name: str,
    duration: Fraction | str,
    has_video: bool,
    has_audio: bool,
    width: int = 0,
    height: int = 0,
    fps: Fraction | str | None = None,
    is_image: bool = False,
) -> Project:
    media = Media(
        id=project.next_id,
        path=path,
        name=name,
        duration=Fraction(duration),
        has_video=has_video,
        has_audio=has_audio,
        width=width,
        height=height,
        fps=Fraction(fps) if fps else None,
        is_image=is_image,
    )
    return replace(project, media=(*project.media, media), next_id=project.next_id + 1)


@command("Retirer un média")
def remove_media(project: Project, media_id: int) -> Project:
    project.get_media(media_id)
    if any(media_id in (c.media_id, c.fill) for s in project.sequences for c in s.clips):
        raise ProjectError("Ce média est utilisé dans la timeline")
    if media_id == project.current:
        raise ProjectError("Séquence ouverte : la refermer avant de la retirer")
    return replace(
        project,
        media=tuple(m for m in project.media if m.id != media_id),
        others=tuple(s for s in project.others if s.id != media_id),
        markers=tuple(m for m in project.markers if m.sequence != media_id),
    )


@command("Renommer")
def rename_media(project: Project, media_id: int, name: str) -> Project:
    project.get_media(media_id)
    if not name.strip():
        raise ProjectError("Il faut un nom")
    return replace(
        project,
        media=tuple(
            replace(m, name=name.strip()) if m.id == media_id else m for m in project.media
        ),
    )


@command("Changer le format")
def set_format(project: Project, fps: Fraction | str, width: int, height: int) -> Project:
    fps = Fraction(fps)
    if any(s.clips for s in project.sequences) and fps != project.fps:
        raise ProjectError("La cadence ne peut changer que sur une timeline vide")
    if width % 2 or height % 2:  # la plupart des formats vidéo l'exigent
        raise ProjectError("La taille de l'image doit être paire")
    return replace(project, fps=fps, width=width, height=height)


@command("Changer les voies du son")
def set_speakers(project: Project, speakers: int) -> Project:
    """2 pour la stéréo, 6 pour le 5.1, 8 pour le 7.1. La place de chaque son est gardée."""
    return replace(project, speakers=int(speakers))


@command("Ajouter un clip")
def add_clip(
    project: Project,
    media_id: int,
    start: int | None = None,
    track_id: int | None = None,
    source_in: Fraction | str = 0,
    length: int | None = None,
    anchored: bool = True,
) -> Project:
    """Pose un média. Une vidéo sonore donne deux clips liés : l'image et le son.

    Sans `start`, le clip va à la fin de la piste principale. Sur celle-ci, la suite est poussée
    s'il manque de place. Ailleurs, le clip passe sur une piste libre et s'ancre au plan principal
    situé dessous. `track_id` vaut 0 pour demander une nouvelle piste.
    """
    media = project.get_media(media_id)
    source_in = Fraction(source_in)
    if length is None:
        length = project.max_length(media, source_in)
        if length is None:
            length = int((media.duration - source_in) * project.fps)
        length = max(1, length)
    kind = VIDEO if media.has_video else AUDIO
    if track_id is None:
        track_id = project.main_track.id if kind == VIDEO else project.tracks_of(AUDIO)[0].id
    elif track_id and project.get_track(track_id).kind != kind:
        raise ProjectError("Cette piste ne convient pas à ce média")
    if start is None:
        start = max((c.end for c in project.on_track(track_id)), default=0)

    both = media.has_video and media.has_audio
    first = project.next_id
    clip = Clip(first, media_id, track_id, 0, length, source_in, link=first if both else 0)
    if media.is_model:  # de quoi le tourner sans qu'il sorte du cadre
        clip = replace(clip, look=replace(clip.look, scale=0.6))
    if kind == VIDEO:
        clip = _in_scene(project, clip)
    project = replace(project, next_id=first + 1)
    if track_id == project.main_track.id:
        project = _place_main(project, clip, start)
    else:
        project, track_id = (project, track_id) if track_id else _add_track(project, kind)
        project = _place_free(project, replace(clip, track_id=track_id, start=max(0, start)))
        if anchored:
            project = _anchor(project, {clip.id})
    if both:
        picture = project.get_clip(clip.id)
        sound = replace(picture, id=project.next_id, track_id=project.tracks_of(AUDIO)[0].id)
        project = _place_free(replace(project, next_id=project.next_id + 1), sound)
    return project


@command("Enregistrer une voix")
def add_take(
    project: Project,
    path: str,
    name: str,
    duration: Fraction | str,
    start: int,
    length: int,
    source_in: Fraction | str = 0,
) -> Project:
    """Pose une prise de son sur la piste nommée Voix, créée au besoin."""
    project = add_media(project, path, name, duration, False, True)
    media = project.media[-1].id
    track = next((t for t in project.tracks_of(AUDIO) if t.name == TAKES), None)
    if track is None:
        project, number = _add_track(project, AUDIO)
        project = set_track(project, number, name=TAKES)
    else:
        number = track.id
    return add_clip(project, media, start, number, source_in, length)


@command("Ajouter au montage")
def add_clips(
    project: Project,
    media_ids: list[int],
    start: int | None = None,
    track_id: int | None = None,
    anchored: bool = True,
) -> Project:
    """Pose des médias l'un après l'autre. Ceux d'un autre genre que le premier, par exemple une
    musique parmi des vidéos, se suivent de leur côté."""
    ends, first = {}, None
    for media_id in media_ids:
        kind = VIDEO if project.get_media(media_id).has_video else AUDIO
        first = first or kind
        new = project.next_id
        at, track = ends.get(kind, start), track_id if kind == first else None
        project = add_clip(project, media_id, at, track, anchored=anchored)
        clip = project.get_clip(new)
        ends[kind] = clip.end
        if kind == first and track_id == 0:  # une seule piste neuve pour toute la suite
            track_id = clip.track_id
    return project


@command("Ajouter des sons")
def add_files(
    project: Project,
    files: list[dict[str, Any]],
    start: int | None = None,
    track_id: int | None = None,
    anchored: bool = True,
) -> Project:
    """Importe des fichiers, décrits comme pour `add_media`, et les pose l'un après l'autre. Ceux
    qui sont déjà dans le projet resservent."""
    ids = []
    for file in files:
        media = next((m for m in project.media if m.path == file["path"]), None)
        if media is None:
            project = add_media(project, **file)
            media = project.media[-1]
        ids.append(media.id)
    return add_clips(project, ids, start, track_id, anchored)


@command("Ajouter un son fabriqué")
def add_made(
    project: Project,
    kind: str,
    start: int | None = None,
    track_id: int | None = None,
    name: str = "",
    anchored: bool = True,
    **values: Any,
) -> Project:
    """Pose un son de la fabrique : voir `core.made`. Le même son déjà dans le projet resservira."""
    path, duration = _made(kind, values)
    media = next((m for m in project.media if m.path == path), None)
    if media is None:
        media = Media(project.next_id, path, name or MADE[kind].label, duration, False, True)
        project = replace(project, media=(*project.media, media), next_id=media.id + 1)
    return add_clip(project, media.id, start, track_id, anchored=anchored)


@command("Régler un son fabriqué")
def set_made(project: Project, clip_ids: list[int], kind: str = "", **values: Any) -> Project:
    """Change les réglages de sons fabriqués, ou leur sorte. Les autres clips tirés du même son
    gardent le leur. Un clip qui montrait tout le son suit sa nouvelle durée."""
    groups = defaultdict(list)
    for clip_id in clip_ids:
        clip = project.get_clip(clip_id)
        if not project.source(clip).is_made:
            raise ProjectError("Ce clip n'est pas un son fabriqué")
        groups[clip.media_id].append(clip_id)
    for media_id, ids in groups.items():
        old = project.get_media(media_id)
        known, settings = _recipe(old.path)
        if kind and kind != known:
            settings = {"variation": settings["variation"]}
        now = kind or known
        given = {n: v for n, v in values.items() if now not in MADE or n in defaults(now)}
        path, duration = _made(now, settings | given)
        if path == old.path:
            continue
        usual = old.name == MADE[known].label
        new = replace(
            old, path=path, duration=duration, name=MADE[now].label if usual else old.name
        )
        shared = any(
            c.media_id == media_id and (s.id != project.current or c.id not in ids)
            for s in project.sequences
            for c in s.clips
        )
        if shared:
            new = replace(new, id=project.next_id)
            project = replace(project, media=(*project.media, new), next_id=new.id + 1)
        else:
            project = replace(
                project, media=tuple(new if m.id == media_id else m for m in project.media)
            )
        for clip_id in ids:
            project = _refit(project, project.get_clip(clip_id), old, new)
    return project


def _made(kind: str, settings: dict[str, Any]) -> tuple[str, Fraction]:
    try:
        path = recipe(kind, **settings)
    except ValueError as error:
        raise ProjectError(str(error)) from error
    return path, Fraction(samples(kind, defaults(kind) | settings), MADE_RATE)


def _recipe(path: str) -> tuple[str, dict[str, Any]]:
    try:
        return read_recipe(path)
    except ValueError as error:
        raise ProjectError(str(error)) from error


def _refit(project: Project, clip: Clip, old: Media, new: Media) -> Project:
    """Le clip passe d'un son à l'autre, sans dépasser sa fin ni le clip suivant."""
    speed = _used(clip) / clip.length

    def most(media: Media, begin: Fraction) -> int:
        return int((media.duration - begin) * project.fps / speed)

    whole = not clip.source_in and clip.length >= most(old, clip.source_in)
    begin = clip.source_in if most(new, clip.source_in) >= 1 else Fraction(0)
    after = project.neighbours(clip)[1]
    room = after.start - clip.start if after else _FAR
    available = max(1, most(new, begin))
    length = min(room, available) if whole else min(clip.length, available)
    changed = replace(clip, media_id=new.id, source_in=begin)
    if length != clip.length:
        end = clip.start + length
        changed = (
            replace(changed, length=length) if whole else _cut_edge(project, changed, "end", end)
        )
    return project.with_clips(changed if c.id == clip.id else c for c in project.clips)


@command("Déplacer")
def move_clip(
    project: Project,
    clip_id: int,
    start: int,
    track_id: int | None = None,
    anchored: bool = True,
    others: Iterable[int] = (),
) -> Project:
    """Déplace un clip, ses clips liés et ceux qui y sont ancrés. `others` l'accompagnent.

    Sur la piste principale, s'il n'y a pas la place à l'arrivée, ils changent de rang. Vers une
    autre piste, ceux du même genre se décalent tous d'autant. `track_id` vaut 0 pour demander une
    nouvelle piste.
    """
    held = project.get_clip(clip_id)
    wanted = {clip_id, *others}
    if missing := wanted - {c.id for c in project.clips}:
        project.get_clip(missing.pop())
    ids = project.with_partners(wanted)
    old = {c.id: c for c in project.clips if c.id in ids}
    project = _change_tracks(project, held, list(old.values()), track_id)
    main = project.main_track.id
    new = [c for c in project.clips if c.id in ids and c.track_id != old[c.id].track_id]
    landing = any(c.track_id == main for c in new)
    project = _slide(project, ids, held, start, landing, {c.id for c in new})
    if anchored:
        return _anchor(project, {c.id for c in project.clips if c.id in ids and not c.anchor})
    return project.with_clips(
        replace(c, anchor=old[c.id].anchor) if c.id in ids else c for c in project.clips
    )


@command("Couper")
def split(project: Project, frame: int, clip_ids: list[int] | None = None) -> Project:
    """Coupe les clips donnés et leurs clips liés, ou à défaut tout ce qui est sous `frame`."""
    wanted = {c.id for c in project.clips} if clip_ids is None else set(clip_ids)
    wanted = project.with_partners(wanted)
    targets = [c for c in project.clips_at(frame) if c.id in wanted and c.start < frame]
    if not targets:
        raise ProjectError("Rien à couper ici")
    return _split(project, frame, targets)


@command("Couper en plusieurs")
def split_at(project: Project, frames: list[int], clip_ids: list[int]) -> Project:
    """Coupe des clips, et leurs clips liés, à chacun de ces instants."""
    before, side = project, round(5 * project.fps)
    wanted = set(project.with_partners(set(clip_ids)))
    # Par le milieu, puis de part et d'autre : un clip très animé n'est pas recopié à chaque coupe.
    waiting = [sorted(set(frames))]
    while waiting:
        if not (part := waiting.pop()):
            continue
        middle = len(part) // 2
        waiting += [part[:middle], part[middle + 1 :]]
        frame = part[middle]
        targets = [c for c in project.clips_at(frame) if c.id in wanted and c.start < frame]
        if targets:
            halves = {c.id for c in targets}
            halves.update(range(project.next_id, project.next_id + len(targets)))
            wanted |= halves
            project = _split(project, frame, targets)
            project = _change(project, halves, lambda clip: _nearby_keys(clip, side))
    if project is before:
        raise ProjectError("Rien à couper ici")
    return project


@command("Rogner")
def trim_clip(
    project: Project,
    clip_id: int,
    edge: str,
    frame: int,
    ripple: bool = False,
    linked: bool = True,
    others: Iterable[int] = (),
) -> Project:
    """Amène le bord `start` ou `end` du clip sur l'image `frame`. `others` : clips à rogner
    d'autant, chacun dans ses limites.

    Avec `ripple`, sur la piste principale, la suite se recale : aucun trou n'apparaît.
    """
    held, main = project.get_clip(clip_id), project.main_track.id
    delta, frames = frame - getattr(held, edge, 0), {}
    for clip in [held, *_others(project, held, others, linked)]:
        group = _trim_group(project, clip, edge, linked)
        moving = ripple and any(c.track_id == main for c in group)
        low, high = trim_limits(project, clip, edge, moving, linked)
        wanted = getattr(clip, edge) + delta
        if clip is held and not low <= wanted <= high:
            raise ProjectError("Impossible de rogner aussi loin")
        frames |= {c.id: min(high, max(low, wanted)) for c in group}
    result = project.with_clips(
        _cut_edge(project, c, edge, frames[c.id]) if c.id in frames else c for c in project.clips
    )
    line = project.on_track(main)
    if not ripple or not any(c.id in frames for c in line):
        return result

    # Chaque plan rogné décale les suivants. Le reste suit par lien ou ancrage.
    moves, shift, pictures = {}, 0, _pictures(project)
    for c in line:
        cut = frames.get(c.id)
        if cut is not None and edge == "start":
            # Ce qui était ancré dans la partie retirée vient au début du plan.
            for f in project.clips:
                if f.anchor == c.id and c.start <= f.start < cut and f.id not in frames:
                    if pictures.get(f.link, f).id == f.id:
                        moves[f.id] = shift + c.start - f.start
            shift += c.start - cut
        moves[c.id] = shift
        if cut is not None and edge == "end":
            shift += cut - c.end
    result = _shift(result, moves, frames)
    # Ou s'accroche au plan qui a pris sa place.
    ends = {c.id: c.end for c in result.on_track(main) if c.id in frames}
    lost = {c.id for c in result.clips if c.anchor in ends and c.start >= ends[c.anchor]}
    return _anchor(result, lost)


@command("Supprimer")
def delete_clips(project: Project, clip_ids: list[int], ripple: bool = False) -> Project:
    """Supprime exactement ces clips. Avec `ripple`, la piste principale se referme."""
    removed = [project.get_clip(i) for i in clip_ids]
    result = _without(project, set(clip_ids))
    main = project.main_track.id
    holes = [c for c in removed if c.track_id == main] if ripple else []
    if holes:
        moves = {
            c.id: -sum(h.length for h in holes if h.end <= c.start) for c in result.on_track(main)
        }
        result = _shift(result, moves)
    orphans = {c.id for c in result.clips if c.anchor in clip_ids}
    return _anchor(result, orphans)


@command("Combler le trou")
def close_gap(project: Project, frame: int) -> Project:
    """Referme le trou de la piste principale situé sous `frame`."""
    clips = project.on_track(project.main_track.id)
    following = [c for c in clips if c.start > frame]
    if project.clip_at(frame) or not following:
        raise ProjectError("Aucun trou à combler ici")
    gap_start = max((c.end for c in clips if c.end <= frame), default=0)
    delta = gap_start - following[0].start
    return _shift(project, {c.id: delta for c in following})


@command("Dissocier le son")
def unlink(project: Project, clip_ids: list[int]) -> Project:
    """Sépare image et son. Le son reste ancré à son image, mais se règle et se déplace seul."""
    ids = project.with_partners(clip_ids)
    pictures = {
        c.link: c.id
        for c in project.clips
        if c.id in ids and c.link and project.get_track(c.track_id).kind == VIDEO
    }
    return project.with_clips(
        replace(c, link=0, anchor=_other(pictures.get(c.link, 0), c.id) or c.anchor)
        if c.id in ids
        else c
        for c in project.clips
    )


@command("Lier les clips")
def link(project: Project, clip_ids: list[int]) -> Project:
    """Lie une image et un son pour les monter ensemble."""
    clips = [project.get_clip(i) for i in clip_ids]
    if sorted(project.get_track(c.track_id).kind for c in clips) != [AUDIO, VIDEO]:
        raise ProjectError("Sélectionner une image et un son à lier")
    if any(c.link for c in clips):
        raise ProjectError("Un de ces clips est déjà lié")
    return project.with_clips(
        replace(c, link=min(clip_ids), anchor=0 if c.anchor in clip_ids else c.anchor)
        if c.id in clip_ids
        else c
        for c in project.clips
    )


@command("Ancrer")
def anchor(project: Project, clip_ids: list[int], to: int | None = None) -> Project:
    """Ancre des clips à `to`, ou au plan principal situé dessous. `to=0` les libère."""
    if to is None:
        result = _anchor(project, set(clip_ids))
        if not any(result.get_clip(i).anchor for i in clip_ids):
            raise ProjectError("Aucun plan de la piste principale dessous")
        return result
    if to:
        project.get_clip(to)
    result = project.with_clips(
        replace(c, anchor=_other(to, c.id)) if c.id in clip_ids else c for c in project.clips
    )
    for clip_id in clip_ids:
        seen, current = set(), clip_id
        while current:
            if current in seen:
                raise ProjectError("Ces clips s'ancreraient l'un à l'autre")
            seen.add(current)
            current = result.get_clip(current).anchor
    return result


@command("Réglages")
def adjust_look(
    project: Project, clip_ids: list[int], frame: int | None = None, **changes: float
) -> Project:
    """Change des réglages à partir de la valeur de chaque clip : `scale` se multiplie, le reste
    s'ajoute. Un réglage animé reçoit une image clé à `frame` si l'instant est dans le clip, et
    sinon toute sa courbe se décale."""
    bounds = {name: limits(name) for name in changes}

    def shifted(name: str, value: float) -> float:
        low, high = bounds[name]
        value = value * changes[name] if name == "scale" else value + changes[name]
        return min(high, max(low, round(value, 5)))

    def change(clip: Clip) -> Clip:
        look = {name: shifted(name, clip.look.setting(name)) for name in changes}
        for name in changes:
            if part_of(name)[1] == "rotation":  # sans animation, un tour de plus ne se voit pas
                turned = clip.look.setting(name) + changes[name]
                look[name] = round(math.fmod(turned, 360), 5)
        animations, here = [], frame is not None and clip.start <= frame < clip.end
        for a in clip.animations:
            if a.name in changes and here:
                at = frame - clip.start
                a = _with_key(a, at, shifted(a.name, a.value_at(at)))
            elif a.name in changes:
                keys = tuple(replace(k, value=shifted(a.name, k.value)) for k in a.keys)
                a = Animation(a.name, keys)
            animations.append(a)
        return replace(clip, look=clip.look.changed(look), animations=tuple(animations))

    return _change(project, clip_ids, change)


@command("Régler")
def set_look(
    project: Project, clip_ids: list[int], frame: int | None = None, **values: Any
) -> Project:
    """Change des réglages. Sur un réglage animé, pose une image clé à `frame`, ou, sans `frame`,
    remplace toute l'animation par une valeur fixe. `zones` remplace toutes les zones."""

    def change(clip: Clip) -> Clip:
        animations = []
        for a in clip.animations:
            if a.name in values and frame is not None:
                a = _with_key(a, _position(clip, frame), float(values[a.name]))
            elif a.name in values or _field(a.name) in values:
                continue
            animations.append(a)
        return replace(clip, look=look_from(values, clip.look), animations=tuple(animations))

    return _change(project, clip_ids, change)


@command("Ajouter une zone")
def add_zone(project: Project, clip_ids: list[int], **values: Any) -> Project:
    """Ajoute une zone d'étalonnage à ces clips, sous le même numéro dans chacun."""
    known = [zone.id for i in clip_ids for zone in project.get_clip(i).look.zones]
    zone = zone_from(values | {"id": 1 + max(known, default=0)})

    def change(clip: Clip) -> Clip:
        return replace(clip, look=replace(clip.look, zones=(*clip.look.zones, zone)))

    return _change(project, clip_ids, change)


@command("Retirer une zone")
def remove_zone(project: Project, clip_ids: list[int], zone: int) -> Project:
    """Retire une zone, avec ses images clés, des clips qui l'ont."""
    clips = map(project.get_clip, clip_ids)
    targets = [c.id for c in clips if any(z.id == zone for z in c.look.zones)]
    if not targets:
        raise ProjectError("Zone introuvable")

    def change(clip: Clip) -> Clip:
        zones = tuple(z for z in clip.look.zones if z.id != zone)
        animations = tuple(a for a in clip.animations if part_of(a.name)[0] != zone)
        return replace(clip, look=replace(clip.look, zones=zones), animations=animations)

    return _change(project, targets, change)


@command("Ajouter un nœud")
def add_node(
    project: Project,
    clip_ids: list[int],
    kind: str,
    after: int | None = None,
    left: float | None = None,
    top: float | None = None,
    **values: Any,
) -> Project:
    """Ajoute un nœud au graphe de ces clips, sous le même numéro dans chacun : à la suite du nœud
    `after`, juste avant le résultat sans rien dire, ou sans lien si c'est 0."""
    if kind not in NODES or kind in FIXED:
        raise ProjectError(f"Nœud inconnu : {kind}")
    placed = left is not None and top is not None
    graphs = {i: project.get_clip(i).look.nodes or graph.start() for i in clip_ids}
    number = 1 + max((n.id for nodes in graphs.values() for n in nodes), default=0)
    place = {"left": left, "top": top} if placed else {}
    node = node_from(values | place | {"id": number, "kind": kind})

    def change(clip: Clip) -> Clip:
        nodes = graph.insert(graphs[clip.id], node, after, placed)
        return replace(clip, look=replace(clip.look, nodes=nodes))

    return _change(project, clip_ids, change)


@command("Relier des nœuds")
def link_node(project: Project, clip_ids: list[int], node: int, slot: int, source: int) -> Project:
    """Branche le nœud `source` sur une entrée d'un autre, ou la débranche si c'est 0."""
    return _rewire(project, clip_ids, lambda nodes: graph.link(nodes, node, slot, source))


@command("Retirer des nœuds")
def remove_nodes(project: Project, clip_ids: list[int], nodes: list[int]) -> Project:
    """Retire des nœuds, avec leurs images clés. Leurs voisins se relient entre eux."""
    return _rewire(project, clip_ids, lambda known: graph.remove(known, nodes))


@command("Déplacer des nœuds")
def move_nodes(
    project: Project, clip_ids: list[int], places: dict[int, tuple[float, float]]
) -> Project:
    """Range des nœuds dans l'éditeur, sans rien changer à l'image."""
    places = {int(number): place for number, place in places.items()}

    def move(nodes: graph.Nodes) -> graph.Nodes:
        return tuple(
            replace(n, left=float(places[n.id][0]), top=float(places[n.id][1]))
            if n.id in places
            else n
            for n in nodes
        )

    return _rewire(project, clip_ids, move)


@command("Retirer le graphe")
def clear_nodes(project: Project, clip_ids: list[int]) -> Project:
    return _rewire(project, clip_ids, lambda _nodes: ())


def _rewire(
    project: Project, clip_ids: list[int], change: Callable[[graph.Nodes], graph.Nodes]
) -> Project:
    """Change le graphe des clips qui en ont un, sans garder d'images clés de nœuds disparus."""
    targets = [i for i in clip_ids if project.get_clip(i).look.nodes]
    if not targets:
        raise ProjectError("Aucun nœud dans ces clips")

    def changed(clip: Clip) -> Clip:
        look = replace(clip.look, nodes=change(clip.look.nodes))
        parts = look.parts | {0}
        animations = tuple(a for a in clip.animations if part_of(a.name)[0] in parts)
        return replace(clip, look=look, animations=animations)

    return _change(project, targets, changed)


# --- Marionnette : voir `core.puppet`


@command("Ajouter un point")
def add_pin(project: Project, clip_id: int, x: float, y: float, parent: int = 0) -> Project:
    """Pose un point sur l'image d'un clip, en fraction de sa largeur et de sa hauteur. Relié à
    `parent`, il tourne autour de lui."""
    known = project.get_clip(clip_id).look.pins
    pin = Pin(1 + max((p.id for p in known), default=0), parent, "", float(x), float(y))
    return _repin(project, clip_id, (*known, pin))


@command("Poser un squelette")
def add_skeleton(
    project: Project,
    clip_id: int,
    box: list[float] | None = None,
    joints: dict[str, tuple[float, float]] | None = None,
) -> Project:
    """Pose un squelette, qui remplace les points déjà là. `box` le met debout dans ce cadre de
    l'image : gauche, haut, droite, bas, en fractions. `joints` donne plutôt la place de chaque
    articulation, par son nom."""
    if joints:
        if unknown := set(joints) - set(puppet.NAMES):
            raise ProjectError(f"Articulation inconnue : {min(unknown)}")
        return _repin(project, clip_id, puppet.standing(joints), fresh=True)
    if not box:
        raise ProjectError("Donner un cadre ou des articulations")
    left, top, right, bottom = map(float, box)
    return _repin(project, clip_id, puppet.skeleton(left, top, right, bottom), fresh=True)


@command("Placer des points")
def place_pins(project: Project, clip_id: int, places: dict[int, tuple[float, float]]) -> Project:
    """Change la place de ces points au repos, sans changer leurs mouvements."""
    places = {int(number): place for number, place in places.items()}
    pins = tuple(
        replace(p, home_x=float(places[p.id][0]), home_y=float(places[p.id][1]))
        if p.id in places
        else p
        for p in project.get_clip(clip_id).look.pins
    )
    return _repin(project, clip_id, pins)


@command("Nommer un point")
def name_pin(project: Project, clip_id: int, pin: int, name: str) -> Project:
    """Un mouvement enregistré se donne par ces noms. Un nom ne sert qu'à un point."""
    pins = project.get_clip(clip_id).look.pins
    if pin not in {p.id for p in pins}:
        raise ProjectError("Point introuvable")
    name = str(name).strip()[:40]
    return _repin(project, clip_id, tuple(
        replace(p, name=name if p.id == pin else "" if p.name == name else p.name) for p in pins
    ))  # fmt: skip


@command("Donner un mouvement")
def add_motion(
    project: Project,
    clip_id: int,
    motion: dict,
    frame: int | None = None,
    repeat: bool = False,
    aspect: float | None = None,
) -> Project:
    """Donne à une marionnette un mouvement enregistré par `core.motions`, à partir de cet instant.
    `repeat` le répète jusqu'à la fin du clip. Il remplace, là où il passe, les images clés des
    mêmes points. `aspect` : largeur de l'image pour une hauteur de 1, si ce n'est pas celle du
    fichier."""
    clip = project.get_clip(clip_id)
    start = _position(clip, frame) if frame is not None else 0
    room = clip.length - start
    found, span = motions.fitted(
        motion, clip.look.pins, aspect or _aspect(project, clip), project.fps, room, repeat
    )
    for name, keys in found.items():
        old = clip.animation(name)
        kept = [k for k in old.keys if not start <= k.at <= start + span] if old else []
        new = [replace(k, at=k.at + start) for k in keys]
        joined = tuple(sorted([*kept, *new], key=lambda k: k.at))
        clip = _animate(clip, Animation(name, joined))
    return _change(project, [clip_id], lambda _clip: clip)


def _aspect(project: Project, clip: Clip) -> float:
    """Largeur de l'image d'un clip, pour une hauteur de 1."""
    media = project.source(clip)
    return (media.width or 16) / (media.height or 9)


@command("Retirer des points")
def remove_pins(project: Project, clip_id: int, pins: list[int]) -> Project:
    """Retire des points et leurs images clés. Ceux qui y étaient reliés le sont au précédent."""
    known = {p.id: p for p in project.get_clip(clip_id).look.pins}

    def above(number: int) -> int:
        while number in pins:
            number = known[number].parent
        return number

    kept = tuple(replace(p, parent=above(p.parent)) for p in known.values() if p.id not in pins)
    return _repin(project, clip_id, kept)


@command("Retirer la marionnette")
def clear_puppet(project: Project, clip_id: int) -> Project:
    project = _repin(project, clip_id, ())
    return _change(project, [clip_id], lambda c: replace(c, look=replace(c.look, pieces=())))


@command("Faire bouger")
def pose_puppet(
    project: Project,
    clip_id: int,
    values: dict[int, dict[str, float]],
    frame: int | None = None,
) -> Project:
    """Change la pose : pour chaque point, `turn`, `stretch`, `x` ou `y`. Avec `frame`, la pose
    entière reçoit une image clé à cet instant, et les autres poses restent ce qu'elles étaient."""
    clip = project.get_clip(clip_id)
    changes = {
        in_zone(PIN_PART + int(number), name): value
        for number, moved in values.items()
        for name, value in moved.items()
    }
    if not all(map(is_animated, changes)):
        raise ProjectError("Ce réglage ne s'anime pas")
    if frame is None:
        return set_look(project, [clip_id], **changes)
    at, now = _position(clip, frame), clip.look_at(frame)
    mine = [a for a in clip.animations if part_of(a.name)[0] > PIN_PART]
    poses = {k.at for a in mine for k in a.keys} - {at}
    for name in dict.fromkeys([*(a.name for a in mine), *changes]):
        animation, value = clip.animation(name), float(changes.get(name, now.setting(name)))
        if animation is None:  # il commence à bouger : les poses d'avant le montrent immobile
            still = clip.look.setting(name)
            animation = Animation(name, tuple(Key(place, still) for place in sorted(poses)))
        clip = _animate(clip, _with_key(animation, at, value))
    return _change(project, [clip_id], lambda _clip: clip)


@command("Détacher un morceau")
def add_piece(project: Project, clip_id: int, outline: list[tuple[float, float]]) -> Project:
    """Ce qui est dans ce contour, comme un bras devant le corps, bouge devant le reste avec les
    points qui s'y trouvent. Dessous, l'image se rebouche avec les couleurs du bord."""
    look = look_from({"pieces": [*project.get_clip(clip_id).look.pieces, outline]})
    return _change(
        project, [clip_id], lambda c: replace(c, look=replace(c.look, pieces=look.pieces))
    )


@command("Recoller un morceau")
def remove_piece(project: Project, clip_id: int, index: int) -> Project:
    pieces = project.get_clip(clip_id).look.pieces
    if not 0 <= index < len(pieces):
        raise ProjectError("Morceau introuvable")
    kept = pieces[:index] + pieces[index + 1 :]
    return _change(project, [clip_id], lambda c: replace(c, look=replace(c.look, pieces=kept)))


def _repin(project: Project, clip_id: int, pins: tuple[Pin, ...], fresh: bool = False) -> Project:
    """Change les points d'un clip, sans garder d'images clés de points disparus."""
    if project.get_clip(clip_id).rig:
        raise ProjectError("Choisir une image, une vidéo ou un titre")
    known = set() if fresh else {p.id for p in pins}

    def gone(name: str) -> bool:
        number = part_of(name)[0]
        return number > PIN_PART and number - PIN_PART not in known

    def change(clip: Clip) -> Clip:
        animations = tuple(a for a in clip.animations if not gone(a.name))
        return replace(clip, look=replace(clip.look, pins=pins), animations=animations)

    return _change(project, [clip_id], change)


Sounds = tuple[Sound, ...]


@command("Ajouter un effet sonore")
def add_sound(
    project: Project,
    kind: str,
    clip_ids: list[int] = (),
    track_id: int | None = None,
    **values: Any,
) -> Project:
    """Ajoute un effet à la suite de ceux de ces clips, sous le même numéro dans chacun, ou de ceux
    d'une piste. `track_id=0` désigne la sortie du montage."""
    if kind not in SOUNDS:
        raise ProjectError(f"Effet sonore inconnu : {kind}")
    known = [s.id for sounds in _racks(project, clip_ids, track_id) for s in sounds]
    number = 1 + max(known, default=0)
    sound = sound_from(SOUNDS[kind].start | values | {"id": number, "kind": kind})
    return _rack(project, clip_ids, track_id, lambda sounds: (*sounds, sound))


@command("Retirer un effet sonore")
def remove_sound(
    project: Project, sound: int, clip_ids: list[int] = (), track_id: int | None = None
) -> Project:
    """Retire un effet, avec ses images clés, des clips ou de la piste qui l'ont."""
    racks = _racks(project, clip_ids, track_id)
    if not any(s.id == sound for sounds in racks for s in sounds):
        raise ProjectError(f"Effet sonore introuvable : {sound}")
    return _rack(
        project, clip_ids, track_id, lambda sounds: tuple(s for s in sounds if s.id != sound)
    )


@command("Déplacer un effet sonore")
def move_sound(
    project: Project, sound: int, to: int, clip_ids: list[int] = (), track_id: int | None = None
) -> Project:
    """Change l'ordre des effets : celui-ci passe à la place `to`, à partir de 0."""

    def moved(sounds: Sounds) -> Sounds:
        held = [s for s in sounds if s.id == sound]
        rest = [s for s in sounds if s.id != sound]
        place = min(len(rest), max(0, to))
        return (*rest[:place], *held, *rest[place:])

    return _rack(project, clip_ids, track_id, moved)


@command("Effets sonores")
def set_sounds(
    project: Project,
    sounds: list[dict[str, Any]],
    clip_ids: list[int] = (),
    track_id: int | None = None,
) -> Project:
    """Remplace tous les effets. Une liste vide les retire."""
    new = tuple(sound_from(values | {"id": i}) for i, values in enumerate(sounds, 1))
    return _rack(project, clip_ids, track_id, lambda _sounds: new, fresh=True)


@command("Régler une piste")
def set_strip(project: Project, track_id: int, **values: Any) -> Project:
    """Règle le son d'une piste, ou de la sortie du montage si c'est 0 : `volume`, `pan`, `sounds`,
    ou un de ses effets, `sound2.mix`."""
    return _with_strip(project, track_id, strip_from(values, _strip(project, track_id)))


def _strip(project: Project, track_id: int) -> Strip:
    if not track_id:
        return project.master
    track = project.get_track(track_id)
    if track.kind != AUDIO:
        raise ProjectError("Cette piste n'a pas de son")
    return track.strip


def _with_strip(project: Project, track_id: int, strip: Strip) -> Project:
    if not track_id:
        return replace(project, master=strip)
    return replace(
        project,
        tracks=tuple(replace(t, strip=strip) if t.id == track_id else t for t in project.tracks),
    )


def _racks(project: Project, clip_ids: Iterable[int], track_id: int | None) -> list[Sounds]:
    """Effets de chacun de ces clips, ou de la piste."""
    if (track_id is None) == (not clip_ids):
        raise ProjectError("Il faut des clips, ou une piste")
    if track_id is not None:
        return [_strip(project, track_id).sounds]
    clips = [project.get_clip(i) for i in clip_ids]
    if any(project.get_track(c.track_id).kind != AUDIO for c in clips):
        raise ProjectError("Ce clip n'a pas de son")
    return [c.look.sounds for c in clips]


def _rack(
    project: Project,
    clip_ids: Iterable[int],
    track_id: int | None,
    change: Callable[[Sounds], Sounds],
    fresh: bool = False,
) -> Project:
    """Change les effets de ces clips ou d'une piste, sans garder d'images clés d'effets disparus.
    `fresh` : ce sont d'autres effets, même sous un ancien numéro."""
    _racks(project, clip_ids, track_id)
    if track_id is not None:
        strip = _strip(project, track_id)
        return _with_strip(project, track_id, replace(strip, sounds=change(strip.sounds)))

    def changed(clip: Clip) -> Clip:
        look = replace(clip.look, sounds=change(clip.look.sounds))
        parts = {n for n in look.parts if not (fresh and is_sound(n))} | {0}
        animations = tuple(a for a in clip.animations if part_of(a.name)[0] in parts)
        return replace(clip, look=look, animations=animations)

    return _change(project, clip_ids, changed)


@command("Image clé")
def toggle_key(project: Project, clip_ids: list[int], name: str | list[str], frame: int) -> Project:
    """Pose une image clé à la valeur actuelle, ou retire celle qui s'y trouve. Plusieurs réglages
    donnés ensemble, comme ceux d'une roue de couleur, restent ensemble."""
    names = [name] if isinstance(name, str) else name
    if not names or not all(map(is_animated, names)):
        raise ProjectError("Ce réglage ne s'anime pas")
    return _change(project, clip_ids, lambda clip: _toggle(clip, names, _position(clip, frame)))


def _toggle(clip: Clip, names: Iterable[str], at: int) -> Clip:
    """Pose une image clé sur ces réglages, ou les retire si elles y sont toutes."""
    on = not all(_has_key(clip, name, at) for name in names)
    for name in names:
        clip = _key_here(clip, name, at, on)
    return clip


def _has_key(clip: Clip, name: str, at: int) -> bool:
    animation = clip.animation(name)
    return animation is not None and any(k.at == at for k in animation.keys)


def _key_here(clip: Clip, name: str, at: int, on: bool) -> Clip:
    """Pose une image clé à la valeur actuelle, ou la retire."""
    if _has_key(clip, name, at) == on:
        return clip
    animation, value = clip.animation(name), clip.look_at(clip.start + at).setting(name)
    if not on:
        return _animate(clip, _without_key(animation, at), value)
    if animation is None:
        return _animate(clip, Animation(name, (Key(at, value),)))
    return _animate(clip, _with_key(animation, at, value))


@command("Images clés")
def toggle_keys(project: Project, clip_ids: list[int], frame: int) -> Project:
    """Pose une image clé sur chaque réglage déjà animé, ou les retire si elles y sont toutes.

    Sans animation, on commence par le placement d'une image ou le volume d'un son.
    """

    def change(clip: Clip) -> Clip:
        sound = project.get_track(clip.track_id).kind == AUDIO
        names = [a.name for a in clip.animations] or (["volume"] if sound else _PLACEMENT)
        return _toggle(clip, names, _position(clip, frame))

    return _change(project, clip_ids, change)


@command("Modifier une image clé")
def set_key(
    project: Project,
    clip_id: int,
    name: str,
    at: int,
    to: int | None = None,
    value: float | None = None,
    ease: list[float] | None = None,
) -> Project:
    """Déplace une image clé, change sa valeur ou la courbe qui mène à la suivante."""
    animation = project.get_clip(clip_id).animation(name)
    key = next((k for k in animation.keys if k.at == at), None) if animation else None
    if key is None:
        raise ProjectError("Image clé introuvable")
    to = at if to is None else to
    others = [k for k in animation.keys if k.at != at]
    if any(k.at == to for k in others):
        raise ProjectError("Il y a déjà une image clé ici")
    key = Key(
        to,
        key.value if value is None else float(value),
        key.ease if ease is None else tuple(map(float, ease)),
    )
    animation = Animation(name, tuple(sorted([*others, key], key=lambda k: k.at)))
    return _change(project, [clip_id], lambda clip: _animate(clip, animation))


def _keys_of(project: Project, keys: Iterable[Iterable[int]]) -> dict[int, set[int]]:
    """Images clés désignées par [clip, place dans le clip], rangées par clip."""
    places: dict[int, set[int]] = {}
    for clip_id, at in keys:
        places.setdefault(clip_id, set()).add(at)
    for clip_id, wanted in places.items():
        clip = project.get_clip(clip_id)
        if not wanted <= {k.at for a in clip.animations for k in a.keys}:
            raise ProjectError("Image clé introuvable")
    return places


@command("Déplacer des images clés")
def move_keys(project: Project, keys: list[list[int]], delta: int) -> Project:
    """Décale des images clés, tous réglages confondus. Une image clé déjà là est remplacée."""
    places = _keys_of(project, keys)
    for clip_id, wanted in places.items():
        clip = project.get_clip(clip_id)
        if min(wanted) + delta < 0 or max(wanted) + delta >= clip.length:
            raise ProjectError("Une image clé reste dans son clip")

    def change(clip: Clip) -> Clip:
        for animation in clip.animations:
            moving = [k for k in animation.keys if k.at in places[clip.id]]
            if moving:
                kept = {k.at: k for k in animation.keys if k.at not in places[clip.id]}
                kept |= {k.at + delta: replace(k, at=k.at + delta) for k in moving}
                keys = tuple(kept[at] for at in sorted(kept))
                clip = _animate(clip, Animation(animation.name, keys))
        return clip

    return _change(project, places, change)


@command("Supprimer des images clés")
def delete_keys(project: Project, keys: list[list[int]]) -> Project:
    places = _keys_of(project, keys)

    def change(clip: Clip) -> Clip:
        for animation in clip.animations:
            value = animation.value_at(min(places[clip.id]))
            for at in places[clip.id]:
                animation = _without_key(animation, at)
            clip = _animate(clip, animation, value)
        return clip

    return _change(project, places, change)


@command("Allure des images clés")
def ease_keys(project: Project, keys: list[list[int]], ease: list[float]) -> Project:
    """Change la façon dont on quitte ces images clés. Vide : la valeur attend la suivante."""
    places, ease = _keys_of(project, keys), tuple(map(float, ease))

    def change(clip: Clip) -> Clip:
        return replace(
            clip,
            animations=tuple(
                Animation(a.name, tuple(replace(k, ease=ease) if k.at in places[clip.id] else k
                                        for k in a.keys))
                for a in clip.animations
            ),
        )  # fmt: skip

    return _change(project, places, change)


@command("Retirer une animation")
def clear_keys(project: Project, clip_ids: list[int], name: str | list[str], frame: int) -> Project:
    """Fige un ou plusieurs réglages animés à la valeur qu'ils ont sur l'image `frame`."""
    names = [name] if isinstance(name, str) else name

    def change(clip: Clip) -> Clip:
        now = clip.look_at(frame)
        for animation in clip.animations:
            if animation.name in names:
                value = now.setting(animation.name)
                clip = _animate(clip, Animation(animation.name, ()), value)
        return clip

    return _change(project, clip_ids, change)


@command("Suivre un mouvement")
def follow(project: Project, moves: list[list]) -> Project:
    """Donne à des clips le mouvement trouvé par `motion.follow` : pour chacun, son numéro, un
    réglage, et ses images clés [place dans le clip, valeur]. Elles remplacent les précédentes."""
    given: dict[int, list[Animation]] = {}
    for clip_id, name, keys in moves:
        if not is_animated(name):
            raise ProjectError("Ce réglage ne s'anime pas")
        found = tuple(Key(int(at), float(value), LINEAR) for at, value in keys)
        given.setdefault(clip_id, []).append(Animation(name, found))

    def change(clip: Clip) -> Clip:
        for animation in given[clip.id]:
            clip = _animate(clip, animation, animation.keys[0].value)
        return clip

    return _change(project, given, change)


@command("Donner un coup")
def pulse(
    project: Project, clip_ids: list[int], frame: int, length: int, **peaks: float
) -> Project:
    """Fait monter d'un coup des réglages à `frame`, puis les laisse revenir en `length` images.
    Leurs autres images clés restent en place."""
    if length < 1:
        raise ProjectError("Le retour dure au moins une image")
    bounds = {name: limits(name) for name in peaks if is_animated(name)}
    if bounds.keys() != peaks.keys():
        raise ProjectError("Ce réglage ne s'anime pas")

    def change(clip: Clip) -> Clip:
        if not clip.start <= frame < clip.end:
            return clip
        at = frame - clip.start
        for name, peak in peaks.items():
            now = clip.animation(name) or Animation(name, ())
            rest = [now.value_at(p) if now.keys else clip.look.setting(name)
                    for p in (at - 1, at + length)]  # fmt: skip
            low, high = bounds[name]
            keys = [k for k in now.keys if not at - 1 <= k.at <= at + length]
            keys.append(Key(at, min(high, max(low, rest[0] + peak)), EASES["Ralentit"]))
            keys.append(Key(at + length, rest[1], SMOOTH))
            if at:
                keys.append(Key(at - 1, rest[0], LINEAR))
            keys.sort(key=lambda k: k.at)
            clip = _animate(clip, Animation(name, tuple(keys)))
        return clip

    return _change(project, clip_ids, change)


def cover(project: Project, media: Media) -> float:
    """Taille à laquelle cette image remplit tout le cadre, 1 étant celle où on la voit entière."""
    if not media.width or not media.height:
        return 1.0
    wide, tall = project.width / media.width, project.height / media.height
    return max(wide, tall) / min(wide, tall)


@command("Remplacer le média")
def replace_media(project: Project, clip_id: int, media_id: int) -> Project:
    """Met un autre média dans un clip. Sa place, sa durée, ses réglages, ses images clés et ses
    transitions restent. Une image qui remplissait le cadre le remplit encore."""
    clip, media = project.get_clip(clip_id), project.get_media(media_id)
    if clip.made:
        raise ProjectError("Ce clip ne vient pas d'un média")
    kind = project.get_track(clip.track_id).kind
    if not (media.has_video if kind == VIDEO else media.has_audio):
        raise ProjectError("Ce média ne convient pas à cette piste")
    if media_id in (project.current, clip.media_id):
        raise ProjectError("Choisir un autre média")
    old = project.source(clip)
    speeds = {"speed": Fraction(1), "speed_end": Fraction(1), "ramp": ()} if media.is_image else {}
    look = replace(clip.look, between="")  # calculées sur l'ancien média
    fresh = replace(clip, media_id=media_id, source_in=Fraction(0), look=look, **speeds)
    if not (media.is_image or media.is_sequence):
        needed = fresh.source_time(fresh.end, project.fps)
        if needed > media.duration:
            raise ProjectError(f"« {media.name} » est trop court pour la durée de ce clip")
    partners = [c for c in project.clips if clip.link and c.link == clip.link and c.id != clip.id]
    if kind == VIDEO:
        was, now = cover(project, old), cover(project, media)
        lowest = min(
            [k.value for a in clip.animations if a.name == "scale" for k in a.keys]
            or [clip.look.scale]
        )
        if was != now and was > 1.001 and lowest >= was * 0.999:
            fresh = _resized(fresh, now / was)
    follow = {
        c.id
        for c in partners
        if (c.start, c.length, c.source_in) == (clip.start, clip.length, clip.source_in)
        and (media.has_video if project.get_track(c.track_id).kind == VIDEO else media.has_audio)
    }
    gone = {c.id for c in partners} - follow  # le son d'une vidéo devenue photo
    if not follow:
        fresh = replace(fresh, link=0)
    swap = {"media_id": media_id, "source_in": Fraction(0), **speeds}
    return project.with_clips(
        fresh if c.id == clip_id else replace(c, **swap) if c.id in follow else c
        for c in project.clips
        if c.id not in gone
    )


def _resized(clip: Clip, ratio: float) -> Clip:
    animations = tuple(
        replace(a, keys=tuple(replace(k, value=k.value * ratio) for k in a.keys))
        if a.name == "scale"
        else a
        for a in clip.animations
    )
    look = replace(clip.look, scale=clip.look.scale * ratio)
    return replace(clip, look=look, animations=animations)


@command("Traverser")
def travel(project: Project, clip_ids: list[int], **ends: list[float]) -> Project:
    """Fait passer des réglages d'une valeur à une autre, à allure égale, du début à la fin de
    chaque clip : `around=[0, 360]`. Leurs autres images clés s'effacent."""
    if not all(map(is_animated, ends)):
        raise ProjectError("Ce réglage ne s'anime pas")

    def change(clip: Clip) -> Clip:
        for name, (first, last) in ends.items():
            keys = Key(0, float(first), LINEAR), Key(clip.length, float(last), LINEAR)
            clip = _animate(clip, Animation(name, keys if clip.length > 1 else keys[:1]))
        return clip

    return _change(project, clip_ids, change)


@command("Changer la vitesse")
def set_speed(
    project: Project,
    clip_ids: list[int],
    speed: Fraction | str,
    speed_end: Fraction | str | None = None,
    keep_pitch: bool = True,
    ripple: bool = True,
) -> Project:
    """Règle la vitesse au début et à la fin. Le même passage est joué, donc la durée change."""
    speed = Fraction(speed)
    speed_end = speed if speed_end is None else Fraction(speed_end)
    if not all(SPEEDS[0] <= value <= SPEEDS[1] for value in (speed, speed_end)):
        raise ProjectError("La vitesse va de 5 % à 2000 %")

    def paced(clip: Clip) -> Clip:
        length = max(1, round(_used(clip) / ((speed + speed_end) / 2)))
        return replace(clip, speed=speed, speed_end=speed_end, ramp=(), length=length)

    return _repace(project, clip_ids, paced, keep_pitch, ripple)


@command("Courbe de vitesse")
def set_speed_curve(
    project: Project,
    clip_ids: list[int],
    points: list[list[float]],
    smooth: bool = True,
    keep_pitch: bool = True,
    ripple: bool = True,
) -> Project:
    """Fait passer la vitesse par plusieurs points : `[part, vitesse]`, où `part` va de 0 à 1 le
    long du passage joué. Le même passage est joué, donc la durée change. `smooth` : elle change en
    douceur d'un point au suivant, sinon en ligne droite."""
    try:
        exact = [(Fraction(a).limit_denominator(10**5), Fraction(s).limit_denominator(10**4))
                 for a, s in points]  # fmt: skip
    except (TypeError, ValueError, OverflowError) as error:
        raise ProjectError("Courbe de vitesse invalide") from error
    if not 1 <= len(exact) <= pace.MOST_PACES or not all(0 <= a <= 1 for a, _speed in exact):
        raise ProjectError("Courbe de vitesse invalide")
    if not all(SPEEDS[0] <= speed <= SPEEDS[1] for _at, speed in exact):
        raise ProjectError("La vitesse va de 5 % à 2000 %")

    def paced(clip: Clip) -> Clip:
        ramp = pace.laid(exact, _used(clip), smooth)
        length = max(1, round(ramp[-1].at))
        ends = {"speed": ramp[0].speed, "speed_end": pace.speed_at(ramp, Fraction(length))}
        return replace(clip, ramp=ramp, length=length, **ends)

    return _repace(project, clip_ids, paced, keep_pitch, ripple)


def _used(clip: Clip) -> Fraction:
    """Images de source que joue un clip."""
    if clip.ramp:
        return pace.travelled(clip.ramp, pace.ending(clip.ramp, clip.length))
    return clip.source_time(clip.end, Fraction(1)) - clip.source_in


def _repace(
    project: Project,
    clip_ids: list[int],
    paced: Callable[[Clip], Clip],
    keep_pitch: bool,
    ripple: bool,
) -> Project:
    """Donne à des clips la vitesse que choisit `paced`, sons liés compris."""
    for clip_id in clip_ids:
        project.get_clip(clip_id)
    ids = {
        c.id
        for c in project.clips
        if c.id in project.with_partners(clip_ids) and not project.source(c).is_image
    }
    if not ids:
        raise ProjectError("Une image fixe n'a pas de vitesse")
    main = project.main_track.id
    video = {t.id for t in project.tracks if t.kind == VIDEO}
    chosen = [c for c in project.clips if c.id in ids]
    leads: dict[int, Clip] = {}  # par lien, le clip que les autres suivent : l'image d'abord
    for clip in sorted(chosen, key=lambda c: (c.track_id != main, c.track_id not in video)):
        leads.setdefault(clip.link or -clip.id, clip)
    for lead in [c for c in chosen if c in leads.values()]:
        others = [c.id for c in chosen if c.link and c.link == lead.link and c is not lead]
        # Le plan d'avant a pu décaler ceux-ci.
        before, partners = project.get_clip(lead.id), [project.get_clip(i) for i in others]
        project = _set_speed(project, lead.id, paced, keep_pitch, ripple)
        for clip in partners:
            same = (clip.start, clip.end) == (before.start, before.end)
            if same or clip.track_id == main or not _in_step(clip, before):
                project = _set_speed(project, clip.id, paced, keep_pitch, ripple)
            else:
                project = _follow_speed(project, clip, before)
    return project


def _in_step(clip: Clip, lead: Clip) -> bool:
    """Vrai si les deux clips avancent dans leurs sources à la même allure."""
    if pace.shifted(clip.ramp, clip.start - lead.start) != lead.ramp:
        return False
    return all(clip.speed_at(f) == lead.speed_at(f) for f in (clip.start, clip.end))


def _follow_speed(project: Project, clip: Clip, before: Clip) -> Project:
    """Règle un clip lié qui n'a pas les mêmes bords que son image : ce qui s'entendait sur une
    image s'entend toujours sur elle. `clip` et `before`, son image : avant le changement."""
    lead, fps = project.get_clip(before.id), project.fps
    gap = clip.source_time(clip.start, fps) - before.source_time(clip.start, fps)
    first, last = (_frame_at(lead, before.source_time(f, fps), fps) for f in (clip.start, clip.end))
    first = max(0, first)
    changed = replace(
        clip,
        track_id=project.get_clip(clip.id).track_id,
        start=first,
        length=max(1, last - first),
        keep_pitch=lead.keep_pitch,
        source_in=lead.source_time(first, fps) + gap,
        speed=min(SPEEDS[1], max(SPEEDS[0], lead.speed_at(first))),
        speed_end=min(SPEEDS[1], max(SPEEDS[0], lead.speed_at(max(first + 1, last)))),
        ramp=pace.shifted(lead.ramp, lead.start - first),
    )
    while changed.source_in < 0 and changed.length > 1:
        changed = _cut_edge(project, changed, "start", changed.start + 1)
    while changed.length > 1 and not _fits(project, project.source(clip), changed):
        changed = _cut_edge(project, changed, "end", changed.end - 1)
    changed = replace(
        changed, animations=_spread(clip.animations, Fraction(changed.length, clip.length))
    )
    return _place_free(_without(project, {clip.id}), changed)


def _frame_at(clip: Clip, time: Fraction, fps: Fraction) -> int:
    """Image de la timeline où un clip, prolongé s'il le faut, montre cet instant de sa source."""
    wanted = float((time - clip.source_in) * fps)
    if clip.ramp:
        far = math.ceil(abs(wanted) / float(SPEEDS[0])) + 1
        places = range(clip.start - far, clip.start + far)
        after = bisect_left(places, time, key=lambda frame: clip.source_time(frame, fps))
        near = (places[max(0, after - 1)], places[min(after, len(places) - 1)])
        return min(near, key=lambda frame: abs(clip.source_time(frame, fps) - time))
    speed = float(clip.speed)
    slope = float(clip.speed_end - clip.speed) / clip.length
    reached = max(0.0, speed * speed + 2 * slope * wanted) ** 0.5
    slowest, fastest = map(float, SPEEDS)
    if not slowest <= reached <= fastest:  # l'allure prolongée sort des limites : on s'y arrête
        return clip.start + int((min(fastest, max(slowest, reached)) - speed) / slope)
    return clip.start + round(2 * wanted / (speed + reached))


def _spread(animations: tuple[Animation, ...], ratio: Fraction) -> tuple[Animation, ...]:
    """Les images clés d'un clip dont la durée est multipliée par `ratio`."""
    return tuple(
        Animation(a.name, tuple({k: replace(key, at=k) for key in a.keys
                                 for k in (round(key.at * ratio),)}.values()))
        for a in animations
    )  # fmt: skip


def _set_speed(
    project: Project, clip_id: int, paced: Callable[[Clip], Clip], keep: bool, ripple: bool
) -> Project:
    clip = project.get_clip(clip_id)
    changed = replace(paced(clip), keep_pitch=keep)
    media = project.source(clip)
    while changed.length > 1 and not _fits(project, media, changed):
        changed = replace(changed, length=changed.length - 1)
    ratio = Fraction(changed.length, clip.length)
    changed = replace(changed, animations=_spread(clip.animations, ratio))
    clips = [changed if c.id == clip.id else c for c in project.clips]
    if clip.track_id != project.main_track.id:
        rest = _without(project, {clip.id})
        return _place_free(rest, changed) if changed.length > clip.length else (
            project.with_clips(clips)
        )  # fmt: skip
    following = [c for c in project.on_track(clip.track_id) if c.start >= clip.end]
    delta = changed.end - clip.end
    if following and not ripple:
        delta = max(0, changed.end - following[0].start)
    moves = {c.id: delta for c in following}
    return _shift(project.with_clips(clips), moves, [clip.id])


@command("Transition")
def set_transition(
    project: Project,
    clip_ids: list[int],
    kind: str = "dissolve",
    length: int | None = None,
    **values: Any,
) -> Project:
    """Met une transition entre le clip précédent et chacun de ceux-ci. `kind` vide la retire.

    `values` : les autres champs de `Transition`. Ce qui n'est pas donné reste tel quel, ou prend
    la valeur de départ de l'effet si celui-ci change. Le son lié passe d'un plan à l'autre par
    un fondu croisé de même durée.
    """
    ids = project.with_partners(clip_ids)
    wanted = None
    if kind:
        now = project.get_clip(clip_ids[0]).transition if clip_ids else None
        start = {"length": round(project.fps / 2)}
        if now and now.kind == kind:
            start = asdict(now)
        elif now:
            start = {"length": now.length, "align": now.align, "ease": now.ease}
        if length is not None:
            values["length"] = max(1, length)
        wanted = transition_from(start | values | {"kind": kind})
    result = _change(project, ids, lambda clip: replace(clip, transition=wanted))
    if wanted and not any(result.mix_into(result.get_clip(i)) for i in clip_ids):
        raise ProjectError("Il faut deux clips collés sur la même piste")
    return result


@command("Ajouter un titre")
def add_title(
    project: Project,
    start: int,
    track_id: int = 0,
    length: int | None = None,
    anchored: bool = True,
    **values: Any,
) -> Project:
    title = title_from({"text": "Titre", **values})
    length = max(1, int(IMAGE_SECONDS * project.fps) if length is None else length)
    if track_id and project.get_track(track_id).kind != VIDEO:
        raise ProjectError("Un titre va sur une piste vidéo")
    clip = Clip(project.next_id, 0, track_id, max(0, start), length, title=title)
    clip = _in_scene(project, clip)
    project = replace(project, next_id=project.next_id + 1)
    if track_id == project.main_track.id:
        return _place_main(project, replace(clip, start=0), start)
    if not track_id:
        project, track_id = _add_track(project, VIDEO)
    project = _place_free(project, replace(clip, track_id=track_id))
    return _anchor(project, {clip.id}) if anchored else project


_RIG_START = {"light": {"x": -0.25, "y": -0.25, "z": -0.4}}


@command("Ajouter une caméra ou une lumière")
def add_rig(
    project: Project, kind: str, start: int, length: int, seen: list[int], **values: Any
) -> Project:
    """Pose une caméra ou une lumière sur sa propre piste. Les clips `seen` entrent dans l'espace :
    les autres restent à plat, devant elle."""
    if kind not in RIGS or kind == "slot":
        raise ProjectError(f"Clip inconnu : {kind}")
    look = check_look(look_from(_RIG_START.get(kind, {}) | values))
    clip = Clip(project.next_id, 0, 0, max(0, start), max(1, length), look=look, rig=kind)
    project = replace(project, next_id=project.next_id + 1)
    lanes = [t.id for t in project.tracks_of(VIDEO)[1:]]
    lane = next((i for i in lanes if _is_lane(project, i, kind, clip)), 0)
    if not lane:
        project, lane = _add_track(project, VIDEO)
    project = _place_free(project, replace(clip, track_id=lane))
    if not seen:
        return project
    return _change(project, seen, lambda c: replace(c, look=replace(c.look, space=True)))


def _is_lane(project: Project, track_id: int, kind: str, clip: Clip) -> bool:
    """Vrai si cette piste ne porte que des clips de cette sorte, et a la place."""
    line = project.on_track(track_id)
    alike = bool(line) and all(c.rig == kind for c in line)
    return alike and all(c.end <= clip.start or clip.end <= c.start for c in line)


@command("Sous-titres")
def add_subtitles(
    project: Project,
    cues: list[tuple[int, int, str]],
    replaced: list[int] = (),
    y: float = 0.4,
    **values: Any,
) -> Project:
    """Pose des titres sur une piste à eux : début et fin en images, puis texte.

    Chacun s'ancre au plan situé dessous. `replaced` : sous-titres précédents à retirer. `y` va du
    centre de l'image, 0, à son bord, 0,5.
    """
    project = _without(project, set(replaced))
    if not cues:
        raise ProjectError("Aucune parole trouvée")
    track, first = Track(project.next_id, VIDEO), project.next_id + 1
    look = look_from({"y": y})
    clips = [
        Clip(
            first + i,
            0,
            track.id,
            int(start),
            int(end) - int(start),
            look=look,
            title=title_from({**values, "text": text}),
        )
        for i, (start, end, text) in enumerate(cues)
    ]
    tracks = (*project.tracks_of(VIDEO), track, *project.tracks_of(AUDIO))
    project = replace(project, tracks=tracks, next_id=first + len(clips))
    project = project.with_clips([*project.clips, *clips])
    return _anchor(project, {c.id for c in clips})


@command("Modifier un titre")
def set_title(project: Project, clip_ids: list[int], **values: Any) -> Project:
    if any(project.get_clip(i).title is None for i in clip_ids):
        raise ProjectError("Ce clip n'est pas un titre")
    if "bold" in values:
        values = {"weight": 0} | values
    return _change(
        project, clip_ids, lambda c: replace(c, title=title_from(asdict(c.title) | values))
    )


@command("Nouvelle séquence")
def add_sequence(project: Project, name: str = "") -> Project:
    """Crée un montage vide, à poser ensuite dans un autre comme n'importe quel média."""
    return _add_sequence(project, name, None)


@command("Nouvelle scène 3D")
def add_scene(project: Project, name: str = "", seconds: float = 5.0) -> Project:
    """Crée une scène : une séquence dont les éléments sont dans l'espace, devant une caméra."""
    new, number = project.next_id, 1 + sum(m.is_scene for m in project.media)
    length = max(1, round(seconds * project.fps))
    tracks = Track(new, VIDEO), Track(new + 1, AUDIO)
    camera = Clip(new + 2, 0, new, 0, length, rig="camera")
    project = replace(project, next_id=new + 3)
    project = _add_sequence(project, name.strip() or f"Scène {number}", (tracks, (camera,)))
    scene = replace(project.media[-1], is_scene=True)
    return replace(project, media=(*project.media[:-1], scene))


_LAYER = {"space": True, "near": 0.25}
_LAYER_GAP = 0.5  # hauteurs de cadre entre deux couches ajoutées


def _in_scene(project: Project, clip: Clip) -> Clip:
    """Une image posée dans une scène ouverte y est vue par la caméra."""
    if not project.current or not project.get_media(project.current).is_scene:
        return clip
    return replace(clip, look=replace(clip.look, **_LAYER))


def _deepest(project: Project) -> float:
    videos = {t.id for t in project.tracks_of(VIDEO)}
    depths = [c.look.z for c in project.clips if c.track_id in videos and c.rig in ("", "slot")]
    return max(depths) + _LAYER_GAP if depths else 0.0


def _add_layer(project: Project, clip: Clip, z: float) -> Project:
    project, track = _add_track(project, VIDEO)
    look = replace(clip.look, z=min(z, LIMITS["z"][1]), **_LAYER)
    clip = replace(clip, id=project.next_id, track_id=track, look=look)
    project = replace(project, next_id=clip.id + 1)
    return project.with_clips([*project.clips, clip])


@command("Ajouter des couches")
def add_layers(project: Project, media_ids: list[int]) -> Project:
    """Pose des images dans l'espace, chacune derrière la précédente, pour toute la scène."""
    length = max(1, project.duration)
    for media_id in media_ids:
        media = project.get_media(media_id)
        if not media.has_video:
            raise ProjectError(f"{media.name} n'a pas d'image")
        most = project.max_length(media)
        clip = Clip(0, media_id, 0, 0, length if most is None else max(1, min(length, most)))
        if media.is_model:
            clip = replace(clip, look=replace(clip.look, scale=0.6))
        project = _add_layer(project, clip, _deepest(project))
    return project


@command("Poser des sons dans l'espace")
def add_sources(project: Project, media_ids: list[int], start: int = 0) -> Project:
    """Pose des sons au milieu du cadre, à partir de l'image `start`. Ils s'entendent de la caméra,
    et s'arrêtent avec ce qui est déjà là."""
    end, track = project.duration, project.tracks_of(AUDIO)[0].id
    start = max(0, start) if not end or start < end else 0
    clips = []
    for media_id in media_ids:
        media = project.get_media(media_id)
        if not media.has_audio:
            raise ProjectError(f"{media.name} n'a pas de son")
        most = project.max_length(media)
        length = round(media.duration * project.fps) if most is None else most
        length = max(1, min(length, end - start) if end else length)
        look = look_from({"placed": True})
        clips.append(Clip(project.next_id + len(clips), media_id, track, start, length, look=look))
    project = replace(project, next_id=project.next_id + len(clips))
    return _place_free(project, *clips)


@command("Attacher un son")
def carry_sounds(project: Project, clip_ids: list[int], to: int = 0) -> Project:
    """Attache des sons à un clip de l'espace : ils prennent sa place et la suivent. `to=0` les
    détache, là où ils sont à leur début."""
    held = project.get_clip(to) if to else None
    if held and (project.get_track(held.track_id).kind != VIDEO or held.rig == "camera"):
        raise ProjectError("Un son s'attache à une image, un titre, un objet ou une lumière")
    if any(project.get_track(project.get_clip(i).track_id).kind != AUDIO for i in clip_ids):
        raise ProjectError("Seul un son s'attache à un objet de l'espace")

    def change(clip: Clip) -> Clip:
        spot = (0.0, 0.0, 0.0) if to else project.place_of(clip, clip.start)
        if not to and not project.bearers(clip):
            return replace(clip, carrier=0)
        spot = {
            name: min(LIMITS[name][1], max(LIMITS[name][0], value))
            for name, value in zip(("x", "y", "z"), spot, strict=True)
        }
        kept = tuple(a for a in clip.animations if a.name not in spot)
        look = replace(clip.look, placed=True, **spot)
        return replace(clip, look=look, animations=kept, carrier=to)

    return _change(project, clip_ids, change)


@command("Ajouter un emplacement vidéo")
def add_slot(project: Project) -> Project:
    """Pose, derrière tout le reste, un écran que chaque montage remplit avec son propre clip."""
    clip = Clip(0, 0, 0, 0, max(1, project.duration), rig="slot")
    return _add_layer(project, clip, _deepest(project))


@command("Répartir en profondeur")
def spread_depth(
    project: Project,
    clip_ids: list[int],
    first: float = 0.0,
    gap: float = 0.5,
    chance: float = 0.0,
    seed: int = 0,
    order: str = "name",
) -> Project:
    """Range des couches l'une derrière l'autre, à partir de la profondeur `first`. `chance`, de 0 à
    1, dérègle les écarts. `order` : `name`, `depth` pour garder l'ordre actuel, ou `random`. Un
    emplacement vidéo reste derrière les autres couches."""
    if order not in ("name", "depth", "random"):
        raise ProjectError(f"Ordre inconnu : {order}")
    if not (math.isfinite(gap) and gap >= 0 and 0 <= chance <= 1):
        raise ProjectError("Écart ou hasard hors limites")
    clips = [project.get_clip(i) for i in dict.fromkeys(clip_ids)]
    dice = random.Random(seed)
    if order == "name":
        clips.sort(key=lambda c: (_natural(project.source(c).name), c.id))
    elif order == "depth":
        clips.sort(key=lambda c: (c.look.z, c.id))
    else:
        clips.sort(key=lambda c: c.id)
        dice.shuffle(clips)
    clips.sort(key=lambda c: c.rig == "slot")
    places = {
        c.id: first + gap * (i + (chance * dice.uniform(-0.5, 0.5) if i else 0))
        for i, c in enumerate(clips)
    }
    low, high = LIMITS["z"]
    if any(not low <= z <= high for z in places.values()):
        raise ProjectError("Ces couches iraient trop loin : réduire l'écart")

    def change(clip: Clip) -> Clip:
        kept = tuple(a for a in clip.animations if a.name != "z")
        return replace(clip, look=replace(clip.look, z=places[clip.id]), animations=kept)

    return _change(project, places, change)


@command("Traverser la scène")
def cross_scene(project: Project, clip_id: int) -> Project:
    """Anime une caméra du premier calque de la scène jusqu'au plus éloigné, qui remplit le cadre
    à l'arrivée s'il a sa taille d'origine."""
    camera = project.get_clip(clip_id)
    if camera.rig != "camera":
        raise ProjectError("Choisir une caméra")
    videos = {t.id for t in project.tracks_of(VIDEO)}
    layers = [c for c in project.clips if c.track_id in videos and c.rig in ("", "slot")]
    layers = [c for c in layers if c.look.space]
    if len({c.look.z for c in layers}) < 2:
        raise ProjectError("Il faut au moins deux couches à des profondeurs différentes")
    if camera.length < 2:
        raise ProjectError("Cette caméra est trop courte")
    first, last = (find(layers, key=lambda c: c.look.z) for find in (min, max))
    # Un emplacement vidéo est le but du voyage, même si une couche est plus loin encore.
    last = next((c for c in reversed(layers) if c.rig == "slot"), last)
    ways = {name: (0.0, getattr(last.look, name)) for name in ("x", "y")}
    ways |= {"z": (first.look.z, last.look.z)}
    kept = [a for a in camera.animations if a.name not in ways]
    moves = [
        Animation(name, (Key(0, start), Key(camera.length - 1, end)))
        for name, (start, end) in ways.items()
        if start != end
    ]
    look = replace(camera.look, x=0.0, y=0.0, z=first.look.z, turn_x=0.0, turn_y=0.0, rotation=0.0)
    kept = [a for a in kept if a.name not in ("turn_x", "turn_y", "rotation")]
    changed = replace(camera, look=look, animations=(*kept, *moves))
    return _change(project, {clip_id}, lambda _clip: changed)


def _natural(name: str) -> list:
    """`décor 2` avant `décor 10`."""
    return [
        (0, int(p), "") if p.isdigit() else (1, 0, p) for p in re.split(r"(\d+)", name.casefold())
    ]


@command("Filmer dans une scène")
def film(project: Project, clip_ids: list[int], scene_id: int) -> Project:
    """Remplace des clips par une scène, dont l'emplacement vidéo les montre avec tous leurs
    réglages. Leur place, leur durée et leur son ne changent pas."""
    scene = project.get_media(scene_id)
    if not scene.is_scene or scene_id == project.current:
        raise ProjectError("Choisir une scène")
    if not any(c.rig == "slot" for c in project.opened(scene_id).clips):
        raise ProjectError("Cette scène n'a pas d'emplacement vidéo")
    if any(project.get_clip(i).rig for i in clip_ids):
        raise ProjectError("Une caméra ou une lumière ne se filme pas")
    names = [project.source(project.get_clip(i)).name for i in clip_ids]
    project = nest(project, clip_ids, names[0] if len(names) == 1 else "")
    inside = project.media[-1].id
    return project.with_clips(
        replace(c, media_id=scene_id, fill=inside) if c.media_id == inside else c
        for c in project.clips
    )


@command("Sortir de la scène")
def unfilm(project: Project, clip_ids: list[int]) -> Project:
    """Remet à plat ce que des scènes montraient dans leur emplacement vidéo."""
    if not all(project.get_clip(i).fill for i in clip_ids):
        raise ProjectError("Ce clip n'est pas filmé dans une scène")
    ids = project.with_partners(clip_ids)
    return _change(project, ids, lambda c: replace(c, media_id=c.fill or c.media_id, fill=0))


@command("Poser un effet")
def add_effect(
    project: Project,
    content: dict[str, Any],
    name: str = "Effet",
    clip_ids: list[int] | None = None,
    start: int = 0,
) -> Project:
    """Pose un effet enregistré sur des clips, à la durée de chacun. Un effet sans emplacement vidéo
    se pose au-dessus d'eux, ou à partir de l'image `start` si aucun n'est donné. `content` : voir
    `reusable.gather`."""
    name = name.strip() or "Effet"
    small, root, _recipe = reusable.read(content)
    slot = reusable.has_slot(small.opened(root))
    clips = [project.get_clip(i) for i in dict.fromkeys(clip_ids or ())]
    if any(project.get_track(c.track_id).kind != VIDEO or c.rig for c in clips):
        raise ProjectError("Un effet se pose sur une vidéo, une image ou un titre")
    if slot and not clips:
        raise ProjectError("Choisir les clips qui reçoivent l'effet")
    for clip in clips:
        project, scene = reusable.implant(project, content, clip.length, name)
        if slot:
            project = _dressed(project, clip, scene)
        else:
            project = _overlaid(project, scene, clip.start, clip.length, clip.track_id)
    if not clips:
        project, scene = reusable.implant(project, content, None, name)
        length = round(project.get_media(scene).duration * project.fps)
        project = _overlaid(project, scene, max(0, start), length, project.main_track.id)
    return project


def _dressed(project: Project, clip: Clip, scene: int) -> Project:
    """Le clip, filmé dans l'effet. Ses transitions restent entre lui et le plan d'avant."""
    kinds = {t.id: t.kind for t in project.tracks}
    group = [project.get_clip(i) for i in project.with_partners([clip.id])]
    mixes = {kinds[c.track_id]: c.transition for c in group if c.transition}
    heard = {kinds[c.track_id] for c in group}
    if mixes:
        project = _change(project, [c.id for c in group], lambda c: replace(c, transition=None))
    project = film(project, [clip.id], scene)
    inside = project.media[-1]
    inside = replace(inside, name=project.get_media(scene).name, effect=Recipe())
    project = replace(project, media=(*project.media[:-1], inside))
    kinds = {t.id: t.kind for t in project.tracks}
    new = [c.id for c in project.clips if c.media_id == scene]
    if AUDIO not in heard and not _heard(project, scene):
        silent = {i for i in new if kinds[project.get_clip(i).track_id] == AUDIO}
        project, new = _without(project, silent), [i for i in new if i not in silent]
    return _change(
        project, new, lambda c: replace(c, transition=mixes.get(kinds[c.track_id], c.transition))
    )


def _heard(project: Project, scene: int) -> bool:
    inside = project.opened(scene)
    return any(inside.on_track(t.id) for t in inside.tracks_of(AUDIO))


def _overlaid(project: Project, scene: int, start: int, length: int, over: int) -> Project:
    """Pose un effet sans emplacement vidéo, au-dessus de la piste `over`."""
    pictures = [t.id for t in project.tracks_of(VIDEO)]
    above = pictures[pictures.index(over) + 1 :]
    if not above:
        project, track = _add_track(project, VIDEO)
        above = [track]
    first = project.next_id
    clip = Clip(first, scene, above[0], start, length, link=first)
    sound = replace(clip, id=first + 1, track_id=project.tracks_of(AUDIO)[0].id)
    project = _place_free(replace(project, next_id=first + 2), clip)
    if not _heard(project, scene):
        return _anchor(project, {first})
    return _anchor(_place_free(project, sound), {first})


def _effect_of(project: Project, clip_id: int) -> Media:
    media = project.source(project.get_clip(clip_id))
    if not media.effect or not media.effect.source:
        raise ProjectError("Ce clip n'a pas d'effet enregistré")
    return media


@command("Séparer un effet")
def own_effects(project: Project, clip_ids: list[int]) -> Project:
    """Donne à chaque clip sa propre copie de son effet, si d'autres la montrent aussi : la modifier
    ne changera que lui."""
    for clip_id in clip_ids:
        media, mine = _effect_of(project, clip_id), project.with_partners([clip_id])
        shown = [c.id for s in project.sequences for c in s.clips if c.media_id == media.id]
        if set(shown) <= mine:
            continue
        project, number = reusable.twin(project, media.id)
        project = _change(
            project, mine,
            lambda c, old=media.id, new=number: replace(c, media_id=new) if c.media_id == old else c
        )  # fmt: skip
    return project


def _change_effects(project: Project, clip_ids: list[int], change) -> Project:
    project = own_effects(project, clip_ids)
    for clip_id in dict.fromkeys(clip_ids):
        media = _effect_of(project, clip_id)
        sequence = reusable.content_of(project, media.id)
        sequence, recipe = change(project.get_clip(clip_id), sequence, media.effect)
        project = reusable.with_content(project, sequence, recipe)
    return project


@command("Régler un effet")
def turn_knob(project: Project, clip_ids: list[int], knob: int, value: Any) -> Project:
    """Change un des réglages que montre un effet, le numéro `knob` à partir de 0. Pour un réglage
    animé, `value` est la force de son mouvement : 1 le laisse tel quel."""
    return _change_effects(
        project,
        clip_ids,
        lambda _clip, sequence, recipe: reusable.turned(sequence, recipe, knob, value),
    )


@command("Adapter un effet")
def fit_effects(project: Project, clip_ids: list[int], pace: float | None = None) -> Project:
    """Remet des effets à la durée de leur clip. `pace` change la vitesse de leurs mouvements."""

    def fit(clip: Clip, sequence: Sequence, recipe: Recipe):
        return reusable.fitted(project, sequence, recipe, clip.length, pace)

    begun = {i: project.get_clip(i) for i in clip_ids}
    if any(c.source_in or c.paced for c in begun.values()):
        raise ProjectError("Ce clip a été coupé ou accéléré : son effet garde sa durée")
    return _change_effects(project, clip_ids, fit)


@command("Retirer un effet")
def drop_effects(project: Project, clip_ids: list[int]) -> Project:
    """Rend à des clips ce qu'ils étaient avant leur effet."""
    for clip_id in dict.fromkeys(clip_ids):
        if (clip := project.find_clip(clip_id)) is None:  # parti avec le précédent
            continue
        _effect_of(project, clip_id)
        group = project.with_partners([clip_id])
        if not clip.fill:
            project = _without(project, group)
            continue
        inside = reusable.content_of(project, clip.fill)
        outer = [project.get_clip(i) for i in group]
        if not all(_plain(c) for c in outer) or len(inside.clips) > len(outer):
            project = unfilm(project, [clip_id])
            continue
        kinds = {t.id: t.kind for t in (*project.tracks, *inside.tracks)}
        clips = {kinds[c.track_id]: c for c in inside.clips}
        if len(clips) < len(inside.clips):
            project = unfilm(project, [clip_id])
            continue
        restored = {c.id: _restored(project, c, clips.get(kinds[c.track_id])) for c in outer}
        project = project.with_clips(
            c for old in project.clips if (c := restored.get(old.id, old)) is not None
        )
    return project


def _plain(clip: Clip) -> bool:
    return not clip.paced and not clip.animations and clip.look == Look()


def _restored(project: Project, outer: Clip, inner: Clip | None) -> Clip | None:
    """Le clip d'origine, à la place de l'effet qui le montrait."""
    if inner is None:
        return None
    begin = round(outer.source_in * project.fps)
    if begin > inner.start:
        inner = _cut_edge(project, inner, "start", begin)
    if begin + outer.length < inner.end:
        inner = _cut_edge(project, inner, "end", begin + outer.length)
    return replace(
        inner, id=outer.id, track_id=outer.track_id, start=outer.start, link=outer.link,
        anchor=outer.anchor, transition=outer.transition,
    )  # fmt: skip


@command("Ouvrir une séquence")
def open_sequence(project: Project, sequence_id: int = 0) -> Project:
    """Change la séquence montée. 0 est le montage principal."""
    return _measured(_measured(project).opened(sequence_id))


@command("Imbriquer")
def nest(project: Project, clip_ids: list[int], name: str = "") -> Project:
    """Remplace des clips, et ceux qui leur sont liés, par une séquence qui les contient."""
    ids = project.with_partners(clip_ids)
    inside = [c for c in project.clips if c.id in ids]
    if not inside:
        raise ProjectError("Sélectionner les clips à imbriquer")
    start, end = min(c.start for c in inside), max(c.end for c in inside)
    used = {c.track_id for c in inside}
    main = project.main_track.id
    pictures = [t.id for t in project.tracks_of(VIDEO) if t.id in used]
    outer = _without(project, ids)

    # Les pistes utilisées sont recopiées, avec de nouveaux numéros.
    new, renamed, tracks = project.next_id, {}, []
    for kind in (VIDEO, AUDIO):
        kept = [t for t in project.tracks_of(kind) if t.id in used] or [Track(0, kind)]
        for track in kept:
            renamed[track.id] = new
            tracks.append(replace(track, id=new))
            new += 1
    clips = [
        replace(
            c,
            start=c.start - start,
            track_id=renamed[c.track_id],
            anchor=c.anchor if c.anchor in ids else 0,
        )
        for c in inside
    ]
    outer = _add_sequence(replace(outer, next_id=new), name, (tuple(tracks), tuple(clips)))
    media = outer.media[-1]
    # Sur la piste principale, un titre qui débordait sur le plan voisin est rogné, pas ses clips.
    line = [c for c in inside if c.track_id == main]
    low, high = start, end
    if line:
        first, last = line[0].start, line[-1].end
        low = max([low, *(c.end for c in outer.on_track(main) if c.end <= first)])
        high = min([high, *(c.start for c in outer.on_track(main) if c.start >= last)])
    on_main = bool(line) and all(c.end <= low or c.start >= high for c in outer.on_track(main))
    if not on_main:
        low, high = start, end
    first = outer.next_id
    source_in = Fraction(low - start) / project.fps
    clip = Clip(first, media.id, 0, low, high - low, source_in, link=first)
    outer = replace(outer, next_id=first + 1)
    if on_main:
        outer = outer.with_clips([*outer.clips, replace(clip, track_id=main)])
    else:
        track_id = next((t for t in pictures if t != main), 0)
        outer, track_id = (outer, track_id) if track_id else _add_track(outer, VIDEO)
        outer = _anchor(_place_free(outer, replace(clip, track_id=track_id)), {first})
    sound = replace(clip, id=outer.next_id, track_id=outer.tracks_of(AUDIO)[0].id)
    outer = _place_free(replace(outer, next_id=outer.next_id + 1), sound)
    return _anchor(outer, {c.id for c in outer.clips if c.anchor in ids})


@command("Coller")
def paste_clips(project: Project, clips: list[dict[str, Any]], start: int) -> Project:
    """Pose des copies de clips, écrites par `clip_to_dict`, à partir de l'image `start`.

    Liens et ancrages entre copies sont gardés. Une copie de la piste principale y retourne et
    pousse la suite s'il le faut. `main` et `kind` disent d'où venait chaque clip.
    """
    if not clips:
        raise ProjectError("Rien à coller")
    copies = [(clip_from_dict(c), bool(c["main"]), str(c["kind"])) for c in clips]
    copies.sort(key=lambda c: (not c[1], c[0].start))
    for clip, *_ in copies:
        if not clip.made:
            project.get_media(clip.media_id)
    first, home = project.next_id, project.main_track.id
    numbers = {clip.id: first + i for i, (clip, *_) in enumerate(copies)}
    links = {clip.link: numbers[clip.id] for clip, *_ in copies if clip.link}
    project = replace(project, next_id=first + len(copies))
    shift = max(0, start) - min(clip.start for clip, *_ in copies)
    new, targets = [], {}
    for clip, main, kind in copies:
        origin = clip.track_id, kind
        if not main and origin not in targets:
            tracks = [t.id for t in project.tracks_of(kind) if t.id != home]
            if tracks:
                targets[origin] = clip.track_id if clip.track_id in tracks else tracks[0]
            else:
                project, targets[origin] = _add_track(project, kind)
        new.append(
            replace(
                clip,
                id=numbers[clip.id],
                track_id=home if main else targets[origin],
                start=clip.start + shift,
                link=links.get(clip.link, 0),
                anchor=numbers.get(clip.anchor, 0),
                carrier=numbers.get(clip.carrier, clip.carrier),
            )
        )
    ids = {c.id for c in new}
    project = project.with_clips([*project.clips, *new])
    project = _slide(project, ids, new[0], new[0].start, True, ids)
    return _anchor(
        project, {numbers[c.id] for c, *_ in copies if c.anchor and c.anchor not in numbers}
    )


@command("Coller les réglages")
def paste_look(
    project: Project, clip_ids: list[int], source: dict[str, Any], color: bool = False
) -> Project:
    """Donne à ces clips les réglages, les fondus et les images clés d'un autre, ou seulement son
    étalonnage."""
    model = clip_from_dict(source)
    names = (*COLOR_FIELDS, "zones") if color else tuple(f.name for f in fields(model.look))
    values = {name: getattr(model.look, name) for name in names}
    new = tuple(a for a in model.animations if _field(a.name) in names)

    def change(clip: Clip) -> Clip:
        kept = tuple(a for a in clip.animations if _field(a.name) not in names)
        own = {}
        if clip.media_id != model.media_id:  # calculés sur les images d'un autre fichier
            own = {name: getattr(clip.look, name) for name in ("subject", "between")}
        return replace(clip, look=replace(clip.look, **values | own), animations=kept + new)

    return _change(project, clip_ids, change)


@command("Repère")
def toggle_marker(project: Project, frame: int) -> Project:
    """Pose un repère, ou retire celui qui s'y trouve."""
    here = Marker(project.current, max(0, frame))
    kept = [m for m in project.markers if (m.sequence, m.at) != (here.sequence, here.at)]
    if len(kept) == len(project.markers):
        kept.append(here)
    return _with_markers(project, kept)


@command("Poser des repères")
def add_markers(
    project: Project, frames: list[int], name: str = "", instead: list[int] | None = None
) -> Project:
    """Pose un repère à chacun de ces instants, sauf s'il y en a déjà un. Ceux de `instead` leur
    laissent la place."""
    if old := set(instead or ()) - set(frames):
        project = _without_markers(project, old)
    known = {m.at for m in project.shown_markers}
    new = {max(0, int(frame)) for frame in frames} - known
    if not new and not old:
        raise ProjectError("Aucun repère à ajouter")
    added = (Marker(project.current, at, name.strip()) for at in sorted(new))
    return _with_markers(project, [*project.markers, *added])


@command("Retirer les repères")
def clear_markers(project: Project) -> Project:
    """Retire tous les repères de la séquence ouverte."""
    if not project.shown_markers:
        raise ProjectError("Aucun repère")
    return _with_markers(project, [m for m in project.markers if m.sequence != project.current])


@command("Retirer des repères")
def delete_markers(project: Project, frames: list[int]) -> Project:
    """Retire les repères posés à ces instants."""
    left = _without_markers(project, set(frames))
    if len(left.markers) == len(project.markers):
        raise ProjectError("Aucun repère")
    return left


@command("Déplacer des repères")
def move_markers(project: Project, frames: list[int], delta: int) -> Project:
    """Décale ensemble les repères posés à ces instants."""
    chosen = [m for m in project.shown_markers if m.at in set(frames)]
    if not chosen:
        raise ProjectError("Repère introuvable")
    delta = max(delta, -min(m.at for m in chosen))
    moved = [replace(m, at=m.at + delta) for m in chosen]
    left = _without_markers(project, {m.at for m in (*chosen, *moved)})
    return _with_markers(project, [*left.markers, *moved])


@command("Modifier un repère")
def set_marker(
    project: Project, frame: int, to: int | None = None, name: str | None = None
) -> Project:
    """Déplace ou renomme un repère."""
    old = next((m for m in project.shown_markers if m.at == frame), None)
    if old is None:
        raise ProjectError("Repère introuvable")
    new = replace(
        old,
        at=frame if to is None else max(0, to),
        name=old.name if name is None else name.strip(),
    )
    others = [
        m for m in project.markers if m != old and (m.sequence, m.at) != (new.sequence, new.at)
    ]
    return _with_markers(project, [*others, new])


def _without_markers(project: Project, frames: set[int]) -> Project:
    kept = (m for m in project.markers if m.sequence != project.current or m.at not in frames)
    return replace(project, markers=tuple(kept))


def _with_markers(project: Project, markers: list[Marker]) -> Project:
    return replace(project, markers=tuple(sorted(markers, key=lambda m: (m.sequence, m.at))))


@command("Activer ou couper une piste")
def set_track(
    project: Project,
    track_id: int,
    enabled: bool | None = None,
    solo: bool | None = None,
    name: str | None = None,
) -> Project:
    """Coupe une piste, l'écoute seule ou la nomme."""
    given = {"enabled": enabled, "solo": solo, "name": name and name.strip()[:60]}
    values = {key: value for key, value in given.items() if value is not None}
    new = replace(project.get_track(track_id), **values)
    return replace(project, tracks=tuple(new if t.id == track_id else t for t in project.tracks))


# --- Outils --------------------------------------------------------------------------------


def trim_limits(
    project: Project, clip: Clip, edge: str, ripple: bool = False, linked: bool = True
) -> tuple[int, int]:
    """Images extrêmes où peut aller un bord, selon la matière et les clips voisins."""
    if edge not in ("start", "end"):
        raise ProjectError(f"Bord inconnu : {edge}")
    # Avec recalage, le clip ne bouge pas : il peut gagner de la matière même calé à zéro.
    low, high = -_FAR if ripple else 0, _FAR
    for c in _trim_group(project, clip, edge, linked):
        image = project.source(c).is_image
        # Avec recalage, les voisins de la piste principale s'écartent au lieu de gêner.
        free = ripple and (c.track_id == project.main_track.id or c.link)
        before, after = (None, None) if free else project.neighbours(c)
        if edge == "start":
            low = max(low, before.end if before else low)
            if not image:
                low = max(low, c.start - _reach(project, c, "start"))
            elif ripple:
                low = max(low, c.start)
            high = min(high, c.end - 1)
        else:
            low = max(low, c.start + 1)
            if not image:
                high = min(high, c.end + _reach(project, c, "end"))
            high = min(high, after.start if after else high)
    return low, high


def _reach(project: Project, clip: Clip, edge: str) -> int:
    """Nombre d'images que l'on peut regagner d'un côté, dans la limite de la source."""
    media = project.source(clip)
    if clip.steady:
        if edge == "start":
            return int(clip.source_in * project.fps / clip.speed)
        available = project.max_length(media)
        if available is None:
            return _FAR
        room = (media.duration - clip.source_in) * project.fps / clip.speed
        return max(0, int(room) - clip.length)
    # Vitesse variable : la pente se prolonge, tant que la vitesse et la source le permettent.
    low, high = 0, 10 * clip.length
    while low < high:
        middle = (low + high + 1) // 2
        frame = clip.end + middle if edge == "end" else clip.start - middle
        if _fits(project, media, _cut_edge(project, clip, edge, frame)):
            low = middle
        else:
            high = middle - 1
    return low


def _fits(project: Project, media: Media, clip: Clip) -> bool:
    if clip.source_in < 0:
        return False
    if not all(SPEEDS[0] <= s <= SPEEDS[1] for s in (clip.speed, clip.speed_end)):
        return False
    endless = project.max_length(media) is None
    return endless or clip.source_time(clip.end, project.fps) <= media.duration


def _cut_edge(project: Project, clip: Clip, edge: str, frame: int) -> Clip:
    """Le clip avec un bord ailleurs : ce qu'il montre à un instant donné ne change pas."""
    if edge == "end":
        return replace(clip, length=frame - clip.start, speed_end=clip.speed_at(frame))
    image = project.source(clip).is_image
    return replace(
        clip,
        start=frame,
        length=clip.end - frame,
        source_in=Fraction(0) if image else clip.source_time(frame, project.fps),
        speed=clip.speed_at(frame),
        ramp=pace.shifted(clip.ramp, clip.start - frame),
        animations=tuple(
            Animation(a.name, tuple(replace(k, at=k.at + clip.start - frame) for k in a.keys))
            for a in clip.animations
        ),
    )


def _nearby_keys(clip: Clip, side: int) -> Clip:
    """Oublie les images clés à plus de `side` images hors du clip : des centaines de morceaux ne
    gardent pas chacun toute l'animation d'origine. Ce qui se voit ne change pas."""

    def near(animation: Animation) -> Animation:
        places = [k.at for k in animation.keys]
        first = max(0, bisect_right(places, -side) - 1)  # la dernière d'avant compte encore
        last = bisect_left(places, clip.length + side) + 1
        return Animation(animation.name, animation.keys[first:last])

    if sum(len(a.keys) for a in clip.animations) < 50:
        return clip
    return replace(clip, animations=tuple(map(near, clip.animations)))


def _change(project: Project, clip_ids: Iterable[int], change: Callable[[Clip], Clip]) -> Project:
    ids = set(clip_ids)
    for clip_id in ids:
        project.get_clip(clip_id)
    return project.with_clips(change(c) if c.id in ids else c for c in project.clips)


def _field(name: str) -> str:
    """Champ de `Look` qui contient ce réglage."""
    number, field = part_of(name)
    if number > SOUND_PART:
        return "sounds" if is_sound(number) else "pins"
    return "nodes" if number < 0 else "zones" if number else field


def _position(clip: Clip, frame: int) -> int:
    """Place d'une image clé dans le clip, ramenée à l'intérieur."""
    return min(clip.length - 1, max(0, frame - clip.start))


def _with_key(animation: Animation, at: int, value: float) -> Animation:
    old = [k for k in animation.keys if k.at <= at]
    ease = old[-1].ease if old else SMOOTH
    keys = [k for k in animation.keys if k.at != at] + [Key(at, value, ease)]
    return Animation(animation.name, tuple(sorted(keys, key=lambda k: k.at)))


def _without_key(animation: Animation, at: int) -> Animation:
    return Animation(animation.name, tuple(k for k in animation.keys if k.at != at))


def _animate(clip: Clip, animation: Animation, value: float | None = None) -> Clip:
    """Remplace une animation. Vide, elle laisse la place à une valeur fixe."""
    others = [a for a in clip.animations if a.name != animation.name]
    if animation.keys:
        return replace(clip, animations=(*others, animation))
    look = clip.look if value is None else clip.look.changed({animation.name: value})
    return replace(clip, look=look, animations=tuple(others))


def _add_sequence(project: Project, name: str, content) -> Project:
    number = 1 + sum(m.is_sequence for m in project.media)
    new = project.next_id
    if content is None:
        content = (Track(new, VIDEO), Track(new + 1, AUDIO)), ()
        new += 2
    media = Media(
        id=new,
        path="",
        name=name.strip() or f"Séquence {number}",
        duration=Fraction(max((c.end for c in content[1]), default=1)) / project.fps,
        has_video=True,
        has_audio=True,
        width=project.width,
        height=project.height,
        is_sequence=True,
    )
    return replace(
        project,
        media=(*project.media, media),
        others=(*project.others, Sequence(new, *content)),
        next_id=new + 1,
    )


def _measured(project: Project) -> Project:
    """Met à jour la durée du média qui représente la séquence ouverte."""
    if not project.current:
        return project
    duration = max(1, project.duration) / project.fps
    return replace(
        project,
        media=tuple(
            replace(m, duration=duration) if m.id == project.current else m for m in project.media
        ),
    )


def _trim_group(project: Project, clip: Clip, edge: str, linked: bool) -> list[Clip]:
    """Le clip et ses clips liés dont le bord est au même endroit."""
    partners = project.partners(clip) if linked else []
    return [clip, *(c for c in partners if getattr(c, edge) == getattr(clip, edge))]


def _others(project: Project, held: Clip, others: Iterable[int], linked: bool) -> list[Clip]:
    """Les autres clips à rogner avec `held` : un seul par plan, du même genre si possible."""
    kinds, wanted = {t.id: t.kind for t in project.tracks}, set(others) - {held.id}
    kind = kinds[held.track_id]
    chosen = [c for c in project.clips if c.id in wanted]
    if not linked:
        return [c for c in chosen if kinds[c.track_id] == kind]
    seen, kept = {held.link}, []
    for c in sorted(chosen, key=lambda c: kinds[c.track_id] != kind):
        if not c.link or c.link not in seen:
            kept.append(c)
            seen.add(c.link)
    return kept


def _other(wanted: int, own: int) -> int:
    return wanted if wanted != own else 0


def _without(project: Project, ids: set[int]) -> Project:
    """Retire des clips, sans toucher aux ancrages : `_prune` libère ceux qui pendent."""
    return replace(project, clips=tuple(c for c in project.clips if c.id not in ids))


def _prune(project: Project) -> Project:
    """Fin de chaque commande : retire les ancrages, liens, transitions et pistes sans objet."""
    ids, main = {c.id for c in project.clips}, project.main_track.id
    base = {c.link or -c.id for c in project.clips if c.track_id == main}
    used = {c.track_id for c in project.clips}
    links = Counter(c.link for c in project.clips)
    ends = {(c.track_id, c.end) for c in project.clips}
    first = {project.tracks_of(kind)[0].id for kind in (VIDEO, AUDIO)}
    clips = []
    for c in project.clips:
        if c.anchor and (c.anchor not in ids or (c.link or -c.id) in base):
            c = replace(c, anchor=0)  # un plan de la piste principale ne suit personne
        if c.link and links[c.link] < 2:
            c = replace(c, link=0)
        if c.carrier and c.carrier not in ids:
            c = replace(c, carrier=0)
        if c.transition and (c.track_id, c.start) not in ends:
            c = replace(c, transition=None)
        clips.append(c)
    clips = tuple(clips)
    tracks = tuple(t for t in project.tracks if t.id in used or t.id in first)
    if clips == project.clips and tracks == project.tracks:
        return project
    return replace(project, clips=clips, tracks=tracks)


def _anchor(project: Project, ids: set[int]) -> Project:
    """Ancre chaque clip au plan principal sous son début. Un son lié va avec son image."""
    main = project.main_track.id
    line = project.on_track(main)
    starts, pictures = [c.start for c in line], _pictures(project)

    def anchored(clip: Clip) -> Clip:
        if clip.id not in ids:
            return clip
        head = pictures.get(clip.link, clip)
        under = bisect_right(starts, head.start) - 1
        alone = head.track_id == main or under < 0 or head.start >= line[under].end
        leader = 0 if alone else line[under].id
        return clip if clip.anchor == leader else replace(clip, anchor=leader)

    return project.with_clips(map(anchored, project.clips))


def _pictures(project: Project) -> dict[int, Clip]:
    """L'image de chaque lien : c'est elle qui décide pour son son."""
    tracks = {t.id for t in project.tracks_of(VIDEO)}
    return {c.link: c for c in project.clips if c.link and c.track_id in tracks}


def _split(project: Project, frame: int, targets: list[Clip]) -> Project:
    new = project.next_id
    renamed = {c.id: new + i for i, c in enumerate(targets)}
    links = {}
    for c in targets:
        links.setdefault(c.link, renamed[c.id])
    clips = []
    for c in project.clips:
        # Ce qui était ancré après la coupe suit désormais la moitié droite.
        anchor = renamed.get(c.anchor, c.anchor) if c.start >= frame else c.anchor
        if c.id not in renamed:
            clips.append(replace(c, anchor=anchor))  # `Project.bearers` retrouve les deux moitiés
            continue
        left = replace(_cut_edge(project, c, "end", frame), look=replace(c.look, fade_out=0.0))
        right = replace(
            _cut_edge(project, c, "start", frame),
            id=renamed[c.id],
            transition=None,
            link=links[c.link] if c.link else 0,
            anchor=renamed.get(c.anchor, c.anchor),
            look=replace(c.look, fade_in=0.0),
        )
        clips += [left, right]
    return replace(project, next_id=new + len(targets)).with_clips(clips)


def _change_tracks(
    project: Project, held: Clip, group: list[Clip], track_id: int | None
) -> Project:
    """Met `held` sur une autre piste, et les clips du groupe du même genre autant plus loin."""
    kind = project.get_track(held.track_id).kind
    if track_id and project.get_track(track_id).kind != kind:
        raise ProjectError("Cette piste ne convient pas à ce clip")
    if track_id in (None, held.track_id):
        return project
    tracks = [t.id for t in project.tracks_of(kind)]
    rows = {c.id: tracks.index(c.track_id) for c in group if c.track_id in tracks}
    wanted = tracks.index(track_id) if track_id else len(tracks)
    step = max(-min(rows.values()), wanted - rows[held.id])
    while len(tracks) <= max(rows.values()) + step:
        project, new = _add_track(project, kind)
        tracks.append(new)
    return project.with_clips(
        replace(c, track_id=tracks[rows[c.id] + step]) if c.id in rows else c for c in project.clips
    )


def _slide(
    project: Project, ids: set[int], held: Clip, start: int, landing: bool, new: set[int]
) -> Project:
    """Amène `held` près de `start`, et avec lui tout le groupe `ids`, dont il fait partie.

    `landing` : le groupe arrive sur la piste principale au lieu de s'y déplacer. `new` : clips
    qui viennent de changer de piste, donc à placer même s'ils ne bougent pas. Les clips du groupe
    perdent leur ancre, sauf si elle est dans le groupe.
    """
    group = [c for c in project.clips if c.id in ids]
    line = project.on_track(project.main_track.id)
    block, rest = [c for c in line if c.id in ids], [c for c in line if c.id not in ids]
    inside = {c.id for c in block}
    carried = project.with_partners(inside | {c.id for c in group if c.anchor in inside})
    alone = [c for c in group if c.id not in carried]
    wanted = start - held.start
    delta = max(wanted, -min(c.start for c in group))
    moves = {}
    if block:
        # Posé contre le dernier clip, le bloc prend rang après lui au lieu de laisser un trou.
        last = bool(rest) and not landing and block[0].start + delta == rest[-1].end
        if _room(rest, block, delta) and not last and (landing or delta == wanted):
            starts = {c.id: c.start + delta for c in block}
        else:
            leader = _leader(project, held, block)
            aim, low = max(0, leader.start + wanted), -min(c.start for c in group)
            starts = _insert(rest, block, leader, aim, low, landing)
            if held.id in carried:
                delta = starts[leader.id] - leader.start
        moves = {c.id: starts.get(c.id, c.start) - c.start for c in line}
    if alone:
        moves |= dict.fromkeys((c.id for c in alone), max(delta, -min(c.start for c in alone)))
    project = project.with_clips(
        replace(c, anchor=0) if c.id in ids and c.anchor and c.anchor not in ids else c
        for c in project.clips
    )
    return _shift(project, moves, new)


def _leader(project: Project, held: Clip, block: list[Clip]) -> Clip:
    """Le plan de `block` qui correspond à `held` : lui-même, son image, ou celui qu'il suit."""
    near = project.with_partners({held.id})
    near |= {c.anchor for c in project.clips if c.id in near}
    under = [c for c in block if c.start <= held.start < c.end]
    return next((c for c in block if c.id in near), (under or block)[0])


def _insert(
    rest: list[Clip], block: list[Clip], leader: Clip, aim: int, low: int, landing: bool
) -> dict[int, int]:
    """Début de chaque clip de la piste principale quand `block` arrive, `leader` près de `aim`.

    Ce qu'il y a dans `rest` ne bouge pas s'il y a la place. Sinon le bloc prend rang entre deux
    clips, ou après le dernier : la suite est poussée, et les trous qu'il laisse sont comblés. Des
    clips épars se rassemblent, et ceux qui viennent d'une autre piste (`landing`) se collent.
    `low` : décalage le plus à gauche que permet le reste de la sélection.
    """
    starts, ends = [c.start for c in rest], [c.end for c in rest]
    under = bisect_right(starts, aim) - 1
    inside = under >= 0 and aim < ends[under]
    if inside:
        aim = starts[under] if aim - starts[under] < rest[under].length / 2 else ends[under]
    rank = bisect_right(ends, aim)
    ranks = {c.id: bisect_left(starts, c.start) for c in block}
    known = {c.id: c.start for c in rest}

    if not landing and rank == ranks[leader.id]:  # le même rang : il glisse entre ses voisins
        before = [ends[ranks[c.id] - 1] - c.start for c in block if ranks[c.id]]
        after = [starts[ranks[c.id]] - c.end for c in block if ranks[c.id] < len(rest)]
        move = min([max([low, aim - leader.start, *before]), *after])
        return known | {c.id: c.start + move for c in block}

    runs: list[list[Clip]] = []  # clips du bloc qui se suivent sans personne entre eux
    for c in block:
        if runs and not landing and ranks[c.id] == ranks[runs[-1][0].id]:
            runs[-1].append(c)
        else:
            runs.append([c])
    lengths = [run[-1].end - run[0].start for run in runs]
    *offsets, length = accumulate(lengths, initial=0)
    places = {
        c.id: offset + c.start - run[0].start
        for run, offset in zip(runs, offsets, strict=True)
        for c in run
    }
    previous, last = ends[rank - 1] if rank else 0, rank == len(rest)
    first = aim if inside else max(previous, aim - places[leader.id])
    if first > previous if last else starts[rank] - previous >= length:
        first = first if last else min(first, starts[rank] - length)
        return known | {i: first + place for i, place in places.items()}

    holes = [] if landing else [run[0].start for run in runs]

    def closed(frame: int) -> int:
        """Où arrive une image une fois comblés les trous que laisse le bloc."""
        before = bisect_right(holes, frame)
        if not before:
            return frame
        filled = offsets[before - 1]
        return frame - filled - min(lengths[before - 1], frame - holes[before - 1])

    first = closed(first)
    push = 0 if last else max(0, first + length - closed(starts[rank]))
    known = {c.id: closed(c.start) + (push if i >= rank else 0) for i, c in enumerate(rest)}
    return known | {i: first + place for i, place in places.items()}


def _shift(project: Project, moves: dict[int, int], resized: Iterable[int] = ()) -> Project:
    """Décale des clips, puis tout ce qui leur est lié ou ancré, de proche en proche.

    Un clip nommé dans `moves` ne suit personne, même s'il reste sur place. `resized` : clips
    allongés ou arrivés là, qui changent de piste s'ils touchent un clip indépendant.
    """
    links, anchored = defaultdict(list), defaultdict(list)
    for c in project.clips:
        links[c.link or -c.id].append(c)
        anchored[c.anchor].append(c)
    moves = dict(moves)
    for together in links.values():  # le lien passe avant l'ancrage
        if (move := next((moves[c.id] for c in together if c.id in moves), None)) is not None:
            for c in together:
                moves.setdefault(c.id, move)
    waiting = [i for i, move in moves.items() if move]
    while waiting:
        leader = waiting.pop()
        for follower in anchored.get(leader, ()):
            if follower.id not in moves:
                together = links[follower.link or -follower.id]
                move = max(moves[leader], -min(c.start for c in together))
                moves |= {c.id: move for c in together}
                waiting += [c.id for c in together]
    main = project.main_track.id

    def shifted(clip: Clip) -> Clip:
        start = clip.start + moves.get(clip.id, 0)
        if start < 0 and clip.link:
            # Un son en avance sur son image perd ce qui dépasse, pour rester d'accord avec elle.
            # S'il n'en reste rien, il s'en détache.
            kept = -start < clip.length
            at = clip.start - start
            clip = _cut_edge(project, clip, "start", at) if kept else replace(clip, link=0)
        return clip if clip.start == start else clip.moved(max(0, start))

    # Celui qui recouvrirait un clip resté sur place change de piste au lieu de l'écraser.
    moved = {i for i, move in moves.items() if move} | set(resized)
    if not moved:
        return project
    clips = [shifted(c) if c.id in moved else c for c in project.clips]
    loose = [c for c in clips if c.id in moved and c.track_id != main]
    fixed = [c for c in clips if c.id not in moved or c.track_id == main]
    return _place_free(project.with_clips(fixed), *sorted(loose, key=lambda c: (c.start, c.id)))


def _add_track(project: Project, kind: str) -> tuple[Project, int]:
    """Ajoute une piste au-dessus des images ou sous les sons."""
    track = Track(project.next_id, kind)
    video, audio = project.tracks_of(VIDEO), project.tracks_of(AUDIO)
    tracks = (*video, track, *audio) if kind == VIDEO else (*video, *audio, track)
    return replace(project, tracks=tracks, next_id=track.id + 1), track.id


def _place_free(project: Project, *clips: Clip) -> Project:
    """Pose des clips hors de la piste principale, chacun sur sa piste ou la suivante libre."""
    kinds, spans = {t.id: t.kind for t in project.tracks}, defaultdict(list)
    lanes = {kind: [t.id for t in project.tracks_of(kind)] for kind in (VIDEO, AUDIO)}
    lanes[VIDEO].remove(project.main_track.id)
    for c in project.clips:
        spans[c.track_id].append((c.start, c.end))
    placed = []
    for clip in clips:
        kind = kinds[clip.track_id]
        ids = lanes[kind]
        first = ids.index(clip.track_id) if clip.track_id in ids else 0
        free = (i for i in ids[first:] if _free(spans[i], clip.start, clip.end))
        track_id = next(free, 0)
        if not track_id:
            project, track_id = _add_track(project, kind)
            kinds[track_id] = kind
            ids.append(track_id)
        insort(spans[track_id], (clip.start, clip.end))
        placed.append(clip if clip.track_id == track_id else replace(clip, track_id=track_id))
    return project.with_clips([*project.clips, *placed])


def _free(spans: list[tuple[int, int]], start: int, end: int) -> bool:
    """`spans` : débuts et fins des clips d'une piste, triés et sans chevauchement."""
    before = bisect_left(spans, (end,))
    return not before or spans[before - 1][1] <= start


def _room(rest: list[Clip], block: list[Clip], delta: int) -> bool:
    """Le bloc peut-il glisser de `delta` images sans rencontrer personne ?"""
    spans = [(c.start, c.end) for c in rest]
    return all(_free(spans, c.start + delta, c.end + delta) for c in block)


def _place_main(project: Project, clip: Clip, start: int) -> Project:
    """Pose un nouveau clip sur la piste principale. S'il manque de place, la suite s'écarte."""
    line = project.on_track(clip.track_id)
    starts = _insert(line, [clip], clip, max(0, start), 0, landing=True)
    project = project.with_clips([*project.clips, replace(clip, start=starts[clip.id])])
    return _shift(project, {c.id: starts[c.id] - c.start for c in line})
