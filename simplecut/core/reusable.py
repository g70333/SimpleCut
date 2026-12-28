"""Effets réutilisables : une scène mise à part, puis posée sur n'importe quel clip.

Le contenu d'un effet est un petit projet, dont une scène est l'effet. Chaque pose en fait une copie
dans le montage : modifier l'une ne change ni les autres, ni l'effet enregistré.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Iterable
from dataclasses import replace
from fractions import Fraction
from typing import Any

from .model import (
    AUDIO,
    LIMITS,
    PACES,
    VIDEO,
    Animation,
    Clip,
    Knob,
    Look,
    Media,
    Project,
    ProjectError,
    Recipe,
    Sequence,
    Track,
    from_dict,
    recipe_from,
    recipe_to_dict,
    to_dict,
)

VERSION = 1
_START = Look()
_STILL = {"light_power": 0.0}  # valeur d'un mouvement sans force, si ce n'est pas celle d'origine
# Ce qui tient à l'image d'origine : un autre clip n'a ni le même sujet, ni le même son.
_OWN = ("subject", "between", "pins", "pieces", "volume", "pan", "around", "reach", "spread",
        "center", "sub", "placed", "earshot", "doppler", "low_cut", "bass", "middle", "treble",
        "denoise", "compress", "duck", "voice", "sounds")  # fmt: skip
Map = Callable[[float], int]


# --- Numéros


def _renumbered(
    media: Iterable[Media], sequences: Iterable[Sequence], first: int
) -> tuple[list[Media], list[Sequence], dict[int, int], int]:
    """Les mêmes, avec des numéros qui se suivent à partir de `first`, et le numéro libre après."""
    media, sequences = list(media), list(sequences)
    ids = [m.id for m in media]
    for sequence in sequences:
        ids += [t.id for t in sequence.tracks] + [c.id for c in sequence.clips]
    known = {0: 0} | {old: first + i for i, old in enumerate(dict.fromkeys(ids))}
    first += len(known) - 1
    for link in sorted({c.link for s in sequences for c in s.clips} - known.keys()):
        known[link], first = first, first + 1

    def clip(c: Clip) -> Clip:
        return replace(
            c,
            id=known[c.id],
            media_id=known[c.media_id],
            track_id=known[c.track_id],
            link=known[c.link],
            anchor=known.get(c.anchor, 0),
            fill=known[c.fill],
            carrier=known.get(c.carrier, 0),
        )

    def recipe(m: Media) -> Media:
        if not m.effect:
            return m
        knobs = (replace(k, clip=known[k.clip]) for k in m.effect.knobs if k.clip in known)
        return replace(m, effect=replace(m.effect, knobs=tuple(knobs)))

    media = [replace(recipe(m), id=known[m.id]) for m in media]
    sequences = [
        replace(
            s,
            id=known[s.id],
            tracks=tuple(replace(t, id=known[t.id]) for t in s.tracks),
            clips=tuple(sorted(map(clip, s.clips), key=lambda c: (c.start, c.id))),
        )
        for s in sequences
    ]
    return media, sequences, known, first


def _needed(project: Project, clips: Iterable[Clip]) -> tuple[list[Media], list[Sequence]]:
    """Médias et séquences que montrent ces clips."""
    wanted = [i for c in clips for i in (c.media_id, c.fill) if i]
    inside = {s.id: s for s in project.sequences}
    seen: dict[int, None] = {}
    while wanted:
        number = wanted.pop()
        if number not in seen:
            seen[number] = None
            if number in inside and project.get_media(number).is_sequence:
                wanted += [i for c in inside[number].clips for i in (c.media_id, c.fill) if i]
    media = [m for m in project.media if m.id in seen]
    return media, [inside[m.id] for m in media if m.is_sequence]


# --- Durée


def _length(clips: Iterable[Clip]) -> int:
    return max((c.end for c in clips), default=1)


def _moments(sequence: Sequence) -> list[int]:
    """Instants où quelque chose commence, finit ou change de mouvement."""
    sounds, length = {t.id for t in sequence.tracks if t.kind == AUDIO}, _length(sequence.clips)
    found = {0, length}
    for clip in sequence.clips:
        found |= {clip.start, clip.end}
        if clip.track_id not in sounds or clip.look.placed:
            found |= {clip.start + k.at for a in clip.animations for k in a.keys}
    return sorted(at for at in found if 0 <= at <= length)


def calm(sequence: Sequence, known: tuple[int, int] = (0, 0)) -> tuple[int, int]:
    """Le plus long moment où rien ne change, ou `known` si c'en est encore un."""
    moments = _moments(sequence)
    first, last = known
    if first < last <= moments[-1] and not any(first < at < last for at in moments):
        return known
    return max(zip(moments, moments[1:], strict=False), key=lambda gap: gap[1] - gap[0])


def _through(points: list[tuple[float, float]]) -> Map:
    """La ligne brisée qui passe par ces points."""

    def at(x: float) -> int:
        if x <= 0 or x >= points[-1][0]:
            low = points[0] if x <= 0 else points[-1]
            return round(low[1] + x - low[0])
        index = bisect_right(points, x, key=lambda p: p[0])
        (x1, y1), (x2, y2) = points[index - 1], points[index]
        return round(y1 + (y2 - y1) * (x - x1) / (x2 - x1))

    return at


def _moved(
    project: Project,
    sequence: Sequence,
    at: Map,
    knobs: tuple[Knob, ...] = (),
    rate: Fraction = Fraction(1),
) -> tuple[Sequence, tuple[Knob, ...]]:
    """La séquence, où chaque instant passe de `x` à `at(x)`. Un son garde sa durée. `rate` :
    images de maintenant pour une d'avant, si la cadence change aussi."""
    sounds, length = {t.id for t in sequence.tracks if t.kind == AUDIO}, _length(sequence.clips)
    end, clips, moved = at(length), [], {}
    for clip in sequence.clips:
        sound = clip.track_id in sounds
        start, stop = at(clip.start), at(clip.end)
        if sound and clip.end < length:
            stop = min(end, start + max(1, round(clip.length * rate)))
        if stop <= start:
            continue
        most = project.max_length(project.source(clip), clip.source_in) if clip.media_id else None
        if most is not None:
            if clip.steady:
                most = max(1, int(most / clip.speed))
            else:
                most = max(1, int(clip.length * rate))
            stop = min(stop, start + most)
        follows, animations = not sound or clip.look.placed, []
        for animation in clip.animations:
            keys = {
                at(clip.start + k.at) - start if follows else round(k.at * rate): i
                for i, k in enumerate(animation.keys)
            }
            moved[clip.id, animation.name] = list(keys.values())
            kept = (replace(animation.keys[i], at=place) for place, i in keys.items())
            animations.append(Animation(animation.name, tuple(kept)))
        clip = replace(clip, start=start, length=stop - start, animations=tuple(animations))
        if rate != 1:
            ramp = tuple(replace(p, at=p.at * rate) for p in clip.ramp)
            passage = clip.transition
            if passage:
                passage = replace(passage, length=max(1, round(passage.length * rate)))
            clip = replace(clip, ramp=ramp, transition=passage)
        clips.append(clip)

    def follow(knob: Knob) -> Knob:
        kept = moved.get((knob.clip, knob.name))
        if kept is None or not knob.base:
            return knob
        base = tuple(knob.base[i] for i in kept if i < len(knob.base))
        return replace(knob, base=base if len(base) == len(kept) else ())

    return replace(sequence, clips=tuple(clips)), tuple(map(follow, knobs))


def fitted(
    project: Project, sequence: Sequence, recipe: Recipe, length: int, pace: float | None = None
) -> tuple[Sequence, Recipe]:
    """La scène d'un effet, à une autre durée ou à une autre vitesse."""
    pace = recipe.pace if pace is None else pace
    if not PACES[0] <= pace <= PACES[1]:
        raise ProjectError("La vitesse d'un effet va de 25 % à 400 %")
    whole, (first, last) = _length(sequence.clips), calm(sequence, recipe.hold)
    if recipe.whole or (first, last) == (0, whole):
        points = [(0, 0), (whole, length)]
    else:
        change = recipe.pace / pace
        before, after = first * change, (whole - last) * change
        room = max(length - 1, 0.5)  # le moment calme garde au moins une image
        if before + after > room:
            before, after = (part * room / (before + after) for part in (before, after))
        points = [(0, 0), (first, before), (last, length - after), (whole, length)]
        points = [p for i, p in enumerate(points) if not i or p[0] > points[i - 1][0]]
    at = _through(points)
    sequence, knobs = _moved(project, sequence, at, recipe.knobs)
    recipe = replace(recipe, hold=(at(first), at(last)), pace=pace, knobs=knobs)
    return sequence, recipe


# --- Mettre à part


def base_clip(project: Project, clip_ids: Iterable[int]) -> Clip | None:
    """Parmi ces clips, l'image que remplacera celle d'un autre montage."""
    ids = set(clip_ids)
    for track in project.tracks_of(VIDEO):
        for clip in project.on_track(track.id):
            if clip.id in ids and not clip.made:
                return clip
    return None


def _from_clips(project: Project, clip_ids: Iterable[int]) -> tuple[Project, int]:
    """Le projet, avec en plus une scène qui rejoue ces clips, et le numéro de cette scène."""
    ids = set(clip_ids)
    chosen = [c for c in project.clips if c.id in ids]
    base = base_clip(project, ids)
    if not chosen:
        raise ProjectError("Sélectionner les clips qui font l'effet")
    if base:  # le son de la vidéo remplacée part avec elle
        gone = {p.id for c in chosen if c.track_id == base.track_id for p in project.partners(c)}
        chosen = [c for c in chosen if c.id not in gone]
    begin, tracks = min(c.start for c in chosen), []
    for kind in (VIDEO, AUDIO):
        used = {c.track_id for c in chosen}
        kept = [t for t in project.tracks_of(kind) if t.id in used]
        tracks += kept or [Track(project.next_id, kind)]
        project = replace(project, next_id=project.next_id + (not kept))
    clips = []
    for clip in chosen:
        clip = replace(clip, start=clip.start - begin, transition=None)
        if base and clip.track_id == base.track_id and not clip.made:
            own = {name: getattr(_START, name) for name in _OWN}
            clip = Clip(clip.id, 0, clip.track_id, clip.start, clip.length, rig="slot",
                        look=replace(clip.look, **own), animations=_seen(clip))  # fmt: skip
        clips.append(clip)
    number = project.next_id
    scene = _scene(project, number, _length(clips))
    # Ses clips portent les mêmes numéros que les vrais : ce projet n'est qu'un passage.
    scene_content = Sequence(number, tuple(tracks), tuple(clips))
    rest = (*project.others, scene_content)
    return replace(project, media=(*project.media, scene), others=rest), number


def _seen(clip: Clip) -> tuple[Animation, ...]:
    return tuple(
        a for a in clip.animations if "." not in a.name and a.name not in _OWN
        or a.name.startswith(("zone", "node"))
    )  # fmt: skip


def _scene(project: Project, number: int, length: int) -> Media:
    return Media(number, "", "Effet", Fraction(length) / project.fps, True, True,
                 project.width, project.height, is_sequence=True, is_scene=True)  # fmt: skip


def gather(project: Project, scene_id: int = 0, clip_ids: Iterable[int] = ()) -> dict[str, Any]:
    """Le contenu d'un effet, d'après une scène ou des clips de la séquence ouverte."""
    if not scene_id:
        project, scene_id = _from_clips(project, clip_ids)
    root = next((s for s in project.sequences if s.id == scene_id), None)
    if root is None or not project.get_media(scene_id).is_scene:
        raise ProjectError("Choisir une scène")
    if not root.clips:
        raise ProjectError("Cette scène est vide")
    media, sequences = _needed(project, root.clips)
    media, sequences = [*media, project.get_media(scene_id)], [*sequences, root]
    media, sequences, known, first = _renumbered(media, sequences, 3)
    small = Project(project.fps, project.width, project.height, tuple(media), next_id=first,
                    others=tuple(sequences), speakers=project.speakers)  # fmt: skip
    found = next(m for m in media if m.id == known[scene_id])
    recipe = found.effect or Recipe()
    # Tel qu'il est maintenant, il devient la référence : force et vitesse à 100 %.
    knobs = tuple(replace(k, amount=1.0, base=()) for k in recipe.knobs)
    recipe = replace(recipe, hold=calm(sequences[-1], recipe.hold), pace=1.0, knobs=knobs)
    data = to_dict(small)
    for one in data["media"]:
        if one["id"] == found.id:
            one["effect"] = None
    return {"version": VERSION, "root": found.id, "recipe": recipe_to_dict(recipe),
            "numbers": known, "project": data}  # fmt: skip


def read(content: dict[str, Any]) -> tuple[Project, int, Recipe]:
    """Le petit projet d'un effet, le numéro de sa scène et sa recette. Tout est revérifié : le
    contenu a pu venir de quelqu'un d'autre."""
    try:
        if int(content["version"]) > VERSION:
            raise ProjectError("Cet effet vient d'une version plus récente de SimpleCut")
        small, root = from_dict(content["project"]), int(content["root"])
        recipe = recipe_from(content["recipe"])
        if not small.get_media(root).is_scene or not small.opened(root).clips:
            raise ProjectError("Cet effet ne contient aucune scène")
    except ProjectError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise ProjectError(f"Effet illisible : {error}") from error
    return small, root, recipe


def scene_of(content: dict[str, Any]) -> Project:
    small, root, _recipe = read(content)
    return small.opened(root)


def has_slot(sequence: Sequence | Project) -> bool:
    return any(c.rig == "slot" for c in sequence.clips)


# --- Poser


def implant(
    project: Project, content: dict[str, Any], length: int | None, name: str
) -> tuple[Project, int]:
    """Ajoute une copie de l'effet au projet, à cette durée ou à la sienne."""
    small, root, recipe = read(content)
    sequences, ratio = [s for s in small.sequences if s.id], project.fps / small.fps
    small = replace(small, fps=project.fps)
    if ratio != 1:
        changed = []
        for sequence in sequences:
            whole, knobs = _length(sequence.clips), recipe.knobs if sequence.id == root else ()
            at = _through([(0, 0), (whole, max(1.0, float(whole * ratio)))])
            sequence, knobs = _moved(small, sequence, at, knobs, ratio)
            changed.append(sequence)
            if sequence.id == root:
                hold = at(recipe.hold[0]), at(recipe.hold[1])
                recipe = replace(recipe, knobs=knobs, hold=hold)
        sequences = changed
    scene = next(s for s in sequences if s.id == root)
    if length is not None:
        fit, recipe = fitted(small, scene, recipe, length)
        sequences = [fit if s.id == root else s for s in sequences]
    media = [replace(m, effect=recipe, name=name) if m.id == root else m for m in small.media]
    return _planted(project, media, sequences, root)


def _planted(project: Project, media, sequences, root: int) -> tuple[Project, int]:
    media, sequences, known, first = _renumbered(media, sequences, project.next_id)
    lengths = {s.id: Fraction(_length(s.clips)) / project.fps for s in sequences}
    media = [
        replace(m, duration=lengths[m.id], width=project.width, height=project.height)
        if m.id in lengths
        else m
        for m in media
    ]
    project = replace(
        project,
        media=(*project.media, *media),
        others=(*project.others, *sequences),
        next_id=first,
    )
    return project, known[root]


def content_of(project: Project, number: int) -> Sequence:
    return next(s for s in project.sequences if s.id == number)


def with_content(project: Project, sequence: Sequence, recipe: Recipe | None = None) -> Project:
    """Le projet, où cette séquence remplace celle qui a le même numéro."""
    length = Fraction(max(1, _length(sequence.clips))) / project.fps

    def media(m: Media) -> Media:
        if m.id != sequence.id:
            return m
        return replace(m, duration=length, effect=recipe or m.effect)

    project = replace(project, media=tuple(map(media, project.media)))
    if sequence.id == project.current:
        return replace(project, clips=sequence.clips, tracks=sequence.tracks)
    others = tuple(sequence if s.id == sequence.id else s for s in project.others)
    return replace(project, others=others)


def filled(project: Project) -> Project:
    """Le projet, où l'effet ouvert montre la vidéo du premier clip qui le porte, au lieu d'un
    emplacement vide. Pour l'aperçu seulement."""
    media = project.get_media(project.current) if project.current else None
    if not media or not media.effect or not has_slot(project):
        return project
    worn = (c.fill for s in project.others for c in s.clips if c.media_id == media.id and c.fill)
    if not (fill := next(worn, 0)):
        return project
    return replace(
        project,
        clips=tuple(
            replace(c, media_id=fill, rig="", source_in=Fraction(c.start) / project.fps)
            if c.rig == "slot"
            else c
            for c in project.clips
        ),
    )


def bare(project: Project, clip: Clip) -> Clip:
    """Ce que montre l'emplacement vidéo d'un clip, s'il tient en un seul plan. Sinon ce clip."""
    if not clip.fill or clip.paced:
        return clip
    inside = project.opened(clip.fill)
    kind = project.get_track(clip.track_id).kind
    found = [c for t in inside.tracks_of(kind) for c in inside.on_track(t.id)]
    if len(found) != 1 or found[0].start or found[0].rig or (found[0].paced and clip.source_in):
        return clip
    [one] = found
    shown = replace(one, start=clip.start, length=clip.length, track_id=clip.track_id,
                    source_in=one.source_in + clip.source_in)  # fmt: skip
    return bare(project, shown)


def twin(project: Project, scene_id: int) -> tuple[Project, int]:
    """Une copie de cette scène. Les séquences qu'elle montre restent communes."""
    media, sequence = project.get_media(scene_id), content_of(project, scene_id)
    first = project.next_id
    known = {scene_id: first}
    known |= {x.id: first + 1 + i for i, x in enumerate((*sequence.tracks, *sequence.clips))}
    first += len(known)
    for link in sorted({c.link for c in sequence.clips} - known.keys() - {0}):
        known[link], first = first, first + 1
    clips = tuple(
        replace(c, id=known[c.id], track_id=known[c.track_id], link=known.get(c.link, 0),
                anchor=known.get(c.anchor, 0), carrier=known.get(c.carrier, 0))
        for c in sequence.clips
    )  # fmt: skip
    tracks = tuple(replace(t, id=known[t.id]) for t in sequence.tracks)
    recipe = media.effect
    if recipe:
        knobs = (replace(k, clip=known[k.clip]) for k in recipe.knobs if k.clip in known)
        recipe = replace(recipe, knobs=tuple(knobs))
    number = known[scene_id]
    return replace(
        project,
        media=(*project.media, replace(media, id=number, effect=recipe)),
        others=(*project.others, Sequence(number, tracks, clips, sequence.master)),
        next_id=first,
    ), number


# --- Régler


def knob_value(sequence: Sequence | Project, knob: Knob) -> Any:
    """Où en est ce réglage : sa valeur, ou la force de son mouvement. None s'il n'existe plus."""
    clip = next((c for c in sequence.clips if c.id == knob.clip), None)
    if clip is None or (knob.name.startswith("title.") and not clip.title):
        return None
    if knob.name.startswith("title."):
        return getattr(clip.title, knob.name.removeprefix("title."))
    if clip.animation(knob.name):
        return knob.amount
    return getattr(clip.look, knob.name)


def turned(sequence: Sequence, recipe: Recipe, index: int, value: Any) -> tuple[Sequence, Recipe]:
    """La scène, avec un autre réglage. Animé, c'est la force de son mouvement qui change."""
    if not 0 <= index < len(recipe.knobs):
        raise ProjectError("Cet effet n'a pas ce réglage")
    knob = recipe.knobs[index]
    clip = next((c for c in sequence.clips if c.id == knob.clip), None)
    if knob_value(sequence, knob) is None:
        raise ProjectError("L'élément que ce réglage changeait n'est plus dans l'effet")
    if knob.name.startswith("title."):
        title = replace(clip.title, **{knob.name.removeprefix("title."): str(value)})
        changed = replace(clip, title=title)
    elif animation := clip.animation(knob.name):
        base, amount = knob.base, float(value)
        if len(base) != len(animation.keys):  # l'effet a été modifié depuis
            base = tuple(k.value for k in animation.keys)
        still = _STILL.get(knob.name, getattr(_START, knob.name))
        low, high = LIMITS[knob.name]
        keys = tuple(
            replace(key, value=min(high, max(low, still + (start - still) * amount)))
            for key, start in zip(animation.keys, base, strict=True)
        )
        changed = replace(
            clip,
            animations=tuple(
                Animation(a.name, keys) if a.name == knob.name else a for a in clip.animations
            ),
        )
        knob = replace(knob, base=base, amount=amount)
    else:
        kind = type(getattr(_START, knob.name))
        changed = replace(clip, look=replace(clip.look, **{knob.name: kind(value)}))
    knobs = (*recipe.knobs[:index], knob, *recipe.knobs[index + 1 :])
    clips = tuple(changed if c.id == clip.id else c for c in sequence.clips)
    return replace(sequence, clips=clips), replace(recipe, knobs=knobs)


def without_lost_effects(project: Project) -> Project:
    """Le projet, sans les copies d'effets qu'aucun clip ne montre plus."""
    while True:
        used = {i for s in project.sequences for c in s.clips for i in (c.media_id, c.fill)}
        lost = {
            m.id for m in project.media
            if m.effect and m.id not in used and m.id != project.current
        }  # fmt: skip
        if not lost:
            return project
        project = replace(
            project,
            media=tuple(m for m in project.media if m.id not in lost),
            others=tuple(s for s in project.others if s.id not in lost),
            markers=tuple(m for m in project.markers if m.sequence not in lost),
        )
