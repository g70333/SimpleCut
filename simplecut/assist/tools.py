"""Ce que l'assistant peut faire : lire le montage, et des gestes précis dessus.

L'assistant n'exécute jamais de code et ne touche à aucun fichier. Il choisit parmi ces outils, qui
passent par les commandes du moteur. Une consigne cachée dans un nom de fichier ou dans une parole
transcrite ne peut donc rien faire de plus que ces gestes, tous annulables.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

from ..core import pace
from ..core.commands import Engine
from ..core.effects import EFFECTS
from ..core.made import is_made, read_recipe
from ..core.model import (
    ANIMATED,
    CURVES,
    EASES,
    HUE_CURVES,
    LIMITS,
    NODE_LIMITS,
    PART_LIMITS,
    RIGS,
    SHAPES,
    SOUND_ANIMATED,
    SPEAKERS,
    STRIP_LIMITS,
    SURROUND_FIELDS,
    TRANSITIONS,
    WIRING,
    ProjectError,
    Strip,
    look_to_dict,
    node_to_dict,
    sound_to_dict,
    zone_to_dict,
)
from ..core.nodes import FIXED, MODES, NODES
from ..core.sounds import CHAINS, SOUNDS
from ..media.rhythm import BANDS
from ..script.api import (
    Clip,
    Node,
    Output,
    Project,
    Session,
    Sound,
    Track,
    Zone,
    sound_settings,
)
from ..speech.captions import STYLES, cues, placed, spoken
from ..speech.transcript import MODELS, Transcript, recall

_MOST_CLIPS = 300
_MOST_TEXT = 40_000


@dataclass(frozen=True, slots=True)
class Tool:
    name: str
    label: str  # montré dans la discussion
    help: str
    schema: dict[str, Any]
    run: Callable[..., str]


TOOLS: dict[str, Tool] = {}


def _tool(label: str, help: str, required: tuple[str, ...] = (), **properties):
    def register(function):
        schema = {
            "type": "object",
            "properties": properties,
            "required": list(required),
            "additionalProperties": False,
        }
        TOOLS[function.__name__] = Tool(function.__name__, label, help, schema, function)
        return function

    return register


def _number(help: str = "", low: float | None = None, high: float | None = None) -> dict:
    limits = {"minimum": low, "maximum": high}
    return (
        {"type": "number"}
        | ({"description": help} if help else {})
        | {key: value for key, value in limits.items() if value is not None}
    )


def _text(help: str, *choices: str) -> dict:
    described = {"description": help} if help else {}
    return {"type": "string"} | described | ({"enum": list(choices)} if choices else {})


def _list(help: str, items: dict) -> dict:
    return {"type": "array", "description": help, "items": items, "minItems": 1}


def _object(required: tuple[str, ...] = (), **properties) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
        "additionalProperties": False,
    }


_CLIP = {"type": "integer", "description": "Numéro du clip"}
_CLIPS = _list("Numéros des clips", {"type": "integer"})
_SPAN = _object(
    ("start", "end"), start=_number("Début, en secondes", 0), end=_number("Fin, en secondes", 0)
)
_STYLE = {
    "size": _number("Taille en pixels, pour une image haute de 1080. 90 par défaut", 4, 1000),
    "color": _text("Couleur, par exemple #ffffff"),
    "font": _text("Police, par exemple Anton, Bangers, Bebas Neue, Montserrat, Press Start 2P"),
    "bold": {"type": "boolean"},
    "upper": {"type": "boolean"},
    "spacing": _number("Espace entre les lettres, en part de la taille", -0.2, 2),
    "italic": {"type": "boolean"},
    "align": _text("Alignement", "left", "center", "right"),
    "outline": _number("Épaisseur du contour, en pixels", 0, 60),
    "shadow": _number("Force de l'ombre", 0, 1),
    "box": _number("Opacité du fond", 0, 1),
    "depth": _number("Relief : épaisseur des lettres en 3D, en part de la taille", 0, 5),
    "bevel": _number("Biseau des lettres en relief", 0, 1),
    "metal": _number("Aspect métallique des lettres en relief", 0, 1),
    "side_color": _text("Couleur des côtés des lettres en relief"),
}


def invalid(value: Any, schema: dict, place: str = "") -> str:
    """Ce qui ne va pas dans `value`, ou rien. Un modèle peut répondre à côté du schéma."""
    kind, where = schema["type"], place or "arguments"
    if kind == "object":
        if not isinstance(value, dict):
            return f"{where} : objet attendu"
        known = schema["properties"]
        for name in schema["required"]:
            if name not in value:
                return f"{where} : {name} manque"
        for name, part in value.items():
            if name not in known:
                return f"{where} : {name} inconnu. Choix : {', '.join(known)}"
            if problem := invalid(part, known[name], f"{place}.{name}".lstrip(".")):
                return problem
    elif kind == "array":
        if not isinstance(value, list) or len(value) < schema.get("minItems", 0):
            return f"{where} : liste attendue"
        for index, part in enumerate(value):
            if problem := invalid(part, schema["items"], f"{place}[{index}]"):
                return problem
    elif kind == "boolean":
        if not isinstance(value, bool):
            return f"{where} : true ou false attendu"
    elif kind == "string":
        if not isinstance(value, str):
            return f"{where} : texte attendu"
        if "enum" in schema and value not in schema["enum"]:
            return f"{where} : choix possibles : {', '.join(schema['enum'])}"
    else:
        number = isinstance(value, int | float) and not isinstance(value, bool)
        if not number or not math.isfinite(value) or (kind == "integer" and value != int(value)):
            return f"{where} : nombre attendu"
        if not schema.get("minimum", value) <= value <= schema.get("maximum", value):
            low, high = schema.get("minimum", "-∞"), schema.get("maximum", "∞")
            return f"{where} : entre {low} et {high}"
    return ""


def use(session: Session, name: str, values: Any) -> tuple[str, bool]:
    """Réponse à donner au modèle, et si l'outil a réussi. En cas d'échec, rien n'a changé."""
    tool = TOOLS.get(name)
    if tool is None:
        return f"Outil inconnu : {name}", False
    if problem := invalid(values, tool.schema):
        return problem, False
    trial = Session(Engine(session.model), session.selection, session.frame)
    trial.peaks, trial.heard = session.peaks, session.heard
    try:
        answer = tool.run(trial, **values)
    except (ProjectError, OSError) as error:
        return str(error), False
    session.engine.adopt(trial.model, trial.engine.journal(), tool.label)
    return answer, True


# --- Lecture


def _time(seconds: float) -> str:
    return f"{seconds:.2f}"


def _short(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, tuple):
        return "[" + " ".join(f"{x:g},{y:g}" for x, y in value) + "]"
    return "oui" if value is True else repr(os.path.basename(value))


def _sounds(sounds) -> list[str]:
    lines = []
    for sound in sounds:
        inside = [sound.kind]
        for name, value in sound_to_dict(sound).items():
            if name not in ("id", "kind"):
                inside.append(f"{name}={'non' if value is False else _short(value)}")
        lines.append(f"effet sonore {sound.id} ({' '.join(inside)})")
    return lines


def _strip(strip) -> str:
    """Réglages d'une piste de son ou de la sortie, s'il y en a."""
    given = ((name, getattr(strip, name)) for name in STRIP_LIMITS)
    parts = [f"{name}={value:g}" for name, value in given if value != getattr(Strip(), name)]
    return ", ".join([*parts, *_sounds(strip.sounds)])


def _line(session: Session, clip: Clip) -> str:
    data, parts = clip._data, [f"{_time(clip.start)} à {_time(clip.end)} s"]
    if data.rig:
        parts.append(RIGS[data.rig].lower())
    elif data.title:
        parts.append(f"titre {data.title.text!r}")
    else:
        begin = float(data.source_in)
        used = float(data.source_time(data.end, session.model.fps))
        parts.append(f"{clip.name!r} de {_time(begin)} à {_time(used)} s")
        if (path := session.model.source(data).path) and is_made(path):
            kind, made = read_recipe(path)
            parts.append(f"son fabriqué {kind} ({' '.join(f'{n}={v:g}' for n, v in made.items())})")
    if data.ramp:
        steps = pace.along(data.ramp, data.length)
        parts.append("vitesse " + ", ".join(f"{speed:.2g} à {part:.0%}" for part, speed in steps))
    elif data.paced:
        parts.append(f"vitesse {float(data.speed):g} à {float(data.speed_end):g}")
    if clip.effect:
        given = (f"{label!r}={_short(value)}" for label, value in clip.effect_settings.items())
        parts.append(f"effet enregistré ({', '.join(given)})")
    settings = look_to_dict(data.look)
    settings.pop("zones", None)
    settings.pop("nodes", None)
    settings.pop("sounds", None)
    parts += [f"{name}={_short(value)}" for name, value in settings.items()]
    for zone in data.look.zones:
        changed = {name: value for name, value in zone_to_dict(zone).items() if name != "id"}
        inside = " ".join(f"{n}={_short(v)}" for n, v in ({"shape": zone.shape} | changed).items())
        parts.append(f"zone {zone.id} ({inside})")
    for node in data.look.nodes:
        changed = node_to_dict(node)
        for name in WIRING:
            changed.pop(name, None)
        inside = [node.kind, *(f"{name}={_short(value)}" for name, value in changed.items())]
        if any(node.inputs):
            inside.append("entrées " + ", ".join(str(n or "libre") for n in node.inputs))
        parts.append(f"nœud {node.id} ({' '.join(inside)})")
    parts += _sounds(data.look.sounds)
    if data.animations:
        parts.append("animé : " + ", ".join(a.name for a in data.animations))
    if data.transition:
        length = session.seconds(data.transition.length)
        parts.append(f"transition {data.transition.kind} de {_time(length)} s au début")
    if partners := session.model.partners(data):
        parts.append("lié à " + ", ".join(str(c.id) for c in partners))
    return f"  {data.id} : " + ", ".join(parts)


@_tool(
    "Lecture du montage",
    "Donne les médias, les pistes, les clips avec leur numéro, et les repères. À appeler avant "
    "d'agir, et après une coupe ou un ajout, car les numéros et les temps changent.",
    start=_number("Ne donner que les clips après cet instant", 0),
    end=_number("Ne donner que les clips avant cet instant", 0),
)
def read_timeline(session: Session, start: float = 0, end: float = math.inf) -> str:
    project, model = Project(session), session.model
    width, height = project.size
    lines = [
        f"Image {width}×{height}, {project.fps:g} images par seconde, "
        f"durée {_time(project.timeline.duration)} s, son en {SPEAKERS[model.speakers].lower()}",
        "Médias :",
    ]
    for media in project.media:
        kinds = [k for k, has in (("image", media.has_video), ("son", media.has_audio)) if has]
        length = f"{_time(media.duration)} s" if media.duration else "image fixe"
        lines.append(f"  {media._id} : {media.name!r}, {length}, {' et '.join(kinds)}")
    left = _MOST_CLIPS
    for tracks, name in ((project.timeline.video, "vidéo"), (project.timeline.audio, "son")):
        for index, track in enumerate(tracks):
            main = " (principale)" if track._id == model.main_track.id else ""
            notes = [f"nommée {track.name!r}"] if track.name else []
            notes += ["coupée"] * (not track.enabled) + ["en solo"] * track.solo
            notes += [_strip(track._strip)] if track._strip != Strip() else []
            about = f" ({', '.join(notes)})" if notes else ""
            lines.append(f"Piste {name} {index + 1}{main}{about} :")
            clips = [c for c in track.clips if c.end > start and c.start < end]
            lines += [_line(session, c) for c in clips[: max(0, left)]]
            left -= len(clips)
    if about := _strip(model.master):
        lines.append(f"Sortie du son : {about}")
    if left < 0:
        lines.append(f"{-left} clips ne sont pas montrés : préciser start et end.")
    if model.shown_markers:
        lines.append("Repères :")
        lines += [f"  {_time(session.seconds(m.at))} s {m.name!r}" for m in model.shown_markers]
    return "\n".join(lines)


def _transcript(path: str) -> Transcript | None:
    tries = [(m, language) for language in ("", "fr", "en") for m in MODELS]
    return next((t for m, language in tries if (t := recall(path, m, language))), None)


@_tool(
    "Lecture de ce qui se dit",
    "Donne ce qui se dit dans le montage, phrase par phrase, avec le numéro du clip de son et les "
    "temps de la timeline. Utile pour choisir des passages à garder ou à couper.",
    start=_number("Début, en secondes", 0),
    end=_number("Fin, en secondes", 0),
)
def read_speech(session: Session, start: float = 0, end: float = math.inf) -> str:
    model, lines, missing = session.model, [], set()
    for clip in spoken(model):
        transcript = _transcript(model.source(clip).path)
        if transcript is None:
            missing.add(model.source(clip).name)
            continue
        group = []
        words = placed(model, clip, transcript)
        for index, word in enumerate(words):
            group.append(word)
            following = words[index + 1] if index + 1 < len(words) else None
            pause = following is None or following.start - word.end > 0.6 * float(model.fps)
            if pause or word.text.rstrip().endswith((".", "?", "!")) or len(group) >= 40:
                first, last = session.seconds(group[0].start), session.seconds(word.end)
                if last > start and first < end:
                    text = " ".join(w.text.strip() for w in group)
                    lines.append((first, f"{_time(first)} à {_time(last)} [{clip.id}] {text}"))
                group = []
    result = "\n".join(line for _, line in sorted(lines))
    if len(result) > _MOST_TEXT:
        result = result[:_MOST_TEXT] + "\nLa suite n'est pas montrée : préciser start et end."
    if missing:
        names = ", ".join(sorted(missing))
        result += f"\nSans transcription : {names}. Elle se lance depuis l'onglet Texte."
    return result.strip() or "Aucune parole dans le montage."


@_tool(
    "Recherche des silences",
    "Donne les passages silencieux d'un clip, à passer ensuite à cut_passages.",
    ("clip",),
    clip=_CLIP,
    level=_number("Niveau sous lequel c'est un silence, en dB. -40 par défaut", -90, 0),
    shortest=_number("Durée minimale, en secondes. 0,6 par défaut", 0.05, 60),
)
def find_silences(session: Session, clip: int, level: float = -40, shortest: float = 0.6) -> str:
    found = _clip(session, clip).silences(level, shortest)
    lines = [f"{_time(start)} à {_time(end)}" for start, end in found]
    return "\n".join(lines) or "Aucun silence."


# --- Gestes


def _clip(session: Session, number: int) -> Clip:
    return Clip(session, session.clip(int(number)))


@_tool(
    "Ajout d'un clip",
    "Pose un média, ou un extrait, sur la timeline. Sans start, à la fin du montage. Sur la piste "
    "principale, la suite est poussée.",
    ("media",),
    media={"type": "integer", "description": "Numéro du média"},
    start=_number("Instant de la timeline, en secondes", 0),
    source_start=_number("Début de l'extrait dans le média", 0),
    source_end=_number("Fin de l'extrait dans le média", 0),
    track={"type": "integer", "description": "Piste vidéo, 1 pour la principale", "minimum": 1},
)
def add_clip(session, media, start=None, source_start=0, source_end=None, track=None) -> str:
    project = Project(session)
    source = next((m for m in project.media if m._id == media), None)
    if source is None:
        raise ProjectError(f"Aucun média numéro {media}")
    if source_start or source_end is not None:
        source = source[source_start:source_end]
    if track is None:
        clip = project.timeline.add(source, start)
    else:
        tracks = project.timeline.video
        if track > len(tracks):
            raise ProjectError(f"Le montage a {len(tracks)} pistes vidéo")
        chosen = tracks[int(track) - 1]
        clip = chosen.append(source) if start is None else chosen.insert(source, start)
    return f"Ajouté : {clip!r}"


@_tool(
    "Coupe",
    "Coupe en deux à un instant : un clip et ce qui lui est lié, ou toutes les pistes sans clip.",
    ("at",),
    at=_number("Instant de la timeline, en secondes", 0),
    clip=_CLIP,
)
def split(session: Session, at: float, clip: int | None = None) -> str:
    if clip is None:
        Project(session).timeline.split(at)
        return "Toutes les pistes sont coupées."
    ids = session.model.with_partners({session.clip(int(clip))})
    session.engine.run("split", frame=session.frames(at), clip_ids=sorted(ids))
    data = session.model.get_clip(int(clip))
    right = session.model.clip_at(session.frames(at), data.track_id)
    return f"Partie gauche : {data.id}, partie droite : {right.id}"


@_tool(
    "Suppression de passages",
    "Retire des passages d'un clip, avec le son lié, et recale la suite. Tous les temps sont ceux "
    "de la timeline avant l'appel : donner tous les passages d'un clip en une fois.",
    ("clip", "passages"),
    clip=_CLIP,
    passages=_list("Passages à retirer", _SPAN),
)
def cut_passages(session: Session, clip: int, passages: list[dict]) -> str:
    removed = _clip(session, clip).remove([(p["start"], p["end"]) for p in passages])
    if not removed:
        raise ProjectError("Aucun de ces passages n'est dans ce clip")
    return f"{_time(removed)} s retirées."


@_tool(
    "Suppression de clips",
    "Supprime des clips et ce qui leur est lié.",
    ("clips",),
    clips=_CLIPS,
    ripple={"type": "boolean", "description": "Recaler la suite. Oui par défaut"},
)
def delete_clips(session: Session, clips: list[int], ripple: bool = True) -> str:
    ids = session.model.with_partners({session.clip(int(c)) for c in clips})
    session.engine.run("delete_clips", clip_ids=sorted(ids), ripple=ripple)
    return "Supprimé."


@_tool(
    "Déplacement d'un clip",
    "Déplace un clip, avec ce qui lui est lié ou ancré.",
    ("clip", "start"),
    clip=_CLIP,
    start=_number("Nouveau début, en secondes", 0),
)
def move_clip(session: Session, clip: int, start: float) -> str:
    handle = _clip(session, clip)
    handle.move(start)
    return f"Déplacé : {handle!r}"


@_tool(
    "Rognage d'un clip",
    "Change le début ou la fin d'un clip, en temps de la timeline.",
    ("clip",),
    clip=_CLIP,
    start=_number("Nouveau début", 0),
    end=_number("Nouvelle fin", 0),
)
def trim_clip(
    session: Session, clip: int, start: float | None = None, end: float | None = None
) -> str:
    handle = _clip(session, clip)
    handle.trim(start, end)
    return f"Rogné : {handle!r}"


# Réglages d'un clip ou d'une de ses zones. Le moteur refuse ce qui ne convient pas à l'un ou à
# l'autre.
_LOOK = {name: _number("", *bounds) for name, bounds in (NODE_LIMITS | LIMITS).items()}
_SWITCHES = "flip_h", "flip_v", "invert", "voice", "space", "placed"
_LOOK |= {name: {"type": "boolean"} for name in _SWITCHES}
_POINT = {"type": "array", "items": _number("", 0, 1), "minItems": 2}
_LOOK |= {name: {"type": "array", "items": _POINT} for name in (*CURVES, *HUE_CURVES)}
_LOOK["shape"] = _text("", *SHAPES)
_LOOK["mode"] = _text("Pour un nœud blend", *MODES)
_LOOK["light_color"] = _text("Pour une lumière, par exemple #ffb060")
_LOOK["fill"] = _text("Pour un nœud fill, par exemple #3a6fd0")
_ZONE = {"type": "integer", "description": "Numéro d'une zone du clip", "minimum": 1}
_SOUND = {"type": "integer", "description": "Numéro d'un effet sonore", "minimum": 1}
_NODE = {"type": "integer", "description": "Numéro d'un nœud du clip", "minimum": 1}


def _target(clip: Clip, zone: int, node: int, sound: int = 0) -> Clip | Zone | Node | Sound:
    if bool(zone) + bool(node) + bool(sound) > 1:
        raise ProjectError("Donner une zone, un nœud ou un effet sonore, pas plusieurs")
    if sound:
        return Sound(clip, sound)
    return Zone(clip, zone) if zone else Node(clip, node) if node else clip


@_tool(
    "Réglage de clips",
    "Change des réglages. x et y : décalage en part de l'image, 0 au centre. scale : 1 remplit "
    "l'image. volume en dB, 0 d'origine. fade_in et fade_out en secondes. Son : bass, "
    "middle et treble en dB, low_cut en hertz (80 pour une voix), denoise et compress de 0 à 1, "
    "duck en dB (12) baisse une musique quand un clip marqué voice parle. Couleur : 0 est neutre, "
    "sauf saturation, neutre à 1. Roues lift (ombres), gamma (tons moyens), gain (hautes "
    "lumières) et offset (tout) : le niveau, et une couleur avec _x vers le bleu et _y vers le "
    "rouge ; 0.1 se voit, 0.3 est fort. Courbes curve : points [entrée, sortie] de 0 à 1, vide "
    "pour rien changer. Courbes hue : l'entrée est la teinte, 0 rouge, 0.33 vert, 0.67 bleu, et "
    "la sortie 0.5 ne change rien. Un réglage animé redevient fixe. Avec zone, règle seulement "
    "cette zone : ses couleurs, et sa forme avec x, y, width et height en part de l'image, soft la "
    "douceur du bord, amount l'intensité, invert pour agir en dehors, hue et hue_width la teinte "
    "visée, blur floute et erase rend transparent ce qu'elle prend. Une vignette : ellipse de "
    "1.3 sur 1.3, invert, exposure négative. Fond vert retiré par remove_screen : screen_clean "
    "nettoie le fond, screen_solid remplit le sujet, screen_spill retire le reflet, "
    "screen_shrink resserre le bord, screen_soft l'adoucit. Effets, 0 pour aucun, 1 au "
    "plus fort, 0.4 se voit bien : "
    + ", ".join(f"{name} ({effect.label.lower()})" for name, effect in EFFECTS.items())
    + ". bulge va de -1 à 1, motion_angle donne en degrés le sens de motion. "
    "Espace : z éloigne, turn_x bascule le haut et turn_y pivote le côté droit vers le fond, en "
    "degrés. space : vu par la caméra et les lumières. placed : un son posé en x, y et z, entendu "
    "depuis la caméra, avec earshot sa portée en hauteurs d'image et doppler l'effet, 1 normal. "
    "Son surround, seulement si le montage est en 5.1 ou 7.1 (voir set_speakers) : around donne la "
    "direction en degrés, 0 devant, 90 à droite, 180 derrière, -90 à gauche ; reach 1 sur les "
    "enceintes, 0 partout à la fois ; spread l'écart entre les deux voies, 0 pour un seul point ; "
    "center la part de l'enceinte centrale ; sub les graves envoyés au caisson. "
    "Avec node, règle seulement ce nœud du graphe.",
    ("clips", "settings"),
    clips=_CLIPS,
    settings=_object(**_LOOK),
    zone=_ZONE,
    node=_NODE,
)
def set_settings(
    session: Session, clips: list[int], settings: dict, zone: int = 0, node: int = 0
) -> str:
    if not settings:
        raise ProjectError("Aucun réglage donné")
    for clip in [_clip(session, number) for number in clips]:
        _target(clip, zone, node).set(**settings)
    return "Réglé."


@_tool(
    "Ajout d'une zone",
    "Prépare une partie de l'image à étalonner à part, à régler ensuite avec set_settings et son "
    "numéro de zone. Formes : ellipse, rectangle, gradient (dégradé, plein en haut et nul en bas) "
    "ou all. color ne garde que les couleurs proches de celle-ci.",
    ("clips", "shape"),
    clips=_CLIPS,
    shape=_text("", *SHAPES),
    color=_text("Par exemple #3a6fd0"),
)
def add_zone(session: Session, clips: list[int], shape: str, color: str = "") -> str:
    done = []
    for clip in [_clip(session, number) for number in clips]:
        zone = clip.add_zone(shape)
        if color:
            zone.pick(color)
        done.append(f"zone {zone.number} du clip {clip._id}")
    return "Ajouté : " + ", ".join(done)


@_tool(
    "Retrait d'une zone",
    "Retire une zone d'étalonnage d'un clip.",
    ("clip", "zone"),
    clip=_CLIP,
    zone=_ZONE,
)
def remove_zone(session: Session, clip: int, zone: int) -> str:
    Zone(_clip(session, clip), zone).remove()
    return "Zone retirée."


@_tool(
    "Ajout d'un nœud",
    "Ajoute une étape au graphe de l'image d'un clip, à régler ensuite avec set_settings et son "
    "numéro. Pour un traitement simple, set_settings sur le clip ou une zone suffit : le graphe "
    "sert à enchaîner, masquer ou mélanger. Il se place après le nœud after, ou avant le "
    "résultat. Un mask ajouté après un nœud limite ce nœud. Sortes : "
    + " ; ".join(
        f"{k} ({n.about[0].lower() + n.about[1:]})" for k, n in NODES.items() if k not in FIXED
    )
    + ".",
    ("clip", "kind"),
    clip=_CLIP,
    kind=_text("", *(kind for kind in NODES if kind not in FIXED)),
    after=_NODE,
    settings=_object(**_LOOK),
)
def add_node(
    session: Session, clip: int, kind: str, after: int = 0, settings: dict | None = None
) -> str:
    target = _clip(session, clip)
    node = target.add_node(kind, Node(target, after) if after else None, **(settings or {}))
    return f"Ajouté : nœud {node.number}"


@_tool(
    "Lien entre deux nœuds",
    "Branche la sortie du nœud source sur une entrée du nœud node. entry : 0 pour l'image, le "
    "masque est la dernière. Pour blend : 0 le dessous, 1 le dessus, 2 le masque. Sans source, "
    "l'entrée est débranchée.",
    ("clip", "node"),
    clip=_CLIP,
    node=_NODE,
    source=_NODE,
    entry={"type": "integer", "minimum": 0, "maximum": 2},
)
def link_node(session: Session, clip: int, node: int, source: int = 0, entry: int = 0) -> str:
    target = _clip(session, clip)
    Node(target, node).link(Node(target, source) if source else None, entry)
    return "Relié." if source else "Débranché."


@_tool(
    "Retrait d'un nœud",
    "Retire un nœud du graphe d'un clip. Ses voisins se relient entre eux.",
    ("clip", "node"),
    clip=_CLIP,
    node=_NODE,
)
def remove_node(session: Session, clip: int, node: int) -> str:
    Node(_clip(session, clip), node).remove()
    return "Nœud retiré."


@_tool(
    "Retrait d'un fond vert",
    "Rend transparent le fond vert de clips, ou un fond d'une autre couleur vive, et retire son "
    "reflet. Ce qui est sur les pistes du dessous apparaît alors. restore remet le fond.",
    ("clips",),
    clips=_CLIPS,
    color=_text("Couleur du fond, par exemple #00b140. Sans elle, elle est cherchée dans l'image"),
    restore={"type": "boolean"},
)
def remove_screen(
    session: Session, clips: list[int], color: str = "", restore: bool = False
) -> str:
    done = []
    for clip in [_clip(session, number) for number in clips]:
        if restore:
            clip.screen = ""
        else:
            clip.remove_screen(color)
        done.append(f"clip {clip._id}, " + (f"fond {clip.screen}" if clip.screen else "fond remis"))
    return "Fait : " + " ; ".join(done)


@_tool(
    "Animation d'un réglage",
    "Anime un réglage avec des images clés. at est compté depuis le début du clip.",
    ("clip", "setting", "keys"),
    clip=_CLIP,
    setting=_text("Réglage à animer", *dict.fromkeys((*ANIMATED, *NODE_LIMITS, *SOUND_ANIMATED))),
    keys=_list(
        "Images clés",
        _object(("at", "value"), at=_number("Secondes", 0), value=_number("Valeur")),
    ),
    ease=_text("Allure entre les images clés. Douce par défaut", *EASES),
    zone=_ZONE,
    node=_NODE,
    sound=_SOUND,
)
def animate(
    session: Session,
    clip: int,
    setting: str,
    keys: list[dict],
    ease: str = "Douce",
    zone: int = 0,
    node: int = 0,
    sound: int = 0,
) -> str:
    target = _target(_clip(session, clip), zone, node, sound)
    target.animate(setting, {k["at"]: k["value"] for k in keys}, ease=ease)
    return "Animé."


_SOUND_LOOK = {
    name: _number("", *PART_LIMITS[name])
    for name in dict.fromkeys(n for s in SOUNDS.values() for n in s.settings)
}
_SOUND_LOOK |= {
    "on": {"type": "boolean"},
    "mode": _text("Variante", *dict.fromkeys(m for s in SOUNDS.values() for m in s.modes)),
    "curve": {"type": "array", "items": _POINT},
}
_WHERE = {
    "clips": _CLIPS,
    "track": {"type": "integer", "description": "Piste de son, à partir de 1", "minimum": 1},
    "output": {"type": "boolean", "description": "Le son de tout le montage"},
}


def _sounding(session: Session, clips, track: int, output: bool) -> list[Clip | Track | Output]:
    """Ce dont un outil règle le son."""
    if bool(clips) + bool(track) + bool(output) != 1:
        raise ProjectError("Donner clips, track ou output, un seul des trois")
    timeline = Project(session).timeline
    if output:
        return [timeline.output]
    if clips:
        return [_clip(session, number) for number in clips]
    if track > len(timeline.audio):
        raise ProjectError(f"Il n'y a que {len(timeline.audio)} pistes de son")
    return [timeline.audio[int(track) - 1]]


@_tool(
    "Ajout d'un effet sonore",
    "Ajoute un effet au son de clips, d'une piste ou de la sortie, à la suite des autres. chain "
    "remplace plutôt tous les effets par une suite toute prête. Suites : "
    + ", ".join(f"{name} ({chain[0].lower()})" for name, chain in CHAINS.items())
    + ". Effets, avec leurs réglages : "
    + " ; ".join(
        f"{name}, {kind.about[0].lower() + kind.about[1:]} ({', '.join(sound_settings(name))}"
        + (f", mode parmi {'/'.join(kind.modes)}" if kind.modes else "")
        + ")"
        for name, kind in SOUNDS.items()
        if name != "place"
    )
    + ". mix est la part du son transformé. Temps en secondes, fréquences en hertz, niveaux en dB, "
    "angle en degrés vers la droite. curve de eq : points [fréquence, niveau] de 0 (20 Hz) à 1 "
    "(20 kHz), 0.5 ne change rien et 1 ajoute 24 dB.",
    kind=_text("", *(name for name in SOUNDS if name != "place")),
    chain=_text("", *CHAINS),
    settings=_object(**_SOUND_LOOK),
    **_WHERE,
)
def add_sound(
    session: Session, kind="", chain="", settings=None, clips=(), track=0, output=False
) -> str:
    if bool(kind) == bool(chain):
        raise ProjectError("Donner kind ou chain")
    done = []
    for place in _sounding(session, clips, track, output):
        if chain:
            place.sound_chain(chain)
        else:
            done.append(str(place.add_sound(kind, **(settings or {})).number))
    return "Suite posée." if chain else f"Ajouté : effet sonore {', '.join(done)}"


@_tool(
    "Réglage d'un effet sonore",
    "Change les réglages d'un effet sonore déjà posé, ou le retire avec remove. on à false le met "
    "de côté.",
    ("sound",),
    sound=_SOUND,
    settings=_object(**_SOUND_LOOK),
    remove={"type": "boolean"},
    **_WHERE,
)
def set_sound(
    session: Session, sound: int, settings=None, remove=False, clips=(), track=0, output=False
) -> str:
    if not remove and not settings:
        raise ProjectError("Aucun réglage donné")
    for place in _sounding(session, clips, track, output):
        effect = Sound(place, int(sound))
        effect.remove() if remove else effect.set(**settings)
    return "Retiré." if remove else "Réglé."


@_tool(
    "Voies du son",
    "Passe le montage en stéréo, en surround 5.1 ou en surround 7.1. En surround, chaque clip ou "
    "piste se place autour de l'auditeur avec around, reach, spread, center et sub.",
    ("layout",),
    layout=_text("", "stereo", "5.1", "7.1"),
)
def set_speakers(session: Session, layout: str) -> str:
    Project(session).speakers = {"stereo": 2, "5.1": 6, "7.1": 8}[layout]
    return "Réglé."


@_tool(
    "Réglage de la console",
    "Règle une piste de son ou la sortie du montage : volume en dB, 0 pour ne rien changer, et pan "
    "de -1 à gauche à 1 à droite. enabled et solo ne valent que pour une piste. around, reach, "
    "spread, center et sub : comme pour un clip, dans un montage surround.",
    volume=_number("", *STRIP_LIMITS["volume"]),
    pan=_number("", *STRIP_LIMITS["pan"]),
    **{name: _number("", *STRIP_LIMITS[name]) for name in SURROUND_FIELDS},
    enabled={"type": "boolean"},
    solo={"type": "boolean"},
    track=_WHERE["track"],
    output=_WHERE["output"],
)
def set_track(
    session: Session, enabled=None, solo=None, track=0, output=False, **settings: float
) -> str:
    [place] = _sounding(session, (), track, output)
    if output and (enabled is not None or solo is not None):
        raise ProjectError("La sortie ne se coupe pas et n'a pas de solo")
    given = {**settings, "enabled": enabled, "solo": solo}
    given = {name: value for name, value in given.items() if value is not None}
    if not given:
        raise ProjectError("Aucun réglage donné")
    for name, value in given.items():
        setattr(place, name, value)
    return "Réglé."


@_tool(
    "Changement de vitesse",
    "Change la vitesse d'un clip. Avec end, elle varie du début à la fin. Avec points, elle passe "
    "par plusieurs vitesses : [part, vitesse], où part va de 0 à 1 le long du passage. Un "
    "ralenti au milieu : [[0,1],[0.4,0.25],[0.6,0.25],[1,1]]. La suite est recalée.",
    ("clip",),
    clip=_CLIP,
    speed=_number("1 pour la vitesse normale", 0.05, 20),
    end=_number("Vitesse à la fin", 0.05, 20),
    points={"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
    keep_pitch={"type": "boolean", "description": "Garder la hauteur du son. Oui par défaut"},
)
def set_speed(
    session: Session,
    clip: int,
    speed: float = 1.0,
    end: float | None = None,
    points: list[list[float]] | None = None,
    keep_pitch: bool = True,
) -> str:
    handle = _clip(session, clip)
    if points:
        handle.speed_curve(dict(points), keep_pitch=keep_pitch)
    else:
        handle.set_speed(speed, end, keep_pitch)
    return f"Réglé : {handle!r}"


@_tool(
    "Transition",
    "Pose une transition entre un clip et celui qui le précède, ou la retire avec none.",
    ("clip", "kind"),
    clip=_CLIP,
    kind=_text("Transition", "none", *TRANSITIONS),
    duration=_number("Secondes. 0,5 par défaut", 0.04, 10),
)
def set_transition(session: Session, clip: int, kind: str, duration: float = 0.5) -> str:
    _clip(session, clip).transition(None if kind == "none" else kind, duration)
    return "Transition réglée."


@_tool(
    "Lecture de Mes effets",
    "Donne les noms des effets que la personne a enregistrés, à poser avec apply_effect.",
)
def list_effects(session: Session) -> str:
    return "\n".join(Project(session).effects) or "Aucun effet enregistré."


@_tool(
    "Pose d'un effet enregistré",
    "Pose un effet de list_effects sur des clips. Ils changent de numéro : la réponse donne les "
    "nouveaux et les réglages de l'effet.",
    ("clips", "name"),
    clips=_CLIPS,
    name=_text("Nom de l'effet"),
)
def apply_effect(session: Session, clips: list[int], name: str) -> str:
    done = [_clip(session, number).apply_effect(name) for number in clips]
    return "\n".join(["Fait :", *(_line(session, clip) for clip in done)])


@_tool(
    "Réglage d'un effet enregistré",
    "Change un réglage de l'effet que porte un clip, pour ce clip seulement, ou retire l'effet.",
    ("clip",),
    clip=_CLIP,
    setting=_text("Nom du réglage, tel que read_timeline le donne"),
    value=_number("Nouvelle valeur. Pour un réglage animé, la force du mouvement : 1 à l'origine"),
    text=_text("Nouvelle valeur d'un texte ou d'une couleur, comme #ff0000"),
    speed=_number("Vitesse des mouvements, 1 à l'origine", 0.25, 4),
    remove={"type": "boolean"},
)
def set_effect(
    session: Session, clip: int, setting: str = "", value: float | None = None,
    text: str | None = None, speed: float | None = None, remove: bool = False,
) -> str:  # fmt: skip
    worn = _clip(session, clip)
    if remove:
        worn.remove_effect()
        return "Effet retiré."
    new = text if value is None else value
    if bool(setting) != (new is not None):
        raise ProjectError("Donner setting avec value, ou avec text")
    worn.set_effect(speed, **({setting: new} if setting else {}))
    return _line(session, worn)


@_tool(
    "Ajout d'une caméra ou d'une lumière",
    "Ajoute une caméra (camera) ou une lumière (light) à la scène 3D. Elle filme ou éclaire clips, "
    "ou tout sauf les titres. Elle s'anime ensuite avec animate et son numéro : x, y, z, turn_x, "
    "turn_y, rotation, lens pour une caméra ; x, y, z, light_power, light_reach pour une lumière.",
    ("kind",),
    kind=_text("", "camera", "light"),
    start=_number("Début, en secondes", 0),
    duration=_number("Durée, en secondes. Jusqu'à la fin par défaut", 0.04),
    clips=_CLIPS,
    settings=_object(**_LOOK),
)
def add_rig(
    session: Session,
    kind: str,
    start: float = 0,
    duration: float | None = None,
    clips: list[int] | None = None,
    settings: dict | None = None,
) -> str:
    timeline = Project(session).timeline
    seen = None if clips is None else [_clip(session, number) for number in clips]
    add = timeline.camera if kind == "camera" else timeline.light
    return f"Ajouté : {add(start, duration, seen, **(settings or {}))!r}"


@_tool(
    "Ajout d'un titre",
    "Ajoute un texte au-dessus de l'image. Il se place ensuite avec set_settings, x et y.",
    ("text", "start", "duration"),
    text=_text("Texte"),
    start=_number("Début, en secondes", 0),
    duration=_number("Durée, en secondes", 0.04),
    style=_object(**_STYLE),
)
def add_title(
    session: Session, text: str, start: float, duration: float, style: dict | None = None
) -> str:
    return f"Ajouté : {Project(session).timeline.title(text, start, duration, **(style or {}))!r}"


@_tool(
    "Modification d'un titre",
    "Change le texte ou l'aspect d'un titre.",
    ("clip",),
    clip=_CLIP,
    text=_text("Nouveau texte"),
    style=_object(**_STYLE),
)
def edit_title(
    session: Session, clip: int, text: str | None = None, style: dict | None = None
) -> str:
    values = (style or {}) | ({} if text is None else {"text": text})
    if not values:
        raise ProjectError("Rien à changer")
    _clip(session, clip).style(**values)
    return "Titre changé."


@_tool(
    "Sous-titres",
    "Pose les sous-titres de tout le montage, d'après les transcriptions déjà faites.",
    split={
        "type": "string",
        "description": "Découpage : phrases, quatre mots au plus, ou mot par mot",
        "enum": list(STYLES),
    },
)
def add_subtitles(session: Session, split: str = "sentences") -> str:
    found = cues(session.model, _transcript, split)
    if not found:
        raise ProjectError("Aucune transcription. Elle se lance depuis l'onglet Texte.")
    session.engine.run("add_subtitles", cues=[[c.start, c.end, c.text] for c in found])
    return f"{len(found)} sous-titres posés."


@_tool(
    "Repère",
    "Pose un repère nommé sur la timeline, ou renomme celui qui s'y trouve.",
    ("at", "name"),
    at=_number("Instant, en secondes", 0),
    name=_text("Nom"),
)
def set_marker(session: Session, at: float, name: str) -> str:
    frame = session.frames(at)
    if all(m.at != frame for m in session.model.shown_markers):
        session.engine.run("toggle_marker", frame=frame)
    session.engine.run("set_marker", frame=frame, name=name)
    return "Repère posé."


@_tool(
    "Écoute du rythme",
    "Trouve les instants d'un son où ça tape, en secondes de la timeline. find : beats pour les "
    "temps d'une musique, hits pour les coups, tirs et impacts. use : list les donne, markers pose "
    "des repères, cut coupe à ces instants les clips de targets, zoom leur donne un à-coup.",
    ("clip", "find", "use"),
    clip=_CLIP | {"description": "Clip dont on écoute le son"},
    find=_text("", "beats", "hits"),
    use=_text("", "list", "markers", "cut", "zoom"),
    every=_number("Un temps sur 2, 4, 8…, ou 0.5 pour deux par temps. 1 par défaut", 0.25, 64),
    sensitivity=_number("Pour hits, de 0, les plus nets, à 1, tous. 0.6 par défaut", 0, 1),
    targets=_list("Pour cut et zoom : numéros des clips", {"type": "integer"}),
)
def use_rhythm(
    session: Session, clip: int, find: str, use: str, every=1, sensitivity=0.6, targets=()
) -> str:
    source = _clip(session, clip)
    times = source.beats(every) if find == "beats" else source.hits(sensitivity)
    if not times:
        raise ProjectError("Rien de net dans ce son")
    if use in ("cut", "zoom") and not targets:
        raise ProjectError("Donner targets")
    if use == "markers":
        Project(session).timeline.mark(times)
    elif use == "cut":
        frames = [session.frames(at) for at in times]
        session.engine.run("split_at", frames=frames, clip_ids=[int(n) for n in targets])
    elif use == "zoom":
        shots = [_clip(session, number) for number in targets]
        gap = min((b - a for a, b in pairwise(times)), default=1.0)
        for at in times:
            for shot in shots:
                if shot.start <= at < shot.end:
                    shot.pulse(at, min(0.4, gap * 0.9), scale=0.08)
    shown = ", ".join(map(_time, times[:_MOST_CLIPS]))
    return f"{len(times)} instants : {shown}" if use == "list" else f"Fait à {len(times)} instants."


@_tool(
    "Animation d'après un son",
    "Fait suivre à un réglage la force d'un son : il garde sa valeur dans les silences et atteint "
    "peak dans les passages forts. band : all, low pour les basses, mid ou high. Par exemple scale "
    "avec peak 1.1, ou glow avec peak 0.6.",
    ("clips", "sound", "setting", "peak"),
    clips=_CLIPS,
    sound=_CLIP | {"description": "Clip dont on suit le son"},
    setting=_text("Réglage à animer", *ANIMATED),
    peak=_number("Valeur dans les passages forts"),
    band=_text("", *BANDS),
    release=_number("Durée du retour, en secondes. 0.25 par défaut", 0.02, 10),
)
def react_to_sound(
    session: Session, clips, sound: int, setting: str, peak: float, band="all", release=0.25
) -> str:
    source = _clip(session, sound)
    for number in clips:
        _clip(session, number).react(source, setting, peak, band, release)
    return "Animé."
