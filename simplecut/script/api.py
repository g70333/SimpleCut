"""Ce qu'un script manipule : `project`, `timeline`, et les objets qu'ils donnent.

Chaque action passe par une commande du moteur, comme un geste à la souris. Les temps sont en
secondes. Un objet désigne un élément par son numéro : il reste valable quand le montage change.
"""

from __future__ import annotations

import os
import re
import unicodedata
from collections.abc import Callable
from contextlib import closing
from dataclasses import fields
from fractions import Fraction
from typing import Any

import av
import numpy as np

from ..core import model, reusable
from ..core.commands import Engine
from ..core.made import read_recipe
from ..core.model import (
    ANIMATED,
    AUDIO,
    EASES,
    NODE_ANIMATED,
    SHAPES,
    SOUND_ANIMATED,
    SOUND_FIELDS,
    SOUND_PART,
    SPEAKERS,
    STRIP_LIMITS,
    SURROUND_FIELDS,
    TRANSITIONS,
    VIDEO,
    ZONE_ANIMATED,
    ProjectError,
    in_zone,
    is_animated,
    is_sound,
    part_of,
)
from ..core.nodes import NODES
from ..core.sounds import CHAINS, SOUNDS
from ..export.formats import FORMATS
from ..export.job import Settings, describe
from ..matting import subject as matting
from ..matting.engine import USUAL
from ..media import between, effect_file, reaction, rhythm
from ..media.source import PEAKS_PER_SECOND, VideoReader, probe, read_peaks
from ..motion import follow as motion
from ..render.cutout import find_screen
from ..render.zone import key_around
from ..speech.captions import STYLES, cues, source_times
from ..speech.transcript import Word, transcribe


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFD", text.casefold())
    return "".join(c for c in text if not unicodedata.combining(c))


_EASES = {_plain(name): ease for name, ease in EASES.items()}
_EASES |= {
    english: EASES[name]
    for english, name in {
        "smooth": "Douce",
        "linear": "Linéaire",
        "in": "Accélère",
        "out": "Ralentit",
        "back": "Élan",
        "hold": "Fixe",
    }.items()
}


def _ease(name: str) -> tuple[float, ...]:
    if _plain(name) not in _EASES:
        raise ProjectError(f"Allure inconnue : {name}. Choix : {', '.join(EASES)}")
    return _EASES[_plain(name)]


class Session:
    """Ce que les objets d'un script partagent."""

    def __init__(
        self,
        engine: Engine,
        selection: list[int] = (),
        frame: int = 0,
        export: Callable[[dict], dict] | None = None,
    ):
        self.engine = engine
        self.selection = list(selection)
        self.frame = frame
        self.export = export
        self.peaks: dict[str, np.ndarray] = {}
        self.heard: dict[str, rhythm.Hearing] = {}

    @property
    def model(self) -> model.Project:
        return self.engine.project

    def frames(self, seconds: float) -> int:
        return round(Fraction(seconds) * self.model.fps)

    def seconds(self, frames) -> float:
        return float(frames / self.model.fps)

    def clip(self, clip: Clip | int) -> int:
        number = clip._id if isinstance(clip, Clip) else int(clip)
        self.model.get_clip(number)
        return number

    def dress(self, name: str, clip_ids: list[int], start: int) -> Clip:
        """Pose un effet enregistré, et donne le clip qui le porte."""
        found = next((p for p in effect_file.listed() if _plain(p.stem) == _plain(name)), None)
        if found is None:
            raise ProjectError(f"Aucun effet nommé « {name} » dans « Mes effets »")
        before = {c.id for c in self.model.clips}
        self.engine.run("add_effect", content=effect_file.read(found), name=found.stem,
                        clip_ids=clip_ids, start=start)  # fmt: skip
        videos = {t.id for t in self.model.tracks_of(VIDEO)}
        new = (c for c in self.model.clips if c.id not in before and c.track_id in videos)
        return Clip(self, next(new).id)


class Media:
    """Un média du projet. `media[2:5]` en désigne l'extrait de 2 s à 5 s."""

    def __init__(self, session: Session, number: int):
        self._session, self._id = session, number

    @property
    def _data(self) -> model.Media:
        return self._session.model.get_media(self._id)

    @property
    def name(self) -> str:
        """Nom affiché dans la liste. Il se change."""
        return self._data.name

    @name.setter
    def name(self, value: str) -> None:
        self._session.engine.run("rename_media", media_id=self._id, name=value)

    @property
    def path(self) -> str:
        """Chemin du fichier."""
        return self._data.path

    @property
    def duration(self) -> float:
        """Durée en secondes."""
        return float(self._data.duration)

    @property
    def size(self) -> tuple[int, int]:
        """Largeur et hauteur en pixels."""
        return self._data.width, self._data.height

    @property
    def has_video(self) -> bool:
        return self._data.has_video

    @property
    def has_audio(self) -> bool:
        return self._data.has_audio

    def transcribe(self, language: str = "", model: str = "turbo") -> list[Word]:
        """Mots prononcés, avec `start`, `end` et `text`, en secondes dans le média. La fenêtre
        Sous-titres doit avoir servi une fois, pour installer le modèle."""
        return list(transcribe(self.path, model, language).words)

    def remove(self) -> None:
        """Retire le média du projet, s'il n'est pas utilisé."""
        self._session.engine.run("remove_media", media_id=self._id)

    def __getitem__(self, part: slice) -> Excerpt:
        if not isinstance(part, slice) or part.step is not None:
            raise ProjectError("Un extrait s'écrit media[début:fin], en secondes")
        start = part.start or 0
        end = self.duration if part.stop is None else part.stop
        if not 0 <= start < end:
            raise ProjectError("Extrait vide")
        return Excerpt(self, start, end)

    def __eq__(self, other) -> bool:
        return isinstance(other, Media) and other._id == self._id

    def __hash__(self) -> int:
        return hash(self._id)

    def __repr__(self) -> str:
        return f"<Média {self._id} « {self.name} », {self.duration:.2f} s>"


class Excerpt:
    """Une partie d'un média, à poser sur la timeline."""

    def __init__(self, media: Media, start: float, end: float):
        self.media, self.start, self.end = media, start, end

    def __repr__(self) -> str:
        return f"<Extrait de « {self.media.name} », {self.start:.2f} à {self.end:.2f} s>"


class _Rack:
    """Ce qui porte des effets sonores : un clip, une piste ou la sortie."""

    def _place(self) -> dict[str, Any]:
        """Désigne ce porteur dans une commande."""
        raise NotImplementedError

    def _held(self) -> tuple[model.Sound, ...]:
        raise NotImplementedError

    @property
    def sounds(self) -> list[Sound]:
        """Effets sonores, dans l'ordre où le son les traverse."""
        return [Sound(self, sound.id) for sound in self._held()]

    def add_sound(self, kind: str, **settings) -> Sound:
        """Ajoute un effet sonore à la suite des autres : `clip.add_sound("reverb", size=4)`."""
        _check_sound(kind, settings)
        self._session.engine.run("add_sound", kind=kind, **self._place(), **settings)
        return self.sounds[-1]

    def sound_chain(self, name: str) -> list[Sound]:
        """Remplace les effets sonores par une suite toute prête : `clip.sound_chain("phone")`."""
        if name not in CHAINS:
            raise ProjectError(f"Suite inconnue : {name}. Choix : {', '.join(CHAINS)}")
        self._session.engine.run("set_sounds", sounds=CHAINS[name][2], **self._place())
        return self.sounds

    def clear_sounds(self) -> None:
        """Retire tous les effets sonores."""
        self._session.engine.run("set_sounds", sounds=[], **self._place())


def _check_sound(kind: str, settings) -> None:
    if kind not in SOUNDS:
        raise ProjectError(f"Effet sonore inconnu : {kind}. Choix : {', '.join(SOUNDS)}")
    if unknown := set(settings) - set(sound_settings(kind)):
        choices = ", ".join(sound_settings(kind))
        raise ProjectError(f"Réglage inconnu : {sorted(unknown)[0]}. Choix : {choices}")


def sound_settings(kind: str) -> tuple[str, ...]:
    """Réglages qui servent à cette sorte d'effet sonore."""
    known, own = SOUNDS[kind], {"eq": ("curve",), "place": ("file",)}
    return (*known.settings, *(("mode",) if known.modes else ()), *own.get(kind, ()), "on")


class Sound:
    """Un effet sonore : `echo.feedback = 0.6`. Ses réglages dépendent de sa sorte."""

    def __init__(self, owner: _Rack, number: int):
        object.__setattr__(self, "_owner", owner)
        object.__setattr__(self, "number", number)

    @property
    def _data(self) -> model.Sound:
        for sound in self._owner._held():
            if sound.id == self.number:
                return sound
        raise ProjectError(f"Effet sonore introuvable : {self.number}")

    def _full(self, name: str) -> str:
        return in_zone(SOUND_PART + self.number, name)

    @property
    def kind(self) -> str:
        """Sa sorte : reverb, echo, pitch…"""
        return self._data.kind

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or name not in sound_settings(self.kind):
            raise AttributeError(f"Un effet sonore n'a pas de réglage « {name} »")
        return getattr(self._data, name)

    def __setattr__(self, name: str, value: Any) -> None:
        self.set(**{name: value})

    def set(self, **settings) -> None:
        """Change plusieurs réglages : `echo.set(time=0.3, feedback=0.6)`."""
        _check_sound(self.kind, settings)
        self._owner.set(**{self._full(name): value for name, value in settings.items()})

    def animate(self, name: str, values, to: float | None = None, ease: str = "Douce") -> None:
        """Anime un réglage de l'effet d'un clip, comme `clip.animate`."""
        if not isinstance(self._owner, Clip):
            raise ProjectError("Seuls les effets d'un clip s'animent")
        _check_sound(self.kind, [name])
        if name not in SOUND_ANIMATED:
            raise ProjectError(f"Ce réglage ne s'anime pas : {name}")
        self._owner.animate(self._full(name), values, to, ease)

    def keys(self, name: str) -> dict[float, float]:
        """Images clés d'un réglage : instant depuis le début du clip, et valeur."""
        return self._owner.keys(self._full(name)) if isinstance(self._owner, Clip) else {}

    def move(self, to: int) -> None:
        """Change sa place dans la suite, à partir de 0."""
        run = self._owner._session.engine.run
        run("move_sound", sound=self.number, to=to, **self._owner._place())

    def remove(self) -> None:
        """Retire l'effet."""
        run = self._owner._session.engine.run
        run("remove_sound", sound=self.number, **self._owner._place())

    def __repr__(self) -> str:
        return f"<Effet sonore {self.number}, {SOUNDS[self.kind].label.lower()}>"


class Clip(_Rack):
    """Un clip de la timeline. Les réglages de l'inspecteur se lisent et se changent :
    `clip.scale = 1.2`."""

    def __init__(self, session: Session, number: int):
        object.__setattr__(self, "_session", session)
        object.__setattr__(self, "_id", number)

    def __setattr__(self, name: str, value: Any) -> None:
        # Sinon une faute de frappe, comme `clip.scael = 2`, passerait inaperçue.
        if not isinstance(getattr(type(self), name, None), property):
            raise AttributeError(f"Un clip n'a pas de réglage « {name} »")
        object.__setattr__(self, name, value)

    @property
    def _data(self) -> model.Clip:
        return self._session.model.get_clip(self._id)

    def _run(self, command: str, **values) -> None:
        self._session.engine.run(command, **values)

    @property
    def exists(self) -> bool:
        """Faux une fois le clip supprimé."""
        return any(c.id == self._id for c in self._session.model.clips)

    @property
    def name(self) -> str:
        """Nom du média, ou texte du titre."""
        return self._session.model.source(self._data).name

    @property
    def media(self) -> Media | None:
        """Média montré par ce clip. Aucun pour un titre."""
        return Media(self._session, self._data.media_id) if self._data.media_id else None

    @property
    def track(self) -> Track:
        return Track(self._session, self._data.track_id)

    @property
    def start(self) -> float:
        """Début sur la timeline, en secondes."""
        return self._session.seconds(self._data.start)

    @property
    def end(self) -> float:
        """Fin sur la timeline, en secondes."""
        return self._session.seconds(self._data.end)

    @property
    def duration(self) -> float:
        """Durée sur la timeline, en secondes."""
        return self._session.seconds(self._data.length)

    @property
    def sound(self) -> Clip | None:
        """Le clip de son lié à cette image, ou ce clip si c'est déjà un son."""
        project = self._session.model
        for clip in (self._data, *project.partners(self._data)):
            if project.get_track(clip.track_id).kind == AUDIO:
                return Clip(self._session, clip.id)
        return None

    def _holder(self, setting: str) -> model.Clip:
        """Clip qui porte un réglage : le volume d'une image est celui du son lié."""
        if setting not in SOUND_FIELDS and not is_sound(part_of(setting)[0]):
            return self._data
        if self.sound is None:
            raise ProjectError("Ce clip n'a pas de son")
        return self.sound._data

    def _place(self) -> dict[str, Any]:
        return {"clip_ids": [self._holder("sounds").id]}

    def _held(self) -> tuple[model.Sound, ...]:
        return self._holder("sounds").look.sounds

    def set(self, **settings) -> None:
        """Change plusieurs réglages : `clip.set(scale=1.2, x=0.1)`."""
        for name, value in settings.items():
            clip = self._holder(name)
            self._run("set_look", clip_ids=[clip.id], **{name: value})

    def animate(self, name: str, values, to: float | None = None, ease: str = "Douce") -> None:
        """Anime un réglage sur tout le clip, `clip.animate("scale", 1, 1.1)`, ou à des instants
        comptés depuis le début du clip : `clip.animate("opacity", {0: 0, 1.5: 1})`."""
        if not is_animated(name):
            raise ProjectError(f"Ce réglage ne s'anime pas : {name}. Choix : {', '.join(ANIMATED)}")
        clip, curve = self._holder(name), _ease(ease)
        last = clip.length - 1
        if isinstance(values, dict):
            keys = {self._session.frames(at): float(value) for at, value in values.items()}
        elif to is None:
            raise ProjectError("Il faut une valeur de départ et une d'arrivée")
        else:
            keys = {0: float(values), last: float(to)}
        keys = {min(last, max(0, at)): value for at, value in sorted(keys.items())}
        if not keys:
            raise ProjectError("Aucune image clé donnée")
        (first, value), *_ = keys.items()
        self._run("set_look", clip_ids=[clip.id], **{name: value})
        self._run("toggle_key", clip_ids=[clip.id], name=name, frame=clip.start + first)
        for at, value in keys.items():
            self._run("set_look", clip_ids=[clip.id], frame=clip.start + at, **{name: value})
        for at in keys:
            self._run("set_key", clip_id=clip.id, name=name, at=at, ease=list(curve))

    def keys(self, name: str) -> dict[float, float]:
        """Images clés d'un réglage : instant depuis le début du clip, et valeur."""
        animation = self._holder(name).animation(name)
        return {self._session.seconds(k.at): k.value for k in animation.keys} if animation else {}

    @property
    def zones(self) -> list[Zone]:
        """Zones d'étalonnage de l'image."""
        return [Zone(self, zone.id) for zone in self._data.look.zones]

    def add_zone(self, shape: str = "ellipse", **settings) -> Zone:
        """Étalonne une partie de l'image : `clip.add_zone("ellipse", x=0.2, exposure=1)`.
        Formes : ellipse, rectangle, gradient (dégradé), ou all pour toute l'image."""
        if shape not in SHAPES:
            raise ProjectError(f"Forme inconnue : {shape}. Choix : {', '.join(SHAPES)}")
        self._run("add_zone", clip_ids=[self._id], shape=shape, **settings)
        return self.zones[-1]

    @property
    def nodes(self) -> list[Node]:
        """Nœuds de l'image, vide si le clip n'a pas de graphe."""
        return [Node(self, node.id) for node in self._data.look.nodes]

    def add_node(self, kind: str, after: Node | None = None, linked: bool = True, **settings):
        """Ajoute un nœud à la suite de `after`, ou juste avant le résultat :
        `flou = clip.add_node("effect", blur=0.4)`, puis `clip.add_node("mask", after=flou)`.
        Sortes : color, effect, mask, blend, cut, key, place, fill. linked=False le pose sans le
        relier, pour le faire avec `link`."""
        if after is not None and after._clip != self:
            raise ProjectError("Ce nœud est dans un autre clip")
        if unknown := set(settings) - set(NODE_SETTINGS):
            raise ProjectError(f"Réglage inconnu : {sorted(unknown)[0]}")
        place = None if after is None else after.number
        place = place if linked else 0
        self._run("add_node", clip_ids=[self._id], kind=kind, after=place, **settings)
        return self.nodes[-1]

    def clear_nodes(self) -> None:
        """Retire tout le graphe du clip."""
        self._run("clear_nodes", clip_ids=[self._id])

    def find_screen(self, at: float | None = None) -> str:
        """Couleur du fond vert, ou d'une autre couleur vive, à `at` secondes du début du clip. Au
        milieu par défaut."""
        data, media = self._data, self.media
        if media is None or not media.path or not media.has_video:
            raise ProjectError("Ce clip n'a pas d'image à analyser")
        frame = data.length // 2 if at is None else min(data.length - 1, self._session.frames(at))
        moment = data.source_time(data.start + max(0, frame), self._session.model.fps)
        try:
            with closing(VideoReader(media.path)) as reader:
                still = media._data.is_image
                seen = reader.thumbnail(Fraction(0) if still else moment, 180, True)
        except (av.error.FFmpegError, OSError, IndexError) as error:
            raise ProjectError(f"Image illisible : {media.name}") from error
        color = None if seen is None else find_screen(seen)
        if color is None:
            raise ProjectError("Aucun fond de couleur vive dans cette image")
        return color

    def remove_screen(self, color: str = "", **settings) -> None:
        """Retire un fond vert, ou d'une autre couleur vive : `clip.remove_screen()`, ou
        `clip.remove_screen("#00b140", screen_soft=0.1)`. Sans couleur, elle est cherchée dans
        l'image. `clip.screen = ""` remet le fond."""
        self.set(screen=color or self.find_screen(), **settings)

    def isolate(self, precision: str = USUAL, **settings) -> None:
        """Détoure la personne ou l'objet principal, sans fond vert : `clip.isolate()`, ou
        `clip.isolate("precise", screen_soft=0.1)`. Précisions : fast, precise. Le calcul prend du
        temps, et la première fois un modèle se télécharge. `clip.subject = ""` remet le fond."""
        files = list(matting.passages(self._session.model, [self._data]).items())
        [mask] = matting.isolate_all(files, precision).values()
        self.set(subject=mask, **settings)

    def fill_slow_motion(self) -> None:
        """Ajoute à un ralenti les images qui lui manquent, calculées par IA entre les vraies :
        `clip.speed = 0.25`, puis `clip.fill_slow_motion()`. Le calcul prend du temps, et la
        première fois un modèle se télécharge. `clip.between = ""` les retire."""
        [(pictures, mask)] = between.fill_all(
            between.job(self._session.model, [self._data])["files"]
        )
        self.set(between=pictures, **({"subject": mask} if mask else {}))

    def pulse(self, at: float, duration: float = 0.45, **peaks: float) -> None:
        """Fait monter d'un coup des réglages, qui reviennent ensuite : un impact, c'est
        `clip.pulse(12.5, shake=0.9, fringe=0.8)`. `at` : instant de la timeline."""
        if unknown := {name for name in peaks if name not in ANIMATED}:
            raise ProjectError(f"Ce réglage ne s'anime pas : {sorted(unknown)[0]}")
        length = max(1, self._session.frames(duration))
        self._run("pulse", clip_ids=[self._id], frame=self._session.frames(at), length=length,
                  **peaks)  # fmt: skip

    def follow(
        self,
        other: Clip,
        at: float,
        area: tuple[float, float, float, float],
        size: bool = True,
        rotation: bool = True,
    ) -> None:
        """Accroche ce clip à un élément qui bouge dans l'image d'un autre :
        `titre.follow(plan, 2.5, (0.1, -0.2, 0.15, 0.2))`. `at` : instant de la timeline où
        l'élément est bien visible. `area` : son centre, comme `x` et `y`, puis sa largeur et sa
        hauteur, en fractions du cadre."""
        self._follow(0, other, at, area, size, rotation)

    def _follow(self, zone: int, other: Clip, at: float, area, size: bool, turn: bool) -> None:
        project, frame = self._session.model, self._session.frames(at)
        if other == self and not zone:
            raise ProjectError("Un clip ne se suit pas lui-même, mais une de ses zones le peut")
        source, (x, y, width, height) = other._data, map(float, area)
        first, last = (
            (project.width * (0.5 + x + side * width / 2),
             project.height * (0.5 + y + side * height / 2))
            for side in (-1, 1)
        )  # fmt: skip
        box = motion.framed(project, source, frame, first, last)
        wanted = motion.Request(source.id, frame, *box, *motion.span(project, source, [self._data]))
        path = motion.trace(project, wanted, lambda _part: None)
        moves = motion.attached(project, self._data, zone, wanted, path, size, turn)
        self._run("follow", moves=moves)

    def _follow_zone(self, number: int, at: float, area, size: bool, turn: bool) -> None:
        if area is not None:
            self._follow(number, self, at, area, size, turn)
            return
        project, data, frame = self._session.model, self._data, self._session.frames(at)
        wanted = motion.around(project, data, number, frame)
        path = motion.trace(project, wanted, lambda _part: None)
        moves = motion.attached(project, data, number, wanted, path, size, turn)
        self._run("follow", moves=moves)

    @property
    def speed(self) -> float:
        """Vitesse, 1 pour la normale. La changer recale la suite."""
        return float(self._data.speed)

    @speed.setter
    def speed(self, value: float) -> None:
        self.set_speed(value)

    def set_speed(self, start: float, end: float | None = None, keep_pitch: bool = True) -> None:
        """Vitesse au début et à la fin : différentes, elle varie de l'une à l'autre."""
        self._run(
            "set_speed",
            clip_ids=[self._id],
            speed=str(Fraction(start).limit_denominator(10000)),
            speed_end=None if end is None else str(Fraction(end).limit_denominator(10000)),
            keep_pitch=keep_pitch,
        )

    def speed_curve(
        self, points: dict[float, float], smooth: bool = True, keep_pitch: bool = True
    ) -> None:
        """Vitesse à plusieurs points le long du passage joué, de 0 à 1. Un ralenti au milieu :
        `clip.speed_curve({0: 1, 0.4: 0.25, 0.6: 0.25, 1: 1})`."""
        points = [[float(at), float(speed)] for at, speed in points.items()]
        values = {"points": points, "smooth": smooth, "keep_pitch": keep_pitch}
        self._run("set_speed_curve", clip_ids=[self._id], **values)

    def transition(self, kind: str | None = "dissolve", duration: float = 0.5, **values) -> None:
        """Transition depuis le clip précédent : `clip.transition("circle", 0.8)`. `None` la
        retire."""
        if kind and kind not in TRANSITIONS:
            raise ProjectError(f"Transition inconnue : {kind}. Choix : {', '.join(TRANSITIONS)}")
        values |= {"length": self._session.frames(duration)} if kind else {}
        self._run("set_transition", clip_ids=[self._id], kind=kind or "", **values)

    @property
    def text(self) -> str | None:
        """Texte d'un titre. Il se change."""
        return self._data.title.text if self._data.title else None

    @text.setter
    def text(self, value: str) -> None:
        self.style(text=value)

    def style(self, **values) -> None:
        """Aspect d'un titre : text, font, size, bold, italic, weight (100 à 900),
        upper (capitales), spacing, leading, align, color, outline, outline_color, shadow, box,
        box_color. En relief avec depth (épaisseur, en part de la taille), et bevel, metal et
        side_color (couleur des côtés)."""
        self._run("set_title", clip_ids=[self._id], **values)

    def remake(self, kind: str = "", **settings) -> None:
        """Change un son de la fabrique : `clip.remake(length=3, bright=0.8)`, ou sa sorte."""
        self._run("set_made", clip_ids=[self._holder("sounds").id], kind=kind, **settings)

    @property
    def recipe(self) -> tuple[str, dict[str, float]] | None:
        """Sorte et réglages d'un son de la fabrique, ou None."""
        media = self._session.model.source(self._data)
        return read_recipe(media.path) if media.is_made else None

    def apply_effect(self, name: str, **settings) -> Clip:
        """Pose un effet de « Mes effets » sur ce clip, et renvoie le clip qui le porte.
        `settings` : voir `set_effect`."""
        clip = self._session.dress(name, [self._id], self._data.start)
        if settings:
            clip.set_effect(**settings)
        return clip

    @property
    def effect(self) -> str | None:
        """Nom de l'effet enregistré que porte ce clip, ou None."""
        media = self._session.model.source(self._data)
        return media.name if media.effect and media.effect.source else None

    @property
    def effect_settings(self) -> dict[str, Any]:
        """Réglages que montre cet effet, par leur nom. Pour un réglage animé, la force de son
        mouvement, 1 à l'origine."""
        if self.effect is None:
            raise ProjectError("Ce clip n'a pas d'effet enregistré")
        project = self._session.model
        media = project.source(self._data)
        scene = project.opened(media.id)
        return {k.label: reusable.knob_value(scene, k) for k in media.effect.knobs}

    def set_effect(self, speed: float | None = None, **settings) -> None:
        """Change des réglages de l'effet, pour ce clip seulement : `clip.set_effect(Lueur=0.8)`, ou
        `clip.set_effect(**{"Couleur du texte": "#ff0000"})`. `speed` : vitesse des mouvements."""
        names = [_plain(label) for label in self.effect_settings]
        for label, value in settings.items():
            if _plain(label) not in names:
                known = ", ".join(self.effect_settings) or "aucun"
                raise ProjectError(f"Réglage inconnu : {label}. Choix : {known}")
            knob = names.index(_plain(label))
            self._run("turn_knob", clip_ids=[self._id], knob=knob, value=value)
        if speed is not None:
            self._run("fit_effects", clip_ids=[self._id], pace=speed)

    def fit_effect(self) -> None:
        """Remet l'effet à la durée du clip, après une coupe par exemple."""
        self._run("fit_effects", clip_ids=[self._id])

    def remove_effect(self) -> None:
        """Rend au clip ce qu'il était avant l'effet."""
        self._run("drop_effects", clip_ids=[self._id])

    def split(self, at: float) -> Clip:
        """Coupe à cet instant de la timeline, et renvoie la partie droite."""
        frame, track = self._session.frames(at), self._data.track_id
        self._run("split", frame=frame, clip_ids=[self._id])
        return Clip(self._session, self._session.model.clip_at(frame, track).id)

    def move(self, start: float, track: Track | None = None) -> None:
        """Déplace le clip, avec ce qui lui est lié ou ancré."""
        self._run(
            "move_clip",
            clip_id=self._id,
            start=self._session.frames(start),
            track_id=track._id if track else None,
        )

    def trim(self, start: float | None = None, end: float | None = None, ripple=True) -> None:
        """Amène le début ou la fin à cet instant de la timeline. `ripple` recale la suite."""
        for edge, at in (("end", end), ("start", start)):
            if at is not None:
                frame = self._session.frames(at)
                self._run("trim_clip", clip_id=self._id, edge=edge, frame=frame, ripple=ripple)

    def delete(self, ripple: bool = True) -> None:
        """Supprime le clip et son partenaire lié. `ripple` recale la suite."""
        ids = self._session.model.with_partners({self._data.id})
        self._run("delete_clips", clip_ids=sorted(ids), ripple=ripple)

    def _hearing(self) -> tuple[model.Clip, rhythm.Hearing]:
        """Le clip qui porte le son de celui-ci, et ce qu'on y entend."""
        sound = self.sound
        path = sound.media.path if sound else ""
        if not path:
            raise ProjectError("Ce clip n'a pas de son à analyser")
        known = self._session.heard
        if path not in known:
            known[path] = rhythm.hear(path)
        return sound._data, known[path]

    def _times(self, clip: model.Clip, moments: np.ndarray) -> list[float]:
        return [*map(self._session.seconds, reaction.placed(self._session.model, clip, moments))]

    def beats(self, every: float = 1, shift: int = 0) -> list[float]:
        """Temps de la musique, en secondes de la timeline. `every` : un temps sur 2, 4, 8, ou 0.5
        pour en avoir deux fois plus. `shift` décale le départ d'autant de temps."""
        clip, sound = self._hearing()
        return self._times(clip, rhythm.counted(sound, rhythm.beats(sound), every, shift))

    def hits(self, sensitivity: float = 0.6) -> list[float]:
        """Instants des sons qui claquent (coups, tirs, impacts), en secondes de la timeline.
        `sensitivity` va de 0, les plus nets, à 1, tous."""
        clip, sound = self._hearing()
        return self._times(clip, rhythm.hits(sound, sensitivity))

    def react(
        self,
        sound: Clip,
        name: str,
        peak: float,
        band: str = "all",
        release: float = 0.25,
        rest: float | None = None,
    ) -> None:
        """Anime un réglage d'après le son d'un clip : `plan.react(musique, "scale", 1.15, "low")`.
        Il vaut `rest`, ou sa valeur actuelle, dans les silences, et `peak` dans les passages forts.
        `band` : all, low, mid ou high. `release` : durée du retour, en secondes."""
        if not is_animated(name):
            raise ProjectError(f"Ce réglage ne s'anime pas : {name}. Choix : {', '.join(ANIMATED)}")
        if band not in rhythm.BANDS:
            choices = ", ".join(rhythm.BANDS)
            raise ProjectError(f"Partie du son inconnue : {band}. Choix : {choices}")
        source, heard = sound._hearing()
        target = self._holder(name)
        move = reaction.reaction(
            self._session.model, source, heard, target, name, peak, band, release, rest
        )
        self._run("follow", moves=[move])

    def silences(
        self, level: float = -40, shortest: float = 0.6, margin: float = 0.1
    ) -> list[tuple[float, float]]:
        """Passages plus faibles que `level` décibels pendant au moins `shortest` secondes, en
        temps de la timeline. `margin` garde un peu de marge autour de la parole."""
        sound = self.sound
        media = sound.media if sound else None
        if media is None or not media.path:
            raise ProjectError("Ce clip n'a pas de son à analyser")
        known, session, clip = self._session.peaks, self._session, sound._data
        if media.path not in known:
            known[media.path] = read_peaks(media.path)
        peaks, fps = known[media.path], session.model.fps
        # Le petit ajout évite qu'un arrondi fasse perdre un centième de seconde.
        edges = (source_times(clip, fps) * PEAKS_PER_SECOND + 1e-6).astype(int)
        if not len(peaks):
            return [(self.start, self.end)]
        edges = np.minimum(edges, len(peaks) - 1)
        # Au moins un centième de seconde par image, même à cadence élevée.
        levels = np.maximum.reduceat(peaks, edges[:-1])
        quiet = levels < 255 * 10 ** (level / 20)
        changes = np.flatnonzero(np.diff(np.concatenate(([0], quiet.astype(int), [0]))))
        found, margin = [], session.frames(margin)
        for first, last in zip(changes[::2].tolist(), changes[1::2].tolist(), strict=True):
            if last - first < session.frames(shortest):
                continue
            # Pas de marge au bord du clip : il n'y a pas de parole à protéger de ce côté.
            first += margin if first else 0
            last -= margin if last < clip.length else 0
            if last > first:
                found.append(
                    (session.seconds(clip.start + first), session.seconds(clip.start + last))
                )
        return found

    def remove(self, passages: list[tuple[float, float]]) -> float:
        """Retire ces passages, donnés en temps de la timeline, et recale la suite. Renvoie le
        nombre de secondes retirées."""
        frames, before = self._session.frames, self._data
        cuts: list[list[int]] = []
        for start, end in sorted(passages):
            start, end = max(before.start, frames(start)), min(before.end, frames(end))
            if cuts and start <= cuts[-1][1]:
                cuts[-1][1] = max(cuts[-1][1], end)
            elif start < end:
                cuts.append([start, end])
        for start, end in reversed(cuts):  # de la fin au début : les temps restent justes
            piece = self._data
            if end < piece.end:
                self._run("split", frame=end, clip_ids=[self._id])
            middle = self
            if start > piece.start:
                middle = self.split(self._session.seconds(start))
            middle.delete()
        return self._session.seconds(sum(end - start for start, end in cuts))

    def remove_silences(
        self, level: float = -40, shortest: float = 0.6, margin: float = 0.1
    ) -> float:
        """Retire les silences du clip. Renvoie le nombre de secondes retirées."""
        return self.remove(self.silences(level, shortest, margin))

    def __eq__(self, other) -> bool:
        return isinstance(other, Clip) and other._id == self._id

    def __hash__(self) -> int:
        return hash(self._id)

    def __repr__(self) -> str:
        if not self.exists:
            return f"<Clip {self._id}, supprimé>"
        return f"<Clip {self._id} « {self.name} », {self.start:.2f} à {self.end:.2f} s>"


def _setting(name: str) -> property:
    def read(clip: Clip):
        return getattr(clip._holder(name).look, name)

    return property(read, lambda clip, value: clip.set(**{name: value}))


SETTINGS = tuple(f.name for f in fields(model.Look) if f.name not in ("zones", "nodes", "sounds"))
for _name in SETTINGS:
    setattr(Clip, _name, _setting(_name))


class _Part:
    """Une zone ou un nœud d'un clip. Ses réglages se lisent et se changent comme ceux du clip."""

    _KIND, _SETTINGS, _ANIMATED, _SIDE = "", (), (), 1

    def __init__(self, clip: Clip, number: int):
        object.__setattr__(self, "_clip", clip)
        object.__setattr__(self, "number", number)

    def _full(self, name: str) -> str:
        return in_zone(self._SIDE * self.number, name)

    @property
    def _data(self) -> model.Zone:
        return self._clip._data.look.zone(self._SIDE * self.number)

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in self._SETTINGS:
            raise AttributeError(f"{self._KIND} n'a pas de réglage « {name} »")
        self.set(**{name: value})

    def set(self, **settings) -> None:
        """Change plusieurs réglages : `zone.set(exposure=0.5, soft=1)`."""
        if unknown := set(settings) - set(self._SETTINGS):
            raise ProjectError(f"Réglage inconnu : {sorted(unknown)[0]}")
        self._clip.set(**{self._full(name): v for name, v in settings.items()})

    def animate(self, name: str, values, to: float | None = None, ease: str = "Douce") -> None:
        """Anime un réglage, comme `clip.animate`."""
        if name not in self._ANIMATED:
            names = ", ".join(self._ANIMATED)
            raise ProjectError(f"Ce réglage ne s'anime pas : {name}. Choix : {names}")
        self._clip.animate(self._full(name), values, to, ease)

    def keys(self, name: str) -> dict[float, float]:
        """Images clés d'un réglage : instant depuis le début du clip, et valeur."""
        return self._clip.keys(self._full(name))

    def follow(
        self,
        at: float,
        area: tuple[float, float, float, float] | None = None,
        size: bool = True,
        rotation: bool = True,
    ) -> None:
        """Accroche la forme à ce qu'elle entoure à l'instant `at` de la timeline, ou à l'élément
        donné par `area`, comme `clip.follow`."""
        self._clip._follow_zone(self._SIDE * self.number, at, area, size, rotation)

    def pick(self, color: str) -> None:
        """Ne garde que les couleurs proches de celle-ci : `zone.pick("#3a6fd0")`."""
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", str(color)):
            raise ProjectError("Une couleur s'écrit comme #3a6fd0")
        red, green, blue = (int(color[i : i + 2], 16) / 255 for i in (1, 3, 5))
        self.set(**key_around((red, green, blue)))


ZONE_SETTINGS = tuple(f.name for f in fields(model.Zone) if f.name != "id")
NODE_SETTINGS = tuple(f.name for f in fields(model.Node) if f.name not in model.WIRING)


class Zone(_Part):
    """Une partie de l'image d'un clip, étalonnée à part : `zone.exposure = 0.5`."""

    _KIND, _SETTINGS, _ANIMATED = "Une zone", ZONE_SETTINGS, ZONE_ANIMATED

    def remove(self) -> None:
        """Retire la zone."""
        self._clip._run("remove_zone", clip_ids=[self._clip._id], zone=self.number)

    def __repr__(self) -> str:
        return f"<Zone {self.number}, {SHAPES[self.shape].lower()}>"


class Node(_Part):
    """Une étape du graphe d'un clip : `flou.blur = 0.5`."""

    _KIND, _SETTINGS, _ANIMATED, _SIDE = "Un nœud", NODE_SETTINGS, NODE_ANIMATED, -1

    @property
    def kind(self) -> str:
        """Sa sorte : color, effect, mask, blend, cut, key, place, fill, input ou output."""
        return self._data.kind

    @property
    def inputs(self) -> list[Node | None]:
        """Nœud branché sur chaque entrée, ou None."""
        return [Node(self._clip, number) if number else None for number in self._data.inputs]

    def link(self, source: Node | None, entry: int = 0) -> None:
        """Branche un nœud sur une entrée de celui-ci, ou la débranche avec None. Les entrées se
        comptent à partir de 0 : l'image d'abord, le masque en dernier. Pour un mélange : le
        dessous, le dessus, le masque."""
        if source is not None and source._clip != self._clip:
            raise ProjectError("Ce nœud est dans un autre clip")
        self._clip._run(
            "link_node",
            clip_ids=[self._clip._id],
            node=self.number,
            slot=entry,
            source=source.number if source else 0,
        )

    def remove(self) -> None:
        """Retire le nœud. Ses voisins se relient entre eux."""
        self._clip._run("remove_nodes", clip_ids=[self._clip._id], nodes=[self.number])

    def __repr__(self) -> str:
        return f"<Nœud {self.number}, {NODES[self.kind].label.lower()}>"


def _part_setting(name: str) -> property:
    return property(lambda part: getattr(part._data, name))


for _kind in (Zone, Node):
    for _name in _kind._SETTINGS:
        setattr(_kind, _name, _part_setting(_name))


class _Strip(_Rack):
    """Une tranche de la console : ce qu'une piste de son et la sortie ont en commun."""

    _session: Session
    _id = 0

    def _place(self) -> dict[str, Any]:
        return {"track_id": self._id}

    @property
    def _strip(self) -> model.Strip:
        project = self._session.model
        return project.get_track(self._id).strip if self._id else project.master

    def _held(self) -> tuple[model.Sound, ...]:
        return self._strip.sounds

    def set(self, **settings) -> None:
        """Change plusieurs réglages : `piste.set(volume=-6, pan=0.3)`."""
        for name in settings:
            if name not in STRIP_LIMITS and not is_sound(part_of(name)[0]):
                raise ProjectError(f"Réglage inconnu : {name}. Choix : {', '.join(STRIP_LIMITS)}")
        self._session.engine.run("set_strip", track_id=self._id, **settings)

    @property
    def volume(self) -> float:
        """Volume en décibels, 0 pour ne rien changer. Se change."""
        return self._strip.volume

    @volume.setter
    def volume(self, value: float) -> None:
        self.set(volume=value)

    @property
    def pan(self) -> float:
        """Balance, de -1 à gauche à 1 à droite. Se change."""
        return self._strip.pan

    @pan.setter
    def pan(self, value: float) -> None:
        self.set(pan=value)


def _strip_setting(name: str) -> property:
    return property(
        lambda strip: getattr(strip._strip, name),
        lambda strip, value: strip.set(**{name: value}),
        doc="Place autour de l'auditeur, en surround : voir `project.speakers`. Se change.",
    )


for _name in SURROUND_FIELDS:
    setattr(_Strip, _name, _strip_setting(_name))


class Output(_Strip):
    """Le son de tout le montage, après les pistes."""

    def __init__(self, session: Session):
        self._session = session

    def __repr__(self) -> str:
        return f"<Sortie, {self.volume:+.1f} dB>"


class Track(_Strip):
    """Une piste de la timeline."""

    def __init__(self, session: Session, number: int):
        self._session, self._id = session, number

    @property
    def kind(self) -> str:
        """ "video" ou "audio"."""
        return self._session.model.get_track(self._id).kind

    @property
    def clips(self) -> list[Clip]:
        """Clips de la piste, dans l'ordre."""
        return [Clip(self._session, c.id) for c in self._session.model.on_track(self._id)]

    @property
    def enabled(self) -> bool:
        """Piste visible, ou audible. Se change."""
        return self._session.model.get_track(self._id).enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self._session.engine.run("set_track", track_id=self._id, enabled=bool(value))

    @property
    def solo(self) -> bool:
        """N'écouter que cette piste de son, et les autres en solo. Se change."""
        return self._session.model.get_track(self._id).solo

    @solo.setter
    def solo(self, value: bool) -> None:
        self._session.engine.run("set_track", track_id=self._id, solo=bool(value))

    @property
    def name(self) -> str:
        """Nom donné à la piste, vide sinon. Se change."""
        return self._session.model.get_track(self._id).name

    @name.setter
    def name(self, value: str) -> None:
        self._session.engine.run("set_track", track_id=self._id, name=str(value))

    def append(self, source: Media | Excerpt) -> Clip:
        """Ajoute un média ou un extrait à la fin de la piste."""
        return _add(self._session, source, None, self._id)

    def insert(self, source: Media | Excerpt, start: float) -> Clip:
        """Pose un média ou un extrait à cet instant."""
        return _add(self._session, source, start, self._id)

    def __repr__(self) -> str:
        return f"<Piste {self.kind}, {len(self.clips)} clips>"


def _add(session: Session, source, start: float | None, track_id: int | None) -> Clip:
    excerpt = source if isinstance(source, Excerpt) else None
    media = excerpt.media if excerpt else source
    if not isinstance(media, Media):
        raise ProjectError("Il faut un média ou un extrait, par exemple project.media[0][2:5]")
    values = {}
    if excerpt:
        begin = Fraction(excerpt.start).limit_denominator(1_000_000)
        length = max(1, session.frames(excerpt.end - excerpt.start))
        most = session.model.max_length(media._data, begin)
        values = {"source_in": str(begin), "length": length if most is None else min(length, most)}
    number = session.model.next_id
    at = None if start is None else session.frames(start)
    session.engine.run("add_clip", media_id=media._id, start=at, track_id=track_id, **values)
    return Clip(session, number)


class Timeline:
    """Le montage ouvert."""

    def __init__(self, session: Session):
        self._session = session

    @property
    def video(self) -> list[Track]:
        """Pistes vidéo, de bas en haut. `video[0]` est la piste principale."""
        return [Track(self._session, t.id) for t in self._session.model.tracks_of(VIDEO)]

    @property
    def audio(self) -> list[Track]:
        """Pistes de son."""
        return [Track(self._session, t.id) for t in self._session.model.tracks_of(AUDIO)]

    @property
    def output(self) -> Output:
        """Le son de tout le montage : `timeline.output.add_sound("limiter")`."""
        return Output(self._session)

    @property
    def clips(self) -> list[Clip]:
        """Tous les clips, dans l'ordre du temps."""
        return [Clip(self._session, c.id) for c in self._session.model.clips]

    @property
    def duration(self) -> float:
        """Durée du montage, en secondes."""
        return self._session.seconds(self._session.model.duration)

    @property
    def selection(self) -> list[Clip]:
        """Clips sélectionnés. Se change."""
        known = {c.id for c in self._session.model.clips}
        return [Clip(self._session, i) for i in self._session.selection if i in known]

    @selection.setter
    def selection(self, clips: list[Clip]) -> None:
        self._session.selection = [self._session.clip(c) for c in clips]

    @property
    def playhead(self) -> float:
        """Position de la tête de lecture, en secondes. Se change."""
        return self._session.seconds(self._session.frame)

    @playhead.setter
    def playhead(self, seconds: float) -> None:
        self._session.frame = max(0, self._session.frames(seconds))

    def add(self, source: Media | Excerpt, start: float | None = None) -> Clip:
        """Pose un média ou un extrait sur la piste qui convient, à la fin par défaut."""
        return _add(self._session, source, start, None)

    def title(self, text: str, start: float = 0, duration: float = 4, **style) -> Clip:
        """Ajoute un titre. `style` : voir `clip.style`."""
        session, number = self._session, self._session.model.next_id
        length = max(1, session.frames(duration))
        at = session.frames(start)
        session.engine.run("add_title", start=at, length=length, text=text, **style)
        return Clip(session, number)

    def sound(self, kind: str, start: float = 0, **settings) -> Clip:
        """Pose un son de la fabrique : `timeline.sound("boom", 12.5, pitch=-3)`. `variation`, de 0
        à 9999, en tire un autre du même genre."""
        session, before = self._session, {c.id for c in self._session.model.clips}
        at = session.frames(start)
        session.engine.run("add_made", kind=kind, start=at, **settings)
        return next(c for c in self.clips if c._id not in before)

    def camera(self, start: float = 0, duration: float | None = None, clips=None, **set) -> Clip:
        """Ajoute une caméra : `timeline.camera(z=0.2).animate("turn_y", -20, 20)`. Elle filme
        `clips`, ou tout ce qui n'est pas un titre. `duration` : jusqu'à la fin sans rien dire."""
        return self._rig("camera", start, duration, clips, set)

    def light(self, start: float = 0, duration: float | None = None, clips=None, **set) -> Clip:
        """Ajoute une lumière, qui éclaire les mêmes clips qu'une caméra :
        `timeline.light(x=-0.3, light_color="#ffb060")`."""
        return self._rig("light", start, duration, clips, set)

    def _rig(self, kind: str, start: float, duration: float | None, clips, settings: dict) -> Clip:
        session = self._session
        project, number, first = session.model, session.model.next_id, session.frames(start)
        last = project.duration if duration is None else first + session.frames(duration)
        videos = {t.id for t in project.tracks_of("video")}
        if clips is None:
            seen = [c.id for c in project.clips if c.track_id in videos and not c.made
                    and c.start < last and c.end > first]  # fmt: skip
        else:
            seen = [session.clip(clip) for clip in clips]
        if unknown := settings.keys() - set(SETTINGS):
            raise ProjectError(f"Réglage inconnu : {sorted(unknown)[0]}")
        length = max(1, last - first)
        session.engine.run("add_rig", kind=kind, start=first, length=length, seen=seen, **settings)
        return Clip(session, number)

    @property
    def markers(self) -> dict[float, str]:
        """Repères : instant et nom."""
        shown = self._session.model.shown_markers
        return {self._session.seconds(m.at): m.name for m in shown}

    def mark(self, times: float | list[float], name: str = "") -> None:
        """Pose un repère à cet instant, ou à chacun de ces instants."""
        times = [times] if isinstance(times, int | float) else times
        known = {m.at for m in self._session.model.shown_markers}
        if frames := sorted({self._session.frames(at) for at in times} - known):
            self._session.engine.run("add_markers", frames=frames, name=name)

    def clear_markers(self) -> None:
        """Retire tous les repères."""
        if self._session.model.shown_markers:
            self._session.engine.run("clear_markers")

    def split(self, at: float) -> None:
        """Coupe toutes les pistes à cet instant."""
        self._session.engine.run("split", frame=self._session.frames(at))

    def add_subtitles(
        self, style: str = "sentences", language: str = "", model: str = "turbo", **look
    ) -> list[Clip]:
        """Transcrit le montage et pose les sous-titres. `style` : sentences, short ou word.
        `look` : voir `clip.style`."""
        if style not in STYLES:
            raise ProjectError(f"Découpage inconnu : {style}. Choix : {', '.join(STYLES)}")
        session, before = self._session, {c.id for c in self._session.model.clips}
        found = cues(session.model, lambda path: transcribe(path, model, language), style)
        session.engine.run("add_subtitles", cues=[[c.start, c.end, c.text] for c in found], **look)
        return [clip for clip in self.clips if clip._id not in before]

    def add_effect(self, name: str, at: float = 0) -> Clip:
        """Pose un effet de « Mes effets » au-dessus du montage, à cet instant. Celui qui montre la
        vidéo d'un clip se pose avec `clip.apply_effect`."""
        return self._session.dress(name, [], self._session.frames(at))

    def nest(self, clips: list[Clip], name: str = "") -> None:
        """Range ces clips dans une séquence, qui les remplace."""
        ids = [self._session.clip(c) for c in clips]
        self._session.engine.run("nest", clip_ids=ids, name=name)

    def __repr__(self) -> str:
        return f"<Timeline, {len(self.clips)} clips, {self.duration:.2f} s>"


class Project:
    """Le projet ouvert."""

    def __init__(self, session: Session):
        self._session = session
        self.timeline = Timeline(session)

    @property
    def size(self) -> tuple[int, int]:
        """Largeur et hauteur de l'image, en pixels."""
        return self._session.model.width, self._session.model.height

    @property
    def fps(self) -> float:
        """Images par seconde."""
        return float(self._session.model.fps)

    def set_format(self, width: int, height: int, fps: float | str | None = None) -> None:
        """Change la taille de l'image, et la cadence si la timeline est vide."""
        fps = self._session.model.fps if fps is None else Fraction(str(fps))
        self._session.engine.run("set_format", width=width, height=height, fps=str(fps))

    @property
    def speakers(self) -> int:
        """Voies du son : 2 en stéréo, 6 en 5.1, 8 en 7.1. Se change. En surround, un son se place
        autour de l'auditeur : `clip.set(around=90)` à droite, 180 derrière, `reach=0` partout,
        `spread` l'écart entre ses deux voies, `center` la part de l'enceinte centrale, `sub` les
        graves envoyés au caisson."""
        return self._session.model.speakers

    @speakers.setter
    def speakers(self, value: int) -> None:
        if value not in SPEAKERS:
            raise ProjectError("speakers vaut 2 (stéréo), 6 (5.1) ou 8 (7.1)")
        self._session.engine.run("set_speakers", speakers=value)

    @property
    def media(self) -> list[Media]:
        """Tous les médias du projet."""
        return [Media(self._session, m.id) for m in self._session.model.media if not m.effect]

    @property
    def effects(self) -> list[str]:
        """Noms des effets enregistrés dans « Mes effets »."""
        return [path.stem for path in effect_file.listed()]

    def find(self, name: str) -> Media:
        """Média portant ce nom, avec ou sans son extension."""
        wanted = name.casefold()
        for media in self.media:
            if wanted in (media.name.casefold(), os.path.splitext(media.name)[0].casefold()):
                return media
        raise ProjectError(f"Aucun média nommé « {name} »")

    def add(self, path: str) -> Media:
        """Importe un fichier, ou renvoie le média s'il est déjà dans le projet."""
        info = probe(os.path.expanduser(path))
        for media in self.media:
            if media.path == info["path"]:
                return media
        number = self._session.model.next_id
        self._session.engine.run("add_media", **info)
        return Media(self._session, number)

    def open(self, sequence: Media | None = None) -> None:
        """Ouvre une séquence, ou revient au montage principal."""
        self._session.engine.run("open_sequence", sequence_id=sequence._id if sequence else 0)

    def export(
        self,
        path: str,
        format: str = "",
        size: int = 0,
        fps: str = "",
        quality: str = "standard",
        hardware: bool = True,
        loudness: float = 0,
        speakers: str = "",
    ) -> str:
        """Exporte le montage. Sans `format`, il se déduit de l'extension. `size` : petit côté.
        `loudness` : volume visé en LUFS, -14 pour YouTube, 0 pour garder celui du montage.
        `speakers` : voies du son, "stereo", "5.1", "7.1" ou "headphones", vide pour celles du
        projet."""
        if self._session.export is None:
            raise ProjectError("L'export n'est pas disponible ici")
        extension = os.path.splitext(path)[1].lstrip(".").lower()
        if not format:
            format = next((k for k, kind in FORMATS.items() if kind.extension == extension), "")
        if format not in FORMATS:
            raise ProjectError(f"Format inconnu : {format or extension or path}")
        settings = Settings(
            format, quality, size, str(fps), hardware, loudness=loudness, speakers=speakers
        )
        job = describe(self._session.model, os.path.expanduser(path), settings)
        return self._session.export(job)["output"]

    def run(self, command: str, **values) -> None:
        """Lance directement une commande du moteur, avec ses temps en images."""
        self._session.engine.run(command, **values)

    def __repr__(self) -> str:
        width, height = self.size
        return f"<Projet, {width}×{height}, {self.fps:g} i/s, {len(self.media)} médias>"
