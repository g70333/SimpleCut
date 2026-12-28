"""Image et son de la timeline à un instant donné. Sert à l'aperçu comme à l'export."""

from __future__ import annotations

import threading
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import partial
from operator import attrgetter

import av
import numpy as np

from ..core.model import (
    AUDIO,
    SILENCE,
    SURROUND_FIELDS,
    VIDEO,
    Animation,
    Clip,
    Look,
    Media,
    Mix,
    Project,
    Sound,
    Strip,
    Track,
)
from .between import BetweenReader
from .gltf import ModelReader
from .placed import Path, path_key, path_of
from .proxy import ProxyReader
from .solid import Volume
from .sounds import RESONANT, TO_SUB, Rack, tail
from .source import SAMPLE_RATE, AudioReader, ImageReader, Picture, VideoReader
from .stretch import Stretcher
from .surround import SUB, matrix, neutral, sides, spread_out
from .treatment import Ahead, Treated


@dataclass(frozen=True, slots=True)
class Nested:
    """Une séquence imbriquée à un instant : le moteur de rendu la compose comme un montage."""

    project: Project  # vu depuis cette séquence
    layers: list[Layer]
    frame: Fraction
    rotation = 0
    pixel_aspect = 1.0
    natural = 0.0

    @property
    def size(self) -> tuple[int, int]:
        return self.project.width, self.project.height


# Un clip visible et son image source. Les réglages sont lus dans le projet au moment du rendu.
Layer = tuple[int, Picture | Volume | Nested]
_OPEN = 12  # fichiers gardés ouverts
_GREY = 88  # d'un emplacement vidéo que rien ne remplit
_FAILURES = (av.error.FFmpegError, OSError, IndexError)


def _blank(project: Project) -> Picture:
    """Écran gris aux proportions du cadre. Toujours le même objet : il ne part qu'une fois."""
    if "blank" not in project._known:
        scale = 256 / max(project.width, project.height)
        size = [max(1, round(side * scale)) for side in (project.height, project.width)]
        plane = np.full((*size, 4), _GREY, np.uint8)
        plane[..., 3] = 255
        ratio = Fraction(project.width, project.height) / Fraction(size[1], size[0])
        project._known["blank"] = Picture(planes=(plane,), pixel_aspect=float(ratio))
    return project._known["blank"]


class _Pool:
    """Garde quelques fichiers ouverts, un par clip, pour enchaîner sans attente."""

    def __init__(self, size: int):
        self.size = size
        self._readers: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def get(self, clip: Clip, media: Media, open_reader, path: str = ""):
        key = (clip.id, media.id, path or media.path)
        with self._lock:
            if key not in self._readers:
                self._readers[key] = open_reader(media)
                while len(self._readers) > self.size:
                    self._readers.popitem(last=False)[1].close()
            self._readers.move_to_end(key)
            return self._readers[key]

    def forget(self, path: str) -> None:
        """Ferme un fichier dont on ne se sert plus."""
        with self._lock:
            for key in [key for key in self._readers if key[2] == path]:
                self._readers.pop(key).close()

    def close(self) -> None:
        with self._lock:
            for reader in self._readers.values():
                reader.close()
            self._readers.clear()


class TimelineVideo:
    def __init__(
        self,
        on_error=lambda path: None,
        sharpness: float = 1.0,
        proxies: dict[str, str] | None = None,
    ):
        self.proxies = proxies or {}  # copie légère à lire à la place de certains fichiers
        self._lent = self.proxies  # ceux dont des fichiers sont peut-être ouverts
        self._pool = _Pool(_OPEN)
        self._masks = _Pool(8)
        self._between = _Pool(8)
        # Dernière image détourée de chaque clip : la même tant que rien ne change
        self._masked: dict[int, tuple[Picture, Picture, Picture]] = {}
        self._on_error = on_error
        self._sharpness = sharpness  # pixels de sortie par pixel du projet, pour les titres
        self._prepared: set[tuple] = set()
        self.arrived = True  # faux si `until` a interrompu la recherche d'une image

    def layers(self, project: Project, frame, until: float | None = None) -> list[Layer]:
        """Images visibles à l'instant `frame`, de la piste du bas à celle du haut.

        `frame` peut être fractionnaire quand l'export n'a pas la cadence du projet. Après l'heure
        `until`, on rend ce qu'on a : `arrived` est alors faux, et le même appel continue.
        """
        self.arrived = True
        if self._lent is not self.proxies:
            before, self._lent = self._lent, self.proxies
            for path in set(before.values()) - set(self.proxies.values()):
                self._pool.forget(path)
        visible = {c.track_id: c for c in project.clips_at(frame)}
        self._pool.size = max(_OPEN, len(visible) + 4)  # une scène montre des dizaines de couches
        found = []
        for track in project.tracks_of(VIDEO):
            if track.id not in visible or not track.enabled:
                continue
            mix = project.mix_at(track.id, frame)
            for clip in (mix.before, mix.after) if mix else (visible[track.id],):
                picture = self._read(project, clip, frame, until)
                if picture:
                    found.append((clip.id, picture))
        return found

    def prepare_next(self, project: Project, frame, ahead: int) -> None:
        """Ouvre les clips suivants en arrière-plan pour que les coupes ne fassent pas d'à-coup."""
        for clip in project.starting(frame, frame + ahead):
            key = (clip.id, clip.source_in, clip.speed, clip.ramp, clip.transition, project.fps)
            if key in self._prepared or project.get_track(clip.track_id).kind != VIDEO:
                continue
            self._prepared.add(key)
            mix = project.mix_into(clip)
            first = max(frame, mix.start) if mix else clip.start
            thread = threading.Thread(target=self._read, args=(project, clip, first))
            thread.daemon = True
            thread.start()

    def forget_prepared(self) -> None:
        self._prepared.clear()

    def close(self) -> None:
        self._pool.close()
        self._masks.close()
        self._between.close()

    def _read(
        self, project: Project, clip: Clip, frame, until: float | None = None
    ) -> Picture | Volume | Nested | None:
        if clip.rig:
            return _blank(project) if clip.rig == "slot" else None
        if clip.title:
            # Qt n'est chargé que s'il y a un titre.
            if clip.title.depth:
                from .relief import solid_title

                return solid_title(clip.title, project.height)
            from .title import draw_title

            zoom = min(4.0, max(1.0, clip.look.scale))
            return draw_title(clip.title, project.height, self._sharpness * zoom)
        media = project.source(clip)
        time = clip.seen_time(frame, project.fps)
        try:
            light = self.proxies.get(media.path, "")
            reader = self._pool.get(
                clip, media, partial(self._open, self._limit(project, clip)), light
            )
            if media.is_model:
                return reader.picture_at(time)
            if media.is_image:
                return self._cut(clip, media, reader.picture_at(time), Fraction(0), None)
            if not media.is_sequence:
                reader = self._filled(clip, media, time) or reader
                picture = reader.picture_at(time, until)
                if until is not None and not reader.arrived:
                    self.arrived = False
                return self._cut(clip, media, picture, time, until)
            inside = project.inside(clip)
            reader.proxies = self.proxies
            layers = reader.layers(inside, time * project.fps, until)
            if until is not None and not reader.arrived:
                self.arrived = False
            reader.prepare_next(inside, time * project.fps, int(project.fps) + 1)
            return Nested(inside, layers, time * project.fps)
        except _FAILURES:
            self._on_error(media.path)
            return None

    def _filled(self, clip: Clip, media: Media, time: Fraction) -> BetweenReader | None:
        """De quoi lire l'image intermédiaire de cet instant, s'il en a une."""
        if not (path := clip.look.between):
            return None
        try:
            reader = self._between.get(clip, media, lambda m: BetweenReader(path, m.path), path)
        except _FAILURES:
            self._on_error(path)
            return None
        return reader if reader.holds(time) else None

    def _cut(
        self, clip: Clip, media: Media, picture: Picture | None, time: Fraction, until: float | None
    ) -> Picture | None:
        """Ajoute à une image le masque du sujet, si le clip est détouré."""
        path = clip.look.subject
        if not path or picture is None:
            return picture
        try:
            reader = self._masks.get(clip, media, lambda _media: VideoReader(path), path)
            mask = reader.picture_at(time, until)
        except _FAILURES:
            self._on_error(path)
            return picture
        if until is not None and not reader.arrived:
            self.arrived = False
        if mask is None:
            return picture
        known = self._masked.get(clip.id)
        if known is None or known[0] is not picture or known[1] is not mask:
            known = picture, mask, replace(picture, mask=mask.planes[0])
            self._masked.pop(clip.id, None)
            self._masked[clip.id] = known
            while len(self._masked) > 8:
                self._masked.pop(next(iter(self._masked)))
        return known[2]

    def _limit(self, project: Project, clip: Clip) -> int:
        """Taille utile d'une photo dans une scène, où il peut y en avoir des dizaines. Sinon 0."""
        if not project.current or not project.get_media(project.current).is_scene:
            return 0
        side = max(project.width, project.height) * self._sharpness
        return round(1.25 * side * min(4.0, max(1.0, clip.look.scale)))

    def _open(self, limit: int, media: Media):
        if media.is_sequence:
            return TimelineVideo(self._on_error, self._sharpness, self.proxies)
        if light := self.proxies.get(media.path):
            try:
                return ProxyReader(light)
            except _FAILURES:
                pass  # effacé ou abîmé : l'original le remplace
        if media.is_model:
            return ModelReader(media.path)
        return ImageReader(media.path, limit) if media.is_image else VideoReader(media.path)


class _SequenceAudio:
    """Une séquence imbriquée, lue comme un fichier son."""

    def __init__(self, on_error, channels: int):
        self._mix = TimelineAudio(on_error)
        self.channels = channels
        self.project: Project | None = None

    def read(self, start: int, count: int) -> np.ndarray:
        return self._mix.read(self.project, start, count)

    def close(self) -> None:
        self._mix.close()


_BLOCK = 480  # 10 ms : on cherche les voix à ce rythme
_SPOKEN = 10 ** (-38 / 20)  # une voix plus faible ne baisse rien
_HOLD, _EARLY = 50, 25  # la musique attend 0,5 s avant de remonter, et baisse 0,25 s d'avance
_SLOPE = np.hanning(42)[1:-1] / np.hanning(42)[1:-1].sum()  # en 0,4 s


class _Voices:
    """Dit quand une voix parle, pour baisser la musique."""

    def __init__(self, on_error):
        self._mix = TimelineAudio(on_error)
        self._first = 0
        self._levels = np.zeros(0)  # à partir de `_first`, un par bloc
        self._project: Project | None = None  # celui dont viennent ces niveaux

    def lowered(self, project: Project, start: int, count: int) -> np.ndarray:
        """Pour chaque échantillon, de 0, la musique est à son volume, à 1, elle est baissée."""
        side = len(_SLOPE) // 2
        first, last = start // _BLOCK - side - 1, (start + count) // _BLOCK + side + 2
        levels = self._read(project, first - _HOLD - 1, last + _EARLY + 1)
        spoken = np.sqrt(np.convolve(levels, np.full(3, 1 / 3), "valid")) > _SPOKEN
        around = np.lib.stride_tricks.sliding_window_view(spoken, _HOLD + _EARLY + 1)
        curve = np.convolve(around.any(axis=1), _SLOPE, "valid")
        places = (np.arange(len(curve)) + first + side) * _BLOCK
        return np.interp(np.arange(start, start + count), places, curve).astype(np.float32)

    def _read(self, project: Project, first: int, last: int) -> np.ndarray:
        if project is not self._project:
            self._project, self._levels = project, self._levels[:0]
        end = self._first + len(self._levels)
        if first < self._first or first > end:
            self._first = end = first
            self._levels = self._levels[:0]
        if last > end:
            data = self._mix.read(project, end * _BLOCK, (last - end) * _BLOCK, voices=True)
            power = (data**2).mean(axis=1).reshape(-1, _BLOCK).mean(axis=1)
            self._levels = np.concatenate([self._levels[first - self._first :], power])
            self._first = first
        return self._levels[first - self._first :][: last - first]

    def close(self) -> None:
        self._mix.close()


class TimelineAudio:
    """Le mixage : chaque clip passe par ses effets, puis chaque piste par les siens, puis tout."""

    def __init__(self, on_error=lambda path: None):
        self._pool = _Pool(24)
        self._on_error = on_error
        self._voices: _Voices | None = None  # sert à la première musique à baisser
        self._paths: dict[int, tuple] = {}  # trajet des sons posés dans l'espace, par clip
        self._aheads: dict[int, tuple] = {}
        self._racks: OrderedDict = OrderedDict()  # par clip, par piste, 0 pour la sortie
        self._next: int | None = None  # où finit la dernière lecture
        self._follows = False
        self.levels: dict[int, tuple[float, ...]] = {}  # crêtes de la dernière lecture, par piste
        self.tap = 0  # piste écoutée de près, 0 pour la sortie
        self.tapped: np.ndarray | None = None  # son de cette piste à la dernière lecture

    def read(self, project: Project, start: int, count: int, voices: bool = False) -> np.ndarray:
        """`count` échantillons mixés à partir de l'échantillon `start` de la timeline, avec une
        colonne par voie du projet.

        `voices` : seulement les voix qui font baisser la musique, en stéréo et sans aucun effet.
        """
        self._follows, self._next = start == self._next, start + count
        self.levels, self.tapped = {}, None
        tracks = _open_tracks(project)
        if voices:
            return self._mix(project.in_stereo, tracks, start, count, True)
        master = lambda a, n: self._mix(project, tracks, a, n)  # noqa: E731
        return self._through(project, 0, project.master, master, start, count)

    def _mix(
        self, project: Project, tracks: list[Track], start: int, count: int, voices: bool = False
    ) -> np.ndarray:
        output = np.zeros((count, project.speakers), np.float32)
        for track in tracks:
            if voices:
                output += self._track(project, track, start, count, True)
                continue
            clips = lambda a, n, track=track: self._track(project, track, a, n)  # noqa: E731
            data = self._through(project, track.id, track.strip, clips, start, count)
            output += data
            if track.id == self.tap:
                self.tapped = data
            self.levels[track.id] = tuple(np.abs(data).max(axis=0).tolist())
        return output

    def _through(
        self, project: Project, number: int, strip: Strip, get, start: int, count: int
    ) -> np.ndarray:
        """Le son d'une tranche de la console."""
        channels, place = project.speakers, None
        if channels > 2 and (strip.sub or not neutral(strip)):
            gains = matrix([strip], channels, channels)
            place = lambda data, _at: _placed(data, channels, gains, None, strip.sub)  # noqa: E731
        data = self._shaped(
            project, number, strip.sounds, {}, get, start, count, channels, place, strip.sub > 0
        )
        return data * _sides(strip, channels) if strip.volume or strip.pan else data

    def _shaped(
        self, project: Project, number: int, sounds: tuple[Sound, ...], curves: dict, get,
        start: int, count: int, channels: int, place=None, sub: bool = False,
    ) -> np.ndarray:  # fmt: skip
        """Le son passé par ses effets, et par `place` qui le pose sur les enceintes. Une
        résonance vient après : elle répond ainsi de partout."""

        def through(key, sounds, get, start: int, count: int, channels: int) -> np.ndarray:
            if not any(sound.on for sound in sounds):
                return get(start, count)
            return self._rack(key).read(
                sounds, curves, get, start, count, project, self._follows, channels
            )

        if place is None:
            return through(number, sounds, get, start, count, channels)
        cut = next((i for i, s in enumerate(sounds) if s.on and s.kind in RESONANT), len(sounds))
        before = (*sounds[:cut], TO_SUB) if sub else sounds[:cut]

        def set_down(start: int, count: int) -> np.ndarray:
            return place(through((number, 1), before, get, start, count, channels), start)

        return through(number, sounds[cut:], set_down, start, count, project.speakers)

    def _rack(self, number) -> Rack:
        rack = self._racks.setdefault(number, Rack())
        self._racks.move_to_end(number)
        while len(self._racks) > 48:
            self._racks.popitem(last=False)
        return rack

    def _track(
        self, project: Project, track: Track, start: int, count: int, voices: bool = False
    ) -> np.ndarray:
        """Les clips d'une piste, avant ses propres effets."""
        output = np.zeros((count, project.speakers), np.float32)
        first, last = (int(s * project.fps / SAMPLE_RATE) for s in (start, start + count))
        lowered = None
        heard = self._heard(project, track, first, last)
        if voices:
            heard = _speaking(project, heard)
        for clip in heard:
            after = project.neighbours(clip)[1]
            enter, leave = project.mix_into(clip), project.mix_into(after) if after else None
            first = frame_to_sample(enter.start if enter else clip.start, project.fps)
            last = frame_to_sample(leave.end if leave else clip.end, project.fps)
            path = None
            if clip.look.placed and not voices:
                path, clip = self._path(project, clip), _unbalanced(clip)
            sounds = () if voices else clip.look.sounds
            ends = last + round(tail(sounds) * SAMPLE_RATE)
            low, high = max(start, first), min(start + count, ends)
            if low >= high:
                continue
            origin = frame_to_sample(clip.start, project.fps)
            length = frame_to_sample(clip.end, project.fps) - origin
            media = project.source(clip)
            fades = [(enter, True)] * bool(enter) + [(leave, False)] * bool(leave)

            def dry(at: int, number: int, clip=clip, media=media, length=length) -> np.ndarray:
                sound = self._reader(project, clip, media)
                content = None
                if media.is_sequence:
                    content = sound.source.reader.project = project.inside(clip)
                return sound.read(clip, at, number, length, content)

            def edged(
                at: int, number: int, dry=dry, clip=clip, fades=fades, length=length,
                origin=origin, begin=first - origin, end=last - origin, media=media,
            ) -> np.ndarray:  # fmt: skip
                """Avant les effets : le son commence, finit et se fond, puis il résonne."""
                data = np.zeros((number, self._reader(project, clip, media).channels), np.float32)
                low, high = max(at, begin), min(at + number, end)
                if low < high:
                    part = dry(low, high - low) * _ramp(clip, low, high - low, length)
                    for mix, rising in fades:
                        part = part * _crossfade(project, mix, origin + low, high - low, rising)
                    data[low - at : high - at] = part
                return data

            place = sub = None
            if project.speakers > 2 and not voices:
                sub = clip.look.sub > 0 or clip.animation("sub") is not None
                place = partial(_set_around, project, clip)
            get, faded = (edged, True) if sounds else (dry, False)
            if path:
                place = partial(_set_down, project, clip, path)
                if path.delays is not None:
                    get, faded = self._late(project, clip, path, edged), True
            try:
                data = self._shaped(
                    project, clip.id, sounds, _curves(project, clip) if sounds else {},
                    get, low - origin, high - low,
                    self._reader(project, clip, media).channels, place, bool(sub),
                )  # fmt: skip
            except _FAILURES:
                self._on_error(media.path)
                continue
            gain = _gain(project, clip, low - origin, high - low)
            if not faded:
                gain = gain * _ramp(clip, low - origin, high - low, length)
                for mix, rising in fades:
                    gain = gain * _crossfade(project, mix, low, high - low, rising)
            if clip.look.duck and not voices:
                if lowered is None:
                    self._voices = self._voices or _Voices(self._on_error)
                    lowered = self._voices.lowered(project, start, count)
                part = lowered[low - start : high - start]
                gain = gain * 10 ** (part[:, None] * np.float32(-clip.look.duck / 20))
            output[low - start : high - start] += data * gain
        return output

    def _path(self, project: Project, clip: Clip) -> Path:
        """Le trajet d'un son posé dans l'espace. Il se recalcule si quelque chose a bougé."""
        key = path_key(project, clip)
        known = self._paths.get(clip.id)
        if known is None or known[0] != key:
            known = self._paths[clip.id] = key, path_of(project, clip)
            while len(self._paths) > 200:
                self._paths.pop(next(iter(self._paths)))
        return known[1]

    def _late(self, project: Project, clip: Clip, path: Path, get):
        """Le son comme il arrive : il se resserre quand la source approche, et s'étire après."""
        known = self._aheads.get(clip.id)
        if known is None or known[0] is not project or not self._follows:
            known = self._aheads[clip.id] = project, Ahead()
            while len(self._aheads) > 48:
                self._aheads.pop(next(iter(self._aheads)))
        return lambda at, number: path.late(partial(known[1].read, get), at, number)

    @staticmethod
    def _heard(project: Project, track: Track, first: int, last: int) -> list[Clip]:
        """Clips d'une piste qui s'entendent entre deux images. Une transition fait entendre aussi
        leurs voisins, et un effet peut les faire durer."""
        line = project.on_track(track.id)
        low, high = (bisect_right(line, f, key=attrgetter("start")) for f in (first, last))
        found = line[max(0, low - 2) : high + 1]
        near = {c.id for c in found}
        ringing = (c for c in project.ringing(track.id) if c.end <= first and c.id not in near)
        found = [*(c for c in ringing if first - c.end < 13 * project.fps), *found]
        return [c for c in found if c.look.volume > SILENCE or c.animation("volume")]

    def _reader(self, project: Project, clip: Clip, media: Media) -> Treated:
        channels = project.speakers
        opened = partial(self._open, channels)
        return self._pool.get(clip, media, opened, f"{channels} {media.path}")

    def _open(self, channels: int, media: Media) -> Treated:
        if media.is_sequence:
            return Treated(Stretcher(_SequenceAudio(self._on_error, channels)))
        return Treated(Stretcher(AudioReader(media.path, channels)))

    def close(self) -> None:
        self._pool.close()
        if self._voices:
            self._voices.close()


def _open_tracks(project: Project) -> list[Track]:
    """Pistes son que l'on entend."""
    return [t for t in project.tracks_of(AUDIO) if t.id in project.playing]


class _Animated:
    """Valeurs d'un réglage d'effet, d'après ses images clés."""

    def __init__(self, animation: Animation, per_frame: float):
        self.key = animation
        self._per_frame = per_frame

    def __call__(self, places: np.ndarray) -> np.ndarray:
        spots = places / self._per_frame
        first, last = int(np.floor(spots.min())), int(np.ceil(spots.max())) + 1
        frames = np.arange(first, last + 1)
        return np.interp(spots, frames, [self.key.value_at(int(f)) for f in frames])


def _curves(project: Project, clip: Clip) -> dict[str, _Animated]:
    per_frame = SAMPLE_RATE / float(project.fps)
    names = (a for a in clip.animations if a.name.startswith("sound"))
    return {a.name: _Animated(a, per_frame) for a in names}


def _speaking(project: Project, heard: list[Clip]) -> list[Clip]:
    """Les voix, parmi ces clips. Si aucun n'est désigné dans le montage, tout ce qui n'est pas de
    la musique à baisser compte comme une voix."""
    if any(c.look.voice for c in project.clips):
        return [c for c in heard if c.look.voice]
    return [c for c in heard if not c.look.duck]


def _crossfade(project: Project, mix: Mix, start: int, count: int, rising: bool) -> np.ndarray:
    """Fondu croisé à puissance constante : le volume ne creuse pas au milieu."""
    first, last = (frame_to_sample(f, project.fps) for f in (mix.start, mix.end))
    part = (np.arange(start, start + count, dtype=np.float32) - first) / max(1, last - first)
    angle = np.clip(part, 0, 1) * (np.pi / 2)
    return (np.sin(angle) if rising else np.cos(angle))[:, None]


def _gain(project: Project, clip: Clip, offset: int, count: int) -> np.ndarray:
    """Volume et balance d'un clip, pour chaque échantillon et chaque voie."""
    channels = project.speakers
    if not clip.animation("volume") and not clip.animation("pan"):
        return _sides(clip.look, channels)
    looks, spots = _along(project, clip, offset, count)
    levels, frames = np.array([_sides(look, channels) for look in looks]), np.arange(len(looks))
    gain = np.stack([np.interp(spots, frames, levels[:, i]) for i in range(channels)], axis=1)
    return gain.astype(np.float32)


def _along(project: Project, clip: Clip, offset: int, count: int) -> tuple[list[Look], np.ndarray]:
    """Réglages d'un clip à chaque image de ce passage, et place de chaque échantillon entre elles.
    On relie ensuite les points : aucun grésillement."""
    per_frame = SAMPLE_RATE / float(project.fps)
    first, last = int(offset // per_frame), int((offset + count) // per_frame) + 2
    looks = [clip.look_at(clip.start + frame) for frame in range(first, last)]
    return looks, np.arange(offset, offset + count) / per_frame - first


def _set_around(project: Project, clip: Clip, data: np.ndarray, offset: int) -> np.ndarray:
    """Pose le son d'un clip sur les enceintes, là où ses réglages le demandent."""
    looks, spots = [clip.look], None
    if any(clip.animation(name) for name in SURROUND_FIELDS):
        looks, spots = _along(project, clip, offset, len(data))
    sources = data.shape[1] // 2 * 2  # une voie de plus porte ce qui va au caisson
    subs = np.array([look.sub for look in looks])
    return _placed(data, sources, matrix(looks, sources, project.speakers), spots, subs)


def _set_down(
    project: Project, clip: Clip, path: Path, data: np.ndarray, offset: int
) -> np.ndarray:
    """Pose un son de l'espace sur les enceintes, là où la caméra l'entend."""
    looks, spots = _along(project, clip, offset, len(data)) if data.shape[1] % 2 else ([], None)
    sources = data.shape[1] // 2 * 2
    output = path.heard(data[:, :sources], offset)
    if looks:
        subs = np.interp(spots, np.arange(len(looks)), [look.sub for look in looks])
        output[:, SUB] += data[:, sources] * path.level(offset, len(data)) * subs
    return output.astype(np.float32)


def _unbalanced(clip: Clip) -> Clip:
    """Le même son sans sa balance : c'est sa place dans l'espace qui décide."""
    kept = tuple(a for a in clip.animations if a.name != "pan")
    return replace(clip, look=replace(clip.look, pan=0.0), animations=kept)


def _placed(data: np.ndarray, sources: int, gains: np.ndarray, spots, subs) -> np.ndarray:
    output = spread_out(data[:, :sources], gains, spots)
    if data.shape[1] > sources:
        amount = subs if spots is None else np.interp(spots, np.arange(len(subs)), subs)
        output[:, SUB] += data[:, sources] * np.asarray(amount, np.float32)
    return output


def _ramp(clip: Clip, offset: int, count: int, length: int) -> np.ndarray | float:
    """Fondus d'entrée et de sortie d'un clip."""
    look = clip.look
    if not look.fade_in and not look.fade_out:
        return 1.0
    position = np.clip(np.arange(offset, offset + count, dtype=np.float32), 0, length)
    ramp = np.ones(count, np.float32)
    if look.fade_in:
        ramp = np.minimum(ramp, position / (look.fade_in * SAMPLE_RATE))
    if look.fade_out:
        ramp = np.minimum(ramp, (length - position) / (look.fade_out * SAMPLE_RATE))
    return ramp[:, None]


def _sides(look, channels: int) -> np.ndarray:
    """Force de chaque voie, selon le volume et la balance."""
    level = 10 ** (look.volume / 20) if look.volume > SILENCE else 0.0
    return np.minimum(1, 1 + look.pan * sides(channels)).astype(np.float32) * level


def frame_to_sample(frame, fps: Fraction) -> int:
    return int(frame * SAMPLE_RATE / fps)
