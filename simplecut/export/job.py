"""Export décrit par des données, exécuté dans un processus séparé.

Une tâche est un simple fichier JSON. L'envoyer à un serveur ne change que l'endroit où elle
s'exécute : voir `server.relay`.
"""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import av
import moderngl
import numpy as np

from ..core.model import MAX_SIZE, Project, ProjectError, from_dict, to_dict
from ..media import loudness
from ..media.source import SAMPLE_RATE
from ..media.surround import NAMES, fold, headphones
from ..media.timeline import TimelineAudio, TimelineVideo, frame_to_sample
from ..media.treatment import Ahead
from ..render.compositor import Compositor, Scene, Size, scene_at
from ..render.cube import load_cube
from ..render.planar import Planar
from . import outside
from .formats import CARDS, FORMATS, QUALITIES, Format, output_size

SPEAKERS = {"": 0, "stereo": 2, "headphones": 2, "5.1": 6, "7.1": 8}
JOB_VERSION = 2
_AUDIO_BLOCK = 1024
_AHEAD = 4  # images sources lues d'avance
_BEHIND = 2  # images composées qui attendent l'encodeur
_FRAME_THREADS, _SLICE_THREADS = 1 << 12, 1 << 13  # ce qu'un codec sait partager entre cœurs
_MOST_WAITING = 2 << 30  # octets d'images confiés à la fois à un encodeur qui en traite plusieurs


@dataclass(frozen=True, slots=True)
class Settings:
    format: str = "mp4-h264"
    quality: str = "standard"
    short_side: int = 0  # 0 : taille du projet
    fps: str = ""  # vide : cadence du projet
    hardware: bool = True
    alpha: bool = False
    sound: bool = True
    loudness: float = 0  # volume visé en LUFS, 0 pour garder celui du montage
    speakers: str = ""  # voies du son : voir `SPEAKERS`, vide pour celles du projet
    still: bool = False  # une seule image, dans un seul fichier

    def __post_init__(self):
        if self.format not in FORMATS or self.quality not in QUALITIES:
            raise ProjectError("Réglages d'export inconnus")
        if self.speakers not in SPEAKERS:
            raise ProjectError(f"Voies du son inconnues : {self.speakers}")
        if not 0 <= self.short_side <= MAX_SIZE:
            raise ProjectError("Taille d'export hors limites")
        if self.loudness and not -40 <= self.loudness <= -8:
            raise ProjectError("Volume visé hors limites : de -40 à -8 LUFS")
        try:
            rate = Fraction(self.fps or 1)
        except (ValueError, ZeroDivisionError) as error:
            raise ProjectError("Cadence invalide") from error
        if not 1 <= rate <= self.kind.max_rate:
            raise ProjectError(f"Ce format va de 1 à {self.kind.max_rate} images par seconde")

    @property
    def kind(self) -> Format:
        return FORMATS[self.format]

    def channels(self, project: Project) -> int:
        """Voies enregistrées : jamais plus que n'en ont le projet et le format."""
        wanted = SPEAKERS[self.speakers] or project.speakers
        return min(wanted, project.speakers, self.kind.voices)

    @property
    def folder(self) -> bool:
        """L'export donne-t-il un dossier d'images numérotées ?"""
        return self.kind.images and not self.still


def describe(project: Project, output: str, settings: Settings) -> dict:
    return {
        "version": JOB_VERSION,
        "project": to_dict(project),
        "output": os.path.abspath(output),
        "settings": asdict(settings),
    }


def run(job: dict, progress: Callable[[int, int], None] = lambda done, total: None) -> dict:
    """Exécute une tâche d'export et renvoie un résumé."""
    if job.get("version") != JOB_VERSION:
        raise ProjectError("Version de tâche d'export inconnue")
    project = from_dict(job["project"])
    settings = Settings(**job["settings"])
    output = Path(job["output"])
    check(project, output, settings.kind)
    if families := job.get("families"):  # sur un serveur, une police peut manquer
        from ..media import fonts, title

        title.prepare()
        if absent := [name for name in families if not fonts.exists(name)]:
            raise ProjectError(f"Police absente du serveur : {', '.join(absent)}")
    render = _Render(project, settings, progress)
    if settings.folder:
        # Une suite d'images va dans son propre dossier, qui ne doit rien contenir.
        folder = output.with_suffix("")
        if folder.exists() and any(folder.iterdir()):
            raise ProjectError(f"Le dossier « {folder.name} » n'est pas vide")
        partial = _partial(folder)
        partial.mkdir()
        try:
            name = folder.name.replace("%", "%%")
            render.write(str(partial).replace("%", "%%") + f"{os.sep}{name}_%06d{output.suffix}")
            if folder.exists():
                folder.rmdir()
            os.replace(partial, folder)
        finally:
            discard(str(partial))
        output = folder
    else:
        # On écrit à côté : un export raté ne remplace jamais un fichier existant.
        partial = _partial(output)
        try:
            render.write(str(partial))
            os.replace(partial, output)
        finally:
            partial.unlink(missing_ok=True)
    return {"output": str(output), "encoder": render.encoder, "frames": render.total}


def _partial(path: Path, pid: int | None = None) -> Path:
    return path.with_name(f".{path.stem}.{pid or os.getpid()}.partial{path.suffix}")


def partial_path(output: str, settings: Settings, pid: int) -> str:
    """Fichier ou dossier provisoire d'un export lancé dans le processus `pid`."""
    path = Path(output)
    return str(_partial(path.with_suffix("") if settings.folder else path, pid))


def discard(path: str) -> None:
    """Efface un export provisoire, et rien d'autre."""
    target = Path(path)
    if ".partial" not in target.name:
        return
    if target.is_dir():
        for file in target.iterdir():
            file.unlink()
        target.rmdir()
    else:
        target.unlink(missing_ok=True)


def check(project: Project, output: Path, kind: Format) -> None:
    if not project.clips:
        raise ProjectError("La timeline est vide")
    if output.suffix.lower() != f".{kind.extension}":
        raise ProjectError(f"Ce format s'enregistre en .{kind.extension}")
    used = {i for s in project.sequences for c in s.clips for i in (c.media_id, c.fill)}
    for media in (m for m in project.media if m.id in used and not (m.is_sequence or m.is_made)):
        if not os.path.exists(media.path):
            raise ProjectError(f"Fichier source introuvable : {media.path}")
        if output.exists() and os.path.samefile(output, media.path):
            raise ProjectError("L'export écraserait un des fichiers source")
    for path in project.masks:
        if not os.path.exists(path):
            raise ProjectError("Masque d'un sujet détouré introuvable : le détourer à nouveau")
    for path in project.fillings:
        if not os.path.exists(path):
            raise ProjectError(
                "Images intermédiaires d'un ralenti introuvables : les recalculer ou les retirer"
            )
    for path in project.luts:
        load_cube(path)
    for path in project.places:
        if not os.path.exists(path):
            raise ProjectError(f"Son d'un lieu introuvable : {path}")


class _Render:
    def __init__(self, project: Project, settings: Settings, progress):
        self._project = project
        self._kind = settings.kind
        self._settings = settings
        self._progress = progress
        self._fps = Fraction(settings.fps) if settings.fps else project.fps
        if self._fps > self._kind.max_rate:
            limit = self._kind.max_rate
            raise ProjectError(f"Ce format s'arrête à {limit} images par seconde")
        self._size = self._full = output_size(project.width, project.height, settings.short_side)
        self._alpha = settings.alpha and self._kind.alpha_pixels is not None
        self._pixels = self._kind.alpha_pixels if self._alpha else self._kind.pixels
        self._sounding = self._kind.audio is not None and settings.sound
        self._failures: set[str] = set()
        self._last: Scene | None = None
        self._gain: float | None = None  # met le son au volume visé
        self._channels = settings.channels(project)
        self._binaural = settings.speakers == "headphones" and project.speakers > 2
        self._around = Ahead()  # le son au casque dépend de ce qui précède
        self._ahead = Ahead()  # le régler demande un peu de ce qui suit
        # Dernière image entamée comprise : on ne perd pas la fin en changeant de cadence.
        seconds = project.duration / project.fps
        self.total = max(1, -int(-seconds * self._fps // 1))
        self._samples = frame_to_sample(project.duration, project.fps)
        self.encoder = self._choose_encoder() if self._kind.encoders else self._kind.audio

    def _options(self, encoder: str) -> dict[str, str]:
        level = QUALITIES.index(self._settings.quality)
        return self._kind.options(encoder, level, max(self._full))

    def _choose_encoder(self) -> str:
        for encoder in self._kind.encoders:
            if encoder in CARDS and (not self._settings.hardware or self._alpha):
                continue
            if self._works(encoder):
                return encoder
        if any(map(outside.wanted, self._kind.encoders)):
            raise ProjectError(outside.NEEDED)
        width, height = self._size
        raise ProjectError(
            f"Le format {self._kind.label} refuse {width}×{height} à {float(self._fps):.5g} i/s"
        )

    def _works(self, encoder: str) -> bool:
        """Un encodeur peut exister dans FFmpeg sans que la machine ou la taille le permette."""
        if self._is_outside(encoder):
            return outside.usable(encoder)
        try:
            codec = av.CodecContext.create(encoder, "w")
            self._configure(codec, encoder)
            codec.time_base = 1 / self._fps
            codec.framerate = self._fps
            codec.open()
            return True
        except (av.error.FFmpegError, ValueError, OverflowError):
            return False

    @staticmethod
    def _is_outside(encoder: str) -> bool:
        return encoder in outside.ENCODERS and encoder not in av.codec.codecs_available

    def _send_outside(self, output: list[str], sound: str | None = None) -> outside.Outside:
        kind = self._kind
        return outside.Outside(
            self.encoder, self._size, self._fps, self._pixels, self._options(self.encoder),
            output, 5 if kind.jpeg_colors else 1, kind.full_range, sound,
        )  # fmt: skip

    def _configure(self, context, encoder: str) -> None:
        context.width, context.height = self._size
        # Par Windows, les cartes refusent le yuv420p. PyAV convertit chaque image, sans perte.
        context.pix_fmt = "nv12" if encoder.endswith("_mf") else self._pixels
        context.options = self._options(encoder)
        if crew := self._crew(encoder, self._size):
            context.thread_type, context.thread_count = "FRAME", crew
        if self._pixels.startswith("yuv"):
            context.color_primaries = context.color_trc = 1  # BT.709
            context.colorspace = 5 if self._kind.jpeg_colors else 1
            context.color_range = 2 if self._kind.full_range else 1

    def _crew(self, encoder: str, size: Size) -> int:
        """Images à encoder en même temps, pour un codec qui n'occuperait sinon qu'un seul cœur.

        0 pour les autres, qui savent se partager une image.
        """
        if self._is_outside(encoder):
            return 0
        abilities = int(av.Codec(encoder, "w").capabilities)
        if not abilities & _FRAME_THREADS or abilities & _SLICE_THREADS:
            return 0
        weight = size[0] * size[1] * av.VideoFormat(self._pixels).padded_bits_per_pixel // 8
        return max(1, min(os.cpu_count() or 1, _MOST_WAITING // weight))

    def write(self, path: str) -> None:
        options = {"movflags": "+faststart"} if self._kind.container in ("mp4", "mov") else {}
        if self._kind.container in ("gif", "apng", "webp"):
            options = {"plays" if self._kind.container == "apng" else "loop": "0"}
        if self._settings.still:
            options = {"update": "1"}  # le nom est pris tel quel, sans numéro
        self._open_sources()
        self._context = create_context() if self._kind.encoders else None
        try:
            if self._kind.encoders and self._is_outside(self.encoder):
                self._write_outside(path, options)
            else:
                with av.open(path, "w", format=self._kind.container, options=options) as container:
                    self._fill(container)
        except av.error.FFmpegError as error:
            raise ProjectError(f"L'encodage a échoué : {error.strerror or error}") from error
        finally:
            self._video.close()
            self._audio.close()
            if self._context:
                self._context.release()

    def _write_outside(self, path: str, options: dict[str, str]) -> None:
        """Le son d'abord, dans un fichier provisoire. Le programme à part écrit tout le reste."""
        sound = f"{path}.son.mka" if self._sounding else None
        writer = None
        try:
            if sound:
                with av.open(sound, "w", format="matroska") as container:
                    self._fill(container, video=False)
            extras = [part for name, value in options.items() for part in (f"-{name}", value)]
            if self._kind.tag:
                extras += ["-tag:v", self._kind.tag]
            writer = self._send_outside([*extras, "-f", self._kind.container, path], sound)
            self._fill(None, writer)
        finally:
            if writer:
                writer.close()
            if sound:
                Path(sound).unlink(missing_ok=True)

    def _open_sources(self) -> None:
        if any(c.title for s in self._project.sequences for c in s.clips):
            from ..media.title import prepare

            prepare()
        sharpness = self._size[1] / self._project.height
        self._video = TimelineVideo(self._failures.add, sharpness)
        self._audio = TimelineAudio(self._failures.add)

    def _fill(self, container, writer: outside.Outside | None = None, video: bool = True) -> None:
        """Écrit tout le fichier. Lire, composer et encoder se font en même temps. `writer` prend
        les images à la place de `container`. Sans `video`, seul le son s'écrit."""
        stream = sound = None
        painting = video and bool(self._kind.encoders)
        if painting and not writer:
            stream = container.add_stream(self.encoder, rate=self._fps)
            self._configure(stream.codec_context, self.encoder)
            if self._kind.tag:
                stream.codec_context.codec_tag = self._kind.tag
        if self._sounding and not writer:
            sound = container.add_stream(
                self._kind.audio, rate=SAMPLE_RATE, layout=NAMES[self._channels]
            )
            if self._kind.audio_rate:
                sound.codec_context.bit_rate = self._kind.audio_rate_for(self._channels)

            if self._settings.loudness:
                found = loudness.measure(self._heard, self._samples)
                self._check_sources()
                if found is not None:
                    more = min(loudness.MOST, self._settings.loudness - found)
                    self._gain = 10 ** (more / 20)

        written = 0

        def encode(image: av.VideoFrame | None, index: int) -> None:
            nonlocal written
            if image and writer:
                writer.put(image)
            elif image:
                image.pts, image.time_base = index, 1 / self._fps
                container.mux(stream.encode(image))
            if sound:  # le son avance avec l'image pour que le fichier reste bien entrelacé
                limit = min(self._samples, frame_to_sample(index + 1, self._fps))
                while written < limit:
                    count = min(_AUDIO_BLOCK, self._samples - written)
                    container.mux(sound.encode(self._sound(written, count)))
                    written += count

        waiting: deque[Future] = deque()

        def finish() -> None:
            waiting.popleft().result()
            self._check_sources()
            # Le son écrit à part ne compte pas : le long reste à faire.
            counted = video or not self._kind.encoders
            self._progress(done - len(waiting) if counted else 0, self.total)

        painter = image = None
        done = 0
        scenes = _in_advance(self._scene if painting else lambda _index: None, self.total)
        if painting:
            held = self._crew(self.encoder, self._size)
            compositor = Compositor(self._context)
            painter = _Painter(compositor, self._kind, self._size, self._alpha, held)
        # À la moindre erreur, on attend que les deux threads aient posé leurs outils.
        with closing(scenes), ThreadPoolExecutor(1) as encoding:
            for done, scene in enumerate(scenes, 1):
                self._check_sources()
                if scene:
                    image = painter.paint(scene)
                waiting.append(encoding.submit(encode, image, done - 1))
                if len(waiting) > _BEHIND:
                    finish()
            while waiting:
                finish()
        for track in (stream, sound):
            if track:
                container.mux(track.encode(None))
        if writer:
            writer.finish()

    def _check_sources(self) -> None:
        if self._failures:
            raise ProjectError(f"Fichier source illisible : {self._failures.pop()}")

    def _scene(self, index: int) -> Scene | None:
        """Ce que montre l'image `index`, ou None si c'est la même que la précédente demandée."""
        project = self._project
        time = index * project.fps / self._fps
        self._video.prepare_next(project, time, int(project.fps) + 1)
        scene = scene_at(project, self._video.layers(project, time), time)
        if scene == self._last:
            return None
        self._last = scene
        return scene

    def _heard(self, start: int, count: int) -> np.ndarray:
        return self._ahead.read(self._mixed, start, count)

    def _mixed(self, start: int, count: int) -> np.ndarray:
        """Le son du montage, sur les voies du fichier."""

        def read(start: int, count: int) -> np.ndarray:
            return self._audio.read(self._project, start, count)

        if self._binaural:
            return headphones(lambda a, n: self._around.read(read, a, n), start, count)
        return fold(read(start, count), self._channels)

    def _sound(self, start: int, count: int) -> av.AudioFrame:
        if self._gain is None:
            data = np.clip(self._mixed(start, count), -1.0, 1.0)
        else:
            data = loudness.limited(self._heard, start, count, self._gain)
        block = av.AudioFrame.from_ndarray(data.reshape(1, -1), "flt", NAMES[self._channels])
        block.sample_rate, block.pts = SAMPLE_RATE, start
        block.time_base = Fraction(1, SAMPLE_RATE)
        return block


def _in_advance(call: Callable, count: int) -> Iterator:
    """Donne `call(0)`, `call(1)`… dans l'ordre, calculés d'avance dans un autre thread."""
    waiting: deque[Future] = deque()
    with ThreadPoolExecutor(1) as pool:
        for index in range(count):
            waiting.append(pool.submit(call, index))
            if len(waiting) > _AHEAD:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()


class _Painter:
    """Compose des images, au format de pixels de l'encodeur.

    Une image rendue reste intacte pendant que les `_BEHIND` suivantes sont composées. `held` :
    images que l'encodeur garde encore un moment après les avoir reçues.
    """

    def __init__(
        self,
        compositor: Compositor,
        kind: Format,
        size: Size,
        alpha: bool,
        held: int,
        part: Size | None = None,
    ):
        self._compositor, self._kind, self._size, self._alpha = compositor, kind, size, alpha
        self._pixels = kind.alpha_pixels if alpha else kind.pixels
        self._part = part or size  # pour n'en composer qu'un morceau, posé en `corner`
        self.corner = 0, 0
        self._used: deque[av.VideoFrame] = deque()
        self._waiting = _BEHIND + held
        self._palette = _Palette(self._part) if self._pixels == "pal8" else None

    def paint(self, scene: Scene) -> av.VideoFrame:
        kind, window = self._kind, (*self.corner, *self._part)
        if Planar.accepts(self._pixels):
            image = self._blank()
            self._compositor.fill(
                image, scene, self._size, kind.full_range, kind.jpeg_colors, window
            )
            return image
        deep, alpha = kind.deep, self._alpha
        target = self._compositor.draw(scene, self._size, deep, alpha, window)
        channels, depth = 4 if alpha else 3, np.uint16 if deep else np.uint8
        data = target.read(components=channels, alignment=1, dtype="nu2" if deep else "f1")
        width, height = self._part
        image = np.frombuffer(data, depth).reshape(height, width, channels)
        layout = {(3, 0): "rgb24", (4, 0): "rgba", (3, 1): "rgb48le", (4, 1): "rgba64le"}
        frame = av.VideoFrame.from_ndarray(image, format=layout[channels, int(deep)])
        return self._palette.apply(frame) if self._palette else frame.reformat(format=self._pixels)

    def _blank(self) -> av.VideoFrame:
        """Une image à remplir. Réserver de la mémoire à chaque fois coûterait cher en 16K."""
        image = self._used.popleft() if len(self._used) > self._waiting else None
        if image:
            address = image.planes[0].buffer_ptr
            image.make_writable()
            if image.planes[0].buffer_ptr != address:
                image = None  # copiée ailleurs : l'encodeur s'en sert toujours
        image = image or av.VideoFrame(*self._part, self._pixels)
        self._used.append(image)
        return image


class _Palette:
    """Choisit 256 couleurs par image : indispensable pour qu'un GIF reste regardable."""

    def __init__(self, size: tuple[int, int]):
        self._graph = graph = av.filter.Graph()
        self._source = graph.add_buffer(
            width=size[0], height=size[1], format=av.VideoFormat("rgb24"), time_base=Fraction(1, 25)
        )
        self._count = 0
        split = graph.add("split")
        choose = graph.add("palettegen", "stats_mode=single")
        apply = graph.add("paletteuse", "new=1:dither=sierra2_4a")
        self._sink = graph.add("buffersink")
        self._source.link_to(split)
        split.link_to(apply, 0, 0)
        split.link_to(choose, 1, 0)
        choose.link_to(apply, 0, 1)
        apply.link_to(self._sink)
        graph.configure()

    def apply(self, frame: av.VideoFrame) -> av.VideoFrame:
        frame.pts, frame.time_base = self._count, Fraction(1, 25)
        self._count += 1
        self._source.push(frame)
        return self._sink.pull()


def create_context() -> moderngl.Context:
    try:
        return moderngl.create_standalone_context(require=330)
    except Exception as first:
        try:  # serveur Linux sans écran
            return moderngl.create_standalone_context(require=330, backend="egl")
        except Exception:
            raise ProjectError(f"OpenGL 3.3 indisponible : {first}") from first
