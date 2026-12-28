"""Encodeurs d'un FFmpeg à part : x264, x265, VP8 et VP9.

SimpleCut ne les contient pas, leur licence GPL n'allant pas avec la sienne. Celui qui les veut
télécharge ce programme indépendant, qui reçoit des images brutes par un tube et écrit le fichier.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import threading
from fractions import Fraction
from pathlib import Path

import av

from ..core.model import ProjectError

ENCODERS = {"libx264", "libx265", "libvpx", "libvpx-vp9"}
WEIGHT = 39 if sys.platform == "win32" else 68  # Mo à télécharger
NEEDED = (
    "Ce format, ou cette taille, demande x264, x265, VP8 et VP9, à télécharger dans les "
    "paramètres, page Export"
)
_PACKAGE = "imageio-ffmpeg"
_VERSION = "0.8.2"
_HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_NAMES = {1: "bt709", 5: "bt470bg"}


def folder() -> Path:
    from ..speech.transcript import data_folder

    return data_folder() / "modules" / f"ffmpeg-{_VERSION}"


def program() -> Path | None:
    """Le programme téléchargé, s'il l'est."""
    place = folder()
    if not (place / "ready").exists():
        return None
    return next((place / "imageio_ffmpeg" / "binaries").glob("ffmpeg-*"), None)


def usable(encoder: str) -> bool:
    """Vrai si cet encodeur est là, dans SimpleCut ou à part."""
    return encoder in av.codec.codecs_available or bool(encoder in ENCODERS and program())


def wanted(encoder: str) -> bool:
    """Vrai s'il suffit de télécharger le programme pour avoir cet encodeur."""
    return encoder in ENCODERS and not usable(encoder)


def separate() -> bool:
    """Faux si SimpleCut les a déjà tous, comme avec le PyAV de PyPI."""
    return not ENCODERS <= av.codec.codecs_available


def remove() -> None:
    (folder() / "ready").unlink(missing_ok=True)
    shutil.rmtree(folder(), ignore_errors=False)


def install() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--upgrade",
         "--no-deps", "--only-binary", ":all:", "--target", str(folder()),
         f"{_PACKAGE}=={_VERSION}"],
        stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace",
        creationflags=_HIDDEN,
    )  # fmt: skip
    if result.returncode:
        raise ProjectError(f"Téléchargement impossible : {result.stderr.strip()[-400:]}")
    (folder() / "ready").touch()
    if (found := program()) is None:
        (folder() / "ready").unlink()
        raise ProjectError("Ce système n'a pas de version de ces encodeurs")
    found.chmod(0o755)


class Outside:
    """Un encodage en cours dans le programme à part."""

    def __init__(
        self,
        encoder: str,
        size: tuple[int, int],
        fps: Fraction,
        pixels: str,
        options: dict[str, str],
        output: list[str],
        matrix: int = 1,
        full_range: bool = False,
        sound: str | None = None,
    ):
        """`output` : derniers arguments, format et fichier. `sound` : fichier dont prendre le
        son, déjà encodé."""
        path = program()
        if path is None:
            raise ProjectError(NEEDED)
        colors = [
            "-color_range", "pc" if full_range else "tv", "-colorspace", _NAMES[matrix],
            "-color_primaries", "bt709", "-color_trc", "bt709",
        ]  # fmt: skip
        command = [
            str(path), "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pixel_format", pixels, "-video_size", f"{size[0]}x{size[1]}",
            "-framerate", str(fps), *colors, "-i", "pipe:0",
        ]  # fmt: skip
        if sound:
            command += ["-i", sound, "-map", "0:v", "-map", "1:a", "-c:a", "copy"]
        command += ["-c:v", encoder, "-pix_fmt", pixels, *colors]
        for name, value in options.items():
            command += [f"-{name}:v", value]
        if pixels.startswith("yuva"):
            command += ["-auto-alt-ref", "0"]
        self._process = subprocess.Popen(
            [*command, *output], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, creationflags=_HIDDEN,
        )  # fmt: skip
        self._said = b""
        self.data = bytearray()  # le fichier, si `output` finit par « pipe:1 »
        self._readers = [
            threading.Thread(target=read, daemon=True) for read in (self._listen, self._gather)
        ]
        for reader in self._readers:
            reader.start()

    def _listen(self) -> None:
        for line in self._process.stderr:
            self._said = (self._said + line)[-2000:]

    def _gather(self) -> None:
        while block := self._process.stdout.read(1 << 16):
            self.data += block

    def put(self, image: av.VideoFrame) -> None:
        try:
            for row in _rows(image):
                self._process.stdin.write(row)
        except OSError:  # il s'est arrêté : sa raison est dans ce qu'il a dit
            self.finish()
            raise ProjectError("L'encodage s'est arrêté") from None

    def finish(self) -> None:
        try:
            self._process.stdin.close()
        except OSError:
            pass
        code = self._process.wait()
        for reader in self._readers:
            reader.join()
        if code:
            said = self._said.decode("utf-8", "replace").strip()
            raise ProjectError(f"L'encodage a échoué : {said or code}")

    def close(self) -> None:
        """Sans effet s'il a fini, sinon l'interrompt."""
        if self._process.poll() is None:
            self._process.kill()
            self._process.wait()
        for pipe in (self._process.stdin, self._process.stdout, self._process.stderr):
            try:
                pipe.close()
            except OSError:
                pass


def _rows(image: av.VideoFrame):
    """Les plans de l'image, sans ce que FFmpeg ajoute au bout de chaque ligne."""
    depth = 2 if image.format.name.endswith("le") else 1
    for plane in image.planes:
        data, width = memoryview(plane), plane.width * depth
        if plane.line_size == width:
            yield data[: width * plane.height]
        else:
            for row in range(plane.height):
                yield data[row * plane.line_size :][:width]
