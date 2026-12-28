"""Vignettes et formes d'onde, calculées en arrière-plan et gardées en mémoire."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from collections import OrderedDict
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QImage

from ..core.model import MODELS, Media
from ..media import peaks as peaks_file
from ..media.gltf import ModelReader
from ..media.source import VideoReader, read_peaks
from .estimator import write_job
from .servers import arguments, chosen

HEIGHT = 72
_KEPT = 3000
_QUEUE = 200
_OPEN_FILES = 3
LONG = 600  # secondes de son à partir desquelles sa forme d'onde est gardée sur le disque
_FAILURES = (av.error.FFmpegError, OSError, IndexError)

_Key = tuple[str, Fraction, bool]


class Thumbnails(QObject):
    ready = Signal()

    def __init__(self, playing=lambda: False):
        super().__init__()
        self._playing = playing
        self._images: OrderedDict[_Key, QImage | None] = OrderedDict()
        self._peaks: dict[str, np.ndarray | None] = {}
        self._wanted: OrderedDict[_Key, None] = OrderedDict()
        self._sounds: list[str] = []
        self._long: list[str] = []  # lus à part : un long rush ne retarde pas les autres
        self._condition = threading.Condition()
        self._closing = False

        def read(path: str) -> np.ndarray:
            return read_peaks(path, lambda: self._closing)

        self._threads = [
            threading.Thread(target=self._draw, daemon=True),
            threading.Thread(target=self._listen, args=(self._sounds, read), daemon=True),
            threading.Thread(target=self._listen, args=(self._long, self._read_long), daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def image(self, media: Media, moment: Fraction, exact: bool = False) -> QImage | None:
        """Vignette si elle est prête. Sinon, elle est demandée et `ready` préviendra."""
        if not media.path:
            return None  # titre ou séquence
        key = (media.path, Fraction(0), True) if media.is_image else (media.path, moment, exact)
        with self._condition:
            if key in self._images:
                self._images.move_to_end(key)
                return self._images[key]
            self._wanted[key] = None
            self._wanted.move_to_end(key)  # ce que l'on regarde maintenant passe en premier
            while len(self._wanted) > _QUEUE:
                self._wanted.popitem(last=False)
            self._condition.notify_all()
        return None

    def peaks(self, media: Media) -> np.ndarray | None:
        if not media.path:
            return None
        with self._condition:
            if media.path not in self._peaks:
                self._peaks[media.path] = None
                (self._long if media.duration >= LONG else self._sounds).append(media.path)
                self._condition.notify_all()
            return self._peaks[media.path]

    def close(self) -> None:
        with self._condition:
            self._closing = True
            self._condition.notify_all()
        for thread in self._threads:
            thread.join()

    def _draw(self) -> None:
        readers: OrderedDict[str, VideoReader | ModelReader] = OrderedDict()
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closing or self._wanted)
                if self._closing:
                    break
                key = self._wanted.popitem()[0]
            if self._playing():
                time.sleep(0.05)  # la lecture passe avant les vignettes
            path, moment, exact = key
            image = None
            try:
                if path not in readers:
                    solid = path.lower().endswith(MODELS)
                    readers[path] = ModelReader(path) if solid else VideoReader(path)
                    if len(readers) > _OPEN_FILES:
                        readers.popitem(last=False)[1].close()
                readers.move_to_end(path)
                data = readers[path].thumbnail(moment, HEIGHT, exact)
                if data is not None:
                    height, width = data.shape[:2]
                    image = QImage(
                        data.tobytes(), width, height, width * 3, QImage.Format.Format_RGB888
                    ).copy()
            except _FAILURES:
                pass  # fichier illisible : pas de vignette, l'aperçu préviendra l'utilisateur
            with self._condition:
                self._images[key] = image
                while len(self._images) > _KEPT:
                    self._images.popitem(last=False)
            self.ready.emit()
        for reader in readers.values():
            reader.close()

    def _read_long(self, path: str) -> np.ndarray:
        """Lire un long rush en entier prend des minutes : un serveur peut le faire, et le résultat
        est gardé."""
        found = peaks_file.kept(path)
        if found is None and (server := chosen()):
            job = write_job({"path": path})
            process = subprocess.Popen(
                [sys.executable, *arguments("peaks", job, server)],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            while process.poll() is None:
                with self._condition:
                    if self._condition.wait_for(lambda: self._closing, 0.2):
                        break
            process.stdin.close()  # arrête aussi la tâche là-bas
            try:
                process.wait(4)
            except subprocess.TimeoutExpired:
                process.kill()
            Path(job).unlink(missing_ok=True)
            found = peaks_file.kept(path)
        if found is None:
            found = read_peaks(path, lambda: self._closing)
            if not self._closing:
                peaks_file.keep(peaks_file.place(path), found)
        return found

    def _listen(self, sounds: list[str], read) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closing or sounds)
                if self._closing:
                    return
                path = sounds.pop(0)
            try:
                peaks = read(path)
            except _FAILURES:
                continue
            with self._condition:
                self._peaks[path] = peaks
            self.ready.emit()
