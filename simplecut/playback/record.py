"""Enregistrement d'un micro dans un fichier, daté pour tomber juste sur le montage."""

from __future__ import annotations

import queue
import threading
import time
import wave
from pathlib import Path

import numpy as np

from ..core.model import ProjectError
from ..media.source import SAMPLE_RATE
from . import devices
from .devices import Device

_BLOCK = 1024


def microphones() -> list[Device]:
    """Micros branchés, celui du système en premier."""
    return devices.inputs()


class Recorder:
    """Écoute un micro, et l'enregistre à la demande. Le fichier s'écrit au fur et à mesure : une
    panne ne fait pas perdre ce qui est déjà dit."""

    def __init__(self, microphone: Device):
        self.level = 0.0  # crête depuis la dernière lecture de `take_level`
        self.began: float | None = None  # instant du premier échantillon enregistré
        self.count = 0  # échantillons enregistrés
        self.rate = SAMPLE_RATE
        self.failed = ""
        self._channels = min(2, microphone.channels)
        self._heard_at = time.perf_counter()
        self._writing = False
        self._blocks: queue.SimpleQueue[np.ndarray | None] = queue.SimpleQueue()
        self._thread: threading.Thread | None = None
        with devices.opening():
            self._stream = self._open(microphone)
            devices.hold(self)

    def _open(self, microphone: Device):
        import sounddevice

        problem = None
        for rate in dict.fromkeys((SAMPLE_RATE, microphone.rate)):
            try:
                stream = sounddevice.InputStream(
                    samplerate=rate,
                    device=microphone.number,
                    channels=self._channels,
                    dtype="int16",
                    blocksize=_BLOCK,
                    callback=self._callback,
                )
                self.rate = rate
                stream.start()
                self._heard_at = time.perf_counter()
                return stream
            except Exception as error:  # cadence refusée, micro pris ou interdit
                problem = error
        raise ProjectError(
            "Le micro ne répond pas. Vérifier qu'il est branché, et que le système autorise les "
            "applications à s'en servir."
        ) from problem

    def _callback(self, data: np.ndarray, count: int, timing, _status) -> None:
        now = self._heard_at = time.perf_counter()
        self.level = max(self.level, float(np.abs(data.astype(np.int32)).max()) / 32768)
        if not self._writing:
            return
        if self.began is None:
            late = timing.currentTime - timing.inputBufferAdcTime
            # Certains pilotes ne donnent pas l'heure : le bloc vient alors tout juste de finir.
            self.began = now - (late if 0 < late < 1 else count / self.rate)
        self.count += count
        self._blocks.put(data.copy())

    def take_level(self) -> float:
        level, self.level = self.level, 0.0
        return level

    @property
    def lost(self) -> bool:
        """Vrai si le micro ne donne plus rien : débranché, sans doute."""
        return bool(self.failed) or time.perf_counter() - self._heard_at > 2

    def start(self, path: Path) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            file = wave.open(str(path), "wb")  # noqa: SIM115
        except OSError as error:
            raise ProjectError(f"Impossible d'écrire dans {path.parent}") from error
        file.setnchannels(self._channels)
        file.setsampwidth(2)
        file.setframerate(self.rate)
        self.began, self.count = None, 0
        self._thread = threading.Thread(target=self._write, args=(file,), daemon=True)
        self._thread.start()
        self._writing = True

    def _write(self, file) -> None:
        try:
            with file:
                while (block := self._blocks.get()) is not None:
                    file.writeframes(block.astype("<i2").tobytes())
        except OSError:
            self.failed = "Le disque est plein ou ne répond plus"

    def stop(self) -> float:
        """Finit le fichier. Renvoie sa durée en secondes."""
        self._writing = False
        if self._thread:
            self._blocks.put(None)
            self._thread.join(5)
            self._thread = None
        return self.count / self.rate

    def close(self) -> None:
        self.stop()
        try:
            self._stream.abort()
            self._stream.close()
        except Exception:  # le micro a pu disparaître entre-temps
            pass
        devices.let_go(self)
