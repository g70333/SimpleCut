"""Transcription d'un média, en local, avec faster-whisper.

Ce module et son modèle sont lourds : ils ne s'installent que si l'on s'en sert. La
transcription est gardée sur le disque, car elle ne dépend que du fichier et du modèle.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import av
import numpy as np

from ..core.model import ProjectError
from ..media.source import SAMPLE_RATE, AudioReader

_RATE = 16000  # échantillons par seconde attendus par le modèle
_FORMAT = 1


@dataclass(frozen=True, slots=True)
class Model:
    label: str
    repository: str
    size: float  # en gigaoctets, environ


MODELS = {
    "small": Model("Rapide", "Systran/faster-whisper-small", 0.5),
    "turbo": Model("Équilibré", "mobiuslabsgmbh/faster-whisper-large-v3-turbo", 1.6),
    "large-v3": Model("Précis", "Systran/faster-whisper-large-v3", 3.1),
}
LANGUAGES = {
    "": "Détection automatique",
    "fr": "Français",
    "en": "Anglais",
    "es": "Espagnol",
    "de": "Allemand",
    "it": "Italien",
    "pt": "Portugais",
    "nl": "Néerlandais",
    "pl": "Polonais",
    "ru": "Russe",
    "uk": "Ukrainien",
    "tr": "Turc",
    "ar": "Arabe",
    "ja": "Japonais",
    "ko": "Coréen",
    "zh": "Chinois",
}


@dataclass(frozen=True, slots=True)
class Word:
    start: float  # secondes, dans le média
    end: float
    text: str


@dataclass(frozen=True, slots=True)
class Transcript:
    language: str
    words: tuple[Word, ...]


def data_folder() -> Path:
    """Dossier des modèles et des transcriptions."""
    if chosen := os.environ.get("SIMPLECUT_DATA"):
        return Path(chosen)
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "SimpleCut"
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "SimpleCut"


# --- Installation


def installed() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


def model_folder(model: str) -> Path:
    return data_folder() / "models" / model


def downloaded(model: str) -> bool:
    return (model_folder(model) / "ready").exists()


def packages(nvidia: bool) -> list[str]:
    """Modules à installer. Ceux de NVIDIA font tourner le modèle sur la carte graphique."""
    names = ["faster-whisper>=1.1,<2"]
    if nvidia and sys.platform == "win32":
        names += ["nvidia-cublas-cu12", "nvidia-cudnn-cu12>=9,<10"]
    return names


def has_nvidia() -> bool:
    if sys.platform != "win32":
        return os.path.exists("/proc/driver/nvidia/version")
    system = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    return (system / "nvcuda.dll").exists()


def download(model: str, progress: Callable[[int, int], None]) -> None:
    """Télécharge un modèle. Interrompu, il reprend là où il en était."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from huggingface_hub import snapshot_download

    folder, options = model_folder(model), {}
    folder.mkdir(parents=True, exist_ok=True)
    options["allow_patterns"] = ["*.json", "model.bin", "vocabulary.*"]
    options["local_dir"] = str(folder)
    name = MODELS[model].repository
    total = round(MODELS[model].size * 1e9)
    over = threading.Event()

    def watch() -> None:
        while not over.wait(0.5):
            progress(min(_weight(folder), total - 1), total)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        snapshot_download(name, **options)
    finally:
        over.set()
        watcher.join()
    (folder / "ready").touch()
    progress(total, total)


def _weight(folder: Path) -> int:
    total = 0
    for path in folder.rglob("*"):
        try:
            total += path.stat().st_size if path.is_file() else 0
        except OSError:
            pass  # fichier provisoire renommé entre-temps
    return total


# --- Transcriptions gardées


def place(path: str, model: str, language: str) -> Path:
    state = os.stat(path)
    parts = [os.path.abspath(path), state.st_size, state.st_mtime_ns, model, language, _FORMAT]
    name = hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:32]
    return data_folder() / "transcripts" / f"{name}.json"


def recall(path: str, model: str, language: str = "") -> Transcript | None:
    """Transcription déjà faite de ce fichier, s'il n'a pas changé depuis."""
    try:
        data = json.loads(place(path, model, language).read_text(encoding="utf-8"))
        words = tuple(Word(float(a), float(b), str(text)) for a, b, text in data["words"])
        return Transcript(str(data["language"]), words)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _keep(path: str, model: str, language: str, transcript: Transcript) -> None:
    target = place(path, model, language)
    target.parent.mkdir(parents=True, exist_ok=True)
    words = [list(asdict(word).values()) for word in transcript.words]
    partial = target.with_suffix(f".{os.getpid()}")
    text = json.dumps({"language": transcript.language, "words": words}, ensure_ascii=False)
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, target)


# --- Calcul


def transcribe(
    path: str,
    model: str = "turbo",
    language: str = "",
    progress: Callable[[int, int], None] = lambda done, total: None,
    device: str = "auto",
) -> Transcript:
    if model not in MODELS:
        raise ProjectError(f"Modèle inconnu : {model}. Choix : {', '.join(MODELS)}")
    if language not in LANGUAGES:
        raise ProjectError(f"Langue inconnue : {language}")
    if known := recall(path, model, language):
        return known
    if not installed() or not downloaded(model):
        raise ProjectError("Transcription pas encore installée : ouvrir la fenêtre Sous-titres")
    sound = listen(path)
    engine = _load(model, device)
    # Le filtre retire les passages sans parole, où le modèle inventerait du texte.
    segments, info = engine.transcribe(
        sound, language=language or None, word_timestamps=True, vad_filter=True
    )
    words, total = [], max(1, round(len(sound) / _RATE * 100))
    for segment in segments:
        for word in segment.words or ():
            if text := word.word.strip():
                words.append(Word(round(float(word.start), 3), round(float(word.end), 3), text))
        progress(min(total, round(segment.end * 100)), total)
    transcript = Transcript(info.language, tuple(words))
    _keep(path, model, language, transcript)
    return transcript


def listen(path: str) -> np.ndarray:
    """Son du fichier, en mono. Lu comme pendant le montage, donc avec les mêmes instants."""
    reader = AudioReader(path)
    resampler = av.AudioResampler(format="flt", layout="mono", rate=_RATE)
    parts, position = [], 0
    try:
        while True:
            block = reader.read(position, SAMPLE_RATE)
            mono = block.mean(axis=1, dtype=np.float32).reshape(1, -1)
            frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(mono), "flt", "mono")
            frame.sample_rate, frame.pts = SAMPLE_RATE, position
            parts += [f.to_ndarray().reshape(-1) for f in resampler.resample(frame)]
            position += SAMPLE_RATE
            if reader.finished:
                break
    finally:
        reader.close()
    parts += [f.to_ndarray().reshape(-1) for f in resampler.resample(None)]
    return np.concatenate(parts) if parts else np.zeros(0, np.float32)


def _load(model: str, device: str):
    if device != "cpu":
        _show_libraries()
    from ctranslate2 import get_cuda_device_count
    from faster_whisper import WhisperModel

    folder = str(model_folder(model))
    if device != "cpu" and get_cuda_device_count():
        return WhisperModel(folder, device="cuda", compute_type="int8_float16")
    return WhisperModel(folder, device="cpu", compute_type="int8")


def _show_libraries() -> None:
    """Windows ne cherche pas les bibliothèques NVIDIA là où pip les range."""
    if sys.platform != "win32":
        return
    found = importlib.util.find_spec("nvidia")
    for root in found.submodule_search_locations or () if found else ():
        for folder in map(str, Path(root).glob("*/bin")):
            os.add_dll_directory(folder)
            os.environ["PATH"] = folder + os.pathsep + os.environ["PATH"]


# --- Processus séparé


def run_task(path: str) -> int:
    """Utilisé par l'application : installe puis transcrit, avec un message JSON par ligne."""
    import subprocess

    channel = sys.stdout
    sys.stdout = sys.stderr  # rien d'autre que nos messages ne doit passer par là

    def send(**message) -> None:
        channel.write(json.dumps(message) + "\n")
        channel.flush()

    task = json.loads(Path(path).read_text(encoding="utf-8"))
    model = task["model"]
    last = None

    def follow(step: str, index: int = 0):
        def progress(done: int, total: int) -> None:
            nonlocal last
            now = step, index, done * 100 // max(1, total)
            if now != last:
                last = now
                send(step=step, index=index, percent=now[2])

        return progress

    try:
        if not installed():
            send(step="modules", index=0, percent=-1)
            command = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"]
            result = subprocess.run(
                [*command, *packages(has_nvidia())],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if result.returncode:
                raise ProjectError(f"Installation impossible : {result.stderr.strip()[-400:]}")
            importlib.invalidate_caches()
        if not downloaded(model):
            download(model, follow("model"))
        for index, media in enumerate(task["files"]):
            send(step="speech", index=index, percent=0)
            progress = follow("speech", index)
            transcribe(media, model, task["language"], progress, task["device"])
        send(done=True)
    except Exception as error:  # tout doit remonter à l'interface
        send(error=str(error) or type(error).__name__)
        return 1
    return 0
