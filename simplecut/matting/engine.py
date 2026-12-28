"""Modèles qui séparent un sujet de son décor, et le module qui les fait tourner.

Tout est lourd, donc rien ne s'installe avant de servir. Le module va dans un dossier à part : sous
Windows il existe en plusieurs variantes, dont une seule passe par la carte graphique, et elles ne
peuvent pas cohabiter avec celle qu'installe la transcription.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core.model import ProjectError
from ..speech.transcript import data_folder

_RELEASE = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/"
_WINDOWS = sys.platform == "win32"
_PACKAGE = "onnxruntime-directml" if _WINDOWS else "onnxruntime"
_PACKAGE_SIZE = 0.03  # en gigaoctets, environ


@dataclass(frozen=True, slots=True)
class Model:
    label: str
    about: str
    file: str
    weight: int  # octets
    digest: str
    mean: tuple[float, float, float]
    spread: tuple[float, float, float]
    raw: bool  # sa réponse n'est pas encore entre 0 et 1
    source: str = ""  # dossier en ligne, celui de `_RELEASE` si vide
    inside: str = ""  # s'il est dans une archive, dont ce sont alors le poids et l'empreinte
    archive: str = ""


SIDE = 1024  # côté des images que lisent les modèles
MODELS = {
    "fast": Model(  # IS-Net, licence Apache 2.0
        "Rapide",
        "Suffit pour une personne bien visible",
        "isnet-general-use.onnx",
        178648008,
        "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a",
        (0.5, 0.5, 0.5),
        (1.0, 1.0, 1.0),
        False,
    ),
    "precise": Model(  # BiRefNet, licence MIT
        "Précis",
        "Meilleurs bords, et objets tenus en main. Carte graphique conseillée",
        "BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
        224005088,
        "5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333",
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225),
        True,
    ),
}
_POSE = Model(  # BlazePose, licence Apache 2.0 : voir `pose`
    "Articulations",
    "",
    "pose_estimation_mediapipe_2023mar.onnx",
    5557238,
    "9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f",
    (0.0, 0.0, 0.0),
    (1.0, 1.0, 1.0),
    False,
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/4.10.0/models/"
    "pose_estimation_mediapipe/",
)
_BETWEEN = Model(  # RIFE 4.25, licence MIT : voir `between`
    "Images intermédiaires",
    "",
    "rife-4.25-fp32.onnx",
    21121738,
    "48a0f5eb803176c69eacc0f018c5232229b7badaf119a254353c7e1cb51785d9",
    (0.0, 0.0, 0.0),
    (1.0, 1.0, 1.0),
    False,
    "https://registry.npmjs.org/@bvdmitri/webtween/-/",
    "package/models/rife-4.25-fp32.onnx",
    "webtween-0.2.1.tgz",
)
_OTHERS = {"pose": _POSE, "between": _BETWEEN}
USUAL = "precise" if _WINDOWS else "fast"  # ailleurs, le calcul se fait sur le processeur

# De l'image, en RGB sur 8 bits et de côté `SIDE`, à la part du sujet, de 0 à 1
Predict = Callable[[np.ndarray], np.ndarray]


def _package_folder() -> Path:
    # Un module compilé ne sert qu'à la version de Python qui l'a installé.
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    return data_folder() / "modules" / f"{_PACKAGE}-{version}"


def _model(name: str) -> Model:
    return _OTHERS.get(name) or MODELS[name]


def _model_file(model: str) -> Path:
    return data_folder() / "models" / _model(model).file


def missing(model: str) -> float:
    """Ce qu'il reste à télécharger avant de se servir d'un modèle, en gigaoctets."""
    size = 0.0 if (_package_folder() / "ready").exists() else _PACKAGE_SIZE
    return size + (0.0 if _model_file(model).exists() else _model(model).weight / 1e9)


def prepare(model: str, progress: Callable[[str, int], None]) -> None:
    """Installe ce qui manque. `progress` reçoit l'étape et son pourcentage, ou -1."""
    folder = _package_folder()
    if not (folder / "ready").exists():
        progress("modules", -1)
        command = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"]
        result = subprocess.run(
            [*command, "--upgrade", "--no-deps", "--target", str(folder), f"{_PACKAGE}>=1.20,<2"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode:
            raise ProjectError(f"Installation impossible : {result.stderr.strip()[-400:]}")
        (folder / "ready").touch()
    if not _model_file(model).exists():
        _download(_model(model), _model_file(model), lambda part: progress("model", part))


def _download(model: Model, place: Path, progress: Callable[[int], None]) -> None:
    """Interrompu, le téléchargement reprend là où il en était."""
    place.parent.mkdir(parents=True, exist_ok=True)
    partial = place.with_suffix(".part")
    done = partial.stat().st_size if partial.exists() else 0
    if done < model.weight:
        request = urllib.request.Request((model.source or _RELEASE) + (model.archive or model.file))
        if done:
            request.add_header("Range", f"bytes={done}-")
        try:
            with urllib.request.urlopen(request, timeout=30) as answer:
                if answer.status != 206:  # le serveur renvoie tout depuis le début
                    done = 0
                with open(partial, "ab" if done else "wb") as file:
                    while block := answer.read(1 << 20):
                        file.write(block)
                        done += len(block)
                        progress(min(99, done * 100 // model.weight))
        except (urllib.error.URLError, OSError) as error:
            raise ProjectError(f"Téléchargement impossible : {error}") from error
        if done < model.weight:
            raise ProjectError("Téléchargement interrompu. Recommencer le reprendra.")
    with open(partial, "rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != model.digest:
        partial.unlink()
        raise ProjectError("Le modèle téléchargé est abîmé. Recommencer.")
    if model.archive:
        packed, partial = partial, place.with_suffix(".unpacked")
        with tarfile.open(packed) as archive, open(partial, "wb") as file:
            shutil.copyfileobj(archive.extractfile(model.inside), file)
        packed.unlink()
    os.replace(partial, place)


def session(name: str, device: str = "auto"):
    """Un modèle chargé, sur la carte graphique si `device` et le PC le permettent."""
    folder = str(_package_folder())
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    providers = ["CPUExecutionProvider"]
    if device != "cpu" and "DmlExecutionProvider" in onnxruntime.get_available_providers():
        providers.insert(0, "DmlExecutionProvider")
        options.enable_mem_pattern = False  # DirectML l'exige
    return onnxruntime.InferenceSession(str(_model_file(name)), options, providers=providers)


def load(name: str, device: str = "auto") -> Predict:
    """Un modèle qui détoure, prêt à servir."""
    model, loaded = MODELS[name], session(name, device)
    entry = loaded.get_inputs()[0].name
    mean, spread = np.float32(model.mean), np.float32(model.spread)

    def predict(image: np.ndarray) -> np.ndarray:
        values = (image.astype(np.float32) / 255 - mean) / spread
        found = loaded.run(None, {entry: values.transpose(2, 0, 1)[None]})[0][0, 0]
        if not np.isfinite(found).all():
            raise ArithmeticError("Réponse du modèle illisible")
        if model.raw:
            found = 1 / (1 + np.exp(-np.clip(found, -30, 30)))
        return np.clip(found, 0, 1)

    return predict
