"""Trouve les articulations d'un personnage dans une image, pour y poser une marionnette.

Le modèle, BlazePose de MediaPipe (licence Apache 2.0), lit un carré de 256 pixels autour d'un corps
et donne 33 points. Le personnage est déjà détouré : on sait donc où il est.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from contextlib import redirect_stdout

import numpy as np
from PIL import Image

from ..core.model import ProjectError
from . import engine

_SIDE = 256
_SEEN = 0.5  # en dessous, un point est sans doute hors de l'image
_ZOOMS = (1.25, 1.45)  # marge autour du corps ; la moyenne de plusieurs lectures est plus juste
_LONGER = (1.0, 1.6, 2.4, 3.2)  # hauteur du corps entier, face à ce que montre l'image
_STEADY = [0, 11, 12, 13, 14]  # nez, épaules et coudes
# Le même point de l'autre côté du corps
_MIRROR = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, *(i + 1 if i % 2 else i - 1 for i in range(11, 33))]
_SIDES = ("gauche", "gauche"), ("droit", "droite")  # au masculin et au féminin

Read = Callable[[np.ndarray], tuple[np.ndarray, float]]  # d'une image à ses points, et sa confiance


def find(picture: np.ndarray, read: Read) -> dict[str, tuple[float, float]]:
    """Place de chaque articulation, en fraction de l'image. `picture` : RGBA sur 8 bits."""
    solid = np.argwhere(picture[..., 3] > 127)
    height, width = picture.shape[:2]
    if not len(solid):
        raise ProjectError("L'image est vide")
    (top, left), (bottom, right) = solid.min(axis=0), solid.max(axis=0) + 1
    image, tries = Image.fromarray(picture), []
    for longer in _LONGER:  # un buste est lu comme le haut d'un corps entier
        box = left, top, right, top + (bottom - top) * longer
        found, sure = _readings(image, box, read)
        if sure >= 0.5:
            # La bonne hypothèse est celle où toutes les lectures disent la même chose.
            gaps = np.linalg.norm(found[:, _STEADY, :2].std(axis=0), axis=1).mean()
            tries.append((gaps, longer, found.mean(axis=0)))
    if not tries:
        raise ProjectError("Aucun corps reconnu dans cette image")
    points = min(tries, key=lambda one: one[:2])[2]
    points[:, :2] /= width, height
    return joints(points)


def _readings(image: Image.Image, box: tuple, read: Read) -> tuple[np.ndarray, float]:
    """Plusieurs lectures de ce qu'il y a dans ce cadre, et la moins bonne confiance."""
    left, top, right, bottom = box
    center = np.array([left + right, top + bottom]) / 2
    found, least = [], 1.0
    for zoom in _ZOOMS:
        scale = max(right - left, bottom - top) * zoom / _SIDE
        corner = center - scale * _SIDE / 2
        seen = image.transform((_SIDE, _SIDE), Image.Transform.AFFINE,
                               (scale, 0, corner[0], 0, scale, corner[1]),
                               Image.Resampling.BICUBIC)  # fmt: skip
        ground = Image.new("RGB", seen.size, (128, 128, 128))
        ground.paste(seen, (0, 0), seen)
        square = np.asarray(ground)
        for mirrored in (False, True):
            spots, sure = read(square[:, ::-1] if mirrored else square)
            spots = np.array(spots[_MIRROR] if mirrored else spots, float)
            if mirrored:
                spots[:, 0] = _SIDE - spots[:, 0]
            spots[:, :2] = spots[:, :2] * scale + corner
            found.append(spots)
            least = min(least, sure)
    return np.array(found), least


def joints(points: np.ndarray) -> dict[str, tuple[float, float]]:
    """Des 33 points du modèle à ceux d'une marionnette. La gauche est celle de l'image."""
    spots, sure = points[:, :2], points[:, 2]
    # Vu de face, le côté gauche du corps est à droite de l'image.
    left, right = (12, 11) if spots[[12, 24], 0].sum() <= spots[[11, 23], 0].sum() else (11, 12)
    shoulders, hips = (spots[[i, i + 1]].mean(axis=0) for i in (11, 23))
    face = spots[[0, 7, 8]].mean(axis=0)
    found = {
        "Bassin": (hips, sure[[23, 24]].min()),
        "Torse": (shoulders + 0.3 * (hips - shoulders), 1.0),
        "Cou": (shoulders + 0.3 * (face - shoulders), 1.0),
        "Tête": (shoulders + 1.2 * (face - shoulders), 1.0),
    }
    for (name, her), start in zip(_SIDES, (left, right), strict=True):
        hand = 0.4 * spots[start + 4] + 0.6 * spots[[start + 6, start + 8]].mean(axis=0)
        foot = 0.6 * spots[start + 16] + 0.4 * spots[start + 20]
        found |= {
            f"Épaule {her}": (spots[start], sure[start]),
            f"Coude {name}": (spots[start + 2], sure[start + 2]),
            f"Main {her}": (hand, sure[start + 4]),
            f"Hanche {her}": (spots[start + 12], sure[start + 12]),
            f"Genou {name}": (spots[start + 14], sure[start + 14]),
            f"Pied {name}": (foot, sure[start + 16]),
        }
    before = {f"Main {her}": f"Coude {name}" for name, her in _SIDES}
    before |= {f"Pied {name}": f"Genou {name}" for name, _her in _SIDES}
    result = {}
    for name, (spot, seen) in found.items():
        outside = (spot < -0.02).any() or (spot > 1.02).any()
        if name != "Bassin" and (seen < _SEEN or outside or before.get(name, name) not in
                                 (name, *result)):  # fmt: skip
            continue  # hors de l'image, ou au bout d'un membre qui l'est
        result[name] = tuple(float(min(1.0, max(0.0, v))) for v in spot)
    return result


def reader() -> Read:
    session = engine.session("pose", "cpu")
    entry = session.get_inputs()[0].name

    def read(image: np.ndarray) -> tuple[np.ndarray, float]:
        values = image.astype(np.float32)[None] / 255
        spots, sure = session.run(None, {entry: values})[:2]
        spots = spots.reshape(-1, 5)[:33]
        seen = 1 / (1 + np.exp(-spots[:, 4]))  # dans l'image, même caché par un autre membre
        return np.column_stack([spots[:, :2], seen]), float(sure.ravel()[0])

    return read


def run_task(path: str) -> int:
    """Utilisé par l'application : installe puis cherche, avec un message JSON par ligne."""
    channel = sys.stdout

    def send(**message) -> None:
        channel.write(json.dumps(message) + "\n")
        channel.flush()

    try:
        with open(path, encoding="utf-8") as file:
            task = json.load(file)
        with redirect_stdout(sys.stderr):
            engine.prepare("pose", lambda step, percent: send(step=step, percent=percent))
            send(step="start", percent=-1)
            with Image.open(task["picture"]) as picture:
                found = find(np.asarray(picture.convert("RGBA")), reader())
        send(joints=found)
    except Exception as error:  # tout doit remonter à l'interface
        send(error=str(error) or type(error).__name__)
        return 1
    return 0
