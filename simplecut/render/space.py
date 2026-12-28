"""Place d'un clip dans l'espace, vue par la caméra.

L'unité est la hauteur du cadre. Le plan de profondeur 0 remplit exactement le cadre : un clip qui
n'est ni tourné ni éloigné est donc au même endroit qu'à plat.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.model import Look

LENS = Look().lens
NEAR = 1e-3  # profondeur, en part de la distance de la caméra, où un point n'est plus visible
_CLOSE, _FAR = 0.01, 1000.0  # de même, pour les volumes


def turned(look: Look) -> np.ndarray:
    """Bascule puis pivot : 3 × 3. Positifs, ils éloignent le haut puis le côté droit."""
    x, y = math.radians(look.turn_x), math.radians(look.turn_y)
    tip = np.array([[1, 0, 0], [0, math.cos(x), math.sin(x)], [0, -math.sin(x), math.cos(x)]])
    pivot = np.array([[math.cos(y), 0, -math.sin(y)], [0, 1, 0], [math.sin(y), 0, math.cos(y)]])
    return pivot @ tip


def spun(degrees: float) -> np.ndarray:
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def distance(lens: float) -> float:
    """De la caméra au plan de profondeur 0, pour un angle de vue vertical en degrés."""
    return 0.5 / math.tan(math.radians(lens) / 2)


def plane(look: Look, size: tuple[float, float], camera: Look | None = None) -> np.ndarray:
    """Des pixels autour du centre du clip, avant toute rotation, aux pixels du cadre : une matrice
    3 × 3, en coordonnées homogènes, dont la troisième est la profondeur, 1 au plan du cadre."""
    width, height = size
    rows, lens = solid(look, size), LENS
    if camera is not None and look.space:
        back = (turned(camera) @ spun(camera.rotation)).T
        rows[:, 2] -= where(camera, size)
        rows, lens = back @ rows, camera.lens
    rows[2] /= height * distance(lens)
    rows[2, 2] += 1
    rows[0] += width / 2 * rows[2]
    rows[1] += height / 2 * rows[2]
    return rows


def view(size: tuple[float, float], camera: Look | None = None) -> np.ndarray:
    """De l'espace à l'image, profondeur comprise, pour dessiner un volume : 4 × 4. La même
    perspective que `plane`."""
    back, lens, at = np.eye(3), LENS, np.zeros(3)
    if camera is not None:
        back = (turned(camera) @ spun(camera.rotation)).T
        lens, at = camera.lens, where(camera, size)
    rows = np.column_stack([back, -back @ at])
    away = rows[2] / (size[1] * distance(lens)) + [0, 0, 0, 1]
    depth = (_FAR + _CLOSE) / (_FAR - _CLOSE) * away
    depth[3] -= 2 * _FAR * _CLOSE / (_FAR - _CLOSE)
    return np.array([rows[0] * 2 / size[0], rows[1] * 2 / size[1], depth, away])


def where(look: Look, size: tuple[float, float]) -> np.ndarray:
    """Place d'un clip, en pixels à partir du centre du cadre."""
    return np.array([size[0] * look.x, size[1] * look.y, size[1] * look.z])


def solid(look: Look, size: tuple[float, float]) -> np.ndarray:
    """Des pixels du clip à l'espace, en pixels à partir du centre du cadre."""
    turn = turned(look) @ spun(look.rotation)
    return np.column_stack([turn[:, 0], turn[:, 1], where(look, size)])


def eye(size: tuple[float, float], camera: Look | None) -> np.ndarray:
    """Place de l'œil, dans le même espace."""
    back = np.array([0, 0, -size[1] * distance(camera.lens if camera else LENS)])
    if camera is None:
        return back
    return where(camera, size) + turned(camera) @ spun(camera.rotation) @ back


def from_eye(look: Look, size: tuple[float, float], camera: Look | None) -> np.ndarray:
    """Comme `solid`, dans le repère de la caméra : l'œil à l'origine, le fond vers les z."""
    rows, lens = solid(look, size), LENS
    if camera is not None and look.space:
        rows[:, 2] -= where(camera, size)
        rows, lens = (turned(camera) @ spun(camera.rotation)).T @ rows, camera.lens
    rows[2, 2] += size[1] * distance(lens)
    return rows
