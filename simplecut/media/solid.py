"""Un volume à dessiner : objet 3D importé ou titre en relief.

Mêmes axes que `render.space` : x vers la droite, y vers le bas, z vers le fond. L'origine est le
centre du clip.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Une ligne par sommet : place, normale, place dans la texture, couleur.
PLACE, NORMAL, UV, TINT = slice(0, 3), slice(3, 6), slice(6, 8), slice(8, 12)
WIDTH = 12


@dataclass(frozen=True, slots=True, eq=False)
class Skin:
    """Une texture : RGBA sur 8 bits, la ligne 0 en haut."""

    pixels: np.ndarray
    sharp: bool = False  # pixels nets, comme ceux d'un jeu en blocs
    repeats: tuple[bool, bool] = (True, True)
    mirrors: tuple[bool, bool] = (False, False)  # à l'envers une fois sur deux


@dataclass(frozen=True, slots=True, eq=False)
class Material:
    color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)  # linéaire
    metal: float = 0.0
    rough: float = 1.0
    gloss: float = 1.0  # force des reflets de ce qui n'est pas du métal
    glow: tuple[float, float, float] = (0.0, 0.0, 0.0)  # lumière émise
    skin: Skin | None = None
    metal_skin: Skin | None = None  # vert : rugosité, bleu : métal
    bumps: Skin | None = None  # normales
    glow_skin: Skin | None = None
    shade_skin: Skin | None = None  # rouge : part de lumière ambiante
    see_through: bool = False
    cutoff: float = 0.0  # en dessous de cette opacité, il n'y a rien
    unlit: bool = False
    two_sided: bool = True


@dataclass(frozen=True, slots=True, eq=False)
class Mesh:
    vertices: np.ndarray  # n × WIDTH, en float32
    triangles: np.ndarray  # m × 3, en uint32
    material: Material


@dataclass(frozen=True, slots=True, eq=False)
class Volume:
    """Se met en place comme une `Picture` de cette taille, dans l'unité de ses sommets."""

    meshes: tuple[Mesh, ...]
    size: tuple[float, float]
    natural: float = 0.0
    reach: tuple[float, float, float] = (0.0, 0.0, 0.0)  # demi-taille réelle, profondeur comprise
    rotation = 0
    pixel_aspect = 1.0
    mask = None


def vertices(place, normal, uv=None, tint=None) -> np.ndarray:
    data = np.zeros((len(place), WIDTH), np.float32)
    data[:, PLACE], data[:, NORMAL], data[:, TINT] = place, normal, 1.0
    if uv is not None:
        data[:, UV] = uv
    if tint is not None:
        data[:, TINT] = tint
    return data


def sketch(volume: Volume, height: int, background: float = 0.16) -> np.ndarray:
    """Petite image d'un objet vu de trois quarts, en 16:9, en RGB sur 8 bits.

    Sert aux vignettes, qui se font sans carte graphique : l'objet est semé de points, du plus loin
    au plus près."""
    random = np.random.default_rng(0)
    width = height * 16 // 9
    image = np.full((height * width, 3), background)
    corners = [m.vertices[m.triangles] for m in volume.meshes]
    if not corners:
        return _bytes(image, height)
    areas = [
        np.linalg.norm(np.cross(c[:, 1, :3] - c[:, 0, :3], c[:, 2, :3] - c[:, 0, :3]), axis=1)
        for c in corners
    ]
    total = sum(a.sum() for a in areas) or 1.0
    spots, colors = [], []
    for mesh, c, area in zip(volume.meshes, corners, areas, strict=True):
        count = int(np.ceil(12 * height * height * area.sum() / total))
        if not count or not area.sum():
            continue
        chosen = c[random.choice(len(c), count, p=area / area.sum())]
        a, b = random.random((2, count, 1))
        over = a + b > 1
        a, b = np.where(over, 1 - a, a), np.where(over, 1 - b, b)
        point = chosen[:, 0] * (1 - a - b) + chosen[:, 1] * a + chosen[:, 2] * b
        color, kept = _colors(mesh.material, point)
        spots.append(point[kept, :6])
        colors.append(color[kept])
    points, color = np.concatenate(spots), np.concatenate(colors)
    turn = _aside()
    place, normal = points[:, :3] @ turn.T, points[:, 3:6] @ turn.T
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
    normal *= np.where(normal[:, 2:] > 0, -1, 1)  # la face vue est toujours éclairée
    light = np.array([-0.4, -0.6, -0.7])
    color = color * (0.35 + 0.75 * np.maximum(normal @ light, 0))[:, None]
    low, high = place.min(axis=0), place.max(axis=0)
    frame = np.array([width, height])
    scale = 0.86 * (frame / np.maximum((high - low)[:2], 1e-9)).min()
    at = (place - (low + high) / 2)[:, :2] * scale + frame / 2
    at = at.astype(int).clip(0, frame - 1)
    order = np.argsort(-place[:, 2], kind="stable")
    where = (at[:, 1] * width + at[:, 0])[order]
    # Le dernier écrit gagne, et c'est le plus proche.
    last = len(where) - 1 - np.unique(where[::-1], return_index=True)[1]
    image[where[last]] = color[order[last]] ** (1 / 2.4)
    return _bytes(image, height)


def _colors(material: Material, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    color = points[:, TINT] * np.array(material.color)
    if material.skin:
        pixels = material.skin.pixels
        size = np.array(pixels.shape[1::-1])
        at = np.floor((points[:, UV] % 1.0) * size).astype(int).clip(0, size - 1)
        seen = pixels[at[:, 1], at[:, 0]] / 255
        color = color * np.concatenate([seen[:, :3] ** 2.4, seen[:, 3:]], axis=1)
    return color[:, :3].clip(0, 1), color[:, 3] > max(material.cutoff, 0.3)


def _aside() -> np.ndarray:
    a, b = np.radians(-30), np.radians(18)
    pivot = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    tip = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return tip @ pivot


def _bytes(image: np.ndarray, height: int) -> np.ndarray:
    return (image.clip(0, 1) * 255 + 0.5).astype(np.uint8).reshape(height, -1, 3)
