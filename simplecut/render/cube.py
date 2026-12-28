"""Lecture des tables de couleurs au format .cube, celui de Resolve, Premiere et Photoshop."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..core.model import ProjectError

_MOST_BYTES = 200 << 20
_LARGEST = {1: 65536, 3: 256}  # tailles prévues par le format


@dataclass(frozen=True, eq=False)
class Cube:
    """Une courbe par couleur, un cube de couleurs, ou l'une puis l'autre."""

    curve: np.ndarray | None  # (entrée, 3)
    curve_range: tuple[tuple[float, ...], tuple[float, ...]]
    table: np.ndarray | None  # (bleu, vert, rouge, 3)
    table_range: tuple[tuple[float, ...], tuple[float, ...]]


def load_cube(path: str) -> Cube:
    """Le contenu d'un fichier .cube. Un fichier déjà lu, et inchangé, n'est pas relu."""
    try:
        state = os.stat(path)
        if state.st_size > _MOST_BYTES:
            raise ProjectError(f"LUT trop lourde : {path}")
        return _load(path, state.st_mtime_ns, state.st_size)
    except OSError as error:
        raise ProjectError(f"LUT introuvable : {path}") from error


@lru_cache(maxsize=8)
def _load(path: str, _time: int, _size: int) -> Cube:
    with open(path, encoding="utf-8-sig", errors="replace") as file:
        text = file.read()
    try:
        return _parse(text)
    except (ValueError, IndexError) as error:
        raise ProjectError(f"LUT illisible : {path}") from error


def _parse(text: str) -> Cube:
    sizes = {1: 0, 3: 0}
    low, high = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    ranges = {}
    start = 0
    while start < len(text):
        end = text.find("\n", start)
        end = len(text) if end < 0 else end
        line = text[start:end].split("#")[0].split()
        if line and not line[0][0].isalpha():
            break  # les valeurs commencent, et vont jusqu'à la fin
        start = end + 1
        match line:
            case ["LUT_1D_SIZE" | "LUT_3D_SIZE" as name, size]:
                kind = int(name[4])
                sizes[kind] = int(size)
                if not 2 <= sizes[kind] <= _LARGEST[kind]:
                    raise ValueError(name)
            case ["DOMAIN_MIN", *values]:
                low = _color(values)
            case ["DOMAIN_MAX", *values]:
                high = _color(values)
            case ["LUT_1D_INPUT_RANGE" | "LUT_3D_INPUT_RANGE" as name, first, last]:
                ranges[int(name[4])] = (float(first),) * 3, (float(last),) * 3
    lines = text[start:]
    if "#" in lines:
        lines = "\n".join(line.split("#")[0] for line in lines.splitlines())
    values = np.array(lines.split(), np.float32).reshape(-1, 3)
    ranges = {kind: ranges.get(kind, (low, high)) for kind in (1, 3)}
    if any(a >= b for pair in ranges.values() for a, b in zip(*pair, strict=True)):
        raise ValueError("domaine vide")
    across, side = sizes[1], sizes[3]
    if not across + side or len(values) != across + side**3 or not np.isfinite(values).all():
        raise ValueError("nombre de valeurs")
    return Cube(
        values[:across] if across else None,
        ranges[1],
        values[across:].reshape(side, side, side, 3) if side else None,
        ranges[3],
    )


def _color(values: list[str]) -> tuple[float, ...]:
    red, green, blue = map(float, values)
    return red, green, blue
