"""Son sur plusieurs enceintes : où elles sont, comment y placer un son, comment l'écouter à deux.

Les voies suivent l'ordre des fichiers WAV et de FFmpeg. Un angle se compte en degrés vers la
droite, 0 devant l'auditeur.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..core.made import RATE as SAMPLE_RATE

Get = Callable[[int, int], np.ndarray]  # premier échantillon, nombre


@dataclass(frozen=True, slots=True)
class Speaker:
    short: str
    label: str
    angle: float | None  # rien pour le caisson, dont l'oreille ne situe pas le son


_FRONT = (
    Speaker("G", "Avant gauche", -30),
    Speaker("D", "Avant droite", 30),
    Speaker("C", "Centre", 0),
    Speaker("Cs", "Caisson", None),
)
LAYOUTS: dict[int, tuple[Speaker, ...]] = {
    2: _FRONT[:2],
    6: (*_FRONT, Speaker("SG", "Surround gauche", -110), Speaker("SD", "Surround droite", 110)),
    8: (
        *_FRONT,
        Speaker("AG", "Arrière gauche", -145),
        Speaker("AD", "Arrière droite", 145),
        Speaker("CG", "Côté gauche", -90),
        Speaker("CD", "Côté droit", 90),
    ),
}
NAMES = {2: "stereo", 6: "5.1", 8: "7.1"}  # pour FFmpeg
SUB = 3  # voie du caisson
HALF = np.float32(np.sqrt(0.5))


def angles(channels: int) -> np.ndarray:
    """Direction de chaque voie. Celle du caisson n'a pas de sens."""
    return np.array([s.angle or 0.0 for s in LAYOUTS[channels]])


def full(channels: int) -> list[int]:
    """Voies qui jouent tout le son : toutes, sauf le caisson."""
    return [i for i in range(channels) if i != SUB]


@lru_cache(maxsize=4)
def sides(channels: int) -> np.ndarray:
    """-1 pour une voie de gauche, 1 à droite, 0 au milieu."""
    return np.sign(angles(channels))


# --- Placer un son


def _between(target: np.ndarray, channels: int, ring: list[int]) -> np.ndarray:
    """Force de chaque enceinte pour un son venu de `target` : les deux voisines se le partagent, à
    puissance égale. Dans l'axe d'une enceinte, elle est seule à jouer."""
    where = angles(channels)
    ring = sorted(ring, key=lambda i: where[i])
    line = where[ring]
    turned = (target - line[0]) % 360 + line[0]
    place = np.searchsorted(line, turned, "right") - 1
    after = (place + 1) % len(ring)
    width = np.radians((line[after] - line[place]) % 360)
    inside = np.radians(turned - line[place])
    pair = np.stack([np.sin(width - inside), np.sin(inside)], axis=1)
    pair /= np.sqrt((pair**2).sum(axis=1, keepdims=True))
    gains = np.zeros((len(target), channels))
    rows, ring = np.arange(len(target)), np.array(ring)
    gains[rows, ring[place]] = pair[:, 0]
    gains[rows, ring[after]] = pair[:, 1]
    return gains


def toward(target, channels: int, reach=1.0, center=1.0) -> np.ndarray:
    """Force de chaque enceinte pour un son placé là : (instant, voie). Voir `model.Look`."""
    target, reach, center = np.broadcast_arrays(*map(np.atleast_1d, (target, reach, center)))
    target = target + np.where(reach < 0, 180, 0)
    ring = full(channels)
    gains = _between(target, channels, ring)
    if (center < 1).any() and len(ring) > 2:
        around = _between(target, channels, [i for i in ring if i != 2])
        gains = around + (gains - around) * center[:, None]
        gains /= np.sqrt((gains**2).sum(axis=1, keepdims=True))
    if (abs(reach) < 1).any():
        far, even = np.abs(reach)[:, None], np.zeros(channels)
        even[ring] = 1 / len(ring)
        gains = np.sqrt(far * gains**2 + (1 - far) * even)
    return gains


def neutral(look) -> bool:
    """Vrai si ces réglages laissent chaque voie dans son enceinte."""
    return look.around == 0 and look.reach == 1 and look.spread == 1 and look.center == 1


def matrix(looks: Iterable, sources: int, channels: int) -> np.ndarray:
    """Où va chaque voie du son, à chaque instant : (instant, voie d'entrée, enceinte)."""
    names = "around", "reach", "spread", "center"
    values = np.array([[getattr(look, name) for name in names] for look in looks], np.float64)
    around, reach, spread, center = values.T
    result = np.zeros((len(values), sources, channels), np.float32)
    still = (around == 0) & (reach == 1) & (spread == 1) & ((center == 1) | (sources == 2))
    ring = full(sources)
    # Deux voies réunies au même endroit s'ajoutent : on garde la force qu'elles avaient à part.
    joined = 1 / np.sqrt(1 + (len(ring) - 1) * (1 - np.minimum(1, spread)))
    for source in ring:
        apart = np.clip(angles(sources)[source] * spread, -180, 180)
        result[:, source] = toward(around + apart, channels, reach, center) * joined[:, None]
    if sources > SUB:
        result[:, SUB, SUB] = 1
    result[still] = np.eye(sources, channels, dtype=np.float32)
    return result


def spread_out(data: np.ndarray, gains: np.ndarray, weights: np.ndarray | None = None):
    """Le son sur ses enceintes. `gains` vient de `matrix`. S'il change en route, `weights` donne la
    place de chaque échantillon entre ces instants."""
    if len(gains) == 1:
        return data @ gains[0]
    output = np.zeros((len(data), gains.shape[2]), np.float32)
    spots = np.arange(len(gains))
    for source, speaker in np.argwhere(gains.any(axis=0)):
        gain = np.interp(weights, spots, gains[:, source, speaker]).astype(np.float32)
        output[:, speaker] += data[:, source] * gain
    return output


# --- Lire un fichier

# Où va chaque voie d'un fichier, selon son nom dans FFmpeg.
_PLACES = {
    "FL": (0,), "FR": (1,), "FC": (2,), "LFE": (SUB,), "LFE2": (SUB,),
    "FLC": (0, 2), "FRC": (1, 2), "TFL": (0,), "TFR": (1,), "TFC": (2,), "TC": (2,),
    "WL": (0,), "WR": (1,), "DL": (0,), "DR": (1,),
}  # fmt: skip
_BEHIND = {
    "BL": (4,), "BR": (5,), "SL": (6,), "SR": (7,), "BC": (4, 5),
    "TBL": (4,), "TBR": (5,), "TBC": (4, 5), "TSL": (6,), "TSR": (7,), "SDL": (6,), "SDR": (7,),
}  # fmt: skip


@lru_cache(maxsize=32)
def _arrangement(names: tuple[str, ...], channels: int) -> np.ndarray:
    gains = np.zeros((len(names), channels), np.float32)
    sided = {"SL", "SR"} & set(names)
    both = sided and {"BL", "BR"} & set(names)
    for row, name in enumerate(names):
        places = _PLACES.get(name) or _BEHIND.get(name) or (2,)
        if name in _BEHIND:
            if channels == 6:
                places = tuple(4 + p % 2 for p in places)
            elif not sided and name in ("BL", "BR"):  # le 5.1 n'a que des côtés
                places = (places[0] + 2,)
        force = 1 / np.sqrt(len(places))
        if channels == 6 and both and name in ("BL", "BR", "SL", "SR"):
            force = HALF
        for place in places:
            gains[row, place] = force
    return gains


def arranged(data: np.ndarray, names: tuple[str, ...], channels: int) -> np.ndarray:
    """Le son d'un fichier, chaque voie dans l'enceinte la plus proche de la sienne."""
    return data @ _arrangement(names, channels)


# --- Écouter ou exporter sur moins d'enceintes


@lru_cache(maxsize=8)
def _folding(channels: int, wanted: int) -> np.ndarray:
    gains = np.zeros((channels, wanted), np.float32)
    kept = min(wanted, 4)
    gains[range(kept), range(kept)] = 1
    if wanted == 2:
        gains[2] = HALF
    for channel in range(4, channels):
        gains[channel, channel % 2 + (4 if wanted > 2 else 0)] = HALF
    return gains


def fold(data: np.ndarray, wanted: int) -> np.ndarray:
    """Le même son pour `wanted` enceintes. Le caisson se perd en stéréo, comme partout ailleurs."""
    channels = data.shape[1]
    if channels == wanted:
        return data
    if channels < wanted:
        return np.pad(data, ((0, 0), (0, wanted - channels)))
    return data @ _folding(channels, wanted)


_WIDTH, _C = 0.0875, 343.0  # rayon d'une tête en mètres, vitesse du son
_EAR = 1024  # échantillons de ce qu'entend chaque oreille


def _lag(angle: float) -> float:
    """Retard de l'oreille gauche sur le milieu de la tête, en échantillons."""
    lean = np.arcsin(np.clip(np.sin(np.radians(angle)), -1, 1))
    return _WIDTH / _C * SAMPLE_RATE * (lean + np.sin(lean)) / 2


def _shadow(angle: float, bins: np.ndarray) -> np.ndarray:
    """Ce que chaque oreille garde des aigus : (fréquence, oreille)."""
    apart = np.array([abs((angle + side + 180) % 360 - 180) for side in (90, -90)])
    alpha = 1.05 + 0.95 * np.cos(np.radians(apart * 1.2))
    ratio = bins[:, None] / (_C / _WIDTH / (2 * np.pi)) / 2
    shadow = np.sqrt((1 + (alpha * ratio) ** 2) / (1 + ratio**2))
    behind = max(0.0, -np.cos(np.radians(angle)))
    return shadow / np.sqrt(1 + behind * (bins[:, None] / 5000) ** 2)


# Quelques échos d'une petite pièce : sans eux, le son reste dans la tête. Retard en secondes,
# direction, force.
_ECHOES = (
    (0.0043, 62, 0.20), (0.0057, -71, 0.19), (0.0079, 138, 0.15),
    (0.0094, -128, 0.14), (0.0121, 20, 0.11), (0.0142, -165, 0.09),
)  # fmt: skip


@lru_cache(maxsize=4)
def ears(channels: int) -> np.ndarray:
    """Ce qu'entendent deux oreilles de chaque enceinte : (échantillon, enceinte, oreille)."""
    bins = np.fft.rfftfreq(_EAR, 1 / SAMPLE_RATE)
    heard = np.zeros((len(bins), channels, 2), np.complex128)

    def add(channel: int, angle: float, delay: float, force: float) -> None:
        for ear, side in ((0, 1), (1, -1)):
            late = 40 + delay * SAMPLE_RATE + side * _lag(angle)
            turn = np.exp(-2j * np.pi * bins * late / SAMPLE_RATE)
            heard[:, channel, ear] += force * _shadow(angle, bins)[:, ear] * turn

    for channel in full(channels):
        angle = angles(channels)[channel]
        add(channel, angle, 0, 1)
        for delay, turned, force in _ECHOES:
            add(channel, angle + turned, delay, force)
    middle = (bins > 200) & (bins < 6000)
    level = np.sqrt((np.abs(heard[middle, 2]) ** 2).mean())
    response = np.fft.irfft(heard / level * HALF, _EAR, axis=0)
    response[40, SUB] = 0.5
    fade = np.ones(_EAR)
    fade[-128:] = np.linspace(1, 0, 128)
    return response * fade[:, None, None]


@lru_cache(maxsize=4)
def _ears_spectrum(channels: int, size: int) -> np.ndarray:
    return np.fft.rfft(ears(channels), size, axis=0).astype(np.complex64)


def headphones(get: Get, start: int, count: int) -> np.ndarray:
    """Le son des enceintes, tel qu'il arrive aux oreilles d'un auditeur assis au milieu."""
    data = get(start - _EAR, count + _EAR)
    size = 1 << int(np.ceil(np.log2(count + 2 * _EAR)))
    spectrum = np.fft.rfft(data, size, axis=0)
    heard = np.einsum("fs,fse->fe", spectrum, _ears_spectrum(data.shape[1], size))
    return np.fft.irfft(heard, size, axis=0)[_EAR : _EAR + count].astype(np.float32)
