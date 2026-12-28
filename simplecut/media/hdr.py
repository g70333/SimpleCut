"""Conversion des vidéos HDR vers les couleurs d'un écran ordinaire (BT.709).

Jusqu'à 95 nits environ, la lumière est gardée telle quelle : les visages et les décors ne changent
pas. Au-dessus, la courbe de la recommandation BT.2390 ramène les reflets sous le blanc de l'écran.
Le blanc est à 203 nits, comme le demande la recommandation BT.2408.

Le même calcul existe pour la carte graphique, dans `render/common.py` : un test les compare.
"""

from __future__ import annotations

import numpy as np

TRANSFERS = {16: "pq", 18: "hlg"}
PEAK, WHITE = 1000.0, 203.0  # nits : ce qu'on garde de plus lumineux, et le blanc de l'écran
_M1, _M2 = 1305 / 8192, 2523 / 32
_C1, _C2, _C3 = 107 / 128, 2413 / 128, 2392 / 128
_LUMA_2020 = np.float32([0.2627, 0.6780, 0.0593])
_TO_709 = np.float32(
    [[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]]
)


def _pq(nits):
    power = (np.maximum(nits, 0) / 10000) ** _M1
    return ((_C1 + _C2 * power) / (1 + _C3 * power)) ** _M2


def _nits(code):
    power = np.maximum(code, 0) ** (1 / _M2)
    return 10000 * (np.maximum(power - _C1, 0) / (_C2 - _C3 * power)) ** (1 / _M1)


def _light(rgb: np.ndarray, transfer: str) -> np.ndarray:
    """Lumière émise par un écran HDR, en nits."""
    if transfer == "pq":
        return _nits(rgb)
    scene = np.where(
        rgb <= 0.5, rgb**2 / 3, (np.exp((rgb - 0.55991073) / 0.17883277) + 0.28466892) / 12
    )
    luma = np.maximum(scene @ _LUMA_2020, 1e-6)[..., None]
    return PEAK * luma**0.2 * scene


def _rolled(nits: np.ndarray) -> np.ndarray:
    """Courbe BT.2390, de 1000 nits au blanc de l'écran."""
    top = _pq(PEAK)
    white = _pq(WHITE) / top
    knee = 1.5 * white - 0.5
    code = np.minimum(_pq(nits) / top, 1)
    t = np.maximum(code - knee, 0) / (1 - knee)
    curve = (
        (2 * t**3 - 3 * t**2 + 1) * knee
        + (t**3 - 2 * t**2 + t) * (1 - knee)
        + (3 * t**2 - 2 * t**3) * white
    )
    return _nits(np.where(code < knee, code, curve) * top)


def to_sdr(rgb: np.ndarray, transfer: str) -> np.ndarray:
    """Couleurs codées de 0 à 1, en BT.2020, vers des couleurs codées de 0 à 1 en BT.709."""
    light = _light(np.clip(rgb, 0, 1).astype(np.float32), transfer) @ _TO_709.T
    # Le même facteur pour les trois canaux : la teinte ne change pas.
    brightest = np.maximum(light.max(axis=-1, keepdims=True), 1e-4)
    light = light * _rolled(brightest) / brightest / WHITE
    return np.clip(light, 0, 1) ** (1 / 2.4)
