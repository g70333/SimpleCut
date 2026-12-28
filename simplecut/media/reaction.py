"""Caler le montage sur un son : ses temps sur la timeline, et des réglages qui le suivent."""

from __future__ import annotations

import numpy as np

from ..core.model import Clip, Project, limits
from ..speech.captions import source_times
from .rhythm import RATE, Hearing

_DEPTH = 24.0  # décibels sous les passages forts où plus rien ne bouge
_CLOSE = 0.012  # écart permis en retirant des images clés, en part du mouvement


def placed(project: Project, clip: Clip, moments: np.ndarray) -> list[int]:
    """Images de la timeline où tombent ces instants du son d'un clip, vitesse comprise."""
    times = source_times(clip, project.fps)
    heard = moments[(moments >= times[0]) & (moments < times[-1])]
    frames = np.interp(heard, times, np.arange(clip.start, clip.end + 1))
    return np.unique(np.rint(frames).astype(int)).tolist()


def force(project: Project, clip: Clip, sound: Hearing, band: str, release: float) -> np.ndarray:
    """Ce que le son donne à chaque image du clip : de 0, faible, à 1, fort. Il monte d'un coup et
    retombe en `release` secondes."""
    levels = sound.levels[band]
    if not len(levels) or levels.max() <= 1e-5:
        return np.zeros(clip.length)
    edges = (source_times(clip, project.fps) * RATE + 1e-6).astype(int)
    edges = np.clip(edges, 0, len(levels) - 1)
    values = np.maximum.reduceat(levels, edges[:-1])
    heard = values[values > levels.max() * 0.01]
    if not len(heard):
        return np.zeros(clip.length)
    strong = np.percentile(heard, 95)
    decibels = 20 * np.log10(np.maximum(values, 1e-9) / strong)
    wanted = np.clip(1 + decibels / _DEPTH, 0, 1) ** 2
    keep = np.exp(-3 / max(1.0, release * float(project.fps)))  # 95 % du chemin en `release`
    result, now = np.empty(len(wanted)), 0.0
    for at, value in enumerate(wanted.tolist()):
        now = result[at] = max(value, now * keep)
    return result


def resting(clip: Clip, name: str, amount: float) -> float:
    """Valeur d'un réglage au repos. S'il suit déjà un son, c'est celle des silences : relancer ne
    part pas du mouvement précédent."""
    animation = clip.animation(name)
    if not animation:
        return clip.look.setting(name)
    values = [key.value for key in animation.keys]
    return min(values) if amount >= 0 else max(values)


def reaction(
    project: Project,
    clip: Clip,
    sound: Hearing,
    target: Clip,
    name: str,
    peak: float,
    band: str = "all",
    release: float = 0.25,
    rest: float | None = None,
) -> list:
    """Mouvement à donner à la commande `follow` : `name` va de `rest`, dans les silences, à `peak`,
    dans les passages forts du son de `clip`."""
    low, high = limits(name)
    if rest is None:
        rest = resting(target, name, peak - target.look.setting(name))
    rest, peak = (min(high, max(low, value)) for value in (rest, peak))
    felt, whole = force(project, clip, sound, band, release), np.zeros(target.length)
    first, last = max(clip.start, target.start), min(clip.end, target.end)
    if first < last:
        whole[first - target.start : last - target.start] = felt[
            first - clip.start : last - clip.start
        ]
    kept = _simplified(whole)
    return [target.id, name, [[at, rest + (peak - rest) * float(whole[at])] for at in kept]]


def _simplified(values: np.ndarray) -> list[int]:
    """Places à garder pour retrouver la courbe avec des lignes droites."""
    last = len(values) - 1
    kept, waiting = {0, last}, [(0, last)]
    while waiting:
        first, end = waiting.pop()
        if end - first < 2:
            continue
        line = np.linspace(values[first], values[end], end - first + 1)
        gaps = np.abs(values[first : end + 1] - line)
        worst = int(gaps.argmax())
        if gaps[worst] > _CLOSE:
            kept.add(first + worst)
            waiting += [(first, first + worst), (first + worst, end)]
    return sorted(kept)
