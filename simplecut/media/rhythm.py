"""Ce qu'un son a de rythme : son niveau à chaque instant, ses attaques et ses temps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .source import SAMPLE_RATE, AudioReader

RATE = 100  # mesures par seconde
BANDS = {
    "all": ("Tout le son", 20, 20000),
    "low": ("Graves", 20, 150),
    "mid": ("Médiums", 150, 3000),
    "high": ("Aigus", 3000, 16000),
}
_HOP = SAMPLE_RATE // RATE
_WINDOW = 2048
_EDGES = np.geomspace(40, 16000, 25)  # bandes où l'on guette les attaques
_SLOWEST, _FASTEST = 55, 215  # temps par minute
_USUAL = 120
_STEADY = 100.0  # à quel point un temps doit tomber à l'heure


@dataclass(frozen=True, slots=True)
class Hearing:
    """Un son, mesuré cent fois par seconde."""

    levels: dict[str, np.ndarray]  # par bande de `BANDS`, de 0 à 1
    attacks: np.ndarray  # ce qui vient de s'ajouter au son
    low_attacks: np.ndarray  # de même, dans les graves


def hear(path: str, stopped=lambda: False) -> Hearing:
    """Écoute tout un fichier, du début à la fin."""
    window = np.hanning(_WINDOW).astype(np.float32)
    bins = np.fft.rfftfreq(_WINDOW, 1 / SAMPLE_RATE)
    edges = np.searchsorted(bins, _EDGES)
    parts = {name: np.searchsorted(bins, limits) for name, (_label, *limits) in BANDS.items()}
    scale = 2 / (_WINDOW * float((window**2).sum()))  # la somme des fréquences est une puissance
    waiting = np.zeros(_WINDOW // 2, np.float32)  # la première mesure est centrée sur le début
    levels, bands, position, over = {name: [] for name in BANDS}, [], 0, False
    reader = AudioReader(path)
    try:
        while not over and not stopped():
            data = reader.read(position, SAMPLE_RATE).mean(axis=1)
            position, over = position + SAMPLE_RATE, reader.finished
            waiting = np.concatenate([waiting, data])
            if over:
                waiting = np.concatenate([waiting, np.zeros(_WINDOW // 2, np.float32)])
            count = max(0, (len(waiting) - _WINDOW) // _HOP + 1)
            frames = np.lib.stride_tricks.sliding_window_view(waiting, _WINDOW)[::_HOP][:count]
            power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2 * scale
            waiting = waiting[count * _HOP :]
            summed = np.concatenate([np.zeros((count, 1)), power.cumsum(axis=1)], axis=1)
            for name, (low, high) in parts.items():
                levels[name].append(np.sqrt(np.maximum(0, summed[:, high] - summed[:, low])))
            bands.append(np.maximum(0, np.diff(summed[:, edges], axis=1)))
    finally:
        reader.close()
    if not bands:
        nothing = np.zeros(0)
        return Hearing(dict.fromkeys(BANDS, nothing), nothing, nothing)
    joined = {name: np.concatenate(found) for name, found in levels.items()}
    return Hearing(joined, *_attacks(np.concatenate(bands)))


def _attacks(bands: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Montée soudaine de chaque bande, en décibels, puis leur moyenne et celle des graves."""
    loud = bands.max() or 1.0
    decibels = 10 * np.log10(np.maximum(bands, loud * 1e-6) / loud)  # rien sous −60 dB
    past = np.concatenate([decibels[:1]] * 2 + [decibels[:-2]])[: len(decibels)]
    rise = np.maximum(0, decibels - past)
    count = np.searchsorted(_EDGES, 150)
    return rise.mean(axis=1), rise[:, :count].mean(axis=1)


def beats(sound: Hearing) -> np.ndarray:
    """Instants des temps d'une musique, en secondes. Vide si rien n'y bat.

    Le tempo est celui dont les attaques se répètent le mieux. Les temps sont ensuite la suite
    d'instants qui tombe sur le plus d'attaques en gardant ce tempo.
    """
    strength = sound.attacks
    if len(strength) < 2 * RATE or strength.max() < 1:
        return np.zeros(0)
    # Les graves comptent deux fois pour le tempo, qu'ils portent, mais jouent souvent à côté.
    low, strength = _marked(sound.low_attacks), _marked(strength)
    period = _period(strength + low)
    strength = strength + low / 4
    if not period:
        return np.zeros(0)
    # Pour chaque instant, la meilleure suite de temps qui y finit.
    steps = np.arange(-round(2 * period), -round(period / 2) + 1)
    cost = -_STEADY * np.log(-steps / period) ** 2
    score, back = strength / strength.std(), np.full(len(strength), -1)
    total = score.copy()
    for at in range(-steps[-1], len(score)):
        low = max(0, -steps[0] - at)
        found = total[at + steps[low:]] + cost[low:]
        best = int(found.argmax())
        if found[best] > 0:
            total[at] += found[best]
            back[at] = at + steps[low + best]
    tail = max(0, len(total) - round(period))
    at, found = tail + int(total[tail:].argmax()), []
    while at >= 0:
        found.append(at)
        at = back[at]
    places = np.array(found[::-1])
    # Avant la première attaque et après la dernière, il n'y a pas de temps.
    heard = np.flatnonzero(sound.attacks > sound.attacks.max() * 0.1)
    places = places[(places >= heard[0] - 5) & (places <= heard[-1] + 5)]
    return places / RATE


def _marked(strength: np.ndarray) -> np.ndarray:
    """Chaque attaque par rapport à ce qui l'entoure : un passage calme compte autant."""
    around = _smooth(strength, RATE)
    marked = np.maximum(0, strength - around) / (around + strength.mean() * 0.5 + 1e-9)
    return _smooth(marked, 3) / (marked.std() + 1e-9)


def _period(strength: np.ndarray) -> float:
    """Durée d'un temps, en mesures. 0 si rien ne se répète."""
    size = 2 ** int(np.ceil(np.log2(2 * len(strength))))
    spectrum = np.fft.rfft(strength - strength.mean(), size)
    alike = np.fft.irfft(np.abs(spectrum) ** 2, size)[: len(strength)]
    if alike[0] <= 0:
        return 0.0
    alike /= alike[0]
    shortest, longest = round(60 * RATE / _FASTEST), round(60 * RATE / _SLOWEST)
    lags = np.arange(shortest, min(longest, len(alike) // 4 - 1) + 1)
    if not len(lags):
        return 0.0
    # Un vrai temps se retrouve aussi deux et quatre fois plus loin.
    combined = sum(
        weight * np.max([alike[np.clip(k * lags + d, 0, len(alike) - 1)] for d in (-1, 0, 1)], 0)
        for k, weight in ((1, 1.0), (2, 0.5), (4, 0.25))
    )
    usual = np.exp(-0.5 * (np.log2(60 * RATE / lags / _USUAL) / 0.9) ** 2)
    best = int((combined * usual).argmax())
    if combined[best] < 0.1:
        return 0.0
    # Sur seize temps, l'erreur d'arrondi d'un seul se voit : on affine la durée.
    period = float(lags[best])
    for k in (2, 4, 8, 16):
        spots = np.arange(round(k * period - k / 2 - 1), round(k * period + k / 2 + 1) + 1)
        spots = spots[spots < len(alike)]
        if len(spots) < 3:
            break
        spot = spots[int(alike[spots].argmax())]
        if alike[spot] < 0.05 or abs(spot / k - period) > 1.5:
            break
        period = spot / k
    return period


def counted(sound: Hearing, places: np.ndarray, every: float, shift: int = 0) -> np.ndarray:
    """Un temps sur `every`, en partant de celui qui tombe sur les graves les plus marqués, plus
    `shift`. Un demi donne deux instants par temps."""
    if every < 1 and len(places) > 1:
        parts = max(1, round(1 / every))
        spots = np.arange((len(places) - 1) * parts + 1) / parts
        return np.interp(spots, np.arange(len(places)), places)
    step = max(1, round(every))
    if step == 1 or len(places) <= step:
        return places
    low = np.maximum.reduce([np.roll(sound.low_attacks, shift) for shift in (-2, -1, 0, 1, 2)])
    forces = low[np.minimum((places * RATE).astype(int), len(low) - 1)]
    first = max(range(step), key=lambda i: forces[i::step].mean())
    return places[(first + shift) % step :: step]


def hits(sound: Hearing, sensitivity: float = 0.6, apart: float = 0.12) -> np.ndarray:
    """Instants des sons qui claquent, en secondes : coups, tirs, impacts, notes frappées."""
    strength = sound.attacks
    if not len(strength) or strength.max() <= 0:
        return np.zeros(0)
    least = 2 + 16 * (1 - min(1.0, max(0.0, sensitivity))) ** 1.5  # en décibels
    around = _smooth(strength, RATE // 2)
    found: list[int] = []
    for at in np.flatnonzero(strength >= around + least).tolist():
        near = strength[max(0, at - 3) : at + 4]
        if strength[at] < near.max():
            continue
        if found and at - found[-1] < apart * RATE:
            if strength[at] > strength[found[-1]]:
                found[-1] = at
            continue
        found.append(at)
    return np.array(found) / RATE


def _smooth(values: np.ndarray, width: int) -> np.ndarray:
    """Moyenne autour de chaque valeur, de même longueur."""
    side = width // 2
    padded = np.pad(values, side, mode="edge")
    summed = np.concatenate([[0.0], padded.cumsum()])
    return (summed[2 * side + 1 :] - summed[: -2 * side - 1]) / (2 * side + 1)
