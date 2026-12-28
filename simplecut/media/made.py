"""Fabrique de sons : le calcul de chaque sorte de `core.made`.

Chaque son se calcule en entier, au plus trois minutes. Ceux qui tournent en boucle sont écrits sur
un cercle : tout ce qui dépasse la fin revient au début, donc la boucle ne s'entend pas.
"""

from __future__ import annotations

import hashlib
import os
import secrets
import struct
import threading
import zlib
from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..core.made import MADE, RATE, STEP, read_recipe, recipe, samples

_LOCK = threading.Lock()
_VERSION = 1  # à changer si un son existant sonne autrement : les fichiers gardés se refont
_KEPT = 400  # fichiers gardés ; les plus anciens se recalculent au besoin
_TAU = 2 * np.pi


class Workshop:
    """De quoi fabriquer un son : ses réglages, son hasard, et les outils communs."""

    def __init__(self, kind: str, settings: dict):
        self.kind, self.loops = kind, MADE[kind].loops
        self.n = samples(kind, settings)
        self.length = self.n / RATE
        self.t = np.arange(self.n) / RATE
        self.ratio = 2 ** (settings.get("pitch", 0) / 12)
        for name in ("body", "bright", "rough", "density", "space"):
            setattr(self, name, settings.get(name, 0.0))
        # Le hasard dépend de la sorte et de la variation, jamais des autres réglages : bouger un
        # curseur ne tire pas un autre son au sort.
        self.rng = np.random.default_rng((zlib.crc32(kind.encode()), settings["variation"]))
        self.plain = not settings["variation"]
        self.peak = -2.0  # décibels, ou volume moyen pour une boucle

    def vary(self, amount: float) -> float:
        """Multiplicateur autour de 1. La variation 0 est le son de référence."""
        draw = self.rng.uniform(-1, 1)
        return 1.0 if self.plain else 2 ** (draw * amount)

    # --- Matière

    def hiss(self, n: int = 0) -> np.ndarray:
        return self.rng.standard_normal((n or self.n, 2))

    def noise(self, gain: Callable[[np.ndarray], np.ndarray], n: int = 0) -> np.ndarray:
        """Souffle dont `gain` donne la force à chaque fréquence, ramené à un volume moyen de 1."""
        n = n or self.n
        frequencies = np.maximum(np.fft.rfftfreq(n, 1 / RATE), 1)
        spectrum = np.fft.rfft(self.hiss(n), axis=0) * gain(frequencies)[:, None]
        spectrum[0] = 0
        data = np.fft.irfft(spectrum, n, axis=0)
        return data / (np.sqrt((data**2).mean()) + 1e-12)

    def moving(self, data: np.ndarray, gain) -> np.ndarray:
        """Filtre qui change avec le temps : `gain(secondes, fréquences)`."""
        size, hop = 1536, 384  # une seconde en compte un nombre entier
        window = np.sqrt(np.hanning(size + 1)[:-1])[:, None]
        n = len(data)
        rounds = data[np.arange(-size, n + size) % n]
        if not self.loops:
            rounds[:size] = rounds[n + size :] = 0
        frequencies = np.maximum(np.fft.rfftfreq(size, 1 / RATE), 1)
        output = np.zeros_like(rounds)
        for first in range(0, n + size, 256 * hop):  # par paquets, pour ménager la mémoire
            starts = np.arange(first, min(first + 256 * hop, n + size), hop)
            rows = starts[:, None] + np.arange(size)
            middles = (starts + size // 2 - size) / RATE
            middles = middles % self.length if self.loops else np.clip(middles, 0, self.length)
            spectra = np.fft.rfft(rounds[rows] * window, axis=1)
            spectra *= gain(middles[:, None], frequencies)[:, :, None]
            for start, piece in zip(starts, np.fft.irfft(spectra, size, axis=1), strict=True):
                output[start : start + size] += piece * window / 2
        return output[size : size + n]

    def whole(self, frequency):
        """Dans une boucle, un nombre entier de tours : la fin retombe sur le début."""
        if not self.loops:
            return frequency
        return np.maximum(1, np.round(np.asarray(frequency) * self.length)) / self.length

    def turns(self, frequency, phase: float = 0.0) -> np.ndarray:
        """Tours faits à chaque instant par une note, fixe ou qui glisse."""
        if np.ndim(frequency) == 0:
            return self.t * self.whole(frequency) + phase
        turns = np.concatenate([[0], np.cumsum(frequency)[:-1]]) / RATE
        if self.loops:
            total = np.sum(frequency) / RATE
            turns = turns * (max(1, round(total)) / total)
        return turns + phase

    def sine(self, frequency, phase: float = 0.0) -> np.ndarray:
        return np.sin(_TAU * self.turns(frequency, phase))

    def saw(self, frequency, phase: float = 0.0) -> np.ndarray:
        """Dents de scie sans sifflement : autant d'harmoniques que l'oreille en entend."""
        return _saw(self.turns(frequency, phase), frequency)

    def pulse(self, frequency, width: float = 0.5) -> np.ndarray:
        """Créneau d'une vieille console."""
        turns = self.turns(frequency)
        return (_saw(turns, frequency) - _saw(turns + width, frequency)) / 1.4

    def drift(self, rate: float, sides: int = 1) -> np.ndarray:
        """Hasard lent et sans à-coups, entre -1 et 1. Il boucle."""
        points = max(3, round(self.length * rate))
        drawn = self.rng.uniform(-1, 1, (points, sides))
        places = self.t / self.length * points
        index = places.astype(int)
        part = places - index
        part = (part * part * (3 - 2 * part))[:, None]
        found = drawn[index % points] * (1 - part) + drawn[(index + 1) % points] * part
        return found if sides > 1 else found[:, 0]

    # --- Assemblage

    def scatter(self, places, make: Callable[[int], np.ndarray], spread: float = 0.8) -> np.ndarray:
        """Pose un petit son à chacun de ces instants, quelque part entre la gauche et la droite."""
        output = np.zeros((self.n, 2))
        for index, place in enumerate(places):
            grain = make(index)
            if grain.ndim == 1:
                grain = _panned(grain, self.rng.uniform(-spread, spread))
            start = int(place * RATE)
            if self.loops:
                rows = np.arange(start, start + len(grain)) % self.n
                np.add.at(output, rows, grain)
            elif start < self.n:
                output[start : start + len(grain)] += grain[: self.n - start]
        return output

    def moments(self, rate: float) -> np.ndarray:
        """Instants au hasard, `rate` par seconde en moyenne."""
        return np.sort(self.rng.uniform(0, self.length, max(1, round(rate * self.length))))

    def placed(self, data: np.ndarray, mode: str = "hall") -> np.ndarray:
        """Fait résonner le son dans un lieu, plus ou moins selon « Espace »."""
        from .sounds import resonance

        if not self.space:
            return data
        size = 0.4 + 5 * self.space**1.5
        answer = resonance(mode, round(size, 2), 0.45)
        n = self.n if self.loops else self.n + len(answer)
        if self.loops:  # la fin de la résonance revient au début
            folded = np.zeros((-(-len(answer) // n) * n, 2))
            folded[: len(answer)] = answer
            answer = folded.reshape(-1, n, 2).sum(axis=0)
        n = n if self.loops else -(-n // STEP) * STEP
        spectrum = np.fft.rfft(data, n, axis=0) * np.fft.rfft(answer, n, axis=0)
        wet = np.fft.irfft(spectrum, n, axis=0)[: self.n]
        return data + wet * self.space * (0.6 if self.loops else 0.45)


def _saw(turns: np.ndarray, frequency) -> np.ndarray:
    from .sounds import saw

    return saw(turns, np.maximum(np.asarray(frequency) / RATE, 1e-6))


def _panned(data: np.ndarray, side) -> np.ndarray:
    """`side` : de -1 à gauche à 1 à droite, fixe ou qui bouge."""
    angle = (np.asarray(side) + 1) * np.pi / 4
    return np.stack([data * np.cos(angle), data * np.sin(angle)], axis=1) * np.sqrt(2)


def _both(data: np.ndarray) -> np.ndarray:
    return np.repeat(data[:, None], 2, axis=1)


def _fall(t: np.ndarray, time: float, attack: float = 0.002) -> np.ndarray:
    """Monte d'un coup, puis descend de 60 dB en `time` secondes."""
    return np.minimum(1, t / attack) * np.exp(-6.91 * t / time)


def _band(center, width: float) -> Callable:
    """Autour d'une fréquence, sur `width` octaves."""
    return lambda f: np.exp(-0.5 * (np.log2(f / center) / width) ** 2)


def _under(cut, slope: float = 2) -> Callable:
    return lambda f: 1 / (1 + (f / cut) ** (2 * slope)) ** 0.5


def _over(cut, slope: float = 2) -> Callable:
    return lambda f: 1 / (1 + (cut / f) ** (2 * slope)) ** 0.5


def _warm(data: np.ndarray, force: float) -> np.ndarray:
    """Sature sans changer le niveau des sons faibles de plus que `force`."""
    return np.tanh(data * (1 + 6 * force)) / np.tanh(1 + 6 * force)


def _time(seconds: float) -> np.ndarray:
    return np.arange(max(16, int(seconds * RATE))) / RATE


MAKERS: dict[str, Callable[[Workshop], np.ndarray]] = {}


def _maker(function):
    MAKERS[function.__name__.strip("_")] = function
    return function


# --- Impacts


@_maker
def _boom(w: Workshop) -> np.ndarray:
    base = 42 * w.ratio * w.vary(0.3)
    fall = base * (1 + (1.5 + 3 * w.body) * np.exp(-w.t / (0.05 * w.vary(0.6))))
    low = w.sine(fall) * _fall(w.t, w.length * 0.85, 0.004) * (0.5 + w.body)
    knock = w.noise(_under(300 + 5000 * w.bright**2, 1)) * _fall(w.t, 0.12 * w.vary(0.5))[:, None]
    floor = w.noise(_under(130 * w.ratio, 2)) * _fall(w.t, w.length * 0.6, 0.02)[:, None]
    data = _both(low) + knock * 0.5 * w.bright + floor * (0.12 + 0.2 * w.rough)
    return w.placed(_warm(data, w.rough))


@_maker
def _hit(w: Workshop) -> np.ndarray:
    base = 170 * w.ratio * w.vary(0.4)
    steps = 1 + np.cumsum(w.rng.uniform(0.25, 0.75, 22))
    data = np.zeros((w.n, 2))
    for index, step in enumerate(steps):
        frequency = base * step
        if frequency > 18000:
            break
        force = 1 / (1 + index * (1.1 - w.bright)) * w.rng.uniform(0.5, 1)
        tone = w.sine(frequency, w.rng.random())
        time = w.length * 0.9 / (1 + index * 0.18)
        data += _panned(tone * _fall(w.t, time, 0.001) * force, w.rng.uniform(-0.6, 0.6))
    knock = w.noise(_band(2500, 1.5)) * _fall(w.t, 0.06)[:, None]
    weight = w.sine(60 * w.ratio * (1 + 2 * np.exp(-w.t / 0.03))) * _fall(w.t, 0.5)
    data = data * 0.3 + knock * 0.4 * (0.3 + w.bright) + _both(weight) * 1.2 * w.body
    return w.placed(_warm(data * 0.7, w.rough))


@_maker
def _braam(w: Workshop) -> np.ndarray:
    base = 55 * w.ratio
    data = np.zeros((w.n, 2))
    bend = 1 - 0.03 * np.exp(-w.t / 0.08)
    for step, force in ((0.5, 1.2 * w.body), (1, 1), (1.5, 0.5), (2, 0.6), (3, 0.25)):
        for side in (-1, 0, 1):
            tuned = base * step * 2 ** (side * 0.09 / 12) * w.vary(0.01) * bend
            data += _panned(w.saw(tuned, w.rng.random()), side * 0.7) * force
    swell = np.minimum(1, w.t / 0.06) * np.exp(-2.2 * w.t / w.length)
    swell *= np.minimum(1, (w.length - w.t) / (0.35 * w.length))
    data = _warm(data * 0.16 * swell[:, None], 0.2 + w.rough)
    opened = 300 + 6000 * w.bright

    def gain(t, f):
        cut = 120 + opened * np.minimum(1, t / 0.12) * np.exp(-2.5 * t / w.length)
        return _under(cut, 1.5)(f)

    return w.placed(w.moving(data, gain))


@_maker
def _explosion(w: Workshop) -> np.ndarray:
    top = 1500 + 9000 * w.bright
    blast = w.moving(w.hiss(), lambda t, f: _under(90 + top * np.exp(-t * 5 / w.length), 1)(f)
                     * (300 / (f + 300)) ** (0.3 + 0.5 * w.body))  # fmt: skip
    shape = np.minimum(1, w.t / 0.004) * (0.75 * np.exp(-w.t * 9 / w.length)
                                          + 0.25 * np.exp(-w.t * 3.5 / w.length))  # fmt: skip
    low = w.sine(38 * w.ratio * (1 + 2 * np.exp(-w.t / 0.08))) * _fall(w.t, w.length * 0.7, 0.01)
    rumble = (1 + 0.5 * w.drift(9))[:, None]
    data = blast * shape[:, None] * rumble * 1.6 + _both(low) * w.body * 1.3

    def debris(_index):
        t = _time(w.rng.uniform(0.01, 0.06))
        tone = w.rng.uniform(300, 3500) * w.ratio
        return w.rng.standard_normal(len(t)) * np.sin(_TAU * tone * t) * _fall(t, t[-1])

    count = round(70 * w.density * w.length)
    places = 0.15 + w.rng.beta(1.3, 3, count) * w.length * 0.85
    data += w.scatter(places, debris) * 0.16
    return w.placed(_warm(data, 0.35))


@_maker
def _punch(w: Workshop) -> np.ndarray:
    data = w.noise(_band(900 * w.ratio * w.vary(0.4), 1.1)) * _fall(w.t, 0.07, 0.001)[:, None] * 0.6
    slap = w.noise(_over(2500, 1)) * _fall(w.t, 0.03, 0.0005)[:, None]
    thump = w.sine(55 * w.ratio * (1 + 1.6 * np.exp(-w.t / 0.02))) * _fall(w.t, w.length * 0.8)
    data += slap * 0.6 * w.bright + _both(thump) * 1.6 * w.body
    return w.placed(_warm(data, w.rough), "room")


@_maker
def _slam(w: Workshop) -> np.ndarray:
    thump = w.sine(70 * w.ratio * w.vary(0.3) * (1 + np.exp(-w.t / 0.02))) * _fall(w.t, 0.35)
    panel = sum(w.sine(f * w.ratio * w.vary(0.2)) * _fall(w.t, 0.25 * 200 / f + 0.08)
                for f in (140, 223, 310, 475))  # fmt: skip
    wood = w.noise(_band(500 * w.ratio, 1.4)) * _fall(w.t, 0.09, 0.001)[:, None]
    data = _both(thump * 1.6 * w.body + panel * 0.3) + wood * 0.5

    def latch(_index):
        t = _time(0.03)
        tones = sum(np.sin(_TAU * f * t) for f in w.rng.uniform(1800, 5200, 4))
        return tones * _fall(t, 0.025, 0.0005) * w.rng.uniform(0.6, 1)

    data += w.scatter([0.004, 0.031 * w.vary(0.5)], latch, 0.2) * 0.35 * w.bright
    shakes = np.cumsum(np.geomspace(0.05, 0.02, 14)) + 0.03
    fading = iter(np.exp(-np.arange(14) / 4))
    data += w.scatter(shakes, lambda i: latch(i) * next(fading), 0.3) * 0.25 * w.rough
    return w.placed(data, "room")


@_maker
def _glass(w: Workshop) -> np.ndarray:
    knock = w.noise(_over(2500 * w.ratio, 1)) * _fall(w.t, 0.09, 0.0005)[:, None]

    def shard(_index):
        low, high = 1800 * w.ratio, (4500 + 8000 * w.bright) * w.ratio
        base = np.exp(w.rng.uniform(np.log(low), np.log(high)))
        t = _time(w.rng.uniform(0.04, 0.28))
        steps = (1, w.rng.uniform(1.4, 1.7), w.rng.uniform(2.1, 2.6))
        tones = sum(np.sin(_TAU * base * s * t) / s for s in steps if base * s < 20000)
        return tones * _fall(t, t[-1], 0.0005) * w.rng.uniform(0.2, 1) ** 2

    count = round(20 + 160 * w.density)
    places = w.rng.beta(1, 5, count) * w.length * 0.9
    return w.placed(knock * 0.5 + w.scatter(places, shard) * 0.35, "room")


# --- Transitions


@_maker
def _whoosh(w: Workshop) -> np.ndarray:
    middle = 0.55 * w.vary(0.2)
    part = w.t / w.length
    swell = np.where(part < middle, part / middle, (1 - part) / (1 - middle)) ** 2
    center = (180 + 700 * w.bright) * w.ratio * w.vary(0.4)

    def gain(t, f):
        near = np.exp(-(((t / w.length - middle) / 0.22) ** 2))
        return _band(center * (1 + (2 + 3 * w.bright) * near), 0.9)(f)

    data = w.moving(w.hiss(), gain) * 2.5
    data *= (swell * (1 + w.rough * 0.8 * w.drift(28)))[:, None]
    side = np.clip((part - middle) * 2.4, -1, 1) * w.body
    data = _panned(data.mean(axis=1), side) * 0.8 + data * 0.4
    return w.placed(data)


def _climb(w: Workshop, back: bool) -> np.ndarray:
    """Montée, ou descente si `back`."""
    part = 1 - w.t / w.length if back else w.t / w.length
    top = (2500 + 9000 * w.bright) * w.ratio

    def gain(t, f):
        at = 1 - t / w.length if back else t / w.length
        return _band(200 * w.ratio * (top / 200 / w.ratio) ** at, 0.8)(f)

    air = w.moving(w.hiss(), gain) * 2 * (0.3 + 0.7 * w.bright)
    note = 110 * w.ratio * w.vary(0.3) * 2 ** (part * 2)
    tone = sum(_panned(w.saw(note * 2 ** (s * 0.12 / 12), w.rng.random()), s * 0.6)
               for s in (-1, 0, 1))  # fmt: skip
    tone = w.moving(tone, lambda t, f: _under(
        300 + top * (1 - t / w.length if back else t / w.length) ** 2, 1)(f))  # fmt: skip
    beat = 1 - w.rough * (0.5 + 0.5 * np.cos(_TAU * w.turns(2 + 14 * part**2)))
    data = air * 0.8 + tone * 0.8 * w.body
    return data * (part**1.8 * beat)[:, None]


@_maker
def _riser(w: Workshop) -> np.ndarray:
    return w.placed(_climb(w, back=False))


@_maker
def _downer(w: Workshop) -> np.ndarray:
    return w.placed(_climb(w, back=True) * np.minimum(1, w.t / 0.01)[:, None])


@_maker
def _suck(w: Workshop) -> np.ndarray:
    data = w.noise(_band((900 + 3500 * w.bright) * w.ratio, 1.6)) * _fall(w.t, w.length)[:, None]
    base = 130 * w.ratio * w.vary(0.3)
    for step in (1, 1.5, 2, 2.99, 4.1):
        tone = w.sine(base * step, w.rng.random()) * _fall(w.t, w.length * 1.2 / step**0.4)
        data += _panned(tone, w.rng.uniform(-0.5, 0.5)) * w.body
    return w.placed(data * 0.4)[::-1].copy()


# --- Tension


@_maker
def _drone(w: Workshop) -> np.ndarray:
    base = 55 * w.ratio
    data = np.zeros((w.n, 2))
    steps = (0.5, 1, 1.0, 1.498, 2, 3, w.rng.choice([1.189, 1.335, 1.782]))
    for step in steps:
        tuned = base * step * 2 ** (w.rng.uniform(-0.1, 0.1) / 12)
        wave = w.sine(tuned, w.rng.random()) + 0.5 * w.saw(tuned, w.rng.random())
        force = (0.6 + 0.4 * w.drift(0.12 + 0.5 * w.rough)) / step ** (0.4 + 0.8 * w.body)
        data += _panned(wave * force, w.drift(0.1) * 0.8)
    air = w.noise(_band(700 * w.ratio, 1.2)) * (0.05 + 0.05 * w.drift(0.2))[:, None]
    slow = w.drift(0.15 + 0.6 * w.rough)

    def gain(t, f):
        moved = np.interp(t, w.t, slow)
        return _under((130 + 3000 * w.bright**1.5) * 2 ** (moved * 1.5 * w.rough), 1)(f)

    w.peak = -24
    return w.placed(w.moving(data * 0.2 + air, gain))


@_maker
def _strings(w: Workshop) -> np.ndarray:
    base = 440 * w.ratio
    data = np.zeros((w.n, 2))
    for index in range(9):
        spread = (index - 4) * (0.15 + 0.85 * w.density)  # demi-tons entre deux voisins
        wave = w.saw(base * 2 ** (spread / 12) * (1 + 0.004 * w.drift(5)), w.rng.random())
        shake = 1 - w.rough * 0.8 * (0.5 + 0.5 * w.sine(w.rng.uniform(9, 13), w.rng.random()))
        data += _panned(wave * shake, w.rng.uniform(-0.9, 0.9))
    body = _over(300 * w.ratio, 1)
    data = w.moving(data, lambda t, f: body(f) * _under(
        (900 + 7000 * w.bright) * (0.4 + 0.6 * t / w.length), 1)(f))  # fmt: skip
    part = w.t / w.length
    swell = part**1.5 * np.minimum(1, (1 - part) / 0.06)
    return w.placed(data * 0.12 * swell[:, None])


def _steady(w: Workshop, rate: float) -> np.ndarray:
    """Instants réguliers, dont un nombre entier tient dans la boucle."""
    count = max(1, round(rate * w.length))
    return np.arange(count) * w.length / count


@_maker
def _heart(w: Workshop) -> np.ndarray:
    rate = 0.75 + 1.75 * w.density  # de 45 à 150 battements par minute

    def beat(index):
        t = _time(0.35)
        second = index % 2
        base = (48 if second else 40) * w.ratio
        tone = np.sin(_TAU * np.cumsum(base * (1 + 1.2 * np.exp(-t / 0.025))) / RATE)
        knock = np.sin(_TAU * base * 3 * t) * _fall(t, 0.06) * (1 - w.body) * 0.7
        force = (0.65 if second else 1) * w.rng.uniform(0.92, 1)
        return (tone * _fall(t, 0.3, 0.006) + knock) * force

    first = _steady(w, rate)
    gap = min(0.32, 0.36 / rate)
    places = np.stack([first, first + gap], axis=1).ravel()
    w.peak = -20
    return w.placed(w.scatter(places, beat, 0.0), "room")


@_maker
def _clock(w: Workshop) -> np.ndarray:
    tones = w.rng.uniform(1600, 5200, 6) * w.ratio * (0.7 + 0.6 * w.bright)

    def tick(index):
        t = _time(0.05)
        shift = 0.86 if index % 2 else 1
        wave = sum(np.sin(_TAU * f * shift * t + i) / (1 + i * 0.4) for i, f in enumerate(tones))
        knock = np.sin(_TAU * 420 * w.ratio * shift * t) * _fall(t, 0.03, 0.0005)
        return wave * _fall(t, 0.022, 0.0003) + knock * 1.5 * (1 - w.bright)

    w.peak = -30
    return w.placed(w.scatter(_steady(w, 0.5 + 3.5 * w.density**1.5 * 1.15), tick, 0.0), "room")


@_maker
def _bell(w: Workshop) -> np.ndarray:
    base = 330 * w.ratio * 2 ** (1 - 2 * w.body)
    data = np.zeros((w.n, 2))
    # Partiels d'une vraie cloche : le bourdon, la tierce mineure, la nominale…
    for step, force, time in ((0.5, 0.6, 1), (1, 0.8, 0.8), (1.19, 0.7, 0.6), (1.5, 0.4, 0.5),
                              (2, 1, 0.45), (2.5, 0.4, 0.3), (3.01, 0.4, 0.25), (4.17, 0.3, 0.2),
                              (5.43, 0.25, 0.14), (6.8, 0.2, 0.1)):  # fmt: skip
        if base * step > 18000:
            break
        force *= (0.3 + 1.4 * w.bright) ** max(0, np.log2(step))
        for side in (-0.4, 0.4):  # deux notes presque pareilles : la cloche ondule
            tone = w.sine(base * step * w.vary(0.01) * (1 + side * 0.0012), w.rng.random())
            data += _panned(tone * _fall(w.t, w.length * time * 1.1, 0.001) * force, side)
    knock = w.noise(_band(3000, 1)) * _fall(w.t, 0.02, 0.0005)[:, None] * 0.4 * w.bright
    return w.placed(data * 0.25 + knock)


# --- Jeu vidéo


def _console(w: Workshop, frequency: np.ndarray, shape: np.ndarray) -> np.ndarray:
    """Voix d'une vieille console : un créneau, adouci ou sali."""
    wave = w.pulse(frequency, 0.5 - 0.35 * w.rough)
    if w.rough > 0.5:
        held = max(1, round(RATE / 9000))
        dirt = np.repeat(w.rng.uniform(-1, 1, w.n // held + 1), held)[: w.n]
        wave = wave * (1 - (w.rough - 0.5)) + dirt * (w.rough - 0.5)
    smooth = w.sine(frequency)
    wave = smooth + (wave - smooth) * (0.35 + 0.65 * w.bright)
    ends = np.minimum(1, w.t / 0.002) * np.minimum(1, (w.length - w.t) / 0.01)
    w.peak = -9  # une note tenue paraît bien plus forte qu'un choc
    return w.placed(_both(wave * shape * ends), "room")


def _notes(w: Workshop, steps, parts=None) -> tuple[np.ndarray, np.ndarray]:
    """Fréquence de notes qui se suivent, et la part écoulée de chacune."""
    parts = np.cumsum([0, *(parts or [1 / len(steps)] * len(steps))])
    place = np.clip(np.searchsorted(parts, w.t / w.length, "right") - 1, 0, len(steps) - 1)
    inside = (w.t / w.length - parts[place]) / np.diff(parts)[place]
    return 2 ** (np.asarray(steps, float)[place] / 12), inside


@_maker
def _coin(w: Workshop) -> np.ndarray:
    gap = 5 if w.plain else w.rng.choice([3, 4, 5, 7, 12])
    steps, _ = _notes(w, [0, gap], [0.18, 0.82])
    shape = np.where(w.t < 0.18 * w.length, 1, np.exp(-3.5 * (w.t / w.length - 0.18)))
    return _console(w, 988 * w.ratio * w.vary(0.3) * steps, shape)


@_maker
def _jump(w: Workshop) -> np.ndarray:
    part = w.t / w.length
    frequency = 220 * w.ratio * w.vary(0.5) * 2 ** (part**0.7 * 1.6 * w.vary(0.5))
    return _console(w, frequency, 1 - part**2)


@_maker
def _hurt(w: Workshop) -> np.ndarray:
    part = w.t / w.length
    frequency = 420 * w.ratio * w.vary(0.5) * 2 ** (-part * 2.2 * w.vary(0.4))
    return _console(w, frequency, (1 - part) ** 1.2)


@_maker
def _power(w: Workshop) -> np.ndarray:
    scale = [0, 4, 7, 12, 16, 19, 24]
    if not w.plain:
        scale = [[0, 3, 7, 10, 12, 15, 19], [0, 2, 4, 7, 9, 12, 14], [0, 5, 7, 12, 17, 19, 24],
                 scale][w.rng.integers(4)]  # fmt: skip
    steps, inside = _notes(w, scale, [0.11] * 6 + [0.34])
    shape = np.where(steps == steps[-1], (1 - inside) ** 0.8, 1 - 0.35 * inside)
    return _console(w, 392 * w.ratio * w.vary(0.2) * steps, shape)


@_maker
def _lose(w: Workshop) -> np.ndarray:
    scale = [0, -1, -2, -3] if w.plain else np.cumsum([0, *-w.rng.integers(1, 5, 3)]).tolist()
    steps, inside = _notes(w, scale, [0.18, 0.18, 0.18, 0.46])
    last = steps == steps[-1]
    wave = np.where(last, 1 + 0.02 * np.sin(_TAU * 6 * w.t), 1)
    shape = np.where(last, (1 - inside) ** 0.7, np.minimum(1, (1 - inside) * 4))
    return _console(w, 392 * w.ratio * w.vary(0.2) * steps * wave, shape)


@_maker
def _laser(w: Workshop) -> np.ndarray:
    part = w.t / w.length
    high = 2600 * w.ratio * w.vary(0.6)
    frequency = 110 * w.ratio + high * np.exp(-part * 6 * w.vary(0.5))
    return _console(w, frequency, (1 - part) ** 0.8)


# --- Interface


@_maker
def _click(w: Workshop) -> np.ndarray:
    def snap(index):
        t = _time(0.012)
        tone = (1900 if index else 2600) * w.ratio * (0.7 + 0.8 * w.bright) * w.vary(0.3)
        grain = w.rng.standard_normal(len(t)) * 0.4 * w.bright
        return (np.sin(_TAU * tone * t) + grain) * _fall(t, 0.009, 0.0003) * (0.6 if index else 1)

    return w.placed(w.scatter([0.001, 0.034 * w.vary(0.3)], snap, 0.0), "room")


@_maker
def _pop(w: Workshop) -> np.ndarray:
    part = w.t / w.length
    frequency = 330 * w.ratio * w.vary(0.6) * 2 ** (part * (0.5 + 2.5 * w.body))
    return w.placed(_both(w.sine(frequency) * np.minimum(1, w.t / 0.003) * (1 - part) ** 2), "room")


@_maker
def _notify(w: Workshop) -> np.ndarray:
    gap = 7 if w.plain else w.rng.choice([3, 4, 5, 7, 9, 12, -5])
    base = 784 * w.ratio * w.vary(0.3)

    def note(index):
        t, f = _time(w.length), base * 2 ** (gap * index / 12)
        wave = np.sin(_TAU * f * t) + w.bright * 0.5 * np.sin(_TAU * f * 3 * t) * np.exp(-t * 12)
        return wave * _fall(t, w.length * 0.9, 0.003)

    return w.placed(w.scatter([0, min(0.14, w.length * 0.2)], note, 0.0), "plate")


@_maker
def _error(w: Workshop) -> np.ndarray:
    gap = -1 if w.plain else -w.rng.integers(0, 6)
    steps, inside = _notes(w, [0, 0, gap, gap], [0.36, 0.08, 0.5, 0.06])
    on = np.isin(np.searchsorted([0.36, 0.44, 0.94], w.t / w.length, "right"), (0, 2))
    frequency = 196 * w.ratio * w.vary(0.2) * steps
    wave = w.sine(frequency) * (1 - w.rough) + w.pulse(frequency) * w.rough
    w.peak = -9
    ends = np.minimum(1, inside * 25) * np.minimum(1, (1 - inside) * 12)
    return w.placed(_both(wave * on * ends), "room")


@_maker
def _beep(w: Workshop) -> np.ndarray:
    wave = w.sine(1000 * w.ratio)
    if w.rough:
        wave = wave * (1 - w.rough) + w.pulse(1000 * w.ratio) * w.rough
    w.peak = -12  # il remplace une voix, il ne doit pas la dépasser
    return _both(wave * np.minimum(1, np.minimum(w.t, w.length - w.t) / 0.004))


@_maker
def _typing(w: Workshop) -> np.ndarray:
    def key(_index):
        t = _time(0.09)
        tone = w.rng.uniform(1500, 2600) * w.ratio * (0.6 + 0.8 * w.bright)
        down = w.rng.standard_normal(len(t)) * _fall(t, 0.012, 0.0004)
        thock = np.sin(_TAU * w.rng.uniform(180, 260) * w.ratio * t) * _fall(t, 0.035, 0.001)
        wave = down * np.sin(_TAU * tone * t) + thock * (1 - 0.6 * w.bright)
        up = round(w.rng.uniform(0.045, 0.07) * RATE)
        wave[up:] += wave[: len(t) - up] * 0.3  # la touche remonte
        return wave * w.rng.uniform(0.5, 1)

    steady = _steady(w, 2 + 9 * w.density)
    gap = steady[1] if len(steady) > 1 else 1
    places = (steady + w.rng.uniform(0, 0.8, len(steady)) * gap)[w.rng.random(len(steady)) > 0.15]
    w.peak = -28
    return w.placed(w.scatter(places, key, 0.35), "room")


@_maker
def _glitch(w: Workshop) -> np.ndarray:
    data, place = np.zeros((w.n, 2)), 0
    while place < w.n:
        size = max(200, int(RATE * w.rng.exponential(0.12 - 0.09 * w.density)))
        t = np.arange(min(size, w.n - place)) / RATE
        frequency = 60 * w.ratio * 2 ** w.rng.uniform(0, 6)
        choice = w.rng.integers(6)
        if choice == 0:
            piece = np.sign(np.sin(_TAU * frequency * t)) * 0.6
        elif choice == 1:
            held = int(w.rng.integers(4, 60))
            piece = np.repeat(w.rng.uniform(-1, 1, len(t) // held + 1), held)[: len(t)]
        elif choice == 2:
            piece = np.sin(_TAU * frequency * t * (1 + 8 * t * w.rng.uniform(-1, 1)))
        elif choice == 3 and place > size:
            short = max(100, size // int(w.rng.integers(3, 9)))
            before = data[place - short : place]
            data[place : place + len(t)] = np.tile(before, (len(t) // short + 1, 1))[: len(t)]
            place += size
            continue
        else:
            piece = np.zeros(len(t))
        piece = piece * np.minimum(1, np.minimum(t, t[::-1]) / 0.0008)
        data[place : place + len(t)] = _panned(piece, w.rng.uniform(-0.8, 0.8))
        place += size
    if w.rough:
        levels = 2 ** (9 - 7 * w.rough)
        data += (np.round(data * levels) / levels - data) * w.rough
        data += w.noise(_over(3000, 1)) * (np.abs(data) > 0) * 0.1 * w.rough
    return w.placed(data, "room")


@_maker
def _static(w: Workshop) -> np.ndarray:
    hiss = w.noise(_band(2200, 1.1)) * (1 + 0.5 * w.drift(6))[:, None]
    whistle = w.sine(1500 * w.ratio * 2 ** (w.drift(0.4) * 0.8)) * (0.5 + 0.5 * w.drift(0.7))

    def crack(_index):
        t = _time(w.rng.uniform(0.002, 0.03))
        return w.rng.standard_normal(len(t)) * _fall(t, t[-1], 0.0003) * w.rng.uniform(1, 5)

    cracks = w.scatter(w.moments(1 + 30 * w.density**2), crack, 0.5)
    w.peak = -28
    return hiss * 0.4 + _both(whistle) * 0.5 * w.body + cracks * 0.6 * w.density


@_maker
def _alarm(w: Workshop) -> np.ndarray:
    rate = w.whole(0.4 + 3.6 * w.density**1.5)
    turn = (w.t * rate) % 1
    slide = 0.5 - 0.5 * np.cos(_TAU * turn)
    jump = np.where(turn < 0.5, 0, 1)
    step = slide * w.body + jump * (1 - w.body)
    frequency = 620 * w.ratio * w.vary(0.4) * 2 ** (step * 0.6 * w.vary(0.6))
    wave = w.sine(frequency) * (1 - w.rough) + w.pulse(frequency) * w.rough
    w.peak = -20
    return w.placed(_both(wave))


# --- Ambiances


@_maker
def _wind(w: Workshop) -> np.ndarray:
    gusts = 2 ** (w.rough * 2.2 * w.drift(0.25)) * 2 ** (w.rough * 0.8 * w.drift(1.1))
    slow, other = w.drift(0.2), w.drift(0.35)

    def gain(t, f):
        force = np.interp(t, w.t, gusts)
        center = 420 * w.ratio * 2 ** (-1.4 * w.body) * force**0.6
        howl = 620 * w.ratio * 2 ** (np.interp(t, w.t, slow) * 0.7) * force**0.4
        second = howl * 1.52 * 2 ** (np.interp(t, w.t, other) * 0.2)
        air = _band(center, 1.3)(f)
        whistle = _band(howl, 0.09)(f) + 0.6 * _band(second, 0.07)(f)
        return air + whistle * 2.2 * w.bright * np.minimum(1, force)

    w.peak = -26
    return w.moving(w.hiss(), gain) * gusts[:, None]


@_maker
def _rain(w: Workshop) -> np.ndarray:
    fine = 1500 + 5000 * w.bright
    veil = w.noise(lambda f: _over(fine * 0.5, 0.8)(f) * _under(fine * 2.5, 0.8)(f))
    low = w.noise(_band(350, 1.2)) * w.density**2 * 0.5
    data = (veil * (0.25 + 0.5 * w.density) + low) * (1 + 0.12 * w.drift(0.5, 2))
    kinds = []  # quelques gouttes différentes, reposées des milliers de fois
    for _ in range(40):
        t = _time(w.rng.uniform(0.004, 0.02))
        tone = w.rng.uniform(1800, 7000) * (0.6 + 0.8 * w.bright)
        kinds.append((t, np.sin(_TAU * tone * t) * _fall(t, t[-1], 0.0004)))
    for _ in range(20):
        t = _time(w.rng.uniform(0.03, 0.09))
        tone = w.rng.uniform(280, 900)
        kinds.append((t, np.sin(_TAU * tone * t * (1 + 2 * t)) * _fall(t, t[-1], 0.0008) * 1.6))

    def drop(_index):
        roof = w.rng.random() < w.body * 0.6
        which = w.rng.integers(40, 60) if roof else w.rng.integers(0, 40)
        return kinds[which][1] * w.rng.uniform(0.2, 1) ** 2

    data += w.scatter(w.moments(30 + 170 * w.density), drop, 0.95) * 2.2
    w.peak = -30 + 6 * w.density
    return w.placed(data, "room")


@_maker
def _thunder(w: Workshop) -> np.ndarray:
    near = w.bright
    rolls = np.zeros(w.n)
    for place in np.sort(w.rng.beta(1, 2.2, 5 + round(10 * w.rough))) * w.length * 0.7:
        after = np.maximum(0, w.t - place)
        width = w.rng.uniform(0.15, 0.7) * (1 + w.length / 8)
        rolls += np.where(w.t >= place, np.minimum(1, after / 0.05) * np.exp(-after / width), 0) * (
            w.rng.uniform(0.3, 1)
        )
    rolls = rolls * w.rough + np.exp(-w.t * 4 / w.length) * np.minimum(1, w.t / 0.03)
    top = 120 + 900 * near
    roll = w.moving(w.hiss(), lambda t, f: _under(60 + top * np.exp(-t * 4 / w.length), 1)(f)
                    * (200 / (f + 200)) ** 0.5)  # fmt: skip
    data = roll * (rolls * np.minimum(1, (w.length - w.t) / (w.length * 0.3)))[:, None] * 2.5
    rips = w.scatter(w.rng.exponential(0.12, round(60 * near)),
                     lambda _i: w.rng.standard_normal(600) * _fall(_time(600 / RATE), 0.012, 0.0005)
                     * w.rng.uniform(0.3, 1), 0.5)  # fmt: skip
    return w.placed(_warm(data * w.ratio**0.2 + rips * 0.9 * near, 0.2), "cave")


@_maker
def _sea(w: Workshop) -> np.ndarray:
    count = max(1, round(w.length * (0.05 + 0.2 * w.density)))
    places = (np.arange(count) + w.rng.uniform(-0.25, 0.25, count)) * w.length / count
    data = w.noise(lambda f: _under(400, 0.8)(f) * _over(50, 1)(f)) * (0.15 + 0.35 * w.body)
    swell, foam = np.zeros(w.n), np.zeros((w.n, 2))
    period = w.length / count
    for place in places:
        since = (w.t - place) % w.length
        rise = np.minimum(1, since / (0.35 * period)) ** 2
        fall = np.exp(-np.maximum(0, since - 0.35 * period) / (0.28 * period))
        # La vague d'après commence avant que celle-ci s'éteigne ; au bout du cercle, plus rien.
        wave = rise * fall * w.rng.uniform(0.6, 1)
        side = w.rng.uniform(-0.6, 0.6)
        swell = np.maximum(swell, wave)
        foam += _panned(wave, side) * 0.5

    def gain(t, f):
        force = np.interp(t, w.t, swell)
        return _under(250 + (1200 + 7000 * w.bright) * force**1.5, 0.9)(f)

    data = data * (0.25 + 0.75 * swell)[:, None] + w.moving(w.hiss(), gain) * foam * 5
    w.peak = -26
    return data


@_maker
def _fire(w: Workshop) -> np.ndarray:
    breath = w.noise(_band(180, 1.3)) * (1 + 0.45 * w.drift(5, 2)) * (0.1 + 0.5 * w.body)
    air = w.noise(_over(2500, 0.7)) * 0.05

    def snap(_index):
        t = _time(w.rng.uniform(0.001, 0.012))
        tone = w.rng.uniform(900, 5000) * (0.5 + w.bright)
        wave = w.rng.standard_normal(len(t)) * np.cos(_TAU * tone * t)
        return wave * _fall(t, t[-1], 0.0002) * w.rng.pareto(2.2) * 0.4

    places = w.moments(6 + 60 * w.density**1.5)
    bursts = w.rng.uniform(0, w.length, max(1, round(w.length * 0.6 * w.density)))
    near = w.rng.choice(bursts, len(places) // 2) + w.rng.exponential(0.08, len(places) // 2)
    places = np.concatenate([places, near % w.length])
    w.peak = -28
    return breath + air + np.clip(w.scatter(places, snap, 0.5), -4, 4)


@_maker
def _night(w: Workshop) -> np.ndarray:
    data = w.noise(_band(300, 1.6)) * 0.04 * w.body + w.noise(_band(4000, 0.8)) * 0.015 * w.body
    for _index in range(2 + round(8 * w.density)):
        tone = w.rng.uniform(3300, 5200) * w.ratio
        rate = w.whole(w.rng.uniform(1.4, 3.2))  # stridulations par seconde
        pulses, far = w.rng.integers(3, 6), w.rng.uniform(0.15, 1)
        turn = (w.t * rate + w.rng.random()) % 1
        inside = turn / 0.45 * pulses
        chirp = np.where(turn < 0.45, np.sin(np.pi * (inside % 1)) ** 1.5, 0)
        wave = w.sine(tone) * chirp * (0.7 + 0.3 * w.drift(0.2))
        data += _panned(wave, w.rng.uniform(-1, 1)) * far**2 * 0.5
    w.peak = -30
    return w.placed(data)


@_maker
def _birds(w: Workshop) -> np.ndarray:
    data = w.noise(_band(500, 1.8)) * 0.05 * w.body + w.noise(_band(3500, 1)) * 0.02 * w.body
    singers = []
    for _ in range(4):  # chacun a sa voix et sa phrase
        notes = []
        for _ in range(w.rng.integers(2, 7)):
            t = _time(w.rng.uniform(0.04, 0.16))
            base, slide = w.rng.uniform(2200, 5200) * w.ratio, w.rng.uniform(-0.6, 0.6)
            wobble = w.rng.choice([0, 0.05]) * np.sin(_TAU * w.rng.uniform(25, 45) * t)
            sung = base * 2 ** (slide * t / t[-1] + wobble)
            wave = np.sin(_TAU * np.cumsum(sung) / RATE) * np.abs(np.sin(np.pi * t / t[-1])) ** 0.8
            notes += [wave, np.zeros(int(w.rng.uniform(0.02, 0.09) * RATE))]
        singers.append((np.concatenate(notes), w.rng.uniform(-0.9, 0.9)))

    def song(_index):
        voice, side = singers[w.rng.integers(4)]
        return _panned(voice, side) * w.rng.uniform(0.15, 1) ** 1.5

    w.peak = -30
    return w.placed(data + w.scatter(w.moments(0.3 + 1.7 * w.density), song) * 0.5)


@_maker
def _cave(w: Workshop) -> np.ndarray:
    low = w.noise(_band(75, 0.9)) * (0.25 + 0.1 * w.drift(0.2, 2)) * w.body

    def drop(_index):
        t = _time(0.08)
        base = w.rng.uniform(700, 1900) * w.ratio
        wave = np.sin(_TAU * np.cumsum(base * (1 + 1.5 * t / t[-1])) / RATE)
        return wave * _fall(t, 0.07, 0.001) * w.rng.uniform(0.2, 1)

    w.peak = -32
    return w.placed(low + w.scatter(w.moments(0.1 + 2.4 * w.density**1.5), drop) * 0.8, "cave")


_MAINS = (50, 1), (100, 0.7), (150, 0.35), (250, 0.15)  # ronflement du courant


@_maker
def _room(w: Workshop) -> np.ndarray:
    air = w.noise(lambda f: (120 / (f + 120)) ** (1.4 - 0.9 * w.bright) * _over(30, 1)(f))
    hum = sum(w.sine(f, w.rng.random()) * g for f, g in _MAINS)
    w.peak = -50  # à peine audible, comme dans une vraie prise
    return air * 0.3 + _both(hum) * 0.6 * w.body**1.5


@_maker
def _engine(w: Workshop) -> np.ndarray:
    base = 42 * w.ratio * (1 + 0.012 * w.drift(0.5))
    data = np.zeros((w.n, 2))
    for step in range(1, 13):
        force = step ** -(0.5 + 1.2 * w.body) * w.rng.uniform(0.4, 1)
        data += _panned(w.sine(base * step, w.rng.random()) * force, w.rng.uniform(-0.4, 0.4))
    throb = 1 + w.rough * 0.7 * w.sine(base / 2)
    air = w.noise(_band(1400 * w.ratio, 1.2)) * 0.12 * w.bright
    low = w.noise(_band(110 * w.ratio, 0.8)) * 0.12
    data = _warm((data * 0.4 + low + air) * throb[:, None] * 0.5, 0.2 + 0.4 * w.rough)
    w.peak = -24
    return w.placed(data, "room")


# --- Résultat


def make(path: str) -> np.ndarray:
    """Le son de cette recette : (échantillons, 2)."""
    kind, settings = read_recipe(path)
    work = Workshop(kind, settings)
    data = MAKERS[kind](work)
    data = data - data.mean(axis=0)
    if work.loops:
        level = np.sqrt((data**2).mean()) + 1e-9
        data = data * (10 ** (work.peak / 20) / level)
        top = np.abs(data).max()
        if top > 0.8:  # seules les pointes sont retenues, et la boucle reste juste
            data = np.where(np.abs(data) > 0.5, np.sign(data) * _knee(np.abs(data)), data)
    else:
        end = min(work.n // 8, RATE // 50)
        data[-end:] *= np.linspace(1, 0, end)[:, None]
        start = 48
        data[:start] *= np.linspace(0, 1, start)[:, None]
        data = data * (10 ** (work.peak / 20) / (np.abs(data).max() + 1e-9))
    return data.astype(np.float32)


def _knee(level: np.ndarray) -> np.ndarray:
    return 0.5 + 0.35 * np.tanh((level - 0.5) / 0.35)


def stored(path: str) -> str:
    """Fichier où se lit ce son, fabriqué au premier appel."""
    from ..speech.transcript import data_folder

    try:
        kind, settings = read_recipe(path)
    except ValueError as error:  # comme un fichier illisible
        raise OSError(str(error)) from error
    parts = (_VERSION, recipe(kind, **settings))
    name = hashlib.sha256(repr(parts).encode()).hexdigest()[:32]
    folder = data_folder() / "sounds"
    target = folder / f"{name}.wav"
    if target.exists():
        return str(target)
    folder.mkdir(parents=True, exist_ok=True)
    with _LOCK:  # la lecture et la forme d'onde le demandent souvent ensemble
        if not target.exists():
            _write(target, make(path))
            _tidy(folder)
    return str(target)


def _write(target: Path, data: np.ndarray) -> None:
    partial = target.with_suffix(f".{secrets.token_hex(4)}.part")
    size = data.nbytes
    head = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + size, b"WAVE", b"fmt ", 16, 3, 2, RATE,
                       RATE * 8, 8, 32, b"data", size)  # fmt: skip
    try:
        with open(partial, "wb") as file:
            file.write(head)
            file.write(data.tobytes())
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)


def _tidy(folder: Path) -> None:
    files = sorted(folder.glob("*.wav"), key=lambda f: f.stat().st_mtime, reverse=True)
    for file in files[_KEPT:]:
        try:
            file.unlink()
        except OSError:  # encore ouvert, ou déjà parti
            pass
