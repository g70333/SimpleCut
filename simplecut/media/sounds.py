"""Effets sonores : voir le catalogue de `core.sounds`.

Comme pour `treatment`, rien ne dépend de ce qui a été lu avant : le même instant donne toujours le
même son. Une réverbération relit donc ce qui la précède, et une oscillation se compte depuis le
début du clip. Chaque effet calcule des morceaux d'une grille fixe et garde les derniers.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Callable
from functools import lru_cache

import av
import numpy as np

from ..core.curve import curve
from ..core.model import Sound
from .loudness import limited
from .source import SAMPLE_RATE, AudioReader
from .surround import SUB, full, sides, toward

Get = Callable[[int, int], np.ndarray]  # premier échantillon, nombre
Curve = Callable[[np.ndarray], np.ndarray]  # valeur d'un réglage animé, à ces échantillons

CHUNK = 8192  # 170 ms
_KEPT = 10  # morceaux gardés par effet
_LONGEST = 12 * SAMPLE_RATE  # résonance la plus longue
_MARGIN = 0.05  # secondes gardées après la fin, pour les effets qui débordent un peu
_WIDTH = 0.0875  # rayon d'une tête, en mètres
_C = 343.0


def tail(sounds: tuple[Sound, ...]) -> float:
    """Secondes pendant lesquelles ces effets s'entendent encore après la fin du son."""
    longest = _LONGEST / SAMPLE_RATE
    total = 0.0
    for sound in sounds:
        if not sound.on:
            continue
        total += _MARGIN
        if sound.kind == "reverb":
            total += sound.size + sound.time
        elif sound.kind == "echo":
            total += sound.time * _repeats(sound.time, sound.feedback)
        elif sound.kind == "place":
            total += longest
    return min(longest, total)


class Rack:
    """Une suite d'effets. L'appelant dit d'où vient le son à chaque lecture."""

    def __init__(self):
        self._stages: list[Stage] = []
        self._shape: tuple = ()
        self._state: object = None  # pour quel projet les morceaux gardés sont justes
        self._mixed = False

    def read(
        self,
        sounds: tuple[Sound, ...],
        curves: dict[str, Curve],
        get: Get,
        start: int,
        count: int,
        state: object = None,
        follows: bool = False,
        channels: int = 2,
    ) -> np.ndarray:
        """`channels` : voies que donne `get`. `state` change avec tout ce qui décide du son.
        `follows` : cette lecture prolonge la précédente, donc on garde ce qui résonne encore, même
        si un réglage vient de changer."""
        sounds = tuple(s for s in sounds if s.on)
        shape = channels, tuple((s.id, s.kind) for s in sounds)
        if shape != self._shape:
            self._shape, self._mixed = shape, False
            self._stages = [Stage(), *(_stage(s.kind)() for s in sounds)]
            for stage in self._stages:
                stage.channels = channels
        elif state is not self._state:
            self._mixed = True
        if self._mixed and not follows:
            self._mixed = False
            for stage in self._stages:
                stage.clear()
        self._state = state
        self._stages[0].get = get
        for before, stage, sound in zip(self._stages, self._stages[1:], sounds, strict=False):
            own = {n.partition(".")[2]: c for n, c in curves.items() if _owner(n) == sound.id}
            stage.get, stage.sound, stage.curves = before.read, sound, own
        return self._stages[-1].read(start, count)


def _stage(kind: str) -> type[Stage]:
    return _Sub if kind == TO_SUB.kind else STAGES[kind]


def _owner(name: str) -> int:
    head = name.partition(".")[0]
    return int(head[5:]) if head.startswith("sound") else 0


class Stage:
    """Un effet. Celui-ci ne change rien : il évite de relire deux fois la source."""

    channels = 2

    def __init__(self):
        self.get: Get
        self.sound: Sound
        self.curves: dict[str, Curve] = {}
        self._chunks: OrderedDict[int, np.ndarray] = OrderedDict()
        self._turns: tuple | None = None

    def clear(self) -> None:
        self._chunks.clear()

    def read(self, start: int, count: int) -> np.ndarray:
        parts = []
        for index in range(start // CHUNK, (start + count - 1) // CHUNK + 1):
            if index not in self._chunks:
                self._chunks[index] = self.make(index * CHUNK, CHUNK)
                while len(self._chunks) > _KEPT:
                    self._chunks.popitem(last=False)
            self._chunks.move_to_end(index)
            first = index * CHUNK
            parts.append(self._chunks[index][max(0, start - first) : start + count - first])
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def make(self, start: int, count: int) -> np.ndarray:
        return self.get(start, count)

    def at(self, name: str, places: np.ndarray):
        """Valeur d'un réglage à ces échantillons : un nombre s'il n'est pas animé."""
        found = self.curves.get(name)
        return found(places) if found else getattr(self.sound, name)

    def along(self, name: str, start: int, count: int):
        """La même chose pour des échantillons qui se suivent, à multiplier par du son."""
        if name not in self.curves:
            return getattr(self.sound, name)
        return self.at(name, np.arange(start, start + count))[:, None].astype(np.float32)

    def mixed(self, dry: np.ndarray, wet: np.ndarray, start: int) -> np.ndarray:
        """Le son transformé remplace peu à peu l'autre."""
        mix = self.along("mix", start, len(dry))
        return wet if isinstance(mix, float | int) and mix == 1 else dry + (wet - dry) * mix

    def added(self, dry: np.ndarray, wet: np.ndarray, start: int) -> np.ndarray:
        """Le son transformé s'ajoute à l'autre, entier jusqu'à la moitié du dosage."""
        mix = self.along("mix", start, len(dry))
        both = dry * np.minimum(1, 2 - 2 * mix) + wet * np.minimum(1, 2 * mix)
        return both.astype(np.float32)

    def boost(self, start: int, count: int):
        return 10 ** (self.along("gain", start, count) / 20)

    def turns(self, name: str, places: np.ndarray) -> np.ndarray:
        """Tours faits depuis le début par une oscillation de cette fréquence."""
        found = self.curves.get(name)
        if not found:
            return places * (getattr(self.sound, name) / SAMPLE_RATE)
        # Une fréquence animée : on additionne tout le chemin, une fois pour toutes.
        step, last = 480, int(max(places[-1], 0)) // 480 + 2
        if self._turns is None or self._turns[0] != self._key(name) or len(self._turns[1]) < last:
            values = found(np.arange(2 * last) * step) * (step / SAMPLE_RATE)
            self._turns = self._key(name), np.concatenate([[0], np.cumsum(values)])
        return np.interp(places, np.arange(len(self._turns[1])) * step, self._turns[1])

    def _key(self, name: str) -> object:
        return getattr(self.curves[name], "key", self.curves[name])


# --- Outils


def _repeats(time: float, feedback: float) -> int:
    """Répétitions audibles d'un écho."""
    if feedback <= 0 or time <= 0:
        return 1
    return min(200, 1 + int(np.log(0.001) / np.log(feedback)))


def _mono(data: np.ndarray) -> np.ndarray:
    if data.shape[1] > SUB:
        data = data[:, full(data.shape[1])]
    return data.mean(axis=1, keepdims=True)


def _sided(channels: int) -> np.ndarray:
    """Place de chaque voie entre la gauche, 0, et la droite, 1."""
    return (sides(channels) + 1) / 2


def delayed(get: Get, start: int, count: int, delay: np.ndarray) -> np.ndarray:
    """Le son lu en retard, de `delay` échantillons, un par voie ou le même pour les deux."""
    delay = delay.reshape(count, -1)
    low, high = int(np.floor(delay.min())), int(np.ceil(delay.max()))
    first = start - high - 2
    data = get(first, count + high - low + 5)
    delay = np.broadcast_to(delay, (count, data.shape[1]))
    spots = (np.arange(count)[:, None] + (start - first)) - delay
    whole = np.floor(spots).astype(np.int64)
    part = (spots - whole).astype(np.float32)
    side = np.arange(data.shape[1])[None]
    a, b, c, d = (data[whole + i, side] for i in (-1, 0, 1, 2))
    # Hermite : bien moins d'aigus perdus qu'en reliant deux échantillons.
    slope, after = (c - a) / 2, (d - b) / 2
    p2, p3 = 3 * (c - b) - 2 * slope - after, 2 * (b - c) + slope + after
    return ((p3 * part + p2) * part + slope) * part + b


@lru_cache(maxsize=8)
def _window(size: int) -> np.ndarray:
    return np.sqrt(np.hanning(size + 1)[:-1]).astype(np.float32)[:, None]


@lru_cache(maxsize=8)
def _bins(size: int) -> np.ndarray:
    return np.maximum(np.fft.rfftfreq(size, 1 / SAMPLE_RATE), 1)


def _frames(start: int, count: int, size: int) -> tuple[int, int]:
    """Images de la grille, à moitié recouvertes quatre fois, qui touchent ce passage."""
    hop = size // 4
    return (start - size) // hop + 1, (start + count - 1) // hop + 1


def spectral(get: Get, start: int, count: int, size: int, change) -> np.ndarray:
    """Transforme le spectre de chaque image. `change` reçoit les spectres (image, fréquence, voie)
    et le milieu de chaque image, en échantillons."""
    hop, window = size // 4, _window(size)
    first, last = _frames(start, count, size)
    data = get(first * hop, (last - first - 1) * hop + size)
    rows = np.arange(last - first)[:, None] * hop + np.arange(size)
    spectra = np.fft.rfft(data[rows] * window, axis=1)
    middles = (np.arange(first, last) * hop) + size // 2
    pieces = np.fft.irfft(change(spectra, middles), size, axis=1) * (window / 2)
    output = np.zeros(((last - first - 1) * hop + size, pieces.shape[2]), np.float32)
    for index, piece in enumerate(pieces):
        output[index * hop : index * hop + size] += piece
    return output[start - first * hop :][:count]


def _column(value) -> np.ndarray:
    """Une valeur par image, prête à croiser les fréquences."""
    return np.reshape(value, (-1, 1))


def _random(start: int, count: int, seed: int, make) -> np.ndarray:
    """Hasard qui ne dépend que de l'endroit. `make(rng)` donne un morceau entier de la grille."""
    first, last = start // CHUNK, (start + count - 1) // CHUNK
    parts = [make(np.random.default_rng((seed, i + 2**31))) for i in range(first, last + 1)]
    return np.concatenate(parts)[start - first * CHUNK :][:count]


# --- Résonances


class _Resonance(Stage):
    """Convolution par une résonance, coupée en morceaux : les plus vieux coûtent peu."""

    def __init__(self):
        super().__init__()
        self._heard: dict[int, np.ndarray | None] = {}

    def clear(self) -> None:
        super().clear()
        self._heard.clear()

    def response(self) -> np.ndarray | None:
        """Morceaux du spectre de la résonance, ou rien si elle manque."""
        raise NotImplementedError

    def feed(self, data: np.ndarray) -> np.ndarray:
        """Ce qui entre dans le lieu. Autour de l'auditeur, il répond de partout."""
        if self.channels == 2:
            return data
        speakers = full(self.channels)
        fed = np.zeros_like(data)
        fed[:, speakers] = _mono(data) * np.float32(np.sqrt(len(speakers)))
        return fed

    def wet(self, start: int, count: int) -> np.ndarray:
        parts, index = self.response(), start // CHUNK
        if parts is None:
            return np.zeros((count, self.channels), np.float32)
        total = np.zeros((CHUNK + 1, self.channels), np.complex64)
        for old in range(index - len(parts) + 1, index + 1):
            if old not in self._heard:
                data = self.feed(self.get((old - 1) * CHUNK, 2 * CHUNK))
                spectrum = np.fft.rfft(data, axis=0).astype(np.complex64) if data.any() else None
                self._heard[old] = spectrum
            if self._heard[old] is not None:
                total += self._heard[old] * parts[index - old]
        for old in [i for i in self._heard if not index - 80 <= i <= index + 1]:
            del self._heard[old]
        return np.fft.irfft(total, 2 * CHUNK, axis=0)[CHUNK:].astype(np.float32)

    def make(self, start: int, count: int) -> np.ndarray:
        return self.added(self.get(start, count), self.wet(start, count), start)


def _split(response: np.ndarray) -> np.ndarray:
    count = -(-len(response) // CHUNK)
    padded = np.zeros((count * CHUNK, response.shape[1]), np.float32)
    padded[: len(response)] = response
    blocks = padded.reshape(count, CHUNK, -1)
    return np.fft.rfft(blocks, 2 * CHUNK, axis=1).astype(np.complex64)


# Premiers échos : combien, sur combien de secondes, et leur force. Puis la montée du reste, et ce
# que gardent les graves et les aigus.
_ROOMS = {
    "room": (10, 0.025, 0.9, 0.003, 0.8, 0.75),
    "hall": (14, 0.080, 0.5, 0.025, 1.15, 0.55),
    "plate": (0, 0.0, 0.0, 0.001, 0.7, 1.0),
    "cave": (9, 0.160, 1.0, 0.050, 1.3, 0.3),
}


@lru_cache(maxsize=12)
def _room(mode: str, size: float, time: float, damp: float, channels: int) -> np.ndarray:
    recoil = np.zeros((int(time * SAMPLE_RATE), channels))
    return _split(np.concatenate([recoil, resonance(mode, size, damp, channels)])[:_LONGEST])


def resonance(mode: str, size: float, damp: float, channels: int = 2) -> np.ndarray:
    """Un lieu inventé : quelques échos nets, puis un bruit où les aigus meurent d'abord."""
    number, spread, strength, rise, low, high = _ROOMS[mode]
    count = min(_LONGEST, int((size + 0.02) * SAMPLE_RATE))
    rng = np.random.default_rng(7)
    places = np.arange(count) / SAMPLE_RATE
    noise = np.fft.rfft(rng.standard_normal((count, channels)), axis=0)
    octaves = np.log2(np.maximum(np.fft.rfftfreq(count, 1 / SAMPLE_RATE), 1) / 1000)
    sound = np.zeros((count, channels))
    centers = np.arange(-4, 5)  # de 62 Hz à 16 kHz
    for center in centers:
        distance = np.abs(octaves - center)
        if center in (centers[0], centers[-1]):  # les bouts prennent tout ce qui dépasse
            distance = np.where((octaves - center) * center > 0, 0, distance)
        band = np.cos(np.clip(distance, 0, 1) * np.pi / 2)
        part = (center + 4) / 8
        level = low + (high - low) * part
        length = size * level * (1 - 0.85 * damp * part**1.5)
        fall = np.exp(-6.91 * places / max(0.03, length))
        color = 10 ** (-damp * 9 * part / 20)
        sound += np.fft.irfft(noise * band[:, None], count, axis=0) * (fall * color)[:, None]
    sound *= np.minimum(1, places / rise)[:, None]
    if number:
        scale = spread * np.clip(size / 2, 0.4, 2)
        energy = np.sqrt((sound**2).sum(axis=0).mean())
        for index in range(number):
            at = scale * (0.08 + (index + rng.random()) / number)
            place = int(at * SAMPLE_RATE)
            if place + 40 < count:
                pulse = np.hanning(int(4 + 36 * damp * at / scale) + 2)[1:-1]
                force = strength * energy * 0.45 * (1 - 0.8 * at / scale / 1.1) / pulse.sum()
                turn = rng.random()
                if channels == 2:
                    turn = turn * np.pi / 2
                    where = np.array([np.cos(turn), np.sin(turn)])
                else:
                    where = toward(turn * 360, channels)[0]
                where = where * rng.choice([-1, 1])
                sound[place : place + len(pulse)] += force * pulse[:, None] * where
    end = min(count, SAMPLE_RATE // 50)
    sound[-end:] *= np.linspace(1, 0, end)[:, None]
    if channels > SUB:
        sound[:, SUB] = 0
    return sound / np.sqrt((sound**2).sum(axis=0).mean())


class _Reverb(_Resonance):
    def response(self) -> np.ndarray:
        s = self.sound
        return _room(s.mode or "room", round(s.size, 2), round(s.time, 3), round(s.damp, 2),
                     self.channels)  # fmt: skip

    def make(self, start: int, count: int) -> np.ndarray:
        wet = _widened(self.wet(start, count), self.along("width", start, count))
        return self.added(self.get(start, count), wet, start)


def _widened(data: np.ndarray, width) -> np.ndarray:
    middle = _mono(data)
    wide = middle + (data - middle) * width
    if data.shape[1] > SUB:
        wide[:, SUB] = data[:, SUB]
    return wide


@lru_cache(maxsize=12)
def _taps(time: float, feedback: float, damp: float, width: float, channels: int) -> np.ndarray:
    """Chaque répétition perd un peu plus d'aigus, et passe d'un côté à l'autre."""
    step, number = max(1, round(time * SAMPLE_RATE)), _repeats(time, feedback)
    number = min(number, max(1, _LONGEST // step))
    side = 512
    response = np.zeros((side + number * step + side, channels))
    lost = 1 / np.sqrt(1 + (_bins(2 * side) / (20000 * (1 - damp) ** 2 + 700)) ** 2)
    for index in range(1, number + 1):
        pulse = np.fft.fftshift(np.fft.irfft(lost**index, 2 * side)) * feedback ** (index - 1)
        lean = min(1, width) * (1 if index % 2 else -1)
        place = index * step
        response[place : place + 2 * side] += pulse[:, None] * np.minimum(
            1, 1 - lean * sides(channels)
        )
    return _split(response[side:])


class _Echo(_Resonance):
    def response(self) -> np.ndarray:
        s = self.sound
        return _taps(round(s.time, 4), round(s.feedback, 3), round(s.damp, 2), round(s.width, 2),
                     self.channels)  # fmt: skip

    def feed(self, data: np.ndarray) -> np.ndarray:
        """Un écho qui change de côté part du milieu."""
        lean = min(1, self.sound.width)
        return _widened(data, 1 - lean) if lean else data


@lru_cache(maxsize=6)
def _recorded(path: str, _date: float, channels: int) -> np.ndarray | None:
    reader = AudioReader(path, channels)
    try:
        data = reader.read(0, _LONGEST)
    finally:
        reader.close()
    loud = np.abs(data).max(axis=1)
    if not loud.any():
        return None
    heard = np.nonzero(loud > loud.max() * 1e-3)[0]
    data = data[heard[0] : heard[-1] + 1]
    if data.shape[1] < channels:  # un lieu enregistré en stéréo répond derrière un peu plus tard
        around = np.zeros((len(data) + 700, channels), np.float32)
        for speaker in full(channels):
            late = 0 if speaker < 2 else 230 + 67 * (speaker - 2)
            around[late : late + len(data), speaker] = data[:, speaker % 2]
        data = around
    return _split(data / np.sqrt((data**2).sum(axis=0).mean()))


class _Place(_Resonance):
    def response(self) -> np.ndarray | None:
        path = self.sound.file
        try:
            return _recorded(path, os.path.getmtime(path), self.channels) if path else None
        except (av.error.FFmpegError, OSError, IndexError):
            return None

    def make(self, start: int, count: int) -> np.ndarray:
        dry = self.get(start, count)
        if self.response() is None:
            return dry
        return self.added(dry, self.wet(start, count) * self.boost(start, count), start)


# --- Espace


class _Around(Stage):
    def make(self, start: int, count: int) -> np.ndarray:
        if self.channels > 2:
            return self._placed(start, count)

        def heard(spectra, middles):
            turn = np.radians(np.reshape(self.at("angle", middles), (-1, 1, 1)))
            far = np.reshape(self.at("distance", middles), (-1, 1, 1))
            bins = _bins(1024)[None, :, None]
            # Angle entre la source et chaque oreille : la tête fait de l'ombre aux aigus.
            ears = np.array([-np.pi / 2, np.pi / 2])
            apart = np.degrees(np.abs((turn - ears + np.pi) % (2 * np.pi) - np.pi))
            alpha = 1.05 + 0.95 * np.cos(np.radians(np.minimum(apart, 180) * 1.2))
            ratio = bins / (_C / _WIDTH / (2 * np.pi)) / 2
            shadow = np.sqrt((1 + (alpha * ratio) ** 2) / (1 + ratio**2))
            behind = np.clip(-np.cos(turn), 0, 1)
            shadow = shadow / np.sqrt(1 + behind * (bins / 5000) ** 2)
            air = 1 / np.sqrt(1 + (far * bins / 3500) ** 2)
            return spectra.mean(axis=2, keepdims=True) * shadow * air / (1 + 4 * far) * 0.75

        def filtered(first: int, number: int) -> np.ndarray:
            return spectral(self.get, first, number, 1024, heard)

        turn = np.radians(self.along("angle", start, count) * np.ones((count, 1)))
        lean = np.arcsin(np.clip(np.sin(turn), -1, 1))
        lag = (_WIDTH / _C * SAMPLE_RATE) * (lean + np.sin(lean)) / 2
        return delayed(filtered, start, count, 32 + np.concatenate([lag, -lag], axis=1))

    def _placed(self, start: int, count: int) -> np.ndarray:
        """Avec de vraies enceintes, elles jouent là où est le son."""

        def heard(spectra, middles):
            far = np.reshape(self.at("distance", middles), (-1, 1, 1))
            bins = _bins(1024)[None, :, None]
            whole = spectra[:, :, full(self.channels)].sum(axis=2, keepdims=True) * np.sqrt(0.5)
            return whole / np.sqrt(1 + (far * bins / 3500) ** 2) / (1 + 4 * far)

        turn = np.ravel(self.along("angle", start, count) * np.ones((count, 1)))
        gains = toward(turn, self.channels).astype(np.float32)
        return spectral(self.get, start, count, 1024, heard) * gains


class _Stereo(Stage):
    def make(self, start: int, count: int) -> np.ndarray:
        return _widened(self.get(start, count), self.along("width", start, count))


# --- Fréquences


class _Equalizer(Stage):
    def make(self, start: int, count: int) -> np.ndarray:
        points = self.sound.curve
        if not points:
            return self.get(start, count) * self.boost(start, count)
        gain = equalizer(points, _bins(4096))[None, :, None]
        shaped = spectral(self.get, start, count, 4096, lambda spectra, _middles: spectra * gain)
        return shaped * self.boost(start, count)


def equalizer(points, frequencies: np.ndarray) -> np.ndarray:
    """Gain de chaque fréquence, pour une courbe de `Sound`."""
    places = np.log(np.maximum(frequencies, 1) / 20) / np.log(1000)
    return 10 ** ((curve(points, places) - 0.5) * 48 / 20)


def filter_gain(mode: str, cutoff, resonance, bins: np.ndarray) -> np.ndarray:
    """Gain de chaque fréquence, une ligne par image."""
    ratio, sharp = bins[None] / _column(cutoff), _column(resonance)
    if mode in ("band", "notch"):
        quality = 0.6 * 24**sharp
        band = ratio / quality / np.sqrt((1 - ratio**2) ** 2 + (ratio / quality) ** 2)
        return band**2 if mode == "band" else 1 - band
    if mode == "high":
        ratio = 1 / ratio
    square, first, second = (1 - ratio**2) ** 2, 0.54, 1.31 * (1 + 7 * sharp**1.5)
    return 1 / np.sqrt((square + (ratio / first) ** 2) * (square + (ratio / second) ** 2))


class _Filter(Stage):
    def make(self, start: int, count: int) -> np.ndarray:
        def change(spectra, middles):
            cutoff, sharp, mix = (self.at(n, middles) for n in ("cutoff", "resonance", "mix"))
            gain = filter_gain(self.sound.mode or "low", cutoff, sharp, _bins(2048))
            return spectra * (1 + (gain - 1) * _column(mix))[..., None]

        return spectral(self.get, start, count, 2048, change)


# --- Caractère


def _shape(mode: str, x: np.ndarray, force: np.ndarray) -> np.ndarray:
    if mode == "fold":
        return np.sin(x * force * 1.5)
    if mode == "clip":
        return np.clip(x * force, -1, 1)
    if mode == "tape":
        return x * force / np.sqrt(1 + (x * force) ** 2)
    return np.tanh(x * force + 0.25) - np.tanh(0.25)


class _Drive(Stage):
    def make(self, start: int, count: int) -> np.ndarray:
        # Quatre fois plus d'échantillons : les harmoniques créées ne se replient pas dans le grave.
        side, times = 512, 4
        data = self.get(start - side, count + 2 * side)
        size = len(data)
        ramp = np.minimum(1, np.arange(size) / (side / 2))
        faded = data * np.minimum(ramp, ramp[::-1])[:, None]
        spectrum = np.zeros((size * times // 2 + 1, data.shape[1]), np.complex128)
        half = size // 2 + 1
        spectrum[:half] = np.fft.rfft(faded, axis=0)
        fine = np.fft.irfft(spectrum, size * times, axis=0) * times
        force = self.along("drive", start - side, size) * np.ones((size, 1))
        force = 1 + 60 * np.repeat(force, times, axis=0) ** 2
        mode = self.sound.mode or "tube"
        level = np.abs(_shape(mode, 0.25, force))
        dirty = _shape(mode, fine, force) * (0.25 / np.maximum(level, 0.08))
        back = np.fft.rfft(dirty, axis=0)[:half] / times
        cutoff = 20000 * (1 - self.sound.damp) ** 2 + 900
        frequencies = np.fft.rfftfreq(size, 1 / SAMPLE_RATE)
        back /= np.sqrt(1 + (frequencies / cutoff) ** 4)[:, None] if self.sound.damp else 1
        wet = np.fft.irfft(back, size, axis=0)[side:-side].astype(np.float32)
        dry = data[side:-side]
        return self.mixed(dry, wet * self.boost(start, count), start)


class _Crush(Stage):
    def make(self, start: int, count: int) -> np.ndarray:
        places = np.arange(start, start + count)
        hold = SAMPLE_RATE / (2 * float(np.mean(self.at("cutoff", places[:1]))))
        reach = int(hold) + 2
        data = self.get(start - reach, count + reach)
        dry = data[reach:]
        if hold > 1:
            kept = np.floor(np.floor(places / hold) * hold).astype(np.int64)
            held = data[kept - (start - reach)]
        else:
            held = dry
        steps = 2 ** (self.along("bits", start, count) - 1)
        return self.mixed(dry, (np.round(held * steps) / steps).astype(np.float32), start)


class _Ring(Stage):
    def make(self, start: int, count: int) -> np.ndarray:
        dry = self.get(start, count)
        turns = self.turns("cutoff", np.arange(start, start + count))
        wave = np.sin(2 * np.pi * turns).astype(np.float32)[:, None]
        return self.mixed(dry, dry * wave * 1.4, start)


def saw(turns: np.ndarray, step: np.ndarray | float) -> np.ndarray:
    """Dents de scie, aux coins adoucis pour ne pas siffler. `step` : tours par échantillon."""
    part = turns % 1
    wave = 2 * part - 1
    low, high = part < step, part > 1 - step
    near = part / step
    wave -= np.where(low, 2 * near - near**2 - 1, 0)
    near = (part - 1) / step
    return wave - np.where(high, near**2 + 2 * near + 1, 0)


@lru_cache(maxsize=1)
def _bands() -> np.ndarray:
    """Bandes du vocodeur, qui se recouvrent : une ligne par bande."""
    places = np.log(_bins(2048) / 80) / np.log(12000 / 80) * 27
    near = 1 - np.abs(places[None] - np.arange(28)[:, None])
    return np.clip(near, 0, 1).astype(np.float32)


def _banded(spectra: np.ndarray, bands: np.ndarray) -> np.ndarray:
    """Énergie de chaque bande : (image, voie, bande)."""
    return (spectra.real**2 + spectra.imag**2).astype(np.float32).swapaxes(1, 2) @ bands.T


class _Vocoder(Stage):
    def make(self, start: int, count: int) -> np.ndarray:
        def carrier(first: int, number: int) -> np.ndarray:
            if self.sound.mode == "noise":
                noise = _random(first, number, 3, lambda rng: rng.standard_normal((CHUNK, 1)))
                return noise * 0.3
            places = np.arange(first, first + number)
            turns = self.turns("cutoff", places)
            step = self.at("cutoff", places) / SAMPLE_RATE
            notes = (1, 1.26, 1.498, 2) if self.sound.mode == "choir" else (1, 1.004)
            wave = sum(saw(turns * n + 0.37 * i, step * n) for i, n in enumerate(notes))
            return wave[:, None] / len(notes)

        bands = _bands()

        def change(spectra, middles):
            tone: list[np.ndarray] = []
            spectral(carrier, start, count, 2048, lambda s, _m: tone.append(s) or s)
            speech, own = _banded(spectra, bands), _banded(tone[0], bands)
            gains = np.sqrt(speech / (own + own.mean(axis=2, keepdims=True) * 0.02 + 1e-9))
            return tone[0] * (gains @ bands).swapaxes(1, 2)

        wet = spectral(self.get, start, count, 2048, change)
        return self.mixed(self.get(start, count), wet, start)


class _Vinyl(Stage):
    def make(self, start: int, count: int) -> np.ndarray:
        places = np.arange(start, start + count) / SAMPLE_RATE
        float_ = self.along("resonance", start, count) * np.ones((count, 1))
        turn = np.sin(2 * np.pi * 0.555 * places) + 0.25 * np.sin(2 * np.pi * 4.1 * places + 1)
        delay = float_[:, 0] * 0.004 * SAMPLE_RATE * (1.25 + turn)
        data = delayed(self.get, start, count, delay) if self.sound.resonance else (
            self.get(start, count)
        )  # fmt: skip
        noise = _random(start - 64, count + 64, 11, _dust)
        hiss = np.stack([np.convolve(noise[:, i], _SOFT, "valid") for i in (0, 1)], axis=1)
        hiss = hiss[-count:] * self.along("drive", start, count) * 0.05
        clicks = noise[64:, 2:] * self.along("depth", start, count) * 0.5
        data = np.array(data, np.float32)
        data[:, :2] += (hiss + clicks).astype(np.float32)
        return data


_SOFT = np.hanning(14)[1:-1] / np.sqrt((np.hanning(14)[1:-1] ** 2).sum())


def _dust(rng) -> np.ndarray:
    """Souffle sur deux voies, puis craquements sur deux voies."""
    data = np.zeros((CHUNK, 4))
    data[:, :2] = rng.standard_normal((CHUNK, 2))
    for _ in range(rng.poisson(2.2)):
        place, length = rng.integers(CHUNK - 80), int(rng.integers(6, 60))
        force = min(1, 0.06 / (rng.random() + 0.04))
        pop = np.exp(-np.arange(length) / (length / 5)) * rng.uniform(-1, 1, length) * force
        data[place : place + length, 2:] += pop[:, None] * rng.uniform(0.5, 1, 2)
    return data


# --- Hauteur

_HOP = 960  # 20 ms
_SEARCH = 720  # jusqu'à 15 ms autour du bon endroit, pour raccorder deux grains
_RESTART = 256  # grains : la recherche repart de là, donc de n'importe quel endroit


class _Pitch(Stage):
    def __init__(self):
        super().__init__()
        self._places: dict[int, float] = {}  # endroit que lit chaque grain récent

    def clear(self) -> None:
        super().clear()
        self._places.clear()

    def make(self, start: int, count: int) -> np.ndarray:
        dry = self.get(start, count)
        s = self.sound
        still = s.semitones == 0 and "semitones" not in self.curves
        shifted = self.get if still else self._shifted
        same = "semitones" not in self.curves and abs(s.formant - s.semitones) < 0.01
        wet = shifted(start, count) if same else self._voiced(shifted, start, count)
        return self.mixed(dry, wet, start)

    def _ratio(self, place: int) -> float:
        return float(2 ** (np.ravel(self.at("semitones", np.array([place])))[0] / 12))

    def _shifted(self, start: int, count: int) -> np.ndarray:
        first, last = start // _HOP, (start + count - 1) // _HOP + 1
        window = np.hanning(2 * _HOP + 1)[:-1].astype(np.float32)[:, None]
        output = np.zeros(((last - first + 2) * _HOP, self.channels), np.float32)
        for grain in range(first, last + 1):  # chacun s'étale autour de son milieu
            place, ratio = self._place(grain), self._ratio(grain * _HOP)
            spots = place + ratio * np.arange(-_HOP, _HOP)
            low = int(np.floor(spots[0]))
            data = self.get(low, int(spots[-1]) - low + 3)
            whole = np.floor(spots).astype(np.int64)
            part = (spots - whole).astype(np.float32)[:, None]
            piece = data[whole - low] * (1 - part) + data[whole - low + 1] * part
            at = (grain - first) * _HOP
            output[at : at + 2 * _HOP] += piece * window
        return output[start - (first - 1) * _HOP :][:count]

    def _place(self, grain: int) -> float:
        """Endroit de la source au milieu de ce grain, calé pour prolonger le précédent."""
        begin = grain // _RESTART * _RESTART
        known = max((n for n in self._places if begin <= n <= grain), default=None)
        if known is None:
            known, self._places[begin] = begin, float(begin * _HOP)
        for number in range(known + 1, grain + 1):
            self._places[number] = self._next(number, self._places[number - 1])
        for old in [n for n in self._places if n < grain - 40]:
            del self._places[old]
        return self._places[grain]

    def _next(self, grain: int, place: float) -> float:
        wanted = round(place + self._ratio((grain - 1) * _HOP) * _HOP)
        target, side = grain * _HOP, _HOP // 2
        model = _mono(self.get(wanted - side, 2 * side))[::4, 0]
        area = _mono(self.get(target - _SEARCH - side, 2 * _SEARCH + 2 * side))[::4, 0]
        score = np.correlate(area, model, "valid")
        energy = np.convolve(area * area, np.ones(len(model), np.float32), "valid")
        score = score / np.sqrt(energy + 1e-6)
        score = score * (1 - 0.1 * np.abs(np.linspace(-1, 1, len(score))))
        return float(target - _SEARCH + 4 * int(np.argmax(score)))

    def _voiced(self, shifted: Get, start: int, count: int) -> np.ndarray:
        """Rend à la voix son timbre d'origine, ou celui d'un corps plus petit ou plus grand."""
        size = 2048

        def change(spectra, middles):
            power = np.log(np.abs(spectra).mean(axis=2) + 1e-7)
            slow = np.fft.irfft(power, axis=1)
            slow[:, 40:-39] = 0  # il ne reste que la forme générale du spectre
            shape = np.fft.rfft(slow, axis=1).real
            move = _column(self.at("semitones", middles)) - _column(self.at("formant", middles))
            places = np.arange(shape.shape[1])[None] * 2 ** (move / 12)
            low = np.minimum(places.astype(np.int64), shape.shape[1] - 2)
            part = np.clip(places - low, 0, 1)
            rows = np.arange(len(shape))[:, None]
            wanted = shape[rows, low] * (1 - part) + shape[rows, low + 1] * part
            return spectra * np.exp(np.clip(wanted - shape, -3, 2.3))[..., None]

        return spectral(shifted, start, count, size, change)


# --- Mouvement


class _Sway(Stage):
    """Copies du son dont le retard ondule."""

    def wave(self, start: int, count: int, shift: float) -> np.ndarray:
        places = np.arange(start, start + count)
        return np.sin(2 * np.pi * (places * (self.sound.rate / SAMPLE_RATE) + shift))

    def depth(self, start: int, count: int) -> np.ndarray:
        return (self.along("depth", start, count) * np.ones((count, 1)))[:, 0]


class _Chorus(_Sway):
    def make(self, start: int, count: int) -> np.ndarray:
        wet, depth = 0, self.depth(start, count)
        apart = 0.25 * min(1, self.sound.width)
        for index in range(3):
            base = 0.011 + 0.006 * index
            delays = [
                base + 0.005 * depth * self.wave(start, count, index / 3 + side * apart)
                for side in _sided(self.channels)
            ]
            wet = wet + delayed(self.get, start, count, np.stack(delays, axis=1) * SAMPLE_RATE)
        return self.added(self.get(start, count), wet * 0.6, start)


class _Flanger(_Sway):
    def make(self, start: int, count: int) -> np.ndarray:
        delay = 0.0004 + 0.0055 * self.depth(start, count) * (0.5 + self.wave(start, count, 0) / 2)
        wet, back = 0, min(0.85, self.sound.feedback)
        for turn in range(1, 9):
            force = back ** (turn - 1)
            if force < 0.03:
                break
            wet = wet + delayed(self.get, start, count, delay * turn * SAMPLE_RATE) * force
        return self.added(self.get(start, count), wet, start)


class _Phaser(_Sway):
    def make(self, start: int, count: int) -> np.ndarray:
        def change(spectra, middles):
            wave = np.sin(2 * np.pi * middles * self.sound.rate / SAMPLE_RATE)
            center = _column(900 * 4.5 ** (wave * self.at("depth", middles)))
            turn = np.exp(-6j * np.arctan(_bins(2048)[None] / center))
            back = 0.8 * _column(self.at("resonance", middles))
            passed = turn * (1 - back) / (1 - back * turn)
            mix = _column(self.at("mix", middles)) / 2
            return spectra * np.abs(1 - mix + passed * mix)[..., None]

        return spectral(self.get, start, count, 2048, change)


class _Vibrato(_Sway):
    def make(self, start: int, count: int) -> np.ndarray:
        most = min(0.2, 0.122 / (2 * np.pi * self.sound.rate))  # deux demi-tons au plus
        delay = most * self.depth(start, count) * (1 + self.wave(start, count, 0))
        return delayed(self.get, start, count, delay * SAMPLE_RATE).astype(np.float32)


class _Tremolo(_Sway):
    def make(self, start: int, count: int) -> np.ndarray:
        part = (np.arange(start, start + count) * (self.sound.rate / SAMPLE_RATE)) % 1
        if self.sound.mode == "square":
            edge = min(0.2, 0.003 * self.sound.rate)  # 3 ms : haché, mais sans claquement
            level = np.clip(np.minimum(part, 0.5 - part) / edge, 0, 1)
        elif self.sound.mode == "fall":
            edge = min(0.2, 0.003 * self.sound.rate)
            level = np.exp(-5 * part) * np.minimum(1, part / edge)
        else:
            level = 0.5 + 0.5 * np.cos(2 * np.pi * part)
        gain = 1 - self.depth(start, count) * (1 - level)
        return self.get(start, count) * gain[:, None].astype(np.float32)


class _Autopan(_Sway):
    def make(self, start: int, count: int) -> np.ndarray:
        turn = (1 + self.depth(start, count) * self.wave(start, count, 0)) * np.pi / 4
        left, right = np.cos(turn) * np.sqrt(2), np.sin(turn) * np.sqrt(2)
        gains = [(np.ones(count), right, left)[int(side)] for side in sides(self.channels)]
        return self.get(start, count) * np.stack(gains, axis=1).astype(np.float32)


# --- Dynamique

_STEP = 48  # le niveau se règle chaque milliseconde


class _Level(Stage):
    """Gain qui suit le niveau du son, calculé chaque milliseconde."""

    def peaks(self, first: int, last: int) -> np.ndarray:
        """Crête de chaque pas, en décibels."""
        data = np.abs(self.get(first * _STEP, (last - first) * _STEP)).max(axis=1)
        return 20 * np.log10(data.reshape(-1, _STEP).max(axis=1) + 1e-6)

    def applied(self, start: int, count: int, first: int, gain: np.ndarray) -> np.ndarray:
        """`gain` : un par pas à partir de `first`, en décibels."""
        places = (np.arange(len(gain)) + first + 0.5) * _STEP
        level = np.interp(np.arange(start, start + count), places, gain)
        return self.get(start, count) * (10 ** (level / 20))[:, None].astype(np.float32)


def _held(values: np.ndarray, release: float) -> np.ndarray:
    """Chaque valeur, ou une plus ancienne et plus haute, qui retombe en `release` secondes. Le
    début, qui n'a pas tout son passé, est retiré."""
    length = max(1, round(release * 1000 * 3))
    fall = np.exp(-np.arange(length)[::-1] / max(1.0, release * 1000 / 2)).astype(np.float32)
    past = np.lib.stride_tricks.sliding_window_view(values.astype(np.float32), length)
    return (past * fall).max(axis=1)


def _eased(values: np.ndarray, attack: float) -> np.ndarray:
    """Moyenne du passé récent : le réglage met `attack` secondes à venir."""
    length = max(1, round(attack * 1000 * 2))
    weights = np.exp(-np.arange(length) / max(0.5, attack * 1000 / 2))
    return np.convolve(values, weights / weights.sum(), "valid")


def _past(release: float, attack: float) -> int:
    return max(1, round(release * 1000 * 3)) + max(1, round(attack * 1000 * 2)) - 2


class _Compressor(_Level):
    def make(self, start: int, count: int) -> np.ndarray:
        s, past = self.sound, _past(self.sound.release, self.sound.attack)
        first, last = start // _STEP - 1, (start + count) // _STEP + 2
        over = self.peaks(first - past, last) - s.threshold
        bend = np.clip(over + 4, 0, 8) ** 2 / 16  # genou de 8 dB
        cut = (1 - 1 / s.ratio) * np.where(over > 4, over, bend)
        gain = -_eased(_held(cut, s.release), s.attack)
        wet = self.applied(start, count, first, gain) * self.boost(start, count)
        return self.mixed(self.get(start, count), wet, start)


class _Gate(_Level):
    def make(self, start: int, count: int) -> np.ndarray:
        s, past = self.sound, _past(self.sound.release, self.sound.attack)
        ahead = round(s.attack * 1000)  # s'ouvre juste avant le son, pour n'en rien couper
        first, last = start // _STEP - 1, (start + count) // _STEP + 2
        opened = (self.peaks(first - past + ahead, last + ahead) > s.threshold).astype(np.float32)
        gain = _eased(_held(opened, s.release), s.attack)
        return self.applied(start, count, first, -70 * (1 - np.minimum(1, gain * 1.05)))


class _Punch(_Level):
    def make(self, start: int, count: int) -> np.ndarray:
        first, last = start // _STEP - 1, (start + count) // _STEP + 2
        past = _past(0.3, 0.06)
        level = np.maximum(self.peaks(first - past, last), -70) + 70
        quick = _held(level, 0.02)[-(last - first) :]
        slow = _eased(_held(level, 0.02), 0.06)[-(last - first) :]
        long = _held(level, 0.3)[-(last - first) :]
        rise = np.clip((quick - slow) / 12, 0, 1)
        fall = np.clip((long - quick) / 12, 0, 1)
        gain = np.convolve(
            np.pad(self.sound.punch * rise + self.sound.sustain * fall, 1, "edge"),
            [0.25, 0.5, 0.25], "valid",
        )  # fmt: skip
        return self.applied(start, count, first, gain) * self.boost(start, count)


class _Limiter(Stage):
    def make(self, start: int, count: int) -> np.ndarray:
        ceiling = 10 ** (self.sound.threshold / 20)
        gained = lambda a, n: self.get(a, n) * self.boost(a, n)  # noqa: E731
        return limited(gained, start, count, 1.0, ceiling)


class _Sub(Stage):
    """Ajoute une voie : les graves du son, pour le caisson."""

    def make(self, start: int, count: int) -> np.ndarray:
        gain = 1 / np.sqrt(1 + (_bins(2048) / 110) ** 8)

        def low(spectra, _middles):
            whole = spectra[:, :, full(self.channels)].sum(axis=2, keepdims=True)
            return whole * gain[None, :, None] / 2

        lows = spectral(self.get, start, count, 2048, low)
        return np.concatenate([self.get(start, count), lows], axis=1).astype(np.float32)


TO_SUB = Sound(id=-1, kind="sub")  # hors du catalogue : le mixage l'ajoute de lui-même
RESONANT = ("reverb", "place")  # ceux qui répondent de tout autour de l'auditeur
STAGES: dict[str, type[Stage]] = {
    "reverb": _Reverb,
    "place": _Place,
    "echo": _Echo,
    "around": _Around,
    "stereo": _Stereo,
    "eq": _Equalizer,
    "filter": _Filter,
    "drive": _Drive,
    "crush": _Crush,
    "ring": _Ring,
    "vocoder": _Vocoder,
    "vinyl": _Vinyl,
    "pitch": _Pitch,
    "chorus": _Chorus,
    "flanger": _Flanger,
    "phaser": _Phaser,
    "vibrato": _Vibrato,
    "tremolo": _Tremolo,
    "autopan": _Autopan,
    "compressor": _Compressor,
    "gate": _Gate,
    "punch": _Punch,
    "limiter": _Limiter,
}
