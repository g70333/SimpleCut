"""Suit un élément d'une image à l'autre : sa place, sa taille et sa rotation.

Le motif entouré au départ est cherché autour de sa dernière place, puis calé au dixième de pixel.
On compare toujours au motif de départ tant qu'il se reconnaît, pour ne jamais dériver. Quand
l'élément change trop d'aspect, on compare à sa dernière vue sûre. S'il est caché, on l'attend, en
cherchant de plus en plus loin.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

SIDE = 1280  # taille de travail, au plus, du grand côté de l'image
_GRID = 48  # points du motif, au plus, sur son grand côté
_SURE, _LOST = 0.75, 0.55  # ressemblance qui suffit, et en dessous de laquelle rien n'est trouvé
_AWAY = 0.7  # ressemblance qu'il faut pour croire à un élément retrouvé après une absence
_SIZES = 0.05, 20.0


@dataclass(frozen=True, slots=True)
class Spot:
    """Place de l'élément, en pixels, taille par rapport au départ, et rotation en radians."""

    x: float
    y: float
    size: float = 1.0
    turn: float = 0.0
    seen: bool = True


class _Views:
    """Une image et ses réductions de moitié en moitié."""

    def __init__(self, image: np.ndarray):
        self._levels = [image.astype(np.float32)]

    def level(self, number: int) -> np.ndarray:
        while len(self._levels) <= number:
            image = self._levels[-1]
            if min(image.shape) < 32:
                break
            rows, columns = image.shape[0] // 2 * 2, image.shape[1] // 2 * 2
            image = image[:rows, :columns]
            self._levels.append(
                (image[::2, ::2] + image[1::2, ::2] + image[::2, 1::2] + image[1::2, 1::2]) / 4
            )
        return self._levels[min(number, len(self._levels) - 1)]

    def at(self, x: np.ndarray, y: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
        """Valeurs à ces places, pour des points écartés de `step` pixels, et si elles sont dans
        l'image."""
        wanted = max(0, int(math.log2(max(1.0, step))))
        image = self.level(wanted)
        shrink = self._levels[0].shape[1] // image.shape[1]
        x, y = (x + 0.5) / shrink - 0.5, (y + 0.5) / shrink - 0.5
        height, width = image.shape
        inside = (x >= 0) & (y >= 0) & (x <= width - 1) & (y <= height - 1)
        x, y = np.clip(x, 0, width - 1.001), np.clip(y, 0, height - 1.001)
        left, top = x.astype(np.int32), y.astype(np.int32)
        x, y = x - left, y - top
        flat, start = image.ravel(), top * width + left
        up = flat[start] * (1 - x) + flat[start + 1] * x
        down = flat[start + width] * (1 - x) + flat[start + width + 1] * x
        return up * (1 - y) + down * y, inside


def _unit(values: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, float]:
    """Moyenne nulle et force 1, pour ne pas dépendre de la lumière, et la force d'origine."""
    total = weights.sum() + 1e-9
    values = values - (weights * values).sum() / total
    force = math.sqrt(float((weights * values * values).sum() / total))
    return values / max(force, 1e-3), force


class _Pattern:
    """Un motif : ce qu'on voyait dans le rectangle, à une place donnée. Ses points gardent les
    coordonnées du rectangle de départ, quelle que soit cette place."""

    def __init__(self, views: _Views, spot: Spot, width: float, height: float):
        self.step = max(width, height) / _GRID
        across, down = max(8, round(width / self.step)), max(8, round(height / self.step))
        x = (np.arange(across) + 0.5) / across - 0.5
        y = (np.arange(down) + 0.5) / down - 0.5
        self.x, self.y = (n.ravel() for n in np.meshgrid(x * width, y * height))
        self.steps = width / across, height / down
        # Le bord du rectangle montre souvent le décor : il compte moins.
        near = (1 - (2 * np.abs(x)) ** 4)[None, :] * (1 - (2 * np.abs(y)) ** 4)[:, None]
        self.weights = near.ravel().astype(np.float32)
        self.shape = down, across
        values, inside = views.at(*self.places(spot), self.step * spot.size)
        self.weights = self.weights * inside
        self.values, self.force = _unit(values, self.weights)
        # Comment chaque point change quand le motif bouge, grandit ou tourne d'un rien.
        rows, columns = np.gradient(self.values.reshape(self.shape), self.steps[1], self.steps[0])
        rows, columns = rows.ravel(), columns.ravel()
        self.slopes = np.stack(
            [
                columns,
                rows,
                columns * self.x + rows * self.y,
                rows * self.x - columns * self.y,
            ],
            axis=1,
        )

    def places(self, spot: Spot) -> tuple[np.ndarray, np.ndarray]:
        c, s = spot.size * math.cos(spot.turn), spot.size * math.sin(spot.turn)
        return spot.x + c * self.x - s * self.y, spot.y + s * self.x + c * self.y

    def likeness(self, views: _Views, spot: Spot) -> float:
        """Ressemblance avec ce qui est à cette place, de -1 à 1."""
        values, inside = views.at(*self.places(spot), self.step * spot.size)
        weights = self.weights * inside
        if weights.sum() < 0.35 * self.weights.sum():
            return 0.0  # presque sorti de l'image
        values, force = _unit(values, weights)
        own, _force = _unit(self.values, weights)
        # Une surface unie ressemble à tout : elle ne prouve rien.
        return float((weights * values * own).sum() / weights.sum()) * min(1.0, force / 1.5)

    def settle(self, views: _Views, spot: Spot, shape: bool = True, rounds: int = 12) -> Spot:
        """Cale le motif au plus juste, à partir d'une place déjà proche. Sans `shape`, seule la
        place change."""
        count, reach = 4 if shape else 2, max(self.steps) * _GRID / 2
        for _ in range(rounds):
            values, inside = views.at(*self.places(spot), self.step * spot.size)
            weights = self.weights * inside
            if weights.sum() < 0.2 * self.weights.sum():
                break
            values, _force = _unit(values, weights)
            gap = values - self.values
            # Ce qui passe devant ou derrière ne doit pas tirer le motif.
            limit = 1.5 * float(np.median(np.abs(gap))) + 0.1
            weights = weights * np.minimum(1.0, limit / (np.abs(gap) + 1e-6))
            slopes = self.slopes[:, :count]
            pull = slopes.T @ (weights * gap)
            system = (slopes * weights[:, None]).T @ slopes
            system[np.diag_indices(count)] *= 1.001
            system[np.diag_indices(count)] += 1e-9
            move = np.zeros(4)
            move[:count] = np.linalg.solve(system, pull)
            # Les pentes sont celles du motif : on applique donc le mouvement contraire.
            size = 1 / min(1.2, max(0.8, 1 + move[2]))
            turn = -min(0.3, max(-0.3, move[3]))
            dx, dy = (min(reach / 2, max(-reach / 2, float(m))) for m in move[:2])
            c, s = math.cos(spot.turn), math.sin(spot.turn)
            spot = Spot(
                spot.x - spot.size * (c * dx - s * dy),
                spot.y - spot.size * (s * dx + c * dy),
                min(_SIZES[1], max(_SIZES[0], spot.size * size)),
                spot.turn + turn,
            )
            if math.hypot(dx, dy) < 0.01 * self.step and abs(move[2]) + abs(move[3]) < 1e-4:
                break
        return spot

    def search(self, views: _Views, spot: Spot, reach: float) -> list[Spot]:
        """Places les plus ressemblantes à moins de `reach` pixels, à la taille de `spot`."""
        # À gros grain : un point sur trois, soit une quinzaine sur le grand côté du motif.
        grain = 3 * self.step * spot.size
        half = [max(2, n // 6) for n in self.shape]
        y, x = (np.arange(-n, n + 1) * grain for n in half)
        c, s = math.cos(-spot.turn) / spot.size, math.sin(-spot.turn) / spot.size
        gx, gy = np.meshgrid(x, y)
        # Le motif, tourné et agrandi comme `spot`, sur la grille de l'image.
        u, v = c * gx - s * gy, s * gx + c * gy
        down, across = self.shape
        column = np.clip(np.round(u / self.steps[0] + across / 2 - 0.5), 0, across - 1).astype(int)
        row = np.clip(np.round(v / self.steps[1] + down / 2 - 0.5), 0, down - 1).astype(int)
        smooth = _soft(self.values.reshape(self.shape))
        model = smooth[row, column]
        mask = self.weights.reshape(self.shape)[row, column]
        mask = mask * (np.abs(u) <= self.steps[0] * across / 2)
        mask = mask * (np.abs(v) <= self.steps[1] * down / 2)
        if mask.sum() < 1:
            return []
        around = max(2, math.ceil(reach / grain))
        rows, columns = (np.arange(-n - around, n + around + 1) * grain for n in half)
        gx, gy = np.meshgrid(spot.x + columns, spot.y + rows)
        field, inside = views.at(gx.ravel(), gy.ravel(), grain)
        field = np.where(inside, field, 0).reshape(gx.shape)
        inside = inside.reshape(gx.shape).astype(np.float32)
        field = field - field.sum() / max(1.0, inside.sum()) * inside
        size = [a + b for a, b in zip(field.shape, model.shape, strict=True)]
        turned = [np.fft.rfft2(n, size) for n in (field, field * field, inside)]

        def slide(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
            found = np.fft.irfft2(image * np.conj(np.fft.rfft2(kernel, size)), size)
            return found[: 2 * around + 1, : 2 * around + 1]

        weight = slide(turned[2], mask) + 1e-6
        mean = slide(turned[0], mask) / weight
        spread = np.maximum(slide(turned[1], mask) / weight - mean**2, 1e-2)
        own_mean = slide(turned[2], mask * model) / weight
        own = np.maximum(slide(turned[2], mask * model * model) / weight - own_mean**2, 1e-4)
        score = slide(turned[0], mask * model) / weight - mean * own_mean
        score = score / np.sqrt(spread * own) * (weight > 0.35 * mask.sum())
        found = []
        for _ in range(3):
            down, across = np.unravel_index(int(score.argmax()), score.shape)
            if score[down, across] < 0.3:
                break
            found.append(
                replace(
                    spot, x=spot.x + (across - around) * grain, y=spot.y + (down - around) * grain
                )
            )
            score[max(0, down - 2) : down + 3, max(0, across - 2) : across + 3] = -1
        return found


def _soft(values: np.ndarray) -> np.ndarray:
    """Moyenne de trois points sur trois : le motif, vu à gros grain."""
    padded = np.pad(values, 1, mode="edge")
    rows = padded[:-2] + padded[1:-1] + padded[2:]
    return (rows[:, :-2] + rows[:, 1:-1] + rows[:, 2:]) / 9


class Tracker:
    """`image` : la luminosité de l'image de départ. Le rectangle est donné par son centre et sa
    taille, en pixels."""

    def __init__(self, image: np.ndarray, x: float, y: float, width: float, height: float):
        views, self._size = _Views(image), (max(8.0, width), max(8.0, height))
        self._here = self._sure = Spot(x, y)
        self._first = self._last = _Pattern(views, self._here, *self._size)
        self._speed = 0.0, 0.0
        self._missing = 0
        self._since = 0  # images depuis la dernière vue gardée comme motif

    @property
    def usable(self) -> bool:
        """Faux si le rectangle ne contient rien qui se distingue."""
        return self._first.force > 1.5

    def follow(self, image: np.ndarray) -> Spot:
        """Place de l'élément dans l'image suivante."""
        views, here = _Views(image), self._sure
        found, likeness = None, 0.0
        extent = max(self._size) * here.size
        if not self._missing:
            guess = replace(here, x=here.x + self._speed[0], y=here.y + self._speed[1])
            found, likeness = self._best(views, [guess, here], fast=True)
        if likeness < _SURE:
            # Pas là où on l'attendait : on cherche autour, plus loin à chaque image perdue.
            reach = max(1.5 * extent, 0.08 * max(image.shape)) * (1 + 0.15 * self._missing)
            reach = min(reach, 1.2 * max(image.shape))
            starts = []
            for pattern in dict.fromkeys((self._first, self._last)):
                starts += pattern.search(views, here, reach)
            other, better = self._best(views, starts)
            if better > likeness + 0.02:
                found, likeness = other, better
        if found is None or likeness < (_AWAY if self._missing > 2 else _LOST):
            self._missing += 1
            self._speed = 0.0, 0.0
            self._here = replace(here, seen=False)
            return self._here
        if self._missing:
            self._speed = 0.0, 0.0
        else:
            self._speed = found.x - here.x, found.y - here.y
        self._missing, self._here, self._sure = 0, found, found
        self._keep(views, found, likeness)
        return found

    def _keep(self, views: _Views, spot: Spot, likeness: float) -> None:
        """Garde cette vue comme motif de secours, si elle est sûre."""
        self._since += 1
        if likeness > _SURE and self._since >= 5:
            pattern = _Pattern(views, spot, *self._size)
            if pattern.force > 0.5 * self._first.force:
                self._last, self._since = pattern, 0

    def _best(
        self, views: _Views, starts: list[Spot], fast: bool = False
    ) -> tuple[Spot | None, float]:
        best, most = None, 0.0
        for pattern in dict.fromkeys((self._first, self._last)):
            for start in starts:
                spot = pattern.settle(views, start, shape=False, rounds=6)
                spot = pattern.settle(views, spot)
                if not self._plausible(spot):
                    continue
                likeness = pattern.likeness(views, spot)
                # À ressemblance proche, le motif de départ l'emporte : il ne dérive pas.
                if likeness > most + (0.0 if pattern is self._first else 0.12):
                    best, most = spot, likeness
                if fast and most > 0.9:
                    return best, most
            if most > _SURE and pattern is self._first:
                break
        return best, most

    def _plausible(self, spot: Spot) -> bool:
        """Un élément ne double pas de taille d'une image à l'autre."""
        change = spot.size / self._sure.size
        room = 1.35 + 0.05 * self._missing
        return 1 / room < change < room and abs(spot.turn - self._sure.turn) < 0.6
