"""Étalonnage : des réglages d'un `Grade` au calcul que la carte graphique fait à chaque pixel."""

from __future__ import annotations

import math
import time
from collections import OrderedDict

import moderngl
import numpy as np

from ..core.curve import curve
from ..core.model import CURVES, HUE_CURVES, Grade, Points, ProjectError
from .cube import Cube, load_cube

# À placer dans un shader. `grade` reçoit et rend du RGB linéaire.
SHADER = """
uniform bool graded, wheeled, curved, hued;
uniform vec3 balance;      // exposition comprise
uniform float contrast, highlights, shadows, saturation;
uniform vec3 lift, gain, power, offset;
uniform sampler2D curves;  // une colonne par valeur d'entrée
uniform sampler2D hues;    // par teinte : décalage, saturation, luminosité
uniform bool shaped, cubed;
uniform sampler2D shape;
uniform sampler3D cube;
uniform vec3 shape_low, shape_high, cube_low, cube_high;
uniform float lut_amount;

const vec3 LUMA = vec3(0.2126, 0.7152, 0.0722);

// Valeur d'une courbe par couleur, dont les extrémités tombent au milieu du premier et du dernier
// texel. Hors de 0 à 1, elle continue tout droit : rien n'est perdu pour les réglages suivants.
vec3 along(sampler2D line, vec3 seen) {
    vec3 inside = clamp(seen, 0.0, 1.0);
    float count = float(textureSize(line, 0).x);
    vec3 at = (inside * (count - 1.0) + 0.5) / count;
    vec3 found = vec3(textureLod(line, vec2(at.r, 0.5), 0.0).r,
                      textureLod(line, vec2(at.g, 0.5), 0.0).g,
                      textureLod(line, vec2(at.b, 0.5), 0.0).b);
    return found + seen - inside;
}

// Couleur vive d'une teinte, de 0 à 1 à partir du rouge.
vec3 vivid(float hue) {
    return clamp(abs(mod(hue * 6.0 + vec3(0.0, 4.0, 2.0), 6.0) - 3.0) - 1.0, 0.0, 1.0);
}

vec3 by_hue(vec3 seen) {
    float high = max(seen.r, max(seen.g, seen.b)), low = min(seen.r, min(seen.g, seen.b));
    float range = high - low;
    if (range < 1e-4) return seen;
    float hue = high == seen.r ? (seen.g - seen.b) / range
              : high == seen.g ? (seen.b - seen.r) / range + 2.0
                               : (seen.r - seen.g) / range + 4.0;
    vec3 change = textureLod(hues, vec2(hue / 6.0, 0.5), 0.0).rgb;
    float luma = dot(seen, LUMA);
    vec3 turned = low + range * vivid(hue / 6.0 + change.x);
    turned -= dot(turned, LUMA);  // tourner la teinte ne change pas la luminosité
    // La teinte d'un gris n'est que du bruit : plus la couleur est pâle, moins on y touche.
    return mix(seen, (luma + turned * change.y) * change.z, smoothstep(0.02, 0.12, range));
}

vec3 texel(ivec3 at) { return texelFetch(cube, at, 0).rgb; }

// Entre huit couleurs du cube, un tétraèdre en choisit quatre : les gris restent des gris.
vec3 within(vec3 seen) {
    int side = textureSize(cube, 0).x;
    vec3 at = clamp((seen - cube_low) / (cube_high - cube_low), 0.0, 1.0) * float(side - 1);
    ivec3 base = min(ivec3(at), ivec3(side - 2));
    vec3 part = at - vec3(base);
    float high = max(part.r, max(part.g, part.b)), low = min(part.r, min(part.g, part.b));
    float middle = part.r + part.g + part.b - high - low;
    ivec3 first = part.r == high ? ivec3(1, 0, 0) : part.g == high ? ivec3(0, 1, 0)
                                                                   : ivec3(0, 0, 1);
    ivec3 last = part.b == low ? ivec3(0, 0, 1) : part.g == low ? ivec3(0, 1, 0) : ivec3(1, 0, 0);
    if (high == low) last = first;  // les trois axes avancent ensemble, `middle` n'y change rien
    return texel(base) * (1.0 - high) + texel(base + first) * (high - middle)
         + texel(base + 1 - last) * (middle - low) + texel(base + 1) * low;
}

vec3 grade(vec3 rgb) {
    if (!graded) return rgb;
    rgb *= balance;
    // Le reste se règle sur l'image telle qu'on la voit.
    vec3 seen = pow(max(rgb, 0.0), vec3(1.0 / 2.4));
    float luma = dot(seen, LUMA);
    float target = luma + shadows * 0.35 * luma * pow(1.0 - min(luma, 1.0), 2.0) * 2.5
                        + highlights * 0.35 * luma * luma * (1.0 - 0.4 * min(luma, 1.0));
    seen *= max(target, 0.0) / max(luma, 1e-4);
    seen = (seen - 0.45) * (contrast < 0.0 ? 1.0 + contrast : 1.0 + 1.5 * contrast) + 0.45;
    if (wheeled) seen = pow(max((seen + lift * (1.0 - seen)) * gain + offset, 0.0), power);
    if (curved) seen = along(curves, seen);
    if (hued) seen = by_hue(seen);
    seen = mix(vec3(dot(seen, LUMA)), seen, saturation);
    vec3 looked = seen;
    if (shaped) looked = along(shape, (looked - shape_low) / (shape_high - shape_low));
    if (cubed) looked = within(looked);
    seen = mix(seen, looked, lut_amount);
    return pow(max(seen, 0.0), vec3(2.4));
}
"""

_UNITS = {"curves": 3, "hues": 4, "shape": 5, "cube": 6}  # les premières vont aux images
_STEPS = 1024
_MOST_TEXTURES = 24
_NEUTRAL = Grade()
_CHECKED = 1.0  # secondes pendant lesquelles un fichier de LUT n'est pas revérifié


class Grader:
    """Donne un étalonnage à un programme qui contient `SHADER`."""

    def __init__(self, ctx: moderngl.Context):
        self._ctx = ctx
        self._textures: OrderedDict[tuple, moderngl.Texture | moderngl.Texture3D] = OrderedDict()
        self._luts: dict[str, tuple[float, Cube | None]] = {}
        self.problems: set[str] = set()  # LUT absentes ou illisibles

    def prepare(self, program: moderngl.Program) -> None:
        """À appeler une fois par programme."""
        for name, unit in _UNITS.items():
            program[name] = unit

    def apply(self, program: moderngl.Program, grade: Grade) -> None:
        graded = grade.color != _NEUTRAL.color
        program["graded"] = graded
        if not graded:
            return
        exposure = 2.0**grade.exposure
        program["balance"] = [g * exposure for g in balance(grade.temperature, grade.tint)]
        for name in ("contrast", "highlights", "shadows", "saturation"):
            program[name] = getattr(grade, name)
        found = wheels(grade)
        program["wheeled"] = found != _STILL
        for name, value in found.items():
            program[name] = value
        tones = tuple(getattr(grade, name) for name in CURVES)
        program["curved"] = any(tones)
        if any(tones):
            self._use("curves", tones, lambda: tone_table(*tones))
        turns = tuple(getattr(grade, name) for name in HUE_CURVES)
        program["hued"] = any(turns)
        if any(turns):
            self._use("hues", turns, lambda: hue_table(*turns)).repeat_x = True
        self._apply_lut(program, grade)

    def _apply_lut(self, program: moderngl.Program, grade: Grade) -> None:
        lut = self._lut(grade.lut) if grade.lut and grade.lut_amount else None
        program["shaped"] = lut is not None and lut.curve is not None
        program["cubed"] = lut is not None and lut.table is not None
        program["lut_amount"] = grade.lut_amount if lut else 0.0
        if lut is None:
            return
        if lut.curve is not None:
            program["shape_low"], program["shape_high"] = lut.curve_range
            self._use("shape", (lut,), lambda: lut.curve[None])
        if lut.table is not None:
            program["cube_low"], program["cube_high"] = lut.table_range
            self._use("cube", (lut,), lambda: lut.table)

    def _lut(self, path: str) -> Cube | None:
        now = time.monotonic()
        read, lut = self._luts.get(path, (-_CHECKED, None))
        if now - read >= _CHECKED:
            try:
                lut = load_cube(path)
            except ProjectError as error:
                self.problems.add(str(error))
                lut = None
            self._luts[path] = now, lut
        return lut

    def _use(self, name: str, content: tuple, make) -> moderngl.Texture | moderngl.Texture3D:
        """Met une table en place. Celles qui viennent de servir restent sur la carte."""
        key = name, content
        texture = self._textures.pop(key, None)
        if texture is None:
            table = np.ascontiguousarray(make(), np.float32)
            create = self._ctx.texture3d if table.ndim == 4 else self._ctx.texture
            size = table.shape[-2::-1]
            texture = create(size, table.shape[-1], table.tobytes(), alignment=1, dtype="f4")
            texture.repeat_x = texture.repeat_y = False
            texture.filter = moderngl.LINEAR, moderngl.LINEAR
        self._textures[key] = texture
        while len(self._textures) > _MOST_TEXTURES:
            self._textures.popitem(last=False)[1].release()
        texture.use(_UNITS[name])
        return texture


def balance(temperature: float, tint: float) -> tuple[float, float, float]:
    """Gains par couleur, à luminosité constante. Chaud vers la droite, magenta vers la droite."""
    r, g, b = 2 ** (0.6 * temperature), 2 ** (-0.4 * tint), 2 ** (-0.8 * temperature)
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return r / luma, g / luma, b / luma


def neutral_balance(color: tuple[float, float, float]) -> tuple[float, float]:
    """Température et teinte qui rendent grise une couleur donnée encodée pour l'écran."""
    red, green, blue = (2.4 * math.log2(max(c, 1e-3)) for c in color)
    temperature = min(1.0, max(-1.0, (blue - red) / 1.4))
    middle = (red + 0.6 * temperature + blue - 0.8 * temperature) / 2
    return temperature, min(1.0, max(-1.0, (green - middle) / 0.4))


def toward(x: float, y: float) -> tuple[float, float, float]:
    """Couleur, sans luminosité, dans une direction du vecteurscope : bleu à droite, rouge en
    haut."""
    return 1.5748 * y, -0.1873 * x - 0.4681 * y, 1.8556 * x


def wheels(grade: Grade) -> dict[str, tuple[float, ...]]:
    """Ce que les quatre roues font à chaque couleur, entre 0 et 1 :
    ((v + lift × (1 - v)) × gain + offset) ^ power."""
    lift, gamma, gain, offset = (
        (toward(getattr(grade, f"{name}_x"), getattr(grade, f"{name}_y")), getattr(grade, name))
        for name in ("lift", "gamma", "gain", "offset")
    )
    return {
        "lift": tuple(0.25 * lift[1] + 0.125 * c for c in lift[0]),
        "gain": tuple(2 ** gain[1] * (1 + 0.25 * c) for c in gain[0]),
        "power": tuple(2 ** -(gamma[1] + 0.4 * c) for c in gamma[0]),
        "offset": tuple(0.25 * offset[1] + 0.125 * c for c in offset[0]),
    }


_STILL = wheels(_NEUTRAL)


def tone_table(both: Points, *colors: Points) -> np.ndarray:
    """Courbe commune puis courbe de chaque couleur, réunies : (1, entrée, rouge vert bleu)."""
    at = np.linspace(0, 1, _STEPS)
    first = curve(both, at) if both else at
    return np.stack([curve(c, first) if c else first for c in colors], axis=1)[None]


def hue_table(hue: Points, saturation: Points, luma: Points) -> np.ndarray:
    """Pour chaque teinte : décalage en tours, puis facteurs de saturation et de luminosité."""
    at = (np.arange(_STEPS) + 0.5) / _STEPS
    hue, saturation, luma = (
        curve(points, at, around=True) if points else np.full(_STEPS, 0.5)
        for points in (hue, saturation, luma)
    )
    return np.stack([hue - 0.5, 2 * saturation, 2 ** (2 * luma - 1)], axis=1)[None]
