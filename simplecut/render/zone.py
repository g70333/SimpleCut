"""Zones d'étalonnage : quelle part de l'effet reçoit chaque pixel, selon sa place et sa couleur."""

from __future__ import annotations

import colorsys
import math

import moderngl

from ..core.model import ProjectError, Zone
from .common import give

# À placer dans un shader après celui de `grade`, dont il reprend `LUMA`.
SHADER = """
uniform int area;             // place dans `_AREAS`
uniform float ratio;          // largeur sur hauteur de l'image
uniform vec2 middle, reach;   // centre et demi-taille de la forme, en hauteurs d'image
uniform vec2 lean;            // cosinus et sinus de sa rotation
uniform float soft, strength, erase;
uniform bool inverted, keyed;
uniform vec2 key_hue;         // teinte et écart
uniform vec2 key_vivid, key_luma;
uniform float key_soft;       // jamais nulle

// Ce qui reste en deçà d'un bord, dépassé de `past`. Il s'adoucit sur `band` vers l'intérieur, ou
// sur un pixel, à cheval sur le bord, s'il est franc.
vec2 within(vec2 past, vec2 band, vec2 pixel) {
    vec2 spare = 0.5 * max(pixel - band, 0.0);
    return 1.0 - smoothstep(-band - spare, spare, past);
}

// `at` : place dans l'image vue à l'endroit, de 0 à 1.
float inside(vec2 at) {
    if (area == 0) return 1.0;
    vec2 away = (at - 0.5) * vec2(ratio, 1.0) - middle;
    away = vec2(lean.x * away.x + lean.y * away.y, lean.x * away.y - lean.y * away.x);
    if (area == 1) {
        float far = length(away / reach);
        return within(vec2(far - 1.0), vec2(soft), vec2(fwidth(far))).x;
    }
    if (area == 2) {
        vec2 band = vec2(soft * min(reach.x, reach.y));
        vec2 part = within(abs(away) - reach, band, fwidth(away));
        return part.x * part.y;
    }
    return 1.0 - smoothstep(-reach.y, reach.y, away.y);
}

float among(float value, vec2 range) {
    return smoothstep(range.x - key_soft, range.x, value)
         * (1.0 - smoothstep(range.y, range.y + key_soft, value));
}

// `seen` : couleur encodée pour l'écran.
float chosen(vec3 seen) {
    float high = max(seen.r, max(seen.g, seen.b)), low = min(seen.r, min(seen.g, seen.b));
    float range = high - low;
    float hue = range < 1e-4 ? 0.0
              : high == seen.r ? (seen.g - seen.b) / range
              : high == seen.g ? (seen.b - seen.r) / range + 2.0
                               : (seen.r - seen.g) / range + 4.0;
    float away = abs(fract(hue / 6.0 - key_hue.x + 0.5) - 0.5);
    float part = 1.0 - smoothstep(key_hue.y, key_hue.y + 0.5 * key_soft, away);
    // La teinte d'un gris n'est que du bruit.
    if (key_hue.y < 0.5) part *= smoothstep(0.02, 0.08, range);
    return part * among(range / max(high, 0.2), key_vivid) * among(dot(seen, LUMA), key_luma);
}
"""

# Après `SOURCE` et `SHADER`.
KEYED = """
// Part des couleurs visées autour de ce point. La moyenne gomme le bruit de la compression.
float keyed_part() {
    vec2 texel = 1.5 / vec2(textureSize(plane_y, 0));
    float part = 0.0;
    for (int row = -1; row <= 1; row++)
        for (int column = -1; column <= 1; column++) {
            vec3 seen = original(uv + vec2(column, row) * texel).rgb;
            if (composed) seen = pow(clamp(seen, 0.0, 1.0), vec3(1.0 / 2.4));
            part += chosen(seen) * float((2 - abs(row)) * (2 - abs(column))) / 16.0;
        }
    return part;
}
"""
WIDEST = 0.06  # écart type du flou d'une zone, au plus, en hauteurs d'image

_AREAS = ("all", "ellipse", "rectangle", "gradient")
KEY = ("hue", "hue_width", "vivid_low", "vivid_high", "luma_low", "luma_high")  # couleurs visées


def apply(program: moderngl.Program, zone: Zone, ratio: float) -> None:
    """Donne une zone à un programme qui contient `SHADER`. `ratio` : forme de l'image."""
    angle = math.radians(zone.rotation)
    give(
        program,
        {
            "area": _AREAS.index(zone.shape),
            "ratio": ratio,
            "middle": (zone.x * ratio, zone.y),
            "reach": (zone.width * ratio / 2, zone.height / 2),
            "lean": (math.cos(angle), math.sin(angle)),
            "soft": zone.soft,
            "strength": zone.amount,
            "erase": zone.erase,
            "inverted": zone.invert,
            "keyed": zone.keyed,
            "key_hue": (zone.hue, zone.hue_width),
            "key_vivid": (zone.vivid_low, zone.vivid_high),
            "key_luma": (zone.luma_low, zone.luma_high),
            "key_soft": max(0.004, zone.key_soft),
        },
    )


def key_around(color: tuple[float, float, float]) -> dict[str, float]:
    """Couleurs visées autour de celle-ci, encodée pour l'écran."""
    hue, vivid, luma = _described(color)
    if hue is None:  # un gris se reconnaît à sa luminosité
        found = 0.0, 0.5, 0.0, 0.15, max(0.0, luma - 0.12), min(1.0, luma + 0.12)
    else:
        found = hue, 0.06, vivid * 0.5, 1.0, 0.0, 1.0
    return dict(zip(KEY, (round(value, 4) for value in found), strict=True))


def key_with(zone: Zone, color: tuple[float, float, float]) -> dict[str, float]:
    """Couleurs visées par une zone, élargies juste assez pour prendre aussi celle-ci."""
    if not zone.keyed:
        return key_around(color)
    hue, vivid, luma = _described(color)
    low, high = zone.hue - zone.hue_width, zone.hue + zone.hue_width
    if hue is None and zone.hue_width < 0.5:
        raise ProjectError("Un gris n'a pas de teinte : il ne s'ajoute pas à une couleur")
    if hue is not None:
        away = (hue - zone.hue + 0.5) % 1 - 0.5
        low, high = min(low, zone.hue + away - 0.02), max(high, zone.hue + away + 0.02)
    found = (
        (low + high) / 2 % 1,
        min(0.5, (high - low) / 2),
        min(zone.vivid_low, vivid * 0.8),
        max(zone.vivid_high, min(1.0, vivid * 1.2)),
        min(zone.luma_low, max(0.0, luma - 0.05)),
        max(zone.luma_high, min(1.0, luma + 0.05)),
    )
    return dict(zip(KEY, (round(value, 4) for value in found), strict=True))


def _described(color: tuple[float, float, float]) -> tuple[float | None, float, float]:
    """Teinte, ou None pour un gris, saturation et luminosité, comme dans le shader."""
    high, low = max(color), min(color)
    hue = colorsys.rgb_to_hsv(*color)[0] if high - low >= 0.06 else None
    luma = 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]
    return hue, (high - low) / max(high, 0.2), luma
