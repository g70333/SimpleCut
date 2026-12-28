"""Retire le fond d'une image : un fond vert, ou ce qu'un masque dit ne pas être le sujet.

Fond vert : retire un fond de couleur vive, et le reflet qu'il laisse sur le sujet.

Une petite image repère d'abord ce qui est sûrement le fond et ce qui est sûrement le sujet. Ses
réductions donnent ensuite, en chaque point, la couleur que le fond aurait sans sujet devant lui,
ombres et éclairage inégal compris, et les couleurs du sujet aux alentours. Un pixel du bord est un
mélange des deux : sa place sur la droite qui les relie donne sa transparence, même dans une mèche
de cheveux ou un flou de mouvement.

Masque : la transparence est connue, et seules les couleurs du bord, mêlées à celles du décor,
sont à retrouver.
"""

from __future__ import annotations

import moderngl
import numpy as np

from ..core.model import Look
from .blur import Blur
from .common import PLANES, SOURCE, draw, give, shader, target

# La chrominance a deux fois moins de points que la luminance : on range à côté d'elle la
# luminance vue à la même finesse, pour lire la suite d'un seul coup.
_PAIR = (
    SOURCE
    + """
out vec4 color;
void main() {
    vec2 texel = 1.0 / vec2(textureSize(plane_y, 0));
    ivec2 at = ivec2(gl_FragCoord.xy);
    vec2 spot = (vec2(2 * at) + vec2(0.5, 1.0)) * texel, half_step = vec2(0.5 * texel.x, 0.0);
    float luma = texture(plane_y, spot - half_step).r + texture(plane_y, spot + half_step).r;
    color = vec4(luma / 2.0, texelFetch(plane_u, at, 0).r, texelFetch(plane_v, at, 0).r, 1.0);
}
"""
)

_COLORS = """
uniform vec3 screen;       // couleur du fond, linéaire
uniform mat3 order;        // range les canaux, ceux du fond d'abord
uniform bool paired;       // fond cyan, magenta ou jaune : deux canaux forts au lieu d'un

// Ce qu'une couleur a de plus que les autres dans les canaux du fond. Nul ou moins pour un gris.
float excess(vec3 rgb) {
    vec3 sorted = order * rgb;
    return paired ? min(sorted.x, sorted.y) - sorted.z : sorted.x - max(sorted.y, sorted.z);
}

float lead(vec3 rgb) { return (order * rgb).x; }

vec4 linear(vec4 source) {
    return composed ? source : vec4(pow(source.rgb, vec3(2.4)), source.a);
}
"""

_SURVEY = (
    SOURCE
    + _COLORS
    + """
layout(location = 0) out vec4 behind;
layout(location = 1) out vec4 ahead;
void main() {
    vec2 cell = fwidth(uv);
    behind = ahead = vec4(0.0);
    for (int row = 0; row < 4; row++)
        for (int column = 0; column < 4; column++) {
            vec4 one = linear(original(uv + (vec2(column, row) - 1.5) / 4.0 * cell));
            float share = excess(one.rgb) / excess(screen);
            float level = lead(one.rgb) / lead(screen);
            // Le fond garde sa teinte dans l'ombre. Ses pixels clairs comptent plus : une mèche
            // sombre ne doit pas l'assombrir.
            float sure = smoothstep(0.8, 0.95, share / max(level, 1e-3))
                       * smoothstep(0.08, 0.25, level) * level * level * one.a;
            behind += vec4(one.rgb, 1.0) * sure / 16.0;
            // Le sujet n'a presque rien de cette teinte, à part un reflet, plus fort sur ce qui est
            // clair. Ses pixels les plus différents comptent plus : les autres sont peut-être
            // déjà des mélanges.
            sure = (1.0 - smoothstep(0.02, 0.2, share / max(level, 1.0)))
                 * exp(clamp(-6.0 * share, 0.0, 6.0));
            ahead += vec4(one.rgb, 1.0) * sure * one.a / 16.0;
        }
}
"""
)

_KEY = (
    SOURCE
    + _COLORS
    + """
uniform sampler2D pairs, behind, ahead;
uniform float low, high;   // transparences ramenées à 0 et à 1
uniform float spill;
out vec4 color;

const float EPS = 2.0 / 65025.0;

// Chrominance rendue aussi nette que la luminance, dont elle suit presque toujours les bords.
vec3 sharpened() {
    vec2 spot = (gl_FragCoord.xy - vec2(0.5, 1.0)) / 2.0;
    ivec2 base = ivec2(floor(spot)), last = textureSize(pairs, 0) - 1;
    vec2 part = spot - vec2(base), square = vec2(0.0);
    vec3 plain = vec3(0.0), mean = vec3(0.0), cross = vec3(0.0);
    float total = 0.0;
    for (int row = -1; row <= 2; row++)
        for (int column = -1; column <= 2; column++) {
            ivec2 shift = ivec2(column, row);
            vec3 one = texelFetch(pairs, clamp(base + shift, ivec2(0), last), 0).rgb;
            vec2 gap = abs(vec2(shift) - part), near = max(1.0 - gap, 0.0);
            float weight = exp(-dot(gap, gap));
            plain += near.x * near.y * one;
            mean += weight * one;
            cross += weight * one.r * one;
            square += weight * one.gb * one.gb;
            total += weight;
        }
    mean /= total;
    cross = cross / total - mean.r * mean;
    square = max(square / total - mean.gb * mean.gb, 0.0);
    float spread = max(cross.r, 0.0) + EPS;
    float trust = dot(cross.gb, cross.gb) / (spread * (square.x + square.y + EPS));
    float luma = texelFetch(plane_y, ivec2(gl_FragCoord.xy), 0).r;
    vec2 slope = cross.gb / spread * clamp(trust, 0.0, 1.0);
    return clamp(to_rgb(vec3(luma, plain.gb + slope * (luma - plain.r))), 0.0, 1.0);
}

// Couleur moyenne et part, de 0 à 1, de ce qu'une réduction contient de sûr autour d'un point.
vec4 around(sampler2D image, vec2 at, float level, bool back) {
    vec4 one = textureLod(image, at, level);
    if (one.a < 1e-4) return vec4(0.0);
    vec3 rgb = one.rgb / one.a;
    float bright = lead(rgb) / lead(screen);
    float usual = back ? bright * bright
                       : exp(clamp(-6.0 * excess(rgb) / excess(screen), 0.0, 6.0));
    return vec4(rgb, smoothstep(0.02, 0.15, one.a / usual));
}

void main() {
    vec4 source = linear(has_alpha ? original(uv) : vec4(sharpened(), 1.0));
    vec3 back = screen;
    for (float level = 8.0; level > 0.5; level--) {
        vec4 one = around(behind, uv, level, true);
        back = mix(back, one.rgb, one.a);
    }
    vec3 away = source.rgb - back;
    float share = clamp(excess(source.rgb) / max(excess(back), 1e-4), 0.0, 1.0);

    // Sans rien savoir du sujet, il a autant de vert que de rouge ou de bleu. Chaque couleur
    // trouvée aux alentours donne une meilleure réponse, si elle explique bien ce pixel.
    float total = 0.15, solid = total * (1.0 - share);
    float scale = 0.0064 * max(dot(back, back), dot(source.rgb, source.rgb));
    for (int ring = 0; ring < 3; ring++)
        for (int i = 0; i < 9; i++) {
            float level = 2.0 + 2.0 * float(ring), turn = 0.785398 * float(i) + 0.4 * float(ring);
            vec2 step_to = i == 8 ? vec2(0.0) : 2.0 * vec2(cos(turn), sin(turn));
            vec2 at = uv + step_to * exp2(level) / vec2(textureSize(ahead, 0));
            vec4 one = around(ahead, at, level, false);
            vec3 line = one.rgb - back;
            float part = clamp(dot(away, line) / max(dot(line, line), 1e-6), 0.0, 1.0);
            vec3 missed = away - part * line;
            float weight = one.a * exp(-0.5 * dot(missed, missed) / scale);
            solid += weight * part;
            total += weight;
        }
    // Loin du fond, un pixel clair et un peu vert n'est qu'un reflet.
    float near = min(1.0, 10.0 * around(behind, uv, 4.0, true).a);
    float bright = max(1.0, lead(source.rgb) / lead(back));
    float alpha = mix(1.0 - share / bright, solid / total, near);
    alpha = clamp((alpha - low) / (high - low), 0.0, 1.0);
    vec3 rgb = source.rgb - max(1.0 - alpha, spill * share) * back;
    color = vec4(clamp(rgb, 0.0, alpha), alpha) * source.a;
}
"""
)

# Couleurs sûres du décor et du sujet, pour en déduire celles du bord.
_SORT = (
    SOURCE
    + """
uniform sampler2D mask;
layout(location = 0) out vec4 behind;
layout(location = 1) out vec4 ahead;
void main() {
    vec2 cell = fwidth(uv);
    behind = ahead = vec4(0.0);
    for (int row = 0; row < 4; row++)
        for (int column = 0; column < 4; column++) {
            vec2 at = uv + (vec2(column, row) - 1.5) / 4.0 * cell;
            vec4 one = original(at);
            if (!composed) one.rgb = pow(one.rgb, vec3(2.4));
            float part = texture(mask, at).r;
            ahead += vec4(one.rgb, 1.0) * one.a * smoothstep(0.9, 0.99, part) / 16.0;
            behind += vec4(one.rgb, 1.0) * one.a * smoothstep(0.1, 0.01, part) / 16.0;
        }
}
"""
)

_KEEP = (
    SOURCE
    + """
uniform sampler2D behind, ahead, mask;
uniform float low, high;
uniform float spill;       // part des couleurs du décor retirée du bord
out vec4 color;

// Couleur la plus proche dans des réductions de l'image, ou `usual` s'il n'y en a aucune.
vec3 nearest(sampler2D image, vec3 usual) {
    vec3 found = usual;
    for (float level = 7.0; level >= 0.0; level--) {
        vec4 one = textureLod(image, uv, level);
        found = mix(found, one.rgb / max(one.a, 1e-4), smoothstep(0.02, 0.15, one.a));
    }
    return found;
}

void main() {
    vec4 source = original(uv);
    if (!composed) source.rgb = pow(source.rgb, vec3(2.4));
    float seen = texture(mask, uv).r;
    float alpha = clamp((seen - low) / (high - low), 0.0, 1.0);
    vec3 rgb = source.rgb;
    float edge = spill * smoothstep(0.98, 0.8, seen);  // le modèle hésite un peu partout
    if (edge > 0.0 && alpha > 0.0) {
        vec3 front = nearest(ahead, rgb), back = nearest(behind, rgb);
        vec3 clean = front + seen * (rgb - seen * front - (1.0 - seen) * back);
        rgb = mix(rgb, clamp(clean, 0.0, 1.0), edge);
    }
    color = vec4(rgb, 1.0) * alpha * source.a;
}
"""
)

_IMAGE = """
#version 330 core
uniform sampler2D image, blurred;
in vec2 uv;
out vec4 color;
"""

# Un flou gaussien vaut 0,5 sur un bord franc, et 0,84 à un écart type à l'intérieur.
_SHRINK = (
    _IMAGE
    + """
void main() {
    color = texelFetch(image, ivec2(gl_FragCoord.xy), 0)
          * smoothstep(0.69, 0.93, texture(blurred, uv).a);
}
"""
)

# À l'intérieur, l'image reste nette.
_SOFTEN = (
    _IMAGE
    + """
void main() {
    vec4 wide = texture(blurred, uv);
    vec4 sharp = texelFetch(image, ivec2(gl_FragCoord.xy), 0);
    color = mix(wide, sharp, smoothstep(0.93, 0.995, wide.a));
}
"""
)

_MATTE = (
    _IMAGE
    + """
void main() {
    float alpha = texelFetch(image, ivec2(gl_FragCoord.xy), 0).a;
    color = vec4(vec3(pow(alpha, 2.4)), 1.0);
}
"""
)

MATTE = 1 << 20  # à la place d'un numéro de zone : montre en blanc ce qui reste de l'image
_PAIRS, _BEHIND, _AHEAD, _MASK = 3, 4, 5, 6  # textures, après celles de l'image d'origine
_WIDEST = 0.01  # écart type du flou d'un bord, au plus, en hauteurs d'image
_SLICES = 36  # du cercle des teintes, pour trouver celle d'un fond


class Cutout:
    """Retire le fond des images. Le même sert à tous les calques."""

    def __init__(self, ctx: moderngl.Context):
        self._ctx = ctx
        self._pair, self._survey, self._key = (shader(ctx, text) for text in (_PAIR, _SURVEY, _KEY))
        self._shrink, self._soften, self._matte = (
            shader(ctx, text) for text in (_SHRINK, _SOFTEN, _MATTE)
        )
        self._sort, self._keep = shader(ctx, _SORT), shader(ctx, _KEEP)
        units = dict(zip(PLANES, range(3), strict=True))
        units |= {"pairs": _PAIRS, "behind": _BEHIND, "ahead": _AHEAD, "mask": _MASK}
        for program, _array in (self._pair, self._survey, self._key, self._sort, self._keep):
            give(program, units)
        for program, _array in (self._shrink, self._soften, self._matte):
            give(program, {"image": 0, "blurred": 1})
        self._blur = Blur(ctx)
        self._pairs: moderngl.Framebuffer | None = None
        self._found: moderngl.Framebuffer | None = None
        self._spare: moderngl.Framebuffer | None = None

    def apply(
        self,
        into: moderngl.Framebuffer | None,
        size: tuple[int, int],
        look: Look,
        source: dict,
        mask: moderngl.Texture | None = None,
    ) -> moderngl.Framebuffer:
        """Retire le fond de l'image déjà en place, que `source` dit comment lire. `mask` donne la
        part du sujet s'il est détouré. Le résultat, linéaire et prémultiplié, va dans `into` ou
        dans une cible neuve."""
        if look.screen:
            into = self._remove_screen(into, size, look, source)
        if mask is not None:
            if look.screen:  # le masque passe après, sur une image dont les bords sont déjà propres
                into.color_attachments[0].use(0)
                source = {"composed": True, "has_alpha": True}
                into, self._spare = target(self._ctx, self._spare, size), into
            into = self._keep_subject(into, size, look, source, mask)
        for amount, step in ((look.screen_shrink, self._shrink), (look.screen_soft, self._soften)):
            if amount:
                blurred = self._blur.apply(into.color_attachments[0], amount * _WIDEST * size[1])
                self._spare = target(self._ctx, self._spare, size)
                into.color_attachments[0].use(0)
                blurred.use(1)
                draw(step, self._spare)
                into, self._spare = self._spare, into
        return into

    def _remove_screen(self, into, size, look: Look, source: dict) -> moderngl.Framebuffer:
        values = source | _described(look)
        for program, _array in (self._pair, self._survey, self._key):
            give(program, values)
        if not source["has_alpha"]:
            half = (size[0] + 1) // 2, (size[1] + 1) // 2
            self._pairs = target(self._ctx, self._pairs, half)
            draw(self._pair, self._pairs)
            self._pairs.color_attachments[0].use(_PAIRS)
        self._survey_with(self._survey, size)
        into = target(self._ctx, into, size)
        draw(self._key, into)
        return into

    def _keep_subject(self, into, size, look: Look, source: dict, mask) -> moderngl.Framebuffer:
        values = source | _levels(look) | {"spill": 0.0 if look.screen else look.screen_spill}
        for program, _array in (self._sort, self._keep):
            give(program, values)
        mask.use(_MASK)
        self._survey_with(self._sort, size)
        into = target(self._ctx, into, size)
        draw(self._keep, into)
        return into

    def _survey_with(self, step, size: tuple[int, int]) -> None:
        """Repère ce qui est sûr, puis en fait les réductions."""
        self._found = target(self._ctx, self._found, _survey_size(size), count=2)
        draw(step, self._found)
        for unit, texture in enumerate(self._found.color_attachments, _BEHIND):
            texture.build_mipmaps()
            texture.use(unit)

    def show_matte(self, image: moderngl.Framebuffer, into: moderngl.Framebuffer) -> None:
        """Dessine l'opacité d'une image, en gris."""
        image.color_attachments[0].use(0)
        draw(self._matte, into)


def _survey_size(size: tuple[int, int]) -> tuple[int, int]:
    """Taille de la petite image, faite pour bien se réduire de moitié en moitié."""
    longest = max(size)
    width, height = (2 ** max(0, round(np.log2(256 * n / longest))) for n in size)
    return int(width), int(height)


def _described(look: Look) -> dict:
    seen = [int(look.screen[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    ranks = sorted(range(3), key=lambda i: -seen[i])
    high, middle, low = (seen[i] for i in ranks)
    return {
        "screen": [c**2.4 for c in seen],
        "order": [float(ranks[row] == column) for column in range(3) for row in range(3)],
        "paired": high - middle < 0.35 * (high - low),
        "spill": look.screen_spill,
    } | _levels(look)


def _levels(look: Look) -> dict:
    """Transparences ramenées à 0 et à 1."""
    clean = look.screen_clean
    return {"low": clean, "high": max(clean + 0.01, 1 - look.screen_solid)}


def find_screen(seen: np.ndarray) -> str | None:
    """Couleur du fond à retirer d'une image encodée pour l'écran, s'il y en a un.

    C'est la couleur vive qui tient le plus de place, au bord de l'image surtout. Un vert ou un
    bleu passe avant les autres, moins souvent choisies pour un fond."""
    rgb = seen[..., :3].astype(np.float32) / (255 if seen.dtype == np.uint8 else 1)
    height, width = rgb.shape[:2]
    edge = np.ones((height, width), bool)
    thick = max(1, min(height, width) // 12)
    edge[thick:, thick:-thick] = False  # le sujet touche souvent le bas de l'image
    high, low = rgb.max(axis=2), rgb.min(axis=2)
    span = high - low
    red, green, blue = (rgb[..., i] for i in range(3))
    with np.errstate(divide="ignore", invalid="ignore"):
        sixth = np.where(
            high == red,
            (green - blue) / span % 6,
            np.where(high == green, (blue - red) / span + 2, (red - green) / span + 4),
        )
    vivid = span > 0.16
    if seen.shape[2] == 4:
        vivid &= seen[..., 3] > 0.9 * (255 if seen.dtype == np.uint8 else 1)
    slices = np.where(vivid, np.nan_to_num(sixth) * _SLICES / 6, 0).astype(int) % _SLICES
    share = np.bincount(slices[vivid], minlength=_SLICES) / vivid.size
    around = np.bincount(slices[vivid & edge], minlength=_SLICES) / np.count_nonzero(edge)
    share, around = (n + np.roll(n, 1) + np.roll(n, -1) for n in (share, around))
    hues = (np.arange(_SLICES) + 0.5) * 360 / _SLICES
    usual = ((hues > 75) & (hues < 170)) | ((hues > 195) & (hues < 260))
    best = int(np.argmax((share + 2 * around) * np.where(usual, 2, 1)))
    if share[best] < 0.05:
        return None
    apart = (slices - best + _SLICES // 2) % _SLICES - _SLICES // 2
    found = rgb[vivid & (np.abs(apart) <= 1)]
    spans = found.max(axis=1) - found.min(axis=1)
    middle = np.median(found[spans >= np.median(spans)], axis=0)
    return "#" + "".join(f"{round(float(c) * 255):02x}" for c in middle)
