"""Flou gaussien de n'importe quelle largeur, au même coût : plus il est large, plus il se calcule
sur une petite version de l'image, sans que cela se voie."""

from __future__ import annotations

import math

import moderngl

from .common import draw, shader, target

_ALONG = """
#version 330 core
uniform sampler2D image;
uniform float level;       // réduction de l'image à lire
uniform vec2 deviation;    // écart type, en fraction de l'image, dans un seul sens
in vec2 uv;
out vec4 color;
void main() {
    vec4 sum = vec4(0.0);
    float total = 0.0;
    for (int i = -12; i <= 12; i++) {
        float far = float(i) / 4.0;
        float weight = exp(-0.5 * far * far);
        sum += weight * textureLod(image, uv + far * deviation, level);
        total += weight;
    }
    color = sum / total;
}
"""


class Blur:
    def __init__(self, ctx: moderngl.Context):
        self._ctx = ctx
        self._along = shader(ctx, _ALONG)
        self._sides: list[moderngl.Framebuffer | None] = [None, None]

    def apply(self, image: moderngl.Texture, deviation: float) -> moderngl.Texture:
        """Version floue d'une image, valable jusqu'au prochain appel. `deviation` : écart type,
        en pixels. Elle peut être plus petite que l'image : elle se lit avec un filtre."""
        level = max(0, math.floor(math.log2(max(deviation, 1e-3) / 3)))
        size = max(1, image.width >> level), max(1, image.height >> level)
        if level:
            image.build_mipmaps()
        # Réduire l'image la floute déjà un peu.
        left = math.sqrt(max(0.0, deviation**2 - (4**level - 1) / 12))
        program = self._along[0]
        for side, way in enumerate(((1, 0), (0, 1))):
            self._sides[side] = target(self._ctx, self._sides[side], size)
            program["level"] = float(level) if side == 0 else 0.0
            program["deviation"] = way[0] * left / image.width, way[1] * left / image.height
            (image if side == 0 else self._sides[0].color_attachments[0]).use(0)
            draw(self._along, self._sides[side])
        return self._sides[1].color_attachments[0]
