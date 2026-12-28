"""Conversion d'une image composée vers les plans YUV qu'attendent les encodeurs.

La carte graphique calcule directement ces plans, qui sont ensuite lus dans l'image à encoder.
Rapatrier du RGB pour le convertir avec le processeur prenait, en 16K, le tiers d'un export.
"""

from __future__ import annotations

import av
import moderngl

_VERTEX = """
#version 330 core
void main() {
    vec2 corner = vec2(gl_VertexID & 1, gl_VertexID >> 1);
    gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}
"""

_COMMON = """
#version 330 core
uniform sampler2D image;   // linéaire et prémultiplié, ligne 0 en haut
uniform bool keep_alpha;
uniform vec2 luma_weights; // Kr, Kb
uniform vec2 low, span;    // code du zéro et étendue, pour la luminance puis la chrominance
uniform float top;         // plus grand code
uniform float unit;        // code que le GPU écrit pour 1.0

vec4 seen(ivec2 at) {
    vec4 value = texelFetch(image, clamp(at, ivec2(0), textureSize(image, 0) - 1), 0);
    if (!keep_alpha) value.a = 1.0;
    else if (value.a > 0.0) value.rgb /= value.a;
    return vec4(pow(clamp(value.rgb, 0.0, 1.0), vec3(1.0 / 2.4)), clamp(value.a, 0.0, 1.0));
}

float luma(vec3 rgb) {
    float kr = luma_weights.x, kb = luma_weights.y;
    return kr * rgb.r + (1.0 - kr - kb) * rgb.g + kb * rgb.b;
}

float code(float value) { return clamp(floor(value + 0.5), 0.0, top) / unit; }
"""

_LUMA = (
    _COMMON
    + """
layout(location = 0) out float plane_y;
layout(location = 1) out float plane_a;
void main() {
    vec4 color = seen(ivec2(gl_FragCoord.xy));
    plane_y = code(low.x + span.x * luma(color.rgb));
    plane_a = code(color.a * top);
}
"""
)

_CHROMA = (
    _COMMON
    + """
uniform ivec2 block;       // pixels par point de chrominance
uniform bool centered;     // sinon, le point est sur la colonne de gauche de sa paire
layout(location = 0) out float plane_u;
layout(location = 1) out float plane_v;
void main() {
    ivec2 at = ivec2(gl_FragCoord.xy) * block;
    int first = block.x == 2 && !centered ? -1 : 0;
    vec4 sum = vec4(0.0);
    for (int y = 0; y < block.y; y++) {
        for (int x = first; x < block.x; x++) {
            vec4 color = seen(at + ivec2(x, y));
            // Un pixel transparent n'a pas de couleur : il ne doit pas ternir ses voisins.
            float weight = (x == 0 && first < 0 ? 2.0 : 1.0) * max(color.a, 0.001);
            sum += vec4(color.rgb * weight, weight);
        }
    }
    vec3 rgb = sum.rgb / sum.a;
    vec2 difference = (rgb.br - luma(rgb)) / (2.0 - 2.0 * luma_weights.yx);
    plane_u = code(low.y + span.y * difference.x);
    plane_v = code(low.y + span.y * difference.y);
}
"""
)

_BT601, _BT709 = (0.299, 0.114), (0.2126, 0.0722)


class Planar:
    """Remplit des images YUV à partir de ce que compose le moteur de rendu."""

    def __init__(self, ctx: moderngl.Context):
        self._ctx = ctx
        self._programs = [
            ctx.program(vertex_shader=_VERTEX, fragment_shader=source)
            for source in (_LUMA, _CHROMA)
        ]
        self._shapes = [ctx.vertex_array(program, []) for program in self._programs]
        self._targets: list[moderngl.Framebuffer] = []
        self._layout: tuple | None = None

    @staticmethod
    def accepts(pixels: str) -> bool:
        return pixels.startswith("yuv")

    def write(self, source: moderngl.Framebuffer, frame: av.VideoFrame, full: bool, jpeg: bool):
        """Écrit l'image `source`, de la même taille que `frame`, dans les plans de celle-ci.

        `full` : codes de 0 à 255. `jpeg` : couleurs BT.601 et chrominance centrée, comme en JPEG.
        """
        kind, planes = frame.format, frame.planes
        bits = kind.components[0].bits
        size, dtype = (1, "f1") if bits == 8 else (2, "nu2")
        # Les cibles font la largeur en mémoire des lignes, marge comprise : la lecture tombe
        # juste, sans copie intermédiaire.
        self._fit([(p.line_size // size, p.height) for p in planes], dtype)
        scale, top = 1 << (bits - 8), (1 << bits) - 1
        source.color_attachments[0].use(0)
        for program in self._programs:
            program["image"] = 0
            program["keep_alpha"] = len(planes) == 4
            program["luma_weights"] = _BT601 if jpeg else _BT709
            program["low"] = (0 if full else 16 * scale), 128 * scale
            program["span"] = (top, top) if full else (219 * scale, 224 * scale)
            program["top"], program["unit"] = top, 255 if bits == 8 else 65535
        chroma = self._programs[1]
        chroma["block"] = 3 - kind.chroma_width(2), 3 - kind.chroma_height(2)
        chroma["centered"] = jpeg
        for target, shape in zip(self._targets, self._shapes, strict=True):
            target.use()
            shape.render(moderngl.TRIANGLE_STRIP, vertices=4)
        for index, plane in enumerate(planes):
            target, spot = self._targets[index in (1, 2)], (0, 0, 1, 1)[index]
            target.read_into(plane, components=1, attachment=spot, alignment=1, dtype=dtype)

    def _fit(self, sizes: list[tuple[int, int]], dtype: str) -> None:
        if self._layout == (sizes, dtype):
            return
        self.release()
        groups = [sizes[:1] + sizes[3:], sizes[1:3]]  # luminance et alpha, puis chrominance
        self._targets = [
            self._ctx.framebuffer([self._ctx.texture(s, 1, dtype=dtype) for s in group])
            for group in groups
        ]
        self._layout = sizes, dtype

    def release(self) -> None:
        for target in self._targets:
            for texture in target.color_attachments:
                texture.release()
            target.release()
        self._targets, self._layout = [], None
