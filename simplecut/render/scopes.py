"""Mesures de l'image affichée, comptées par la carte graphique.

Un pixel sur quelques-uns devient un point, posé selon sa valeur. Là où beaucoup de points tombent,
le tracé est plus clair. Le résultat revient un peu plus tard, sans faire attendre l'interface.
"""

from __future__ import annotations

from collections.abc import Iterable

import moderngl
import numpy as np

WIDTH, LEVELS = 510, 256  # colonnes de l'oscilloscope, multiple de 3, et niveaux
_ROWS = 288  # pixels relevés dans chaque colonne
_SPREAD = 0.92  # part du vecteurscope occupée par les couleurs les plus vives

_SCATTER = """
#version 330 core
uniform sampler2D image;   // encodée pour l'écran, le haut en premier
uniform ivec2 grid;
uniform int kind;
uniform float spread;
flat out vec4 mark;
void main() {
    ivec2 at = ivec2(gl_VertexID % grid.x, gl_VertexID / grid.x);
    vec2 across = (vec2(at) + 0.5) / vec2(grid);
    vec3 seen = texelFetch(image, ivec2(across * vec2(textureSize(image, 0))), 0).rgb;
    int color = gl_InstanceID;
    float luma = dot(seen, vec3(0.2126, 0.7152, 0.0722));
    float level = (floor((kind == 0 ? luma : seen[color]) * 255.0 + 0.5) + 0.5) / 256.0;
    mark = kind == 0 || kind == 3 ? vec4(1.0) : vec4(equal(ivec4(0, 1, 2, 3), ivec4(color)));
    vec2 spot;
    if (kind == 2) spot = vec2((across.x + float(color)) / 3.0, 1.0 - level);
    else if (kind == 3) {
        vec2 chroma = vec2(seen.b - luma, luma - seen.r) / vec2(1.8556, 1.5748);
        spot = 0.5 + spread * chroma;
    }
    else if (kind == 4) spot = vec2(level, 0.5);
    else spot = vec2(across.x, 1.0 - level);
    gl_Position = vec4(spot * 2.0 - 1.0, 0.0, 1.0);
}
"""

_MARK = """
#version 330 core
flat in vec4 mark;
out vec4 color;
void main() { color = mark; }
"""

_WHOLE = """
#version 330 core
void main() {
    gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0, 0.0, 1.0);
}
"""

_SHINE = """
#version 330 core
uniform sampler2D counts;
uniform float gain, spread;
uniform bool colored;      // vecteurscope : chaque point prend la couleur de sa place
out vec4 color;
void main() {
    vec4 count = texelFetch(counts, ivec2(gl_FragCoord.xy), 0);
    vec3 light = 1.0 - exp(-gain * pow(count.rgb, vec3(0.7)));
    // Un peu plus clairs que les vraies couleurs, qui se lisent mal sur du noir.
    light = mat3(1.0, 0.25, 0.2, 0.2, 0.9, 0.2, 0.25, 0.4, 1.0) * light;
    if (colored) {
        vec2 chroma = (gl_FragCoord.xy / vec2(textureSize(counts, 0)) - 0.5) / spread;
        vec3 tint = vec3(-1.5748 * chroma.y, -0.1873 * chroma.x + 0.4681 * chroma.y,
                         1.8556 * chroma.x);
        light *= clamp(0.75 + 1.3 * tint, 0.0, 1.0);
    }
    color = vec4(max(light, 0.055), 1.0);
}
"""

# Pour chaque mesure : son numéro dans le shader, la taille du résultat, et la force du tracé.
# L'histogramme garde les nombres exacts.
_KINDS = {
    "luma": (0, (WIDTH, LEVELS), 0.35),
    "rgb": (1, (WIDTH, LEVELS), 0.35),
    "parade": (2, (WIDTH, LEVELS), 0.2),
    "vector": (3, (LEVELS, LEVELS), 0.25),
    "histogram": (4, (LEVELS, 1), None),
}


class Scopes:
    def __init__(self, ctx: moderngl.Context):
        self._ctx = ctx
        self._scatter = ctx.program(vertex_shader=_SCATTER, fragment_shader=_MARK)
        self._shine = ctx.program(vertex_shader=_WHOLE, fragment_shader=_SHINE)
        self._points = ctx.vertex_array(self._scatter, [])
        self._sheet = ctx.vertex_array(self._shine, [])
        self._targets: dict[tuple, moderngl.Framebuffer] = {}
        self._waiting: dict[str, moderngl.Buffer] = {}
        self._buffers: dict[str, moderngl.Buffer] = {}

    def measure(self, image: moderngl.Texture, kinds: Iterable[str], zoom: float = 1.0) -> None:
        """Commence les mesures demandées, que `collect` donnera. `zoom` : du vecteurscope."""
        grid = WIDTH, _ROWS
        self._scatter["grid"], self._scatter["spread"] = grid, _SPREAD * zoom
        self._shine["spread"] = _SPREAD * zoom
        self._ctx.blend_func = moderngl.ONE, moderngl.ONE
        self._waiting = {}
        for kind in kinds:
            number, size, gain = _KINDS[kind]
            counts = self._target(size, "f4")
            counts.use()
            counts.clear()
            image.use(0)
            self._scatter["kind"] = number
            self._ctx.enable(moderngl.BLEND)
            colors = 1 if kind in ("luma", "vector") else 3
            self._points.render(moderngl.POINTS, vertices=grid[0] * grid[1], instances=colors)
            self._ctx.disable(moderngl.BLEND)
            result, dtype = counts, "f4"
            if gain:
                result, dtype = self._target(size, "f1"), "f1"
                result.use()
                counts.color_attachments[0].use(0)
                self._shine["gain"], self._shine["colored"] = gain, kind == "vector"
                self._sheet.render(moderngl.TRIANGLE_STRIP, vertices=4)
            room = size[0] * size[1] * (16 if dtype == "f4" else 4)
            if kind not in self._buffers:
                self._buffers[kind] = self._ctx.buffer(reserve=room, dynamic=True)
            result.read_into(self._buffers[kind], components=4, alignment=1, dtype=dtype)
            self._waiting[kind] = self._buffers[kind]

    def collect(self) -> dict[str, np.ndarray]:
        """Mesures commencées : des images RGBA, le haut en premier, et le compte des niveaux."""
        found, self._waiting = self._waiting, {}
        results = {}
        for kind, buffer in found.items():
            width, height = _KINDS[kind][1]
            depth = np.float32 if kind == "histogram" else np.uint8
            data = np.frombuffer(buffer.read(), depth).reshape(height, width, 4)
            results[kind] = data[0, :, :3] if kind == "histogram" else data
        return results

    def _target(self, size: tuple[int, int], dtype: str) -> moderngl.Framebuffer:
        if (size, dtype) not in self._targets:
            texture = self._ctx.texture(size, 4, dtype=dtype)
            texture.filter = moderngl.NEAREST, moderngl.NEAREST
            self._targets[size, dtype] = self._ctx.framebuffer([texture])
        return self._targets[size, dtype]


def chroma(red: float, green: float, blue: float) -> tuple[float, float]:
    """Place d'une couleur dans le vecteurscope, de -0,5 à 0,5 : bleu à droite, rouge en haut."""
    luma = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    return _SPREAD * (blue - luma) / 1.8556, _SPREAD * (red - luma) / 1.5748
