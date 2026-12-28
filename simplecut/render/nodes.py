"""Calcul du graphe de nœuds d'un clip.

Chaque nœud donne une image linéaire et prémultipliée, à la taille de celle du clip. Un masque en
est une aussi, blanche, dont seule l'opacité compte : tout nœud peut donc servir de masque.
"""

from __future__ import annotations

import math
from collections import Counter

import moderngl

from ..core import graph
from ..core.model import Node
from ..core.nodes import MODES
from . import common, grade, zone
from .blur import Blur
from .common import Shader, Size, give, shader, target
from .cutout import Cutout
from .effects import Effects

_HEAD = """
#version 330 core
uniform sampler2D image, other, mask;
uniform bool masked;
uniform float amount;
uniform float ratio;       // largeur sur hauteur
in vec2 uv;
out vec4 color;
float part() { return amount * (masked ? texture(mask, uv).a : 1.0); }
"""
_COPY = (
    _HEAD
    + """
uniform int quarter;       // rotation propre au fichier, comme à la mise en place
void main() {
    vec2 at = quarter == 1 ? vec2(1.0 - uv.y, uv.x) : quarter == 2 ? 1.0 - uv
            : quarter == 3 ? vec2(uv.y, 1.0 - uv.x) : uv;
    color = texture(image, at);
}
"""
)
_FADE = _HEAD + "void main() { color = mix(texture(image, uv), texture(other, uv), part()); }"
_CUT = _HEAD + "void main() { color = texture(image, uv) * (1.0 - amount + part()); }"
_FILL = _HEAD + "uniform vec3 tint;\nvoid main() { color = vec4(tint, 1.0) * amount; }"
_BLEND = (
    _HEAD
    + """
uniform int mode;

vec3 shown(vec4 seen) {
    return pow(clamp(seen.rgb / max(seen.a, 1e-5), 0.0, 1.0), vec3(1.0 / 2.4));
}

// Couleurs encodées pour l'écran : c'est là que ces mélanges donnent ce qu'on attend d'eux.
vec3 mixed(vec3 below, vec3 above) {
    if (mode == 2) return below + above - below * above;
    if (mode == 3) return below * above;
    if (mode == 4) return mix(2.0 * below * above, 1.0 - 2.0 * (1.0 - below) * (1.0 - above),
                              step(0.5, below));
    if (mode == 5) {
        vec3 bright = mix(((16.0 * below - 12.0) * below + 4.0) * below, sqrt(below),
                          step(0.25, below));
        return mix(below - (1.0 - 2.0 * above) * below * (1.0 - below),
                   below + (2.0 * above - 1.0) * (bright - below), step(0.5, above));
    }
    if (mode == 6) return max(below, above);
    if (mode == 7) return min(below, above);
    return abs(below - above);
}

void main() {
    vec4 below = texture(image, uv), above = texture(other, uv) * part();
    if (mode == 0) color = above + below * (1.0 - above.a);
    else if (mode == 1) color = vec4(below.rgb + above.rgb, below.a + above.a * (1.0 - below.a));
    else {
        vec3 both = pow(clamp(mixed(shown(below), shown(above)), 0.0, 1.0), vec3(2.4));
        color = vec4(above.rgb * (1.0 - below.a) + below.rgb * (1.0 - above.a)
                     + both * below.a * above.a, below.a + above.a * (1.0 - below.a));
    }
}
"""
)
_PLACE = (
    _HEAD
    + """
uniform vec2 shift, turn;  // cosinus et sinus de la rotation
uniform float scale;
void main() {
    vec2 at = (uv - 0.5 - shift) * vec2(ratio, 1.0);
    at = vec2(turn.x * at.x + turn.y * at.y, turn.x * at.y - turn.y * at.x) / scale;
    at = at / vec2(ratio, 1.0) + 0.5;
    vec2 inside = min(at, 1.0 - at) / max(fwidth(at), 1e-6);
    float edge = clamp(min(inside.x, inside.y) + 0.5, 0.0, 1.0);
    color = texture(image, at) * edge * amount;
}
"""
)
_GRADE = (
    common.SOURCE
    + "out vec4 color;"
    + grade.SHADER
    + """
uniform sampler2D mask;
uniform bool masked;
uniform float amount;
void main() {
    vec4 seen = original(uv);
    float part = amount * (masked ? texture(mask, uv).a : 1.0);
    color = vec4(mix(seen.rgb, grade(seen.rgb), part), 1.0) * seen.a;
}
"""
)
_MASK = (
    common.SOURCE
    + "out vec4 color;"
    + grade.SHADER  # pour ses outils : un masque n'étalonne rien
    + zone.SHADER
    + zone.KEYED
    + """
void main() {
    float part = inside(uv);
    if (keyed) part *= keyed_part();
    if (inverted) part = 1.0 - part;
    color = vec4(part * strength);
}
"""
)
_UNITS = {"image": 0, "other": 1, "mask": 7}  # `grade` se sert de celles du milieu
_COMPOSED = {"composed": True, "has_alpha": True}
_SPARE = 6  # cibles gardées d'une image à l'autre


class Graph:
    def __init__(self, ctx: moderngl.Context, grader: grade.Grader, cutter: Cutout, blur: Blur):
        self._ctx, self._grader, self._cutter, self._blur = ctx, grader, cutter, blur
        self._effects: Effects | None = None
        self._shaders: dict[str, Shader] = {}
        self._free: list[moderngl.Framebuffer] = []

    def render(
        self, nodes: graph.Nodes, image: moderngl.Texture, quarter: int, clock: float, last: int
    ) -> moderngl.Framebuffer:
        """Image du nœud `last`, à l'endroit. La rendre avec `give_back` une fois finie."""
        steps = graph.order(nodes, last)
        waiting = Counter(source for node in steps for source in node.inputs)
        width, height = image.size
        size = (height, width) if quarter % 2 else (width, height)
        self._ctx.disable(moderngl.BLEND)
        done: dict[int, moderngl.Framebuffer] = {}
        for node in steps:
            seen = [done[source].color_attachments[0] if source else None for source in node.inputs]
            if node.kind == "input":
                done[node.id] = self._pass(_COPY, size, image, quarter=quarter)
            else:
                done[node.id] = self._draw(node, seen, size, clock)
            waiting.subtract(node.inputs)
            for source in {s for s in node.inputs if s and not waiting[s]}:
                self.give_back(done.pop(source))
        result = done.pop(last)
        for old in self._free[_SPARE:]:
            common.release(old)
        del self._free[_SPARE:]
        return result

    def give_back(self, used: moderngl.Framebuffer) -> None:
        self._free.append(used)

    def _take(self, size: Size) -> moderngl.Framebuffer:
        found = next((old for old in self._free if old.size == size), None)
        if found:
            self._free.remove(found)
        found = target(self._ctx, found, size)
        # Ses versions réduites, si elle en a eu, sont celles d'une autre image.
        found.color_attachments[0].filter = moderngl.LINEAR, moderngl.LINEAR
        return found

    def _shader(self, source: str) -> Shader:
        """Un programme, préparé à sa première utilisation."""
        if source not in self._shaders:
            program, _array = self._shaders[source] = shader(self._ctx, source)
            give(program, _UNITS)
            if source is _GRADE or source is _MASK:
                give(program, {name: unit for unit, name in enumerate(common.PLANES)})
                give(program, _COMPOSED)
            if source is _GRADE:
                self._grader.prepare(program)
        return self._shaders[source]

    def _pass(
        self,
        source: str,
        size: Size,
        image: moderngl.Texture | None = None,
        other: moderngl.Texture | None = None,
        mask: moderngl.Texture | None = None,
        amount: float = 1.0,
        **values,
    ) -> moderngl.Framebuffer:
        done, into = self._shader(source), self._take(size)
        values |= {"masked": mask is not None, "amount": amount, "ratio": size[0] / size[1]}
        give(done[0], values)
        for name, texture in (("image", image), ("other", other), ("mask", mask)):
            if texture is not None:
                texture.use(_UNITS[name])
        common.draw(done, into)
        return into

    def _empty(self, size: Size) -> moderngl.Framebuffer:
        into = self._take(size)
        into.use()
        into.clear(0.0, 0.0, 0.0, 0.0)
        return into

    def _draw(
        self, node: Node, seen: list[moderngl.Texture | None], size: Size, clock: float
    ) -> moderngl.Framebuffer:
        if node.kind == "fill":
            tint = tuple((int(node.fill[i : i + 2], 16) / 255) ** 2.4 for i in (1, 3, 5))
            return self._pass(_FILL, size, tint=tint, amount=node.amount)
        if node.kind == "mask":
            return self._masked(node, seen[0], size)
        image, *more = seen
        if node.kind == "blend":
            return self._blended(node, image, *more, size)
        if image is None:
            return self._empty(size)
        if node.kind == "output":
            return self._pass(_COPY, size, image, quarter=0)
        if node.kind == "color":
            self._grader.apply(self._shader(_GRADE)[0], node)
            return self._pass(_GRADE, size, image, mask=more[0], amount=node.amount)
        if node.kind == "effect":
            return self._styled(node, image, more[0], size, clock)
        if node.kind == "cut":
            return self._pass(_CUT, size, image, mask=more[0], amount=node.amount)
        if node.kind == "key" and node.screen:
            image.use(0)
            return self._cutter.apply(self._take(size), size, node, _COMPOSED)
        if node.kind == "place":
            image.build_mipmaps()
            angle = math.radians(node.rotation)
            turn = math.cos(angle), math.sin(angle)
            place = {"shift": (node.x, node.y), "turn": turn, "scale": node.scale}
            return self._pass(_PLACE, size, image, amount=node.amount, **place)
        return self._pass(_COPY, size, image, quarter=0)

    def _masked(self, node: Node, image, size: Size) -> moderngl.Framebuffer:
        nothing = None if image is not None else self._empty(size)
        program = self._shader(_MASK)[0]
        zone.apply(program, node, size[0] / size[1])
        done = self._pass(_MASK, size, image or nothing.color_attachments[0])
        if nothing:
            self.give_back(nothing)
        if node.blur:
            wide = self._blur.apply(done.color_attachments[0], node.blur * zone.WIDEST * size[1])
            soft = self._pass(_COPY, size, wide, quarter=0)
            self.give_back(done)
            return soft
        return done

    def _blended(self, node: Node, below, above, mask, size: Size) -> moderngl.Framebuffer:
        nothing = self._empty(size) if below is None or above is None else None
        blank = nothing and nothing.color_attachments[0]
        done = self._pass(
            _BLEND, size, below or blank, above or blank, mask, node.amount,
            mode=list(MODES).index(node.mode),
        )  # fmt: skip
        if nothing:
            self.give_back(nothing)
        return done

    def _styled(self, node: Node, image, mask, size: Size, clock: float) -> moderngl.Framebuffer:
        self._effects = self._effects or Effects(self._ctx)
        self._effects.begin(size)  # y laisse sa cible ouverte
        copy = self._shader(_COPY)
        give(copy[0], {"quarter": 0})
        image.use(0)
        common.draw(copy)
        done = self._empty(size)
        self._ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        self._effects.finish(done, node, 1.0, clock)
        self._ctx.disable(moderngl.BLEND)
        if mask is None and node.amount == 1:
            return done
        both = self._pass(_FADE, size, image, done.color_attachments[0], mask, node.amount)
        self.give_back(done)
        return both
