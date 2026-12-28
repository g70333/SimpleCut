"""Effets visuels d'un calque. Leur liste est dans `core.effects`.

Ils s'appliquent au calque déjà posé dans le cadre. Une lueur dépasse donc du titre qui l'émet, et
un effet a la même taille quelle que soit la définition du fichier. Tout se compte en hauteurs du
cadre : l'export en 4K ressemble à l'aperçu.
"""

from __future__ import annotations

import math
from dataclasses import replace

import moderngl

from ..core.model import Look
from .blur import Blur
from .common import Shader, draw, give, shader, target

Size = tuple[int, int]
_BLUR = 0.08  # écart type du flou le plus fort
_GLOW = 0.03
_SHARP = 0.0012
_STEP = 12  # dessins de glitch par seconde

_HASH = """
#version 330 core
uniform sampler2D image;
in vec2 uv;
out vec4 color;
float hash(vec3 at) {
    at = fract(at * vec3(0.1031, 0.1030, 0.0973));
    at += dot(at, at.yzx + 33.33);
    return fract((at.x + at.y) * at.z);
}
"""

# Ce qui déplace l'image : objectif, gros pixels, bandes décalées, couleurs écartées.
_BREAK = (
    _HASH
    + """
uniform float ratio, cell, fringe, glitch, moment, bulge, aberration;
vec4 pixel(vec2 at) {
    at = 1.0 - abs(1.0 - abs(at));  // en miroir au bord du cadre
    if (cell <= 0.0) return texture(image, at);
    vec2 block = vec2(cell / ratio, cell);
    vec2 middle = 0.5 + (floor((at - 0.5) / block) + 0.5) * block;
    return textureLod(image, middle, max(0.0, log2(cell * float(textureSize(image, 0).y))));
}
// Chaque couleur traverse l'objectif un peu autrement : l'écart grandit vers les bords.
vec4 seen(vec2 at) {
    if (aberration <= 0.0) return pixel(at);
    vec2 away = at - 0.5;
    float far = dot(away * vec2(ratio, 1.0), away * vec2(ratio, 1.0));
    vec2 gap = away * far * aberration * 0.06;
    vec4 sum = vec4(0.0), total = vec4(0.0);
    for (int i = 0; i < 13; i++) {
        float t = float(i) / 6.0 - 1.0;  // du rouge au bleu
        vec4 weight = vec4(max(0.0, -t), max(0.0, 1.0 - abs(1.6 * t)), max(0.0, t), 1.0);
        sum += weight * pixel(at + gap * t);
        total += weight;
    }
    return sum / total;
}
void main() {
    vec2 at = uv;
    if (bulge != 0.0) {
        vec2 away = (uv - 0.5) * vec2(ratio, 1.0);
        float bend = bulge > 0.0 ? bulge * 0.9 : bulge * 0.35;
        float edge = bulge > 0.0 ? 0.25 * (ratio * ratio + 1.0) : 0.25 * min(1.0, ratio * ratio);
        at = 0.5 + (uv - 0.5) * (1.0 + bend * dot(away, away)) / (1.0 + bend * edge);
    }
    float apart = fringe * 0.012;
    if (glitch > 0.0) {
        // Deux tailles de bandes. Le hasard dit lesquelles bougent, et de combien.
        for (int i = 0; i < 2; i++) {
            float band = floor(uv.y * (i == 0 ? 9.0 : 41.0) + 7.0 * hash(vec3(moment, i, 5.0)));
            float luck = hash(vec3(band, moment, float(i)));
            if (luck < 0.45 * glitch)
                at.x += (hash(vec3(band, moment, 9.0 + float(i))) - 0.5) * 0.22 * glitch;
        }
        apart += glitch * 0.012 * hash(vec3(moment, 3.0, 1.0));
    }
    vec2 gap = vec2(apart / ratio * 1.7778, 0.0);
    color = seen(at);
    if (apart > 0.0) {
        vec4 left = seen(at - gap), right = seen(at + gap);
        color = vec4(left.r, color.g, right.b, max(color.a, max(left.a, right.a)));
    }
}
"""
)

_COPY = _HASH + "void main() { color = texture(image, uv); }"

# Moyenne le long d'un trait : droit, ou vers le centre de l'image.
_SMEAR = (
    _HASH
    + """
uniform vec2 way;       // en fraction de l'image
uniform float inward;   // part du chemin vers le centre
void main() {
    vec2 path = way + (0.5 - uv) * inward;
    // Un départ au hasard remplace les copies visibles par un grain très fin.
    float start = hash(vec3(gl_FragCoord.xy, 1.0));
    vec4 sum = vec4(0.0);
    for (int i = 0; i < 48; i++) {
        float t = (float(i) + start) / 48.0 - (inward > 0.0 ? 0.0 : 0.5);
        sum += texture(image, clamp(uv + path * t, 0.0, 1.0));
    }
    color = sum / 48.0;
}
"""
)

# Chaque point s'étale en disque. En lumière linéaire, les points clairs dominent, comme en vrai.
_LENS = (
    _HASH
    + """
uniform float wide, tilt, ratio;    // rayons, en hauteurs d'image
void main() {
    float radius = wide + tilt * smoothstep(0.1, 0.5, abs(uv.y - 0.5));
    float level = max(0.0, log2(radius * float(textureSize(image, 0).y) * 0.16));
    float turn = 6.2832 * hash(vec3(gl_FragCoord.xy, 2.0));
    vec4 sum = vec4(0.0);
    for (int i = 0; i < 96; i++) {
        float far = sqrt((float(i) + 0.5) / 96.0), angle = 2.39996 * float(i) + 0.15 * turn;
        vec2 shift = radius * far * vec2(cos(angle) / ratio, sin(angle));
        sum += textureLod(image, clamp(uv + shift, 0.0, 1.0), level);
    }
    color = sum / 96.0;
}
"""
)

# Ne garde que ce qui éclaire.
_BRIGHT = (
    _HASH
    + """
uniform float least;
void main() {
    vec4 seen = texture(image, uv);
    float light = max(seen.r, max(seen.g, seen.b));
    color = seen * smoothstep(least, least + 0.6, light);
}
"""
)

# Étale la lumière en long : `inward` à 0 pour un trait horizontal, sinon depuis le centre.
_BEAM = (
    _HASH
    + """
uniform float inward, reach;
void main() {
    float start = hash(vec3(gl_FragCoord.xy, 3.0));
    vec4 sum = vec4(0.0);
    float total = 0.0;
    for (int i = 0; i < 64; i++) {
        float t = (float(i) + start) / 64.0, weight = exp(-3.0 * t);
        if (inward > 0.0) sum += weight * texture(image, uv + (0.5 - uv) * t * inward);
        else {
            // De plus en plus espacé : fin près de la lumière, et long.
            vec2 shift = vec2(t * t * reach, 0.0);
            vec4 pair = texture(image, uv + shift) + texture(image, uv - shift);
            sum += 0.5 * weight * pair;
        }
        total += weight;
    }
    color = sum / total;
}
"""
)

# Ajoute de la lumière à une image, sans jamais dépasser le blanc.
_LIGHT = (
    _HASH
    + """
uniform sampler2D halo;
uniform vec3 tone;
void main() {
    vec4 seen = texture(image, uv), light = texture(halo, uv);
    light.rgb *= tone;
    light.a *= max(tone.r, max(tone.g, tone.b));
    light = clamp(light, 0.0, 1.0);
    color = seen + light * (1.0 - clamp(seen, 0.0, 1.0));
}
"""
)

# Aplats, trame et trait, sur les couleurs telles qu'on les voit.
_DRAWING = (
    _HASH
    + """
uniform float posterize, halftone, outline, ratio;
const vec3 LUMA = vec3(0.2126, 0.7152, 0.0722);
vec3 shown(vec2 at) {
    vec4 seen = texture(image, at);
    return pow(clamp(seen.rgb / max(seen.a, 1e-5), 0.0, 1.0), vec3(1.0 / 2.4));
}
float ink(vec2 at) {
    vec4 seen = texture(image, at);
    return pow(clamp(dot(seen.rgb, LUMA), 0.0, 1.0), 1.0 / 2.4) + 0.5 * seen.a;
}
void main() {
    float alpha = texture(image, uv).a;
    vec3 rgb = shown(uv);
    if (posterize > 0.0) {
        float light = max(rgb.r, max(rgb.g, rgb.b)), count = mix(9.0, 2.0, sqrt(posterize));
        float flatter = floor(light * count + 0.5) / count;
        rgb *= mix(1.0, flatter / max(light, 1e-3), min(1.0, 4.0 * posterize));
    }
    if (halftone > 0.0) {
        float cells = 110.0;
        vec2 at = uv * vec2(ratio, 1.0) * cells;
        at = mat2(0.7071, 0.7071, -0.7071, 0.7071) * at;
        vec2 middle = floor(at) + 0.5;
        vec2 there = transpose(mat2(0.7071, 0.7071, -0.7071, 0.7071)) * middle / cells;
        vec3 paint = shown(there / vec2(ratio, 1.0));
        float dark = 1.0 - dot(paint, LUMA), radius = 0.62 * sqrt(dark);
        float soft = 0.7 * fwidth(at.x) + 0.02;
        float dot_ = 1.0 - smoothstep(radius - soft, radius + soft, distance(at, middle));
        // Encre plus claire que l'image sur papier teinté : de loin, la luminosité est gardée.
        vec3 hue = paint / max(max(paint.r, max(paint.g, paint.b)), 0.15);
        vec3 paper = mix(vec3(1.0), hue, 0.45) * (0.45 + 0.55 * dot(paint, LUMA));
        rgb = mix(rgb, mix(paper, hue * 0.22, dot_), halftone);
    }
    if (outline > 0.0) {
        vec2 near = vec2(1.0 / ratio, 1.0) * 0.0016;
        float a = ink(uv + near * vec2(-1, -1)), b = ink(uv + near * vec2(0, -1));
        float c = ink(uv + near * vec2(1, -1)), d = ink(uv + near * vec2(-1, 0));
        float e = ink(uv + near * vec2(1, 0)), f = ink(uv + near * vec2(-1, 1));
        float g = ink(uv + near * vec2(0, 1)), h = ink(uv + near * vec2(1, 1));
        float across = c + 2.0 * e + h - a - 2.0 * d - f;
        float down = f + 2.0 * g + h - a - 2.0 * b - c;
        float edge = length(vec2(across, down)), least = mix(0.5, 0.1, outline);
        rgb *= 1.0 - smoothstep(least, 2.5 * least, edge) * min(1.0, 2.0 * outline);
    }
    color = vec4(pow(rgb, vec3(2.4)) * alpha, alpha);
}
"""
)

_FINISH = (
    _HASH
    + """
uniform sampler2D near;
uniform float sharpen, vignette, scan, grain, opacity, clock, height, ratio;
void main() {
    vec4 seen = texture(image, uv);
    if (sharpen > 0.0) {
        seen.rgb += 2.5 * sharpen * (seen.rgb - texture(near, uv).rgb);
        seen.rgb = clamp(seen.rgb, 0.0, max(seen.a, 0.0));
    }
    if (scan > 0.0) {
        // 270 lignes, avec une bosse de lumière au milieu de chacune, et trois couleurs par point.
        float line = 0.5 - 0.5 * cos(6.2832 * uv.y * 270.0);
        float third = mod(floor(uv.x * ratio * 270.0 * 3.0), 3.0);
        vec3 mask = vec3(third == 0.0, third == 1.0, third == 2.0) * 1.2 + 0.6;
        seen.rgb = min(seen.rgb * mix(vec3(1.0), 1.7 * line * mask, 0.8 * scan), seen.a);
    }
    if (vignette > 0.0) {
        float far = length((uv - 0.5) * vec2(mix(ratio, 1.0, 0.5), 1.0)) * 1.25;
        seen.rgb *= mix(1.0, 1.0 - smoothstep(0.25, 1.05, far), vignette);
    }
    if (grain > 0.0 && seen.a > 0.0) {
        // Un grain fait un pixel en 1080p. Il se voit surtout dans les tons moyens.
        vec2 place = floor(uv * vec2(textureSize(image, 0)) * min(1.0, 1080.0 / height));
        float tick = floor(clock * 30.0);
        float noise = hash(vec3(place, tick)) + hash(vec3(place + 71.0, tick)) - 1.0;
        vec3 shown = pow(clamp(seen.rgb / seen.a, 0.0, 1.0), vec3(1.0 / 2.4));
        float light = dot(shown, vec3(0.2126, 0.7152, 0.0722));
        shown += noise * grain * (0.12 + 0.6 * light * (1.0 - light));
        seen.rgb = pow(clamp(shown, 0.0, 1.0), vec3(2.4)) * seen.a;
    }
    color = seen * opacity;
}
"""
)


def moves(look: Look) -> bool:
    """Vrai si l'image change à chaque instant à cause d'un effet."""
    steps = (n for n in look.nodes if n.kind == "effect")
    return any(one.glitch or one.grain for one in (look, *steps))


def shaken(look: Look, seconds: float, ratio: float) -> Look:
    """Le même calque, bougé comme par une caméra secouée. Il est un peu agrandi, pour que ses bords
    ne se voient pas."""
    if not look.shake:
        return look

    def wave(first: float, second: float, start: float) -> float:
        turn = 2 * math.pi * seconds
        return (math.sin(first * turn + start) + 0.6 * math.sin(second * turn + 2 * start)) / 1.6

    force = look.shake
    return replace(
        look,
        x=look.x + 0.03 * force * wave(6.1, 10.7, 0.4) / ratio * 16 / 9,
        y=look.y + 0.03 * force * wave(7.3, 11.9, 1.7),
        rotation=look.rotation + 1.2 * force * wave(5.3, 9.1, 2.9),
        scale=look.scale * (1 + 0.11 * force),
    )


class Effects:
    def __init__(self, ctx: moderngl.Context):
        self._ctx, self._blur, self._near = ctx, Blur(ctx), Blur(ctx)
        self._shaders: dict[str, Shader] = {}
        self._stages: dict[str, moderngl.Framebuffer] = {}

    def _stage(self, name: str, size: Size) -> moderngl.Framebuffer:
        stage = self._stages[name] = target(self._ctx, self._stages.get(name), size, "f2")
        # Ses versions réduites, s'il en a, sont celles de l'image d'avant.
        stage.color_attachments[0].filter = moderngl.LINEAR, moderngl.LINEAR
        return stage

    def _shader(self, source: str) -> Shader:
        """Un programme, préparé à sa première utilisation."""
        if source not in self._shaders:
            program, _array = self._shaders[source] = shader(self._ctx, source)
            give(program, {"image": 0, "near": 1, "halo": 2})
        return self._shaders[source]

    def _pass(
        self, source: str, image: moderngl.Texture, size: Size, name: str = "", **values
    ) -> moderngl.Texture:
        """Dessine `image` avec un programme. Sans `name`, deux cibles servent à tour de rôle."""
        if not name:
            odd = self._stages.get("odd")
            name = "even" if odd and image is odd.color_attachments[0] else "odd"
        done = self._shader(source)
        give(done[0], values)
        stage = self._stage(name, size)
        image.use(0)
        draw(done, stage)
        return stage.color_attachments[0]

    def begin(self, size: Size) -> None:
        """Prépare une cible où dessiner le calque, seul et opaque, avant d'appeler `finish`."""
        stage = self._stage("even", size)
        stage.use()
        stage.clear(0.0, 0.0, 0.0, 0.0)

    def finish(self, into: moderngl.Framebuffer, look: Look, opacity: float, clock: float) -> None:
        """Ajoute à `into` le calque dessiné, avec ses effets. Le mélange se règle avant."""
        self._ctx.disable(moderngl.BLEND)
        stage = self._stages["even"]
        image, size = stage.color_attachments[0], stage.size
        ratio, height = size[0] / size[1], size[1]
        if look.pixelate or look.fringe or look.glitch or look.bulge or look.aberration:
            if look.pixelate:
                image.build_mipmaps()
            image = self._pass(
                _BREAK, image, size, ratio=ratio, fringe=look.fringe, glitch=look.glitch,
                cell=look.pixelate**2 * 0.15 + 0.003 if look.pixelate else 0.0,
                moment=float(math.floor(clock * _STEP)), bulge=look.bulge,
                aberration=look.aberration,
            )  # fmt: skip
        image = self._blurred(image, look, size)
        image = self._lit(image, look, size)
        if look.posterize or look.halftone or look.outline:
            image = self._pass(
                _DRAWING, image, size, ratio=ratio, posterize=look.posterize,
                halftone=look.halftone, outline=look.outline,
            )  # fmt: skip
        if look.sharpen:
            self._near.apply(image, max(0.6, _SHARP * height)).use(1)
        done = self._shader(_FINISH)
        names = ("sharpen", "vignette", "scan", "grain")
        give(done[0], {name: getattr(look, name) for name in names})
        give(done[0], {"opacity": opacity, "clock": clock, "height": float(height), "ratio": ratio})
        image.use(0)
        into.use()
        self._ctx.enable(moderngl.BLEND)
        draw(done)

    def _blurred(self, image: moderngl.Texture, look: Look, size: Size) -> moderngl.Texture:
        ratio, height = size[0] / size[1], size[1]
        if look.blur:
            soft = self._blur.apply(image, look.blur**2 * _BLUR * height)
            image = self._pass(_COPY, soft, size)  # le flou peut encore servir à la suite
        if look.bokeh or look.tilt:
            image.build_mipmaps()
            wide, tilt = look.bokeh**1.5 * 0.05, look.tilt**1.5 * 0.035
            image = self._pass(_LENS, image, size, ratio=ratio, wide=wide, tilt=tilt)
        if look.motion:
            angle, long = math.radians(look.motion_angle), 0.35 * look.motion**1.5
            way = long * math.cos(angle) / ratio, -long * math.sin(angle)
            image = self._pass(_SMEAR, image, size, way=way, inward=0.0)
        if look.zoom_blur:
            image = self._pass(
                _SMEAR, image, size, way=(0.0, 0.0), inward=0.45 * look.zoom_blur**1.5
            )
        return image

    def _lit(self, image: moderngl.Texture, look: Look, size: Size) -> moderngl.Texture:
        """Ce que les zones claires éclairent, chaque effet à partir de la même image."""
        source, small = image, (max(1, size[0] // 2), max(1, size[1] // 2))

        def bright(least: float) -> moderngl.Texture:
            return self._pass(_BRIGHT, source, small, "bright", least=least)

        def add(halo: moderngl.Texture, *tone: float) -> moderngl.Texture:
            halo.use(2)
            name = "light1" if image is not self._texture("light1") else "light2"
            return self._pass(_LIGHT, image, size, name, tone=tone)

        if look.glow:
            force = 1.6 * look.glow
            image = add(self._blur.apply(bright(0.1), _GLOW * small[1]), force, force, force)
        if look.halation:
            force = 2.2 * look.halation
            halo = self._blur.apply(bright(0.35), 0.012 * small[1])
            image = add(halo, force, 0.22 * force, 0.05 * force)
        if look.flare:
            force = 5 * look.flare
            beam = self._pass(_BEAM, bright(0.4), small, "beam", inward=0.0, reach=0.45)
            image = add(beam, 0.25 * force, 0.55 * force, force)
        if look.rays:
            force = 2.2 * look.rays
            beam = self._pass(_BEAM, bright(0.3), small, "beam", inward=0.8, reach=0.0)
            image = add(beam, force, 0.95 * force, 0.85 * force)
        return image

    def _texture(self, name: str) -> moderngl.Texture | None:
        stage = self._stages.get(name)
        return stage.color_attachments[0] if stage else None
