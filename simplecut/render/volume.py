"""Dessin des volumes, objets importés et titres en relief, avec leur matière et leur éclairage."""

from __future__ import annotations

from collections import OrderedDict

import moderngl
import numpy as np

from ..core.model import MOST_LIGHTS, Look
from ..media.solid import Material, Mesh, Skin, Volume
from . import common, space

_VERTEX = """
#version 330 core
uniform mat4 view;
uniform mat3 turn;
uniform vec3 shift, flip;
uniform float zoom;        // de l'unité de l'objet aux pixels du cadre
uniform vec2 box;          // taille de l'objet
layout(location = 0) in vec3 place;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec2 at;
layout(location = 3) in vec4 tint;
out vec3 spot, facing, own;
out vec2 uv;
out vec4 shade;
void main() {
    own = place * flip / vec3(box, box.y);
    spot = turn * (place * flip * zoom) + shift;
    facing = turn * (normal * flip);
    uv = at;
    shade = tint;
    gl_Position = view * vec4(spot, 1.0);
}
"""

_FRAGMENT = """
#version 330 core
uniform vec4 crop;         // gauche, haut, droite, bas, autour du centre
uniform vec3 eye;
uniform int lights;        // -1 : éclairage de studio
uniform vec4 light_place[8];
uniform vec3 light_color[8];
uniform float light_fill;
uniform vec4 base;
uniform vec3 glow;
uniform float metal, rough, gloss, cutoff;
uniform bool unlit, two_sided, mirrored;
uniform bool has_skin, has_metal, has_bumps, has_glow, has_shade;
uniform vec2 mirrors;      // 1 si la texture se répète à l'envers une fois sur deux
uniform sampler2D skin, metal_skin, bumps, glow_skin, shade_skin;
in vec3 spot, facing, own;
in vec2 uv;
in vec4 shade;
out vec4 color;

const vec3 KEY = vec3(-0.398, -0.597, -0.697);  // d'où vient la lumière du studio

vec3 linear(vec3 seen) { return pow(seen, vec3(2.4)); }

// Le repère de la texture se déduit de la façon dont elle s'étire à l'écran.
vec3 bumped(vec3 n) {
    vec3 dx = dFdx(spot), dy = dFdy(spot);
    vec2 ux = dFdx(uv), uy = dFdy(uv);
    vec3 a = cross(dy, n), b = cross(n, dx);
    vec3 t = a * ux.x + b * uy.x, s = a * ux.y + b * uy.y;
    float size = max(dot(t, t), dot(s, s));
    if (size <= 0.0) return n;
    vec3 seen = texture(bumps, uv).xyz * 2.0 - 1.0;
    // Le vert monte dans l'image, alors que `uv` descend.
    float way = sign(dot(cross(dx, dy), n));
    return normalize((t * seen.x - s * seen.y) * way / sqrt(size) + n * seen.z);
}

// Ce que reflète un objet dans le studio : un sol sombre, un ciel clair, une grande lampe.
vec3 around(vec3 way, float rough) {
    float up = -way.y;
    float sky = mix(0.12, 0.8, smoothstep(-0.7, 0.9, up));
    sky *= 1.0 - 0.45 * exp(-pow(up * 5.0, 2.0)) * (1.0 - rough);
    float lamp = pow(max(dot(way, KEY), 0.0), mix(50.0, 2.0, sqrt(rough)));
    return vec3(sky + lamp * mix(2.2, 0.35, rough));
}

float shine(vec3 n, vec3 v, vec3 l, float rough) {
    float a = max(rough * rough, 0.02), a2 = a * a;
    vec3 h = normalize(v + l);
    float nh = max(dot(n, h), 0.0), nv = max(dot(n, v), 1e-3), nl = max(dot(n, l), 0.0);
    float d = nh * nh * (a2 - 1.0) + 1.0;
    float k = (rough + 1.0) * (rough + 1.0) / 8.0;
    float g = (nv * (1.0 - k) + k) * (nl * (1.0 - k) + k);
    return a2 / (d * d) / (4.0 * g) * nl;
}

void main() {
    if (any(lessThan(own.xy, crop.xy)) || any(greaterThan(own.xy, crop.zw))) discard;
    bool front = gl_FrontFacing != mirrored;
    if (!two_sided && !front) discard;
    vec4 seen = base * shade;
    if (has_skin) {
        vec2 at = mix(uv, 1.0 - abs(mod(uv, 2.0) - 1.0), mirrors);
        vec4 found = texture(skin, at);
        seen *= vec4(linear(found.rgb), found.a);
    }
    if (cutoff > 0.0) {
        if (seen.a < cutoff) discard;
        seen.a = 1.0;
    }
    if (unlit) { color = vec4(seen.rgb, 1.0) * seen.a; return; }

    vec3 v = normalize(eye - spot), n = normalize(facing);
    if (two_sided && dot(n, v) < 0.0) n = -n;
    if (has_bumps) n = bumped(n);
    float m = metal, r = rough, ambient = 1.0;
    if (has_metal) {
        vec4 both = texture(metal_skin, uv);
        r *= both.g;
        m *= both.b;
    }
    if (has_shade) ambient = texture(shade_skin, uv).r;
    r = clamp(r, 0.05, 1.0);

    float grazing = pow(1.0 - max(dot(n, v), 0.0), 5.0);
    vec3 body = seen.rgb * (1.0 - m), mirror = mix(vec3(0.04) * gloss, seen.rgb, m);
    vec3 bright = mirror + (max(vec3(1.0 - r) * max(gloss, m), mirror) - mirror) * grazing;
    // Les reflets changent un peu d'un bout à l'autre, même sur une face plate.
    vec3 seen_in = around(normalize(reflect(-v, n) + vec3(own.xy, 0.0) * 0.7), r);

    vec3 sum;
    if (lights < 0) {
        // Une face tournée vers la caméra garde exactement sa couleur.
        float lit = 0.4 + 0.6 * max(dot(n, KEY), 0.0) / -KEY.z;
        sum = (body * lit + bright * seen_in) * mix(ambient, 1.0, 0.4);
    } else {
        sum = (body + bright * seen_in) * light_fill * ambient;
        for (int i = 0; i < lights; i++) {
            vec3 way = light_place[i].xyz - spot;
            float far = length(way) / light_place[i].w;
            vec3 l = normalize(way);
            float power = 1.0 / (1.0 + far * far);
            sum += light_color[i] * power * (body * max(dot(n, l), 0.0)
                                             + bright * (shine(n, v, l, r) + m * 0.15 * seen_in));
        }
    }
    sum += glow * (has_glow ? linear(texture(glow_skin, uv).rgb) : vec3(1.0));
    color = vec4(sum, 1.0) * seen.a;
}
"""

_KEPT = 16  # volumes gardés sur la carte graphique
_SKINS = {
    "skin": "has_skin", "metal_skin": "has_metal", "bumps": "has_bumps", "glow_skin": "has_glow",
    "shade_skin": "has_shade",
}  # fmt: skip
_SMOOTH_UNDER = 3840 * 2160  # pixels : au-delà, lisser les bords prendrait trop de mémoire
_EVERYTHING = (-1e9, -1e9, 1e9, 1e9)


class _Loaded:
    """Un volume sur la carte graphique."""

    def __init__(self, ctx: moderngl.Context, program: moderngl.Program, volume: Volume):
        self._ctx, self._skins = ctx, {}
        self.parts, self._held = [], []
        for mesh in volume.meshes:
            points = ctx.buffer(np.ascontiguousarray(mesh.vertices, np.float32))
            order = ctx.buffer(np.ascontiguousarray(mesh.triangles, np.uint32))
            array = ctx.vertex_array(
                program, [(points, "3f 3f 2f 4f", 0, 1, 2, 3)], order, index_element_size=4
            )
            self._held += [points, order, array]
            for name in _SKINS:
                self._send(getattr(mesh.material, name))
            self.parts.append((mesh, array))

    def _send(self, skin: Skin | None) -> None:
        if skin is None or id(skin) in self._skins:
            return
        height, width = skin.pixels.shape[:2]
        texture = self._ctx.texture((width, height), 4, np.ascontiguousarray(skin.pixels))
        texture.repeat_x, texture.repeat_y = skin.repeats
        texture.build_mipmaps()
        near = moderngl.NEAREST if skin.sharp else moderngl.LINEAR
        texture.filter = moderngl.LINEAR_MIPMAP_LINEAR, near
        if not skin.sharp:  # l'anisotropie lisserait aussi ces pixels-là
            texture.anisotropy = 8.0
        self._skins[id(skin)] = texture

    def skin(self, skin: Skin) -> moderngl.Texture:
        return self._skins[id(skin)]

    def release(self) -> None:
        for one in (*reversed(self._held), *self._skins.values()):
            one.release()


class Volumes:
    def __init__(self, ctx: moderngl.Context):
        self._ctx = ctx
        self._program = ctx.program(vertex_shader=_VERTEX, fragment_shader=_FRAGMENT)
        common.give(self._program, {name: unit for unit, name in enumerate(_SKINS)})
        self._loaded: OrderedDict[Volume, _Loaded] = OrderedDict()
        self._stage: moderngl.Framebuffer | None = None
        self._stage_key: tuple | None = None

    def draw(
        self, into: moderngl.Framebuffer, volume: Volume, look: Look, zoom: float,
        camera: Look | None, light: dict,
    ) -> None:  # fmt: skip
        """Dessine un volume seul, dans une image transparente de la taille du cadre. `zoom` va de
        son unité aux pixels, et `light` est ce que `lighting` a donné."""
        size, program = into.size, self._program
        loaded = self._loaded.pop(volume, None) or _Loaded(self._ctx, program, volume)
        self._loaded[volume] = loaded
        while len(self._loaded) > _KEPT:
            self._loaded.popitem(last=False)[1].release()
        cropped = look.crop_left or look.crop_top or look.crop_right or look.crop_bottom
        crop = look.crop_left, look.crop_top, 1 - look.crop_right, 1 - look.crop_bottom
        common.give(program, light | {
            "view": tuple(space.view(size, camera).T.ravel()),
            "turn": tuple((space.turned(look) @ space.spun(look.rotation)).T.ravel()),
            "shift": tuple(space.where(look, size)),
            "flip": (-1.0 if look.flip_h else 1.0, -1.0 if look.flip_v else 1.0, 1.0),
            "zoom": zoom,
            "box": volume.size,
            "crop": tuple(n - 0.5 for n in crop) if cropped else _EVERYTHING,
            "eye": tuple(space.eye(size, camera)),
            # L'image a sa première ligne en haut, ce qui retourne le sens des triangles.
            "mirrored": look.flip_h == look.flip_v,
        })  # fmt: skip
        stage = self._ready(size)
        stage.use()
        stage.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        self._ctx.enable(moderngl.DEPTH_TEST)
        self._ctx.disable(moderngl.BLEND | moderngl.CULL_FACE)
        for mesh, array in loaded.parts:
            if not mesh.material.see_through:
                self._render(loaded, mesh, array)
        clear = [part for part in loaded.parts if part[0].material.see_through]
        if clear:  # du plus loin au plus près, sans se cacher l'un l'autre
            toward = (space.turned(look) @ space.spun(look.rotation))[2]
            clear.sort(key=lambda part: -float(toward @ part[0].vertices[:, :3].mean(axis=0)))
            stage.depth_mask = False
            self._ctx.enable(moderngl.BLEND)
            self._ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
            for mesh, array in clear:
                self._render(loaded, mesh, array)
            self._ctx.disable(moderngl.BLEND)
            stage.depth_mask = True
        self._ctx.disable(moderngl.DEPTH_TEST)
        self._ctx.copy_framebuffer(into, stage)

    def _render(self, loaded: _Loaded, mesh: Mesh, array: moderngl.VertexArray) -> None:
        one: Material = mesh.material
        values = {"base": one.color, "glow": one.glow, "metal": one.metal, "rough": one.rough}
        values |= {"gloss": one.gloss, "cutoff": one.cutoff, "unlit": one.unlit}
        values["two_sided"] = one.two_sided
        values["mirrors"] = one.skin.mirrors if one.skin else (False, False)
        for unit, (name, present) in enumerate(_SKINS.items()):
            skin = getattr(one, name)
            values[present] = skin is not None
            if skin is not None:
                loaded.skin(skin).use(unit)
        common.give(self._program, values)
        array.render(moderngl.TRIANGLES)

    def _ready(self, size: common.Size) -> moderngl.Framebuffer:
        """Où dessiner, avec sa profondeur et plusieurs points par pixel."""
        limit = 4 if size[0] * size[1] <= _SMOOTH_UNDER * 1.1 else 0
        key = size, min(limit, self._ctx.max_samples)
        if self._stage_key != key:
            if self._stage:
                for part in (*self._stage.color_attachments, self._stage.depth_attachment):
                    part.release()
                self._stage.release()
            color = self._ctx.renderbuffer(size, 4, samples=key[1], dtype="f2")
            depth = self._ctx.depth_renderbuffer(size, samples=key[1])
            self._stage, self._stage_key = self._ctx.framebuffer([color], depth), key
        return self._stage


def lighting(lights: tuple[Look, ...], size: tuple[float, float]) -> dict:
    """Réglages communs aux programmes qui éclairent. Voir `core.model.Look`."""
    if not lights:
        return {"lights": 0}
    blank = [(0.0, 0.0, 0.0)] * (MOST_LIGHTS - len(lights))
    places = [(*space.where(one, size), one.light_reach * size[1]) for one in lights]
    colors = [int(one.light_color[1:], 16) for one in lights]
    return {
        "lights": len(lights),
        "light_place": places + [(*spot, 1.0) for spot in blank],
        "light_color": [
            tuple(((c >> shift & 255) / 255) ** 2.4 * one.light_power for shift in (16, 8, 0))
            for c, one in zip(colors, lights, strict=True)
        ] + blank,
        "light_fill": max(one.light_fill for one in lights),
    }  # fmt: skip
