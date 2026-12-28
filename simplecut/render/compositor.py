"""Moteur de rendu GPU, commun à l'aperçu et à l'export.

Chaque image source devient du RGB linéaire étalonné, puis elle est posée sur le cadre du projet
par-dessus les précédentes. Le résultat est enfin encodé pour l'écran. Les mélanges se font en
linéaire avec un alpha prémultiplié.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from itertools import groupby
from operator import attrgetter

import av
import moderngl
import numpy as np

from ..core.graph import OUTPUT
from ..core.model import (
    CUTOUT_FIELDS,
    EFFECT_FIELDS,
    TRANSITIONS,
    Grade,
    Look,
    Mix,
    Project,
    ProjectError,
)
from ..media.solid import Volume
from ..media.source import Picture
from ..media.timeline import Layer, Nested
from . import common, grade, order, puppet, space, zone
from .blur import Blur
from .common import SOURCE
from .cutout import MATTE, Cutout
from .effects import Effects, moves, shaken
from .nodes import Graph
from .planar import Planar
from .volume import Volumes, lighting

_PLACE = """
#version 330 core
uniform vec2 canvas;       // taille du cadre, en pixels
uniform vec2 half_size;
uniform mat3 plane;        // du centre du clip au cadre : voir `render.space`
uniform vec4 crop;         // gauche, haut, droite, bas, en fraction de l'image
uniform int quarter;       // rotation propre au fichier, en quarts de tour antihoraires
uniform vec2 flip;
uniform mat3 solid;        // du centre du clip à l'espace
out vec3 spot;
out vec2 local;
out vec2 uv;
out vec2 place;            // comme `local`, là où une marionnette l'emmène
out float away;            // distance de la caméra, 1 au plan du cadre
void main() {
    vec2 corner = vec2(gl_VertexID & 1, gl_VertexID >> 1);
    local = place = mix(crop.xy, crop.zw, corner);
    vec2 seen = mix(local, 1.0 - local, flip);
    vec2 offset = (place * 2.0 - 1.0) * half_size;
    spot = solid * vec3(offset, 1.0);
    vec3 seen_at = plane * vec3(offset, 1.0);
    away = seen_at.z;
    gl_Position = vec4(seen_at.xy / canvas * 2.0 - seen_at.z, 0.0, seen_at.z);
    if (quarter == 1) uv = vec2(1.0 - seen.y, seen.x);
    else if (quarter == 2) uv = 1.0 - seen;
    else if (quarter == 3) uv = vec2(seen.y, 1.0 - seen.x);
    else uv = seen;
}
"""

# Image d'origine d'un calque, et de quoi l'étalonner.
_SOURCE = SOURCE + "out vec4 color;" + grade.SHADER

# Le même gamma sert à l'aller et au retour, donc une image non modifiée ressort intacte.
_DECODE = (
    _SOURCE
    + """
void main() {
    vec4 source = original(uv);
    vec3 rgb = composed ? source.rgb : pow(source.rgb, vec3(2.4));
    color = vec4(grade(rgb) * source.a, source.a);
}
"""
)

# Reprend l'image déjà étalonnée, et n'en étalonne qu'une partie.
_ZONE = (
    _SOURCE
    + zone.SHADER
    + zone.KEYED
    + """
uniform sampler2D graded_before, blurred_before;
uniform bool blurred;
uniform int quarter;       // comme pour la mise en place
uniform bool revealed;     // éteint le reste
void main() {
    vec4 before = texelFetch(graded_before, ivec2(gl_FragCoord.xy), 0);
    vec3 rgb = before.rgb / max(before.a, 1e-5);
    vec2 upright = quarter == 1 ? vec2(uv.y, 1.0 - uv.x)
                 : quarter == 2 ? 1.0 - uv
                 : quarter == 3 ? vec2(1.0 - uv.y, uv.x) : uv;
    float part = inside(upright);
    if (keyed) part *= keyed_part();
    if (inverted) part = 1.0 - part;
    vec3 changed = rgb;
    if (blurred) {
        vec4 wide = texture(blurred_before, uv);
        changed = wide.rgb / max(wide.a, 1e-5);
    }
    vec3 done = mix(rgb, grade(changed), part * strength);
    float kept = 1.0 - part * strength * erase;
    if (revealed) {
        done = mix(vec3(0.2 * dot(done, LUMA)), done, part);
        kept = 1.0;
    }
    color = vec4(done, 1.0) * before.a * kept;
}
"""
)

_LAYER = """
#version 330 core
uniform sampler2D image;
uniform float opacity;
uniform vec4 crop;
uniform int lights;        // 0 : le calque garde ses couleurs
uniform vec4 light_place[8];   // et portée
uniform vec3 light_color[8];
uniform float light_fill;
uniform vec3 eye, normal;
uniform int cut_count;     // coupé le long d'autres calques : voir `render.order`
uniform vec3 cuts[8];
uniform float near;        // plus près, il s'efface
in float away;
in vec3 spot;
in vec2 local, place;
in vec2 uv;
out vec4 color;

vec4 taken() { return texture(image, uv); }

vec3 lit() {
    vec3 sum = vec3(light_fill), facing = normal * sign(dot(normal, eye - spot));
    for (int i = 0; i < lights; i++) {
        vec3 way = light_place[i].xyz - spot;
        float far = length(way) / light_place[i].w;
        sum += light_color[i] * max(dot(facing, normalize(way)), 0.0) / (1.0 + far * far);
    }
    return sum;
}

void main() {
    // Les deux côtés d'une coupe font le même calcul : pas un pixel n'est pris deux fois.
    for (int i = 0; i < cut_count; i++)
        if (dot(cuts[i], vec3(place, 1.0)) < 0.0) discard;
    // Lisse les bords des images tournées sans toucher à celles qui remplissent le cadre.
    vec2 inside = min(local - crop.xy, crop.zw - local) / max(fwidth(local), 1e-6);
    float edge = clamp(min(inside.x, inside.y) + 0.5, 0.0, 1.0);
    color = taken() * opacity * edge;
    if (near > 0.0) color *= smoothstep(near * 0.35, near, away);
    if (lights > 0) color.rgb *= lit();
}
"""

# Une image tordue : le corps, où l'on rebouche ce qui s'en détache, ou un morceau détaché.
_BENT_LAYER = _LAYER.replace(
    "vec4 taken() { return texture(image, uv); }",
    """
in vec2 upright;
uniform sampler2D part, filled;
uniform int kind;          // 0 : tout, 1 : le corps, 2 : un morceau
vec4 taken() {
    vec4 found = texture(image, uv);
    if (kind == 0) return found;
    float mine = texture(part, upright).r;
    if (kind == 2) return found * mine;
    vec4 under = texture(filled, uv);
    float solid = smoothstep(0.35, 0.65, under.a);
    under *= solid / max(under.a, 1e-4);
    return mix(found, under, smoothstep(0.5, 1.0, mine));
}
""",
)
_BENT_PLACE = re.sub(
    r"void main\(\) \{.*?vec2 seen = .*?;\n", lambda _found: puppet.BENT, _PLACE, flags=re.S
)

# Les deux plans arrivent composés séparément, en linéaire et prémultipliés.
_MIX = """
#version 330 core
uniform sampler2D before, after;
uniform int kind;
uniform float progress;
uniform float ratio;       // largeur sur hauteur
uniform vec2 way;          // direction du mouvement, vers le bas de l'image si y est positif
uniform float soft, amount;
uniform vec3 tint;
uniform bool reverse;
in vec2 uv;
out vec4 color;

const float PI = 3.14159265;

vec4 inside(sampler2D image, vec2 at) {
    bool out_of = any(lessThan(at, vec2(0.0))) || any(greaterThan(at, vec2(1.0)));
    return out_of ? vec4(0.0) : textureLod(image, at, 0.0);
}

vec2 mirror(vec2 at) { return 1.0 - abs(1.0 - mod(at, 2.0)); }

float step_on(float value, float limit) { return value < limit ? 1.0 : 0.0; }

float noise(vec2 at) { return fract(sin(dot(at, vec2(12.9898, 78.233))) * 43758.5453); }

// `place` : moment, de 0 à 1, où ce point passe d'un plan à l'autre.
vec4 sweep(vec4 a, vec4 b, float place, float q) {
    float s = max(soft, 0.004);
    return mix(b, a, smoothstep(q * (1.0 + s) - s, q * (1.0 + s), place));
}

vec4 pushed(vec2 leap, float q) {
    return inside(before, uv - leap * q) + inside(after, uv + leap * (1.0 - q));
}

void main() {
    float q = progress;
    float bump = sin(PI * q);
    vec4 a = texture(before, uv), b = texture(after, uv);
    vec2 flat_uv = (uv - 0.5) * vec2(ratio, 1.0);
    float along = 0.5 + dot(flat_uv, way) / (abs(way.x) * ratio + abs(way.y));
    vec2 leap = way / max(abs(way.x), abs(way.y));  // de quoi sortir juste du cadre
    if (kind == 0) color = mix(a, b, q);
    else if (kind == 1) {
        vec4 shown = q < 0.5 ? a : b;
        color = vec4(mix(tint * shown.a, shown.rgb, abs(2.0 * q - 1.0)), shown.a);
    }
    else if (kind == 2) {
        vec4 both = mix(a, b, q);
        float light = bump * bump * amount;
        color = vec4(both.rgb * (1.0 + 7.0 * light) + 0.3 * light * both.a, both.a);
    }
    else if (kind == 3) {
        float seen = pow(clamp(dot(a.rgb, vec3(0.2126, 0.7152, 0.0722)), 0.0, 1.0), 1.0 / 2.4);
        color = sweep(a, b, reverse ? seen : 1.0 - seen, q);
    }
    else if (kind == 4) color = sweep(a, b, along, q);
    else if (kind == 5) color = pushed(leap, q);
    else if (kind == 6) {
        vec4 over = inside(after, uv + leap * (1.0 - q));
        color = over + a * (1.0 - over.a);
    }
    else if (kind == 7) {
        vec4 over = inside(before, uv - leap * q);
        color = over + b * (1.0 - over.a);
    }
    else if (kind == 8) {
        float place = length(flat_uv) / (length(vec2(ratio, 1.0)) * 0.5);
        color = sweep(a, b, reverse ? 1.0 - place : place, q);
    }
    else if (kind == 9) {
        float turn = fract(atan(flat_uv.x, -flat_uv.y) / (2.0 * PI));
        color = sweep(a, b, reverse ? 1.0 - turn : turn, q);
    }
    else if (kind == 10) color = sweep(a, b, fract(along * floor(mix(3.0, 30.0, amount))), q);
    else if (kind == 11) {
        vec2 cell = uv * vec2(ratio, 1.0) * mix(3.0, 24.0, amount);
        float late = mod(floor(cell.x) + floor(cell.y), 2.0);
        color = sweep(a, b, 0.5 * (late + fract(cell.x)), q);
    }
    else if (kind == 12) {
        vec2 block = vec2(1.0 / ratio, 1.0) * max(bump * amount * 0.25, 1e-4);
        vec2 at = clamp((floor((uv - 0.5) / block) + 0.5) * block + 0.5, 0.0, 1.0);
        float level = max(0.0, log2(block.y * float(textureSize(before, 0).y)) - 1.0);
        float hold = smoothstep(0.0, 0.1, bump);
        a = mix(a, textureLod(before, at, level), hold);
        b = mix(b, textureLod(after, at, level), hold);
        color = mix(a, b, smoothstep(0.35, 0.65, q));
    }
    else if (kind == 13) {
        vec2 cell = floor(uv * vec2(ratio, 1.0) * mix(540.0, 20.0, sqrt(amount)));
        color = sweep(a, b, noise(cell), q);
    }
    else if (kind == 14) {
        float power = 1.0 + 4.0 * amount;
        float near = reverse ? mix(1.0, 1.0 / power, q) : mix(1.0, power, q);
        float rest = reverse ? mix(power, 1.0, q) : mix(1.0 / power, 1.0, q);
        vec4 one = texture(before, mirror(0.5 + (uv - 0.5) / near));
        vec4 two = texture(after, mirror(0.5 + (uv - 0.5) / rest));
        color = mix(one, two, smoothstep(0.2, 0.8, q));
    }
    else if (kind == 15) {
        float whole = (reverse ? -1.0 : 1.0) * 2.0 * PI * amount;
        vec2 spots[2];
        for (int i = 0; i < 2; i++) {
            float angle = whole * (q - float(i));
            mat2 turn = mat2(cos(angle), -sin(angle), sin(angle), cos(angle));
            spots[i] = mirror(turn * flat_uv / (1.0 + 0.5 * bump) / vec2(ratio, 1.0) + 0.5);
        }
        color = mix(texture(before, spots[0]), texture(after, spots[1]), smoothstep(0.3, 0.7, q));
    }
    else if (kind == 16) {
        float level = log2(1.0 + 0.2 * amount * bump * float(textureSize(before, 0).y));
        color = mix(textureLod(before, uv, level), textureLod(after, uv, level), q);
    }
    else if (kind == 17) {
        color = vec4(0.0);
        float width = 0.8 * amount * bump;
        for (int i = 0; i < 32; i++) {
            float shift = (float(i) + noise(gl_FragCoord.xy)) / 32.0 - 0.5;
            color += pushed(leap, clamp(q + shift * width, 0.0, 1.0)) / 32.0;
        }
    }
    else {
        float beat = floor(q * 14.0);
        float row = floor(uv.y * mix(8.0, 40.0, noise(vec2(beat, 1.0))));
        float jump = noise(vec2(row, beat)) - 0.5;
        float power = amount * bump;
        jump *= step_on(noise(vec2(row, beat + 7.0)), power) * 0.6 * power;
        vec2 at = mirror(uv + vec2(jump, 0.0));
        vec2 split = vec2(0.03 * power, 0.0);
        bool late = noise(vec2(row, beat + 3.0)) < smoothstep(0.2, 0.8, q);
        vec4 mid = late ? texture(after, at) : texture(before, at);
        vec4 red = late ? texture(after, mirror(at + split)) : texture(before, mirror(at + split));
        vec4 blue = late ? texture(after, mirror(at - split)) : texture(before, mirror(at - split));
        color = vec4(red.r, mid.g, blue.b, max(mid.a, max(red.a, blue.a)));
    }
}
"""

_COPY = """
#version 330 core
uniform sampler2D image;
in vec2 uv;
out vec4 color;
void main() { color = texture(image, uv); }
"""

_ENCODE = """
#version 330 core
uniform sampler2D image;
uniform bool keep_alpha;
in vec2 uv;
out vec4 color;
void main() {
    vec4 value = texture(image, uv);
    vec3 rgb = keep_alpha && value.a > 0.0 ? value.rgb / value.a : value.rgb;
    color = vec4(pow(clamp(rgb, 0.0, 1.0), vec3(1.0 / 2.4)), keep_alpha ? value.a : 1.0);
}
"""

# Tout ce qui décide de l'allure d'un volume dans le cadre
_POSE = attrgetter(
    "x", "y", "z", "scale", "rotation", "turn_x", "turn_y", "flip_h", "flip_v",
    "crop_left", "crop_top", "crop_right", "crop_bottom",
)  # fmt: skip
Size = tuple[int, int]
Window = tuple[int, int, int, int]  # gauche, haut, largeur, hauteur, en pixels du résultat
_BLURRED = 8  # la même, floue
_BEFORE = 7  # texture de l'image d'avant une zone, après celles de `grade`
_COMPOSED = {"composed": True, "has_alpha": True}  # linéaire et prémultipliée
_STILL = Look()
_HDR = {"": 0, "pq": 1, "hlg": 2}
_LUMA_WEIGHTS = {"bt601": (0.299, 0.114), "bt709": (0.2126, 0.0722), "bt2020": (0.2627, 0.0593)}


@dataclass(frozen=True, slots=True)
class Shown:
    """Un calque d'une scène."""

    clip: int
    picture: Picture | Volume | Scene
    look: Look
    opacity: float  # fondus compris
    mix: Mix | None  # transition en cours sur sa piste
    progress: float
    revealed: int = 0  # zone dont on montre l'étendue, nœud dont on montre l'image, ou `MATTE`
    clock: float = 0.0  # secondes, si un effet change avec le temps
    still: bool = False  # une photo ou un titre : la même image du début à la fin
    cuts: tuple[order.Cut, ...] = ()  # ce qu'il en reste, s'il croise d'autres calques


@dataclass(frozen=True, slots=True)
class Scene:
    """Tout ce qu'il faut pour composer une image : deux scènes égales donnent la même.

    Ce qui dépend de l'instant se calcule dans `scene_at`, et nulle part ailleurs.
    """

    size: tuple[int, int]  # cadre du projet
    layers: tuple[Shown, ...]
    camera: Look | None = None
    lights: tuple[Look, ...] = ()
    rotation = 0
    pixel_aspect = 1.0
    natural = 0.0


def scene_at(
    project: Project,
    layers: list[Layer],
    frame,
    revealed: dict[int, int] | None = None,
    eye: Look | None = None,
) -> Scene:
    """`revealed` donne, pour certains clips, la zone dont il faut montrer l'étendue. `eye` regarde
    la scène à la place de sa caméra, sans effacer les couches qu'il frôle."""
    shown, seconds = [], float(frame / project.fps) % 1000
    for clip_id, picture in layers:
        clip = project.find_clip(clip_id)
        if clip is None:
            continue
        picture = _flat(picture)
        look, mix = clip.look_at(frame), project.mix_at(clip.track_id, frame)
        opacity = look.opacity * clip.fade(frame, project.fps)
        progress = mix.progress(frame + 0.5) if mix else 0.0
        number = (revealed or {}).get(clip_id, 0)
        clock = seconds if moves(look) else 0.0
        look = shaken(look, seconds, project.width / project.height)
        if eye:
            look = look.changed({"near": 0.0})
        still = bool(look.pins) and project.source(clip).is_image and not clock
        shown.append(Shown(clip_id, picture, look, opacity, mix, progress, number, clock, still))
    size = project.width, project.height
    camera, lights = eyes_at(project, frame)
    camera = eye or camera
    return Scene(size, _by_depth(shown, size, camera), camera, lights)


def eyes_at(project: Project, frame) -> tuple[Look | None, tuple[Look, ...]]:
    """Caméra et lumières en service à cet instant."""
    camera, lights = project.rigs_at(frame)
    seconds, ratio = float(frame / project.fps) % 1000, project.width / project.height
    camera = shaken(camera.look_at(frame), seconds, ratio) if camera else None
    return camera, tuple(light.look_at(frame) for light in lights)


def _by_depth(shown: list[Shown], size: Size, camera: Look | None) -> tuple[Shown, ...]:
    """Range du plus loin au plus près les calques de l'espace qui se suivent. Les autres, et ceux
    d'une transition, gardent l'ordre des pistes. Un calque qui en croise un autre revient en
    plusieurs morceaux."""
    result = []
    for solid, run in groupby(shown, key=lambda s: not s.look.flat and s.mix is None):
        run = list(run)
        if solid and len(run) > 1:
            pieces = [_piece(i, s, size, camera) for i, s in enumerate(run)]
            pieces = order.ordered(pieces, size[1])
            run = [replace(run[p.index], cuts=p.cuts) if p.cuts else run[p.index] for p in pieces]
        result += run
    return tuple(result)


def _piece(index: int, shown: Shown, size: Size, camera: Look | None) -> order.Piece:
    look, picture = shown.look, shown.picture
    natural = picture.natural
    half = place(seen_size(picture), look, *size, natural).half_size
    whole = look.drawn_apart or isinstance(picture, Volume)
    return order.piece(index, space.from_eye(look, size, camera), half, whole)


def _flat(picture: Picture | Volume | Nested) -> Picture | Volume | Scene:
    if isinstance(picture, Nested):
        return scene_at(picture.project, picture.layers, picture.frame)
    return picture


@dataclass
class _Slot:
    """Image déjà envoyée au GPU. On ne la renvoie que si elle ou sa couleur change."""

    picture: Picture | Scene | None = None
    color: tuple | None = None
    planes: list[moderngl.Texture] = field(default_factory=list)
    mask: moderngl.Texture | None = None  # part du sujet détouré
    target: moderngl.Framebuffer | None = None
    spare: moderngl.Framebuffer | None = None  # image d'avant la zone en cours
    cut: moderngl.Framebuffer | None = None  # image d'origine sans son fond
    cut_by: tuple | None = None  # réglages de ce retrait
    inner: Compositor | None = None  # pour une séquence imbriquée
    volume: moderngl.Framebuffer | None = None  # objet 3D dessiné, avant toute couleur
    graph: moderngl.Framebuffer | None = None  # résultat des nœuds, à l'endroit
    puppet: puppet.Puppet | None = None


@dataclass(frozen=True)
class Placement:
    """Rectangle occupé par un clip dans le cadre, en pixels, avant recadrage."""

    center: tuple[float, float]
    half_size: tuple[float, float]
    rotation: float


def place(
    picture_size: tuple[float, float], look: Look, width: int, height: int, natural: float = 0.0
) -> Placement:
    """À l'échelle 1, l'image entière tient dans le cadre, avec des bandes si besoin.

    `natural` donne plutôt une taille fixe, en pixels du cadre par pixel d'image.
    """
    w, h = picture_size
    scale = natural or min(width / w, height / h)
    w, h = w * scale, h * scale
    # Moins d'un pixel et demi d'écart : on remplit, pour éviter un liseré noir.
    w = width if not natural and width - w < 1.5 else w
    h = height if not natural and height - h < 1.5 else h
    center = width * (0.5 + look.x), height * (0.5 + look.y)
    return Placement(center, (w * look.scale / 2, h * look.scale / 2), look.rotation)


def seen_size(picture: Picture | Volume | Scene) -> tuple[float, float]:
    w, h = picture.size
    w *= picture.pixel_aspect
    return (h, w) if picture.rotation % 180 else (w, h)


class Compositor:
    def __init__(self, ctx: moderngl.Context, parent: Compositor | None = None):
        self._ctx, self._parent = ctx, parent
        if parent:  # une séquence imbriquée utilise les mêmes programmes
            self._decode, self._layer, self._mix = parent._decode, parent._layer, parent._mix
            self._zone, self._grader = parent._zone, parent._grader
        else:
            self._decode = common.shader(ctx, _DECODE)
            self._zone = common.shader(ctx, _ZONE)
            self._layer = common.shader(ctx, _LAYER, _PLACE)
            self._mix = common.shader(ctx, _MIX)
            self._copy = common.shader(ctx, _COPY)
            self._encode = common.shader(ctx, _ENCODE)
            self._grader = grade.Grader(ctx)
            for program, _array in (self._decode, self._zone):
                for unit, name in enumerate(common.PLANES):
                    program[name] = unit
                self._grader.prepare(program)
            self._zone[0]["graded_before"] = _BEFORE
            self._zone[0]["blurred_before"] = _BLURRED
            self._mix[0]["before"], self._mix[0]["after"] = 0, 1
        self._sides: list[moderngl.Framebuffer | None] = [None, None]
        self._used: dict[int, _Slot] = {}  # par clip
        self._spare: list[_Slot] = []
        self._canvas: moderngl.Framebuffer | None = None
        self._output: moderngl.Framebuffer | None = None
        self._kept: moderngl.Framebuffer | None = None
        self._planar: Planar | None = None
        self._cutout: Cutout | None = None
        self._blur: Blur | None = None
        self._effects: Effects | None = None
        self._graph: Graph | None = None
        self._solids: Volumes | None = None
        self._puppets: puppet.Bender | None = None

    @property
    def problems(self) -> set[str]:
        """Ce qui manque pour rendre l'image demandée, comme une LUT introuvable."""
        return self._grader.problems

    @property
    def picture(self) -> moderngl.Texture:
        """Dernière image dessinée par `draw`, encodée pour l'écran."""
        return self._output.color_attachments[0]

    def render(
        self,
        project: Project,
        layers: list[Layer],
        frame,
        revealed: dict[int, int] | None = None,
        eye: Look | None = None,
    ) -> moderngl.Framebuffer:
        """Image d'un montage à un instant, à la taille du projet. Voir `scene_at`."""
        scene = scene_at(project, layers, frame, revealed, eye)
        return self.draw(scene, (project.width, project.height))

    def draw(
        self, scene: Scene, size: Size, deep: bool = False, alpha: bool = False,
        window: Window | None = None,
    ) -> moderngl.Framebuffer:  # fmt: skip
        """Compose une image, encodée pour l'écran. La ligne 0 du résultat est le haut de l'image.

        `deep` donne un résultat sur 16 bits, `alpha` garde la transparence du fond.
        """
        self.compose(scene, size, alpha, window)
        self._output = self._target(self._output, self._canvas.size, "nu2" if deep else "f1")
        self._output.use()
        self._encode[0]["keep_alpha"] = alpha
        self._draw(self._encode, self._canvas)
        return self._output

    def color_at(
        self, project: Project, layer: Layer, look: Look, spot: tuple[float, float], frame=0
    ) -> tuple[float, float, float] | None:
        """Couleur d'un calque seul, encodée pour l'écran, autour d'un point du cadre."""
        size = project.width, project.height
        look = replace(look, **dict.fromkeys(EFFECT_FIELDS, 0.0))
        shown = Shown(layer[0], _flat(layer[1]), look, 1.0, None, 0.0)
        camera = eyes_at(project, frame)[0]
        canvas = self.compose(Scene(size, (shown,), camera), size, alpha=True)
        x, y = (min(n - 5, max(0, round(at) - 2)) for n, at in zip(size, spot, strict=True))
        data = canvas.read(viewport=(x, y, 5, 5), components=4, dtype="f4")
        *color, alpha = np.frombuffer(data, np.float32).reshape(-1, 4).mean(axis=0)
        if alpha < 0.5:
            return None
        red, green, blue = (float(max(0.0, c / alpha) ** (1 / 2.4)) for c in color)
        return red, green, blue

    def glance(
        self, project: Project, layer: Layer, side: int = 192, cut: Look | None = None
    ) -> np.ndarray:
        """Petite version d'un calque tel qu'il est à l'origine, encodée pour l'écran, de 0 à 1,
        avec sa transparence. Avec `cut`, il est détouré comme le veulent ces réglages."""
        names = (*CUTOUT_FIELDS, "screen", "subject", "nodes", "zones")
        look = Look(**{name: getattr(cut, name) for name in names} if cut else {})
        shown = Shown(layer[0], _flat(layer[1]), look, 1.0, None, 0.0)
        width, height = seen_size(shown.picture)
        scale = side / max(width, height)
        size = max(1, round(width * scale)), max(1, round(height * scale))
        canvas = self.compose(Scene(size, (shown,)), size, alpha=True)
        data = np.frombuffer(canvas.read(components=4, dtype="f4"), np.float32)
        data = data.reshape(size[1], size[0], 4)
        alpha = data[..., 3:]
        color = np.clip(data[..., :3] / np.maximum(alpha, 1e-4), 0, 1) ** (1 / 2.4)
        return np.concatenate([color, alpha], axis=2)

    def fill(
        self, frame: av.VideoFrame, scene: Scene, size: Size, full: bool, jpeg: bool,
        window: Window | None = None,
    ) -> None:  # fmt: skip
        """Compose une image directement dans les plans YUV de `frame`. Voir `Planar.write`."""
        self._planar = self._planar or Planar(self._ctx)
        canvas = self.compose(scene, size, len(frame.planes) == 4, window)
        self._planar.write(canvas, frame, full, jpeg)

    def compose(
        self, scene: Scene, size: Size, alpha: bool, window: Window | None = None
    ) -> moderngl.Framebuffer:
        """Superpose les calques d'une scène, en linéaire et prémultiplié.

        `window` ne dessine qu'un morceau du résultat, à la même échelle.
        """
        limit = self._ctx.info["GL_MAX_TEXTURE_SIZE"]
        if max(size) > limit:
            raise ProjectError(f"La carte graphique est limitée à {limit} pixels de côté")
        self._ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        # Chaque clip garde sa place : l'ordre des calques change quand la caméra bouge.
        wanted = dict.fromkeys(shown.clip for shown in scene.layers)
        spare = self._spare
        spare += [slot for clip, slot in self._used.items() if clip not in wanted]
        self._used = {c: s for c, s in self._used.items() if c in wanted} | {
            c: spare.pop() if spare else _Slot() for c in wanted if c not in self._used
        }
        x, y, *seen = window or (0, 0, *size)
        # Séquences imbriquées et transitions ont besoin de toute l'image : elles sont alors
        # composées à la taille du morceau.
        seen, placed = tuple(seen), {}
        for shown in scene.layers:
            if shown.clip not in placed:
                self._load(self._used[shown.clip], shown, seen, scene)
                placed[shown.clip] = self._used[shown.clip], shown
        self._canvas = self._target(self._canvas, seen)
        self._canvas.viewport = -x, -y, *size
        self._canvas.use()
        self._canvas.clear(0.0, 0.0, 0.0, 0.0 if alpha else 1.0)
        self._ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        done = set()
        for shown in scene.layers:
            slot = self._used[shown.clip]
            if shown.clip in done:
                continue
            if shown.mix:
                done |= {shown.mix.before.id, shown.mix.after.id}
                self._blend(shown.mix, shown.progress, placed, seen, scene)
                continue
            self._put(slot, shown, self._canvas, size, seen, scene)
        self._ctx.disable(moderngl.BLEND)
        return self._canvas

    def _blend(self, mix: Mix, progress: float, placed: dict, size, scene: Scene) -> None:
        """Dessine une transition : chaque plan est composé seul, puis on les mélange."""
        self._ctx.disable(moderngl.BLEND)
        for index, clip in enumerate((mix.before, mix.after)):
            self._sides[index] = side = self._target(self._sides[index], size)
            side.use()
            side.clear(0.0, 0.0, 0.0, 0.0)
            if clip.id in placed:
                self._put(*placed[clip.id], side, size, size, scene)
            if mix.transition.kind in ("blur", "pixels"):
                side.color_attachments[0].build_mipmaps()
        for index, side in enumerate(self._sides):
            side.color_attachments[0].use(index)
        program = self._mix[0]
        effect = mix.transition
        angle = math.radians(effect.angle)
        program["kind"] = list(TRANSITIONS).index(effect.kind)
        program["progress"] = progress
        program["way"] = math.cos(angle), -math.sin(angle)
        program["soft"], program["amount"] = effect.soft, effect.amount
        program["tint"] = [(int(effect.color[i : i + 2], 16) / 255) ** 2.4 for i in (1, 3, 5)]
        program["reverse"] = effect.reverse
        program["ratio"] = size[0] / size[1]
        self._canvas.use()
        self._ctx.enable(moderngl.BLEND)
        self._draw(self._mix, None)

    def show(self, screen: moderngl.Framebuffer, viewport: tuple[int, int, int, int]) -> None:
        """Affiche le dernier rendu dans une zone de la fenêtre."""
        self._output.color_attachments[0].build_mipmaps()
        self._ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        screen.use()
        self._ctx.viewport = viewport
        self._copy[0]["flip"] = True
        self._draw(self._copy, self._output)

    def keep(self, size: Size) -> None:
        """Garde le dernier rendu, à cette taille, pour `show_kept`."""
        self._kept = self._target(self._kept, size, "f1")
        self.show(self._kept, (0, 0, *size))

    def show_kept(self, screen: moderngl.Framebuffer, viewport: tuple[int, int, int, int]) -> None:
        screen.use()
        self._ctx.viewport = viewport
        self._ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self._copy[0]["flip"] = False
        self._draw(self._copy, self._kept)

    def _draw(self, shader: common.Shader, source: moderngl.Framebuffer | None) -> None:
        if source is not None:
            source.color_attachments[0].use(0)
        common.draw(shader)

    def _put(self, slot: _Slot, shown: Shown, into, size: Size, seen: Size, scene) -> None:
        """Ajoute un calque à une image de taille `size`, dont on ne garde que `seen`."""
        if shown.look.pins and not isinstance(shown.picture, Volume):
            slot.puppet = slot.puppet or puppet.Puppet()
            image = (slot.graph or slot.target).color_attachments[0]
            whole = seen_size(shown.picture)
            still = shown.still and not shown.picture.rotation
            look = shown.look
            self._bender().prepare(slot.puppet, image, look.pins, look.pieces, whole, still)
        elif slot.puppet:
            puppet.release(slot.puppet)
            slot.puppet = None
        if shown.look.drawn_apart:
            effects = self._effector()
            self._ctx.disable(moderngl.BLEND)
            effects.begin(seen)
            self._place(slot, shown, seen, scene, 1.0)
            effects.finish(into, shown.look, shown.opacity, shown.clock)
        else:
            into.use()
            self._ctx.enable(moderngl.BLEND)
            self._place(slot, shown, size, scene, shown.opacity)

    def _effector(self) -> Effects:
        if self._parent:
            return self._parent._effector()
        self._effects = self._effects or Effects(self._ctx)
        return self._effects

    def _place(self, slot: _Slot, shown: Shown, size, scene: Scene, opacity: float) -> None:
        picture, look = shown.picture, shown.look
        program = self._bender().program if slot.puppet else self._layer[0]
        width, height = size
        if isinstance(picture, Volume):  # déjà en place, dans une image de la taille du cadre
            whole = {"canvas": size, "half_size": (width / 2, height / 2), "lights": 0}
            whole |= {"plane": space.plane(_STILL, size).T.ravel().tolist(), "quarter": 0}
            whole |= {"crop": (0, 0, 1, 1), "flip": (0, 0), "opacity": opacity}
            whole |= {"near": 0.0, "cut_count": 0}
            common.give(program, whole)
            self._draw(self._layer, slot.graph or slot.target)
            return
        natural = picture.natural * height / scene.size[1]
        spot = place(seen_size(picture), look, width, height, natural)
        program["canvas"] = width, height
        program["half_size"] = spot.half_size
        program["plane"] = space.plane(look, size, scene.camera).T.ravel().tolist()
        self._light(program, look, size, scene)
        program["crop"] = (
            look.crop_left,
            look.crop_top,
            1 - look.crop_right,
            1 - look.crop_bottom,
        )
        program["quarter"] = 0 if slot.graph else picture.rotation // 90
        program["flip"] = float(look.flip_h), float(look.flip_v)
        program["opacity"] = opacity
        lens = scene.camera.lens if scene.camera and look.space else space.LENS
        program["near"] = look.near / space.distance(lens) if look.space else 0.0
        program["cut_count"] = len(shown.cuts)
        if shown.cuts:
            program["cuts"] = [*shown.cuts, *[(0.0,) * 3] * (order.MOST_CUTS - len(shown.cuts))]
        if slot.puppet:
            (slot.graph or slot.target).color_attachments[0].use(0)
            self._bender().draw(slot.puppet)
        else:
            self._draw(self._layer, slot.graph or slot.target)

    @staticmethod
    def _light(program, look: Look, size: Size, scene: Scene) -> None:
        """Éclaire un calque, s'il est dans l'espace et s'il y a de la lumière."""
        lights = scene.lights if look.space else ()
        common.give(program, lighting(lights, size))
        solid = space.solid(look, size)
        program["solid"] = solid.T.ravel().tolist()
        if lights:
            program["normal"] = tuple(np.cross(solid[:, 0], solid[:, 1]))
            program["eye"] = tuple(space.eye(size, scene.camera))

    def _load(self, slot: _Slot, shown: Shown, size: Size, scene: Scene) -> None:
        picture, look = shown.picture, shown.look
        solid = isinstance(picture, Volume)
        nested = solid or isinstance(picture, Scene)  # composée à la taille du résultat
        color = look.color, look.zones, look.cutout, shown.revealed
        if look.nodes:
            color += look.nodes, shown.clock
        if solid:
            eyes = (scene.camera, scene.lights) if look.space else (None, ())
            color += _POSE(look), scene.size, eyes
        if slot.picture == picture and slot.color == color:
            if not nested or slot.target.size == size:
                return
        if solid:
            slot.volume = self._target(slot.volume, size)
            zoom = place(picture.size, look, *size, picture.natural * size[1] / scene.size[1])
            light = lighting(eyes[1], size) if eyes[1] else {"lights": -1}
            self._volumes().draw(
                slot.volume, picture, look, zoom.half_size[0] * 2 / picture.size[0], eyes[0], light
            )
            origin = slot.volume.color_attachments[0]
            origin.use(0)
            source = _COMPOSED
        elif nested:
            slot.inner = slot.inner or Compositor(self._ctx, self)
            origin = slot.inner.compose(picture, size, True).color_attachments[0]
            origin.use(0)
            source = _COMPOSED
        else:
            size = picture.size
            if slot.picture is not picture:
                self._send(slot, picture)
            for unit, texture in enumerate(slot.planes):
                texture.use(unit)
            origin, has_alpha = slot.planes[0], len(picture.planes) == 1
            source = {
                "composed": False,
                "has_alpha": has_alpha,
                "luma_weights": _LUMA_WEIGHTS[picture.matrix],
                "full_range": picture.full_range,
                "hdr": _HDR[picture.transfer],
                # 1020 : le blanc sur 10 bits, à la même échelle que 255 sur 8 bits.
                "depth": 65535 / 1020 if slot.planes[0].dtype == "nu2" else 1.0,
                # En 4:2:0, la chrominance est alignée sur la colonne de gauche de chaque paire.
                "chroma_shift": 0.0 if has_alpha else 0.25 / slot.planes[1].width,
            }
        mask = None if nested or not look.subject or picture.mask is None else slot.mask
        cutting = bool(look.screen or mask)
        if cutting:
            done = slot.cut is not None and slot.cut.size == size
            if not done or slot.picture != picture or slot.cut_by != look.cutout:
                slot.cut = self._cutter().apply(slot.cut, size, look, source, mask)
                slot.cut_by = look.cutout
            origin = slot.cut.color_attachments[0]
            origin.use(0)
            source = _COMPOSED
        elif slot.cut is not None:
            common.release(slot.cut)
            slot.cut = None
        self._grade(slot, size, shown, source, origin)
        if cutting and shown.revealed == MATTE:
            slot.target, slot.spare = self._target(slot.spare, size), slot.target
            self._cutter().show_matte(slot.spare, slot.target)
        self._through_nodes(slot, shown)
        (slot.graph or slot.target).color_attachments[0].build_mipmaps()
        slot.picture, slot.color = picture, color
        if slot.puppet:
            slot.puppet.forget()

    def _through_nodes(self, slot: _Slot, shown: Shown) -> None:
        nodes, graph = shown.look.nodes, self._grapher() if shown.look.nodes or slot.graph else None
        if slot.graph:
            graph.give_back(slot.graph)
            slot.graph = None
        if nodes and shown.revealed != MATTE:
            last = -shown.revealed if shown.look.find_part(min(0, shown.revealed)) else OUTPUT
            image, quarter = slot.target.color_attachments[0], shown.picture.rotation // 90
            slot.graph = graph.render(nodes, image, quarter, shown.clock, last)

    def _volumes(self) -> Volumes:
        if self._parent:
            return self._parent._volumes()
        self._solids = self._solids or Volumes(self._ctx)
        return self._solids

    def _bender(self) -> puppet.Bender:
        if self._parent:
            return self._parent._bender()
        if self._puppets is None:
            self._puppets = puppet.Bender(self._ctx, _BENT_LAYER, _BENT_PLACE, self._copy)
        return self._puppets

    def _grapher(self) -> Graph:
        """Créé au premier graphe, et partagé avec les séquences imbriquées."""
        if self._parent:
            return self._parent._grapher()
        if self._graph is None:
            self._graph = Graph(self._ctx, self._grader, self._cutter(), self._blurrer())
        return self._graph

    def _send(self, slot: _Slot, picture: Picture) -> None:
        """Envoie une image à la carte graphique."""
        channels = 4 if len(picture.planes) == 1 else 1
        sizes = [(p.shape[1], p.shape[0]) for p in picture.planes]
        dtype = "nu2" if picture.planes[0].dtype == np.uint16 else "f1"
        wanted = [(s, channels, dtype) for s in sizes]
        if [(t.size, t.components, t.dtype) for t in slot.planes] != wanted:
            for texture in slot.planes:
                texture.release()
            slot.planes = [self._ctx.texture(s, channels, alignment=1, dtype=dtype) for s in sizes]
            for texture in slot.planes:
                texture.repeat_x = texture.repeat_y = False
        for texture, plane in zip(slot.planes, picture.planes, strict=True):
            texture.write(plane, alignment=1)
        if picture.mask is None:
            return
        size = picture.mask.shape[1], picture.mask.shape[0]
        if slot.mask is None or slot.mask.size != size:
            if slot.mask is not None:
                slot.mask.release()
            slot.mask = self._ctx.texture(size, 1, alignment=1)
            slot.mask.repeat_x = slot.mask.repeat_y = False
        slot.mask.write(picture.mask, alignment=1)

    def _cutter(self) -> Cutout:
        """Créé au premier fond à retirer, et partagé avec les séquences imbriquées."""
        if self._parent:
            return self._parent._cutter()
        self._cutout = self._cutout or Cutout(self._ctx)
        return self._cutout

    def _blurrer(self) -> Blur:
        if self._parent:
            return self._parent._blurrer()
        self._blur = self._blur or Blur(self._ctx)
        return self._blur

    def _grade(
        self, slot: _Slot, size: Size, shown: Shown, source: dict, origin: moderngl.Texture
    ) -> None:
        """Convertit et étalonne les textures déjà en place, dans la cible du calque. `source`
        dit comment les lire, et `origin` est la première."""
        slot.target = self._target(slot.target, size)
        slot.target.use()
        self._graded(self._decode, source, shown.look)
        width, height = size if isinstance(shown.picture, Volume) else seen_size(shown.picture)
        for one in shown.look.zones:
            revealed = one.id == shown.revealed
            if not one.acts and not revealed:
                continue
            slot.target, slot.spare = self._target(slot.spare, size), slot.target
            before = slot.spare.color_attachments[0]
            if one.blur:
                upright = size[0] if shown.picture.rotation % 180 else size[1]
                self._blurrer().apply(before, one.blur * zone.WIDEST * upright).use(_BLURRED)
                origin.use(0)
            before.use(_BEFORE)
            slot.target.use()
            zone.apply(self._zone[0], one, width / height)
            place = {"quarter": shown.picture.rotation // 90, "revealed": revealed}
            place["blurred"] = one.blur > 0
            self._graded(self._zone, source | place, one)
            if revealed:
                break

    def _graded(self, shader, values: dict, grade: Grade) -> None:
        common.give(shader[0], values)
        self._grader.apply(shader[0], grade)
        self._draw(shader, None)

    def _target(
        self, current: moderngl.Framebuffer | None, size: Size, dtype: str = "f2"
    ) -> moderngl.Framebuffer:
        return common.target(self._ctx, current, size, dtype)
