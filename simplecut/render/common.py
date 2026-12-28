"""Ce que partagent les étapes du rendu : programmes, cibles, lecture de l'image d'un calque."""

from __future__ import annotations

import moderngl

Shader = tuple[moderngl.Program, moderngl.VertexArray]
Size = tuple[int, int]

FULLSCREEN = """
#version 330 core
uniform bool flip = false;
out vec2 uv;
void main() {
    // La ligne 0 des textures est le haut de l'image.
    uv = vec2(gl_VertexID & 1, gl_VertexID >> 1);
    vec2 position = uv * 2.0 - 1.0;
    if (flip) position.y = -position.y;
    gl_Position = vec4(position, 0.0, 1.0);
}
"""

# Début d'un shader qui lit l'image d'origine d'un calque.
SOURCE = """
#version 330 core
uniform sampler2D plane_y, plane_u, plane_v;
uniform bool has_alpha;    // plane_y contient alors du RGBA
uniform bool composed;     // déjà linéaire et prémultipliée
uniform vec2 luma_weights; // Kr, Kb
uniform bool full_range;
uniform float chroma_shift;
uniform float depth;       // ramène les plans sur 10 bits à l'échelle de ceux sur 8 bits
uniform int hdr;           // 0 : non, 1 : PQ, 2 : HLG
in vec2 uv;

// Le calcul de `media/hdr.py`, où il est expliqué.
const float M1 = 1305.0 / 8192.0, M2 = 2523.0 / 32.0;
const float C1 = 107.0 / 128.0, C2 = 2413.0 / 128.0, C3 = 2392.0 / 128.0;
const float PEAK = 1000.0, WHITE = 203.0;

float pq(float nits) {
    float power = pow(max(nits, 0.0) / 10000.0, M1);
    return pow((C1 + C2 * power) / (1.0 + C3 * power), M2);
}

vec3 nits(vec3 code) {
    vec3 power = pow(max(code, 0.0), vec3(1.0 / M2));
    return 10000.0 * pow(max(power - C1, 0.0) / (C2 - C3 * power), vec3(1.0 / M1));
}

float rolled(float light) {
    float top = pq(PEAK), white = pq(WHITE) / top, knee = 1.5 * white - 0.5;
    float code = min(pq(light) / top, 1.0);
    if (code >= knee) {
        float t = (code - knee) / (1.0 - knee), t2 = t * t, t3 = t2 * t;
        code = (2.0 * t3 - 3.0 * t2 + 1.0) * knee + (t3 - 2.0 * t2 + t) * (1.0 - knee)
             + (3.0 * t2 - 2.0 * t3) * white;
    }
    return nits(vec3(code * top)).x;
}

vec3 to_sdr(vec3 rgb) {
    rgb = clamp(rgb, 0.0, 1.0);
    vec3 light;
    if (hdr == 1) light = nits(rgb);
    else {
        vec3 high = (exp((rgb - 0.55991073) / 0.17883277) + 0.28466892) / 12.0;
        vec3 scene = mix(rgb * rgb / 3.0, high, step(0.5, rgb));
        light = PEAK * pow(max(dot(scene, vec3(0.2627, 0.6780, 0.0593)), 1e-6), 0.2) * scene;
    }
    light = vec3(dot(light, vec3(1.6605, -0.5876, -0.0728)),
                 dot(light, vec3(-0.1246, 1.1329, -0.0083)),
                 dot(light, vec3(-0.0182, -0.1006, 1.1187)));
    float brightest = max(max(light.r, light.g), max(light.b, 1e-4));
    light *= rolled(brightest) / brightest / WHITE;
    return pow(clamp(light, 0.0, 1.0), vec3(1.0 / 2.4));
}

vec3 to_rgb(vec3 yuv) {
    yuv *= depth;
    if (full_range) yuv -= vec3(0.0, 128.0, 128.0) / 255.0;
    else yuv = (yuv * 255.0 - vec3(16.0, 128.0, 128.0)) / vec3(219.0, 224.0, 224.0);
    float kr = luma_weights.x, kb = luma_weights.y;
    float r = yuv.x + 2.0 * (1.0 - kr) * yuv.z;
    float b = yuv.x + 2.0 * (1.0 - kb) * yuv.y;
    vec3 rgb = vec3(r, (yuv.x - kr * r - kb * b) / (1.0 - kr - kb), b);
    return hdr == 0 ? rgb : to_sdr(rgb);
}

vec3 from_yuv(vec2 at) {
    vec2 chroma = at + vec2(chroma_shift, 0.0);
    return to_rgb(vec3(texture(plane_y, at).r, texture(plane_u, chroma).r,
                       texture(plane_v, chroma).r));
}

// Encodée pour l'écran, sauf dans une image composée.
vec4 original(vec2 at) {
    vec4 source = has_alpha ? texture(plane_y, at) : vec4(from_yuv(at), 1.0);
    return composed ? vec4(source.rgb / max(source.a, 1e-5), source.a)
                    : vec4(clamp(source.rgb, 0.0, 1.0), source.a);
}
"""
PLANES = ("plane_y", "plane_u", "plane_v")  # aux premières places


def shader(ctx: moderngl.Context, fragment: str, vertex: str = FULLSCREEN) -> Shader:
    program = ctx.program(vertex_shader=vertex, fragment_shader=fragment)
    return program, ctx.vertex_array(program, [])


def give(program: moderngl.Program, values: dict) -> None:
    """Donne ces réglages à un programme, qui peut ne pas se servir de tous."""
    for name, value in values.items():
        uniform = program.get(name, None)
        if uniform is not None:
            uniform.value = value


def draw(shader: Shader, target: moderngl.Framebuffer | None = None) -> None:
    if target is not None:
        target.use()
    shader[1].render(moderngl.TRIANGLE_STRIP, vertices=4)


def target(
    ctx: moderngl.Context,
    current: moderngl.Framebuffer | None,
    size: tuple[int, int],
    dtype: str = "f2",
    count: int = 1,
) -> moderngl.Framebuffer:
    """Une cible de cette taille et de ce type : `current` si elle convient, sinon une neuve."""
    if current is not None:
        if current.size == size and current.color_attachments[0].dtype == dtype:
            return current
        release(current)
    textures = [ctx.texture(size, 4, dtype=dtype) for _ in range(count)]
    for texture in textures:
        texture.filter = moderngl.LINEAR, moderngl.LINEAR  # build_mipmaps change ce réglage
        texture.repeat_x = texture.repeat_y = False
    return ctx.framebuffer(textures)


def release(target: moderngl.Framebuffer) -> None:
    for texture in target.color_attachments:
        texture.release()
    target.release()
