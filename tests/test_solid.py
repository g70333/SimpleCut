"""Objets 3D importés et titres en relief."""

import base64
import json
import struct
from io import BytesIO

import numpy as np
import pytest
from PIL import Image
from test_effects import compositor, shot  # noqa: F401

from simplecut.core.commands import Engine
from simplecut.core.model import ProjectError, Title, from_dict, to_dict
from simplecut.export.convert import refusal
from simplecut.export.formats import FORMATS
from simplecut.export.job import Settings, describe, run
from simplecut.media import relief
from simplecut.media.gltf import ModelReader, load
from simplecut.media.source import probe
from simplecut.media.title import draw_title, layout_of, prepare, title_size

SIDES = [  # normale, droite, haut, dans les axes du glTF
    ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
    ((1, 0, 0), (0, 0, -1), (0, 1, 0)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
    ((0, 1, 0), (1, 0, 0), (0, 0, -1)), ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
]  # fmt: skip


def box(size=(1, 1, 1), color=(1, 0, 0, 1), node=None, material=None, skin=None, **more):
    """Un pavé, une couleur ou une image sur chaque face."""
    places, normals, uvs, order = [], [], [], []
    for normal, right, up in np.array(SIDES, float):
        first = len(places)
        for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            places.append((normal + x * right + y * up) / 2 * size)
            normals.append(normal)
            uvs.append(((x + 1) / 2, (1 - y) / 2))
        order += [first + i for i in (0, 1, 2, 0, 2, 3)]
    parts = [np.array(a, "<f4").tobytes() for a in (places, normals, uvs)]
    parts.append(np.array(order, "<u2").tobytes())
    views, data = [], b""
    for part in parts:
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(part)})
        data += part
    kinds = ((5126, 24, "VEC3"), (5126, 24, "VEC3"), (5126, 24, "VEC2"), (5123, 36, "SCALAR"))
    base = {"baseColorFactor": color, "metallicFactor": 0}
    info = {
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0} | (node or {})],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                                    "indices": 3, "material": 0}]}],
        "accessors": [{"bufferView": i, "componentType": kind, "count": count, "type": shape}
                      for i, (kind, count, shape) in enumerate(kinds)],
        "bufferViews": views,
        "materials": [{"pbrMetallicRoughness": base} | (material or {})],
        "buffers": [{"byteLength": len(data)}],
    }  # fmt: skip
    if skin:
        base["baseColorTexture"] = {"index": 0}
        info |= {"textures": [{"source": 0}], "images": [{"uri": skin}]}
    return info | more, data


def glb(path, info, data):
    text = json.dumps(info).encode()
    text += b" " * (-len(text) % 4)
    body = struct.pack("<I4s", len(text), b"JSON") + text
    body += struct.pack("<I4s", len(data), b"BIN\0") + data
    path.write_bytes(b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body)
    return str(path)


def gltf(path, info, data, uri=None):
    uri = uri or "data:application/octet-stream;base64," + base64.b64encode(data).decode()
    info["buffers"][0]["uri"] = uri
    path.write_text(json.dumps(info))
    return str(path)


def scene(path, **look):
    engine = Engine()
    engine.run("set_format", fps="30", width=320, height=180)
    engine.run("add_media", **probe(path))
    engine.run("add_clip", media_id=engine.project.media[0].id)
    if look:
        engine.run("set_look", clip_ids=[engine.project.clips[0].id], **look)
    return engine


def titled(**values):
    engine = Engine()
    engine.run("set_format", fps="30", width=320, height=180)
    engine.run(
        "add_title", start=0, length=60, **{"text": "HI", "size": 600, "font": "Inter"} | values
    )
    return engine


def seen(compositor, engine, **look):  # noqa: F811
    if look:
        engine.run("set_look", clip_ids=[engine.project.clips[0].id], **look)
    return shot(compositor, engine.project, 0)


# --- Lecture


def test_a_model_is_read_from_both_formats(tmp_path):
    info, data = box((2, 1, 4))
    one = load(glb(tmp_path / "a.glb", info, data))
    two = load(gltf(tmp_path / "a.gltf", *box((2, 1, 4))))
    (tmp_path / "loin.bin").write_bytes(data)
    three = load(gltf(tmp_path / "b.gltf", *box((2, 1, 4)), uri="loin.bin"))
    for volume in (one, two, three):
        assert np.allclose(volume.reach, (0.25, 0.125, 0.5))
        assert volume.size == (1.0, 0.25)  # en pivotant, il est large de sa profondeur
        assert len(volume.meshes[0].triangles) == 12
    found = probe(str(tmp_path / "a.glb"))
    assert (
        found["is_image"]
        and found["has_video"]
        and (found["width"], found["height"]) == (1000, 250)
    )
    media = scene(str(tmp_path / "a.glb")).project.media[0]
    assert media.is_model and "objet 3D" in refusal(media, FORMATS["png"])


def test_nodes_place_turn_and_mirror(tmp_path):
    turned = {"rotation": [0, 0, 2**-0.5, 2**-0.5], "scale": [1, 1, -1], "translation": [5, 6, 7]}
    volume = load(glb(tmp_path / "a.glb", *box((2, 1, 1), node=turned)))
    assert np.allclose(volume.reach, (0.25, 0.5, 0.25))
    mesh = volume.meshes[0]
    a, b, c = (mesh.vertices[mesh.triangles[:, i], :3] for i in range(3))
    away = (np.cross(b - a, c - a) * mesh.vertices[mesh.triangles[:, 0], 3:6]).sum(axis=1)
    assert (away > 0).all()  # l'endroit reste à l'endroit, même dans un miroir


def test_a_skeleton_holds_its_mesh(tmp_path):
    info, data = box((1, 1, 1))
    joints, weights = np.zeros((24, 4), "u1"), np.tile(np.array([1, 0, 0, 0], "<f4"), (24, 1))
    start = len(data)
    data += joints.tobytes() + weights.tobytes()
    info["bufferViews"] += [{"buffer": 0, "byteOffset": start, "byteLength": 96},
                            {"buffer": 0, "byteOffset": start + 96, "byteLength": 384}]  # fmt: skip
    info["accessors"] += [
        {"bufferView": 4, "componentType": 5121, "count": 24, "type": "VEC4"},
        {"bufferView": 5, "componentType": 5126, "count": 24, "type": "VEC4"},
    ]
    info["meshes"][0]["primitives"][0]["attributes"] |= {"JOINTS_0": 4, "WEIGHTS_0": 5}
    info["nodes"] = [{"mesh": 0, "skin": 0}, {"scale": [3, 1, 1]}]
    info["scenes"][0]["nodes"] = [0, 1]
    info["skins"] = [{"joints": [1]}]
    info["buffers"][0]["byteLength"] = len(data)
    assert np.allclose(load(glb(tmp_path / "a.glb", info, data)).reach, (0.5, 1 / 6, 1 / 6))


@pytest.mark.parametrize(
    "change, message",
    [
        ({"asset": {"version": "1.0"}}, "version 2"),
        ({"extensionsRequired": ["KHR_draco_mesh_compression"]}, "draco"),
        ({"meshes": [{"primitives": [{"attributes": {"POSITION": 99}}]}]}, "abîmé"),
        ({"nodes": [{"children": [0]}]}, "abîmé"),
        ({"nodes": [{}]}, "aucune forme"),
        ({"buffers": [{"byteLength": 9, "uri": "../secret.bin"}]}, "hors de son dossier"),
        ({"buffers": [{"byteLength": 9, "uri": "http://exemple.fr/a.bin"}]}, "hors de son dossier"),
        ({"buffers": [{"byteLength": 9, "uri": "absent.bin"}]}, "manque un fichier"),
    ],
)
def test_a_bad_model_is_refused(tmp_path, change, message):
    (tmp_path / "secret.bin").write_bytes(b"0" * 2000)
    folder = tmp_path / "objet"
    folder.mkdir()
    info, data = box()
    with pytest.raises(ProjectError, match=message):
        probe(glb(folder / "a.glb", info | change, data))


def test_broken_files_are_refused(tmp_path):
    whole = glb(tmp_path / "a.glb", *box())
    data = open(whole, "rb").read()
    for index, part in enumerate((b"", b"glTF", data[:40], data[:-200], b"\xff" * 99, b"[]")):
        path = tmp_path / f"{index}.glb"
        path.write_bytes(part)
        with pytest.raises(ProjectError):
            probe(str(path))


def test_a_thumbnail_needs_no_graphics_card(tmp_path):
    image = ModelReader(glb(tmp_path / "a.glb", *box())).thumbnail(0, 45)
    assert image.shape == (90, 160, 3) and image[45, 80, 0] > 120 > 60 > image[45, 80, 1]
    assert abs(int(image[2, 2, 0]) - int(image[2, 2, 2])) < 2  # le fond


# --- Dessin


def test_a_model_is_drawn_in_perspective(compositor, tmp_path):  # noqa: F811
    engine = scene(glb(tmp_path / "a.glb", *box()))
    assert engine.project.clips[0].look.scale == 0.6
    image = seen(compositor, engine)
    assert image[90, 160, 0] > 240 and image[90, 160, 1] < 60
    # La face avant est plus près que le plan du cadre : 0,6 / (1 - 0,3 / 1,374) = 0,77
    wide = (image[90, :, 0] > 128).sum()
    assert wide == pytest.approx(0.768 * 180, abs=2)
    behind = seen(compositor, engine, z=1.0)
    assert (behind[90, :, 0] > 128).sum() < 0.65 * wide
    side = seen(compositor, engine, z=0.0, turn_y=45.0)
    assert (side[90, :, 0] > 60).sum() > wide
    assert side[90, 110, 0] > side[90, 210, 0] + 20  # la lampe du studio est à gauche


def test_a_texture_is_upright_and_flips(compositor, tmp_path):  # noqa: F811
    picture = Image.new("RGBA", (2, 2))
    for at, color in (((0, 0), "red"), ((1, 0), "lime"), ((0, 1), "blue"), ((1, 1), "white")):
        picture.putpixel(at, Image.new("RGBA", (1, 1), color).getpixel((0, 0)))
    held = BytesIO()
    picture.resize((64, 64), Image.Resampling.NEAREST).save(held, "png")
    uri = "data:image/png;base64," + base64.b64encode(held.getvalue()).decode()
    engine = scene(glb(tmp_path / "a.glb", *box(color=(1, 1, 1, 1), skin=uri)))

    def corners(image):
        spots = image[60, 130], image[60, 190], image[120, 130], image[120, 190]
        return ["".join("x" if n > 150 else "." for n in spot) for spot in spots]

    assert corners(seen(compositor, engine)) == ["x..", ".x.", "..x", "xxx"]
    assert corners(seen(compositor, engine, flip_h=True)) == [".x.", "x..", "xxx", "..x"]
    assert corners(seen(compositor, engine, flip_h=False, crop_left=0.5))[0] == "..."


def test_game_textures_stay_sharp(compositor, tmp_path):  # noqa: F811
    held = BytesIO()
    Image.fromarray(np.array([[[0], [255]]], "u1").repeat(3, 2).repeat(2, 0)).save(held, "png")
    uri = "data:image/png;base64," + base64.b64encode(held.getvalue()).decode()
    middling = []
    for sampler in ({}, {"magFilter": 9728}):
        info, data = box(color=(1, 1, 1, 1), skin=uri, samplers=[sampler])
        info["textures"][0]["sampler"] = 0
        engine = scene(glb(tmp_path / f"{len(middling)}.glb", info, data))
        row = seen(compositor, engine)[90, 100:220, 0]
        middling.append(((row > 80) & (row < 200)).sum())
    assert middling[0] > 20 and middling[1] <= 2


def test_only_two_sided_faces_show_their_back(compositor, tmp_path):  # noqa: F811
    for name, both in (("un", False), ("deux", True)):
        info, data = box(material={"doubleSided": both})
        info["accessors"][3]["count"] = 6  # la seule face avant
        engine = scene(glb(tmp_path / f"{name}.glb", info, data))
        assert seen(compositor, engine)[90, 160, 0] > 200
        assert (seen(compositor, engine, turn_y=180.0)[90, 160, 0] > 100) == both
        assert (seen(compositor, engine, turn_y=180.0, flip_h=True)[90, 160, 0] > 100) == both


def test_lights_effects_and_grading_reach_a_model(compositor, tmp_path):  # noqa: F811
    engine = scene(glb(tmp_path / "a.glb", *box(color=(1, 1, 1, 1))))
    clip = engine.project.clips[0].id
    bright = seen(compositor, engine)[90, 160]
    engine.run("add_rig", kind="light", start=0, length=60, seen=[clip], light_color="#0000ff",
               x=0.0, y=0.0, z=-1.5, light_fill=0.0)  # fmt: skip
    red, _green, blue = seen(compositor, engine)[90, 160]
    assert blue > 150 and red < 20 < bright[0]
    assert seen(compositor, engine, space=False)[90, 160, 0] == bright[0]
    assert (seen(compositor, engine, saturation=0.0, exposure=-2.0)[90, 160] < 160).all()
    soft = seen(compositor, engine, exposure=0.0, blur=0.5)
    assert 5 < soft[90, 85, 0] < 250


def test_a_model_is_exported_as_seen(compositor, tmp_path):  # noqa: F811
    engine = scene(glb(tmp_path / "a.glb", *box()), turn_y=30.0, turn_x=20.0)
    image = seen(compositor, engine)
    run(describe(engine.project, str(tmp_path / "vu.png"), Settings("png", still=True)))
    out = np.asarray(Image.open(tmp_path / "vu.png").convert("RGB")).astype(int)
    assert np.abs(out - image).max() <= 2


# --- Titres en relief


def test_relief_is_saved_and_checked():
    engine = titled(depth=0.4, metal=0.5, side_color="#102030")
    assert from_dict(to_dict(engine.project)) == engine.project
    clip = engine.project.clips[0].id
    for wrong in ({"depth": -1}, {"bevel": 2}, {"side_color": "bleu"}):
        with pytest.raises(ProjectError):
            engine.run("set_title", clip_ids=[clip], **wrong)


@pytest.mark.parametrize("font", ["Inter", "Playfair Display", "Press Start 2P", "Creepster"])
def test_letters_are_cut_into_triangles_without_a_gap(font):
    prepare()
    title = Title("AaBg&%8@Rô§\nœ#ij?Q", font=font)
    for _spot, rings in relief._shapes(layout_of(title, 200 / title.size).path()):
        points = np.concatenate(rings)
        order = relief._triangulated(tuple(ring.tobytes() for ring in rings))
        a, b, c = (points[order[:, i]].T for i in range(3))
        whole = sum(map(relief._area, rings))
        assert np.abs(relief._cross(a, b, c)).sum() / 2 == pytest.approx(whole, rel=2e-3)


def test_relief_keeps_the_size_and_the_color(compositor):  # noqa: F811
    title = Title("HI", size=600, color="#c86432")
    assert relief.solid_title(title, 180).size == title_size(title, 180)
    flat = seen(compositor, titled(color="#c86432"))
    engine = titled(color="#c86432", depth=0.01, bevel=0.0)
    raised = seen(compositor, engine)
    inside = (np.abs(flat - [200, 100, 50]).max(axis=2) < 2)[2:-2, 2:-2]
    assert inside.sum() > 2000
    close = np.abs(raised - [200, 100, 50]).max(axis=2)[2:-2, 2:-2] < 3
    assert (close & inside).sum() > 0.97 * inside.sum()


def test_sides_have_their_own_color(compositor):  # noqa: F811
    engine = titled(depth=0.8, side_color="#0000ff", bevel=0.0)
    image = seen(compositor, engine, turn_y=50.0)
    only_blue = (image[..., 2] > 80) & (image[..., 0] < 20)
    assert only_blue.sum() > 500
    engine = titled(depth=0.8, box=1.0, box_color="#00ff00", outline=20, outline_color="#ff0000")
    image = seen(compositor, engine)
    for channel in range(3):
        others = np.delete(image, channel, axis=2).max(axis=2)
        assert ((image[..., channel] > 200) & (others < 60)).sum() > 200 or channel == 2
    assert (image.min(axis=2) > 240).sum() > 1000


def test_an_empty_title_has_no_relief(compositor):  # noqa: F811
    assert seen(compositor, titled(text=" ", depth=0.5)).max() == 0
    assert draw_title(Title(" "), 180, 1.0).size[0] > 0
