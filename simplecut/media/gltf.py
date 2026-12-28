"""Lecture des objets 3D au format glTF 2.0 (.gltf et .glb), dans leur pose de repos.

Un fichier vient de n'importe où : il ne fait lire que ce qui est à côté de lui.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import struct
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote, unquote_to_bytes

import av
import numpy as np

from ..core.model import ProjectError
from .solid import PLACE, Material, Mesh, Skin, Volume, sketch, vertices

_KNOWN = {
    "KHR_materials_emissive_strength", "KHR_materials_unlit", "KHR_mesh_quantization",
    "KHR_texture_transform",
}  # fmt: skip
_TYPES = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_SIZES = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
_UPRIGHT = np.diag([1.0, -1.0, -1.0, 1.0])  # le glTF a y vers le haut et regarde vers l'avant
_CLAMPED, _MIRRORED, _NEAREST = 33071, 33648, 9728
_LARGEST = 4096  # côté d'une texture
_MOST = 20_000_000  # triangles
_BROKEN = (KeyError, IndexError, TypeError, ValueError, AttributeError, struct.error,
           RecursionError, av.error.FFmpegError)  # fmt: skip


def load(path: str) -> Volume:
    """L'objet, centré, dans son unité. Sa taille est celle qu'il occupe en pivotant."""
    try:
        state = os.stat(path)
        return _load(path, state.st_mtime_ns, state.st_size)
    except OSError as error:
        raise ProjectError(f"Lecture impossible : {error.strerror or error}") from error


@lru_cache(maxsize=8)
def _load(path: str, _changed: int, _length: int) -> Volume:
    try:
        return _File(path).volume()
    except ProjectError:
        raise  # c'est aussi une ValueError
    except _BROKEN as error:
        raise ProjectError("Objet 3D illisible : le fichier est abîmé") from error


class ModelReader:
    """Un objet 3D, lu comme une photo."""

    def __init__(self, path: str):
        try:
            self._volume = load(path)
        except ProjectError as error:
            raise OSError(str(error)) from error

    def picture_at(self, _time, _until=None) -> Volume:
        return self._volume

    def thumbnail(self, _moment, height: int, _exact=False) -> np.ndarray:
        return sketch(self._volume, 2 * height)

    def close(self) -> None:
        pass


class _File:
    def __init__(self, path: str):
        self._folder = Path(path).resolve().parent
        data, self._inside = Path(path).read_bytes(), None
        if data[:4] == b"glTF":
            data = self._unpack(data)
        self._data = json.loads(data)
        if not str(self._data["asset"]["version"]).startswith("2"):
            raise ProjectError("Seule la version 2 du format glTF est lue")
        if missing := set(self._data.get("extensionsRequired", ())) - _KNOWN:
            names = ", ".join(sorted(missing))
            raise ProjectError(f"Cet objet 3D est enregistré avec une option non gérée : {names}")
        self._buffers: dict[int, bytes] = {}
        self._skins: dict[int, Skin | None] = {}
        self._materials: dict[int, Material] = {}
        self._places: dict[int, np.ndarray] = {}

    def _unpack(self, data: bytes) -> bytes:
        """Sépare les deux parties d'un .glb : sa description, puis ses nombres."""
        if struct.unpack_from("<I", data, 4)[0] != 2:
            raise ProjectError("Seule la version 2 du format glTF est lue")
        at, described = 12, b""
        while at + 8 <= len(data):
            length, kind = struct.unpack_from("<I4s", data, at)
            part, at = data[at + 8 : at + 8 + length], at + 8 + length
            if kind == b"JSON":
                described = part
            elif kind == b"BIN\0" and self._inside is None:
                self._inside = part
        return described

    def _all(self, name: str) -> list[dict]:
        return self._data.get(name, [])

    # --- Nombres

    def _read_uri(self, uri: str) -> bytes:
        if uri.startswith("data:"):
            head, _, body = uri.partition(",")
            try:
                return (
                    base64.b64decode(body) if head.endswith(";base64") else unquote(body).encode()
                )
            except binascii.Error as error:
                raise ValueError(uri[:40]) from error
            return unquote_to_bytes(body)
        path = (self._folder / unquote(uri)).resolve()
        if "://" in uri or not path.is_relative_to(self._folder):
            raise ProjectError("Cet objet 3D demande un fichier hors de son dossier")
        try:
            return path.read_bytes()
        except OSError as error:
            raise ProjectError(
                f"Il manque un fichier à côté de l'objet 3D : {path.name}"
            ) from error

    def _view(self, number: int) -> tuple[bytes, int]:
        """Morceau d'un tampon, et l'écart entre deux de ses éléments, 0 s'ils se touchent."""
        view = self._all("bufferViews")[number]
        index = view["buffer"]
        if index not in self._buffers:
            uri = self._all("buffers")[index].get("uri")
            self._buffers[index] = self._read_uri(uri) if uri else self._inside
        start = view.get("byteOffset", 0)
        data = memoryview(self._buffers[index])[start : start + view["byteLength"]]
        return data, view.get("byteStride", 0)

    def _array(self, view: int, offset: int, kind: int, count: int, width: int) -> np.ndarray:
        data, stride = self._view(view)
        kind = np.dtype(_TYPES[kind])
        stride = stride or kind.itemsize * width
        return np.ndarray((count, width), kind, data, offset, (stride, kind.itemsize))

    def _values(self, number: int) -> np.ndarray:
        """Un tableau du fichier, une ligne par élément."""
        info = self._all("accessors")[number]
        count, width, kind = info["count"], _SIZES[info["type"]], info["componentType"]
        if "bufferView" in info:
            offset = info.get("byteOffset", 0)
            found = self._array(info["bufferView"], offset, kind, count, width)
        else:
            if count > 3 * _MOST:
                raise ValueError(count)
            found = np.zeros((count, width), _TYPES[kind])
        if sparse := info.get("sparse"):
            found, few = found.copy(), sparse["count"]
            where, what = sparse["indices"], sparse["values"]
            rows = self._array(
                where["bufferView"], where.get("byteOffset", 0), where["componentType"], few, 1
            )
            found[rows[:, 0]] = self._array(
                what["bufferView"], what.get("byteOffset", 0), kind, few, width
            )
        if info.get("normalized") and found.dtype.kind in "iu":
            return np.maximum(found / np.iinfo(found.dtype).max, -1.0).astype(np.float32)
        return found

    # --- Matières

    def _skin(self, use: dict | None) -> Skin | None:
        if use is None:
            return None
        number = use["index"]
        if number not in self._skins:
            texture = self._all("textures")[number]
            self._skins[number] = None  # une image d'un format inconnu est laissée de côté
            if "source" in texture:
                sampler = self._all("samplers")[texture["sampler"]] if "sampler" in texture else {}
                self._skins[number] = Skin(
                    self._pixels(self._all("images")[texture["source"]]),
                    sampler.get("magFilter") == _NEAREST,
                    tuple(sampler.get(way) != _CLAMPED for way in ("wrapS", "wrapT")),
                    tuple(sampler.get(way) == _MIRRORED for way in ("wrapS", "wrapT")),
                )
        return self._skins[number]

    def _pixels(self, image: dict) -> np.ndarray:
        inside = "bufferView" in image
        data = self._view(image["bufferView"])[0] if inside else self._read_uri(image["uri"])
        with av.open(BytesIO(bytes(data))) as container:
            pixels = next(container.decode(video=0)).to_ndarray(format="rgba")
        while max(pixels.shape[:2]) > _LARGEST:
            h, w = (n // 2 * 2 for n in pixels.shape[:2])
            four = pixels[:h, :w].reshape(h // 2, 2, w // 2, 2, 4)
            pixels = four.mean(axis=(1, 3)).astype(np.uint8)
        return pixels

    def _material(self, number: int | None) -> Material:
        if number is None:
            return Material(two_sided=False)
        if number not in self._materials:
            info = self._all("materials")[number]
            base, more = info.get("pbrMetallicRoughness", {}), info.get("extensions", {})
            strength = more.get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1.0)
            mode = info.get("alphaMode", "OPAQUE")
            self._materials[number] = Material(
                color=tuple(map(float, base.get("baseColorFactor", (1, 1, 1, 1)))),
                metal=float(base.get("metallicFactor", 1)),
                rough=float(base.get("roughnessFactor", 1)),
                glow=tuple(float(n) * strength for n in info.get("emissiveFactor", (0, 0, 0))),
                skin=self._skin(base.get("baseColorTexture")),
                metal_skin=self._skin(base.get("metallicRoughnessTexture")),
                bumps=self._skin(info.get("normalTexture")),
                glow_skin=self._skin(info.get("emissiveTexture")),
                shade_skin=self._skin(info.get("occlusionTexture")),
                see_through=mode == "BLEND",
                cutoff=float(info.get("alphaCutoff", 0.5)) if mode == "MASK" else 0.0,
                unlit="KHR_materials_unlit" in more,
                two_sided=bool(info.get("doubleSided")),
            )
        return self._materials[number]

    def _uv(self, part: dict) -> np.ndarray | None:
        """Place dans la texture principale. Les autres textures suivent la même."""
        use = {}
        if "material" in part:
            info = self._all("materials")[part["material"]]
            base = info.get("pbrMetallicRoughness", {})
            use = base.get("baseColorTexture") or info.get("emissiveTexture") or {}
        moved = use.get("extensions", {}).get("KHR_texture_transform", {})
        number = part["attributes"].get(f"TEXCOORD_{moved.get('texCoord', use.get('texCoord', 0))}")
        if number is None:
            return None
        uv = self._values(number)[:, :2].astype(np.float32)
        if moved:
            angle = moved.get("rotation", 0.0)
            c, s = np.cos(angle), np.sin(angle)
            uv = uv * np.array(moved.get("scale", (1, 1)))
            uv = uv @ np.array([[c, -s], [s, c]]) + np.array(moved.get("offset", (0, 0)))
        return uv

    # --- Formes

    def _own(self, node: dict) -> np.ndarray:
        if "matrix" in node:
            return np.array(node["matrix"], float).reshape(4, 4).T
        x, y, z, w = node.get("rotation", (0, 0, 0, 1))
        turn = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        place = np.eye(4)
        place[:3, :3] = turn * np.array(node.get("scale", (1, 1, 1)), float)
        place[:3, 3] = node.get("translation", (0, 0, 0))
        return place

    def _walk(self) -> None:
        """Met en place tous les nœuds de la scène."""
        nodes, scenes = self._all("nodes"), self._all("scenes")
        if scenes:
            roots = scenes[self._data.get("scene", 0)].get("nodes", [])
        else:
            inner = {child for node in nodes for child in node.get("children", ())}
            roots = [i for i in range(len(nodes)) if i not in inner]
        waiting = [(i, np.eye(4)) for i in roots]
        while waiting:
            number, above = waiting.pop()
            if number in self._places:
                raise ValueError(number)  # un nœud n'a qu'un parent
            self._places[number] = place = above @ self._own(nodes[number])
            waiting += [(child, place) for child in nodes[number].get("children", ())]

    def _bent(self, skin: dict, part: dict) -> np.ndarray:
        """Une matrice par sommet, pour une forme portée par un squelette."""
        joints = np.array([self._places.get(i, np.eye(4)) for i in skin["joints"]])
        if "inverseBindMatrices" in skin:
            back = self._values(skin["inverseBindMatrices"]).reshape(-1, 4, 4)
            joints = joints @ back[: len(joints)].transpose(0, 2, 1)
        found, given, index = 0.0, 0.0, 0
        while f"JOINTS_{index}" in part["attributes"]:
            bones = self._values(part["attributes"][f"JOINTS_{index}"]).astype(int)
            shares = self._values(part["attributes"][f"WEIGHTS_{index}"]).astype(float)
            found = found + np.einsum("nk,nkij->nij", shares, joints[bones])
            given, index = given + shares.sum(axis=1), index + 1
        return found / np.maximum(given, 1e-6)[:, None, None]

    def _mesh(self, part: dict, place: np.ndarray, skin: dict | None) -> Mesh | None:
        spots = self._values(part["attributes"]["POSITION"]).astype(float)
        if "indices" in part:
            order = self._values(part["indices"])[:, 0].astype(np.uint32)
        else:
            order = np.arange(len(spots), dtype=np.uint32)
        triangles = _triangles(order, part.get("mode", 4))
        if not len(triangles):
            return None  # des points ou des lignes
        if triangles.max() >= len(spots):
            raise IndexError(triangles.max())
        if skin and "JOINTS_0" in part["attributes"]:
            place = self._bent(skin, part)
        place = _UPRIGHT @ place
        turn, shift = place[..., :3, :3], place[..., :3, 3]
        spots = np.einsum("...ij,nj->ni" if turn.ndim == 2 else "nij,nj->ni", turn, spots) + shift
        if turn.ndim == 2 and np.linalg.det(turn) < 0:
            triangles = triangles[:, ::-1]
        uv, tint = self._uv(part), None
        if "COLOR_0" in part["attributes"]:
            tint = np.ones((len(spots), 4), np.float32)
            given = self._values(part["attributes"]["COLOR_0"])
            tint[:, : given.shape[1]] = given
        if "NORMAL" in part["attributes"]:
            normals = self._values(part["attributes"]["NORMAL"]).astype(float)
            if turn.ndim == 2:
                # Les cofacteurs, plutôt que l'inverse, qui n'existe pas pour une forme aplatie.
                normals = normals @ np.cross(turn[[1, 2, 0]], turn[[2, 0, 1]]).T
                normals *= np.sign(np.linalg.det(turn)) or 1
            else:
                normals = np.einsum("nij,nj->ni", turn, normals)
        else:  # facettes
            chosen, triangles = triangles.ravel(), np.arange(triangles.size, dtype=np.uint32)
            triangles, spots = triangles.reshape(-1, 3), spots[chosen]
            uv, tint = (v if v is None else v[chosen] for v in (uv, tint))
            a, b, c = spots[0::3], spots[1::3], spots[2::3]
            normals = np.cross(b - a, c - a).repeat(3, axis=0)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        if not np.isfinite(spots).all():
            raise ValueError("sommets")
        material = self._material(part.get("material"))
        return Mesh(vertices(spots, normals, uv, tint), triangles, material)

    def volume(self) -> Volume:
        self._walk()
        meshes, count = [], 0
        for number, place in sorted(self._places.items()):
            node = self._all("nodes")[number]
            if "mesh" not in node:
                continue
            skin = self._all("skins")[node["skin"]] if "skin" in node else None
            for part in self._all("meshes")[node["mesh"]]["primitives"]:
                mesh = self._mesh(part, place, skin)
                if mesh:
                    meshes.append(mesh)
                    count += len(mesh.triangles)
                if count > _MOST:
                    raise ProjectError("Cet objet 3D a trop de triangles")
        if not meshes:
            raise ProjectError("Ce fichier ne contient aucune forme")
        used = [m.vertices[np.unique(m.triangles), PLACE] for m in meshes]
        low = np.min([u.min(axis=0) for u in used], axis=0).astype(float)
        high = np.max([u.max(axis=0) for u in used], axis=0).astype(float)
        # À l'échelle 1 : la plus grande dimension fait 1, ce qui garde de la précision.
        width, height, depth = high - low
        whole = max(width, height, depth)
        if whole <= 0:
            raise ProjectError("Cet objet 3D n'a pas de volume")
        for mesh in meshes:
            mesh.vertices[:, PLACE] = (mesh.vertices[:, PLACE] - (low + high) / 2) / whole
        # Il pivote le plus souvent autour de la verticale : sa profondeur compte en largeur.
        size = max(width, depth, 0.02 * whole) / whole, max(height / whole, 0.02)
        reach = tuple(float(n / whole / 2) for n in (width, height, depth))
        return Volume(tuple(meshes), (float(size[0]), float(size[1])), reach=reach)


def _triangles(order: np.ndarray, mode: int) -> np.ndarray:
    if mode == 4:
        return order[: len(order) // 3 * 3].reshape(-1, 3)
    if mode == 5 and len(order) >= 3:  # ruban : un triangle sur deux est à l'envers
        found = np.column_stack([order[:-2], order[1:-1], order[2:]])
        found[1::2] = found[1::2, [1, 0, 2]]
        return found
    if mode == 6 and len(order) >= 3:  # éventail
        return np.column_stack([np.full(len(order) - 2, order[0]), order[1:-1], order[2:]])
    return np.zeros((0, 3), np.uint32)
