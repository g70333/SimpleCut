"""Lecture des paquets de conda-forge, sans conda. Demande `zstandard`."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import tarfile
import urllib.request
import zipfile
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LOCK = Path(__file__).with_name("bibliotheques.json")


def locked() -> list[dict]:
    return json.loads(LOCK.read_text(encoding="utf-8"))


def fetch(packages: Iterable[dict], places: dict[str, Path]) -> None:
    """Télécharge, vérifie et ouvre chaque paquet dans son dossier."""

    def one(package: dict) -> None:
        with urllib.request.urlopen(package["url"], timeout=120) as answer:
            data = answer.read()
        if hashlib.sha256(data).hexdigest() != package["sha256"]:
            sys.exit(f"{package['name']} n'est pas le paquet attendu")
        unpack(data, places[package["name"]])

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, packages))


def unpack(data: bytes, place: Path) -> None:
    import zstandard

    place.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as package:
        for name in package.namelist():
            if name.endswith(".tar.zst"):
                with package.open(name) as packed:
                    content = zstandard.ZstdDecompressor().stream_reader(packed).read()
                with tarfile.open(fileobj=io.BytesIO(content)) as archive:
                    archive.extractall(place, filter="data")
