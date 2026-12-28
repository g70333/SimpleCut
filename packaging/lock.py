"""Choisit les bibliothèques vidéo de l'installateur, sans rien sous licence GPL.

PyPI livre PyAV et pillow-heif avec x264 et x265, sous GPL. conda-forge les fabrique aussi sans eux.
À relancer pour prendre des versions plus récentes, sur n'importe quel système :

    pip install pefile zstandard
    micromamba create -n x --dry-run --json --platform win-64 -c conda-forge python=3.13 \
        "av>=19" "ffmpeg=*=lgpl*" "libheif=*=lgpl*" pillow-heif > choix.json
    python packaging/lock.py choix.json
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

import pefile
from conda import LOCK, fetch

_ROOTS = ("av", "pillow-heif")
# Déjà là, ou inutiles aux deux modules : il est long de les télécharger pour rien.
_SKIPPED = ("mkl", "python", "tk", "ucrt", "tbb", "numpy", "pillow", "ca-certificates")


def main(choice: str) -> None:
    packages = {}
    for item in json.loads(Path(choice).read_text(encoding="utf-8"))["actions"]["FETCH"]:
        if item["name"] not in _SKIPPED:
            packages[item["name"]] = {k: item[k] for k in ("name", "version", "url", "sha256")}
            packages[item["name"]]["license"] = item["license"]
    with tempfile.TemporaryDirectory() as folder:
        places = {name: Path(folder) / name for name in packages}
        fetch(packages.values(), places)
        owners = {}
        for name, place in places.items():
            for path in (*place.glob("*.dll"), *place.glob("Library/bin/*.dll")):
                owners[path.name.lower()] = (name, path)
        todo = [p for root in _ROOTS for p in places[root].rglob("*.pyd")]
        needed: dict[str, set[str]] = {root: set() for root in _ROOTS}
        while todo:
            for dll in _imports(todo.pop()):
                name, path = owners.get(dll, ("", None))
                if path and path.name not in needed.setdefault(name, set()):
                    needed[name].add(path.name)
                    todo.append(path)
        kept = []
        for name in sorted(needed):
            package = packages[name] | {"source": _source(places[name])}
            if "GPL" in package["license"] and not re.search("LGPL|FTL", package["license"]):
                sys.exit(f"{name} est sous {package['license']}")
            kept.append(package | {"files": sorted(needed[name])})
    LOCK.write_text(json.dumps(kept, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(kept)} paquets, {sum(len(p['files']) for p in kept)} fichiers")


def _imports(path: Path) -> list[str]:
    image = pefile.PE(str(path), fast_load=True)
    image.parse_data_directories([1, 13])  # chargées au départ, puis à la demande
    entries = (getattr(image, f"DIRECTORY_ENTRY_{kind}", []) for kind in ("IMPORT", "DELAY_IMPORT"))
    found = [entry.dll.decode().lower() for kind in entries for entry in kind]
    image.close()
    return found


_URL = re.compile(r"^\s*-?\s*(?:git_)?url:\s*[\"']?((?:https?|git)[^\s\"']+)", re.MULTILINE)


def _source(place: Path) -> str:
    """Où se trouve le code source, comme la LGPL demande de le dire."""
    for name in ("rendered_recipe.yaml", "meta.yaml", "recipe.yaml"):
        recipe = place / "info" / "recipe" / name
        if recipe.exists():
            text = recipe.read_text(encoding="utf-8")
            if found := re.search(
                r"^\s*-?\s*(?:git_)?url:\s*[\"']?((?:https?|git)[^\s\"']+)", text, re.M
            ):
                return found[1]
    about = json.loads((place / "info" / "about.json").read_text(encoding="utf-8"))
    return about.get("dev_url") or about.get("home") or ""


if __name__ == "__main__":
    main(sys.argv[1])
