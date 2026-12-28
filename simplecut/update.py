"""Mises à jour : la dernière version publiée sur GitHub, téléchargée puis mise en place.

Rien ne part du PC, à part la question « quelle est la dernière version ? ».
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import __version__
from .core.model import ProjectError
from .speech.transcript import data_folder

PAGE = "https://github.com/g70333/SimpleCut/releases"
_LATEST = "https://api.github.com/repos/g70333/SimpleCut/releases/latest"
SETUP, FOLDER = "setup", "folder"  # installé par l'installateur, ou lancé depuis son dossier
_ENDINGS = {SETUP: "-installation.exe", FOLDER: "-source.zip"}


@dataclass(frozen=True)
class Release:
    version: str
    notes: str  # Markdown
    url: str = ""  # vide s'il faut la prendre soi-même sur la page
    size: int = 0
    sha256: str = ""


def _numbers(version: str) -> tuple[int, ...]:
    try:
        return tuple(int(part) for part in version.strip().lstrip("v").split("."))
    except ValueError:
        return ()


def root() -> Path:
    return Path(__file__).resolve().parent.parent


def way() -> str:
    """Comment cette copie de SimpleCut se met à jour. Vide si elle ne le peut pas seule."""
    if sys.platform == "win32" and (Path(sys.prefix).parent / "unins000.exe").exists():
        return SETUP
    folder = root()
    own = (folder / "pyproject.toml").exists() and not (folder / ".git").exists()
    if own and sys.prefix != sys.base_prefix and os.access(folder, os.W_OK):
        return FOLDER
    return ""


def look(current: str = __version__, how: str | None = None) -> Release | None:
    """La version publiée, si elle est plus récente que celle-ci."""
    request = urllib.request.Request(_LATEST, headers={"User-Agent": "SimpleCut"})
    try:
        with urllib.request.urlopen(request, timeout=15) as answer:
            data = json.load(answer)
        version = data["tag_name"].lstrip("v")
        if not _numbers(version) or _numbers(version) <= _numbers(current):
            return None
        ending = _ENDINGS.get(way() if how is None else how)
        for asset in data["assets"]:
            digest = asset.get("digest") or ""
            if ending and asset["name"].endswith(ending) and digest.startswith("sha256:"):
                url, size = asset["browser_download_url"], int(asset["size"])
                return Release(version, data["body"] or "", url, size, digest[7:])
        return Release(version, data["body"] or "")
    except urllib.error.HTTPError as error:
        if error.code == 404:
            raise ProjectError("Aucune version n'est encore publiée.") from error
        raise ProjectError(f"GitHub ne répond pas (erreur {error.code}).") from error
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ProjectError("Vérification impossible : pas de connexion à GitHub.") from error


def fetch(release: Release, progress: Callable[[float], None], stop=lambda: False) -> Path | None:
    """Télécharge la version et vérifie son empreinte. None si `stop` l'a interrompu."""
    folder = data_folder() / "updates"
    shutil.rmtree(folder, ignore_errors=True)  # les précédentes ne servent plus
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / release.url.rsplit("/", 1)[-1]
    seen, done = hashlib.sha256(), 0
    request = urllib.request.Request(release.url, headers={"User-Agent": "SimpleCut"})
    try:
        with urllib.request.urlopen(request, timeout=30) as answer, open(target, "wb") as file:
            while block := answer.read(1 << 18):
                if stop():
                    return None
                file.write(block)
                seen.update(block)
                done += len(block)
                progress(min(1.0, done / max(1, release.size)))
    except OSError as error:
        raise ProjectError(f"Téléchargement interrompu : {error}") from error
    if seen.hexdigest() != release.sha256:
        target.unlink(missing_ok=True)
        raise ProjectError("Le fichier reçu est abîmé. Réessayer.")
    return target


def launch_setup(setup: Path) -> None:
    """Lance l'installateur. L'application doit être fermée : il remplace ses fichiers."""
    subprocess.Popen([str(setup), "/SILENT", "/SP-", "/CLOSEAPPLICATIONS", "/relaunch=1"])


def relaunch() -> None:
    subprocess.Popen([sys.executable, "-m", "simplecut"], cwd=Path.home())


def prepare_folder(archive: Path, version: str, pip=None) -> Path:
    """Déballe la version à part et installe les modules qu'elle demande. L'application peut encore
    tourner : rien de ce qu'elle utilise ne change."""
    fresh = archive.with_suffix("")
    shutil.rmtree(fresh, ignore_errors=True)
    try:
        with zipfile.ZipFile(archive) as package:
            package.extractall(fresh)  # il écarte lui-même les chemins qui sortiraient du dossier
        project = tomllib.loads((fresh / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        if project["version"] != version or not (fresh / "simplecut" / "__main__.py").exists():
            raise ProjectError("L'archive ne contient pas la version attendue")
        (pip or _pip)([*project["dependencies"]])
    except (OSError, zipfile.BadZipFile, ValueError, KeyError) as error:
        raise ProjectError(f"Mise à jour impossible : {error}") from error
    return fresh


def replace_folder(fresh: Path, folder: Path | None = None) -> None:
    """Met ces fichiers à la place des anciens, une fois l'application fermée."""
    _mirror(fresh, folder or root())
    shutil.rmtree(fresh, ignore_errors=True)


def _mirror(fresh: Path, folder: Path) -> None:
    """Copie ce qui change, puis retire du programme les fichiers qui n'y sont plus."""
    kept = set()
    for source in sorted(p for p in fresh.rglob("*") if p.is_file()):
        name = source.relative_to(fresh)
        kept.add(name)
        target = folder / name
        data = source.read_bytes()
        if target.exists() and target.read_bytes() == data:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".nouveau")
        part.write_bytes(data)
        if target.exists():
            shutil.copymode(target, part)
        os.replace(part, target)
    for old in [p for p in (folder / "simplecut").rglob("*") if p.is_file()]:
        if old.relative_to(folder) not in kept:
            old.unlink(missing_ok=True)


def _pip(what: list[str]) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *what],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode:
        raise ProjectError(f"Installation impossible : {result.stderr.strip()[-400:]}")
