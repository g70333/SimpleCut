"""Prépare ce que l'installateur Windows copie : Python, les bibliothèques et SimpleCut.

L'application garde un vrai Python, et non un exécutable figé : ses calculs tournent dans d'autres
processus Python, les scripts disposent de toute la bibliothèque standard, et les modules des
sous-titres, du détourage et de l'assistant s'installent à la demande, comme sans installateur.

À lancer sous Windows : python packaging/build.py, puis Inno Setup sur packaging/simplecut.iss.
"""

from __future__ import annotations

import hashlib
import io
import shutil
import subprocess
import sys
import tomllib
import urllib.request
import zipfile
from pathlib import Path

import conda

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build" / "installer"
# Paquet officiel de la Python Software Foundation. Rester en 3.13 : les modules déjà téléchargés
# par une version installée ne marcheraient plus avec une autre.
PYTHON = "3.13.17"
PYTHON_SHA256 = "dce409744b088f94c6e37ba41f8100c384c27e029e843237364c602d30d475e5"
_URL = "https://api.nuget.org/v3-flatcontainer/python/{0}/python.{0}.nupkg"
# Bibliothèques des versions 1.5 et plus anciennes, avec x264 et x265 : une mise à jour les retire.
_BEFORE = (
    "av.libs", "libde265-0-*.dll", "libheif-*.dll", "libx265-*.dll", "libgcc_s_seh-1-*.dll",
    "libstdc++-6-*.dll", "libwinpthread-1-*.dll",
)  # fmt: skip
_UNUSED = ("include", "libs", "Tools", "Lib/idlelib", "Lib/tkinter", "Lib/turtledemo")


def main() -> None:
    python = BUILD / "python"
    shutil.rmtree(BUILD, ignore_errors=True)
    unpack(python)
    # Avec ce fichier, Python ignore les réglages et les modules d'un autre Python du PC.
    (python / "python313._pth").write_text("Lib\nDLLs\n.\nimport site\n", encoding="utf-8")
    videos = libraries(python)
    pip = [str(python / "python.exe"), "-m", "pip", "install", "--disable-pip-version-check"]
    # Le Python isolé ne sait pas construire un paquet : celui qui lance ce script s'en charge.
    wheel = [sys.executable, "-m", "pip", "wheel", "--no-deps", "--wheel-dir", str(BUILD / "wheel")]
    subprocess.run([*wheel, str(ROOT)], check=True)
    [own] = (BUILD / "wheel").glob("simplecut-*.whl")
    pip += ["--no-warn-script-location", "--only-binary", ":all:"]
    subprocess.run([*pip, "--upgrade", "pip"], check=True)
    subprocess.run([*pip, str(own)], check=True)
    subprocess.run([str(python / "python.exe"), "-m", "pip", "list"], check=True)
    # Le nom que montrent le pare-feu et le gestionnaire des tâches. Sa signature reste valable.
    shutil.copy(python / "pythonw.exe", python / "SimpleCut.exe")
    check_licences(python)
    for name in ("LICENSE", "NOTICE.md", "NOUVEAUTES.md", "README.md"):
        shutil.copy(ROOT / name, BUILD / name)
    shutil.copytree(ROOT / "docs", BUILD / "docs")
    subprocess.run(
        [str(python / "python.exe"), "-m", "compileall", "-q", "-j", "0", str(python / "Lib")]
    )
    (BUILD / "clean.iss").write_text(
        cleaning(python / "Lib/site-packages", videos), encoding="utf-8-sig"
    )
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    (BUILD / "version.iss").write_text(
        f'#define Version "{version["project"]["version"]}"\n', encoding="utf-8-sig"
    )


def unpack(python: Path) -> None:
    with urllib.request.urlopen(_URL.format(PYTHON), timeout=60) as answer:
        data = answer.read()
    if hashlib.sha256(data).hexdigest() != PYTHON_SHA256:
        sys.exit("Le Python téléchargé n'est pas celui attendu")
    with zipfile.ZipFile(io.BytesIO(data)) as package:
        for info in package.infolist():
            place = info.filename.removeprefix("tools/")
            unused = place.startswith(tuple(f"{name}/" for name in _UNUSED))
            if place == info.filename or info.is_dir() or unused:
                continue
            target = python / place
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(package.read(info))


def libraries(python: Path) -> list[str]:
    """PyAV, FFmpeg et pillow-heif, sans x264 ni x265, avant que pip ne prenne ceux de PyPI."""
    tools = BUILD / "tools"
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--target", str(tools), "zstandard"], check=True
    )
    sys.path.insert(0, str(tools))
    packages = conda.locked()
    places = {p["name"]: BUILD / "conda" / p["name"] for p in packages}
    conda.fetch(packages, places)
    names, lines = [], []
    for package in packages:
        name, place = package["name"], places[package["name"]]
        site = place / "Lib" / "site-packages"
        if site.is_dir():
            unused = shutil.ignore_patterns("__pycache__")
            shutil.copytree(site, python / "Lib/site-packages", ignore=unused, dirs_exist_ok=True)
        for file in package["files"]:
            source = next(p for p in (place / file, place / "Library/bin" / file) if p.exists())
            shutil.copy(source, python / file)  # Windows cherche d'abord à côté du programme
            names.append(file)
        texts = place / "info" / "licenses"
        shutil.copytree(texts, BUILD / "licences" / name)
        lines.append(f"{name} {package['version']}, {package['license']}\n    {package['source']}")
    (BUILD / "licences" / "LISEZMOI.txt").write_text(
        "Bibliothèques vidéo et photo livrées avec SimpleCut, et leur code source.\n"
        "Fabriquées par conda-forge : https://github.com/conda-forge\n"
        "Chacune est un fichier .dll du dossier python, que l'on peut remplacer par le sien.\n\n"
        + "\n".join(lines) + "\n",
        encoding="utf-8-sig",
    )  # fmt: skip
    return names


def check_licences(python: Path) -> None:
    """Rien de ce qui est livré ne doit contenir x264 ou x265 : leur licence interdit la nôtre."""
    program = (
        "import av, pillow_heif as h; from av.codec import codecs_available as c; "
        "bad = c & {'libx264', 'libx265', 'libxvid'}; "
        "heic = h.libheif_info()['HEIF']; assert not bad and not heic, (bad, heic); "
        "assert {'libopenh264', 'h264_mf', 'h264_nvenc', 'libsvtav1'} <= c; "
        "print('FFmpeg', av.ffmpeg_version_info, sorted(x for x in c if '264' in x or '_mf' in x))"
    )
    subprocess.run([str(python / "python.exe"), "-c", program], check=True)
    if found := [p.name for p in python.rglob("*.dll") if "x264" in p.name or "x265" in p.name]:
        sys.exit(f"Bibliothèques sous GPL : {found}")


def cleaning(packages: Path, videos: list[str]) -> str:
    """Ce qu'une mise à jour efface avant de copier : nos bibliothèques, pas celles téléchargées
    ensuite par l'application."""
    names = set()
    for entry in packages.iterdir():
        name = entry.name
        if name.endswith(".dist-info"):
            name = name.removesuffix(".dist-info").rsplit("-", 1)[0] + "-*.dist-info"
        names.add(name)
    lines = [f'Type: files; Name: "{{app}}\\python\\{name}"' for name in videos]
    names.update(_BEFORE)
    lines += [
        f'Type: filesandordirs; Name: "{{app}}\\python\\Lib\\site-packages\\{name}"'
        for name in sorted(names)
    ]
    return "[InstallDelete]\n" + "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
