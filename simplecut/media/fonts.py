"""Polices des titres : celles fournies avec SimpleCut, celles qu'on ajoute, et celles du PC."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from functools import cache
from pathlib import Path

from PySide6.QtGui import QFontDatabase

from ..core.model import ProjectError

EXTENSIONS = (".ttf", ".otf", ".ttc")
WEIGHTS = {
    100: "Très fin", 200: "Extra-fin", 300: "Fin", 400: "Normal", 500: "Moyen", 600: "Demi-gras",
    700: "Gras", 800: "Extra-gras", 900: "Noir",
}  # fmt: skip
_BUNDLED = Path(__file__).parent.parent / "fonts"  # chacune avec sa licence
_ENDINGS = {
    "Thin", "ExtraLight", "Light", "Medium", "SemiBold", "Semibold", "ExtraBold", "Black", "Heavy",
}  # fmt: skip


def _own() -> Path:
    from ..speech.transcript import data_folder

    return data_folder() / "fonts"


@cache
def _load(path: str) -> tuple[str, ...]:
    """Familles que contient ce fichier, désormais utilisables."""
    number = QFontDatabase.addApplicationFont(path)
    return tuple(QFontDatabase.applicationFontFamilies(number)) if number >= 0 else ()


def _files(folder: Path) -> list[str]:
    return sorted(str(p) for p in folder.rglob("*") if p.suffix.lower() in EXTENSIONS)


# À prévenir quand une police arrive : les titres déjà dessinés sans elle sont à refaire.
watchers: list[Callable[[], None]] = []


def load() -> None:
    """À appeler une fois l'application Qt créée, dans chaque processus qui dessine des titres."""
    lent = os.environ.get("SIMPLECUT_FONTS")  # celles qu'un autre PC envoie avec son montage
    for folder in (_BUNDLED, _own(), *([Path(lent)] if lent else ())):
        for path in _files(folder):
            _load(path)


def add(path: str) -> str:
    """Garde une copie de cette police pour tous les montages, et dit le nom de sa famille."""
    source = Path(path)
    found = _load(str(source)) if source.suffix.lower() in EXTENSIONS else ()
    if not found:
        raise ProjectError(f"{source.name} n'est pas une police lisible")
    try:
        _own().mkdir(parents=True, exist_ok=True)
        if source.parent != _own():
            shutil.copy(source, _own() / source.name)
    except OSError as error:
        raise ProjectError(f"Copie impossible : {error.strerror}") from error
    for forget in (families.cache_clear, *watchers):
        forget()
    return _main(found[0], frozenset(QFontDatabase.families()))


@cache
def families() -> dict[str, list[str]]:
    """Toutes les polices, sous trois titres. Chaque graisse d'une famille n'y est pas répétée."""
    known = frozenset(QFontDatabase.families())
    groups: dict[str, list[str]] = {}
    seen = set()
    for title, folder in (("Ajoutées", _own()), ("Fournies avec SimpleCut", _BUNDLED)):
        names = {_main(name, known) for path in _files(folder) for name in _load(path)} - seen
        seen |= names
        if names:
            groups[title] = sorted(names, key=str.casefold)
    rest = {_main(n, known) for n in known if not QFontDatabase.isPrivateFamily(n)} - seen
    groups["Sur ce PC"] = sorted((n for n in rest if not n.startswith("@")), key=str.casefold)
    return groups


def _main(name: str, known: frozenset[str]) -> str:
    """« Montserrat Black » est une graisse d'une famille connue : on la range sous elle."""
    base, _space, ending = name.rpartition(" ")
    return base if ending in _ENDINGS and base in known else name


def files_of(wanted: list[str]) -> list[str]:
    """Fichiers des polices ajoutées, parmi ces familles : un autre PC ne les a pas."""
    known = frozenset(QFontDatabase.families())
    return [
        path for path in _files(_own())
        if any(name in wanted or _main(name, known) in wanted for name in _load(path))
    ]  # fmt: skip


def exists(family: str) -> bool:
    return not family or QFontDatabase.hasFamily(family)


def weights(family: str) -> list[int]:
    """Graisses dessinées de cette police, avec du gras calculé si elle n'en a pas."""
    own = {QFontDatabase.weight(family, style) for style in QFontDatabase.styles(family)}
    found = {min(900, max(100, round(weight / 100) * 100)) for weight in own} or {400}
    return sorted(found if max(found) >= 600 else found | {700})


def drawn(family: str, wanted: int) -> int:
    """La graisse la plus proche de celle voulue, sans jamais en calculer une."""
    own = [w for w in weights(family) if w < 600 or _has_bold(family)]
    return min(own, key=lambda w: abs(w - wanted))


def _has_bold(family: str) -> bool:
    return any(QFontDatabase.weight(family, s) >= 600 for s in QFontDatabase.styles(family))
