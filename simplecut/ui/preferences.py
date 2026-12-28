"""Réglages de l'application, tous rangés dans `QSettings`, et leur copie dans un fichier."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import QSettings

from ..core.model import ProjectError

# Ce qui voyage d'une machine à l'autre. Tout y est du texte.
_SHARED = (
    "theme",
    "shortcuts",
    "transition",
    "export/format",
    "export/presets",
    "timeline/snapping",
    "timeline/ripple",
    "timeline/anchoring",
    "media/grid",
    "media/sort",
    "media/descending",
    "preview/proxies",
)


def read_table(key: str) -> dict:
    """Dictionnaire gardé en JSON. Un réglage abîmé vaut un dictionnaire vide."""
    try:
        table = json.loads(QSettings().value(key, "{}"))
    except (TypeError, ValueError):
        return {}
    return table if isinstance(table, dict) else {}


def write_table(key: str, table: dict) -> None:
    QSettings().setValue(key, json.dumps(table))


def export_to(path: str) -> None:
    settings = QSettings()
    found = {key: settings.value(key) for key in _SHARED if settings.contains(key)}
    text = json.dumps({"simplecut": 1, "settings": found}, indent=2, ensure_ascii=False)
    try:
        Path(path).write_text(text, encoding="utf-8")
    except OSError as error:
        raise ProjectError(f"Enregistrement impossible : {error.strerror}") from error


def import_from(path: str) -> None:
    """Remplace les réglages par ceux du fichier. Les clés inconnues sont ignorées."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        version, found = data["simplecut"], data["settings"]
        found = {key: found[key] for key in _SHARED if key in found}
    except OSError as error:
        raise ProjectError(f"Lecture impossible : {error.strerror}") from error
    except (ValueError, KeyError, TypeError) as error:
        raise ProjectError("Ce fichier ne contient pas de réglages SimpleCut") from error
    if version != 1:
        raise ProjectError("Ces réglages viennent d'une version plus récente de SimpleCut")
    if not all(isinstance(value, str) for value in found.values()):
        raise ProjectError("Ce fichier de réglages est abîmé")
    settings = QSettings()
    for key in _SHARED:
        settings.remove(key)
    for key, value in found.items():
        settings.setValue(key, value)
