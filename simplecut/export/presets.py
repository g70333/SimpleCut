"""Réglages d'export tout prêts, communs à l'export et au convertisseur."""

from __future__ import annotations

from .formats import FORMATS
from .job import Settings

_ALL = {
    "YouTube 1080p": {"format": "mp4-h264", "quality": "high", "short_side": 1080, "loudness": -14},
    "YouTube 4K": {"format": "mp4-h264", "quality": "high", "short_side": 2160, "loudness": -14},
    "Discord, léger": {"format": "mp4-h264", "quality": "light", "short_side": 720, "fps": "30"},
    "Petit fichier": {"format": "mp4-h265", "quality": "light"},
    "GIF court": {"format": "gif", "short_side": 360, "fps": "15"},
    "Archive ProRes 422 HQ": {"format": "mov-prores-hq"},
    "Son MP3": {"format": "son-mp3"},
    "Photos JPEG": {"format": "jpg", "quality": "high"},
}

PRESETS = {name: Settings(**v) for name, v in _ALL.items() if v["format"] in FORMATS}
