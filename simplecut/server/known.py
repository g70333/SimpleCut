"""Serveurs que ce PC connaît. Sans chiffrement ici : l'interface s'en sert à chaque démarrage."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from ..speech.transcript import data_folder

COMING = "attente-"  # début du nom d'un média partagé qui n'est pas encore là
OWN = "Ce PC"  # nom de l'accès d'un PC au serveur qu'il prête lui-même


@dataclass(frozen=True, slots=True)
class Server:
    """Un serveur appairé. Son empreinte lui sert de numéro."""

    seen: str
    name: str
    address: str  # hôte:port

    @property
    def folder(self) -> Path:
        return folder() / self.seen[:32]


def folder() -> Path:
    return data_folder() / "servers"


def servers() -> list[Server]:
    try:
        data = json.loads((folder() / "list.json").read_text(encoding="utf-8"))
        return [Server(**one) for one in data]
    except (OSError, ValueError, TypeError):
        return []


def find(seen: str) -> Server | None:
    return next((s for s in servers() if s.seen == seen), None)


def keep(found: list[Server]) -> None:
    folder().mkdir(parents=True, exist_ok=True)
    text = json.dumps([asdict(s) for s in found], ensure_ascii=False)
    (folder() / "list.json").write_text(text, encoding="utf-8")


def forget(server: Server) -> None:
    keep([s for s in servers() if s.seen != server.seen])
    shutil.rmtree(server.folder, ignore_errors=True)
