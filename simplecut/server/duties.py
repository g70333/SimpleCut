"""Qui fait quoi : la répartition des calculs, décidée par le serveur."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..core.model import ProjectError

SERVER, CLIENT = "server", "client"


@dataclass(frozen=True, slots=True)
class Duty:
    label: str
    advice: str


DUTIES = {
    "render": Duty(
        "Exports et conversions",
        "Sur le serveur s'il a la meilleure carte graphique. Sur le client si les deux se valent : "
        "rien n'est alors envoyé.",
    ),
    "subject": Duty(
        "Détourage par IA",
        "Sur le serveur, sauf si le client a une carte NVIDIA. Sans elle, compter plusieurs "
        "secondes par image.",
    ),
    "between": Duty(
        "Images intermédiaires des ralentis",
        "Sur le serveur s'il a la meilleure carte graphique. Sans carte graphique, compter "
        "plusieurs secondes par image.",
    ),
    "speech": Duty(
        "Sous-titres et texte",
        "Sur le serveur : seul le son est envoyé, et les grands modèles y sont bien plus rapides.",
    ),
    "follow": Duty(
        "Suivi de mouvement",
        "Sur le serveur si les rushs y sont envoyés d'avance. Sinon, un plan court se suit plus "
        "vite sur le client.",
    ),
    "proxy": Duty(
        "Copies légères (proxies)",
        "Sur le serveur pour les longs rushs et la 4K. Seule la copie revient sur le client.",
    ),
    "peaks": Duty(
        "Formes d'onde des longs rushs",
        "Sur le serveur pour un portable. En dessous de dix minutes, le client les dessine "
        "toujours lui-même : c'est immédiat.",
    ),
    "media": Duty(
        "Envoi des rushs à l'avance",
        "Sur le serveur, les calculs démarrent sans attendre. Sur le client, un rush ne part qu'au "
        "premier calcul : préférable si le réseau est lent.",
    ),
}


class Duties:
    """Les choix d'un serveur, gardés dans son dossier. Tout est à sa charge au départ."""

    def __init__(self, folder: Path):
        self._path = folder / "duties.json"

    def all(self) -> dict[str, str]:
        try:
            kept = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            kept = {}
        kept = kept if isinstance(kept, dict) else {}
        return {name: CLIENT if kept.get(name) == CLIENT else SERVER for name in DUTIES}

    def give(self, name: str, side: str) -> None:
        if name not in DUTIES or side not in (SERVER, CLIENT):
            raise ProjectError("Répartition inconnue")
        self._path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.all() | {name: side})
        partial = self._path.with_suffix(".partial")
        partial.write_text(text, encoding="utf-8")
        partial.replace(self._path)
