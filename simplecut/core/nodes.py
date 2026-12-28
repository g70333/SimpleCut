"""Catalogue des nœuds : ce que lisent le moteur, l'interface, les scripts et l'assistant."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class NodeKind:
    label: str
    slots: tuple[str, ...]  # entrées, dans l'ordre
    about: str


IMAGE, MASK, ABOVE = "Image", "Masque", "Dessus"
NODES: dict[str, NodeKind] = {
    "input": NodeKind("Clip", (), "L'image du clip, avec ses réglages de couleur et son détourage"),
    "color": NodeKind("Couleur", (IMAGE, MASK), "Étalonnage : roues, courbes, LUT"),
    "effect": NodeKind("Effets", (IMAGE, MASK), "Flous, lumière, objectif et styles"),
    "mask": NodeKind("Masque", (IMAGE,), "Une forme, des couleurs de l'image, ou les deux"),
    "blend": NodeKind("Mélange", ("Dessous", ABOVE, MASK), "Une image posée sur une autre"),
    "cut": NodeKind("Découpe", (IMAGE, MASK), "Ne garde de l'image que ce que prend le masque"),
    "key": NodeKind("Fond vert", (IMAGE,), "Rend transparente une couleur de fond"),
    "place": NodeKind("Placement", (IMAGE,), "Déplace, agrandit et tourne l'image dans le clip"),
    "fill": NodeKind("Couleur unie", (), "Un aplat, à mélanger ou à découper"),
    "output": NodeKind("Résultat", (IMAGE,), "Ce que montre le clip sur la timeline"),
}
FIXED = ("input", "output")  # toujours là, une seule fois

# L'ordre est celui des menus, et des numéros dans le shader de `render/nodes.py`.
MODES = {
    "normal": "Normal",
    "add": "Addition",
    "screen": "Superposition claire",
    "multiply": "Produit",
    "overlay": "Incrustation",
    "soft": "Lumière douce",
    "lighten": "Plus clair",
    "darken": "Plus sombre",
    "difference": "Différence",
}
