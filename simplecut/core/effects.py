"""Catalogue des effets visuels : ce que lisent l'interface, les scripts et l'assistant."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Effect:
    label: str
    group: str
    start: float  # valeur donnée quand on l'ajoute
    about: str
    low: float = 0.0  # 0 ne change rien, 1 est le plus fort
    short: str = ""  # nom à côté du curseur, si l'autre est trop long


EFFECTS: dict[str, Effect] = {
    "aberration": Effect(
        "Aberration chromatique", "Objectif", 0.4,
        "Franges colorées qui grandissent vers les bords, comme avec un vrai objectif",
        short="Aberration",
    ),
    "bulge": Effect(
        "Déformation", "Objectif", 0.4,
        "Image bombée comme une caméra embarquée, ou creusée si c'est négatif", -1.0,
    ),
    "bokeh": Effect(
        "Flou d'objectif", "Objectif", 0.4,
        "Hors mise au point : les points lumineux deviennent des disques",
    ),
    "tilt": Effect(
        "Miniature", "Objectif", 0.6,
        "Net au milieu, flou en haut et en bas : le décor ressemble à une maquette",
    ),
    "vignette": Effect(
        "Vignette", "Objectif", 0.5, "Bords assombris, qui ramènent l'œil au centre"
    ),
    "blur": Effect("Flou", "Flous", 0.4, "Flou régulier"),
    "motion": Effect(
        "Flou de mouvement", "Flous", 0.3, "Flou étiré dans une direction, comme un geste rapide"
    ),
    "zoom_blur": Effect("Flou de zoom", "Flous", 0.3, "Traînées qui partent du centre de l'image"),
    "sharpen": Effect("Netteté", "Flous", 0.4, "Contours renforcés"),
    "glow": Effect("Lueur", "Lumière", 0.5, "Ce qui est clair éclaire autour"),
    "halation": Effect(
        "Halation", "Lumière", 0.5, "Halo rouge autour des lumières, comme sur la pellicule"
    ),
    "flare": Effect(
        "Reflets anamorphiques", "Lumière", 0.5,
        "Longs traits bleutés sur les lumières, comme au cinéma",
        short="Anamorphique",
    ),
    "rays": Effect("Rayons", "Lumière", 0.5, "Faisceaux qui partent des zones claires"),
    "glitch": Effect("Glitch", "Style", 0.4, "Bandes décalées, comme un signal coupé"),
    "fringe": Effect("Couleurs décalées", "Style", 0.4, "Rouge et bleu écartés, partout pareil"),
    "scan": Effect("Écran cathodique", "Style", 0.5, "Lignes et points d'une vieille télévision"),
    "pixelate": Effect("Pixels", "Style", 0.4, "Gros pixels"),
    "posterize": Effect("Affiche", "Style", 0.5, "Peu de couleurs, en aplats"),
    "halftone": Effect("Trame", "Style", 0.5, "Points d'imprimerie, comme une bande dessinée"),
    "outline": Effect("Trait", "Style", 0.6, "Contours tracés à l'encre"),
    "grain": Effect("Grain", "Style", 0.3, "Grain de pellicule"),
    "shake": Effect("Tremblement", "Style", 0.3, "Caméra secouée"),
}  # fmt: skip
