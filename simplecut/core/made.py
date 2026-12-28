"""Catalogue de la fabrique de sons : des sons calculés, sans aucun fichier.

Un son fabriqué est un média comme un autre. Son chemin est sa recette : la sorte et les réglages
qui s'éloignent de ceux d'origine. Le projet reste donc complet d'un PC à l'autre, et la même
recette donne toujours le même son.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

_PREFIX = "fabrique:"
RATE = 48000
STEP = 1024  # un son dure un nombre entier de pas de ce nombre d'échantillons

# Les réglages ont le même nom et les mêmes limites partout. Leur nom affiché dépend du son.
MADE_LIMITS = {
    "length": (0.05, 120.0),  # secondes
    "pitch": (-24.0, 24.0),  # demi-tons
    "body": (0.0, 1.0),
    "bright": (0.0, 1.0),
    "rough": (0.0, 1.0),
    "density": (0.0, 1.0),
    "space": (0.0, 1.0),
    "variation": (0, 9999),
}
_PLAIN = {"length": 1.0, "pitch": 0.0, "body": 0.5, "bright": 0.5, "rough": 0.3, "density": 0.5,
          "space": 0.0, "variation": 0}  # fmt: skip


@dataclass(frozen=True, slots=True)
class MadeKind:
    label: str
    group: str
    about: str
    settings: dict[str, str]  # réglages utiles, dans l'ordre, avec leur nom affiché
    start: dict[str, Any] = field(default_factory=dict)
    loops: bool = False  # la fin s'enchaîne avec le début


_L, _P, _S = {"length": "Durée"}, {"pitch": "Hauteur"}, {"space": "Espace"}
_GAME = {**_L, **_P, "rough": "Grain", "bright": "Clarté", **_S}
MADE: dict[str, MadeKind] = {
    # --- Impacts
    "boom": MadeKind(
        "Impact grave", "Impacts", "Un coup sourd de bande-annonce",
        {**_L, **_P, "body": "Grave", "bright": "Claquement", "rough": "Saturation", **_S},
        {"length": 2.5, "body": 0.8, "space": 0.35},
    ),
    "hit": MadeKind(
        "Coup métallique", "Impacts", "Une tôle ou une enclume frappée",
        {**_L, **_P, "body": "Poids", "bright": "Éclat", "rough": "Saturation", **_S},
        {"length": 2.0, "space": 0.3},
    ),
    "braam": MadeKind(
        "Cuivre géant", "Impacts", "La note énorme des bandes-annonces",
        {**_L, **_P, "body": "Grave", "bright": "Ouverture", "rough": "Saturation", **_S},
        {"length": 3.5, "rough": 0.5, "space": 0.35},
    ),
    "explosion": MadeKind(
        "Explosion", "Impacts", "Le souffle, le grondement et les débris",
        {**_L, **_P, "body": "Grave", "bright": "Éclat", "density": "Débris", **_S},
        {"length": 3.5, "body": 0.7, "space": 0.25},
    ),
    "punch": MadeKind(
        "Coup de poing", "Impacts", "Court et sec, comme au cinéma",
        {**_L, **_P, "body": "Poids", "bright": "Claque", "rough": "Saturation", **_S},
        {"length": 0.35, "body": 0.6},
    ),
    "slam": MadeKind(
        "Porte lourde", "Impacts", "Une porte qui claque et vibre",
        {**_L, **_P, "body": "Poids", "bright": "Loquet", "rough": "Vibration", **_S},
        {"length": 1.2, "space": 0.3},
    ),
    "glass": MadeKind(
        "Verre brisé", "Impacts", "Le choc, puis les éclats qui retombent",
        {**_L, **_P, "bright": "Finesse", "density": "Éclats", **_S}, {"length": 1.6},
    ),
    # --- Transitions
    "whoosh": MadeKind(
        "Passage", "Transitions", "Un souffle qui traverse l'image, pour une coupe ou un titre",
        {**_L, **_P, "body": "Traversée", "bright": "Finesse", "rough": "Turbulence", **_S},
        {"length": 0.7},
    ),
    "riser": MadeKind(
        "Montée", "Transitions", "La tension grimpe jusqu'à la coupe",
        {**_L, **_P, "body": "Note", "bright": "Souffle", "rough": "Battements", **_S},
        {"length": 4.0, "rough": 0.4, "space": 0.2},
    ),
    "downer": MadeKind(
        "Descente", "Transitions", "Tout retombe après un impact",
        {**_L, **_P, "body": "Note", "bright": "Souffle", "rough": "Battements", **_S},
        {"length": 3.0, "rough": 0.0, "space": 0.3},
    ),
    "suck": MadeKind(
        "Aspiration", "Transitions", "Un son à l'envers, qui mène droit à la coupe",
        {**_L, **_P, "body": "Note", "bright": "Éclat", **_S}, {"length": 1.5, "space": 0.4},
    ),
    # --- Tension
    "drone": MadeKind(
        "Nappe sombre", "Tension", "Un fond grave qui bouge lentement",
        {**_L, **_P, "body": "Grave", "bright": "Ouverture", "rough": "Mouvement", **_S},
        {"length": 20.0, "bright": 0.3, "space": 0.5}, loops=True,
    ),
    "strings": MadeKind(
        "Cordes tendues", "Tension", "Des notes serrées qui enflent, comme dans un film d'horreur",
        {**_L, **_P, "bright": "Clarté", "rough": "Tremblement", "density": "Dissonance", **_S},
        {"length": 6.0, "space": 0.4},
    ),
    "heart": MadeKind(
        "Battement de cœur", "Tension", "Deux coups sourds, plus ou moins rapides",
        {**_L, **_P, "density": "Rythme", "body": "Grave", **_S},
        {"length": 10.0, "density": 0.3}, loops=True,
    ),
    "clock": MadeKind(
        "Tic-tac", "Tension", "Une horloge, une fois par seconde ou plus vite",
        {**_L, **_P, "density": "Rythme", "bright": "Éclat", **_S},
        {"length": 10.0, "density": 0.25, "space": 0.2}, loops=True,
    ),
    "bell": MadeKind(
        "Cloche", "Tension", "Une cloche frappée, de la clochette au bourdon",
        {**_L, **_P, "body": "Grave", "bright": "Éclat", **_S}, {"length": 5.0, "space": 0.3},
    ),
    # --- Jeu vidéo
    "coin": MadeKind("Pièce", "Jeu vidéo", "Deux notes : quelque chose de ramassé",
                     _GAME, {"length": 0.45}),
    "jump": MadeKind("Saut", "Jeu vidéo", "Une note qui grimpe", _GAME, {"length": 0.3}),
    "hurt": MadeKind("Dégât", "Jeu vidéo", "Une note sale qui tombe",
                     _GAME, {"length": 0.35, "rough": 0.6}),
    "power": MadeKind("Bonus", "Jeu vidéo", "Des notes qui montent vite", _GAME, {"length": 0.8}),
    "lose": MadeKind("Perdu", "Jeu vidéo", "Des notes qui descendent", _GAME, {"length": 1.4}),
    "laser": MadeKind("Laser", "Jeu vidéo", "Un tir qui file vers le grave",
                      _GAME, {"length": 0.4}),
    # --- Interface
    "click": MadeKind(
        "Clic", "Interface", "Un bouton ou une souris", {**_P, "bright": "Finesse", **_S},
        {"length": 0.08},
    ),
    "pop": MadeKind(
        "Pop", "Interface", "Une bulle, pour faire apparaître un élément",
        {**_L, **_P, "body": "Élan", **_S}, {"length": 0.15},
    ),
    "notify": MadeKind(
        "Notification", "Interface", "Deux notes claires",
        {**_L, **_P, "bright": "Éclat", **_S}, {"length": 1.0, "space": 0.15},
    ),
    "error": MadeKind(
        "Erreur", "Interface", "Deux notes basses qui refusent",
        {**_L, **_P, "rough": "Grain", **_S}, {"length": 0.5, "rough": 0.5},
    ),
    "beep": MadeKind(
        "Bip de censure", "Interface", "Une note tenue, à poser sur un mot",
        {**_L, **_P, "rough": "Grain"}, {"length": 0.6, "rough": 0.0},
    ),
    "typing": MadeKind(
        "Clavier", "Interface", "Des touches frappées sans régularité",
        {**_L, **_P, "density": "Rythme", "bright": "Finesse", **_S}, {"length": 8.0}, loops=True,
    ),
    "glitch": MadeKind(
        "Parasites", "Interface", "Une machine qui déraille",
        {**_L, **_P, "density": "Rythme", "rough": "Saleté", **_S}, {"length": 0.8, "rough": 0.5},
    ),
    "static": MadeKind(
        "Radio brouillée", "Interface", "Souffle, crachements et sifflement qui dérive",
        {**_L, **_P, "density": "Crachements", "body": "Sifflement"}, {"length": 8.0}, loops=True,
    ),
    "alarm": MadeKind(
        "Alarme", "Interface", "Une sirène, lente ou pressée",
        {**_L, **_P, "density": "Rythme", "body": "Glissement", "rough": "Grain", **_S},
        {"length": 6.0, "space": 0.3}, loops=True,
    ),
    # --- Ambiances
    "wind": MadeKind(
        "Vent", "Ambiances", "De la brise à la tempête, avec ses rafales",
        {**_L, **_P, "body": "Grave", "rough": "Rafales", "bright": "Sifflement"},
        {"length": 30.0, "rough": 0.5, "bright": 0.3}, loops=True,
    ),
    "rain": MadeKind(
        "Pluie", "Ambiances", "Du crachin à l'averse",
        {**_L, "density": "Force", "body": "Toit", "bright": "Finesse", **_S},
        {"length": 30.0, "body": 0.3}, loops=True,
    ),
    "thunder": MadeKind(
        "Tonnerre", "Ambiances", "Un éclair, tout près ou au loin",
        {**_L, **_P, "bright": "Proximité", "rough": "Roulement", **_S},
        {"length": 7.0, "rough": 0.6, "space": 0.4},
    ),
    "sea": MadeKind(
        "Mer", "Ambiances", "Les vagues arrivent et se retirent",
        {**_L, "density": "Rythme", "body": "Large", "bright": "Écume"}, {"length": 40.0},
        loops=True,
    ),
    "fire": MadeKind(
        "Feu", "Ambiances", "Un feu de camp qui crépite",
        {**_L, "density": "Crépitement", "body": "Souffle", "bright": "Finesse"},
        {"length": 30.0}, loops=True,
    ),
    "night": MadeKind(
        "Nuit d'été", "Ambiances", "Des grillons, proches et lointains",
        {**_L, **_P, "density": "Nombre", "body": "Fond", **_S}, {"length": 20.0}, loops=True,
    ),
    "birds": MadeKind(
        "Oiseaux", "Ambiances", "Des chants épars au petit matin",
        {**_L, **_P, "density": "Nombre", "body": "Fond", **_S},
        {"length": 20.0, "space": 0.3}, loops=True,
    ),
    "cave": MadeKind(
        "Grotte", "Ambiances", "Un fond sourd et des gouttes qui résonnent",
        {**_L, **_P, "density": "Gouttes", "body": "Fond", **_S},
        {"length": 30.0, "density": 0.35, "space": 0.7}, loops=True,
    ),
    "room": MadeKind(
        "Pièce vide", "Ambiances", "Le silence d'une pièce, pour combler un trou dans le son",
        {**_L, "body": "Ronflement", "bright": "Souffle"},
        {"length": 30.0, "body": 0.2}, loops=True,
    ),
    "engine": MadeKind(
        "Moteur", "Ambiances", "Une machine ou un vaisseau qui tourne",
        {**_L, **_P, "body": "Grave", "bright": "Clarté", "rough": "Vibration", **_S},
        {"length": 15.0}, loops=True,
    ),
}  # fmt: skip


def is_made(path: str) -> bool:
    return path.startswith(_PREFIX)


def defaults(kind: str) -> dict[str, Any]:
    """Réglages d'origine d'un son, variation comprise."""
    known = MADE[kind]
    names = {"length", *known.settings, "variation"}
    start = _PLAIN | known.start
    return {name: start[name] for name in MADE_LIMITS if name in names}


def recipe(kind: str, **settings: Any) -> str:
    """Chemin d'un son fabriqué. Refuse une sorte ou un réglage inconnus."""
    if kind not in MADE:
        raise ValueError(f"Son inconnu : {kind}. Choix : {', '.join(MADE)}")
    usual, kept = defaults(kind), {}
    for name, value in settings.items():
        if name not in usual:
            raise ValueError(f"Réglage inconnu : {name}. Choix : {', '.join(usual)}")
        low, high = MADE_LIMITS[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not low <= value <= high
        ):
            raise ValueError(f"{name} : entre {low:g} et {high:g}")
        value = int(value) if name == "variation" else round(float(value), 4)
        if value != usual[name]:
            kept[name] = value
    return _PREFIX + json.dumps([kind, dict(sorted(kept.items()))], separators=(",", ":"))


def read_recipe(path: str) -> tuple[str, dict[str, Any]]:
    """Sorte et réglages complets d'un son fabriqué. Refuse une recette abîmée."""
    try:
        kind, given = json.loads(path.removeprefix(_PREFIX))
    except (ValueError, RecursionError) as error:
        raise ValueError("Son fabriqué illisible") from error
    if not isinstance(kind, str) or not isinstance(given, Mapping):
        raise ValueError("Son fabriqué illisible")
    recipe(kind, **given)
    return kind, defaults(kind) | given


def samples(kind: str, settings: Mapping[str, Any]) -> int:
    """Nombre d'échantillons d'un son. Une boucle dure des secondes entières : elle tombe ainsi sur
    une image du montage, et rien n'en est coupé quand on la répète."""
    if MADE[kind].loops:
        return max(1, round(settings["length"])) * RATE
    return math.ceil(round(settings["length"] * RATE) / STEP) * STEP
