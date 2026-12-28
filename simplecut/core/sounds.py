"""Catalogue des effets sonores : ce que lisent le moteur, l'interface, les scripts et l'assistant.

Un effet se pose sur un clip, sur une piste entière ou sur la sortie. Les réglages de toutes les
sortes portent les mêmes noms et les mêmes limites : ceux de `model.Sound`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class SoundKind:
    label: str
    group: str
    about: str
    settings: dict[str, str]  # réglages utiles, dans l'ordre, avec leur nom affiché
    start: dict[str, Any] = field(default_factory=dict)  # valeurs données quand on l'ajoute
    modes: dict[str, str] = field(default_factory=dict)  # le premier est celui d'origine


MIX = {"mix": "Dosage"}
SOUNDS: dict[str, SoundKind] = {
    "reverb": SoundKind(
        "Réverbération", "Espace", "Le son résonne dans un lieu, de la petite pièce à la grotte",
        {"size": "Durée", "time": "Recul", "damp": "Étouffement", "width": "Largeur", **MIX},
        {"size": 1.8, "time": 0.015, "damp": 0.5, "mix": 0.3},
        {"room": "Pièce", "hall": "Salle", "plate": "Plaque", "cave": "Grotte"},
    ),
    "place": SoundKind(
        "Lieu enregistré", "Espace",
        "Le son prend la résonance d'un vrai lieu ou d'un objet, tirée d'un fichier son",
        {"gain": "Gain", **MIX}, {"mix": 0.5},
    ),
    "echo": SoundKind(
        "Écho", "Espace", "Répétitions qui s'éloignent",
        {"time": "Intervalle", "feedback": "Répétitions", "damp": "Étouffement",
         "width": "Gauche, droite", **MIX},
        {"time": 0.35, "feedback": 0.45, "damp": 0.3, "width": 0.0, "mix": 0.35},
    ),
    "around": SoundKind(
        "Autour de la tête", "Espace",
        "Place le son devant, derrière ou sur un côté, plus ou moins loin. À écouter au casque",
        {"angle": "Direction", "distance": "Distance"}, {"angle": 60.0, "distance": 0.2},
    ),
    "stereo": SoundKind(
        "Largeur stéréo", "Espace", "Resserre le son au centre, ou l'élargit sur les côtés",
        {"width": "Largeur"}, {"width": 1.5},
    ),
    "eq": SoundKind(
        "Égaliseur à courbe", "Fréquences",
        "Relève ou baisse chaque fréquence, en dessinant une courbe", {"gain": "Gain"},
    ),
    "filter": SoundKind(
        "Filtre", "Fréquences", "Ne garde que les graves, les aigus ou une bande. S'anime",
        {"cutoff": "Fréquence", "resonance": "Résonance", **MIX},
        {"cutoff": 800.0, "resonance": 0.2},
        {"low": "Garder les graves", "high": "Garder les aigus", "band": "Garder une bande",
         "notch": "Retirer une bande"},
    ),
    "drive": SoundKind(
        "Saturation", "Caractère", "Chaleur légère, ou son qui crache",
        {"drive": "Force", "damp": "Adoucir", "gain": "Gain", **MIX}, {"drive": 0.4, "damp": 0.2},
        {"tube": "Lampe", "tape": "Bande", "clip": "Écrêtage", "fold": "Repli"},
    ),
    "crush": SoundKind(
        "Vieille console", "Caractère", "Peu de bits et peu d'échantillons, comme un jeu 8 bits",
        {"bits": "Bits", "cutoff": "Finesse", **MIX}, {"bits": 6.0, "cutoff": 5000.0},
    ),
    "ring": SoundKind(
        "Voix métallique", "Caractère", "Multiplie le son par une note : robot, extraterrestre",
        {"cutoff": "Fréquence", **MIX}, {"cutoff": 60.0, "mix": 0.8},
    ),
    "vocoder": SoundKind(
        "Vocodeur", "Caractère", "La parole passe par un synthétiseur",
        {"cutoff": "Note", **MIX}, {"cutoff": 110.0},
        {"saw": "Synthétiseur", "choir": "Accord", "noise": "Chuchotement"},
    ),
    "vinyl": SoundKind(
        "Vieux disque", "Caractère", "Craquements, souffle et vitesse qui flotte",
        {"depth": "Craquements", "drive": "Souffle", "resonance": "Flottement"},
        {"depth": 0.4, "drive": 0.25, "resonance": 0.2},
    ),
    "pitch": SoundKind(
        "Hauteur", "Hauteur", "Plus grave ou plus aigu, sans changer la durée",
        {"semitones": "Demi-tons", "formant": "Timbre", **MIX}, {"semitones": -5.0},
    ),
    "chorus": SoundKind(
        "Chœur", "Mouvement", "Épaissit le son, comme si plusieurs jouaient ensemble",
        {"rate": "Vitesse", "depth": "Profondeur", "width": "Largeur", **MIX},
        {"rate": 0.8, "depth": 0.4, "mix": 0.5},
    ),
    "flanger": SoundKind(
        "Flanger", "Mouvement", "Balayage creux, comme un avion qui passe",
        {"rate": "Vitesse", "depth": "Profondeur", "feedback": "Insistance", **MIX},
        {"rate": 0.25, "depth": 0.6, "feedback": 0.6, "mix": 0.5},
    ),
    "phaser": SoundKind(
        "Phaser", "Mouvement", "Creux qui montent et descendent dans le son",
        {"rate": "Vitesse", "depth": "Profondeur", "resonance": "Insistance", **MIX},
        {"rate": 0.4, "depth": 0.7, "resonance": 0.3, "mix": 0.8},
    ),
    "vibrato": SoundKind(
        "Vibrato", "Mouvement", "La hauteur ondule",
        {"rate": "Vitesse", "depth": "Profondeur"}, {"rate": 5.0, "depth": 0.3},
    ),
    "tremolo": SoundKind(
        "Trémolo", "Mouvement", "Le volume ondule, ou se hache",
        {"rate": "Vitesse", "depth": "Profondeur"}, {"rate": 6.0, "depth": 0.7},
        {"sine": "Ondulation", "square": "Hachage", "fall": "Coups"},
    ),
    "autopan": SoundKind(
        "Va-et-vient", "Mouvement", "Le son passe de gauche à droite",
        {"rate": "Vitesse", "depth": "Profondeur"}, {"rate": 0.5, "depth": 0.8},
    ),
    "compressor": SoundKind(
        "Compresseur", "Dynamique", "Retient ce qui dépasse un seuil",
        {"threshold": "Seuil", "ratio": "Taux", "attack": "Attaque", "release": "Retour",
         "gain": "Gain", **MIX},
        {"threshold": -24.0, "ratio": 4.0, "attack": 0.01, "release": 0.15, "gain": 4.0},
    ),
    "gate": SoundKind(
        "Porte de bruit", "Dynamique", "Coupe ce qui est plus faible qu'un seuil",
        {"threshold": "Seuil", "attack": "Ouverture", "release": "Fermeture"},
        {"threshold": -45.0, "attack": 0.005, "release": 0.2},
    ),
    "punch": SoundKind(
        "Impact", "Dynamique", "Renforce ou adoucit le début des sons, et leur traîne",
        {"punch": "Attaque", "sustain": "Traîne", "gain": "Gain"}, {"punch": 6.0},
    ),
    "limiter": SoundKind(
        "Limiteur", "Dynamique", "Rien ne dépasse le plafond, sans son coupé",
        {"gain": "Gain", "threshold": "Plafond"}, {"threshold": -1.0},
    ),
}  # fmt: skip

# Tout prêts : une suite d'effets.
CHAINS: dict[str, tuple[str, str, list[dict[str, Any]]]] = {
    "phone": ("Téléphone", "Appareils", [
        {"kind": "filter", "mode": "band", "cutoff": 1200.0, "resonance": 0.25},
        {"kind": "drive", "mode": "clip", "drive": 0.35},
        {"kind": "compressor", "threshold": -30.0, "ratio": 8.0, "gain": 6.0},
    ]),
    "radio": ("Talkie-walkie", "Appareils", [
        {"kind": "filter", "mode": "band", "cutoff": 1700.0, "resonance": 0.45},
        {"kind": "drive", "mode": "clip", "drive": 0.7},
        {"kind": "crush", "bits": 8.0, "cutoff": 4000.0, "mix": 0.5},
    ]),
    "speaker": ("Haut-parleur de gare", "Appareils", [
        {"kind": "filter", "mode": "band", "cutoff": 1400.0, "resonance": 0.3},
        {"kind": "echo", "time": 0.14, "feedback": 0.3, "mix": 0.3},
        {"kind": "reverb", "mode": "hall", "size": 2.5, "mix": 0.35},
    ]),
    "record": ("Vieux disque", "Appareils", [
        {"kind": "filter", "mode": "band", "cutoff": 1300.0, "resonance": 0.05},
        {"kind": "vinyl", "depth": 0.5, "drive": 0.35, "resonance": 0.35},
    ]),
    "console": ("Jeu 8 bits", "Appareils", [
        {"kind": "crush", "bits": 4.0, "cutoff": 4000.0},
    ]),
    "wall": ("Derrière un mur", "Lieux", [
        {"kind": "filter", "mode": "low", "cutoff": 380.0},
        {"kind": "reverb", "mode": "room", "size": 0.5, "mix": 0.2},
    ]),
    "water": ("Sous l'eau", "Lieux", [
        {"kind": "filter", "mode": "low", "cutoff": 480.0, "resonance": 0.35},
        {"kind": "vibrato", "rate": 0.7, "depth": 0.3},
        {"kind": "reverb", "mode": "cave", "size": 1.6, "damp": 0.8, "mix": 0.35},
    ]),
    "bathroom": ("Salle de bain", "Lieux", [
        {"kind": "reverb", "mode": "room", "size": 0.8, "damp": 0.1, "time": 0.002, "mix": 0.35},
    ]),
    "cathedral": ("Cathédrale", "Lieux", [
        {"kind": "reverb", "mode": "hall", "size": 6.0, "damp": 0.45, "time": 0.04, "mix": 0.45},
    ]),
    "cavern": ("Grotte", "Lieux", [
        {"kind": "echo", "time": 0.42, "feedback": 0.4, "damp": 0.6, "width": 0.7, "mix": 0.3},
        {"kind": "reverb", "mode": "cave", "size": 4.0, "damp": 0.6, "mix": 0.5},
    ]),
    "monster": ("Monstre", "Voix", [
        {"kind": "pitch", "semitones": -9.0, "formant": -4.0},
        {"kind": "drive", "mode": "tube", "drive": 0.45, "damp": 0.4},
        {"kind": "reverb", "mode": "cave", "size": 1.5, "mix": 0.2},
    ]),
    "demon": ("Démon", "Voix", [
        {"kind": "pitch", "semitones": -7.0, "formant": -3.0, "mix": 0.6},
        {"kind": "ring", "cutoff": 38.0, "mix": 0.35},
        {"kind": "reverb", "mode": "hall", "size": 3.0, "mix": 0.3},
    ]),
    "chipmunk": ("Petit personnage", "Voix", [
        {"kind": "pitch", "semitones": 7.0, "formant": 5.0},
    ]),
    "robot": ("Robot", "Voix", [
        {"kind": "vocoder", "mode": "saw", "cutoff": 110.0, "mix": 0.85},
        {"kind": "chorus", "rate": 0.5, "depth": 0.3, "mix": 0.3},
    ]),
    "ghost": ("Fantôme", "Voix", [
        {"kind": "vocoder", "mode": "noise", "mix": 0.7},
        {"kind": "echo", "time": 0.25, "feedback": 0.55, "width": 1.0, "mix": 0.35},
        {"kind": "reverb", "mode": "hall", "size": 5.0, "mix": 0.5},
    ]),
    "inside": ("Pensée intérieure", "Voix", [
        {"kind": "stereo", "width": 1.6},
        {"kind": "chorus", "rate": 0.3, "depth": 0.25, "mix": 0.25},
        {"kind": "reverb", "mode": "plate", "size": 2.2, "mix": 0.35},
    ]),
    "loud": ("Voix de vidéo", "Voix", [
        {"kind": "eq", "curve": [[0.12, 0.2], [0.24, 0.5], [0.45, 0.46], [0.75, 0.6], [0.9, 0.56]]},
        {"kind": "compressor", "threshold": -26.0, "ratio": 4.0, "gain": 6.0},
        {"kind": "limiter", "threshold": -2.0},
    ]),
    "big": ("Impact géant", "Bruitages", [
        {"kind": "punch", "punch": 8.0, "sustain": 4.0},
        {"kind": "drive", "mode": "tape", "drive": 0.4},
        {"kind": "reverb", "mode": "hall", "size": 3.5, "mix": 0.3},
        {"kind": "limiter", "threshold": -1.0},
    ]),
    "glue": ("Sortie bien tenue", "Bruitages", [
        {"kind": "compressor", "threshold": -18.0, "ratio": 2.0, "attack": 0.03, "release": 0.25,
         "gain": 2.0},
        {"kind": "limiter", "threshold": -1.0},
    ]),
}  # fmt: skip
