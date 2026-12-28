"""État d'un projet.

Tout est immuable : une commande produit un nouvel état, elle ne modifie jamais l'ancien.
L'annulation revient donc à reprendre l'état précédent.

Les positions sur la timeline sont des numéros d'image entiers. Les temps dans les fichiers
source sont des fractions de seconde. Aucun flottant : rien ne dérive, même après une heure.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields, replace
from fractions import Fraction
from operator import attrgetter, is_
from typing import Any

from . import pace
from .effects import EFFECTS
from .made import is_made
from .nodes import FIXED, MODES, NODES
from .pace import Ramp
from .sounds import SOUNDS

FORMAT_VERSION = 19
MODELS = (".glb", ".gltf")
MAX_SIZE = 32768
IMAGE_SECONDS = 5
VIDEO, AUDIO = "video", "audio"


class ProjectError(ValueError):
    """Projet invalide ou commande impossible. Le message est destiné à l'utilisateur."""


@dataclass(frozen=True, slots=True)
class Knob:
    """Un réglage d'un effet, montré sans avoir à l'ouvrir."""

    label: str
    clip: int  # élément de la scène
    name: str  # un réglage de `Look`, `title.text` ou `title.color`
    amount: float = 1.0  # pour un réglage animé : force du mouvement
    base: tuple[float, ...] = ()  # et ses images clés pour une force de 1


@dataclass(frozen=True, slots=True)
class Recipe:
    """D'où vient une scène posée comme effet, et comment elle s'adapte : voir `core.reusable`.

    Sans `source`, c'est la vidéo que montre un effet."""

    source: str = ""  # numéro de l'effet enregistré
    whole: bool = False  # étirer tout l'effet, au lieu du seul moment le plus calme
    hold: tuple[int, int] = (0, 0)  # ce moment, en images
    pace: float = 1.0  # vitesse de ce qui l'entoure
    knobs: tuple[Knob, ...] = ()


@dataclass(frozen=True, slots=True)
class Media:
    id: int
    path: str
    name: str
    duration: Fraction
    has_video: bool
    has_audio: bool
    width: int = 0
    height: int = 0
    fps: Fraction | None = None
    is_image: bool = False
    is_sequence: bool = False  # montage imbriqué : son contenu est dans le projet
    is_scene: bool = False  # séquence montée dans l'espace, avec l'onglet Scène 3D
    effect: Recipe | None = None  # scène posée comme effet, ou vidéo que montre un effet

    @property
    def is_model(self) -> bool:
        """Vrai pour un objet 3D. C'est aussi une photo : il ne bouge pas de lui-même."""
        return self.path.lower().endswith(MODELS)

    @property
    def is_made(self) -> bool:
        """Vrai pour un son fabriqué : son chemin est sa recette, il n'a pas de fichier."""
        return is_made(self.path)


Points = tuple[tuple[float, float], ...]


@dataclass(frozen=True, slots=True)
class Grade:
    """Étalonnage d'une image. Tout est neutre par défaut."""

    exposure: float = 0.0
    contrast: float = 0.0
    highlights: float = 0.0
    shadows: float = 0.0
    saturation: float = 1.0
    temperature: float = 0.0
    tint: float = 0.0
    # Roues des ombres, des tons moyens, des hautes lumières, et de toute l'image : une couleur,
    # aux directions du vecteurscope (x vers le bleu, y vers le rouge), et un niveau.
    lift_x: float = 0.0
    lift_y: float = 0.0
    lift: float = 0.0
    gamma_x: float = 0.0
    gamma_y: float = 0.0
    gamma: float = 0.0
    gain_x: float = 0.0
    gain_y: float = 0.0
    gain: float = 0.0
    offset_x: float = 0.0
    offset_y: float = 0.0
    offset: float = 0.0
    # Courbes : points (entrée, sortie), de 0 à 1. Sans point, elles ne changent rien.
    curve: Points = ()
    curve_red: Points = ()
    curve_green: Points = ()
    curve_blue: Points = ()
    # Courbes par teinte : l'entrée fait le tour des couleurs à partir du rouge, et 0,5 en sortie
    # ne change rien.
    hue_hue: Points = ()
    hue_saturation: Points = ()
    hue_luma: Points = ()
    # Table de couleurs, dans un fichier .cube
    lut: str = ""
    lut_amount: float = 1.0

    @property
    def color(self) -> tuple:
        """Tout l'étalonnage : deux images qui ont le même se calculent pareil."""
        return _COLOR(self)


@dataclass(frozen=True, slots=True)
class Zone(Grade):
    """Étalonnage d'une partie de l'image : une forme, des couleurs, ou les deux à la fois."""

    id: int = 1  # dans le clip
    shape: str = "ellipse"
    # Place dans l'image du clip, en fraction de sa largeur et de sa hauteur, 0 = centré. La forme
    # suit donc l'image quand on la déplace, l'agrandit ou la retourne.
    x: float = 0.0
    y: float = 0.0
    width: float = 0.5
    height: float = 0.5  # pour un dégradé : longueur du passage
    rotation: float = 0.0
    soft: float = 0.5  # part de la forme, depuis le bord, où l'effet s'estompe
    # Couleurs visées, dans l'image d'origine : une teinte, de 0 à 1 à partir du rouge, avec un
    # écart de chaque côté, puis des saturations et des luminosités.
    hue: float = 0.0
    hue_width: float = 0.5
    vivid_low: float = 0.0
    vivid_high: float = 1.0
    luma_low: float = 0.0
    luma_high: float = 1.0
    key_soft: float = 0.1
    invert: bool = False
    amount: float = 1.0
    erase: float = 0.0  # 1 : ce que prend la zone devient transparent
    blur: float = 0.0  # flou de ce que prend la zone, bords compris

    @property
    def acts(self) -> bool:
        """Faux si l'image est la même sans cette zone."""
        return self.amount > 0 and (self.erase > 0 or self.blur > 0 or self.color != _NEUTRAL.color)

    @property
    def keyed(self) -> bool:
        """Vrai si elle ne prend pas toutes les couleurs."""
        ranges = self.vivid_low, self.vivid_high, self.luma_low, self.luma_high
        return self.hue_width < 0.5 or ranges != (0, 1, 0, 1)


@dataclass(frozen=True, slots=True)
class Node(Zone):
    """Étape du graphe d'un clip. Sa sorte dit lesquels de ses réglages servent : voir `NODES`."""

    kind: str = "color"
    inputs: tuple[int, ...] = ()  # numéro du nœud branché sur chaque entrée, ou 0
    left: float = 0.0  # place dans l'éditeur
    top: float = 0.0
    scale: float = 1.0  # pour un placement
    mode: str = "normal"  # pour un mélange
    fill: str = "#ffffff"  # pour une couleur unie
    # Mêmes réglages que ceux de `Look`. Le flou est celui de `Zone`.
    screen: str = ""
    screen_clean: float = 0.05
    screen_solid: float = 0.1
    screen_spill: float = 1.0
    screen_shrink: float = 0.0
    screen_soft: float = 0.0
    aberration: float = 0.0
    bulge: float = 0.0
    bokeh: float = 0.0
    tilt: float = 0.0
    vignette: float = 0.0
    motion: float = 0.0
    motion_angle: float = 0.0
    zoom_blur: float = 0.0
    sharpen: float = 0.0
    glow: float = 0.0
    halation: float = 0.0
    flare: float = 0.0
    rays: float = 0.0
    glitch: float = 0.0
    fringe: float = 0.0
    scan: float = 0.0
    pixelate: float = 0.0
    posterize: float = 0.0
    halftone: float = 0.0
    outline: float = 0.0
    grain: float = 0.0


@dataclass(frozen=True, slots=True)
class Sound:
    """Effet sonore. Sa sorte dit lesquels de ses réglages servent : voir `SOUNDS`."""

    id: int = 1  # dans le clip ou la piste
    kind: str = "reverb"
    on: bool = True
    mode: str = ""  # variante ; vide : la première
    mix: float = 1.0  # part du son transformé
    gain: float = 0.0  # décibels
    size: float = 2.0  # secondes
    time: float = 0.0  # secondes
    feedback: float = 0.5
    damp: float = 0.5
    width: float = 1.0
    angle: float = 0.0  # degrés, vers la droite ; 0 : devant
    distance: float = 0.0
    cutoff: float = 1000.0  # hertz
    resonance: float = 0.0
    drive: float = 0.0
    bits: float = 16.0
    semitones: float = 0.0
    formant: float = 0.0  # demi-tons
    rate: float = 1.0  # hertz
    depth: float = 0.5
    threshold: float = -24.0  # décibels
    ratio: float = 4.0
    attack: float = 0.01  # secondes
    release: float = 0.2
    punch: float = 0.0  # décibels
    sustain: float = 0.0
    # Fréquence, de 0 pour 20 Hz à 1 pour 20 kHz, et niveau : 0,5 ne change rien, 0 et 1 font
    # 24 dB de moins et de plus.
    curve: Points = ()
    file: str = ""  # son d'un lieu, pour en prendre la résonance


@dataclass(frozen=True, slots=True)
class Pin:
    """Point d'une marionnette, posé sur l'image : voir `core.puppet`. Relié à un autre, il tourne
    autour de lui, et ce qui est relié à lui le suit."""

    id: int = 1
    parent: int = 0  # 0 : il se déplace librement
    name: str = ""
    home_x: float = 0.5  # place au repos, en fraction de l'image à l'endroit
    home_y: float = 0.5
    turn: float = 0.0  # degrés, dans le sens des aiguilles d'une montre
    stretch: float = 1.0  # longueur jusqu'au point auquel il est relié
    x: float = 0.0  # déplacement d'un point libre, en hauteurs d'image
    y: float = 0.0


@dataclass(frozen=True, slots=True)
class Look(Grade):
    """Réglages d'un clip. Tout est neutre par défaut."""

    # Placement : fraction de la largeur et de la hauteur du cadre, 0 = centré.
    x: float = 0.0
    y: float = 0.0
    scale: float = 1.0
    rotation: float = 0.0
    opacity: float = 1.0
    crop_left: float = 0.0
    crop_right: float = 0.0
    crop_top: float = 0.0
    crop_bottom: float = 0.0
    flip_h: bool = False
    flip_v: bool = False
    # Dans l'espace : voir `render.space`. Profondeur en hauteurs de cadre, vers le fond, et degrés.
    z: float = 0.0
    turn_x: float = 0.0  # bascule : le haut s'éloigne
    turn_y: float = 0.0  # pivot : le côté droit s'éloigne
    lens: float = 40.0  # angle de vue vertical
    space: bool = False  # vu par la caméra et éclairé, au lieu de rester devant elles
    near: float = 0.0  # hauteurs de cadre : plus près de la caméra, il s'efface
    # Pour une lumière. Sa place est celle du clip.
    light_color: str = "#ffffff"
    light_power: float = 1.0
    light_reach: float = 2.0  # hauteurs de cadre où elle perd la moitié de sa force
    light_fill: float = 0.15  # clarté de ce qu'aucune lumière n'atteint
    # Fond retiré, le plus souvent un fond vert : sa couleur, encodée pour l'écran, ou rien
    screen: str = ""
    subject: str = ""  # fichier du masque d'un sujet détouré, ou rien : voir `matting.subject`
    between: str = ""  # fichier des images intermédiaires d'un ralenti : voir `media.between`
    screen_clean: float = 0.05  # opacité en dessous de laquelle il ne reste rien
    screen_solid: float = 0.1  # transparence en dessous de laquelle il ne manque rien
    screen_spill: float = 1.0  # part du reflet du fond retirée du sujet
    screen_shrink: float = 0.0  # bord mangé, puis bord flouté
    screen_soft: float = 0.0
    # Effets visuels : voir `core.effects`. 0 ne change rien.
    aberration: float = 0.0
    bulge: float = 0.0
    bokeh: float = 0.0
    tilt: float = 0.0
    vignette: float = 0.0
    blur: float = 0.0
    motion: float = 0.0
    motion_angle: float = 0.0  # sens du flou de mouvement, en degrés
    zoom_blur: float = 0.0
    sharpen: float = 0.0
    glow: float = 0.0
    halation: float = 0.0
    flare: float = 0.0
    rays: float = 0.0
    glitch: float = 0.0
    fringe: float = 0.0
    scan: float = 0.0
    pixelate: float = 0.0
    posterize: float = 0.0
    halftone: float = 0.0
    outline: float = 0.0
    grain: float = 0.0
    shake: float = 0.0
    # Son
    volume: float = 0.0  # décibels
    pan: float = 0.0
    # Place autour de l'auditeur, dans un montage en 5.1 ou en 7.1 : voir `media.surround`.
    around: float = 0.0  # degrés, vers la droite ; 0 : devant
    reach: float = 1.0  # 1 : sur le cercle des enceintes ; 0 : partout ; -1 : en face
    spread: float = 1.0  # écart entre la gauche et la droite du son ; 0 : un seul point
    center: float = 1.0  # part confiée à l'enceinte centrale, plutôt qu'à ses deux voisines
    sub: float = 0.0  # graves envoyés au caisson
    # Posé dans l'espace en `x`, `y` et `z`, il s'entend de la caméra : voir `media.placed`.
    placed: bool = False
    earshot: float = 1.5  # hauteurs de cadre où il garde toute sa force, puis il faiblit
    doppler: float = 1.0  # part de l'effet Doppler ; 1 : comme en vrai
    low_cut: float = 0.0  # hertz : retire ce qui est plus grave
    bass: float = 0.0  # égaliseur, en décibels
    middle: float = 0.0
    treble: float = 0.0
    denoise: float = 0.0
    compress: float = 0.0
    duck: float = 0.0  # décibels de moins quand une voix parle
    voice: bool = False  # c'est cette voix ; sans aucune, tout clip que `duck` ne baisse pas
    # Fondus, en secondes : l'image vers la transparence, le son vers le silence
    fade_in: float = 0.0
    fade_out: float = 0.0
    zones: tuple[Zone, ...] = ()  # étalonnées l'une après l'autre, après toute l'image
    nodes: tuple[Node, ...] = ()  # graphe appliqué ensuite, ou rien
    sounds: tuple[Sound, ...] = ()  # effets sonores, appliqués l'un après l'autre
    pins: tuple[Pin, ...] = ()  # marionnette qui tord l'image, ou rien
    pieces: tuple[Points, ...] = ()  # contours des morceaux qui bougent devant le reste

    @property
    def cutout(self) -> tuple | None:
        """Tout ce qui décide du retrait du fond, ou None s'il reste en place."""
        return _CUTOUT(self) if self.screen or self.subject else None

    @property
    def flat(self) -> bool:
        """Vrai s'il est posé à plat dans le cadre, hors de toute caméra."""
        return not (self.z or self.turn_x or self.turn_y or self.space)

    @property
    def drawn_apart(self) -> bool:
        """Vrai si un effet, autre que le tremblement, change ses pixels."""
        return any(_DRAWN(self))

    @property
    def treated(self) -> bool:
        """Vrai si le son n'est pas celui du fichier, volume mis à part."""
        return any(_TREATED(self))

    def zone(self, number: int) -> Zone | Sound | Pin:
        """Une zone, un nœud, un effet sonore ou un point : voir `part_of`."""
        found = self.find_part(number)
        if found is None:
            kind, own = part_name(number)
            raise ProjectError(f"{kind} introuvable : {own}")
        return found

    def find_part(self, number: int) -> Zone | Sound | Pin | None:
        if number > PIN_PART:
            return next((p for p in self.pins if p.id == number - PIN_PART), None)
        if number > SOUND_PART:
            return next((s for s in self.sounds if s.id == number - SOUND_PART), None)
        parts = self.nodes if number < 0 else self.zones
        return next((part for part in parts if part.id == abs(number)), None)

    @property
    def parts(self) -> set[int]:
        """Numéros de ses zones, nœuds, effets sonores et points : voir `part_of`."""
        sounds = {SOUND_PART + sound.id for sound in self.sounds}
        sounds |= {PIN_PART + pin.id for pin in self.pins}
        return {zone.id for zone in self.zones} | {-node.id for node in self.nodes} | sounds

    def setting(self, name: str) -> Any:
        """Un réglage. Dans une zone il s'écrit `zone2.exposure`, dans un nœud `node2.exposure`,
        dans un effet sonore `sound2.mix`, pour un point de marionnette `pin2.turn`."""
        number, field = part_of(name)
        return getattr(self.zone(number) if number else self, field)

    def changed(self, values: dict[str, Any]) -> Look:
        """Le même, avec ces réglages, écrits comme pour `setting`."""
        plain: dict[str, Any] = {}
        inside: dict[int, dict[str, Any]] = {}
        for name, value in values.items():
            number, field = part_of(name)
            (inside.setdefault(number, {}) if number else plain)[field] = value
        look = replace(self, **plain) if plain else self
        for number in inside:
            look.zone(number)
        if inside:
            zones = tuple(replace(z, **inside.get(z.id, {})) for z in look.zones)
            nodes = tuple(replace(n, **inside.get(-n.id, {})) for n in look.nodes)
            sounds = tuple(replace(s, **inside.get(SOUND_PART + s.id, {})) for s in look.sounds)
            pins = tuple(replace(p, **inside.get(PIN_PART + p.id, {})) for p in look.pins)
            look = replace(look, zones=zones, nodes=nodes, sounds=sounds, pins=pins)
        return look


def part_of(name: str) -> tuple[int, str]:
    """Numéro de zone, ou 0 pour toute l'image, et nom du réglage. Le numéro d'un nœud est négatif,
    pour que tout ce qui règle une zone règle aussi un nœud. Celui d'un effet sonore vient après
    `SOUND_PART`, celui d'un point de marionnette après `PIN_PART`."""
    found = _IN_PART.fullmatch(name) if "." in name else None
    if not found:
        return 0, name
    number = int(found[2])
    starts = {"zone": 0, "node": 0, "sound": SOUND_PART, "pin": PIN_PART}
    return (-number if found[1] == "node" else starts[found[1]] + number), found[3]


def is_sound(number: int) -> bool:
    """Vrai si ce numéro de `part_of` est celui d'un effet sonore."""
    return SOUND_PART < number < PIN_PART


def in_zone(number: int, name: str) -> str:
    """Le contraire de `part_of`."""
    if not number:
        return name
    if number > PIN_PART:
        return f"pin{number - PIN_PART}.{name}"
    if number > SOUND_PART:
        return f"sound{number - SOUND_PART}.{name}"
    return f"node{-number}.{name}" if number < 0 else f"zone{number}.{name}"


def part_name(number: int) -> tuple[str, int]:
    """Comment désigner une partie d'un clip : sa sorte, et son propre numéro."""
    if number > PIN_PART:
        return "Point", number - PIN_PART
    if number > SOUND_PART:
        return "Effet sonore", number - SOUND_PART
    return ("Nœud", -number) if number < 0 else ("Zone", number)


SOUND_PART, PIN_PART = 10**6, 2 * 10**6
_IN_PART = re.compile(r"(zone|node|sound|pin)([1-9]\d{0,5})\.(\w+)")
SHAPES = {
    "ellipse": "Ellipse",
    "rectangle": "Rectangle",
    "gradient": "Dégradé",
    "all": "Toute l'image",
}
MOST_ZONES = 8  # par clip
MOST_NODES = 40
MOST_PINS, MOST_PIECES = 60, 8
MOST_SOUNDS = 16  # effets sonores par clip ou par piste
COLOR_FIELDS = tuple(f.name for f in fields(Grade))
WHEELS = ("lift", "gamma", "gain", "offset")
CURVES = ("curve", "curve_red", "curve_green", "curve_blue")
HUE_CURVES = ("hue_hue", "hue_saturation", "hue_luma")
MOST_POINTS = 32  # par courbe
CUTOUT_FIELDS = tuple(f.name for f in fields(Look) if f.name.startswith("screen"))
EFFECT_FIELDS = (*EFFECTS, "motion_angle")
_DRAWN = attrgetter(*(name for name in EFFECTS if name != "shake"))
TREATMENT_FIELDS = ("low_cut", "bass", "middle", "treble", "denoise", "compress")
SURROUND_FIELDS = ("around", "reach", "spread", "center", "sub")
SPEAKERS = {2: "Stéréo", 6: "Surround 5.1", 8: "Surround 7.1"}  # par nombre de voies
PLACED_FIELDS = ("placed", "earshot", "doppler")
SOUND_FIELDS = (
    "volume", "pan", *SURROUND_FIELDS, *PLACED_FIELDS, *TREATMENT_FIELDS, "duck", "voice", "sounds",
)  # fmt: skip
_TREATED = attrgetter(*TREATMENT_FIELDS)
_COLOR, _CUTOUT = attrgetter(*COLOR_FIELDS), attrgetter(*CUTOUT_FIELDS, "subject")
_NEUTRAL, _ZONE, _NODE = Look(), Zone(), Node()
SILENCE = -60.0  # en dessous, le clip est muet
LIMITS: dict[str, tuple[float, float]] = {
    "x": (-4, 4),
    "y": (-4, 4),
    "scale": (0.01, 20),
    "rotation": (-3600, 3600),
    "opacity": (0, 1),
    "crop_left": (0, 0.99),
    "crop_right": (0, 0.99),
    "crop_top": (0, 0.99),
    "crop_bottom": (0, 0.99),
    "z": (-20, 100),
    "turn_x": (-3600, 3600),
    "turn_y": (-3600, 3600),
    "lens": (5, 120),
    "near": (0, 4),
    "light_power": (0, 8),
    "light_reach": (0.05, 100),
    "light_fill": (0, 1),
    "exposure": (-5, 5),
    "contrast": (-1, 1),
    "highlights": (-1, 1),
    "shadows": (-1, 1),
    "saturation": (0, 2),
    "temperature": (-1, 1),
    "tint": (-1, 1),
    **{f"{wheel}{part}": (-1, 1) for wheel in WHEELS for part in ("_x", "_y", "")},
    "lut_amount": (0, 1),
    **{name: (0, 1) for name in CUTOUT_FIELDS if name != "screen"},
    **{name: (effect.low, 1) for name, effect in EFFECTS.items()},
    "motion_angle": (-3600, 3600),
    "volume": (SILENCE, 12),
    "pan": (-1, 1),
    "around": (-3600, 3600),
    "reach": (-1, 1),
    "spread": (0, 3),
    "center": (0, 1),
    "sub": (0, 1),
    "earshot": (0.05, 100),
    "doppler": (0, 10),
    "low_cut": (0, 1000),
    **dict.fromkeys(("bass", "middle", "treble"), (-24, 24)),
    "denoise": (0, 1),
    "compress": (0, 1),
    "duck": (0, 60),
    "fade_in": (0, 60),
    "fade_out": (0, 60),
}


ZONE_LIMITS: dict[str, tuple[float, float]] = {
    **{name: LIMITS[name] for name in COLOR_FIELDS if name in LIMITS},
    "x": (-2, 2),
    "y": (-2, 2),
    "width": (0.01, 4),
    "height": (0.01, 4),
    "rotation": (-3600, 3600),
    "soft": (0, 1),
    "hue": (0, 1),
    "hue_width": (0, 0.5),
    **dict.fromkeys(("vivid_low", "vivid_high", "luma_low", "luma_high", "key_soft"), (0, 1)),
    "amount": (0, 1),
    "erase": (0, 1),
    "blur": (0, 1),
}

NODE_EFFECTS = (*(name for name in EFFECTS if name != "shake"), "motion_angle")
NODE_LIMITS = ZONE_LIMITS | {
    name: LIMITS[name]
    for name in (*NODE_EFFECTS, "scale", *(n for n in CUTOUT_FIELDS if n != "screen"))
}
PART_LIMITS: dict[str, tuple[float, float]] = {  # réglages d'un effet sonore
    "mix": (0, 1),
    "gain": (-36, 24),
    "size": (0.1, 12),
    "time": (0, 2),
    "feedback": (0, 0.95),
    "damp": (0, 1),
    "width": (0, 2),
    "angle": (-3600, 3600),
    "distance": (0, 1),
    "cutoff": (20, 20000),
    "resonance": (0, 1),
    "drive": (0, 1),
    "bits": (1, 16),
    "semitones": (-24, 24),
    "formant": (-12, 12),
    "rate": (0.01, 40),
    "depth": (0, 1),
    "threshold": (-60, 0),
    "ratio": (1, 30),
    "attack": (0, 0.5),
    "release": (0.01, 2),
    "punch": (-24, 24),
    "sustain": (-24, 24),
}
# Les autres changent toute la résonance ou le rythme : ils restent fixes.
SOUND_ANIMATED = (
    "mix", "gain", "width", "angle", "distance", "cutoff", "resonance", "drive", "bits",
    "semitones", "depth",
)  # fmt: skip
PIN_LIMITS: dict[str, tuple[float, float]] = {
    "home_x": (-1, 2),
    "home_y": (-1, 2),
    "turn": (-3600, 3600),
    "stretch": (0.05, 5),
    "x": (-4, 4),
    "y": (-4, 4),
}
PIN_ANIMATED = ("turn", "stretch", "x", "y")
WIRING = ("id", "parent", "kind", "inputs", "left", "top")  # ne se règlent pas : voir `core.graph`

# Champs qui n'ont pas de sens à un instant donné, donc pas d'images clés.
_FIXED = (
    "flip_h",
    "flip_v",
    "fade_in",
    "fade_out",
    "earshot",
    "doppler",
    *TREATMENT_FIELDS,
    "duck",
)
ANIMATED = tuple(name for name in LIMITS if name not in _FIXED)
ZONE_ANIMATED = tuple(ZONE_LIMITS)
NODE_ANIMATED = tuple(NODE_LIMITS)


def limits(name: str) -> tuple[float, float]:
    """Valeurs permises d'un réglage, qui peut être celui d'une zone."""
    number, field = part_of(name)
    known = NODE_LIMITS if number < 0 else ZONE_LIMITS if number else LIMITS
    if number > SOUND_PART:
        known = PIN_LIMITS if number > PIN_PART else PART_LIMITS
    found = known.get(field)
    if found is None:
        raise ProjectError(f"Réglage inconnu : {name}")
    return found


def limits_of_pin(name: str) -> tuple[float, float]:
    return PIN_LIMITS[name]


def is_animated(name: str) -> bool:
    """Vrai si ce réglage, qui peut être celui d'une zone, accepte des images clés."""
    number, field = part_of(name)
    if number > SOUND_PART:
        return field in (PIN_ANIMATED if number > PIN_PART else SOUND_ANIMATED)
    return field in (NODE_ANIMATED if number < 0 else ZONE_ANIMATED if number else ANIMATED)


# Courbe entre deux images clés : les deux poignées d'une courbe de Bézier, comme en CSS.
# Un tuple vide garde la valeur jusqu'à l'image clé suivante.
HOLD: tuple[float, ...] = ()
LINEAR = (0.0, 0.0, 1.0, 1.0)
EASES = {
    "Douce": (0.42, 0.0, 0.58, 1.0),
    "Linéaire": LINEAR,
    "Accélère": (0.42, 0.0, 1.0, 1.0),
    "Ralentit": (0.0, 0.0, 0.58, 1.0),
    "Élan": (0.34, 1.56, 0.64, 1.0),
    "Fixe": HOLD,
}
SMOOTH = EASES["Douce"]


@dataclass(frozen=True, slots=True)
class Key:
    """Image clé : la valeur d'un réglage à un instant, et la courbe vers la suivante."""

    at: int  # images depuis le début du clip ; peut en sortir après un rognage
    value: float
    ease: tuple[float, ...] = SMOOTH


@dataclass(frozen=True, slots=True)
class Animation:
    name: str
    keys: tuple[Key, ...]  # au moins une, triées

    def value_at(self, position) -> float:
        index = bisect_right(self.keys, position, key=attrgetter("at"))
        if not index:
            return self.keys[0].value
        before = self.keys[index - 1]
        if index == len(self.keys) or not before.ease:
            return before.value
        after = self.keys[index]
        part = ease_at(before.ease, float((position - before.at) / (after.at - before.at)))
        low, high = limits(self.name)
        return min(high, max(low, before.value + (after.value - before.value) * part))


def ease_at(ease: tuple[float, ...], x: float) -> float:
    """Avancement, de 0 à 1, d'une courbe de Bézier à l'instant `x`."""
    if ease == LINEAR:
        return x
    x1, y1, x2, y2 = ease
    low, high = 0.0, 1.0
    for _ in range(24):  # x avance toujours avec t, donc la dichotomie suffit
        t = (low + high) / 2
        if 3 * (1 - t) ** 2 * t * x1 + 3 * (1 - t) * t * t * x2 + t**3 < x:
            low = t
        else:
            high = t
    return 3 * (1 - t) ** 2 * t * y1 + 3 * (1 - t) * t * t * y2 + t**3


@dataclass(frozen=True, slots=True)
class Effect:
    """Une transition proposée. `params` : les réglages qui agissent, et leur valeur de départ."""

    label: str
    params: dict[str, Any]


_BLACK = "#000000"
# L'ordre est celui des menus, et des numéros dans le shader de `render/compositor.py`.
TRANSITIONS = {
    "dissolve": Effect("Fondu enchaîné", {}),
    "dip": Effect("Fondu par une couleur", {"color": _BLACK}),
    "glow": Effect("Fondu lumineux", {"amount": 0.5}),
    "luma": Effect("Fondu par la lumière", {"soft": 0.3, "reverse": False}),
    "wipe": Effect("Volet", {"angle": 180.0, "soft": 0.02}),
    "push": Effect("Poussée", {"angle": 180.0}),
    "slide": Effect("Recouvrement", {"angle": 180.0}),
    "reveal": Effect("Dévoilement", {"angle": 180.0}),
    "circle": Effect("Cercle", {"soft": 0.02, "reverse": False}),
    "clock": Effect("Horloge", {"soft": 0.02, "reverse": False}),
    "blinds": Effect("Stores", {"angle": 0.0, "amount": 0.3, "soft": 0.02}),
    "checker": Effect("Damier", {"amount": 0.3, "soft": 0.02}),
    "pixels": Effect("Pixels", {"amount": 0.5}),
    "grain": Effect("Dispersion", {"amount": 0.2, "soft": 0.1}),
    "zoom": Effect("Zoom", {"amount": 0.4, "reverse": False}),
    "spin": Effect("Rotation", {"amount": 0.3, "reverse": False}),
    "blur": Effect("Flou", {"amount": 0.7}),
    "whip": Effect("Filé", {"angle": 180.0, "amount": 0.5}),
    "glitch": Effect("Glitch", {"amount": 0.5}),
}
ALIGNS = ("center", "after", "before")
_OLD_TRANSITIONS = {  # projets enregistrés par la version 0.2.1
    "black": {"kind": "dip"},
    "white": {"kind": "dip", "color": "#ffffff"},
    "wipe-left": {"kind": "wipe", "angle": 180.0},
    "wipe-right": {"kind": "wipe", "angle": 0.0},
    "wipe-up": {"kind": "wipe", "angle": 90.0},
    "wipe-down": {"kind": "wipe", "angle": 270.0},
    "push-left": {"kind": "push", "angle": 180.0},
    "push-right": {"kind": "push", "angle": 0.0},
}


@dataclass(frozen=True, slots=True)
class Transition:
    """Passage du clip précédent à celui-ci."""

    kind: str
    length: int
    align: str = "center"  # à cheval sur la coupe, ou bien toute après ou toute avant
    ease: tuple[float, ...] = SMOOTH
    angle: float = 0.0  # direction du mouvement en degrés : 0 à droite, 90 en haut
    soft: float = 0.0
    amount: float = 0.0
    color: str = _BLACK
    reverse: bool = False


def transition_from(values: dict[str, Any]) -> Transition:
    values = dict(values)
    values |= _OLD_TRANSITIONS.get(values["kind"], {})
    if values["kind"] not in TRANSITIONS:
        raise ProjectError("Transition inconnue")
    values = TRANSITIONS[values["kind"]].params | values
    kinds = {f.name: f.type for f in fields(Transition)}
    if unknown := set(values) - set(kinds):
        raise ProjectError(f"Réglage inconnu : {sorted(unknown)[0]}")
    convert = {"str": str, "int": int, "float": float, "bool": bool}
    convert["tuple[float, ...]"] = lambda ease: tuple(map(float, ease))
    return Transition(**{k: convert[kinds[k]](v) for k, v in values.items()})


def _check_transition(transition: Transition) -> None:
    t = transition
    valid = (
        t.kind in TRANSITIONS
        and t.length >= 1
        and t.align in ALIGNS
        and len(t.ease) == 4
        and 0 <= t.ease[0] <= 1
        and 0 <= t.ease[2] <= 1
        and all(map(math.isfinite, t.ease))
        and 0 <= t.angle <= 360
        and 0 <= t.soft <= 1
        and 0 <= t.amount <= 1
        and re.fullmatch(r"#[0-9a-fA-F]{6}", t.color)
    )
    if not valid:
        raise ProjectError("Transition invalide")


@dataclass(frozen=True, slots=True)
class Title:
    text: str
    font: str = ""  # vide : la police de l'interface
    size: float = 90.0  # pixels, pour un cadre de 1080 pixels de haut
    bold: bool = True
    italic: bool = False
    weight: float = 0.0  # de 100 à 900. 0 : celle que dit `bold`
    upper: bool = False  # en capitales
    spacing: float = 0.0  # entre les lettres, en part de la taille
    leading: float = 1.0  # entre les lignes, 1 pour l'écart prévu par la police
    align: str = "center"
    color: str = "#ffffff"
    outline: float = 0.0
    outline_color: str = "#000000"
    shadow: float = 0.0
    box: float = 0.0  # opacité du fond
    box_color: str = "#000000"
    # En relief si l'épaisseur n'est pas nulle : elle est en part de la taille.
    depth: float = 0.0
    bevel: float = 0.25
    metal: float = 0.0
    side_color: str = ""  # vide : celle du texte


TITLE_LIMITS = {"size": (4, 1000), "outline": (0, 60), "shadow": (0, 1), "box": (0, 1),
                "weight": (0, 1000), "spacing": (-0.2, 2), "leading": (0.4, 4),
                "depth": (0, 5), "bevel": (0, 1), "metal": (0, 1)}  # fmt: skip
SPEEDS = Fraction(1, 20), Fraction(20)
MOST_LIGHTS = 8  # à la fois
MOST_KNOBS = 16
KNOB_TEXTS = ("title.text", "title.color", "light_color")  # réglages d'effet qui sont des textes
PACES = 0.25, 4.0
AMOUNTS = 3.0
RIGS = {"camera": "Caméra", "light": "Lumière", "slot": "Emplacement vidéo"}


@dataclass(frozen=True, slots=True)
class Strip:
    """Tranche de la console : ce que devient le son d'une piste, ou de tout le montage."""

    volume: float = 0.0  # décibels
    pan: float = 0.0
    around: float = 0.0  # comme pour un clip : voir `Look`
    reach: float = 1.0
    spread: float = 1.0
    center: float = 1.0
    sub: float = 0.0
    sounds: tuple[Sound, ...] = ()

    def find_part(self, number: int) -> Sound | None:
        return next((s for s in self.sounds if s.id == number - SOUND_PART), None)


@dataclass(frozen=True, slots=True)
class Track:
    id: int
    kind: str  # VIDEO ou AUDIO
    enabled: bool = True
    name: str = ""
    solo: bool = False  # si une piste l'a, on n'entend que celles qui l'ont
    strip: Strip = Strip()


@dataclass(frozen=True, slots=True)
class Clip:
    id: int
    media_id: int
    track_id: int
    start: int
    length: int
    source_in: Fraction = Fraction(0)
    link: int = 0  # même numéro : image et son d'un même plan, montés ensemble
    anchor: int = 0  # clip que celui-ci suit quand il se déplace
    look: Look = field(default_factory=Look)
    # Vitesse au début et à la fin : différentes, elle varie régulièrement entre les deux.
    speed: Fraction = Fraction(1)
    speed_end: Fraction = Fraction(1)
    keep_pitch: bool = True
    animations: tuple[Animation, ...] = ()
    transition: Transition | None = None
    title: Title | None = None  # un titre n'a pas de média : `media_id` vaut 0
    rig: str = ""  # ni média ni titre : caméra, lumière ou emplacement vidéo, voir `RIGS`
    fill: int = 0  # pour une scène : média montré dans ses emplacements vidéo
    ramp: Ramp = ()  # vitesse à plusieurs points, qui remplace alors les deux autres
    carrier: int = 0  # pour un son posé dans l'espace : clip dont il suit la place, ou rien

    @property
    def made(self) -> bool:
        """Vrai s'il ne vient pas d'un média."""
        return self.title is not None or bool(self.rig)

    @property
    def end(self) -> int:
        return self.start + self.length

    def moved(self, start: int) -> Clip:
        """Comme `replace(clip, start=start)`, en trois fois moins de temps : un seul geste peut
        déplacer des milliers de clips."""
        clip_id, media_id, track_id, _start, *rest = _VALUES(self)
        return Clip(clip_id, media_id, track_id, start, *rest)

    @property
    def paced(self) -> bool:
        """Vrai s'il n'est pas joué à sa vitesse normale du début à la fin."""
        return bool(self.ramp) or self.speed != 1 or self.speed_end != 1

    @property
    def steady(self) -> bool:
        """Vrai si sa vitesse ne change pas en route."""
        return not self.ramp and self.speed == self.speed_end

    def speed_at(self, frame) -> Fraction:
        if self.ramp:
            return pace.speed_at(self.ramp, Fraction(frame - self.start))
        return self.speed + (self.speed_end - self.speed) * Fraction(frame - self.start) / (
            self.length
        )

    def source_time(self, frame, fps: Fraction) -> Fraction:
        if self.ramp:
            return self.source_in + pace.travelled(self.ramp, frame - self.start) / fps
        # Moyenne de la vitesse entre le début et `frame`, multipliée par le temps écoulé.
        average = (self.speed + self.speed_at(frame)) / 2
        return self.source_in + average * Fraction(frame - self.start) / fps

    def seen_time(self, frame, fps: Fraction) -> Fraction:
        """Comme `source_time`, mais une transition peut demander un peu avant ou après."""
        inside = min(self.end, max(self.start, frame))
        speed = self.speed if frame < self.start else self.speed_end
        return max(
            Fraction(0), self.source_time(inside, fps) + speed * Fraction(frame - inside) / fps
        )

    def animation(self, name: str) -> Animation | None:
        return next((a for a in self.animations if a.name == name), None)

    def look_at(self, frame) -> Look:
        """Réglages à un instant de la timeline, images clés comprises."""
        if not self.animations:
            return self.look
        position = frame - self.start
        return self.look.changed({a.name: a.value_at(position) for a in self.animations})

    def fade(self, frame, fps: Fraction) -> float:
        """Niveau du fondu, de 0 à 1, à un instant de la timeline."""
        frame = min(self.end, max(self.start, frame))
        after, before = float((frame - self.start) / fps), float((self.end - frame) / fps)
        level = 1.0
        if self.look.fade_in:
            level = min(level, after / self.look.fade_in)
        if self.look.fade_out:
            level = min(level, before / self.look.fade_out)
        return max(0.0, level)


_VALUES = attrgetter(*(f.name for f in fields(Clip)))


@dataclass(frozen=True, slots=True)
class Sequence:
    """Contenu d'un montage qui n'est pas celui qu'on a ouvert."""

    id: int  # média qui le représente, 0 pour le montage principal
    tracks: tuple[Track, ...]
    clips: tuple[Clip, ...]
    master: Strip = Strip()


@dataclass(frozen=True, slots=True)
class Mix:
    """Une transition en cours sur une piste."""

    before: Clip
    after: Clip
    transition: Transition
    start: Fraction
    end: Fraction

    def progress(self, frame) -> float:
        part = min(1.0, max(0.0, float((frame - self.start) / (self.end - self.start))))
        return min(1.0, max(0.0, ease_at(self.transition.ease, part)))


@dataclass(frozen=True, slots=True)
class Marker:
    """Repère posé sur la timeline d'une séquence."""

    sequence: int
    at: int
    name: str = ""


@dataclass(frozen=True, slots=True)
class Project:
    fps: Fraction = Fraction(30)
    width: int = 1920
    height: int = 1080
    media: tuple[Media, ...] = ()
    # Pistes vidéo de bas en haut, puis pistes son. La première piste vidéo est la principale.
    tracks: tuple[Track, ...] = (Track(1, VIDEO), Track(2, AUDIO))
    clips: tuple[Clip, ...] = ()  # triés par début, sans chevauchement sur une même piste
    next_id: int = 3
    # `tracks` et `clips` sont ceux de la séquence ouverte ; les autres attendent ici.
    current: int = 0
    others: tuple[Sequence, ...] = ()
    markers: tuple[Marker, ...] = ()  # triés, un seul par image dans une séquence
    master: Strip = Strip()  # sortie de la séquence ouverte
    speakers: int = 2  # voies du son : voir `SPEAKERS`
    # Calculs déjà faits. Un projet ne change jamais, ils restent donc justes.
    _known: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    @property
    def shown_markers(self) -> list[Marker]:
        """Repères de la séquence ouverte."""
        return [m for m in self.markers if m.sequence == self.current]

    @property
    def sequences(self) -> tuple[Sequence, ...]:
        return Sequence(self.current, self.tracks, self.clips, self.master), *self.others

    @property
    def luts(self) -> set[str]:
        """Fichiers .cube utilisés."""
        looks = (c.look for s in self.sequences for c in s.clips)
        grades = (grade for look in looks for grade in (look, *look.zones, *look.nodes))
        return {grade.lut for grade in grades if grade.lut}

    @property
    def masks(self) -> set[str]:
        """Fichiers des sujets détourés."""
        return {c.look.subject for s in self.sequences for c in s.clips if c.look.subject}

    @property
    def fillings(self) -> set[str]:
        """Fichiers des images intermédiaires des ralentis."""
        return {c.look.between for s in self.sequences for c in s.clips if c.look.between}

    @property
    def places(self) -> set[str]:
        """Sons dont un effet prend la résonance."""
        racks = [c.look.sounds for s in self.sequences for c in s.clips if c.look.sounds]
        for sequence in self.sequences:
            racks += [sequence.master.sounds, *(t.strip.sounds for t in sequence.tracks)]
        return {sound.file for sounds in racks for sound in sounds if sound.file}

    def ringing(self, track_id: int) -> list[Clip]:
        """Clips d'une piste qui ont des effets sonores : ils peuvent durer après leur fin."""
        if "ringing" not in self._known:
            found = defaultdict(list)
            for clip in self.clips:
                if clip.look.sounds:
                    found[clip.track_id].append(clip)
            self._known["ringing"] = found
        return self._known["ringing"].get(track_id, [])

    def opened(self, sequence_id: int) -> Project:
        """Le même projet, vu depuis une autre séquence."""
        if sequence_id == self.current:
            return self
        if ("opened", sequence_id) not in self._known:
            wanted = _find(self.others, sequence_id, "Séquence")
            others = [s for s in self.sequences if s.id != sequence_id]
            self._known["opened", sequence_id] = replace(
                self,
                tracks=wanted.tracks,
                clips=wanted.clips,
                master=wanted.master,
                current=wanted.id,
                others=tuple(sorted(others, key=lambda s: s.id)),
            )
        return self._known["opened", sequence_id]

    def inside(self, clip: Clip) -> Project:
        """La séquence que montre un clip. Les emplacements vidéo d'une scène y sont remplis, et sa
        dernière image tient jusqu'au bout du clip."""
        media = self.get_media(clip.media_id)
        inner = self.opened(media.id)
        if not media.is_scene:
            return inner
        length = inner.duration
        last = math.ceil(max(clip.source_time(clip.end, self.fps), 0) * self.fps)
        key = "inside", media.id, clip.fill, max(last, length)
        if key not in self._known:
            more = max(0, last - length)
            clips = [replace(c, length=c.length + more) if c.end == length else c
                     for c in inner.clips]  # fmt: skip
            tracks = inner.tracks
            if clip.fill:
                clips = [
                    replace(c, media_id=clip.fill, rig="", source_in=Fraction(c.start) / self.fps)
                    if c.rig == "slot"
                    else c
                    for c in clips
                ]
                if self.get_media(clip.fill).has_audio and length + more:
                    # Des numéros qu'aucun autre ne peut avoir.
                    tracks = (*tracks, Track(-1, AUDIO))
                    clips.append(Clip(-2, clip.fill, -1, 0, length + more))
            self._known[key] = replace(inner, tracks=tracks, clips=_sorted(clips))
        return self._known[key]

    @property
    def in_stereo(self) -> Project:
        """Le même projet, avec un son à deux voies."""
        if self.speakers == 2:
            return self
        if "stereo" not in self._known:
            self._known["stereo"] = replace(self, speakers=2)
        return self._known["stereo"]

    def source(self, clip: Clip) -> Media:
        """Média d'un clip. Un titre, une caméra ou une lumière se comporte comme une photo."""
        if not clip.made:
            return self.get_media(clip.media_id)
        name = RIGS[clip.rig] if clip.rig else " ".join(clip.title.text.split()) or "Titre"
        return Media(0, "", name, Fraction(IMAGE_SECONDS), True, False, is_image=True)

    def rigs_at(self, frame) -> tuple[Clip | None, list[Clip]]:
        """La caméra en service, celle du dessus s'il y en a plusieurs, et les lumières."""
        off = {t.id for t in self.tracks if not t.enabled}
        rigs = [c for c in self.clips_at(frame) if c.rig and c.track_id not in off]
        order = [t.id for t in self.tracks]
        cameras = [c for c in rigs if c.rig == "camera"]
        camera = max(cameras, key=lambda c: order.index(c.track_id), default=None)
        return camera, [c for c in rigs if c.rig == "light"][:MOST_LIGHTS]

    def sources_at(self, frame) -> list[Clip]:
        """Les sons posés dans l'espace à cet instant."""
        tracks = {t.id for t in self.tracks_of(AUDIO)}
        return [c for c in self.clips_at(frame) if c.look.placed and c.track_id in tracks]

    def bearers(self, clip: Clip) -> list[Clip]:
        """Ce que suit un son posé : le clip auquel il est attaché, et les morceaux qu'une coupe
        en a faits, dans l'ordre."""
        held = self.find_clip(clip.carrier) if clip.carrier else None
        if held is None:
            return []
        line, found = self.on_track(held.track_id), [held]
        content = attrgetter("media_id", "rig", "title")
        place = line.index(held)
        for rest, first in ((line[place + 1 :], False), (line[:place][::-1], True)):
            for clip in rest:
                near = found[0 if first else -1]
                touching = clip.end == near.start if first else near.end == clip.start
                if not touching or content(clip) != content(held):
                    break
                found.insert(0 if first else len(found), clip)
        return found

    def place_of(self, clip: Clip, frame) -> tuple[float, float, float]:
        """Place d'un son posé dans l'espace. Attaché, la sienne se compte à partir de l'objet, qui
        reste où il était quand il n'est plus là."""
        look = clip.look_at(frame)
        spot = look.x, look.y, look.z
        if not (bearers := self.bearers(clip)):
            return spot
        on = next((c for c in reversed(bearers) if c.start <= frame), bearers[0])
        look = on.look_at(min(on.end - 1, max(on.start, frame)))
        return spot[0] + look.x, spot[1] + look.y, spot[2] + look.z

    def mix_into(self, clip: Clip) -> Mix | None:
        """Transition qui mène à `clip`, raccourcie si les plans sont trop courts."""
        before = self.neighbours(clip)[0] if clip.transition else None
        if before is None or before.end != clip.start:
            return None
        # Jamais plus de la moitié d'un plan : sa transition suivante garde ainsi sa place.
        wanted = clip.transition
        length, start, end = Fraction(wanted.length), Fraction(clip.start), Fraction(clip.start)
        if wanted.align == "center":
            half = min(length, before.length, clip.length) / 2
            start, end = start - half, end + half
        elif wanted.align == "after":
            end += min(length, Fraction(clip.length, 2))
        else:
            start -= min(length, Fraction(before.length, 2))
        return Mix(before, clip, wanted, start, end)

    def mix_at(self, track_id: int, frame) -> Mix | None:
        if "mixes" not in self._known:
            mixes = defaultdict(list)
            for clip in self.clips:
                if mix := self.mix_into(clip):
                    mixes[clip.track_id].append(mix)
            self._known["mixes"] = mixes
        # Dans l'ordre et sans chevauchement, comme les clips d'une piste.
        line = self._known["mixes"].get(track_id, ())
        place = bisect_right(line, frame, key=attrgetter("start"))
        return line[place - 1] if place and frame < line[place - 1].end else None

    @property
    def duration(self) -> int:
        return max((c.end for c in self.clips), default=0)

    @property
    def main_track(self) -> Track:
        return next(t for t in self.tracks if t.kind == VIDEO)

    def tracks_of(self, kind: str) -> list[Track]:
        return [t for t in self.tracks if t.kind == kind]

    @property
    def playing(self) -> frozenset[int]:
        """Pistes que l'on voit ou que l'on entend. Un solo fait taire les autres pistes son."""
        if "playing" not in self._known:
            on = [t for t in self.tracks if t.enabled]
            sounds = [t for t in on if t.kind == AUDIO]
            sounds = [t for t in sounds if t.solo] or sounds
            self._known["playing"] = frozenset(
                t.id for t in (*(t for t in on if t.kind == VIDEO), *sounds)
            )
        return self._known["playing"]

    def get_media(self, media_id: int) -> Media:
        return _find(self.media, media_id, "Média")

    def _by(self, name: str) -> dict[int, list[Clip]]:
        """Clips rangés selon un de leurs champs."""
        if name not in self._known:
            groups, key = defaultdict(list), attrgetter(name)
            for clip in self.clips:
                groups[key(clip)].append(clip)
            self._known[name] = dict(groups)
        return self._known[name]

    def find_clip(self, clip_id: int) -> Clip | None:
        return next(iter(self._by("id").get(clip_id, ())), None)

    def get_clip(self, clip_id: int) -> Clip:
        return _find(self._by("id").get(clip_id, ()), clip_id, "Clip")

    def get_track(self, track_id: int) -> Track:
        return _find(self.tracks, track_id, "Piste")

    def on_track(self, track_id: int) -> list[Clip]:
        return list(self._by("track_id").get(track_id, ()))

    def neighbours(self, clip: Clip) -> tuple[Clip | None, Clip | None]:
        """Clips qui précèdent et suivent celui-ci sur sa piste."""
        line = self._by("track_id")[clip.track_id]
        place = bisect_left(line, clip.start, key=attrgetter("start"))
        after = line[place + 1] if place + 1 < len(line) else None
        return line[place - 1] if place else None, after

    def clip_at(self, frame, track_id: int | None = None) -> Clip | None:
        line = self._by("track_id").get(self.main_track.id if track_id is None else track_id, ())
        place = bisect_right(line, frame, key=attrgetter("start"))
        return line[place - 1] if place and frame < line[place - 1].end else None

    def clips_at(self, frame) -> list[Clip]:
        found = (self.clip_at(frame, track.id) for track in self.tracks)
        return sorted((c for c in found if c), key=_ORDER)

    def starting(self, after, until) -> tuple[Clip, ...]:
        """Clips qui commencent après `after`, et au plus tard à `until`."""
        first, last = (bisect_right(self.clips, f, key=attrgetter("start")) for f in (after, until))
        return self.clips[first:last]

    def partners(self, clip: Clip) -> list[Clip]:
        return [c for c in self._by("link").get(clip.link, ()) if clip.link and c.id != clip.id]

    def with_partners(self, ids) -> set[int]:
        links = {c.link for c in self.clips if c.id in ids and c.link}
        return set(ids) | {c.id for c in self.clips if c.link in links}

    def with_clips(self, clips) -> Project:
        return replace(self, clips=_sorted(clips))

    def max_length(self, media: Media, source_in: Fraction = Fraction(0)) -> int | None:
        """Images disponibles à partir de `source_in`, à vitesse normale.

        None : sans limite. C'est le cas des photos, et des séquences, qui finissent dans le noir.
        """
        if media.is_image or media.is_sequence:
            return None
        return max(0, int((media.duration - source_in) * self.fps))


_ORDER = attrgetter("start", "id")


def _sorted(clips) -> tuple[Clip, ...]:
    return tuple(sorted(clips, key=_ORDER))


def _find(items, wanted: int, label: str):
    for item in items:
        if item.id == wanted:
            return item
    raise ProjectError(f"{label} introuvable : {wanted}")


def check_look(look: Look) -> Look:
    _check_grade(look, LIMITS)
    if look.crop_left + look.crop_right > 0.99 or look.crop_top + look.crop_bottom > 0.99:
        raise ProjectError("Le recadrage ne laisse rien à l'image")
    if look.screen != "":
        _check_screen(look.screen)
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", look.light_color):
        raise ProjectError("Une couleur s'écrit #rrggbb")
    if not isinstance(look.subject, str):
        raise ProjectError("Un sujet détouré se désigne par le fichier de son masque")
    if not isinstance(look.between, str):
        raise ProjectError("Des images intermédiaires se désignent par leur fichier")
    if look.zones:
        numbers = [zone.id for zone in look.zones]
        if len(numbers) > MOST_ZONES:
            raise ProjectError(f"Un clip a au plus {MOST_ZONES} zones")
        if len(set(numbers)) != len(numbers) or min(numbers) < 1:
            raise ProjectError("Zones incohérentes")
        for zone in look.zones:
            if zone.shape not in SHAPES:
                raise ProjectError(f"Forme inconnue : {zone.shape}")
            _check_grade(zone, ZONE_LIMITS)
    if look.nodes:
        _check_nodes(look.nodes)
    if look.sounds:
        _check_sounds(look.sounds)
    if look.pins or look.pieces:
        _check_puppet(look)
    return look


def _check_puppet(look: Look) -> None:
    known = {pin.id: pin for pin in look.pins}
    if len(look.pins) > MOST_PINS or len(look.pieces) > MOST_PIECES:
        raise ProjectError(f"Au plus {MOST_PINS} points et {MOST_PIECES} morceaux détachés")
    if len(known) != len(look.pins) or not all(1 <= i < 10**6 for i in known):
        raise ProjectError("Points incohérents")
    for pin in look.pins:
        _check_values(pin, PIN_LIMITS)
        above, seen = pin.parent, {pin.id}
        while above:
            if above in seen or above not in known:
                raise ProjectError("Points mal reliés")
            seen.add(above)
            above = known[above].parent
    for piece in look.pieces:
        if not 3 <= len(piece) <= 400:
            raise ProjectError("Le contour d'un morceau compte de 3 à 400 points")
        if not all(math.isfinite(v) and -1 <= v <= 2 for spot in piece for v in spot):
            raise ProjectError("Contour hors de l'image")


def _check_sounds(sounds: tuple[Sound, ...]) -> None:
    numbers = [sound.id for sound in sounds]
    if len(numbers) > MOST_SOUNDS:
        raise ProjectError(f"Au plus {MOST_SOUNDS} effets sonores à la suite")
    if len(set(numbers)) != len(numbers) or not 1 <= min(numbers) <= max(numbers) < SOUND_PART:
        raise ProjectError("Effets sonores incohérents")
    for sound in sounds:
        kind = SOUNDS.get(sound.kind)
        if kind is None:
            raise ProjectError(f"Effet sonore inconnu : {sound.kind}")
        if sound.mode and sound.mode not in kind.modes:
            raise ProjectError(f"Variante inconnue : {sound.mode}")
        _check_values(sound, PART_LIMITS)
        _check_curve(sound, "curve")


def _check_strip(strip: Strip) -> None:
    _check_values(strip, STRIP_LIMITS)
    if strip.sounds:
        _check_sounds(strip.sounds)


def _check_nodes(nodes: tuple[Node, ...]) -> None:
    numbers = {node.id for node in nodes}
    if len(nodes) > MOST_NODES:
        raise ProjectError(f"Un clip a au plus {MOST_NODES} nœuds")
    kinds = [node.kind for node in nodes]
    if unknown := set(kinds) - set(NODES):
        raise ProjectError(f"Nœud inconnu : {sorted(unknown)[0]}")
    ends = {node.kind: node.id for node in nodes if node.kind in FIXED}
    if len(numbers) != len(nodes) or min(numbers) < 1 or ends != {"input": 1, "output": 2}:
        raise ProjectError("Nœuds incohérents")
    if any(kinds.count(kind) > 1 for kind in FIXED):
        raise ProjectError("Nœuds incohérents")
    for node in nodes:
        if len(node.inputs) != len(NODES[node.kind].slots) or set(node.inputs) - numbers - {0}:
            raise ProjectError("Lien entre nœuds incohérent")
        if 2 in node.inputs:
            raise ProjectError("Rien ne se branche après le résultat")
        if node.shape not in SHAPES or node.mode not in MODES:
            raise ProjectError("Réglage de nœud inconnu")
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", node.fill):
            raise ProjectError("Une couleur s'écrit #rrggbb")
        if node.screen != "":
            _check_screen(node.screen)
        if not all(math.isfinite(v) and abs(v) < 1e6 for v in (node.left, node.top)):
            raise ProjectError("Place de nœud hors limites")
        _check_grade(node, NODE_LIMITS)
    for node in nodes:
        evaluation(nodes, node.id)


def evaluation(nodes: tuple[Node, ...], last: int) -> list[Node]:
    """Les nœuds qui servent à calculer `last`, chacun après ceux dont il dépend."""
    known, done, found = {node.id: node for node in nodes}, set(), []

    def visit(number: int, above: tuple[int, ...]) -> None:
        if number in above:
            raise ProjectError("Ces liens tourneraient en rond")
        if number in done:
            return
        for source in filter(None, known[number].inputs):
            visit(source, (*above, number))
        done.add(number)
        found.append(known[number])

    visit(last, ())
    return found


def _check_screen(color: str) -> None:
    if not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
        raise ProjectError("La couleur d'un fond s'écrit #rrggbb")
    seen = [int(color[i : i + 2], 16) for i in (1, 3, 5)]
    if max(seen) - min(seen) < 40:
        raise ProjectError("Ce fond n'est pas assez coloré pour être retiré")


def _check_grade(grade: Grade, bounds: dict[str, tuple[float, float]]) -> None:
    _check_values(grade, bounds)
    for name in (*CURVES, *HUE_CURVES):
        _check_curve(grade, name)


def _check_values(grade: Grade | Sound | Strip, bounds: dict[str, tuple[float, float]]) -> None:
    for name, (low, high) in bounds.items():
        value = getattr(grade, name)
        if not isinstance(value, int | float) or not math.isfinite(value):
            raise ProjectError(f"Réglage invalide : {name}")
        if not low <= value <= high:
            raise ProjectError(f"Réglage hors limites : {name}")


def _check_curve(grade: Grade | Sound, name: str) -> None:
    points = getattr(grade, name)
    places = [x for x, _ in points]
    inside = all(0 <= v <= 1 for point in points for v in point)  # faux aussi pour NaN
    if not inside or places != sorted(set(places)) or len(points) > MOST_POINTS:
        raise ProjectError(f"Courbe invalide : {name}")


def check(project: Project, known: Project | None = None) -> Project:
    """Vérifie les invariants. Appelé après chaque commande et à chaque ouverture de fichier.

    `known` est un projet déjà vérifié : le contenu des clips qu'on y retrouve ne l'est pas deux
    fois. Un geste reste ainsi fluide dans un montage de milliers de clips.
    """
    if not 1 <= project.fps <= 1000:
        raise ProjectError("Cadence hors limites")
    for size in (project.width, project.height):
        if not 1 <= size <= MAX_SIZE:
            raise ProjectError("Taille d'image hors limites")
    if project.speakers not in SPEAKERS:
        raise ProjectError("Le son est en stéréo, en 5.1 ou en 7.1 : 2, 6 ou 8 voies")
    sequences = project.sequences
    inside = [x.id for s in sequences for x in (*s.tracks, *s.clips)]
    ids = [*(m.id for m in project.media), *inside]
    if len(set(ids)) != len(ids) or any(not 0 < i < project.next_id for i in ids):
        raise ProjectError("Identifiants incohérents")
    for m in project.media:
        if m.duration <= 0 or not (m.has_video or m.has_audio) or (m.is_image and m.has_audio):
            raise ProjectError(f"Média invalide : {m.name}")
        if m.effect and m.effect.source:
            _check_recipe(m)
    nested = {m.id for m in project.media if m.is_sequence}
    if sorted(s.id for s in sequences) != sorted({0, *nested}):
        raise ProjectError("Séquences incohérentes")
    valid = {}
    if known and known.fps == project.fps and known.media == project.media:
        valid = {c.id: c for s in known.sequences for c in s.clips}
    for sequence in sequences:
        _check_sequence(project, sequence, valid)
    _check_nesting(sequences, nested)
    places = [(m.sequence, m.at) for m in project.markers]
    if places != sorted(set(places)) or not all(s in {0, *nested} and at >= 0 for s, at in places):
        raise ProjectError("Repères incohérents")
    return project


def _check_recipe(media: Media) -> None:
    recipe = media.effect
    first, last = recipe.hold
    if not media.is_scene or not 0 <= first <= last or not PACES[0] <= recipe.pace <= PACES[1]:
        raise ProjectError(f"Effet invalide : {media.name}")
    if len(recipe.knobs) > MOST_KNOBS:
        raise ProjectError(f"Un effet montre au plus {MOST_KNOBS} réglages")
    for knob in recipe.knobs:
        known = knob.name in KNOB_TEXTS or (part_of(knob.name)[0] == 0 and knob.name in LIMITS)
        if not known or not 0 < len(knob.label) <= 60 or not all(map(math.isfinite, knob.base)):
            raise ProjectError(f"Réglage d'effet invalide : {knob.label}")
        if not 0 <= knob.amount <= AMOUNTS:
            raise ProjectError(f"Réglage hors limites : {knob.label}")


# Ce qu'un clip montre, où qu'il soit posé.
_CONTENT = attrgetter(
    "media_id",
    "length",
    "source_in",
    "speed",
    "speed_end",
    "ramp",
    "look",
    "animations",
    "transition",
    "title",
    "rig",
    "fill",
)


def _check_sequence(project: Project, sequence: Sequence, valid: dict[int, Clip]) -> None:
    kinds = [t.kind for t in sequence.tracks]
    if not {VIDEO, AUDIO} == set(kinds) or kinds != sorted(kinds, key=(VIDEO, AUDIO).index):
        raise ProjectError("Pistes incohérentes")
    for strip in (sequence.master, *(t.strip for t in sequence.tracks)):
        if strip is not _STRIP:
            _check_strip(strip)
    media = {m.id: m for m in project.media}
    tracks = {t.id: t.kind for t in sequence.tracks}
    clip_ids = {c.id for c in sequence.clips}
    ends = dict.fromkeys(tracks, 0)
    for clip in sequence.clips:
        source, kind = media.get(clip.media_id), tracks.get(clip.track_id)
        if kind is None or (clip.media_id != 0 if clip.made else source is None):
            raise ProjectError("Un clip pointe vers un élément absent du projet")
        shown = clip.made or source.has_video
        if not (shown if kind == VIDEO else source and source.has_audio):
            raise ProjectError("Un clip est sur une piste qui ne lui convient pas")
        if clip.start < ends[clip.track_id]:
            raise ProjectError("Deux clips se chevauchent")
        ends[clip.track_id] = clip.end
        if clip.anchor and (clip.anchor not in clip_ids or clip.anchor == clip.id):
            raise ProjectError("Ancrage incohérent")
        before = valid.get(clip.id)
        if before is None or not all(map(is_, _CONTENT(before), _CONTENT(clip))):
            _check_clip(project, clip)


def _check_clip(project: Project, clip: Clip) -> None:
    if clip.rig and (clip.rig not in RIGS or clip.title):
        raise ProjectError(f"Clip inconnu : {clip.rig}")
    if clip.length < 1 or clip.source_in < 0:
        raise ProjectError("Un clip dépasse la durée de son média")
    if not all(SPEEDS[0] <= s <= SPEEDS[1] for s in (clip.speed, clip.speed_end)):
        raise ProjectError("La vitesse va de 5 % à 2000 %")
    if clip.ramp:
        _check_ramp(clip.ramp)
    source = project.source(clip)
    if clip.fill:
        if not source.is_scene or not project.get_media(clip.fill).has_video:
            raise ProjectError("Seule une scène reçoit un clip dans son emplacement vidéo")
    # Un média plus court qu'une image reste utilisable pendant une image.
    if project.max_length(source) is not None and clip.length > 1:
        if clip.source_time(clip.end, project.fps) > source.duration:
            raise ProjectError("Un clip dépasse la durée de son média")
    check_look(clip.look)
    _check_animations(clip)
    if clip.transition:
        _check_transition(clip.transition)
    if clip.title:
        _check_title(clip.title)


def _check_ramp(ramp: Ramp) -> None:
    places = [p.at for p in ramp]
    if not 2 <= len(ramp) <= pace.MOST_PACES + 2 or places != sorted(set(places)):
        raise ProjectError("Courbe de vitesse invalide")
    if not all(SPEEDS[0] <= p.speed <= SPEEDS[1] for p in ramp):
        raise ProjectError("La vitesse va de 5 % à 2000 %")


def _check_nesting(sequences: tuple[Sequence, ...], nested: set[int]) -> None:
    contents = {
        s.id: {i for c in s.clips for i in (c.media_id, c.fill)} & nested for s in sequences
    }

    def visit(sequence_id: int, parents: tuple[int, ...]) -> None:
        if sequence_id in parents:
            raise ProjectError("Une séquence ne peut pas se contenir elle-même")
        for child in contents[sequence_id]:
            visit(child, (*parents, sequence_id))

    for sequence_id in contents:
        visit(sequence_id, ())


def _check_animations(clip: Clip) -> None:
    names = [a.name for a in clip.animations]
    parts = clip.look.parts | {0}
    known = all(is_animated(name) and part_of(name)[0] in parts for name in names)
    if len(set(names)) != len(names) or not known:
        raise ProjectError("Animation invalide")
    for animation in clip.animations:
        places = [k.at for k in animation.keys]
        if not places or places != sorted(set(places)):
            raise ProjectError("Images clés incohérentes")
        low, high = limits(animation.name)
        for key in animation.keys:
            if not math.isfinite(key.value) or not low <= key.value <= high:
                raise ProjectError(f"Réglage hors limites : {animation.name}")
            if key.ease:
                valid = len(key.ease) == 4 and all(-3 <= v <= 4 for v in key.ease)
                if not valid or not (0 <= key.ease[0] <= 1 and 0 <= key.ease[2] <= 1):
                    raise ProjectError("Courbe invalide")


def _check_title(title: Title) -> None:
    if len(title.text) > 5000 or title.align not in ("left", "center", "right"):
        raise ProjectError("Titre invalide")
    for name, (low, high) in TITLE_LIMITS.items():
        if not low <= getattr(title, name) <= high:
            raise ProjectError(f"Réglage hors limites : {name}")
    colors = title.color, title.outline_color, title.box_color, title.side_color or "#000000"
    for color in colors:
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            raise ProjectError("Couleur invalide")


def to_dict(project: Project) -> dict[str, Any]:
    return {
        "version": FORMAT_VERSION,
        "fps": str(project.fps),
        "width": project.width,
        "height": project.height,
        "speakers": project.speakers,
        "next_id": project.next_id,
        "media": [
            {
                "id": m.id,
                "path": m.path,
                "name": m.name,
                "duration": str(m.duration),
                "has_video": m.has_video,
                "has_audio": m.has_audio,
                "width": m.width,
                "height": m.height,
                "fps": str(m.fps) if m.fps else None,
                "is_image": m.is_image,
                "is_sequence": m.is_sequence,
                "is_scene": m.is_scene,
                "effect": recipe_to_dict(m.effect) if m.effect else None,
            }
            for m in project.media
        ],
        "current": project.current,
        "markers": [[m.sequence, m.at, m.name] for m in project.markers],
        "sequences": [
            {
                "id": s.id,
                "tracks": [
                    {"id": t.id, "kind": t.kind, "enabled": t.enabled, "name": t.name,
                     "solo": t.solo, "strip": strip_to_dict(t.strip)}
                    for t in s.tracks
                ],
                "master": strip_to_dict(s.master),
                "clips": [clip_to_dict(c) for c in s.clips],
            }
            for s in project.sequences
        ],
    }  # fmt: skip


def recipe_to_dict(recipe: Recipe) -> dict[str, Any]:
    knobs = [
        {"label": k.label, "clip": k.clip, "name": k.name, "amount": k.amount, "base": list(k.base)}
        for k in recipe.knobs
    ]
    return {"source": recipe.source, "whole": recipe.whole, "hold": list(recipe.hold),
            "pace": recipe.pace, "knobs": knobs}  # fmt: skip


def recipe_from(values: dict[str, Any]) -> Recipe:
    first, last = values.get("hold", (0, 0))
    return Recipe(
        source=str(values.get("source", ""))[:64],
        whole=bool(values.get("whole")),
        hold=(int(first), int(last)),
        pace=float(values.get("pace", 1.0)),
        knobs=tuple(
            Knob(
                str(k["label"]),
                int(k["clip"]),
                str(k["name"]),
                float(k.get("amount", 1.0)),
                tuple(map(float, k.get("base", ()))),
            )
            for k in values.get("knobs", ())
        ),
    )


def clip_to_dict(c: Clip) -> dict[str, Any]:
    return {
        "id": c.id,
        "media_id": c.media_id,
        "track_id": c.track_id,
        "start": c.start,
        "length": c.length,
        "source_in": str(c.source_in),
        "link": c.link,
        "anchor": c.anchor,
        "look": look_to_dict(c.look),
        "speed": str(c.speed),
        "speed_end": str(c.speed_end),
        "ramp": [[str(p.at), str(p.speed), p.smooth] for p in c.ramp],
        "keep_pitch": c.keep_pitch,
        "animations": {a.name: [[k.at, k.value, list(k.ease)] for k in a.keys]
                       for a in c.animations},
        "transition": asdict(c.transition) if c.transition else None,
        "title": asdict(c.title) if c.title else None,
        "rig": c.rig,
        "fill": c.fill,
        "carrier": c.carrier,
    }  # fmt: skip


def from_dict(data: dict[str, Any]) -> Project:
    """Reconstruit un projet. Les données viennent d'un fichier, donc tout est revérifié."""
    try:
        version = int(data["version"])
        if version > FORMAT_VERSION:
            raise ProjectError("Ce projet vient d'une version plus récente de SimpleCut")
        if version == 1:
            data = _from_version_1(data)
        if version < 3:
            only = {"id": 0, "tracks": data["tracks"], "clips": data["clips"]}
            data = {**data, "current": 0, "sequences": [only]}
        media = tuple(
            Media(
                id=int(m["id"]),
                path=str(m["path"]),
                name=str(m["name"]),
                duration=Fraction(m["duration"]),
                has_video=bool(m["has_video"]),
                has_audio=bool(m["has_audio"]),
                width=int(m["width"]),
                height=int(m["height"]),
                fps=Fraction(m["fps"]) if m["fps"] else None,
                is_image=bool(m["is_image"]),
                is_sequence=bool(m.get("is_sequence")),
                is_scene=bool(m.get("is_scene")),
                effect=recipe_from(m["effect"]) if m.get("effect") else None,
            )
            for m in data["media"]
        )
        sequences = tuple(
            Sequence(
                id=int(s["id"]),
                tracks=tuple(
                    Track(
                        int(t["id"]),
                        str(t["kind"]),
                        bool(t["enabled"]),
                        str(t.get("name", "")),
                        bool(t.get("solo")),
                        strip_from(t.get("strip") or {}),
                    )
                    for t in s["tracks"]
                ),
                master=strip_from(s.get("master") or {}),
                clips=_sorted(clip_from_dict(c) for c in s["clips"]),
            )
            for s in data["sequences"]
        )
        first, *others = sequences
        project = Project(
            fps=Fraction(data["fps"]),
            width=int(data["width"]),
            height=int(data["height"]),
            media=media,
            tracks=first.tracks,
            clips=first.clips,
            master=first.master,
            speakers=int(data.get("speakers", 2)),
            next_id=int(data["next_id"]),
            current=first.id,
            others=tuple(others),
            markers=tuple(Marker(int(s), int(a), str(n)) for s, a, n in data.get("markers", [])),
        ).opened(int(data["current"]))
    except ProjectError:
        raise
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        raise ProjectError(f"Projet illisible : {error}") from error
    return check(project)


def clip_from_dict(c: dict[str, Any]) -> Clip:
    return Clip(
        id=int(c["id"]),
        media_id=int(c["media_id"]),
        track_id=int(c["track_id"]),
        start=int(c["start"]),
        length=int(c["length"]),
        source_in=Fraction(c["source_in"]),
        link=int(c["link"]),
        anchor=int(c["anchor"]),
        look=look_from(c["look"]),
        speed=Fraction(c.get("speed", 1)),
        speed_end=Fraction(c.get("speed_end", 1)),
        ramp=tuple(
            pace.Pace(Fraction(at), Fraction(speed), bool(smooth))
            for at, speed, smooth in c.get("ramp") or ()
        ),
        keep_pitch=bool(c.get("keep_pitch", True)),
        animations=tuple(
            Animation(str(name), tuple(Key(int(at), float(value), tuple(map(float, ease)))
                                       for at, value, ease in keys))
            for name, keys in (c.get("animations") or {}).items()
        ),
        transition=transition_from(c["transition"]) if c.get("transition") else None,
        title=title_from(c["title"]) if c.get("title") else None,
        rig=str(c.get("rig", "")),
        fill=int(c.get("fill") or 0),
        carrier=int(c.get("carrier") or 0),
    )  # fmt: skip


def title_from(values: dict[str, Any]) -> Title:
    kinds = {f.name: f.type for f in fields(Title)}
    if unknown := set(values) - set(kinds):
        raise ProjectError(f"Réglage inconnu : {sorted(unknown)[0]}")
    convert = {"str": str, "float": float, "bool": bool}
    return Title(**{k: convert[kinds[k]](v) for k, v in values.items()})


def look_to_dict(look: Look) -> dict[str, Any]:
    """Seulement ce qui n'est pas neutre."""
    values = _changes(look, _NEUTRAL, _READ)
    if look.zones:
        values["zones"] = [zone_to_dict(zone) for zone in look.zones]
    if look.nodes:
        values["nodes"] = [node_to_dict(node) for node in look.nodes]
    if look.sounds:
        values["sounds"] = [sound_to_dict(sound) for sound in look.sounds]
    if look.pins:
        values["pins"] = [{"id": p.id} | _changes(p, _PIN, _READ_PIN) for p in look.pins]
    if look.pieces:
        values["pieces"] = [[list(spot) for spot in piece] for piece in look.pieces]
    return values


def sound_to_dict(sound: Sound) -> dict[str, Any]:
    changes = _changes(sound, _SOUND, _READ_SOUND)
    return {"id": sound.id, "kind": sound.kind} | changes


def strip_to_dict(strip: Strip) -> dict[str, Any]:
    values = _changes(strip, _STRIP, STRIP_LIMITS)
    if strip.sounds:
        values["sounds"] = [sound_to_dict(sound) for sound in strip.sounds]
    return values


def zone_to_dict(zone: Zone) -> dict[str, Any]:
    """Son numéro, et seulement ce qui n'est pas d'origine."""
    return {"id": zone.id} | _changes(zone, _ZONE, _READ_ZONE)


def node_to_dict(node: Node) -> dict[str, Any]:
    changes = _changes(node, _NODE, _READ_NODE)
    return {"id": node.id, "kind": node.kind} | changes


def _changes(grade: Any, start: Any, names: Iterable[str]) -> dict[str, Any]:
    values = ((name, getattr(grade, name)) for name in names)
    return {name: value for name, value in values if value != getattr(start, name)}


def look_from(values: dict[str, Any], start: Look = _NEUTRAL) -> Look:
    """`start` avec ces réglages. Les valeurs peuvent venir d'un fichier ou d'un script."""
    read = {}
    for name, value in values.items():
        number, field = part_of(name)
        readers = _READ_NODE if number < 0 else _READ_ZONE if number else _READ
        if number > SOUND_PART:
            readers = _READ_PIN if number > PIN_PART else _READ_SOUND
        if field not in readers or (number and field in WIRING):
            raise ProjectError(f"Réglage inconnu : {name}")
        read[name] = readers[field](value)
    return start.changed(read)


def zone_from(values: dict[str, Any]) -> Zone:
    if unknown := set(values) - set(_READ_ZONE):
        raise ProjectError(f"Réglage inconnu : {sorted(unknown)[0]}")
    return Zone(**{name: _READ_ZONE[name](value) for name, value in values.items()})


def node_from(values: dict[str, Any]) -> Node:
    if unknown := set(values) - set(_READ_NODE):
        raise ProjectError(f"Réglage inconnu : {sorted(unknown)[0]}")
    return Node(**{name: _READ_NODE[name](value) for name, value in values.items()})


def sound_from(values: dict[str, Any]) -> Sound:
    if unknown := set(values) - set(_READ_SOUND):
        raise ProjectError(f"Réglage inconnu : {sorted(unknown)[0]}")
    return Sound(**{name: _READ_SOUND[name](value) for name, value in values.items()})


def pin_from(values: dict[str, Any]) -> Pin:
    if unknown := set(values) - set(_READ_PIN):
        raise ProjectError(f"Réglage inconnu : {sorted(unknown)[0]}")
    return Pin(**{name: _READ_PIN[name](value) for name, value in values.items()})


def strip_from(values: dict[str, Any], start: Strip = Strip()) -> Strip:  # noqa: B008
    """`start` avec ces réglages, écrits comme pour `look_from`."""
    plain: dict[str, Any] = {}
    inside: dict[int, dict[str, Any]] = {}
    for name, value in values.items():
        number, field = part_of(name)
        readers = _READ_SOUND if is_sound(number) else {} if number else _READ_STRIP
        if field not in readers or (number and field in WIRING):
            raise ProjectError(f"Réglage inconnu : {name}")
        (inside.setdefault(number - SOUND_PART, {}) if number else plain)[field] = readers[field](
            value
        )
    strip = replace(start, **plain)
    if missing := set(inside) - {s.id for s in strip.sounds}:
        raise ProjectError(f"Effet sonore introuvable : {min(missing)}")
    if inside:
        sounds = tuple(replace(s, **inside.get(s.id, {})) for s in strip.sounds)
        strip = replace(strip, sounds=sounds)
    return strip if strip != _STRIP else _STRIP


def _points(points) -> Points:
    try:
        return tuple((float(x), float(y)) for x, y in points)
    except (TypeError, ValueError) as error:
        raise ProjectError("Une courbe est une liste de points (entrée, sortie)") from error


def _zones(zones) -> tuple[Zone, ...]:
    try:
        return tuple(zone_from(dict(zone)) for zone in zones)
    except TypeError as error:
        raise ProjectError("Les zones sont une liste de réglages") from error


def _nodes(nodes) -> tuple[Node, ...]:
    try:
        return tuple(node_from(dict(node)) for node in nodes)
    except TypeError as error:
        raise ProjectError("Les nœuds sont une liste de réglages") from error


def _sounds(sounds) -> tuple[Sound, ...]:
    try:
        return tuple(sound_from(dict(sound)) for sound in sounds)
    except TypeError as error:
        raise ProjectError("Les effets sonores sont une liste de réglages") from error


def _pins(pins) -> tuple[Pin, ...]:
    try:
        return tuple(pin_from(dict(pin)) for pin in pins)
    except TypeError as error:
        raise ProjectError("Les points sont une liste de réglages") from error


_KINDS = {"int": int, "float": float, "bool": bool, "str": str, "Points": _points}
_KINDS["tuple[Zone, ...]"], _KINDS["tuple[Node, ...]"] = _zones, _nodes
_KINDS["tuple[Sound, ...]"] = _sounds
_KINDS["tuple[Pin, ...]"] = _pins
_KINDS["tuple[Points, ...]"] = lambda pieces: tuple(_points(piece) for piece in pieces)
_KINDS["tuple[int, ...]"] = lambda numbers: tuple(map(int, numbers))
_READ = {f.name: _KINDS[f.type] for f in fields(Look)}
_READ_ZONE = {f.name: _KINDS[f.type] for f in fields(Zone)}
_READ_NODE = {f.name: _KINDS[f.type] for f in fields(Node)}
_READ_SOUND = {f.name: _KINDS[f.type] for f in fields(Sound)}
_READ_STRIP = {f.name: _KINDS[f.type] for f in fields(Strip)}
_READ_PIN = {f.name: _KINDS[f.type] for f in fields(Pin)}
_SOUND, _STRIP, _PIN = Sound(), Strip(), Pin()
STRIP_LIMITS = {name: LIMITS[name] for name in ("volume", "pan", *SURROUND_FIELDS)}


def _from_version_1(data: dict[str, Any]) -> dict[str, Any]:
    """La v0.1 n'avait qu'une piste, où chaque clip portait à la fois l'image et le son."""
    media = {m["id"]: {**m, "is_image": False} for m in data["media"]}
    new = int(data["next_id"])
    tracks = [
        {"id": new, "kind": VIDEO, "enabled": True},
        {"id": new + 1, "kind": AUDIO, "enabled": True},
    ]
    new += 2
    clips = []
    for clip in data["clips"]:
        source = media[clip["media_id"]]
        both = source["has_video"] and source["has_audio"]
        parts = [
            t["id"]
            for t, key in zip(tracks, ("has_video", "has_audio"), strict=True)
            if source[key]
        ]
        for index, track_id in enumerate(parts):
            part = {**clip, "track_id": track_id, "anchor": 0, "look": {}}
            part["link"] = clip["id"] if both else 0
            if index:
                part["id"], new = new, new + 1
            clips.append(part)
    return {**data, "media": list(media.values()), "tracks": tracks, "clips": clips, "next_id": new}
