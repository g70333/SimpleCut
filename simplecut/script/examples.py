"""Scripts proposés dans la fenêtre, et référence écrite à partir des classes."""

from __future__ import annotations

import inspect

from ..core.effects import EFFECTS
from ..core.model import EASES, TRANSITIONS
from ..core.nodes import MODES, NODES
from ..core.sounds import CHAINS, SOUNDS
from .api import (
    NODE_SETTINGS,
    SETTINGS,
    ZONE_SETTINGS,
    Clip,
    Media,
    Node,
    Output,
    Project,
    Sound,
    Timeline,
    Track,
    Zone,
    _Part,
    _Rack,
    _Strip,
    sound_settings,
)

EXAMPLES = {
    "Retirer les silences": """\
# Retire les passages silencieux de la piste principale.
# level : en dessous, c'est un silence (décibels). shortest : durée minimale (secondes).
retire = 0
for clip in timeline.video[0].clips:
    if clip.sound:
        retire += clip.remove_silences(level=-40, shortest=0.6, margin=0.1)
print(f"{retire:.1f} s retirées, {len(timeline.video[0].clips)} plans")
""",
    "Zoom léger sur un plan sur deux": """\
for clip in timeline.video[0].clips[::2]:
    clip.animate("scale", 1.0, 1.08, ease="Douce")
""",
    "Transition sur chaque coupe": """\
plans = timeline.video[0].clips
for avant, clip in zip(plans, plans[1:]):
    if avant.end == clip.start:
        clip.transition("dissolve", 0.4)
""",
    "Étalonner tous les plans": """\
for clip in timeline.video[0].clips:
    clip.set(contrast=0.1, saturation=1.1, lift_x=0.05, gain_x=-0.05, gain_y=0.04)
    clip.curve = [(0, 0), (0.25, 0.21), (0.75, 0.8), (1, 1)]
""",
    "Assombrir les bords de l'image": """\
for clip in timeline.video[0].clips:
    clip.add_zone("ellipse", width=1.3, height=1.3, soft=0.8, invert=True, exposure=-1.2)
""",
    "Flouter tout sauf le centre": """\
# Un nœud Effets, limité par un nœud Masque. Le graphe s'ouvre avec Maj + N.
for clip in timeline.video[0].clips:
    flou = clip.add_node("effect", blur=0.35)
    clip.add_node("mask", after=flou, width=0.5, height=0.9, soft=0.6, invert=True)
""",
    "Caméra qui tourne autour du montage": """\
camera = timeline.camera(z=-0.15)
camera.animate("turn_y", -18, 18)
timeline.light(x=-0.4, y=-0.4, z=-0.7, light_power=1.4)
""",
    "Un impact à chaque coupe": """\
for clip in timeline.video[0].clips[1:]:
    clip.pulse(clip.start, 0.45, shake=0.9, aberration=0.8)
""",
    "Couper au rythme de la musique": """\
# Le premier clip choisi est la musique. Une coupe tous les quatre temps.
for musique in timeline.selection[:1]:
    for instant in musique.beats(every=4):
        for plan in timeline.video[0].clips:
            if plan.start < instant < plan.end:
                plan.split(instant)
""",
    "L'image bat avec les basses": """\
# Le premier clip choisi est la musique.
for musique in timeline.selection[:1]:
    for plan in timeline.video[0].clips:
        plan.react(musique, "scale", 1.12, band="low")
        plan.react(musique, "aberration", 0.4, band="low")
""",
    "Un repère à chaque tir ou impact": """\
# Le son des clips choisis. sensitivity va de 0, les plus nets, à 1, tous.
for clip in timeline.selection:
    if clip.sound:
        timeline.mark(clip.hits(sensitivity=0.5))
""",
    "Voix au téléphone": """\
# Les clips choisis sur la timeline.
for clip in timeline.selection:
    if clip.sound:
        clip.sound_chain("phone")
""",
    "Le son tourne autour de la tête": """\
# Au casque. Un tour toutes les huit secondes.
for clip in timeline.selection:
    if clip.sound:
        tour = clip.add_sound("around", distance=0.1)
        tour.animate("angle", 0, 360 * clip.duration / 8, ease="Linéaire")
""",
    "Un son tourne autour de la salle, en 7.1": """\
# Un tour toutes les huit secondes, pour les clips choisis.
project.speakers = 8
for clip in timeline.selection:
    if clip.sound:
        clip.set(spread=0.4)
        clip.animate("around", 0, 360 * clip.duration / 8, ease="Linéaire")
""",
    "Préparer le son pour la mise en ligne": """\
for piste in timeline.audio:
    piste.add_sound("compressor", threshold=-20, ratio=2)
timeline.output.add_sound("limiter")
""",
    "Retirer un fond vert": """\
# Les clips choisis sur la timeline. La couleur du fond est cherchée dans chacun.
for clip in timeline.selection:
    if clip.track.kind == "video":
        clip.remove_screen()
        print(f"{clip.name} : fond {clip.screen} retiré")
""",
    "Numéroter les plans": """\
for numero, clip in enumerate(timeline.video[0].clips, 1):
    titre = timeline.title(f"Plan {numero}", clip.start, min(2, clip.duration), size=60)
    titre.set(x=-0.38, y=-0.42)
""",
    "Résumé du montage": """\
print(project)
for clip in timeline.clips:
    print(f"{clip.start:8.2f} s  {clip.duration:7.2f} s  {clip.track.kind:5}  {clip.name}")
""",
}


_PLACE = ("x", "y", "rotation", "blur")


# Encore compris, pour les anciens scripts et projets. Rien ne les propose plus.
_OLD = (Timeline.sound, Clip.remake, Clip.recipe)


def reference() -> str:
    parts = ["Les temps sont en secondes. `project` et `timeline` existent déjà."]
    for name, kind in (
        ("project", Project),
        ("timeline", Timeline),
        ("piste", Track),
        ("sortie, timeline.output", Output),
        ("clip", Clip),
        ("zone", Zone),
        ("nœud", Node),
        ("effet sonore", Sound),
        ("média", Media),
    ):
        parts.append(f"\n{name.upper()}")
        shared = {}
        for base in (_Part, _Rack, _Strip):
            shared |= vars(base) if issubclass(kind, base) else {}
        known = getattr(kind, "_SETTINGS", SETTINGS if kind is Clip else ())
        for member, value in (shared | vars(kind)).items():
            if member.startswith("_") or member in known or value in _OLD:
                continue
            line = member
            if inspect.isfunction(value):
                parameters = list(inspect.signature(value).parameters.values())[1:]
                line += f"({', '.join(str(p).split(':')[0] + _default(p) for p in parameters)})"
            text = " ".join((inspect.getdoc(value) or "").split())
            parts.append(f"  {line}" + (f"\n      {text}" if text else ""))
        if kind is Clip:
            parts.append(
                f"  {', '.join(SETTINGS)}\n      Réglages de l'inspecteur. Roues lift, gamma, gain "
                "et offset : _x vers le bleu, _y vers le rouge. curve et hue : listes de points "
                "(entrée, sortie), de 0 à 1. lut : chemin d'un fichier .cube. screen : couleur du "
                "fond retiré ; _clean nettoie le fond, _solid remplit le sujet, _spill retire le "
                "reflet, _shrink resserre le bord et _soft l'adoucit, de 0 à 1. subject : masque "
                "du sujet détouré par isolate. z, turn_x et turn_y : profondeur, bascule et pivot "
                "dans l'espace. space : vu par la caméra. lens : angle de vue d'une caméra."
            )
            parts.append("\nEFFETS, de 0 à 1 : clip.glow = 0.5")
            for name, effect in EFFECTS.items():
                parts.append(f"  {name}\n      {effect.label}. {effect.about}")
            parts.append("  motion_angle\n      Sens du flou de mouvement, en degrés")
        if kind is Zone:
            names = [name for name in ZONE_SETTINGS if name not in SETTINGS or name in _PLACE]
            parts.append(
                f"  {', '.join(names)}\n      Et tous les réglages de couleur d'un clip. x, y, "
                "width et height : fractions de l'image, 0 au centre. soft : douceur du bord. hue "
                "et hue_width : teinte visée, de 0 à 1 à partir du rouge, et son écart. vivid : "
                "saturation. amount : intensité. blur : la floute. erase : à 1, l'efface."
            )
        if kind is Node:
            own = ("amount", "mode", "fill", "scale")
            names = [n for n in NODE_SETTINGS if n not in SETTINGS and n not in ZONE_SETTINGS]
            parts.append(
                f"  {', '.join(dict.fromkeys((*own, *names)))}\n      Et, selon sa sorte, les "
                "réglages de couleur, d'effet, de fond vert ou de zone. "
                f"mode : {', '.join(MODES)}. fill : une couleur comme #3a6fd0."
            )
            parts.append("\nSORTES DE NŒUDS")
            for name, about in NODES.items():
                parts.append(f"  {name}\n      {about.label}. {about.about}")
    parts.append('\nEFFETS SONORES : clip.add_sound("reverb", size=4)')
    for name, about in SOUNDS.items():
        modes = f" mode : {', '.join(about.modes)}." if about.modes else ""
        names = ", ".join(sound_settings(name))
        parts.append(f"  {name}\n      {about.label}. {about.about}.{modes}\n      {names}")
    parts.append('\nSUITES TOUTES PRÊTES : clip.sound_chain("phone")')
    parts += [f"  {name}\n      {label}" for name, (label, _group, _chain) in CHAINS.items()]
    parts.append(f"\nALLURES\n  {', '.join(EASES)}")
    parts.append(f"\nTRANSITIONS\n  {', '.join(TRANSITIONS)}")
    return "\n".join(parts)


def _default(parameter: inspect.Parameter) -> str:
    has = parameter.default is not inspect.Parameter.empty and ":" in str(parameter)
    return f"={parameter.default!r}" if has else ""
