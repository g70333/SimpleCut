"""Graphe de nœuds d'un clip : l'ajouter, le relier, le parcourir. Rien ici ne modifie sur place."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

from .model import Node, ProjectError, evaluation
from .nodes import ABOVE, FIXED, MASK, NODES

Nodes = tuple[Node, ...]
STEP, DROP = 190.0, 96.0  # écart de deux nœuds voisins dans l'éditeur, en largeur et en hauteur
INPUT, OUTPUT = 1, 2  # numéros de ceux qui sont toujours là


def start() -> Nodes:
    """Un graphe qui ne change rien."""
    first = Node(id=INPUT, kind="input")
    return first, Node(id=OUTPUT, kind="output", inputs=(INPUT,), left=STEP)


def find(nodes: Nodes, number: int) -> Node:
    for node in nodes:
        if node.id == number:
            return node
    raise ProjectError(f"Nœud introuvable : {number}")


def order(nodes: Nodes, last: int = OUTPUT) -> list[Node]:
    """Les nœuds qui servent à calculer `last`, chacun après ceux dont il dépend."""
    return evaluation(nodes, last)


def insert(nodes: Nodes, node: Node, after: int | None, placed: bool = False) -> Nodes:
    """Ajoute ce nœud à la suite de `after`, ou juste avant le résultat si c'est None, ou sans lien
    si c'est 0. Un masque se branche sur le nœud choisi plutôt qu'à sa suite. `placed` : garder la
    place donnée au nœud."""
    if after is not None and after:
        find(nodes, after)
    if after is None or after == OUTPUT:
        after = find(nodes, OUTPUT).inputs[0]
    slots = NODES[node.kind].slots
    node = replace(node, inputs=(0,) * len(slots))
    if not after:
        return *nodes, node if placed else _beside(nodes, node, find(nodes, OUTPUT))
    behind = find(nodes, after)
    around = NODES[behind.kind].slots
    if node.kind in ("mask", "fill"):
        wanted = MASK if node.kind == "mask" else ABOVE
        if node.kind == "mask":  # il lit les couleurs que voit le nœud choisi
            seen = behind.inputs[0] if wanted in around else after
            node = replace(node, inputs=(seen,))
        if wanted in around and not behind.inputs[around.index(wanted)]:
            whole = (*nodes, node)
            nodes = link(whole, after, around.index(wanted), node.id)[:-1]
        return *nodes, node if placed else _beside(nodes, node, behind)
    if slots:
        node = replace(node, inputs=(after, *node.inputs[1:]))
        nodes = tuple(
            n if n.kind == "mask" else replace(n, inputs=_swapped(n.inputs, after, node.id))
            for n in nodes
        )
    if not placed:
        node = replace(node, left=behind.left + STEP, top=behind.top)
        nodes = _make_room(nodes, node)
    return *nodes, node


def link(nodes: Nodes, number: int, slot: int, source: int) -> Nodes:
    """Branche `source` sur une entrée, ou débranche cette entrée si c'est 0."""
    node = find(nodes, number)
    if not 0 <= slot < len(node.inputs):
        raise ProjectError(f"« {NODES[node.kind].label} » n'a pas cette entrée")
    if source:
        find(nodes, source)
    inputs = (*node.inputs[:slot], source, *node.inputs[slot + 1 :])
    return tuple(replace(n, inputs=inputs) if n.id == number else n for n in nodes)


def remove(nodes: Nodes, numbers: Iterable[int]) -> Nodes:
    """Retire ces nœuds. Ce qui les suivait se branche sur ce qui les précédait."""
    numbers = set(numbers)
    gone = {n.id: n for n in nodes if n.id in numbers and n.kind not in FIXED}
    if not gone:
        raise ProjectError("Aucun nœud à retirer")

    def healed(source: int, slot: str) -> int:
        while source in gone:
            old = gone[source]
            through = old.inputs and old.kind != "mask" and slot != MASK
            source = old.inputs[0] if through else 0
        return source

    return tuple(
        replace(
            n,
            inputs=tuple(
                healed(s, slot) for s, slot in zip(n.inputs, NODES[n.kind].slots, strict=True)
            ),
        )
        for n in nodes
        if n.id not in gone
    )


def shown_until(nodes: Nodes, number: int, itself: Node | None = None) -> Nodes:
    """Le graphe qui s'arrête à ce que reçoit ce nœud, ou à `itself`, une autre version de lui."""
    node = find(nodes, number)
    if itself is not None:
        nodes = tuple(itself if n.id == number else n for n in nodes)
    source = number if itself else node.inputs[0] if node.inputs else 0
    return link(nodes, OUTPUT, 0, source)


def _swapped(inputs: tuple[int, ...], old: int, new: int) -> tuple[int, ...]:
    return tuple(new if source == old else source for source in inputs)


def _beside(nodes: Nodes, node: Node, other: Node) -> Node:
    """Sous un autre nœud, un peu en arrière, à la première place libre."""
    left, top = other.left - STEP / 2, other.top + DROP
    while any(abs(n.left - left) < STEP * 0.8 and abs(n.top - top) < DROP * 0.8
              for n in nodes):  # fmt: skip
        top += DROP
    return replace(node, left=left, top=top)


def _make_room(nodes: Nodes, node: Node) -> Nodes:
    """Pousse vers la droite ce qui vient après un nœud ajouté, si la place manque."""
    after, todo = set(), {node.id}
    while todo:
        after |= todo
        todo = {n.id for n in nodes if todo & set(n.inputs)} - after
    after -= {node.id}
    # Un masque accompagne le nœud qu'il sert.
    helped = {s for n in nodes if n.id in after for s in n.inputs}
    after |= {n.id for n in nodes if n.id in helped and n.kind in ("mask", "fill")}
    nearest = min((n.left for n in nodes if n.id in after), default=node.left + STEP)
    lack = max(0.0, node.left + STEP - nearest)
    return tuple(replace(n, left=n.left + lack) if n.id in after else n for n in nodes)


def is_plain(nodes: Nodes) -> bool:
    """Vrai si le résultat est l'image d'entrée."""
    return [n.kind for n in order(nodes)] == ["input", "output"]
