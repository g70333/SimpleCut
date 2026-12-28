"""Un montage à plusieurs : les mêmes actions, dans le même ordre, sur chaque PC.

Un serveur ne fait que ranger les actions dans un ordre. Chaque PC les rejoue sur le même projet de
départ, et obtient le même montage. Les siennes s'appliquent tout de suite, sans attendre : si celle
d'un autre arrive entre-temps, elle passe devant et les siennes sont rejouées derrière.

Une action est un dictionnaire JSON, de l'une de ces formes :
- `{"id", "by", "label", "view", "first", "do": [[commande, arguments], …]}`
- `{"id", "by", "undo": id d'une action, "off": vrai pour l'annuler, faux pour la rétablir}`
- `{"fold": n}` : les `n` premières actions rejoignent le projet de départ
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import Any

from .commands import Command, label_of, measured, step
from .model import Project, ProjectError

# Chacun numérote ce qu'il crée dans ses propres tranches : deux clips ajoutés au même moment
# par deux personnes n'ont ainsi jamais le même numéro, quel que soit l'ordre d'arrivée.
SLOTS = 16
_SPAN = 1024
Op = dict[str, Any]


def own_number(least: int, slot: int) -> int:
    """Premier numéro au moins égal à `least` dans une tranche de cette personne."""
    turn, place = divmod(least // _SPAN, SLOTS)
    if place == slot:
        return least
    return ((turn + (place > slot)) * SLOTS + slot) * _SPAN


def simple(value: Any) -> Any:
    """La valeur telle qu'elle arrivera chez les autres."""
    return json.loads(json.dumps(value, default=str))


def _apply(project: Project, op: Op) -> tuple[Project, int]:
    """Projet après une action, vu de la séquence principale, et séquence alors ouverte."""
    if all(s.id != op["view"] for s in project.sequences):
        raise ProjectError("La séquence n'existe plus")
    project, first = project.opened(op["view"]), op["first"]
    for name, args in op["do"]:
        project, first = step(project, name, args, first)
    return measured(project).opened(0), project.current


class History:
    """Projet de départ, actions, et projet après chacune."""

    def __init__(self, base: Project, ops: Iterable[Op] = ()):
        self.base = base.opened(0)
        self.ops: list[Op] = list(ops)
        self._after: list[Project] = []
        self._replay(0)

    @property
    def project(self) -> Project:
        return self._after[-1] if self._after else self.base

    def _before(self, index: int) -> Project:
        return self._after[index - 1] if index else self.base

    @staticmethod
    def _undone(ops: list[Op]) -> set[str]:
        """Actions annulées. Chacun n'annule que les siennes."""
        authors = {op["id"]: op["by"] for op in ops if "do" in op}
        off: set[str] = set()
        for op in ops:
            if "undo" in op and authors.get(op["undo"]) == op["by"]:
                (off.add if op["off"] else off.discard)(op["undo"])
        return off

    def _replay(self, index: int) -> None:
        del self._after[index:]
        off, project = self._undone(self.ops), self._before(index)
        for op in self.ops[index:]:
            project = self._next(project, op, off)
            self._after.append(project)

    @staticmethod
    def _next(project: Project, op: Op, off: set[str]) -> Project:
        if "do" not in op or op["id"] in off:
            return project
        try:
            return _apply(project, op)[0]
        except (ProjectError, TypeError, ValueError, KeyError, AttributeError, IndexError):
            return project  # ce qu'elle visait n'existe plus : partout, elle reste sans effet

    def insert(self, index: int, op: Op) -> None:
        self.ops.insert(index, op)
        if "undo" in op:
            places = [i for i, other in enumerate(self.ops) if other.get("id") == op["undo"]]
            index = min(places[:1] + [index])
        self._replay(index)

    def append(self, op: Op, project: Project | None = None) -> None:
        """`project` : ce qu'elle donne, si on le sait déjà."""
        if project is None:
            self.insert(len(self.ops), op)
        else:
            self.ops.append(op)
            self._after.append(project)

    def fold(self, count: int, known: int) -> None:
        """Oublie les `count` premières actions, déjà faites. `known` : actions que tous ont."""
        off, project = self._undone(self.ops[:known]), self.base
        if off == self._undone(self.ops):
            project = self._before(count)
        else:
            for op in self.ops[:count]:
                project = self._next(project, op, off)
        self.base = project
        del self.ops[:count]
        self._replay(0)

    def redone_with(self, change: Callable[[Any], Any], base: Project) -> None:
        """Rejoue tout, après avoir changé les arguments de chaque action."""
        self.base = base.opened(0)
        self.ops = [change(op) for op in self.ops]
        self._replay(0)


class Room:
    """Le montage partagé, vu par l'une des personnes qui y travaillent."""

    def __init__(
        self, base: Project, ops: list[Op], me: str, slot: int, send: Callable[[Op], None]
    ):
        """`ops` : actions déjà rangées. `send` confie une action au serveur."""
        self.history = History(base, ops)
        self.me, self._slot, self._send = me, slot, send
        self._known = len(self.history.ops)  # les suivantes attendent leur place
        self._count = 0
        self._view = base.current
        self._start_numbers()
        self._done: list[tuple[str, str]] = []  # ses actions à annuler, et leurs noms
        self._redo: list[tuple[str, str]] = []
        self._shown: tuple[Project, Project] | None = None

    @property
    def waiting(self) -> int:
        """Actions que le serveur n'a pas encore reçues."""
        return len(self.history.ops) - self._known

    @property
    def project(self) -> Project:
        now = self.history.project
        if self._shown is None or self._shown[0] is not now or self._shown[1].current != self._view:
            if all(s.id != self._view for s in now.sequences):
                self._view = 0
            number = self._number = own_number(max(self._number, now.next_id), self._slot)
            self._shown = now, replace(now.opened(self._view), next_id=number)
        return self._shown[1]

    def run(self, commands: Iterable[Command], label: str | None) -> Project:
        commands = [[name, simple(args)] for name, args in commands]
        if not commands:
            return self.project
        first = self.project.next_id
        op = {
            "id": f"{self.me}-{self._count}", "by": self.me, "view": self._view, "first": first,
            "label": label or label_of(commands[0][0]), "do": commands,
        }  # fmt: skip
        project, view = _apply(self.history.project, op)
        same = replace(project, next_id=0) == replace(self.history.project, next_id=0)
        self._view = view
        if same:  # ouvrir une séquence ne regarde que soi
            return self.project
        self._count += 1
        self._number = max(self._number, project.next_id)
        self.history.append(op, project)
        self._done.append((op["id"], op["label"]))
        self._redo.clear()
        self._send(op)
        return self.project

    # --- Annuler : seulement ce que l'on a fait soi-même

    @property
    def undo_label(self) -> str | None:
        return self._done[-1][1] if self._done else None

    @property
    def redo_label(self) -> str | None:
        return self._redo[-1][1] if self._redo else None

    def undo(self) -> None:
        self._turn(self._done, self._redo, True)

    def redo(self) -> None:
        self._turn(self._redo, self._done, False)

    def _turn(self, source: list, target: list, off: bool) -> None:
        if source:
            target.append(source.pop())
            op = {"id": f"{self.me}-{self._count}", "by": self.me}
            op |= {"undo": target[-1][0], "off": off}
            self._count += 1
            self.history.append(op)
            self._send(op)

    # --- Ce qui vient du serveur

    def receive(self, ops: Iterable[Op]) -> bool:
        """Range les actions reçues. Vrai si le montage a changé."""
        before = self.history.project
        for op in ops:
            waiting = self.history.ops[self._known :]
            if "fold" in op:
                self.history.fold(op["fold"], self._known)
                self._known -= op["fold"]
                kept = {o["id"] for o in self.history.ops}
                self._done = [one for one in self._done if one[0] in kept]
                self._redo = [one for one in self._redo if one[0] in kept]
            elif waiting and waiting[0]["id"] == op["id"]:
                self._known += 1  # la sienne, à la place prévue
            else:
                self.history.insert(self._known, op)
                self._known += 1
        return self.history.project is not before

    def redone_with(self, change: Callable[[Any], Any], base: Project) -> None:
        self.history.redone_with(change, base)

    def restart(self, base: Project, ops: list[Op], slot: int) -> None:
        """Reprend après une longue absence, avec ses actions que personne n'a encore reçues."""
        arrived = {op["id"] for op in ops}
        mine = [op for op in self.history.ops[self._known :] if op["id"] not in arrived]
        self.history = History(base, [*ops, *mine])
        self._known, self._slot = len(ops), slot
        kept = {op["id"] for op in self.history.ops}
        self._done = [one for one in self._done if one[0] in kept]
        self._redo = [one for one in self._redo if one[0] in kept]
        self._start_numbers()
        for op in mine:
            self._send(op)

    def _start_numbers(self) -> None:
        """Commence une tranche neuve : les précédentes ont pu servir, même à ce qui est annulé."""
        used = [op["first"] for op in self.history.ops if "do" in op]
        most = max([self.history.project.next_id, *used])
        size = _SPAN * SLOTS
        self._number = own_number((most // size + 1) * size, self._slot)
