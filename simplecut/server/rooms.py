"""Montages partagés : le serveur range les actions de chacun, et les garde sur le disque."""

from __future__ import annotations

import json
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..core.commands import label_of
from ..core.model import ProjectError, from_dict, to_dict
from ..core.shared import SLOTS, History
from .tasks import repath

_FILES = re.compile(r"[0-9a-f]{64}(?:\.[a-z0-9]{1,8})?")
_MANY = 500  # actions gardées avant de replier la moitié
_ABSENT = 45  # secondes sans nouvelles avant de considérer quelqu'un parti
_HELD = 1000  # actions renvoyées au plus en une fois


@dataclass
class _Person:
    name: str
    slot: int
    seen: float
    here: dict = field(default_factory=dict)  # où il en est : image, séquence


class _Room:
    def __init__(self, path: Path):
        self.path = path
        lines = path.read_text(encoding="utf-8").splitlines()
        head = json.loads(lines[0])
        self.name, self.owner, self.base = head["name"], head["owner"], head["base"]
        self.first = head["first"]  # rang de la première action gardée
        self.ops: list[dict] = []
        for line in lines[1:]:
            try:
                self.ops.append(json.loads(line))
            except ValueError:
                break  # coupure de courant pendant l'écriture
        if len(self.ops) != len(lines) - 1:
            self.write()
        self.people: dict[str, _Person] = {}
        self.change = 0  # augmente quand les présences changent
        self.files = set(_FILES.findall("\n".join(lines)))
        self.folds: list[tuple[int, int]] = []  # rang où l'on a replié, et premier rang gardé
        self._slot = secrets.randbelow(SLOTS)

    @property
    def last(self) -> int:
        return self.first + len(self.ops)

    def write(self) -> None:
        write_room(self.path, self.name, self.owner, self.base, self.first, self.ops)

    def slot(self) -> int:
        """Une place libre, et pas celle que l'on vient de quitter : ses numéros ont servi."""
        taken = {p.slot for p in self.people.values()}
        for _ in range(SLOTS):
            self._slot = (self._slot + 1) % SLOTS
            if self._slot not in taken:
                return self._slot
        raise ProjectError(f"Ce montage a déjà {SLOTS} personnes")

    def about(self) -> list[dict]:
        return [{"id": k, "name": p.name} | p.here for k, p in self.people.items()]


def write_room(path: Path, name: str, owner: str, base: dict, first: int, ops: list[dict]) -> None:
    head = {"name": name, "owner": owner, "base": base, "first": first}
    partial = path.with_suffix(".partial")
    partial.write_text("".join(json.dumps(x) + "\n" for x in (head, *ops)), encoding="utf-8")
    os.replace(partial, path)


class Rooms:
    def __init__(self, folder: Path):
        self._folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self._changed = threading.Condition()
        self._closing = False
        self._rooms: dict[str, _Room] = {}
        for path in folder.glob("*.room"):
            try:
                self._rooms[path.stem] = _Room(path)
            except (OSError, ValueError, KeyError, IndexError):
                pass  # illisible : il reste sur le disque, sans être proposé

    def files(self) -> set[str]:
        """Médias dont ces montages ont besoin."""
        with self._changed:
            return {name for room in self._rooms.values() for name in room.files}

    def list(self, owner: str) -> list[dict]:
        with self._changed:
            return [
                {
                    "id": number, "name": room.name, "mine": room.owner == owner,
                    "people": [p.name for p in room.people.values()],
                }
                for number, room in self._rooms.items()
            ]  # fmt: skip

    def create(self, name: str, project: dict, owner: str) -> str:
        _check_project(project)
        number = secrets.token_hex(16)
        path = self._folder / f"{number}.room"
        write_room(path, " ".join(str(name).split())[:80] or "Montage", owner, project, 0, [])
        with self._changed:
            self._rooms[number] = _Room(path)
        return number

    def delete(self, number: str, owner: str) -> None:
        with self._changed:
            room = self._get(number)
            if room.owner != owner:
                raise ProjectError("Seul le PC qui a partagé ce montage peut le retirer")
            del self._rooms[number]
            room.path.unlink(missing_ok=True)
            self._changed.notify_all()

    def _get(self, number: str) -> _Room:
        if number not in self._rooms:
            raise LookupError(number)
        return self._rooms[number]

    def enter(self, number: str, person: str, name: str) -> dict:
        """Tout ce qu'il faut pour commencer : départ, actions, et une place."""
        with self._changed:
            room = self._get(number)
            self._sweep(room)
            slot = room.slot()
            room.people[person] = _Person(name, slot, time.monotonic())
            room.change += 1
            self._changed.notify_all()
            return {
                "name": room.name, "base": room.base, "ops": room.ops, "first": room.first,
                "last": room.last, "slot": slot,
            }  # fmt: skip

    def quit(self, number: str, person: str) -> None:
        with self._changed:
            room = self._get(number)
            if room.people.pop(person, None):
                room.change += 1
                self._changed.notify_all()

    def add(self, number: str, person: str, ops: list[dict], here: dict | None) -> dict:
        """Range des actions à la suite. Reçues deux fois, elles ne comptent qu'une."""
        with self._changed:
            room = self._get(number)
            known = {op.get("id") for op in room.ops}
            new = [_checked(op, person) for op in ops]
            new = [op for op in new if op["id"] not in known]
            if new:
                text = "".join(json.dumps(op) + "\n" for op in new)
                with open(room.path, "a", encoding="utf-8") as file:
                    file.write(text)
                room.ops += new
                room.files |= set(_FILES.findall(text))
                if len(room.ops) > _MANY:
                    self._fold(room)
            who = room.people.get(person)
            if who and here is not None:
                who.seen = time.monotonic()
                here = {k: here[k] for k in ("frame", "view") if isinstance(here.get(k), int)}
                if here != who.here:
                    who.here = here
                    room.change += 1
            self._changed.notify_all()
            return {"last": room.last}

    def _fold(self, room: _Room) -> None:
        """Les plus anciennes actions rejoignent le départ : arriver reste rapide."""
        count = _MANY // 2
        history = History(from_dict(room.base), room.ops)
        history.fold(count, len(room.ops))
        room.base, room.first = to_dict(history.base), room.first + count
        room.ops = room.ops[count:]
        room.folds.append((room.last, room.first))
        room.write()

    def news(
        self, number: str, person: str, first: int, last: int, change: int, seconds: float
    ) -> dict:
        """Actions rangées après `last`, dès qu'il y en a, et présences. `first` : première action
        que ce PC garde encore : s'il doit replier la suite, on le lui dit au bon moment."""
        with self._changed:
            room = self._get(number)

            def ready() -> bool:
                return (
                    self._closing or number not in self._rooms
                    or room.last > last or room.first > first or room.change != change
                )  # fmt: skip

            self._changed.wait_for(ready, seconds)
            room = self._get(number)
            if person not in room.people:
                raise LookupError(person)
            room.people[person].seen = time.monotonic()
            self._sweep(room)
            answer = {"change": room.change, "people": room.about()}
            fold = next((f for f in room.folds if f[1] > first), None)
            if last < room.first or (room.first > first and fold is None):
                return answer | {"lost": True}
            until = min(fold[0] if fold else room.last, last + _HELD)
            ops = room.ops[last - room.first : until - room.first]
            if fold and until == fold[0]:
                ops, first = [*ops, {"fold": fold[1] - first}], fold[1]
            return answer | {"ops": ops, "last": until, "first": first}

    def _sweep(self, room: _Room) -> None:
        old = time.monotonic() - _ABSENT
        for person in [k for k, p in room.people.items() if p.seen < old]:
            del room.people[person]
            room.change += 1

    def close(self) -> None:
        with self._changed:
            self._closing = True
            self._changed.notify_all()


def _name(path: str) -> str:
    if not _FILES.fullmatch(path):
        raise ProjectError("Nom de fichier refusé")
    return path


def _check_project(project: dict) -> None:
    try:
        from_dict(repath(project, _name))
    except ProjectError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise ProjectError("Montage illisible") from error


def _checked(op: dict, person: str) -> dict:
    """L'action, réduite à ce qu'elle doit contenir."""
    kept = {"id": str(op["id"]), "by": person}
    if "undo" in op:
        return kept | {"undo": str(op["undo"]), "off": bool(op["off"])}
    for name, args in op["do"]:
        label_of(name)
        if not isinstance(args, dict):
            raise ValueError("arguments attendus")
    kept |= {"label": str(op["label"])[:200], "do": op["do"]}
    return kept | {"view": int(op["view"]), "first": int(op["first"])}
