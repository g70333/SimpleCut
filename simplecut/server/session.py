"""Un montage partagé, vu de ce PC : actions, présences et médias, chacun dans son fil.

Les actions voyagent avec le nom des fichiers sur le serveur, tiré de leur contenu. Ici, chaque nom
redevient un chemin : celui de l'original si ce PC l'a, sinon celui d'une copie, demandée au
serveur.
"""

from __future__ import annotations

import json
import os
import queue
import re
import secrets
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..core.made import is_made
from ..core.model import Project, ProjectError, from_dict, to_dict
from ..core.shared import Op, Room
from ..speech.transcript import data_folder
from . import link as links
from .known import COMING, Server
from .known import folder as servers_folder
from .link import Link, Refused
from .store import named
from .tasks import repath

_FOREVER = 10 * 365 * 86400
_NAME = re.compile(r"[0-9a-f]{64}(\.[a-z0-9]{1,8})?")
_PATHS = ("path", "lut", "subject", "between", "file")  # arguments qui désignent un fichier
_RETRY = 1.5  # secondes entre deux questions sur un média que quelqu'un envoie encore


def _with_paths(value: Any, change: Callable[[str], str]) -> Any:
    if isinstance(value, dict):
        return {
            k: change(v)
            if k.rpartition(".")[2] in _PATHS and v and isinstance(v, str) and not is_made(v)
            else _with_paths(v, change)
            for k, v in value.items()
        }
    return [_with_paths(v, change) for v in value] if isinstance(value, list) else value


def _changed(op: Op, change: Callable[[str], str]) -> Op:
    if "do" not in op:
        return op
    return op | {"do": [[name, _with_paths(args, change)] for name, args in op["do"]]}


class _Files:
    """Noms sur le serveur et chemins ici."""

    def __init__(self):
        self.folder = data_folder() / "shared"
        self.folder.mkdir(parents=True, exist_ok=True)
        self._names: dict[str, str] = {}
        self._own: dict[str, str] | None = None

    def name(self, path: str) -> str:
        """Lit tout le fichier la première fois. Vide s'il n'existe pas."""
        if path not in self._names:
            place = Path(path)
            if place.parent == self.folder:
                return place.name.removeprefix(COMING)
            try:
                self._names[path] = named(links.known_fingerprint(path), path)
            except OSError:
                return ""
        return self._names[path]

    def path(self, name: str) -> str:
        """Où est ce fichier ici, ou bien où il n'est pas encore."""
        if not _NAME.fullmatch(name):
            return ""  # jamais un chemin choisi par quelqu'un d'autre
        for path, known in list(self._names.items()):
            if known == name and os.path.exists(path):
                return path
        if path := self._originals().get(name):
            self._names[path] = name
            return path
        copy = self.folder / name
        return str(copy if copy.exists() else self.folder / (COMING + name))

    def _originals(self) -> dict[str, str]:
        """Fichiers de ce PC dont l'empreinte est connue, et qui n'ont pas changé depuis."""
        if self._own is None:
            self._own = {}
            try:
                text = (servers_folder() / "fingerprints.json").read_text(encoding="utf-8")
                for path, (size, date, digest) in json.loads(text).items():
                    state = os.stat(path) if os.path.exists(path) else None
                    if state and (state.st_size, state.st_mtime_ns) == (size, date):
                        self._own[named(digest, path)] = path
            except (OSError, ValueError):
                pass
        return self._own

    def coming(self, path: str) -> str:
        """Nom d'un fichier qui n'est pas encore là, ou rien."""
        place = Path(path)
        waits = place.parent == self.folder and place.name.startswith(COMING)
        return place.name.removeprefix(COMING) if waits else ""


def listed(server: Server) -> list[dict]:
    with Link(server) as link:
        link.check()
        return link.ask("GET", "/rooms")["rooms"]


def share(server: Server, name: str, project: Project) -> str:
    """Partage un montage, et dit son numéro. Les médias suivent quand on y entre."""
    files = _Files()
    with Link(server) as link:
        link.check()
        body = {"name": name, "project": repath(to_dict(project), files.name)}
        return link.ask("POST", "/rooms", body)["id"]


def withdraw(server: Server, number: str) -> None:
    with Link(server) as link:
        link.ask("DELETE", f"/rooms/{number}")


class _Stopped(Exception):
    pass


class Session:
    """Relie un `Room` au serveur. `tell(sujet, valeur)` est appelé depuis d'autres fils :

    - "ops" : actions reçues, à donner à `receive`
    - "again" : tout, après une longue absence, à donner à `receive_all`
    - "arrived" : un média est là, à donner à `arrived`
    - "people" : liste des présents
    - "state" : ce qui se passe, ou rien
    - "over" : le partage est fini, et pourquoi
    """

    def __init__(self, server: Server, number: str, tell: Callable[[str, Any], None]):
        self.server, self.number, self._tell = server, number, tell
        self.me = secrets.token_hex(16)
        self.name = ""
        self.room: Room | None = None
        self._files = _Files()
        self._over = threading.Event()
        self._out: queue.Queue = queue.Queue()
        self._uploads: queue.Queue = queue.Queue()
        self._here: dict | None = None
        self._wanted: set[str] = set()
        self._look = threading.Event()  # un média de plus à demander
        self._place = {"first": 0, "last": 0, "change": -1}

    @property
    def _where(self) -> str:
        return f"/rooms/{self.number}/{self.me}"

    def _link(self, patience: float = _FOREVER) -> Link:
        return Link(self.server, patience, self._lost)

    def _lost(self) -> None:
        self._check()
        self._tell("state", "Connexion perdue, nouvel essai…")

    def _check(self) -> None:
        if self._over.is_set():
            raise _Stopped

    # --- Entrée

    def enter(self) -> Room:
        """Rejoint le montage. Attend le serveur : pas dans le fil de l'interface."""
        with self._link(0) as link:
            link.check()
            base, ops, slot = self._enter(link)
        self.room = Room(base, ops, self.me, slot, self._out.put)
        return self.room

    def _enter(self, link: Link) -> tuple[Project, list[Op], int]:
        found = link.ask("PUT", self._where)
        self.name = found["name"]
        self._place = {"first": found["first"], "last": found["last"], "change": -1}
        base = from_dict(repath(found["base"], self._local))
        return base, [_changed(op, self._local) for op in found["ops"]], found["slot"]

    def start(self) -> None:
        for work in (self._listen, self._speak, self._upload, self._fetch):
            threading.Thread(target=self._guard, args=(work,), daemon=True).start()

    def _guard(self, work) -> None:
        try:
            work()
        except _Stopped:
            pass
        except Exception as error:  # rien ne doit s'arrêter en silence
            if not self._over.is_set():
                self._over.set()
                self._tell("over", str(error) or type(error).__name__)

    def close(self) -> None:
        """Quitte le montage, qui reste sur le serveur."""
        if self._over.is_set():
            return
        self._over.set()
        self._out.put(None)
        self._uploads.put(None)
        self._look.set()

        def leave() -> None:
            try:
                with Link(self.server) as link:
                    link.ask("DELETE", self._where)
            except ProjectError:
                pass  # le serveur s'en apercevra

        threading.Thread(target=leave, daemon=True).start()

    # --- Fichiers

    def _local(self, name: str) -> str:
        path = self._files.path(name)
        if coming := self._files.coming(path):
            self._wanted.add(coming)
            self._look.set()
        elif path:
            self._uploads.put(path)  # le serveur l'a sans doute déjà : l'envoi le vérifie
        return path

    def _remote(self, path: str) -> str:
        name = self._files.name(path)
        if name and not self._files.coming(path):
            self._uploads.put(path)
        return name

    def _upload(self) -> None:
        sent = set()
        with self._link() as link:
            while path := self._uploads.get():
                if path in sent or not os.path.exists(path):
                    continue
                name = os.path.basename(path)

                def progress(done: int, total: int, name: str = name) -> None:
                    self._check()
                    if done < total:
                        self._tell("state", f"Envoi de {name} : {done * 100 // total} %")

                try:
                    link.send(path, progress)
                    sent.add(path)
                    self._tell("state", "")
                except Refused as error:
                    self._tell("state", f"{name} n'est pas partagé : {error}")

    def _fetch(self) -> None:
        with self._link() as link:
            while True:
                self._look.wait(_RETRY if self._wanted else None)
                self._look.clear()
                self._check()
                for name in list(self._wanted):
                    state = link.ask("GET", f"/files/{name}")
                    if not state["whole"]:
                        continue
                    target, size = self._files.folder / name, state["size"]
                    partial = target.with_name(f"{name}.{os.getpid()}")

                    def progress(done: int, size: int = size) -> None:
                        self._check()
                        self._tell(
                            "state", f"Réception d'un média : {done * 100 // max(1, size)} %"
                        )

                    try:
                        link.fetch(f"/files/{name}/content", partial, size, progress)
                        os.replace(partial, target)
                    finally:
                        partial.unlink(missing_ok=True)
                    self._wanted.discard(name)
                    self._tell("state", "")
                    self._tell("arrived", name)

    # --- Actions

    def _listen(self) -> None:
        with self._link() as link:
            while True:
                self._check()
                asked = "&".join(f"{name}={value}" for name, value in self._place.items())
                try:
                    news = link.ask("GET", f"{self._where}?{asked}")
                except Refused as error:
                    if error.status != 404:
                        raise
                    news = {"lost": True}  # absent trop longtemps, ou serveur redémarré
                self._check()
                if news.get("lost"):
                    self._tell("again", self._enter(link))
                    continue
                if news["ops"]:
                    self._tell("ops", [_changed(op, self._local) for op in news["ops"]])
                if news["change"] != self._place["change"]:
                    others = [p for p in news["people"] if p["id"] != self.me]
                    self._tell("people", others)
                self._place = {name: news[name] for name in self._place}

    def _speak(self) -> None:
        with self._link() as link:
            while True:
                first = self._out.get()
                self._check()
                ops = [first]
                while not self._out.empty():
                    ops.append(self._out.get())
                self._check()
                ops = [_changed(op, self._remote) for op in ops if op]
                try:
                    link.ask("POST", self._where, {"ops": ops, "here": self._here})
                except Refused as error:
                    if error.status != 404:  # sinon `_listen` s'en occupe
                        raise

    def show(self, frame: int, view: int) -> None:
        """Dit aux autres où l'on en est."""
        here = {"frame": frame, "view": view}
        if here != self._here:
            self._here = here
            if self._out.empty():
                self._out.put({})

    # --- À appeler depuis le fil de l'interface

    def receive(self, ops: list[Op]) -> bool:
        return self.room.receive(ops)

    def receive_all(self, found: tuple[Project, list[Op], int]) -> None:
        self.room.restart(*found)

    def arrived(self, name: str) -> None:
        """Remplace partout le fichier attendu par celui qui vient d'arriver."""
        old = str(self._files.folder / (COMING + name))
        new = str(self._files.folder / name)

        def change(path: str) -> str:
            return new if path == old else path

        base = from_dict(repath(to_dict(self.room.history.base), change))
        self.room.redone_with(lambda op: _changed(op, change), base)
