"""Fichiers reçus par un serveur, nommés d'après leur contenu : jamais envoyés deux fois."""

from __future__ import annotations

import errno
import hashlib
import os
import re
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..core.model import ProjectError

_NAME = re.compile(r"[0-9a-f]{64}(\.[a-z0-9]{1,8})?")
_BLOCK = 1 << 20
_SOON = 10  # secondes d'attente de la vérification d'un fichier avant de répondre sans elle
_QUIET = 120  # secondes sans rien recevoir avant de croire un envoi fini
_MARGIN = 2 << 30  # octets toujours laissés libres sur le disque
_FRESH = 3600  # secondes pendant lesquelles un fichier tout juste servi reste, quoi qu'il arrive


def fingerprint_of(path: str | Path, progress=lambda done: None) -> str:
    found, done = hashlib.sha256(), 0
    with open(path, "rb") as file:
        while block := file.read(_BLOCK):
            found.update(block)
            done += len(block)
            progress(done)
    return found.hexdigest()


def named(digest: str, path: str) -> str:
    """Nom d'un fichier de ce contenu. Son extension compte pour certains formats."""
    ending = os.path.splitext(path)[1].lower()
    name = digest + ending
    return name if _NAME.fullmatch(name) else digest


@dataclass
class _Expected:
    """Fichiers d'un envoi en cours, qu'aucune tâche ne demande encore."""

    names: set[str]
    seen: float


class Busy(ProjectError):
    """Un autre envoi du même fichier est en train d'en donner un morceau."""


class Store:
    def __init__(self, folder: Path, space: int):
        self._folder, self._space = folder, space  # octets
        self._lock = threading.Lock()
        self._writing: set[str] = set()
        self._checking: dict[str, int] = {}  # fichiers reçus en entier, et octets déjà vérifiés
        self._damaged: set[str] = set()
        self._expected: list[_Expected] = []
        self.needed: Callable[[], set[str]] = set  # fichiers dont une tâche va se servir
        folder.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        """Où est ce fichier. Un nom qui n'est pas une empreinte est refusé."""
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ProjectError("Nom de fichier refusé")
        return self._folder / name

    def held(self, name: str) -> Path:
        """Un fichier complet, dont on va se servir."""
        path = self.path(name)
        if not path.exists():
            raise ProjectError("Un média n'est pas arrivé jusqu'au serveur")
        # Seule la date de lecture change : celle d'écriture fait partie de ce que l'on a calculé.
        os.utime(path, ns=(time.time_ns(), path.stat().st_mtime_ns))
        return path

    def expect(self, files: dict[str, int]) -> None:
        """Annonce un envoi : ces fichiers, et leur taille, restent là tant qu'il avance. Refuse
        tout de suite ce qui ne tiendra pas sur le disque."""
        missing = sum(max(0, int(size) - self.have(name)[0]) for name, size in files.items())
        now = time.monotonic()
        with self._lock:
            self._expected = [e for e in self._expected if now - e.seen < _FRESH]
            self._expected.append(_Expected(set(files), now))
        try:
            self._make_room(missing)
        except ProjectError:
            with self._lock:
                self._expected.pop()
            raise

    @property
    def busy(self) -> bool:
        """Vrai pendant un envoi annoncé et la vérification qui le suit."""
        with self._lock:
            now = time.monotonic()
            return bool(self._checking) or any(now - e.seen < _QUIET for e in self._expected)

    def checked(self, name: str) -> int | None:
        """Octets déjà vérifiés d'un fichier qui vient d'arriver, ou None s'il ne l'est pas."""
        with self._lock:
            return self._checking.get(name)

    def busy_with(self, name: str) -> bool:
        """Vrai si un PC est en train d'en envoyer un morceau."""
        with self._lock:
            return name in self._writing

    def have(self, name: str) -> tuple[int, bool]:
        """Octets déjà reçus, et s'il est complet."""
        path = self.path(name)
        self._complain(name)
        for one, whole in ((path, True), (self._partial(path), False)):
            if one.exists():
                return one.stat().st_size, whole
        return 0, False

    def _complain(self, name: str) -> None:
        with self._lock:
            if name in self._damaged:
                self._damaged.discard(name)
                raise ProjectError("Fichier abîmé pendant l'envoi")

    def _partial(self, path: Path) -> Path:
        return path.with_name(path.name + ".partial")

    def receive(self, name: str, offset: int, total: int, length: int, read) -> None:
        """Ajoute un morceau. Le dernier fait vérifier le tout, à part si c'est long."""
        path, check = self.path(name), None
        with self._lock:
            for one in self._expected:
                if name in one.names:
                    one.seen = time.monotonic()
            if name in self._writing:
                raise Busy("Ce fichier est déjà en cours d'envoi")
            self._writing.add(name)
        try:
            if path.exists():
                _skip(length, read)
                return
            partial = self._partial(path)
            size = partial.stat().st_size if partial.exists() else 0
            if offset != size or length < 0 or offset + length > total:
                raise ProjectError("Morceau de fichier inattendu")
            self._make_room(length)
            with open(partial, "ab") as file:
                while length:
                    block = read(min(length, _BLOCK))
                    if not block:
                        raise ConnectionError("envoi interrompu")
                    try:
                        file.write(block)
                        file.flush()
                    except OSError as error:
                        if error.errno == errno.ENOSPC:
                            raise ProjectError("Le disque du serveur est plein") from error
                        raise
                    length -= len(block)
            if partial.stat().st_size == total:
                self._checking[name] = 0
                check = threading.Thread(target=self._check, args=(name,), daemon=True)
                check.start()
        finally:
            if check is None:
                with self._lock:
                    self._writing.discard(name)
        if check is not None:
            check.join(_SOON)
            self._complain(name)

    def _check(self, name: str) -> None:
        """Vérifie un fichier reçu en entier. En lire des centaines de Go prend des minutes."""
        path = self.path(name)
        partial = self._partial(path)

        def progress(done: int) -> None:
            self._checking[name] = done

        good = False
        try:
            good = fingerprint_of(partial, progress) == name[:64]
            if good:
                os.replace(partial, path)
            else:
                partial.unlink()
        except OSError:
            good = False
        finally:
            with self._lock:
                if not good:
                    self._damaged.add(name)
                self._checking.pop(name, None)
                self._writing.discard(name)

    def _make_room(self, wanted: int) -> None:
        """Efface ce qui n'a pas servi depuis le plus longtemps, si la place manque. Un montage
        plus gros que la place réservée la dépasse, tant que le disque le permet."""
        needed, now = self.needed(), time.monotonic()
        with self._lock:
            for one in self._expected:
                if now - one.seen < _FRESH:
                    needed = needed | one.names
            files = [(f, f.stat()) for f in self._folder.iterdir() if f.is_file()]
            used = sum(s.st_size for _f, s in files)
            for file, state in sorted(files, key=lambda f: _last_use(f[1])):
                if used + wanted <= self._space:
                    return
                name = file.name.removesuffix(".partial")
                recent = time.time() - _last_use(state) < _FRESH
                if name in self._writing or name in needed or recent:
                    continue
                try:
                    file.unlink()
                    used -= state.st_size
                except OSError:
                    pass  # encore ouvert par une tâche
        free = shutil.disk_usage(self._folder).free - _MARGIN
        if wanted > max(0, free):
            raise ProjectError(
                f"Le disque du serveur n'a pas assez de place : il faut {wanted / 1e9:.1f} Go, "
                f"et il en reste {max(0, free) / 1e9:.1f}"
            )


def _last_use(state: os.stat_result) -> float:
    return max(state.st_atime, state.st_mtime)


def _skip(length: int, read) -> None:
    while length and (block := read(min(length, _BLOCK))):
        length -= len(block)
