"""Le lien d'un PC vers ses serveurs : appairage, demandes, envois et reprises."""

from __future__ import annotations

import http.client
import json
import os
import socket
import ssl
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import replace
from pathlib import Path

from .. import __version__
from ..core.model import ProjectError
from . import PORT, identity
from .known import OWN, Server, folder, keep, servers
from .store import fingerprint_of, named

_PIECE = 16 << 20  # octets envoyés d'un coup
_BLOCK = 1 << 20
_GLANCE = 4  # secondes pour savoir si un serveur est là
_PATIENCE = 30
_FIRST = 10  # de même, tant qu'il n'a pas répondu une première fois
_INSISTS = 4 * 3600  # secondes à chercher un serveur qui ne répond plus, pendant une tâche
_keeping = threading.Lock()  # une seule tâche à la fois note les empreintes


Progress = Callable[[int, int], None]


def _quiet(_done: int, _total: int) -> None:
    pass


def split(address: str) -> tuple[str, int]:
    """Hôte et port d'une adresse tapée à la main."""
    text = address.strip().removeprefix("https://").strip("/")
    host, colon, port = text.rpartition(":")
    if not colon or "]" in port or ":" in host.strip("[]") and not host.endswith("]"):
        host, port = text, str(PORT)  # sans port, ou une adresse IPv6 seule
    host = host.strip("[]")
    if not host or not port.isdigit() or not 0 < int(port) < 65536:
        raise ProjectError("Adresse attendue : 192.168.1.20 ou nom-du-pc:7420")
    return host, int(port)


def pair(address: str, code: str, name: str = "") -> Server:
    """Fait accepter ce PC par un serveur, avec le code qu'il affiche."""
    host, port = split(address)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    # Le serveur est encore inconnu : c'est le code qui prouve que c'est le bon.
    context.check_hostname, context.verify_mode = False, ssl.CERT_NONE
    key = identity.new_key()
    asked = identity.request(key, name or socket.gethostname())
    line = http.client.HTTPSConnection(host, port, timeout=_PATIENCE, context=context)
    try:
        line.connect()
        seen = identity.fingerprint(line.sock.getpeercert(True))
        body = {"request": asked.hex(), "name": name or socket.gethostname()}
        body["proof"] = identity.proof(code, "client", seen, asked)
        found = _asked(line, "POST", "/pair", json.dumps(body).encode())
        cert, ca = found["cert"].encode(), found["ca"].encode()
        if found["proof"] != identity.proof(code, "server", seen, asked, cert, ca):
            raise ProjectError("Ce serveur n'est pas celui qui a donné le code")
    except (OSError, http.client.HTTPException) as error:
        raise ProjectError(unreachable(address, error)) from error
    finally:
        line.close()
    shown = f"[{host}]" if ":" in host else host
    server = Server(seen, host, f"{shown}:{port}")
    identity.write_secret(server.folder / "ca.pem", ca)
    identity.write_secret(server.folder / "pc.pem", cert + identity.key_bytes(key))
    with Link(server) as link:
        server = Server(seen, str(link.ask("GET", "/about")["name"])[:64] or host, server.address)
    keep([*(s for s in servers() if s.seen != seen), server])
    return server


def move(address: str) -> Server:
    """Retrouve à cette adresse un serveur déjà appairé, et la retient. Son certificat suffit."""
    host, port = split(address)
    place = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    known, silence = servers(), None
    for server in known:
        moved = replace(server, address=place)
        try:
            with Link(moved, timeout=_GLANCE) as link:
                link.ask("GET", "/about")
        except Unreachable as error:
            silence = error
            break  # personne n'y répond : inutile d'essayer pour les autres
        except ProjectError:
            continue
        keep([moved if s.seen == moved.seen else s for s in known])
        return moved
    if silence:
        raise silence
    raise ProjectError("Premier ajout de ce serveur : saisir aussi le code qu'il affiche")


def state(server: Server) -> tuple[bool, str]:
    """Si ce serveur peut servir maintenant, et ce qu'il faut en dire."""
    try:
        with Link(server, timeout=_GLANCE) as link:
            link.check()
    except Unreachable:
        return False, "Injoignable"
    except OtherVersion as error:
        return False, f"Version {error.version}, à mettre à jour"
    except ProjectError:
        return False, "Appairage à refaire"
    return True, "En ligne"


def unreachable(address: str, error: Exception) -> str:
    if _refused(error):
        return "Le serveur ne reconnaît plus ce PC, ou l'inverse : refaire l'appairage"
    if isinstance(error, ConnectionRefusedError):
        return f"Aucun serveur SimpleCut ne tourne à l'adresse {address}"
    return f"Serveur injoignable : {address}"


def own(authority: identity.Authority, port: int) -> Server:
    """Accès de ce PC au serveur qu'il prête lui-même. Il n'est pas dans la liste des autres."""
    server = Server(authority.seen, OWN, f"127.0.0.1:{port}")
    if OWN not in authority.clients().values() or not (server.folder / "pc.pem").exists():
        key = identity.new_key()
        cert, ca = authority.sign(identity.request(key, OWN), OWN)
        identity.write_secret(server.folder / "ca.pem", ca)
        identity.write_secret(server.folder / "pc.pem", cert + identity.key_bytes(key))
    return server


def _refused(error: Exception) -> bool:
    """Vrai si les certificats ne vont pas ensemble : insister ne servirait à rien."""
    return isinstance(error, ssl.SSLError) and not isinstance(error, ssl.SSLEOFError)


class Unreachable(ProjectError):
    """Personne ne répond à cette adresse."""


class OtherVersion(ProjectError):
    def __init__(self, version: str):
        super().__init__(
            f"Le serveur a la version {version} de SimpleCut, et ce PC la version "
            f"{__version__} : mettre la même des deux côtés"
        )
        self.version = version


class Refused(ProjectError):
    """Le serveur a répondu non."""

    def __init__(self, text: str, status: int):
        super().__init__(text)
        self.status = status


def _asked(line, verb: str, path: str, body=None) -> dict:
    line.request(verb, path, body, {"Content-Type": "application/json"})
    answer = line.getresponse()
    data = answer.read()
    try:
        found = json.loads(data)
    except ValueError as error:
        raise http.client.HTTPException("réponse illisible") from error
    if answer.status != 200:
        raise Refused(str(found.get("error", answer.status)), answer.status)
    return found


class Link:
    """Une connexion à un serveur, qui se rouvre toute seule."""

    def __init__(
        self,
        server: Server,
        patience: float = 0,
        lost: Callable[[], None] = lambda: None,
        timeout: float = _PATIENCE,
    ):
        """`patience` : temps, en secondes, pendant lequel insister s'il ne répond plus. `lost`
        est appelé à chaque nouvel essai."""
        self.server, self._patience, self._lost = server, patience, lost
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.minimum_version = ssl.TLSVersion.TLSv1_3
        context.check_hostname = False  # l'adresse peut changer, pas l'empreinte
        try:
            context.load_verify_locations(server.folder / "ca.pem")
            context.load_cert_chain(server.folder / "pc.pem")
        except OSError as error:
            raise ProjectError("L'appairage avec ce serveur est à refaire") from error
        host, port = split(server.address)
        self._line = http.client.HTTPSConnection(host, port, timeout=timeout, context=context)

    def __enter__(self) -> Link:
        return self

    def __exit__(self, *_args) -> None:
        self._line.close()

    def _open(self) -> None:
        if self._line.sock is None:
            self._line.connect()
            if identity.fingerprint(self._line.sock.getpeercert(True)) != self.server.seen:
                self._line.close()
                raise ProjectError("Un autre serveur répond à cette adresse")

    def _insist(self, action: Callable[[], dict | None]):
        """Fait une demande, et la refait si la connexion tombe."""
        waited, pause, again = 0.0, 0.5, True
        while True:
            began = time.monotonic()
            try:
                self._open()
                return action()
            except (OSError, http.client.HTTPException) as error:
                self._line.close()
                if again and not _refused(
                    error
                ):  # la ligne a pu être fermée parce qu'elle ne servait plus
                    again = False
                    continue
                # Une veille de ce PC au milieu d'un essai ne compte pas comme de l'attente.
                waited += min(time.monotonic() - began, _PATIENCE) + pause
                if waited > self._patience or _refused(error):
                    kind = ProjectError if _refused(error) else Unreachable
                    raise kind(unreachable(self.server.address, error)) from error
                self._lost()
                time.sleep(pause)
                pause = min(8.0, pause * 2)

    def ask(self, verb: str, path: str, body: dict | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode()
        return self._insist(lambda: _asked(self._line, verb, path, data))

    def check(self) -> dict:
        """Dit ce que fait le serveur, et refuse s'il n'a pas la même version."""
        about = self.ask("GET", "/about")
        if about["version"] != __version__:
            raise OtherVersion(about["version"])
        return about

    def send(self, path: str, progress: Progress = _quiet, checking: Progress = _quiet) -> str:
        """Envoie un fichier, sauf ce que le serveur en a déjà, et dit son nom là-bas. `checking`
        suit la vérification d'un gros fichier par le serveur."""
        name = named(known_fingerprint(path), path)
        total = os.path.getsize(path)
        with open(path, "rb") as file:
            while True:
                state = self.ask("GET", f"/files/{name}")
                if state["whole"]:
                    progress(total, total)
                    return name
                if state["checked"] is not None:  # tout est arrivé, il le relit
                    checking(state["checked"], total)
                    time.sleep(0.5)
                    continue
                offset = state["size"]
                if state["busy"]:  # une autre tâche envoie le même fichier : la laisser faire
                    progress(offset, total)
                    time.sleep(0.5)
                    continue
                file.seek(offset)
                piece = file.read(_PIECE)
                if not piece and offset < total:
                    raise ProjectError(f"Fichier modifié pendant l'envoi : {path}")
                where = f"/files/{name}?offset={offset}&total={total}"
                try:
                    self._insist(lambda p=piece, w=where: _asked(self._line, "PUT", w, p))
                except Refused as error:
                    if error.status == 409:  # le même envoi vient de commencer ailleurs
                        continue
                    # Le morceau est peut-être arrivé juste avant une coupure : on redemande.
                    state = self.ask("GET", f"/files/{name}")
                    if state["size"] == offset and state["checked"] is None:
                        raise error
                progress(offset + len(piece), total)

    def fetch(self, path: str, target: Path, size: int, progress=lambda done: None) -> None:
        """Rapporte un résultat. Après une coupure, reprend où il en était."""

        def follow() -> None:
            with open(target, "ab") as file:
                offset = file.tell()
                if offset >= size and size:
                    return
                self._line.request("GET", f"{path}?offset={offset}")
                answer = self._line.getresponse()
                if answer.status != 200:
                    raise Refused(json.loads(answer.read())["error"], answer.status)
                while block := answer.read(_BLOCK):
                    file.write(block)
                    offset += len(block)
                    progress(offset)
                if offset != size:
                    raise ConnectionError("réponse coupée")

        target.unlink(missing_ok=True)
        self._insist(follow)


def known_fingerprint(path: str, progress: Callable[[int], None] = lambda done: None) -> str:
    """Empreinte d'un fichier, gardée tant qu'il ne change pas : la calculer lit tout."""
    path, state = os.path.abspath(path), os.stat(path)
    kept = folder() / "fingerprints.json"

    def read() -> dict:
        try:
            return json.loads(kept.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    known = read()
    now = [state.st_size, state.st_mtime_ns]
    if path in known and known[path][:2] == now:
        return known[path][2]
    digest = fingerprint_of(path, progress)
    with _keeping:
        known = read()  # d'autres tâches ont pu y écrire pendant cette longue lecture
        known.pop(path, None)
        known = dict(list(known.items())[-20000:]) | {path: [*now, digest]}
        with suppress(OSError):  # sans cette note, l'empreinte sera seulement recalculée
            identity.write_secret(kept, json.dumps(known).encode())
    return digest


def patient(server: Server, lost: Callable[[], None], insist: float = _INSISTS):
    """Lien pour une tâche, et ce que le serveur dit de lui. Le lien n'insiste que si le serveur a
    répondu une première fois."""
    with Link(server, min(_FIRST, insist), lost) as first:
        about = first.check()
    return Link(server, insist, lost), about
