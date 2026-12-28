"""Le serveur : HTTP sur TLS, et une courte liste de demandes possibles."""

from __future__ import annotations

import ipaddress
import json
import platform
import re
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .. import __version__
from ..core.model import ProjectError
from . import PORT
from .duties import DUTIES, Duties
from .identity import Authority
from .known import OWN
from .rooms import Rooms
from .store import Busy, Store
from .tasks import Workshop

_LONGEST = 64 << 20  # octets d'une demande, projet compris
_CHUNK = 64 << 20  # octets d'un morceau de fichier
_BLOCK = 1 << 20
_PATIENCE = 60  # secondes avant de raccrocher
_ROOM_NEWS = 15  # de même dans un montage partagé, où rien ne presse tant que rien ne change
_NEWS = 3  # secondes d'attente au plus pour une nouvelle
_SHARED = ipaddress.ip_network("100.64.0.0/10")  # adresses des VPN comme Tailscale


def near(address: str) -> bool:
    """Vrai pour une adresse du réseau local, d'un VPN ou de ce PC."""
    found = ipaddress.ip_address(address.split("%")[0])
    found = getattr(found, "ipv4_mapped", None) or found
    return found.is_private or found.is_loopback or found.is_link_local or (
        found.version == 4 and found in _SHARED
    )  # fmt: skip


def addresses() -> list[str]:
    """Adresses de ce PC sur ses réseaux, la plus utile en premier."""
    found = []
    for target in ("192.168.0.1", "10.0.0.1", "100.100.100.100"):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            try:
                probe.connect((target, 9))  # n'envoie rien : demande seulement le chemin
                found.append(probe.getsockname()[0])
            except OSError:
                pass
    return [a for a in dict.fromkeys(found) if not a.startswith("127.")] or ["127.0.0.1"]


class Host:
    """Un serveur qui tourne. `folder` contient son identité et ce qu'il a reçu."""

    def __init__(self, folder: Path, port: int = PORT, space: int = 100 << 30, far: bool = False):
        self.authority = Authority(folder)
        self.far, self.pairing = far, threading.Lock()
        self.over = False
        context = self.authority.context()
        host = self

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = platform.system() != "Windows"

            def verify_request(self, _request, address) -> bool:
                return host.far or near(address[0])

            def finish_request(self, request, address) -> None:
                # Dans le fil de ce visiteur : une poignée de main lente ne gêne que lui.
                request.settimeout(_PATIENCE)
                try:
                    with context.wrap_socket(request, server_side=True) as safe:
                        _Handler(safe, address, self)
                except OSError:
                    pass  # parti, ou jamais venu pour parler à SimpleCut

            def handle_error(self, _request, _address) -> None:
                pass

        self._server = Server(("0.0.0.0", port), _Handler)
        # Une fois le port obtenu : un autre serveur se sert peut-être déjà de ce dossier.
        self.store = Store(folder / "files", space)
        self.workshop = Workshop(folder / "tasks", self.store)
        self.rooms = Rooms(folder / "rooms")
        self.duties = Duties(folder)
        used = self.store.needed
        self.store.needed = lambda: used() | self.rooms.files()
        self._server.host = self
        self.port = self._server.server_address[1]

    def serve(self) -> None:
        self._server.serve_forever()

    def start(self) -> None:
        threading.Thread(target=self.serve, daemon=True).start()

    def stop(self) -> None:
        self.over = True
        self._server.shutdown()

    def close(self) -> None:
        self.stop()
        self.rooms.close()
        self._server.server_close()
        self.workshop.close()


class _Refused(Exception):
    def __init__(self, status: int, text: str):
        super().__init__(text)
        self.status = status


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version, sys_version = "SimpleCut", ""

    def log_message(self, *_args) -> None:
        pass

    def do_GET(self) -> None:
        self._answer("GET")

    def do_POST(self) -> None:
        self._answer("POST")

    def do_PUT(self) -> None:
        self._answer("PUT")

    def do_DELETE(self) -> None:
        self._answer("DELETE")

    # --- Aiguillage

    def _answer(self, verb: str) -> None:
        if self.server.host.over:
            self.close_connection = True  # l'autre côté cherchera à se reconnecter
            return
        self._left = self._length()
        try:
            where = urlsplit(self.path)
            asked = {name: values[-1] for name, values in parse_qs(where.query).items()}
            if (verb, where.path) == ("POST", "/pair"):
                self._send(self._pair())
                return
            self._owner = self._who()
            for method, pattern, action in _ROUTES:
                if method == verb and (found := re.fullmatch(pattern, where.path)):
                    answer = action(self, *found.groups(), **{"asked": asked})
                    if answer is not None:
                        self._send(answer)
                    return
            raise _Refused(404, "Demande inconnue")
        except _Refused as error:
            self._send({"error": str(error)}, error.status)
        except Busy as error:
            self._send({"error": str(error)}, 409)
        except ProjectError as error:
            self._send({"error": str(error)}, 400)
        except (KeyError, ValueError, TypeError):
            self._send({"error": "Demande mal formée"}, 400)
        except LookupError:
            self._send({"error": "Ce montage n'est plus partagé"}, 404)

    def _who(self) -> str:
        """Numéro du certificat de ce PC, déjà vérifié par TLS."""
        shown = self.connection.getpeercert()
        serial = f"{int(shown['serialNumber'], 16):x}" if shown else ""
        if serial not in self.server.host.authority.clients():
            raise _Refused(403, "Ce PC n'est pas appairé avec ce serveur")
        return serial

    # --- Lecture et réponse

    def _length(self) -> int:
        try:
            return max(0, int(self.headers.get("Content-Length", 0)))
        except ValueError:
            return 0

    def _read(self, count: int) -> bytes:
        block = self.rfile.read(min(count, self._left))
        self._left -= len(block)
        return block

    def _json(self, longest: int = _LONGEST) -> dict:
        if self._left > longest:
            raise _Refused(413, "Demande trop longue")
        found = json.loads(self._read(self._left))
        if not isinstance(found, dict):
            raise ValueError("objet attendu")
        return found

    def _send(self, answer: dict, status: int = 200) -> None:
        # Un PC qui envoie encore n'entendrait pas la réponse : on lit la fin de sa demande.
        while 0 < self._left <= _CHUNK and self._read(_BLOCK):
            pass
        data = json.dumps(answer).encode()
        self.send_response(status)
        if self._left:
            self.send_header("Connection", "close")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    # --- Demandes

    def _pair(self) -> dict:
        asked = self._json(1 << 16)
        with self.server.host.pairing:  # un essai à la fois
            return self.server.host.authority.accept(
                bytes.fromhex(asked["request"]), asked["name"], asked["proof"]
            )

    def _about(self, asked) -> dict:
        return {
            "version": __version__,
            "name": socket.gethostname(),
            "waiting": self.server.host.workshop.waiting,
            "duties": self.server.host.duties.all(),
        }

    def _have(self, name: str, asked) -> dict:
        store = self.server.host.store
        checked = store.checked(name)  # avant : la vérification peut finir entre les deux
        size, whole = store.have(name)
        busy = not whole and checked is None and store.busy_with(name)
        return {
            "size": size, "whole": whole, "busy": busy, "checked": None if whole else checked,
        }  # fmt: skip

    def _expect(self, asked) -> dict:
        self.server.host.store.expect(self._json()["files"])
        return {}

    def _receive(self, name: str, asked) -> dict:
        if self._left > _CHUNK:
            raise _Refused(413, "Morceau trop grand")
        store = self.server.host.store
        store.receive(name, int(asked["offset"]), int(asked["total"]), self._left, self._read)
        return self._have(name, asked)

    def _add(self, kind: str, asked) -> dict:
        return self.server.host.workshop.add(kind, self._json(), self._owner).about()

    def _task(self, number: str):
        task = self.server.host.workshop.get(number, self._owner)
        if task is None:
            raise _Refused(404, "Le serveur ne connaît plus cette tâche")
        return task

    def _news(self, number: str, asked) -> dict:
        known = int(asked.get("known", -1))
        return self.server.host.workshop.news(self._task(number), known, _NEWS)

    def _drop(self, number: str, asked) -> dict:
        self.server.host.workshop.drop(self._task(number))
        return {}

    def _result(self, number: str, index: str, asked) -> None:
        files = self._task(number).files
        try:
            file = open(files[int(index)], "rb")
        except (IndexError, OSError) as error:
            raise _Refused(404, "Résultat inconnu") from error
        # Une tâche dont on rapporte le résultat n'est pas abandonnée.
        self._pour(file, asked, lambda: self.server.host.workshop.get(number, self._owner))

    def _pour(self, file, asked, each=lambda: None) -> None:
        with file:
            size = file.seek(0, 2)
            offset = min(size, max(0, int(asked.get("offset", 0))))
            file.seek(offset)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(size - offset))
            self.end_headers()
            while block := file.read(_BLOCK):
                self.wfile.write(block)
                each()

    # --- Montages partagés

    def _rooms(self, asked) -> dict:
        return {"rooms": self.server.host.rooms.list(self._owner)}

    def _share(self, asked) -> dict:
        body, rooms = self._json(), self.server.host.rooms
        return {"id": rooms.create(body["name"], body["project"], self._owner)}

    def _unshare(self, number: str, asked) -> dict:
        self.server.host.rooms.delete(number, self._owner)
        return {}

    def _enter(self, number: str, person: str, asked) -> dict:
        name = self.server.host.authority.clients()[self._owner]
        name = socket.gethostname() if name == OWN else name
        return self.server.host.rooms.enter(number, person, name)

    def _quit(self, number: str, person: str, asked) -> dict:
        self.server.host.rooms.quit(number, person)
        return {}

    def _act(self, number: str, person: str, asked) -> dict:
        body = self._json()
        return self.server.host.rooms.add(number, person, body["ops"], body.get("here"))

    def _follow(self, number: str, person: str, asked) -> dict:
        known = (int(asked[name]) for name in ("first", "last", "change"))
        return self.server.host.rooms.news(number, person, *known, _ROOM_NEWS)

    def _file(self, name: str, asked) -> None:
        self._pour(open(self.server.host.store.held(name), "rb"), asked)


_ID = r"([0-9a-f]{32})"
_ROUTES = (
    ("GET", "/about", _Handler._about),
    ("POST", "/files", _Handler._expect),
    ("GET", r"/files/([0-9a-z.]{1,80})", _Handler._have),
    ("PUT", r"/files/([0-9a-z.]{1,80})", _Handler._receive),
    ("POST", r"/tasks/([a-z]{1,20})", _Handler._add),
    ("GET", f"/tasks/{_ID}", _Handler._news),
    ("DELETE", f"/tasks/{_ID}", _Handler._drop),
    ("GET", rf"/tasks/{_ID}/([0-9]{{1,7}})", _Handler._result),
    ("GET", r"/files/([0-9a-z.]{1,80})/content", _Handler._file),
    ("GET", "/rooms", _Handler._rooms),
    ("POST", "/rooms", _Handler._share),
    ("DELETE", f"/rooms/{_ID}", _Handler._unshare),
    ("PUT", f"/rooms/{_ID}/{_ID}", _Handler._enter),
    ("DELETE", f"/rooms/{_ID}/{_ID}", _Handler._quit),
    ("POST", f"/rooms/{_ID}/{_ID}", _Handler._act),
    ("GET", f"/rooms/{_ID}/{_ID}", _Handler._follow),
)


def main(arguments: list[str]) -> int:
    """`simplecut serve`."""
    import argparse
    import signal
    import sys

    from ..speech.transcript import data_folder

    parser = argparse.ArgumentParser(prog="simplecut serve")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--data", type=Path, default=data_folder() / "server", help="son dossier")
    parser.add_argument("--space", type=float, default=100, help="place des médias, en Go")
    parser.add_argument(
        "--internet", action="store_true", help="accepter aussi hors du réseau local (déconseillé)"
    )
    parser.add_argument("--pair", action="store_true", help="donner un code, puis s'arrêter là")
    parser.add_argument("--clients", action="store_true", help="lister les PC acceptés")
    parser.add_argument("--forget", metavar="NOM", help="ne plus accepter ce PC")
    parser.add_argument(
        "--duty",
        action="append",
        default=[],
        metavar="TÂCHE=client",
        help=f"qui fait quoi, server ou client, pour {', '.join(DUTIES)}",
    )
    parser.add_argument("--app", action="store_true", help=argparse.SUPPRESS)  # pour l'interface
    options = parser.parse_args(arguments)
    for given in options.duty:
        try:
            Duties(options.data).give(*given.split("=", 1))
        except (ProjectError, TypeError):
            parser.error(f"répartition inconnue : {given}")
    if options.pair or options.clients or options.forget:
        authority = Authority(options.data)
        if options.forget:
            for serial, name in authority.clients().items():
                if options.forget in (name, serial):
                    authority.forget(serial)
        if options.pair:
            print(f"Code d'appairage, valable dix minutes : {authority.new_code()}")
        else:
            for serial, name in authority.clients().items():
                print(f"{name}  {serial}")
        return 0
    try:
        host = Host(options.data, options.port, int(options.space * (1 << 30)), options.internet)
    except OSError as error:
        reason = f"Port {options.port} : {error.strerror}"
        print(json.dumps({"error": reason}) if options.app else reason, flush=True)
        return 1
    spots = [f"{a}:{host.port}" for a in addresses()]
    if options.app:
        print(json.dumps({"addresses": spots}), flush=True)

        def listen() -> None:
            while sys.stdin.read(1):
                pass
            host.stop()  # l'application est fermée

        threading.Thread(target=listen, daemon=True).start()
    else:
        print(f"Serveur prêt : {' ou '.join(spots)}", flush=True)
        if not host.authority.clients():
            code = host.authority.new_code()
            print(f"Code d'appairage, valable dix minutes : {code}", flush=True)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    try:
        host.serve()
    except KeyboardInterrupt:
        pass
    host.workshop.close()
    return 0
