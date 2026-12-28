"""Fait faire une tâche par un serveur, à la place d'un calcul sur ce PC.

Ce processus parle à l'application comme celui qui calculerait sur place : une tâche JSON en
entrée, les mêmes messages en sortie, et les résultats rangés aux mêmes endroits.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.parse
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

from ..core.model import ProjectError, from_dict
from ..export.job import Settings, check, discard, partial_path
from ..media import peaks, proxy
from . import known as book
from . import link as links
from .awake import Awake
from .duties import SERVER
from .store import named
from .tasks import DONE, FAILED, WAITING, repath

Send = Callable[..., None]
_BRIEF = ("follow", "proxy", "peaks", "media")  # se refont ici sans attendre un serveur perdu
_SOON = 20  # secondes à chercher un serveur perdu avant de les refaire ici


class _Stopped(Exception):
    pass


def run_task(kind: str, seen: str, path: str) -> int:
    """Utilisé par l'application. Fermer l'entrée standard annule la tâche, ici et là-bas."""
    channel, last = sys.stdout, None
    sys.stdout = sys.stderr
    lock, stopped = threading.Lock(), threading.Event()

    def send(**message) -> None:
        nonlocal last
        with lock:
            if message != last:
                last = message
                channel.write(json.dumps(message) + "\n")
                channel.flush()

    def listen() -> None:
        while sys.stdin.read(1):
            pass
        stopped.set()

    if sys.stdin:
        threading.Thread(target=listen, daemon=True).start()
    try:
        server = book.find(seen)
        if server is None:
            raise ProjectError("Ce serveur n'est plus dans la liste")
        job = json.loads(Path(path).read_text(encoding="utf-8"))
        try:
            with Awake(), tempfile.TemporaryDirectory(prefix="simplecut-") as folder:
                relay = _Relay(server, send, stopped, Path(folder), kind)
                if relay.duties[kind] == SERVER:
                    _KINDS[kind](relay, job)
                    return 0
        except links.Unreachable:
            if kind not in _BRIEF:
                raise
        return _here(kind, path, job, channel, stopped)
    except _Stopped:
        return 1
    except Exception as error:  # tout doit remonter à l'interface
        send(error=str(error) or type(error).__name__)
        return 1
    return 0


def _here(kind: str, path: str, job: dict, channel, stopped: threading.Event) -> int:
    """Fait la tâche sur ce PC : le serveur la lui laisse, ou ne répond plus."""
    if kind == "media":
        return 1  # rien à calculer : l'envoi se refera plus tard
    process = subprocess.Popen(
        [sys.executable, "-m", "simplecut", f"{kind}-job", path],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        encoding="utf-8",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )

    def watch() -> None:
        stopped.wait()
        process.kill()

    threading.Thread(target=watch, daemon=True).start()
    for line in process.stdout:
        channel.write(line)
        channel.flush()
    code = process.wait()
    if code and kind == "render":
        discard(partial_path(job["output"], Settings(**job["settings"]), process.pid))
    if code and kind == "proxy":
        proxy.place(job["path"]).with_suffix(f".{process.pid}.mp4").unlink(missing_ok=True)
    return code


class _Relay:
    def __init__(self, server, send: Send, stopped: threading.Event, folder: Path, kind: str):
        self.send, self._stopped, self.folder = send, stopped, folder
        insist = {"insist": _SOON} if kind in _BRIEF else {}
        self.link, about = links.patient(server, self._lost, **insist)
        self.duties = about["duties"]

    def _lost(self) -> None:
        self.check()
        self.send(step="lost", index=0, percent=-1)

    def check(self) -> None:
        if self._stopped.is_set():
            raise _Stopped

    def upload(self, paths: list[str]) -> dict[str, str]:
        """Envoie ces fichiers, et donne le nom de chacun sur le serveur."""
        paths = list(dict.fromkeys(paths))
        for path in paths:
            if not os.path.exists(path):
                raise ProjectError(f"Fichier source introuvable : {path}")
        self.send(step="read", index=0, percent=-1)
        sources = {path: self._whole(path) for path in paths}
        sizes = {source: os.path.getsize(source) for source in sources.values()}
        total = sum(sizes.values()) or 1

        def tell(step: str, before: int) -> Callable[..., None]:
            def progress(done: int, _size: int = 0) -> None:
                self.check()
                self.send(step=step, index=0, percent=(before + done) * 100 // total)

            return progress

        # Tout lire d'abord : le serveur dit aussitôt si l'ensemble tiendra sur son disque.
        expected, before = {}, 0
        for source, size in sizes.items():
            digest = links.known_fingerprint(source, tell("read", before))
            expected[named(digest, source)] = size
            before += size
        self.link.ask("POST", "/files", {"files": expected})
        names, before = {}, 0
        for path, source in sources.items():
            self.check()
            check = tell("check", 0)
            names[path] = self.link.send(
                source, tell("send", before), lambda done, size, c=check: c(done * total // size)
            )
            before += sizes[source]
        return names

    def _whole(self, path: str) -> str:
        """Un .gltf cite des fichiers voisins : on les met dedans avant de l'envoyer."""
        if not path.lower().endswith(".gltf"):
            return path
        from base64 import b64encode

        data, near = json.loads(Path(path).read_bytes()), Path(path).resolve().parent
        for one in (*data.get("buffers", ()), *data.get("images", ())):
            uri = one.get("uri", "data:")
            found = (near / urllib.parse.unquote(uri)).resolve()
            if not uri.startswith("data:") and found.is_relative_to(near) and found.exists():
                body = b64encode(found.read_bytes()).decode()
                one["uri"] = f"data:application/octet-stream;base64,{body}"
        made = self.folder / f"{len(list(self.folder.iterdir()))}.gltf"
        made.write_text(json.dumps(data), encoding="utf-8")
        return str(made)

    def run(self, kind: str, asked: dict, take: Callable[[dict, str], None]) -> None:
        """Fait faire la tâche, puis `take` rapporte ses résultats."""
        for attempt in range(3):
            key = {"key": secrets.token_hex(16)}
            number = self.link.ask("POST", f"/tasks/{kind}", asked | key)["id"]
            try:
                about = self._follow(number)
                if about["state"] == FAILED:
                    raise ProjectError(about["message"]["error"])
                take(about, f"/tasks/{number}")
                return
            except links.Refused as error:
                if error.status != 404 or attempt == 2:  # 404 : le serveur a redémarré
                    raise
            finally:
                self._forget(number)

    def _follow(self, number: str) -> dict:
        known = -1
        while True:
            self.check()
            about = self.link.ask("GET", f"/tasks/{number}?known={known}")
            known = about["version"]
            if about["state"] in (DONE, FAILED):
                return about
            if about["state"] == WAITING:
                self.send(step="queue", index=0, percent=-1, ahead=about["ahead"])
            elif about["message"]:
                self.send(**about["message"])

    def _forget(self, number: str) -> None:
        try:
            with links.Link(self.link.server) as other:
                other.ask("DELETE", f"/tasks/{number}")
        except ProjectError:
            pass  # le serveur s'en chargera

    def fetch(self, where: str, files: list[dict], targets: list[Path]) -> None:
        total, before = sum(f["size"] for f in files) or 1, 0
        for index, (file, target) in enumerate(zip(files, targets, strict=True)):

            def progress(done: int, before: int = before) -> None:
                self.check()
                self.send(step="fetch", index=0, percent=(before + done) * 100 // total)

            self.link.fetch(f"{where}/{index}", target, file["size"], progress)
            before += file["size"]


def _render(relay: _Relay, job: dict) -> None:
    from ..media import fonts, title

    settings, output = Settings(**job["settings"]), Path(job["output"])
    check(from_dict(job["project"]), output, settings.kind)
    # Un média qui ne sert nulle part n'a pas à partir.
    project = json.loads(json.dumps(job["project"]))
    clips = [c for s in project["sequences"] for c in s["clips"]]
    used = {i for c in clips for i in (c["media_id"], c.get("fill", 0))}
    for media in project["media"]:
        if media["id"] not in used:
            media["path"] = ""
    paths: list[str] = []
    repath(project, lambda path: paths.append(path) or path)
    titles = [c["title"] for s in project["sequences"] for c in s["clips"] if c.get("title")]
    families = sorted({t["font"] for t in titles if t.get("font")})
    letters = []
    if families:
        title.prepare()
        letters = fonts.files_of(families)
    names = relay.upload(paths + letters)
    asked = {
        "project": repath(project, names.__getitem__),
        "settings": job["settings"],
        "fonts": [names[path] for path in letters],
        "families": families,
    }

    def take(about: dict, where: str) -> None:
        files = about["files"]
        partial = Path(partial_path(str(output), settings, os.getpid()))
        try:
            if settings.folder:
                folder = output.with_suffix("")
                if folder.exists() and any(folder.iterdir()):
                    raise ProjectError(f"Le dossier « {folder.name} » n'est pas vide")
                partial.mkdir()
                ends = [f["name"].removeprefix("rendu") for f in files]
                if any("/" in end or "\\" in end for end in ends):
                    raise ProjectError("Réponse inattendue du serveur")
                relay.fetch(where, files, [partial / (folder.name + end) for end in ends])
                if folder.exists():
                    folder.rmdir()
                os.replace(partial, folder)
                made = folder
            else:
                relay.fetch(where, files, [partial])
                os.replace(partial, output)
                made = output
        finally:
            if partial.is_dir():
                shutil.rmtree(partial, ignore_errors=True)
            else:
                partial.unlink(missing_ok=True)
        relay.send(result={"output": str(made)} | about["message"]["result"])

    relay.run("render", asked, take)


def _bring(relay: _Relay, where: str, files: list[dict], targets: list[Path]) -> None:
    """Rapporte des fichiers à leur place définitive, chacun d'un seul coup."""
    partials = [t.with_name(f"{t.stem}.{os.getpid()}{t.suffix}") for t in targets]
    try:
        for target in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
        relay.fetch(where, files, partials)
        for partial, target in zip(partials, targets, strict=True):
            os.replace(partial, target)
    finally:
        for partial in partials:
            partial.unlink(missing_ok=True)


def _isolate(relay: _Relay, job: dict) -> None:
    from ..matting import subject

    names = relay.upload([one["path"] for one in job["files"]])
    files = [{"path": names[one["path"]], "spans": one["spans"]} for one in job["files"]]
    targets = [
        subject.place(
            one["path"], [(Fraction(a), Fraction(b)) for a, b in one["spans"]], job["model"]
        )
        for one in job["files"]
    ]

    def take(about: dict, where: str) -> None:
        _bring(relay, where, about["files"], targets)
        paths = [one["path"] for one in job["files"]]
        relay.send(masks=dict(zip(paths, map(str, targets), strict=True)))

    relay.run("subject", job | {"files": files}, take)


def _fill(relay: _Relay, job: dict) -> None:
    from ..media import between

    names = relay.upload([p for one in job["files"] for p in (one["path"], one["mask"]) if p])
    names[""] = ""
    files = [one | {key: names[one[key]] for key in ("path", "mask")} for one in job["files"]]
    targets = [between.places(one) for one in job["files"]]

    def take(about: dict, where: str) -> None:
        _bring(relay, where, about["files"], [path for pair in targets for path in pair])
        relay.send(made=[[*map(str, pair), ""][:2] for pair in targets])

    relay.run("between", job | {"files": files}, take)


def _listen(relay: _Relay, job: dict) -> None:
    from ..speech import transcript

    # Seul le son part, tel que le modèle l'écoute : il pèse cent fois moins que la vidéo.
    relay.send(step="read", index=0, percent=-1)
    sounds = []
    for index, path in enumerate(job["files"]):
        relay.check()
        sounds.append(str(relay.folder / f"{index}.flac"))
        _write_sound(transcript.listen(path), sounds[-1])
    names = relay.upload(sounds)
    targets = [transcript.place(p, job["model"], job["language"]) for p in job["files"]]

    def take(about: dict, where: str) -> None:
        _bring(relay, where, about["files"], targets)
        relay.send(done=True)

    # Deux fichiers au son identique n'arrivent qu'une fois là-bas.
    relay.run("speech", job | {"files": [names[sound] for sound in sounds]}, take)


def _write_sound(sound, path: str) -> None:
    import av
    import numpy as np

    with av.open(path, "w", format="flac") as container:
        stream = container.add_stream("flac", rate=16000, layout="mono")
        whole = (np.clip(sound, -1, 1) * 32767).astype(np.int16)
        for start in range(0, len(whole), 4096):
            block = av.AudioFrame.from_ndarray(whole[None, start : start + 4096], "s16", "mono")
            block.sample_rate, block.pts = 16000, start
            container.mux(stream.encode(block))
        container.mux(stream.encode(None))


def _follow(relay: _Relay, job: dict) -> None:
    project, wanted = json.loads(json.dumps(job["project"])), job["wanted"]
    clips = [c for s in project["sequences"] for c in s["clips"] if c["id"] == wanted["clip"]]
    source = next(m["path"] for m in project["media"] if m["id"] == clips[0]["media_id"])
    names = relay.upload([source])
    # Seul l'élément cherché compte : les autres fichiers du montage restent ici.
    asked = {"project": repath(project, lambda path: names.get(path, "")), "wanted": wanted}
    relay.run("follow", asked, lambda about, _where: relay.send(**about["message"]))


def _lighten(relay: _Relay, job: dict) -> None:
    names, target = relay.upload([job["path"]]), proxy.place(job["path"])

    def take(about: dict, where: str) -> None:
        # La description en dernier : sans elle, la copie n'est pas encore bonne à lire.
        _bring(relay, where, about["files"], [target, target.with_suffix(".json")])
        relay.send(proxy=str(target))

    relay.run("proxy", {"path": names[job["path"]], "seconds": job["seconds"]}, take)


def _draw(relay: _Relay, job: dict) -> None:
    names = relay.upload([job["path"]])

    def take(about: dict, where: str) -> None:
        _bring(relay, where, about["files"], [peaks.place(job["path"])])
        relay.send(peaks=True)

    relay.run("peaks", {"path": names[job["path"]]}, take)


def _give(relay: _Relay, job: dict) -> None:
    """Envoie des médias d'avance, pour que les calculs à venir commencent aussitôt."""
    for path in job["files"]:
        if os.path.exists(path):
            relay.send(file=path)
            relay.upload([path])
            relay.send(sent=path)


_KINDS = {
    "render": _render, "subject": _isolate, "speech": _listen, "between": _fill, "follow": _follow,
    "proxy": _lighten, "peaks": _draw, "media": _give,
}  # fmt: skip
