"""Tâches qu'un serveur sait faire, et rien d'autre. Chacune tourne dans son propre processus."""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from ..core.made import is_made
from ..core.model import ProjectError, from_dict
from ..export.job import JOB_VERSION, Settings
from ..matting import engine as matting
from ..matting import subject
from ..media import between
from ..media.fonts import EXTENSIONS
from ..motion.follow import Request
from ..speech import transcript as speech
from .awake import Awake
from .store import Store

WAITING, RUNNING, DONE, FAILED = "waiting", "running", "done", "failed"
_ABANDONED = 4 * 3600  # secondes sans nouvelles d'un PC avant d'arrêter sa tâche
_ROUND = 5  # secondes entre deux tours de surveillance


def repath(project: dict, change: Callable[[str], str]) -> dict:
    """Copie d'un projet, en dictionnaire, dont chaque chemin de fichier passe par `change`."""
    project = json.loads(json.dumps(project))
    for media in project["media"]:
        if media["path"] and not is_made(media["path"]):
            media["path"] = change(media["path"])
    for sequence in project["sequences"]:
        strips = sequence.get("master"), *(track.get("strip") for track in sequence["tracks"])
        for sound in (s for strip in strips for s in (strip or {}).get("sounds", ())):
            if sound.get("file"):
                sound["file"] = change(sound["file"])
        for clip in sequence["clips"]:
            look = clip.get("look") or {}
            for name in ("subject", "between"):
                if look.get(name):
                    look[name] = change(look[name])
            for grade in (look, *look.get("zones", ()), *look.get("nodes", ())):
                if grade.get("lut"):
                    grade["lut"] = change(grade["lut"])
            for sound in look.get("sounds", ()):
                if sound.get("file"):
                    sound["file"] = change(sound["file"])
    return project


@dataclass
class _Plan:
    """Comment faire une tâche, et où est ce qu'elle donne."""

    command: str
    job: dict
    results: Callable[[dict], list[Path]]  # à partir de son dernier message
    names: dict[str, str] = field(default_factory=dict)  # fichier du serveur, nom pour le PC


Hold = Callable[[str], Path]  # un fichier reçu, à garder tant que la tâche existe


def _render(asked: dict, folder: Path, hold: Hold) -> _Plan:
    settings = Settings(**asked["settings"])
    project = repath(asked["project"], lambda name: str(hold(name)))
    from_dict(project)  # refuse tout de suite un projet invalide
    for number, name in enumerate(asked.get("fonts", ())):
        source = hold(name)
        if source.suffix not in EXTENSIONS:
            raise ProjectError("Police refusée")
        (folder / "fonts").mkdir(exist_ok=True)
        shutil.copyfile(source, folder / "fonts" / f"{number}{source.suffix}")
    (folder / "out").mkdir()
    output = folder / "out" / f"rendu.{settings.kind.extension}"
    job = {"version": JOB_VERSION, "project": project, "output": str(output)}
    job |= {"settings": asked["settings"], "families": [str(f) for f in asked["families"]]}

    def results(_message: dict) -> list[Path]:
        return sorted(p for p in (folder / "out").rglob("*") if p.is_file())

    return _Plan("render-job", job, results)


def _isolate(asked: dict, _folder: Path, hold: Hold) -> _Plan:
    files, names = [], {}
    for one in asked["files"]:
        path = str(hold(one["path"]))
        spans = [[str(Fraction(a)), str(Fraction(b))] for a, b in one["spans"]]
        files.append({"path": path, "spans": spans})
        names[path] = one["path"]
    if asked["model"] not in matting.MODELS or asked["device"] not in ("auto", "cpu"):
        raise ProjectError("Réglage de détourage inconnu")
    job = {"files": files, "model": asked["model"], "device": asked["device"]}

    def results(_message: dict) -> list[Path]:
        found = []
        for one in files:
            spans = [(Fraction(a), Fraction(b)) for a, b in one["spans"]]
            found.append(subject.place(one["path"], spans, asked["model"]))
        return found

    return _Plan("subject-job", job, results, names)


def _fill(asked: dict, _folder: Path, hold: Hold) -> _Plan:
    files, names = [], {}
    for one in asked["files"]:
        paths = {key: str(hold(one[key])) if one[key] else "" for key in ("path", "mask")}
        names |= {path: one[key] for key, path in paths.items() if path}
        files.append(paths | {"times": [[str(t) for t in run] for run in one["times"]]})
        between.passages_of(files[-1])  # refuse tout de suite des instants invalides
    if asked["device"] not in ("auto", "cpu"):
        raise ProjectError("Réglage inconnu")

    def results(_message: dict) -> list[Path]:
        return [path for one in files for path in between.places(one)]

    return _Plan("between-job", {"files": files, "device": asked["device"]}, results, names)


def _listen(asked: dict, _folder: Path, hold: Hold) -> _Plan:
    model, language = asked["model"], asked["language"]
    if model not in speech.MODELS or language not in speech.LANGUAGES:
        raise ProjectError("Réglage de transcription inconnu")
    if asked["device"] not in ("auto", "cpu"):
        raise ProjectError("Réglage de transcription inconnu")
    files = [str(hold(name)) for name in asked["files"]]
    names = dict(zip(files, asked["files"], strict=True))
    job = {"files": files, "model": model, "language": language, "device": asked["device"]}

    def results(_message: dict) -> list[Path]:
        return [speech.place(path, model, language) for path in files]

    return _Plan("speech-job", job, results, names)


def _follow(asked: dict, _folder: Path, hold: Hold) -> _Plan:
    project = repath(asked["project"], lambda name: str(hold(name)))
    from_dict(project)
    wanted = {field: asked["wanted"][field] for field in Request.__dataclass_fields__}
    return _Plan("follow-job", {"project": project, "wanted": wanted}, lambda _message: [])


def _lighten(asked: dict, folder: Path, hold: Hold) -> _Plan:
    path, target = str(hold(asked["path"])), folder / "proxy.mp4"
    job = {"path": path, "seconds": str(Fraction(asked["seconds"])), "target": str(target)}
    made = [target, target.with_suffix(".json")]
    return _Plan("proxy-job", job, lambda _message: made, {path: asked["path"]})


def _draw(asked: dict, folder: Path, hold: Hold) -> _Plan:
    path, target = str(hold(asked["path"])), folder / "peaks.npy"
    job = {"path": path, "target": str(target)}
    return _Plan("peaks-job", job, lambda _message: [target], {path: asked["path"]})


_KINDS = {
    "render": _render, "subject": _isolate, "speech": _listen,
    "between": _fill, "follow": _follow, "proxy": _lighten, "peaks": _draw,
}  # fmt: skip
# Deux files : un suivi demandé à l'instant n'attend pas la fin d'un export.
_LANES = (("render", "subject", "between", "speech"), ("follow", "proxy", "peaks"))


def _lane(kind: str) -> int:
    return next(i for i, kinds in enumerate(_LANES) if kind in kinds)


class Task:
    def __init__(self, kind: str, owner: str, folder: Path, plan: _Plan, inputs: set[str]):
        self.id, self.kind, self.owner = folder.name, kind, owner
        self.folder, self.plan, self.inputs = folder, plan, inputs
        self.key = ""  # donnée par le PC : la même demande, reçue deux fois, ne fait qu'une tâche
        self.state, self.message, self.files = WAITING, {}, []
        self.version = 0  # change à chaque nouvelle
        self.seen = time.monotonic()
        self.process: subprocess.Popen | None = None

    def about(self) -> dict:
        files = [{"name": path.name, "size": path.stat().st_size} for path in self.files]
        return {
            "id": self.id, "state": self.state, "version": self.version,
            "message": self.message, "files": files,
        }  # fmt: skip


class Workshop:
    """Fait les tâches, une seule à la fois dans chaque file."""

    def __init__(self, folder: Path, store: Store):
        self._folder, self._store = folder, store
        shutil.rmtree(folder, ignore_errors=True)  # celles d'un serveur arrêté sont perdues
        folder.mkdir(parents=True)
        self._tasks: dict[str, Task] = {}
        self._changed = threading.Condition()
        store.needed = self._inputs
        self._closing = False
        threading.Thread(target=self._watch, daemon=True).start()
        for lane in range(len(_LANES)):
            threading.Thread(target=self._work, args=(lane,), daemon=True).start()

    def _inputs(self) -> set[str]:
        with self._changed:
            return {name for task in self._tasks.values() for name in task.inputs}

    @property
    def waiting(self) -> int:
        with self._changed:
            return sum(t.state in (WAITING, RUNNING) for t in self._tasks.values())

    def add(self, kind: str, asked: dict, owner: str) -> Task:
        if kind not in _KINDS:
            raise ProjectError("Ce serveur ne sait pas faire cette tâche")
        key = str(asked.pop("key", ""))
        with self._changed:
            for task in self._tasks.values():
                if key and (task.owner, task.key) == (owner, key):
                    return task
        inputs: set[str] = set()

        def hold(name: str) -> Path:
            inputs.add(name)
            return self._store.held(name)

        folder = self._folder / secrets.token_hex(16)
        folder.mkdir()
        try:
            plan = _KINDS[kind](asked, folder, hold)
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            shutil.rmtree(folder, ignore_errors=True)
            if isinstance(error, ProjectError):
                raise
            raise ProjectError("Tâche mal décrite") from error
        task = Task(kind, owner, folder, plan, inputs)
        task.key = key
        with self._changed:
            self._tasks[task.id] = task
            self._changed.notify_all()
        return task

    def get(self, number: str, owner: str) -> Task | None:
        """Une tâche, pour le PC qui l'a demandée et lui seul."""
        with self._changed:
            task = self._tasks.get(number)
            if task is None or task.owner != owner:
                return None
            task.seen = time.monotonic()
            return task

    def news(self, task: Task, known: int, seconds: float) -> dict:
        """Où en est une tâche, dès que cela change ou au bout de ce temps."""
        with self._changed:
            self._changed.wait_for(lambda: task.version != known or self._closing, seconds)
            task.seen = time.monotonic()
            about = task.about()
            lane = _lane(task.kind)
            ahead = [t for t in self._tasks.values() if t.state in (WAITING, RUNNING)]
            ahead = [t for t in ahead if _lane(t.kind) == lane]
            about["ahead"] = ahead.index(task) if task.state == WAITING and task in ahead else 0
            return about

    def drop(self, task: Task) -> None:
        with self._changed:
            self._tasks.pop(task.id, None)
            process, running = task.process, task.state == RUNNING
            task.state = FAILED
            self._tell(task, {"error": "Tâche annulée"})
        if process and running:
            process.kill()
            process.wait(10)
        for file in task.files:  # un masque est rangé ailleurs que dans le dossier de la tâche
            file.unlink(missing_ok=True)
        shutil.rmtree(task.folder, ignore_errors=True)

    def close(self) -> None:
        with self._changed:
            self._closing = True
            tasks = list(self._tasks.values())
            self._changed.notify_all()
        for task in tasks:
            self.drop(task)

    def _tell(self, task: Task, message: dict) -> None:
        task.message, task.version = message, task.version + 1
        self._changed.notify_all()

    def _watch(self) -> None:
        """Arrête les tâches dont plus personne ne demande de nouvelles, et retient la veille tant
        qu'il y a à faire."""
        awake, before = Awake(), time.monotonic()
        while not self._closing:
            time.sleep(_ROUND)
            awake.hold(self.waiting > 0 or self._store.busy)
            now = time.monotonic()
            asleep, before = max(0.0, now - before - 2 * _ROUND), now
            with self._changed:
                for task in self._tasks.values():
                    task.seen += asleep  # en veille, ce PC ne pouvait pas avoir de nouvelles
                old = time.monotonic() - _ABANDONED
                lost = [t for t in self._tasks.values() if t.seen < old]
            for task in lost:
                self.drop(task)
        awake.hold(False)

    def _work(self, lane: int) -> None:
        def first() -> Task | None:
            waiting = (t for t in self._tasks.values() if t.state == WAITING)
            return next((t for t in waiting if _lane(t.kind) == lane), None)

        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._closing or first())
                if self._closing:
                    return
                task = first()
                task.state = RUNNING
                self._tell(task, {})
            try:
                self._run(task)
            except Exception as error:  # le serveur continue, quoi qu'il arrive à une tâche
                self._end(task, FAILED, {"error": str(error) or type(error).__name__})

    def _run(self, task: Task) -> None:
        path = task.folder / "job.json"
        path.write_text(json.dumps(task.plan.job), encoding="utf-8")
        complaints = open(task.folder / "stderr.txt", "w+b")
        with complaints:
            process = subprocess.Popen(
                [sys.executable, "-m", "simplecut", task.plan.command, str(path)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=complaints,
                env=os.environ | {"SIMPLECUT_FONTS": str(task.folder / "fonts")},
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            with self._changed:
                task.process = process
                if task.id not in self._tasks:  # annulée entre-temps
                    process.kill()
            last = {}
            for line in process.stdout:
                try:
                    message = json.loads(line)
                except ValueError:
                    continue
                last = self._named(task, message)
                if "step" in last or "total" in last or "percent" in last:
                    with self._changed:
                        self._tell(task, last)
            code = process.wait()
            complaints.seek(0)
            details = complaints.read()[-600:].decode(errors="replace").strip()
        if code or "error" in last:
            text = last.get("error") or details or "le calcul s'est arrêté"
            self._end(task, FAILED, {"error": text})
            return
        files = task.plan.results(last)
        if not all(f.exists() for f in files):
            raise ProjectError("Résultat introuvable sur le serveur")
        self._end(task, DONE, last, files)

    def _named(self, task: Task, message: dict) -> dict:
        """Un message sans aucun chemin du serveur."""
        if "result" in message:
            return {"result": {k: message["result"][k] for k in ("encoder", "frames")}}
        if "masks" in message:
            return {"masks": True}
        if "made" in message:
            return {"made": True}
        if "proxy" in message:
            return {"proxy": True}
        if "error" in message:
            text = str(message["error"])
            for path, name in task.plan.names.items():
                text = text.replace(path, name[:8])
            text = re.sub(re.escape(str(self._folder.parent)) + r"\S*", "…", text)
            return {"error": text}
        return message

    def _end(self, task: Task, state: str, message: dict, files: list[Path] = ()) -> None:
        with self._changed:
            if task.id in self._tasks:
                task.state, task.files = state, list(files)
                self._tell(task, message)
