"""Exécute un script, dans l'application ou en ligne de commande.

L'application le lance dans un autre processus : une boucle sans fin ne la fige pas, et un script
qui échoue ne laisse aucune trace dans le montage. Ce n'est pas une isolation pour autant : un
script a les mêmes droits que l'utilisateur, comme tout programme Python. Un projet n'en contient
donc jamais, et rien ne s'exécute à son ouverture.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path

from ..core.commands import Engine
from ..core.model import ProjectError, from_dict, to_dict
from .api import Project, Session

NAME = "<script>"
_MOST_TEXT = 1_000_000


class ScriptError(Exception):
    """Le script a échoué. `line` est la dernière ligne du script en cause, ou 0."""

    def __init__(self, message: str, line: int = 0):
        super().__init__(message)
        self.line = line


def execute(source: str, session: Session) -> None:
    """Exécute `source`. Comme dans une console, la valeur de la dernière ligne est affichée."""
    project = Project(session)
    names = {"__name__": "__main__", "project": project, "timeline": project.timeline}
    try:
        tree = ast.parse(source, NAME)
        last = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last = compile(ast.Expression(tree.body.pop().value), NAME, "eval")
        exec(compile(tree, NAME, "exec"), names)
        if last and (value := eval(last, names)) is not None:
            print(repr(value))
    except SystemExit:
        pass
    except BaseException as error:
        raise _explain(error, source) from error


def _explain(error: BaseException, source: str) -> ScriptError:
    """Message sans les lignes internes au logiciel, qui n'aideraient pas."""
    if isinstance(error, SyntaxError) and error.filename == NAME:
        text = (error.text or "").strip()
        return ScriptError(f"Ligne {error.lineno} : {text}\n{error.msg}", error.lineno or 0)
    lines = source.splitlines()
    steps = [s.lineno for s in traceback.extract_tb(error.__traceback__) if s.filename == NAME]
    where = [f"Ligne {n} : {lines[n - 1].strip()}" for n in steps if n and n <= len(lines)]
    kind = "" if isinstance(error, ProjectError) else f"{type(error).__name__} : "
    return ScriptError("\n".join([*where[-6:], f"{kind}{error}"]), steps[-1] if steps else 0)


class _Output(io.TextIOBase):
    """Regroupe ce que le script affiche : un message par ligne noierait l'interface."""

    def __init__(self, send: Callable[..., None]):
        self._send, self._parts, self._sent, self._total = send, [], time.monotonic(), 0

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        if self._total < _MOST_TEXT:
            self._parts.append(text)
            self._total += len(text)
            if self._total >= _MOST_TEXT:
                self._parts.append("\n[Affichage interrompu : trop de texte]\n")
        if time.monotonic() - self._sent > 0.05:
            self.flush()
        return len(text)

    def flush(self) -> None:
        if self._parts:
            self._send(text="".join(self._parts))
            self._parts = []
        self._sent = time.monotonic()


def run_task(path: str) -> int:
    """Utilisé par l'application : lit une tâche JSON, écrit un message JSON par ligne."""
    channel = sys.stdout

    def send(**message) -> None:
        channel.write(json.dumps(message, default=str) + "\n")
        channel.flush()

    task = json.loads(Path(path).read_text(encoding="utf-8"))
    engine = Engine(from_dict(task["project"]))
    output = _Output(send)

    def export(job: dict) -> dict:
        from ..export.job import Settings, partial_path, run

        output.flush()
        settings = Settings(**job["settings"])
        send(partial=partial_path(job["output"], settings, os.getpid()))
        last = -1

        def progress(done: int, total: int) -> None:
            nonlocal last
            if done * 100 // total != last:
                last = done * 100 // total
                send(progress=last)

        return run(job, progress)

    session = Session(engine, task["selection"], task["frame"], export)
    _enter(task["folder"])
    sys.stdin = None
    try:
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            execute(task["source"], session)
    except ScriptError as error:
        output.flush()
        send(error=str(error), line=error.line)
        return 1
    output.flush()
    project = engine.project
    known = {c.id for c in project.clips}
    send(
        project=to_dict(project),
        commands=engine.journal(),
        selection=[i for i in session.selection if i in known],
        frame=session.frame,
    )
    return 0


def _enter(folder: str) -> None:
    """Les chemins relatifs et les imports partent du dossier du script, ou de celui du projet."""
    if folder and os.path.isdir(folder):
        os.chdir(folder)
        sys.path.insert(0, folder)


def run_file(script: str, project_path: str | None, save_to: str | None) -> int:
    """`simplecut run` : le même script, sans interface."""
    from ..core.storage import load, save
    from ..export.job import run

    def progress(done: int, total: int) -> None:
        print(f"\r{done * 100 // total} %", end="\n" if done == total else "", file=sys.stderr)

    try:
        source = Path(script).read_text(encoding="utf-8-sig")
        engine = Engine(load(project_path) if project_path else None)
        target = os.path.abspath(save_to) if save_to else None
        _enter(os.path.dirname(os.path.abspath(script)))
        execute(source, Session(engine, export=lambda job: run(job, progress)))
        if target:
            save(engine.project, target)
    except (OSError, UnicodeDecodeError, ProjectError, ScriptError) as error:
        print(f"Erreur : {error}", file=sys.stderr)
        return 1
    return 0
