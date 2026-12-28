"""Point d'entrée : l'application, ou un export sans interface.

simplecut [projet.scut]
simplecut render projet.scut sortie.mp4 [--format mp4-h265] [--size 2160] [--fps 60]
simplecut convert fichier... [--to dossier] [mêmes réglages]
simplecut run script.py [projet.scut] [--save resultat.scut]
simplecut formats
simplecut serve [--port 7420] [--data dossier]
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def main(arguments: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if arguments is None else arguments
    if arguments[:1] == ["render"]:
        return _render(arguments[1:])
    if arguments[:1] == ["convert"]:
        return _convert(arguments[1:])
    if arguments[:1] == ["formats"]:
        from .export.formats import FORMATS

        for kind in FORMATS.values():
            print(f"{kind.key:20} .{kind.extension:5} {kind.label}")
        return 0
    if arguments[:1] == ["render-job"]:
        return _render_job(arguments[1])
    if arguments[:1] == ["run"]:
        return _run(arguments[1:])
    if arguments[:1] == ["script-job"]:
        from .script.runner import run_task

        return run_task(arguments[1])
    if arguments[:1] == ["speech-job"]:
        from .speech.transcript import run_task as speak

        return speak(arguments[1])
    if arguments[:1] == ["assist-job"]:
        from .assist.agent import run_task as assist

        return assist(arguments[1])
    if arguments[:1] == ["follow-job"]:
        from .motion.follow import run_task as follow

        return follow(arguments[1])
    if arguments[:1] == ["subject-job"]:
        from .matting.subject import run_task as isolate

        return isolate(arguments[1])
    if arguments[:1] == ["between-job"]:
        from .media.between import run_task as fill

        return fill(arguments[1])
    if arguments[:1] == ["effect-job"]:
        from .media.effect_file import run_task as keep

        return keep(arguments[1])
    if arguments[:1] == ["pose-job"]:
        from .matting.pose import run_task as pose

        return pose(arguments[1])
    if arguments[:1] == ["proxy-job"]:
        from .media.proxy import run_task as lighten

        return lighten(arguments[1])
    if arguments[:1] == ["peaks-job"]:
        from .media.peaks import run_task as draw

        return draw(arguments[1])
    if arguments[:1] == ["server-job"]:
        from .server.relay import run_task as relay

        return relay(*arguments[1:4])
    if arguments[:1] == ["serve"]:
        from .server.host import main as serve

        return serve(arguments[1:])
    if arguments[:1] == ["estimate-jobs"]:
        return _estimate_jobs()
    from .ui.app import run

    return run(arguments[0] if arguments else None)


def _parser(name: str) -> argparse.ArgumentParser:
    from .export.formats import FORMATS, QUALITIES
    from .export.job import SPEAKERS

    parser = argparse.ArgumentParser(prog=f"simplecut {name}")
    parser.add_argument("--format", choices=FORMATS, default="mp4-h264", metavar="FORMAT")
    parser.add_argument("--size", type=int, default=0, help="petit côté de l'image, en pixels")
    parser.add_argument("--fps", default="", help="images par seconde")
    parser.add_argument("--alpha", action="store_true", help="garder la transparence")
    parser.add_argument("--quality", choices=QUALITIES, default="standard")
    parser.add_argument(
        "--loudness", type=float, default=0, help="volume visé en LUFS, -14 pour YouTube"
    )
    parser.add_argument(
        "--speakers",
        choices=[name for name in SPEAKERS if name],
        default="",
        help="voies du son, celles du projet sinon",
    )
    parser.add_argument("--software", action="store_true", help="encoder sans la carte graphique")
    return parser


def _settings(options: argparse.Namespace):
    from .export.job import Settings

    return Settings(
        format=options.format,
        quality=options.quality,
        short_side=options.size,
        fps=options.fps,
        hardware=not options.software,
        alpha=options.alpha,
        loudness=options.loudness,
        speakers=options.speakers,
    )


def _progress(done: int, total: int) -> None:
    print(f"\r{done * 100 // total} %", end="", file=sys.stderr, flush=True)


def _render(arguments: list[str]) -> int:
    from .core.model import ProjectError
    from .core.storage import load
    from .export.job import describe, run

    parser = _parser("render")
    parser.add_argument("project")
    parser.add_argument("output")
    options = parser.parse_args(arguments)
    try:
        job = describe(load(options.project), options.output, _settings(options))
        result = run(job, _progress)
    except ProjectError as error:
        print(f"\nErreur : {error}", file=sys.stderr)
        return 1
    print(f"\n{result['output']} ({result['encoder']})", file=sys.stderr)
    return 0


def _convert(arguments: list[str]) -> int:
    from .core.model import ProjectError
    from .export.convert import conversion, output_for, read, refusal
    from .export.job import run

    parser = _parser("convert")
    parser.add_argument("files", nargs="+")
    parser.add_argument("--to", default="", help="dossier de sortie, sinon à côté des originaux")
    options = parser.parse_args(arguments)
    failed = 0
    for path in options.files:
        try:
            settings = _settings(options)
            media = read(path)
            if reason := refusal(media, settings.kind):
                raise ProjectError(reason)
            if options.to:
                os.makedirs(options.to, exist_ok=True)
            output = output_for(path, options.to, settings.kind, set(), media.is_image)
            result = run(conversion(media, output, settings), _progress)
            print(f"\n{result['output']}", file=sys.stderr)
        except (ProjectError, OSError) as error:
            failed += 1
            print(f"\n{path} : {error}", file=sys.stderr)
    return int(failed > 0)


def _run(arguments: list[str]) -> int:
    from .script.runner import run_file

    parser = argparse.ArgumentParser(prog="simplecut run")
    parser.add_argument("script")
    parser.add_argument("project", nargs="?")
    parser.add_argument("--save", default=None, help="projet où enregistrer le résultat")
    options = parser.parse_args(arguments)
    return run_file(options.script, options.project, options.save)


def _render_job(path: str) -> int:
    """Utilisé par l'application : lit une tâche JSON, écrit une ligne JSON par avancée."""
    from .export.job import run

    def send(**message) -> None:
        print(json.dumps(message), flush=True)

    last = -1

    def progress(done: int, total: int) -> None:
        nonlocal last
        if done * 200 // total != last:
            last = done * 200 // total
            send(done=done, total=total)

    try:
        with open(path, encoding="utf-8") as file:
            send(result=run(json.load(file), progress))
    except Exception as error:  # tout doit remonter à l'interface, jamais disparaître
        send(error=str(error) or type(error).__name__)
        return 1
    return 0


def _estimate_jobs() -> int:
    """Utilisé par l'application : une tâche JSON par ligne, dont chacune remplace la précédente.

    Le processus reste ouvert, car démarrer Python et OpenGL prend plus de temps que le calcul.
    """
    import queue
    import threading
    from dataclasses import asdict

    from .export.estimate import Guess, estimate
    from .export.formats import FORMATS
    from .export.job import create_context
    from .render.compositor import Compositor

    lines: queue.Queue[str] = queue.Queue()

    def listen() -> None:
        for line in sys.stdin:
            lines.put(line)
        lines.put("")  # l'application est fermée

    class Replaced(Exception):
        pass

    threading.Thread(target=listen, daemon=True).start()
    compositor = None
    while line := lines.get():
        if not lines.empty():
            continue
        number, job = json.loads(line)

        def report(guess: Guess | None, number: int = number) -> None:
            if not lines.empty():
                raise Replaced
            if guess:
                message = {"job": number, "guess": asdict(guess), "final": False}
                print(json.dumps(message), flush=True)

        try:
            if compositor is None and FORMATS[job["settings"]["format"]].encoders:
                compositor = Compositor(create_context())
            message = {"guess": asdict(estimate(job, report, compositor)), "final": True}
        except Replaced:
            continue
        except Exception as error:
            message = {"error": str(error) or type(error).__name__}
        print(json.dumps({"job": number} | message), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
