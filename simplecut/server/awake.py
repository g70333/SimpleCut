"""Empêche un PC de se mettre en veille tout seul pendant un envoi ou un calcul.

L'écran peut s'éteindre, et la veille demandée à la main, ou en fermant un portable, reste possible.
"""

from __future__ import annotations

import subprocess
import sys

_CONTINUOUS, _SYSTEM = 0x80000000, 0x00000001


class Awake:
    """À n'utiliser que depuis un seul fil : Windows attache la demande à celui qui la fait."""

    def __init__(self):
        self._held = False
        self._process: subprocess.Popen | None = None

    def hold(self, wanted: bool) -> None:
        if wanted == self._held:
            return
        self._held = wanted
        if sys.platform == "win32":
            import ctypes

            flags = _CONTINUOUS | (_SYSTEM if wanted else 0)
            ctypes.windll.kernel32.SetThreadExecutionState(flags)
        elif sys.platform.startswith("linux"):
            self._inhibit() if wanted else self._release()

    def __enter__(self) -> Awake:
        self.hold(True)
        return self

    def __exit__(self, *_args) -> None:
        self.hold(False)

    def _inhibit(self) -> None:
        """`cat` s'arrête quand son entrée se ferme, donc aussi si ce programme disparaît."""
        try:
            self._process = subprocess.Popen(
                ["systemd-inhibit", "--what=idle:sleep", "--who=SimpleCut", "--mode=block",
                 "--why=Calcul sur un serveur", "cat"],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )  # fmt: skip
        except OSError:
            self._process = None  # sans systemd, la veille se règle à la main

    def _release(self) -> None:
        process, self._process = self._process, None
        if process is not None:
            process.stdin.close()
            try:
                process.wait(2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
