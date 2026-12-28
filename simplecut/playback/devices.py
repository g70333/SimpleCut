"""Périphériques de son : ceux qui sont branchés, et l'arrivée ou le départ de l'un d'eux.

PortAudio dresse sa liste une fois pour toutes. Pour la refaire, il faut fermer tous les sons en
cours : c'est la sortie qui s'en charge, dès qu'aucun micro n'est ouvert.
"""

from __future__ import annotations

import ctypes
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

_lock = threading.RLock()
_microphones: set[int] = set()  # micros ouverts
_known: object = None  # état du système quand PortAudio a dressé sa liste
generation = 0  # change à chaque nouvelle liste
stale = False  # vrai quand la liste ne correspond plus à ce qui est branché


@dataclass(frozen=True, slots=True)
class Device:
    number: int
    name: str
    channels: int
    rate: int


def outputs() -> list[Device]:
    """Sorties branchées, celle du système en premier."""
    return _listed("output")


def inputs() -> list[Device]:
    """Micros branchés, celui du système en premier."""
    return _listed("input")


def _listed(way: str) -> list[Device]:
    try:
        import sounddevice

        with _lock:
            devices = sounddevice.query_devices()
            system = sounddevice.query_hostapis(sounddevice.default.hostapi)
    except Exception:  # PortAudio absent, ou aucun périphérique
        return []
    # Sous Windows, chacun est donné par plusieurs systèmes de son : un seul suffit.
    channels = f"max_{way}_channels"
    numbers = [n for n in system["devices"] if devices[n][channels] > 0]
    if system.get("name") == "MME" and len(numbers) > 1:
        del numbers[0]  # le « mappeur de sons » de Windows, qui double le périphérique du système
    names = _names({n: devices[n]["name"] for n in numbers}, _whole_names(channels))
    numbers.sort(key=lambda n: n != system[f"default_{way}_device"])
    return [
        Device(n, names[n], devices[n][channels], round(devices[n]["default_samplerate"]))
        for n in numbers
    ]


def _whole_names(channels: str) -> set[str]:
    """Windows coupe les noms à 31 caractères. Un autre de ses systèmes de son les donne entiers."""
    import sounddevice

    try:
        hosts = [h for h in sounddevice.query_hostapis() if h["name"] == "Windows WASAPI"]
        devices = sounddevice.query_devices()
        return {devices[n]["name"] for h in hosts for n in h["devices"] if devices[n][channels] > 0}
    except Exception:  # les noms coupés suffiront
        return set()


def _names(given: dict[int, str], whole: set[str]) -> dict[int, str]:
    """Un nom différent par périphérique, en entier quand il n'y a aucun doute."""
    found: dict[int, str] = {}
    for number, name in given.items():
        longer = [w for w in whole if w.startswith(name)] if len(name) >= 31 else []
        name = plain = longer[0] if len(longer) == 1 else name.strip()
        rank = 2
        while name in found.values():
            name = f"{plain} ({rank})"
            rank += 1
        found[number] = name
    return found


def changed() -> bool:
    """Vrai si un périphérique est arrivé ou parti, ou si le système en a choisi un autre."""
    global stale
    stale = _known is not None and _state() != _known
    return stale


def renew() -> bool:
    """Refait la liste. La sortie doit être fermée. Faux si un micro ouvert l'empêche."""
    global _known, generation, stale
    with _lock:
        if _microphones:
            return False
        _known = _state()  # avant la liste : un changement pendant ce temps se verra ensuite
        try:
            import sounddevice

            sounddevice._terminate()
            sounddevice._initialize()
        except Exception:  # PortAudio absent : rien à lister
            pass
        generation += 1
        stale = False
        return True


def watch() -> None:
    """Retient l'état actuel, que PortAudio s'apprête à lire."""
    global _known
    if _known is None:
        _known = _state()


def opening():
    """À tenir pendant l'ouverture d'un micro : la liste ne doit pas changer entre-temps."""
    return _lock


def hold(microphone: object) -> None:
    _microphones.add(id(microphone))


def let_go(microphone: object) -> None:
    _microphones.discard(id(microphone))


def _state() -> object:
    """De quoi reconnaître un changement, sans déranger le son en cours."""
    try:
        if sys.platform == "win32":
            return _windows_state()
        return Path("/proc/asound/cards").read_text(errors="replace")
    except (OSError, AttributeError):
        return ""


class _Caps(ctypes.Structure):
    """Début commun de WAVEOUTCAPSW et WAVEINCAPSW, et la place de leur fin."""

    _fields_ = [
        ("maker", ctypes.c_uint16),
        ("product", ctypes.c_uint16),
        ("driver", ctypes.c_uint32),
        ("name", ctypes.c_uint16 * 32),
        ("rest", ctypes.c_uint32 * 3),
    ]


_PREFERRED = 0x2015  # DRVM_MAPPER_PREFERRED_GET : le périphérique choisi dans Windows
_MAPPER = ctypes.c_void_p(-1)


def _windows_state() -> tuple:
    winmm = ctypes.WinDLL("winmm")
    found = []
    for way in ("Out", "In"):
        count = getattr(winmm, f"wave{way}GetNumDevs")()
        describe = getattr(winmm, f"wave{way}GetDevCapsW")
        size = ctypes.sizeof(_Caps) - (0 if way == "Out" else 4)
        for number in range(count):
            caps = _Caps()
            describe(ctypes.c_void_p(number), ctypes.byref(caps), size)
            found.append((way, bytes(caps.name)))
        chosen, flags = ctypes.c_uint32(0), ctypes.c_uint32(0)
        getattr(winmm, f"wave{way}Message")(
            _MAPPER, _PREFERRED, ctypes.byref(chosen), ctypes.byref(flags)
        )
        found.append((way, chosen.value))
    return tuple(found)
