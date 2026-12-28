"""Casque branché, débranché ou choisi en pleine lecture. Le système et la carte sont simulés."""

import types

import numpy as np
import pytest
from test_playback import Card, run, show

from simplecut.playback import audio, devices
from simplecut.playback.player import Player


class System:
    """Ce qui est branché. Comme PortAudio, `query_devices` ne le voit qu'après `_initialize`."""

    def __init__(self):
        self.plugged = self.seen = ["Enceintes"]
        self.cards = []

    def _initialize(self):
        self.seen = self.plugged

    def _terminate(self):
        assert not any(card.open for card in self.cards)  # PortAudio planterait plus tard

    def query_devices(self, number=None, kind=None):
        listed = [
            {"name": n, "max_output_channels": 2, "max_input_channels": 0, "hostapi": 0,
             "default_samplerate": 48000.0}
            for n in self.seen
        ]  # fmt: skip
        if kind:
            return listed[0]
        return listed if number is None else listed[number]

    def query_hostapis(self, _number=0):
        return {"name": "Essai", "devices": list(range(len(self.seen))),
                "default_output_device": 0, "default_input_device": -1}  # fmt: skip

    default = types.SimpleNamespace(hostapi=0)

    def OutputStream(self, device=None, **options):  # noqa: N802
        if not self.seen:
            raise OSError("aucun périphérique")
        card = Plugged(**options)
        card.name, card.system = self.seen[device or 0], self
        self.cards.append(card)
        return card

    @property
    def playing(self):
        return [c.name for c in self.cards if c.open and c.go]


class Plugged(Card):
    opening = 0.05
    go, open = False, True

    def run(self):
        call = self.callback

        def heard(*args):
            if self.name in self.system.plugged:  # débranché, il se tait
                call(*args)

        self.callback = heard
        super().run()

    def close(self):
        self.open = False


@pytest.fixture
def system(monkeypatch):
    system = System()
    monkeypatch.setitem(__import__("sys").modules, "sounddevice", system)
    monkeypatch.setattr(devices, "_state", lambda: tuple(system.plugged))
    monkeypatch.setattr(devices, "_known", None)
    monkeypatch.setattr(devices, "stale", False)
    monkeypatch.setattr(audio, "_WATCH", 0.2)
    return system


@pytest.fixture
def player(system, engine):
    engine.run("add_clip", media_id=engine.project.media[0].id)
    player = Player(engine.project)
    show(player, 0)
    yield player
    player.close()


def sounding(card):
    return max((np.abs(block).max() for _at, block in card.heard), default=0)


def test_the_sound_follows_a_headset_plugged_while_playing(system, player):
    player.play()
    run(player, 0.4)
    assert system.playing == ["Enceintes"]
    system.plugged = ["Casque", "Enceintes"]  # le système le choisit aussitôt
    frame = player.frame
    run(player, 0.8)
    assert system.playing == ["Casque"] and player.playing
    assert frame + 10 < player.frame < frame + 30  # la lecture n'a ni reculé ni sauté
    system.plugged = ["Enceintes"]
    run(player, 0.8)
    assert system.playing == ["Enceintes"] and player.playing
    assert [d.name for d in devices.outputs()] == ["Enceintes"]


def test_without_any_device_the_picture_goes_on_and_the_sound_comes_back(system, player):
    player.play()
    run(player, 0.4)
    system.plugged = []
    run(player, 0.9)
    frame = player.frame
    run(player, 0.4)
    assert player.frame >= frame + 9 and not player._audio.locked
    system.plugged = ["Casque"]
    run(player, 0.8)
    assert system.playing == ["Casque"] and player._audio.locked


def test_a_chosen_output_is_used_while_it_is_there(system, player):
    system.plugged = ["Enceintes", "Casque"]
    run(player, 0.5)
    player.output = "Casque"
    player.play()
    run(player, 0.4)
    assert system.playing == ["Casque"]
    player.output = ""
    run(player, 0.4)
    assert system.playing == ["Enceintes"]
    player.output = "Casque"
    run(player, 0.4)
    system.plugged = ["Enceintes"]
    run(player, 0.7)
    assert system.playing == ["Enceintes"]
    system.plugged = ["Enceintes", "Casque"]  # rebranché, il reprend sa place
    run(player, 0.7)
    assert system.playing == ["Casque"]


def test_the_list_waits_for_an_open_microphone(system, player):
    microphone = object()
    run(player, 0.2)
    devices.hold(microphone)
    system.plugged = ["Enceintes", "Casque"]
    run(player, 0.6)
    assert len(devices.outputs()) == 1 and devices.stale
    devices.let_go(microphone)
    run(player, 0.6)
    assert len(devices.outputs()) == 2 and not devices.stale


def test_windows_names_are_whole_different_and_its_mapper_is_hidden(monkeypatch):
    long = "Casque (HyperX Cloud II Wireless DTS)"
    steam = [f"Haut-parleurs (Steam Streaming {kind})" for kind in ("Speakers", "Microphone")]
    short = ["Mappeur de sons", long[:31], steam[0][:31], steam[1][:31], "Enceintes"]
    listed = [
        {"name": n, "max_output_channels": 2, "max_input_channels": 0, "default_samplerate": 48e3}
        for n in (*short, long, *steam, "Enceintes")
    ]
    hosts = [
        {"name": "MME", "devices": [0, 1, 2, 3, 4], "default_output_device": 4},
        {"name": "Windows WASAPI", "devices": [5, 6, 7, 8], "default_output_device": 8},
    ]
    fake = types.SimpleNamespace(
        query_devices=lambda: listed,
        query_hostapis=lambda n=None: hosts if n is None else hosts[n],
        default=types.SimpleNamespace(hostapi=0),
    )
    monkeypatch.setitem(__import__("sys").modules, "sounddevice", fake)
    # Deux noms coupés pareils : lequel est lequel ne se sait pas, mais ils restent distincts.
    cut = steam[0][:31].strip()
    assert [d.name for d in devices.outputs()] == ["Enceintes", long, cut, f"{cut} (2)"]


def test_the_real_system_can_be_asked():
    assert devices._state() == devices._state()
