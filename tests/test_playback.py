"""Lecture : réactivité, synchronisation et reprise. La carte son est simulée."""

import threading
import time
import types

import numpy as np
import pytest
from conftest import read_number

from simplecut.media.source import SAMPLE_RATE, VideoReader
from simplecut.playback.player import Player

BLOCK = 1024


class Card:
    """Un périphérique qui met du temps à s'ouvrir, comme sous Windows."""

    opening = 0.3
    broken = False
    opened: list = []

    most = 2

    def __init__(self, callback, channels, **_options):
        time.sleep(self.opening)
        if self.broken:
            raise OSError("aucun périphérique")
        if channels > self.most:
            raise OSError("trop de voies")
        self.callback, self.latency, self.channels = callback, 0.05, channels
        self.heard: list[tuple[float, np.ndarray]] = []
        self.thread = None
        Card.opened.append(self)

    def start(self):
        self.go = True
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        begin, count = time.perf_counter(), 0
        while self.go:
            due = begin + count * BLOCK / SAMPLE_RATE
            time.sleep(max(0, due - time.perf_counter()))
            block = np.zeros((BLOCK, self.channels), np.float32)
            now = time.perf_counter()
            timing = types.SimpleNamespace(outputBufferDacTime=now + 0.05, currentTime=now)
            self.callback(block, BLOCK, timing, None)
            self.heard.append((now + 0.05, block))
            count += 1

    def abort(self):
        self.go = False
        if self.thread:
            self.thread.join()

    def close(self):
        pass


@pytest.fixture
def card(monkeypatch):
    sounddevice = types.SimpleNamespace(OutputStream=Card)
    monkeypatch.setitem(__import__("sys").modules, "sounddevice", sounddevice)
    monkeypatch.setattr(Card, "opened", [])
    return Card


@pytest.fixture
def player(card, engine):
    engine.run("add_clip", media_id=engine.project.media[0].id)
    player = Player(engine.project)
    show(player, 0)
    yield player
    player.close()


def show(player, frame, limit=3.0):
    """Attend l'image `frame` et renvoie le numéro écrit dedans."""
    end = time.perf_counter() + limit
    while time.perf_counter() < end:
        fresh, layers = player.update()
        if fresh and player.frame >= frame:
            return read_number(layers[0][1].planes[0])
        time.sleep(0.002)
    raise AssertionError("image jamais arrivée")


def run(player, seconds):
    end, seen = time.perf_counter() + seconds, []
    while time.perf_counter() < end:
        fresh, layers = player.update()
        if fresh:
            seen.append((player.frame, read_number(layers[0][1].planes[0])))
        time.sleep(0.002)
    return seen


def took(action):
    start = time.perf_counter()
    action()
    return time.perf_counter() - start


def test_play_and_pause_never_make_the_interface_wait(player):
    waits = []
    for _ in range(4):
        waits.append(took(player.play))
        assert player.playing
        run(player, 0.15)
        waits.append(took(player.pause))
        assert not player.playing
    # Une machine chargée peut retenir un appel un instant. Une vraie attente se verrait à chaque
    # fois, et celle du périphérique dure 300 ms.
    assert sorted(waits)[5] < 0.02 and max(waits) < 0.1


def test_picture_moves_before_the_sound_card_is_open(player):
    player.play()
    assert player.frame == 0
    seen = run(player, 0.2)  # le périphérique met 300 ms à s'ouvrir
    assert seen[-1][0] >= 4 and not player._audio.locked
    run(player, 0.5)
    assert player._audio.locked


def test_resuming_starts_from_the_same_picture_at_once(player):
    player.play()
    run(player, 0.6)
    player.pause()
    stopped = player.frame
    assert run(player, 0.1) == []  # rien ne bouge en pause
    player.play()
    start = time.perf_counter()
    shown = show(player, stopped + 1)
    assert shown == stopped + 1 and time.perf_counter() - start < 0.08


def test_sound_and_picture_stay_together(player, card):
    """Le bip de chaque seconde doit s'entendre quand l'image blanche est à l'écran."""
    player.play()
    flash = None
    end = time.perf_counter() + 1.6
    while time.perf_counter() < end:
        fresh, _ = player.update()
        if fresh and player.frame >= 30 and flash is None:
            flash = time.perf_counter()
        time.sleep(0.001)
    heard = [(at + np.argmax(np.abs(b[:, 0]) > 0.1) / SAMPLE_RATE)
             for at, b in card.opened[0].heard if np.abs(b[:, 0]).max() > 0.1]  # fmt: skip
    beep = min(heard, key=lambda at: abs(at - flash))
    assert abs(beep - flash) < 0.045


def test_without_a_sound_card_the_picture_keeps_its_speed(player, card, monkeypatch):
    monkeypatch.setattr(Card, "broken", True)
    player._output._stream = None
    player.play()
    seen = run(player, 1.0)
    assert 26 <= seen[-1][0] <= 32


def test_jumping_during_playback_goes_on(player):
    player.play()
    run(player, 0.3)
    assert took(lambda: player.seek(80)) < 0.02 and player.playing
    assert show(player, 80) >= 80
    run(player, 0.3)
    assert player.frame > 84


def test_playback_stops_by_itself_and_starts_over(player):
    player.seek(110)
    show(player, 110)
    player.play()
    run(player, 0.8)
    assert not player.playing and player.frame == 120
    player.play()
    assert show(player, 1) in (1, 2, 3)


def test_stepping_back_does_not_decode_everything_again(video, monkeypatch):
    from fractions import Fraction

    reader = VideoReader(video)
    reader.picture_at(Fraction(47, 30))
    jumps = []
    seek = VideoReader._seek
    monkeypatch.setattr(VideoReader, "_seek", lambda self, t: (jumps.append(t), seek(self, t)))
    for frame in [*range(46, 20, -1), *range(20, 60), 58, 59, 35, 60]:
        assert read_number(reader.picture_at(Fraction(frame, 30)).planes[0]) == frame
    assert len(jumps) <= 1


@pytest.mark.parametrize(
    ("told", "true", "api", "opened"),
    [(8, 8, "WASAPI", 8), (8, 8, "ALSA", 8), (8, 2, "MME", 2), (2, 2, "MME", 2)],
)
def test_surround_opens_as_many_voices_as_the_card_has(
    engine, card, monkeypatch, told, true, api, opened
):
    sounddevice = __import__("sys").modules["sounddevice"]
    device = {"max_output_channels": told, "hostapi": 0}
    monkeypatch.setattr(sounddevice, "query_devices", lambda kind: device, raising=False)
    monkeypatch.setattr(sounddevice, "query_hostapis", lambda _i: {"name": api}, raising=False)
    monkeypatch.setattr(card, "most", true)
    engine.run("add_clip", media_id=engine.project.media[0].id)
    engine.run("set_speakers", speakers=8)
    kinds = {track.id: track.kind for track in engine.project.tracks}
    [clip] = [c for c in engine.project.clips if kinds[c.track_id] == "audio"]
    engine.run("set_look", clip_ids=[clip.id], around=90, spread=0)
    player = Player(engine.project)
    player.play()
    for _ in range(10):  # une machine chargée met plus d'une seconde à rouvrir la carte
        run(player, 1.0)
        if any(np.abs(block).max() > 0.05 for _at, block in card.opened[-1].heard):
            break
    player.close()
    stream = card.opened[-1]  # la lecture était partie avant que la carte dise ce qu'elle sait
    assert stream.channels == opened == player.played
    heard = np.abs(np.concatenate([block for _at, block in stream.heard])).max(axis=0)
    # Seul le côté droit sonne. Il est la dernière voie, sous ALSA aussi.
    expected = 7 if opened == 8 else 1
    assert heard[expected] > 0.05 and np.delete(heard, expected).max() < 1e-4
