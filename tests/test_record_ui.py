"""Voix enregistrée, rythme et réaction au son dans l'application réelle. La carte son est
simulée : son micro entend ce que joue sa sortie, comme posé devant une enceinte."""

import threading
import time
import types

import numpy as np
import pytest

pytest.importorskip("PySide6.QtOpenGLWidgets", exc_type=ImportError)

from conftest import pause, wait
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from test_playback import Card
from test_rhythm import drums, write_sound

from simplecut.core.model import AUDIO
from simplecut.media.source import SAMPLE_RATE, AudioReader
from simplecut.playback import record

LEFT, BLOCK = Qt.MouseButton.LeftButton, 1024
LATE = 0.07  # retard du micro


class Microphone:
    """Donne ce que les sorties ont fait entendre `LATE` secondes plus tôt."""

    broken = silent = False

    def __init__(self, callback, channels, samplerate, **_options):
        if self.broken:
            raise OSError("micro interdit")
        self.callback, self.channels, self.go = callback, channels, False

    def start(self):
        self.go = True
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        begin, count = time.perf_counter(), 0
        while self.go:
            due = begin + (count + 1) * BLOCK / SAMPLE_RATE + LATE
            time.sleep(max(0, due - time.perf_counter()))
            first = begin + count * BLOCK / SAMPLE_RATE
            now = time.perf_counter()
            timing = types.SimpleNamespace(inputBufferAdcTime=first, currentTime=now)
            data = np.zeros((BLOCK, self.channels), np.int16)
            for card in Card.opened:
                for at, block in card.heard[-40:]:
                    shift = round((at - first) * SAMPLE_RATE)
                    low, high = max(0, shift), min(BLOCK, shift + BLOCK)
                    if low < high:
                        data[low:high] = (block[low - shift : high - shift, :1] * 32767).astype(int)
            if not self.silent:
                self.callback(data, BLOCK, timing, None)
            count += 1

    def abort(self):
        self.go = False
        self.thread.join()

    def close(self):
        pass


def devices():
    return [
        {"name": "Enceintes", "max_input_channels": 0, "default_samplerate": 48000.0},
        {"name": "Webcam", "max_input_channels": 2, "default_samplerate": 48000.0},
        {"name": "Casque", "max_input_channels": 1, "default_samplerate": 44100.0},
        {"name": "Casque (double)", "max_input_channels": 1, "default_samplerate": 44100.0},
    ]


@pytest.fixture
def sound_card(monkeypatch):
    fake = types.SimpleNamespace(
        OutputStream=Card,
        InputStream=Microphone,
        default=types.SimpleNamespace(hostapi=0),
        query_devices=devices,
        query_hostapis=lambda _n: {"devices": [0, 1, 2], "default_input_device": 2},
    )
    monkeypatch.setitem(__import__("sys").modules, "sounddevice", fake)
    monkeypatch.setattr(Card, "opened", [])
    monkeypatch.setattr(Card, "opening", 0.05)
    return fake


@pytest.fixture
def booth(sound_card, window, tmp_path, monkeypatch):
    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "data"))
    window._open_recorder()
    booth = window._recording
    wait(booth.go.isEnabled)
    booth.count.setChecked(False)
    return booth


def takes(window):
    project = window.engine.project
    tracks = [t.id for t in project.tracks_of(AUDIO) if t.name == "Voix"]
    return [c for c in project.clips if c.track_id in tracks]


def test_the_usual_microphone_comes_first_and_only_once(sound_card):
    assert [m.name for m in record.microphones()] == ["Casque", "Webcam"]


def test_a_voice_lands_where_it_was_heard(window, booth, tmp_path):
    """Le micro entend les bips du rush : dans la prise, ils tombent aux mêmes images."""
    window.player.seek(15)
    QTest.mouseClick(booth.go, LEFT)
    assert booth.recording and booth.go.text() == "Arrêter" and not booth.source.isEnabled()
    wait(lambda: window.player.frame > 80)
    assert window.timeline._marks and "Enregistrement" in booth.status.text()
    window.act_play.trigger()  # la touche Espace arrête aussi
    [take] = takes(window)
    assert not booth.recording and not window.timeline._marks and window.player.frame == 15
    project = window.engine.project
    media = project.source(take)
    assert media.path.startswith(str(tmp_path / "data")) and take.start == 15
    reader = AudioReader(media.path)
    first = int(take.source_in * SAMPLE_RATE)
    data = np.abs(reader.read(first, int(take.length * SAMPLE_RATE / 30))).max(axis=1)
    reader.close()
    beep = np.flatnonzero(data > 0.05)[0] / SAMPLE_RATE + take.start / 30
    assert beep == pytest.approx(1.0, abs=0.025)
    assert take.length == pytest.approx(65, abs=12)
    window.engine.undo()
    assert not takes(window)


def test_a_voice_can_go_past_the_end_and_be_silent(window, booth):
    booth.hear.setChecked(False)
    end = window.engine.project.duration
    window.player.seek(end - 6)
    booth.toggle()
    wait(lambda: not window.player.playing)
    assert booth.recording  # le montage est fini, la voix continue
    wait(lambda: booth._recorder.count > 1.0 * SAMPLE_RATE)
    booth.close()  # fermer la fenêtre garde la prise
    [take] = takes(window)
    assert take.start == end - 6 and take.end > end + 10
    reader = AudioReader(window.engine.project.source(take).path)
    assert np.abs(reader.read(0, SAMPLE_RATE)).max() == 0  # le montage ne s'est pas entendu
    reader.close()


def test_the_count_down_can_be_called_off(window, booth):
    booth.count.setChecked(True)
    booth.toggle()
    assert booth.status.text() == "3" and not booth.recording
    booth.toggle()
    assert booth.go.text() == "Enregistrer" and not takes(window)
    pause(1100)
    assert not booth.recording


def test_a_missing_or_lost_microphone_is_told(window, booth, sound_card, monkeypatch):
    monkeypatch.setattr(Microphone, "broken", True)
    booth.source.setCurrentIndex(1)
    booth.source.activated.emit(1)
    wait(lambda: "autorise" in booth.status.text())
    assert not booth.go.isEnabled()
    monkeypatch.setattr(Microphone, "broken", False)
    booth.source.activated.emit(1)
    wait(booth.go.isEnabled)
    booth.toggle()
    wait(lambda: booth._recorder.count > 0.5 * SAMPLE_RATE)
    monkeypatch.setattr(Microphone, "silent", True)
    wait(lambda: not booth.recording, 5)
    assert "ne répond plus" in booth.status.text() and len(takes(window)) == 1
    booth.close()
    sound_card.query_hostapis = lambda _n: {"devices": [], "default_input_device": -1}
    window._open_recorder()
    assert booth.status.text() == "Aucun micro branché" and not booth.go.isEnabled()


@pytest.fixture
def music(window, tmp_path):
    data, times = drums(120, bars=3)
    window.import_files([write_sound(tmp_path / "musique.wav", data)])
    window.player.seek(0)
    window.append(window.engine.project.media[-1].id)
    return times


def test_the_rhythm_window_marks_cuts_and_jolts(window, music):
    window._open_rhythm()
    [rhythm] = window._rhythms
    assert rhythm.source.currentText() == "musique.wav"  # et pas le son du rush
    wait(rhythm.marks.isEnabled)
    assert "120 temps par minute" in rhythm.status.text()
    assert len(window.timeline._marks) == pytest.approx(len(music), abs=1)
    rhythm.every.setCurrentIndex(3)
    rhythm.every.activated.emit(3)
    frames = [start for start, _end in window.timeline._marks]
    assert frames == pytest.approx([round(t * 30) for t in music[::4]], abs=1)
    QTest.mouseClick(rhythm.shift, LEFT)
    assert window.timeline._marks[0][0] == pytest.approx(round(music[1] * 30), abs=1)
    QTest.mouseClick(rhythm.marks, LEFT)
    assert len(window.engine.project.shown_markers) == len(rhythm._frames)
    window.engine.run("add_markers", frames=[7])  # posé à la main
    rhythm.every.setCurrentIndex(4)
    rhythm.every.activated.emit(4)
    QTest.mouseClick(rhythm.marks, LEFT)  # un autre choix remplace le premier
    assert {m.at for m in window.engine.project.shown_markers} == {7, *rhythm._frames}
    QTest.mouseClick(rhythm.clear, LEFT)
    assert not window.engine.project.shown_markers and not rhythm.clear.isEnabled()
    rhythm.every.setCurrentIndex(3)
    rhythm.every.activated.emit(3)
    QTest.mouseClick(rhythm.shift, LEFT)
    QTest.mouseClick(rhythm.cuts, LEFT)
    project = window.engine.project
    main = project.on_track(project.main_track.id)
    assert [c.start for c in main[1:]] == [f for f in rhythm._frames if f < 120]
    QTest.mouseClick(rhythm.jolts, LEFT)
    main = window.engine.project.on_track(project.main_track.id)
    assert all(c.animation("scale") for c in main[1:])
    rhythm.kind.setCurrentIndex(1)
    rhythm.kind.activated.emit(1)
    assert rhythm.sensitivity.isVisible() and not rhythm.every.isVisible()
    rhythm.close()
    assert not window.timeline._marks


def test_a_setting_reacts_to_the_music(window, music):
    window._open_react()
    [react] = window._rhythms
    wait(react.go.isEnabled)
    assert "1 plan à animer" in react.status.text() and react.trace._values.max() > 0.9
    react.setting.setCurrentIndex(react.setting.findData("glow"))
    react.setting.activated.emit(0)
    react.amounts["glow"].changed.emit("glow", 0.8)
    QTest.mouseClick(react.go, LEFT)
    project = window.engine.project
    [shot] = project.on_track(project.main_track.id)
    values = [k.value for k in shot.animation("glow").keys]
    assert min(values) < 0.05 and max(values) == pytest.approx(0.8, abs=0.02)
    QTest.mouseClick(react.go, LEFT)
    assert window.engine.project.clips == project.clips
    window.engine.undo()
    window.engine.undo()
    react.close()


def test_the_equalizer_and_the_console_show_what_is_heard(sound_card, window):
    window.act_mixer.setChecked(True)
    window.engine.run("add_sound", track_id=0, kind="eq")
    wait(lambda: window.mixer.rack.equalizers)
    [curve] = window.mixer.rack.equalizers
    window.player.play()
    wait(lambda: curve._spectrum.any())
    at = curve._spectrum.argmax() / (len(curve._spectrum) - 1)
    assert 20 * 1000**at == pytest.approx(1000, rel=0.25)  # le bip du rush
    wait(lambda: "–" not in window.mixer.strips[0].loudness.text())
    window.player.pause()
    wait(lambda: not curve._spectrum.any())
    track = window.engine.project.tracks_of(AUDIO)[0]
    window.engine.run("set_track", track_id=track.id, enabled=False)
    window.mixer.choose(track.id)
    window.engine.run("add_sound", track_id=track.id, kind="eq")
    wait(lambda: window.mixer.rack.equalizers)
    window.player.play()
    pause(500)
    assert not window.mixer.rack.equalizers[0]._spectrum.any()  # une piste coupée se tait
    window.player.pause()


def test_a_puppet_nods_to_the_music(window, music):
    project = window.engine.project
    [shot] = project.on_track(project.main_track.id)
    window.engine.run("add_skeleton", clip_id=shot.id, box=[0.2, 0, 0.8, 1])
    window._open_react()
    [react] = window._rhythms
    wait(react.go.isEnabled)
    react.setting.setCurrentIndex(react.setting.findText("Angle : Tête"))
    react.setting.activated.emit(0)
    assert react.amounts["turn"].isVisible() and "1 plan" in react.status.text()
    QTest.mouseClick(react.go, LEFT)
    [animation] = window.engine.project.get_clip(shot.id).animations
    values = [k.value for k in animation.keys]
    assert animation.name == "pin4.turn" and max(values) == pytest.approx(15, abs=0.5)
    react.close()
