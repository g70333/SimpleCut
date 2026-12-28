"""Fenêtre des paramètres, et micro branché pendant qu'une fenêtre l'attend."""

import types

import pytest

pytest.importorskip("PySide6.QtOpenGLWidgets", exc_type=ImportError)

from conftest import wait
from PySide6.QtCore import QSettings
from test_playback import Card
from test_record_ui import Microphone

from simplecut.playback import audio, devices
from simplecut.ui import home, theme


@pytest.fixture
def plugged(monkeypatch):
    """Noms de ce qui est branché, micros et sorties à la fois."""
    names = ["Enceintes", "Webcam"]

    def listed(_number=None, kind=None):
        found = [
            {"name": n, "max_output_channels": 2, "max_input_channels": 1, "hostapi": 0,
             "default_samplerate": 48000.0}
            for n in names
        ]  # fmt: skip
        return found[0] if kind else found

    def host(_number):
        return {"name": "Essai", "devices": list(range(len(names))),
                "default_input_device": 0, "default_output_device": 0}  # fmt: skip

    fake = types.SimpleNamespace(
        OutputStream=Card,
        InputStream=Microphone,
        default=types.SimpleNamespace(hostapi=0),
        query_devices=listed,
        query_hostapis=host,
        _initialize=lambda: None,
        _terminate=lambda: None,
    )
    monkeypatch.setitem(__import__("sys").modules, "sounddevice", fake)
    monkeypatch.setattr(Card, "opening", 0.01)
    monkeypatch.setattr(audio, "_WATCH", 0.1)
    monkeypatch.setattr(devices, "_state", lambda: tuple(names))
    monkeypatch.setattr(devices, "_known", None)
    monkeypatch.setattr(devices, "stale", False)
    return names


def items(choice):
    return [choice.itemText(i) for i in range(choice.count())]


def test_settings_apply_at_once_and_stay(plugged, window):
    window._open_settings()
    settings = window._settings
    settings.toggles[1].setChecked(False)
    assert not window.timeline.ripple and not window.act_ripple.isChecked()
    window.act_ripple.setChecked(True)
    assert settings.toggles[1].isChecked()
    settings.proxies.setChecked(False)
    assert not window.proxies.enabled
    settings.home.setChecked(False)
    assert not home.at_start()
    settings.theme.setCurrentIndex(settings.theme.findData("light"))
    settings.theme.activated.emit(0)
    assert theme.saved() == "light"
    assert [a.data() for a in window._theme_menu.actions() if a.isChecked()] == ["light"]


def test_the_sound_devices_can_be_chosen_and_come_and_go(plugged, window):
    window._open_settings()
    settings = window._settings
    assert items(settings.output) == ["Celle du système : Enceintes", "Enceintes", "Webcam"]
    plugged.append("Casque")
    wait(lambda: "Casque" in items(settings.output), 5)
    settings.output.setCurrentIndex(3)
    settings.output.activated.emit(3)
    assert window.player.output == "Casque" == QSettings().value("sound/output")
    plugged.remove("Casque")
    wait(lambda: "Casque (débranché)" in items(settings.output), 5)
    assert settings.output.currentData() == "Casque"
    settings.tester.click()
    wait(lambda: window.player.listened == 0, 5)


def test_a_microphone_plugged_while_the_window_waits_is_offered(plugged, window):
    window._open_recorder()
    booth = window._recording
    wait(booth.go.isEnabled, 5)
    plugged.append("Micro USB")
    wait(lambda: "Micro USB" in items(booth.source), 5)
    wait(booth.go.isEnabled, 5)
    booth.close()
