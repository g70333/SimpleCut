"""Aucun morceau de l'interface ne s'ouvre dans une fenêtre à lui."""

import pytest
from conftest import pause
from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import QDialog, QMainWindow, QMenu, QWidget


class Watch(QObject):
    """Retient ce qui s'affiche hors d'une fenêtre, d'un dialogue ou d'un menu."""

    def __init__(self):
        super().__init__()
        self.found = []

    def eventFilter(self, thing, event) -> bool:
        if event.type() == QEvent.Type.Show and isinstance(thing, QWidget) and thing.isWindow():
            if not isinstance(thing, (QMainWindow, QDialog, QMenu)):
                self.found.append(f"{type(thing).__name__} {thing.objectName()}")
        return False


@pytest.fixture
def watch(app):
    found = Watch()
    app.installEventFilter(found)
    yield found.found
    app.removeEventFilter(found)


def test_the_application_opens_in_one_window(watch, window):
    pause(200)
    assert not watch


@pytest.mark.parametrize(
    "opening",
    ["open_home", "_open_settings", "_open_export", "_open_converter", "_open_scripts",
     "_open_captions", "_open_updates", "_open_recorder", "_open_rhythm",
     "_open_react", "_open_queue", "_open_servers", "_open_cowork"],
)  # fmt: skip
def test_each_window_opens_alone(watch, window, opening):
    getattr(window, opening)()
    pause(200)
    assert not watch
