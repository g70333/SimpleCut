"""Annonce et installation d'une version, dans l'application réelle."""

import pytest

pytest.importorskip("PySide6.QtOpenGLWidgets", exc_type=ImportError)

from conftest import wait
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QMessageBox

from simplecut import update
from simplecut.core.model import ProjectError


def test_a_new_version_is_announced_then_installed(window, monkeypatch, tmp_path):
    release = update.Release("9.1.0", "- Du **neuf**", "https://x/a.exe", 10, "00")
    steps = []

    def fetch(_release, progress, _stop):
        progress(0.5)
        progress(1)
        return tmp_path / "a.exe"

    monkeypatch.setattr(update, "look", lambda: release)
    monkeypatch.setattr(update, "fetch", fetch)
    monkeypatch.setattr(update, "way", lambda: update.SETUP)
    monkeypatch.setattr(update, "launch_setup", lambda file: steps.append(file.name))
    assert not window._update_button.isVisible()
    window.updates.look()
    wait(lambda: window._update_button.isVisible())
    assert window._update_button.text() == "Mise à jour 9.1.0"
    window._update_button.click()
    dialog = window._update_window
    assert "9.1.0" in dialog.title.text() and "neuf" in dialog.notes.toPlainText()
    cancel = QMessageBox.StandardButton.Cancel
    monkeypatch.setattr(QMessageBox, "question", lambda *a: cancel)
    dialog.act.click()  # le montage n'est pas enregistré : on peut encore renoncer
    wait(lambda: window.updates.after is not None and not window.updates.busy)
    wait(lambda: dialog.act.text() == "Redémarrer maintenant")
    assert window.isVisible() and not window.restarting and not steps
    window.engine.mark_saved()
    dialog.act.click()
    assert window.restarting and not window.isVisible()
    window.updates.after()
    assert steps == ["a.exe"]


def test_the_window_says_where_things_stand(window, monkeypatch):
    answers = iter([None, ProjectError("Vérification impossible")])

    def look():
        answer = next(answers)
        if answer:
            raise answer

    monkeypatch.setattr(update, "look", look)
    window.open_home()
    window._home.updates.click()
    dialog = window._update_window
    wait(lambda: dialog.detail.text() == "SimpleCut est à jour.")
    dialog.act.click()
    wait(lambda: dialog.detail.text() == "Vérification impossible")
    dialog.auto.setChecked(False)
    window.updates.start()
    assert not window.updates._again.isActive()
    QSettings().remove("updates")
