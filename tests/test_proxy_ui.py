"""Proxies dans l'application réelle."""

import pytest

pytest.importorskip("PySide6.QtOpenGLWidgets", exc_type=ImportError)

from conftest import wait
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMenu
from test_color_ui import LEFT

from simplecut.media import proxy
from simplecut.ui import media_panel


@pytest.fixture
def choose(window, tmp_path, monkeypatch):
    """Choisit une ligne du menu d'un média, et renvoie toutes celles qu'il proposait."""
    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "data"))
    monkeypatch.setattr(proxy, "suits", lambda media: media.has_video)  # le rush d'essai est petit
    window.proxies._known = ()
    window.proxies.follow(window.engine.project.media)

    def pick(label=""):
        offered = []

        class Menu(QMenu):
            def exec(self, _place):
                offered.extend(a.text() for a in self.actions() if a.text())
                for action in self.actions():
                    if label and action.text() == label:
                        action.trigger()

        monkeypatch.setattr(media_panel, "QMenu", Menu)
        view = window.media.list
        view.item(0).setSelected(True)
        view.setCurrentItem(view.item(0))
        window.media._menu(view.visualItemRect(view.item(0)).center())
        return offered

    return pick


def light(window):
    """L'aperçu lit-il le proxy, et rien d'autre ?"""
    with window.player._condition:
        settled = bool(window.player._queue)
    opened = {key[2] for key in list(window.player._video._pool._readers)}
    return settled and any("proxies" in path for path in opened)


def test_a_proxy_is_made_used_and_removed(window, choose):
    proxies, button = window.proxies, window._light
    wait(lambda: window.player._queue and not light(window))
    assert not button.isVisible() and "Supprimer le proxy" not in choose()
    choose("Créer un proxy")
    [path] = proxies.waiting
    assert proxies.state(path) == "proxy 0 %"
    wait(lambda: proxies.ready)
    wait(lambda: light(window))
    assert button.isVisible() and button.isChecked() and proxies.state(path) == "proxy"
    QTest.mouseClick(button, LEFT)
    wait(lambda: window.player._queue and not light(window))
    QTest.mouseClick(button, LEFT)
    wait(lambda: light(window))
    assert "Créer un proxy" not in choose("Supprimer le proxy")
    wait(lambda: window.player._queue and not light(window))
    assert not button.isVisible() and proxy.find(path) is None


def test_it_can_be_stopped(window, choose, tmp_path):
    choose("Créer un proxy")
    assert "Arrêter le proxy" in choose("Arrêter le proxy")
    assert not window.proxies.waiting and window.proxies._process is None
    assert not list(tmp_path.glob("data/proxies/*"))
    choose("Créer un proxy")
    window.engine.run("delete_clips", clip_ids=[c.id for c in window.engine.project.clips])
    window.engine.run("remove_media", media_id=window.engine.project.media[0].id)
    assert not window.proxies.waiting  # le média n'est plus là
