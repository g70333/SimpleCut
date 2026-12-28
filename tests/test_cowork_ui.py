"""Montage à plusieurs dans l'interface, avec quelqu'un d'autre sur le même serveur."""

import pytest
from conftest import wait

pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QSettings
from test_session import Paired, Pc, titles

from simplecut.core.model import Project
from simplecut.server import known, link, session
from simplecut.server.host import Host


@pytest.fixture
def other(window, tmp_path, monkeypatch):
    """Quelqu'un d'autre, avec son propre dossier, et le serveur dont les deux se servent."""
    host = Host(tmp_path / "server", port=0)
    host.start()
    address = f"127.0.0.1:{host.port}"
    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "other"))
    server = Paired(link.pair(address, host.authority.new_code(), "Bob"))
    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "data"))
    link.pair(address, host.authority.new_code(), "Ana")
    yield server
    window.cowork.leave()
    host.close()
    QSettings().remove("server")


def shared(window):
    window.act_cowork.trigger()
    dialog = window._cowork_window
    wait(lambda: "Aucun" in dialog.status.text() or dialog.rooms.count())
    return dialog


def test_a_project_is_shared_and_edited_together(other, window):
    dialog = shared(window)
    dialog.share.click()
    wait(lambda: window.cowork.session)
    bob = Pc(other, session.listed(other)[0]["id"])

    def both(condition):
        def ready():
            bob.hear()
            return condition()

        wait(ready)

    both(lambda: "Bob" in dialog.present.text())
    assert window._people_button.text() == "2"
    clip = window.engine.project.clips[0].id
    window.timeline.select({clip})
    window.engine.run("add_title", start=0, text="Ici")
    bob.engine.run("add_title", start=0, text="Là-bas")
    both(lambda: titles(bob) == titles(window.engine) == ["Ici", "Là-bas"])
    assert window.timeline.selection == {clip}
    bob.session.show(30, 0)
    both(lambda: window.timeline._heads == [("Bob", 30)])
    window.timeline.viewport().grab()
    window.act_undo.trigger()
    both(lambda: titles(bob) == ["Là-bas"])
    dialog.leave.click()
    assert window.engine.room is None and titles(window.engine) == ["Là-bas"]
    both(lambda: not bob.people)
    bob.session.close()


def test_joining_replaces_the_open_project(other, window, engine, monkeypatch):
    number = session.share(other, "Devlog", engine.project)
    monkeypatch.setattr(window, "_keep_changes", lambda: True)
    window._path = "/tmp/mien.scut"
    dialog = shared(window)
    assert "Devlog" in dialog.rooms.item(0).text()
    dialog.join.click()
    wait(lambda: window.cowork.session)
    assert window._path is None and not window.engine.project.clips
    assert window.cowork.session.number == number
    window._load(Project(), None)  # ouvrir un autre projet quitte le partage
    assert window.cowork.session is None


def test_a_withdrawn_project_leaves_a_copy(other, window):
    dialog = shared(window)
    dialog.share.click()
    wait(lambda: window.cowork.session)
    session.withdraw(known.servers()[0], window.cowork.session.number)
    wait(lambda: window.cowork.session is None)
    assert window.engine.project.clips and "plus partagé" in dialog.status.text()


def test_this_pc_can_be_the_server(window, tmp_path, monkeypatch):
    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "data"))
    window.lending.start()
    wait(lambda: window.lending.addresses or window.lending.error)
    dialog = shared(window)
    assert dialog.server.currentData() == "own"
    dialog.share.click()
    wait(lambda: window.cowork.session)
    window.engine.run("add_title", start=0, text="Ici")
    wait(lambda: not window.cowork.session.room.waiting)
    window.cowork.leave()
    window.lending.stop()
    QSettings().remove("server")
