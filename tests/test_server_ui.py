"""Fenêtre des serveurs, et tâches lourdes confiées à l'un d'eux depuis l'interface."""

import threading
from dataclasses import replace

import pytest
from conftest import wait

pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QSettings

from simplecut.export.job import Settings, describe
from simplecut.media import proxy
from simplecut.server import known, link
from simplecut.server.duties import DUTIES, Duties
from simplecut.server.host import Host
from simplecut.server.store import fingerprint_of, named
from simplecut.ui import servers, thumbnails
from simplecut.ui.duties import DutiesWindow
from simplecut.ui.queue import DONE, FAILED


@pytest.fixture
def host(tmp_path, monkeypatch):
    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "data"))
    host = Host(tmp_path / "server", port=0)
    host.start()
    yield host
    host.close()
    QSettings().remove("server")


@pytest.fixture
def paired(host, window):
    server = link.pair(f"127.0.0.1:{host.port}", host.authority.new_code())
    servers.choose(server.seen)
    window.inspector.screen.refresh_servers()
    return server


def test_a_server_is_added_with_its_code(host, window):
    window.act_servers.trigger()
    dialog = window._servers
    assert not dialog.add.isEnabled() and not dialog.choice.useful
    dialog.address.setText(f"127.0.0.1:{host.port}")
    dialog.code.setText("AAAA-AAAA-AAAA")
    host.authority.new_code()
    dialog.add.click()
    wait(lambda: "incorrect" in dialog.status.text())
    dialog.code.setText(host.authority.new_code())
    dialog.add.click()
    wait(lambda: "dans la liste" in dialog.status.text())
    assert servers.chosen() == known.servers()[0]
    assert window.inspector.screen.server.currentData() == servers.chosen().seen
    dialog._forget(known.servers()[0])
    assert servers.chosen() is None and not dialog.choice.useful


def test_known_servers_show_their_state_and_move_without_a_code(paired, host, window):
    servers.choose("")
    window.act_servers.trigger()
    dialog = window._servers
    row = lambda: dialog._rows[paired.seen]  # noqa: E731
    wait(lambda: row().state.text() == "En ligne")
    row().name.click()
    assert servers.chosen() == paired and row().name.isChecked()
    # Le serveur a changé d'adresse : l'ancienne ne répond plus.
    known.keep([replace(paired, address="127.0.0.1:9")])
    dialog.refresh()
    dialog._look_around()
    wait(lambda: row().state.text() == "Injoignable")
    dialog.address.setText(paired.address)
    assert dialog.add.isEnabled() and not dialog.code.text()
    dialog.add.click()
    wait(lambda: "dans la liste" in dialog.status.text())
    assert known.servers() == [paired]
    wait(lambda: row().state.text() == "En ligne")
    dialog.reject()


def test_this_pc_is_lent_and_taken_back(window, tmp_path, monkeypatch):
    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "data"))
    window.act_servers.trigger()
    dialog, lending = window._servers, window.lending
    dialog.lend.click()
    wait(lambda: lending.addresses or lending.error)
    assert not lending.error
    dialog.new_code.click()
    port = lending.addresses[0].rpartition(":")[2]
    link.pair(f"127.0.0.1:{port}", dialog.shown_code.text(), "Portable")
    wait(lambda: dialog._shown_guests and "Portable" in dialog._shown_guests.values())
    assert not dialog.shown_code.text()
    dialog.lend.click()
    assert not lending.on and not dialog.where.isVisible()
    QSettings().remove("server")


def test_an_export_goes_to_the_chosen_server(paired, window, tmp_path):
    window.act_export.trigger()
    dialog, output = window._export, tmp_path / "loin.mp4"
    assert dialog.settings.server.isVisible()
    assert dialog.settings.server.currentData() == paired.seen
    dialog._path.setText(str(output))
    dialog._begin()
    task = window.queue.tasks[0]
    assert task.server == paired
    wait(lambda: task.over, 60)
    assert task.state == DONE and output.exists(), task.text
    assert paired.name in task.text


def test_a_lost_server_leaves_the_task_to_this_pc(paired, host, window, tmp_path):
    window.act_export.trigger()
    dialog, output = window._export, tmp_path / "ici.mp4"
    known.keep([known.Server(paired.seen, "Atelier", "127.0.0.1:0")])
    dialog._path.setText(str(output))
    dialog._begin()
    task = window.queue.tasks[0]
    wait(lambda: task.over, 60)
    assert task.state == FAILED
    window.queue.retry_here(task)
    again = window.queue.tasks[0]
    assert again.server is None
    wait(lambda: again.over, 60)
    assert again.state == DONE and output.exists()


def test_a_cancelled_export_stops_on_the_server(paired, host, window, tmp_path):
    window.act_export.trigger()
    window._export._path.setText(str(tmp_path / "x.mp4"))
    window._export._begin()
    wait(lambda: host.workshop.waiting, 60)
    window.queue.cancel(window.queue.tasks[0])
    assert not window.queue.tasks
    wait(lambda: not host.workshop.waiting and not servers._leaving, 20)
    assert not [p for p in tmp_path.iterdir() if ".partial" in p.name]


def test_a_subject_is_isolated_by_the_server(matting, paired, window):
    clip = window.engine.project.clips[0]
    window.timeline.select({clip.id})
    window._isolate("fast")
    wait(lambda: window.engine.project.get_clip(clip.id).look.subject, 60)


def test_subtitles_come_from_the_server(fake, paired, window):
    window._open_captions()
    dialog = window._captions
    assert paired.name in dialog._note.text()
    before = len(window.engine.project.clips)
    dialog.create()
    wait(lambda: "sous-titres ajoutés" in dialog._status.text(), 60)
    assert len(window.engine.project.clips) > before


# --- Répartition, envoi d'avance et reprise


def test_rushes_leave_as_soon_as_a_server_is_chosen(host, window):
    server = link.pair(f"127.0.0.1:{host.port}", host.authority.new_code())
    paths = {m.path for m in window.engine.project.media if m.path}
    assert paths and not window.courier._sent
    servers.choose(server.seen)
    wait(lambda: {path for _seen, path in window.courier._sent} == paths)
    for path in paths:
        assert host.store.have(named(fingerprint_of(path), path))[1]
    servers.choose("")
    assert window.courier._process is None


def test_proxies_and_waveforms_come_from_the_server(paired, host, window, monkeypatch):
    done, end = [], host.workshop._end
    monkeypatch.setattr(
        host.workshop, "_end", lambda task, *rest: (done.append(task.kind), end(task, *rest))
    )
    monkeypatch.setattr(thumbnails, "LONG", 0)
    monkeypatch.setattr(proxy, "SHORT", 90)
    media = next(m for m in window.engine.project.media if m.has_video and m.path)
    maker = thumbnails.Thumbnails()
    maker.peaks(media)
    wait(lambda: maker.peaks(media) is not None)
    maker.close()
    window.proxies.follow(window.engine.project.media)
    window.proxies.add([media])
    wait(lambda: media.path in window.proxies.ready)
    assert set(done) == {"peaks", "proxy"}


def test_the_lender_shares_out_the_work(window, tmp_path, monkeypatch):
    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "data"))
    dialog = DutiesWindow(window)
    dialog.show()
    kept = Duties(tmp_path / "data" / "server")
    assert set(dialog.choices) == set(DUTIES) and not dialog.reset.isEnabled()
    choice = dialog.choices["render"]
    choice.setCurrentIndex(1)
    choice.activated.emit(1)
    assert kept.all()["render"] == "client" and dialog.reset.isEnabled()
    dialog.reset.click()
    assert set(kept.all().values()) == {"server"} and choice.currentText() == "Serveur"
    dialog.reject()


def test_an_export_goes_on_here_when_the_server_is_lost(paired, host, window, tmp_path):
    window._open_queue()
    free = threading.Event()
    host.workshop._run = lambda task: free.wait(30)
    output = tmp_path / "suite.mp4"
    window.queue.add([describe(window.engine.project, str(output), Settings())], [None])
    [task] = window.queue.tasks
    wait(lambda: host.workshop.waiting)
    host.stop()
    host._server.server_close()
    wait(lambda: task.lost)
    row = window._queue_window._rows[task]
    assert row._again.isVisible()
    row._again.click()
    free.set()
    [task] = window.queue.tasks
    wait(lambda: task.over)
    assert task.state == DONE and task.server is None and output.exists()
