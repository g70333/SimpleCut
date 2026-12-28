"""Montage partagé à travers un vrai serveur, entre deux « PC » aux dossiers séparés."""

import queue
import time

import pytest

from simplecut.core.commands import Engine
from simplecut.core.model import ProjectError
from simplecut.server import known, link, session
from simplecut.server.host import Host


class Pc:
    """Ce que l'interface fait des nouvelles, dans un seul fil."""

    def __init__(self, server, number):
        self.news, self.people, self.states = queue.Queue(), [], []
        self.over = ""
        self.session = session.Session(server, number, lambda *news: self.news.put(news))
        self.engine = Engine()
        self.engine.join(self.session.enter())
        self.session.start()

    @property
    def project(self):
        return self.engine.project

    def hear(self):
        while not self.news.empty():
            kind, value = self.news.get()
            if kind == "ops":
                self.session.receive(value)
            elif kind == "again":
                self.session.receive_all(value)
            elif kind == "arrived":
                self.session.arrived(value)
            elif kind == "people":
                self.people = value
            elif kind == "over":
                self.over = value
            else:
                self.states.append(value)


def until(condition, *people, seconds=20):
    limit = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < limit, [p.over for p in people]
        for person in people:
            person.hear()
        time.sleep(0.01)


class Paired(known.Server):
    """Un serveur dont le certificat reste celui de ce « PC », même quand le dossier change."""

    folder = None

    def __init__(self, server):
        super().__init__(server.seen, server.name, server.address)
        object.__setattr__(self, "folder", server.folder)


@pytest.fixture
def host(tmp_path):
    host = Host(tmp_path / "server", port=0)
    host.start()
    yield host
    host.close()


@pytest.fixture
def duo(host, engine, tmp_path, monkeypatch):
    """Ana partage son montage, Bob le rejoint."""
    address = f"127.0.0.1:{host.port}"
    engine.run("add_clip", media_id=engine.project.media[0].id)
    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "ana"))
    server = Paired(link.pair(address, host.authority.new_code(), "Ana"))
    number = session.share(server, "Devlog", engine.project)
    ana = Pc(server, number)
    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "bob"))
    server = Paired(link.pair(address, host.authority.new_code(), "Bob"))
    assert session.listed(server)[0]["name"] == "Devlog"
    # Bob n'a pas ce rush, alors que l'envoi d'Ana vient peut-être de le noter dans son dossier.
    monkeypatch.setattr(session._Files, "_originals", lambda self: self._own or {})
    bob = Pc(server, number)
    yield ana, bob
    ana.session.close()
    bob.session.close()


def titles(person):
    return sorted(c.title.text for c in person.project.clips if c.title)


def test_media_and_actions_reach_the_other(duo, video):
    ana, bob = duo
    assert ana.project.media[0].path == video
    assert "attente" in bob.project.media[0].path
    bob.engine.run("add_title", start=0, text="De Bob")
    until(lambda: "attente" not in bob.project.media[0].path, ana, bob)
    with open(video, "rb") as here, open(bob.project.media[0].path, "rb") as there:
        assert here.read() == there.read()
    ana.engine.run("add_title", start=0, text="D'Ana")
    until(lambda: titles(ana) == titles(bob) == ["D'Ana", "De Bob"], ana, bob)
    until(lambda: not ana.session.room.waiting and not bob.session.room.waiting, ana, bob)
    assert [c.id for c in ana.project.clips] == [c.id for c in bob.project.clips]
    until(lambda: [p["name"] for p in ana.people] == ["Bob"], ana, bob)
    bob.session.show(42, 0)
    until(lambda: ana.people[0].get("frame") == 42, ana, bob)
    bob.session.close()
    until(lambda: not ana.people, ana)


def test_a_cut_line_catches_up(duo, host, tmp_path):
    ana, bob = duo
    until(lambda: ana.people, ana, bob)
    port = host.port
    host.close()
    ana.engine.run("add_title", start=0, text="Seule")
    bob.engine.run("add_title", start=0, text="Aussi")
    until(lambda: any("perdue" in s for s in ana.states), ana, bob)
    again = Host(tmp_path / "server", port=port)
    again.start()
    until(lambda: titles(ana) == titles(bob) == ["Aussi", "Seule"], ana, bob, seconds=40)
    ana.engine.undo()
    until(lambda: titles(bob) == ["Aussi"], ana, bob)
    again.close()


def test_a_long_session_is_folded_for_everyone(duo, host, monkeypatch, tmp_path):
    from simplecut.server import rooms

    monkeypatch.setattr(rooms, "_MANY", 20)
    ana, bob = duo
    ana.engine.run("add_title", start=0, text="Avant")
    for number in range(30):
        person = (ana, bob)[number % 2]
        person.engine.run("toggle_marker", frame=number)
        if number % 5 == 0:
            until(lambda: not ana.session.room.waiting + bob.session.room.waiting, ana, bob)
    marks = lambda p: len(p.project.markers)  # noqa: E731
    until(lambda: marks(ana) == marks(bob) == 30, ana, bob)
    kept = lambda p: len(p.session.room.history.ops)  # noqa: E731
    until(lambda: kept(ana) == kept(bob) <= 21, ana, bob)
    late = Pc(ana.session.server, ana.session.number)
    assert marks(late) == 30 and titles(late) == ["Avant"]
    late.session.close()


def test_a_withdrawn_project_is_over(duo):
    ana, bob = duo
    with pytest.raises(ProjectError, match="Seul le PC"):
        session.withdraw(bob.session.server, bob.session.number)
    session.withdraw(ana.session.server, ana.session.number)
    until(lambda: "plus partagé" in bob.over, ana, bob)
    assert bob.project.clips


def test_no_path_can_be_chosen_by_someone_else(duo, host, tmp_path):
    ana, bob = duo
    info = {
        "path": "/etc/passwd", "name": "x", "duration": "1", "has_video": True, "has_audio": False,
    }  # fmt: skip
    op = {
        "id": "z",
        "by": "z",
        "label": "",
        "view": 0,
        "first": 900000,
        "do": [["add_media", info]],
    }
    with link.Link(bob.session.server) as line:
        line.ask("POST", f"/rooms/{bob.session.number}/{'0' * 32}", {"ops": [op], "here": None})
    until(lambda: len(ana.project.media) == 2, ana, bob)
    assert ana.project.media[1].path == ""
