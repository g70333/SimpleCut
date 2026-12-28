"""Montage à plusieurs : tous obtiennent le même résultat, quel que soit l'ordre d'arrivée."""

import json
import random
from dataclasses import replace

import pytest

from simplecut.core.commands import Engine
from simplecut.core.model import ProjectError
from simplecut.core.shared import SLOTS, Room, own_number


class Hub:
    """Un serveur en mémoire. Rien n'arrive tant que l'on n'a pas demandé `carry`."""

    def __init__(self, project, names="ab"):
        self.base, self.log = project, []
        self.people = {}
        for slot, name in enumerate(names):
            self.join(name, slot)

    def join(self, name, slot):
        engine, out = Engine(), []
        room = Room(self.base, list(self.log), name, slot, out.append)
        engine.join(room)
        self.people[name] = [engine, room, out, len(self.log)]
        return engine

    def send(self, name, count=None):
        out = self.people[name][2]
        for _ in range(len(out) if count is None else count):
            self.log.append(json.loads(json.dumps(out.pop(0))))

    def fetch(self, name):
        person = self.people[name]
        person[1].receive(json.loads(json.dumps(self.log[person[3] :])))
        person[3] = len(self.log)

    def carry(self):
        for name in self.people:
            self.send(name)
        for name in self.people:
            self.fetch(name)

    def states(self):
        return [person[1].history.project for person in self.people.values()]


@pytest.fixture
def hub(engine):
    engine.run("add_clip", media_id=engine.project.media[0].id)
    return Hub(engine.project)


def same(hub):
    first, *rest = hub.states()
    return all(state == first for state in rest)


def test_two_clips_added_at_once_both_stay(hub):
    a, b = hub.people["a"][0], hub.people["b"][0]
    a.run("add_title", start=0, text="Un")
    b.run("add_title", start=0, text="Deux")
    here = {c.title.text: c.id for c in b.project.clips if c.title}
    b.run("set_title", clip_ids=[here["Deux"]], size=99)
    hub.carry()
    assert same(hub)
    titles = {c.title.text: c for c in a.project.clips if c.title}
    assert set(titles) == {"Un", "Deux"} and titles["Deux"].title.size == 99
    assert titles["Deux"].id == here["Deux"]  # la sélection de l'autre reste juste


def test_undo_only_takes_back_its_own_actions(hub):
    a, b = hub.people["a"][0], hub.people["b"][0]
    a.run("add_title", start=0, text="Un")
    hub.carry()
    b.run("add_title", start=30, text="Deux")
    hub.carry()
    assert a.undo_label and b.undo_label
    a.undo()
    hub.carry()
    assert same(hub) and [c.title.text for c in b.project.clips if c.title] == ["Deux"]
    a.redo()
    hub.carry()
    assert same(hub) and len([c for c in b.project.clips if c.title]) == 2
    assert a.redo_label is None


def test_an_action_on_what_is_gone_has_no_effect(hub):
    a, b = hub.people["a"][0], hub.people["b"][0]
    ids = [c.id for c in a.project.clips]
    a.run("delete_clips", clip_ids=ids)
    b.run("set_look", clip_ids=ids[:1], exposure=1)
    hub.carry()
    assert same(hub) and not b.project.clips
    with pytest.raises(ProjectError):
        b.run("set_look", clip_ids=ids[:1], exposure=1)
    assert not hub.people["b"][2]


def test_each_one_looks_at_their_own_sequence(hub):
    a, b = hub.people["a"][0], hub.people["b"][0]
    a.run("nest", clip_ids=[c.id for c in a.project.clips], name="Intro")
    inside = next(m.id for m in a.project.media if m.is_sequence)
    a.run("open_sequence", sequence_id=inside)
    a.run("add_title", start=0, text="Dedans")
    hub.carry()
    assert same(hub) and a.project.current == inside and b.project.current == 0
    b.run("delete_clips", clip_ids=[c.id for c in b.project.clips])
    b.run("remove_media", media_id=inside)
    hub.carry()
    assert same(hub) and a.project.current == 0  # la séquence ouverte n'existe plus


def test_leaving_keeps_the_project(hub):
    a = hub.people["a"][0]
    a.run("add_title", start=0, text="Un")
    project = a.project
    a.leave()
    assert a.project == project and a.room is None and a.undo_label is None
    a.run("add_title", start=0, text="Deux")
    assert len(hub.people["a"][2]) == 1


def test_numbers_never_meet():
    for slot in range(SLOTS):
        assert own_number(own_number(5000, slot), slot) == own_number(5000, slot) >= 5000
    assert len({own_number(5000, slot) // 1024 for slot in range(SLOTS)}) == SLOTS


@pytest.mark.parametrize("seed", range(12))
def test_any_order_gives_the_same_project(engine, seed):
    """Des gens agissent, annulent, envoient et reçoivent au hasard, et tous finissent d'accord."""
    chance = random.Random(seed)
    media = engine.project.media[0].id
    engine.run("add_clip", media_id=media)
    hub = Hub(engine.project, "abc")

    def act(engine):
        clips = [c.id for c in engine.project.clips]
        some = chance.sample(clips, min(len(clips), chance.randint(1, 3)))
        sequences = [m.id for m in engine.project.media if m.is_sequence]
        name, args = chance.choice(
            [
                ("add_clip", {"media_id": media}),
                ("add_title", {"start": chance.randint(0, 300), "text": str(chance.random())}),
                ("split", {"frame": chance.randint(1, 300)}),
                ("delete_clips", {"clip_ids": some[:1], "ripple": chance.random() < 0.5}),
                ("set_look", {"clip_ids": some, "exposure": chance.random()}),
                ("nest", {"clip_ids": some}),
                ("open_sequence", {"sequence_id": chance.choice([0, *sequences])}),
                ("toggle_marker", {"frame": chance.randint(0, 200)}),
                ("set_speed", {"clip_ids": some[:1], "speed": chance.choice([0.5, 2])}),
            ]
        )
        try:
            engine.run(name, **args)
        except ProjectError:
            pass

    for turn in range(150):
        name = chance.choice("abc")
        engine, _room, out, _seen = hub.people[name]
        what = chance.random()
        if what < 0.5:
            act(engine)
        elif what < 0.6:
            engine.undo()
        elif what < 0.65:
            engine.redo()
        elif what < 0.85 and out:
            hub.send(name, 1)
        else:
            hub.fetch(name)
        if turn == 100:
            for name in "abc":
                hub.fetch(name)
            count = len(hub.log) // 2
            hub.log.append({"fold": count})
    hub.carry()
    assert same(hub), "les montages diffèrent"
    assert not any(person[1].waiting for person in hub.people.values())
    # Quelqu'un qui arrive ensuite, avec tout depuis le début replié ou non, voit la même chose.
    late = Room(hub.base, [], "z", 5, lambda op: None)
    late.receive(hub.log)
    assert replace(late.history.project, next_id=0) == replace(hub.states()[0], next_id=0)
