"""Assistant : ses outils, et une discussion entière face à de faux services."""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PIL import Image
from test_rhythm import drums, write_sound

from simplecut.assist import models, tools
from simplecut.assist.agent import KEY, SYSTEM, context, converse
from simplecut.assist.tools import TOOLS, use
from simplecut.core.commands import Engine
from simplecut.core.model import ProjectError, from_dict, to_dict
from simplecut.media.source import probe
from simplecut.script.api import Session
from simplecut.speech.transcript import Transcript, Word


@pytest.fixture
def session(engine):
    session = Session(engine)
    good(session, "add_clip", media=media(session))
    return session


def media(session):
    return session.model.media[0].id


def good(session, name, /, **values):
    answer, done = use(session, name, values)
    assert done, answer
    return answer


def bad(session, name, /, **values):
    before = session.model
    answer, done = use(session, name, values)
    assert not done and session.model is before
    return answer


def main(session):
    model = session.model
    return [c for c in model.clips if c.track_id == model.main_track.id]


def test_tools_edit_the_montage(session):
    clip = main(session)[0].id
    assert "partie droite" in good(session, "split", at=2, clip=clip)
    left, right = main(session)
    assert (left.length, right.length) == (60, 60)
    good(session, "set_settings", clips=[left.id], settings={"scale": 1.5, "volume": -6})
    good(session, "set_transition", clip=right.id, kind="circle", duration=0.4)
    good(session, "animate", clip=right.id, setting="scale", keys=[{"at": 0, "value": 1}])
    good(session, "set_speed", clip=right.id, speed=2)
    good(session, "add_title", text="Bonjour", start=0.5, duration=1, style={"size": 60})
    title = next(c for c in session.model.clips if c.title)
    good(session, "edit_title", clip=title.id, text="Salut", style={"color": "#ff0000"})
    good(session, "set_marker", at=1, name="Début")
    good(session, "set_marker", at=1, name="Intro")
    text = good(session, "read_timeline")
    for part in ("'rush.mp4'", "scale=1.5", "volume=-6", "circle", "Salut", "'Intro'", "animé"):
        assert part in text
    good(session, "delete_clips", clips=[left.id])
    assert [c.id for c in main(session)] == [right.id] and main(session)[0].start == 0
    good(session, "trim_clip", clip=right.id, end=0.5)
    assert main(session)[0].length == 15


def test_colors_are_set_and_read(session):
    clip = main(session)[0].id
    settings = {"lift_x": 0.1, "gain": -0.2, "curve": [[0, 0], [0.5, 0.6], [1, 1]]}
    good(session, "set_settings", clips=[clip], settings=settings)
    session.engine.run("set_look", clip_ids=[clip], lut="/tables/Film chaud.cube", flip_h=True)
    text = good(session, "read_timeline")
    for part in (
        "lift_x=0.1",
        "gain=-0.2",
        "[0,0 0.5,0.6 1,1]",
        "lut='Film chaud.cube'",
        "flip_h=oui",
    ):
        assert part in text
    assert "saturation" not in text and "/tables" not in text
    assert "entre 0 et 1" in bad(
        session, "set_settings", clips=[clip], settings={"curve": [[0, 2]]}
    )
    bad(session, "set_settings", clips=[clip], settings={"curve": [[0.5, 0.1], [0.5, 0.2]]})
    bad(session, "set_settings", clips=[clip], settings={"lut": "/etc/passwd"})


def test_zones_are_added_set_and_read(session):
    good(session, "split", at=2)
    left, right = (clip.id for clip in main(session))
    done = good(session, "add_zone", clips=[left, right], shape="ellipse")
    assert done == f"Ajouté : zone 1 du clip {left}, zone 1 du clip {right}"
    good(session, "add_zone", clips=[left], shape="all", color="#3a6fd0")
    good(session, "set_settings", clips=[left, right], zone=1, settings={"exposure": 1, "x": 0.2})
    good(session, "set_settings", clips=[left], zone=2, settings={"shape": "gradient", "tint": 0.1})
    keys = [{"at": 0, "value": 0}, {"at": 1, "value": 1}]
    good(session, "animate", clip=left, setting="amount", keys=keys, zone=1)
    text = good(session, "read_timeline")
    assert text.count("zone 1 (shape='ellipse' exposure=1 x=0.2)") == 2 and "zone1.amount" in text
    assert "zone 2 (shape='gradient' tint=0.1 hue=0.6078" in text and "zones=" not in text
    good(session, "remove_zone", clip=left, zone=1)
    for name, values in (
        ("remove_zone", {"clip": left, "zone": 1}),
        ("set_settings", {"clips": [left], "zone": 1, "settings": {"exposure": 1}}),
        ("set_settings", {"clips": [left], "zone": 2, "settings": {"scale": 1}}),
        ("set_settings", {"clips": [left], "settings": {"soft": 1}}),
        ("add_zone", {"clips": [left], "shape": "star"}),
        ("add_zone", {"clips": [left], "shape": "all", "color": "bleu"}),
        ("animate", {"clip": left, "setting": "scale", "keys": keys, "zone": 2}),
        ("animate", {"clip": left, "setting": "amount", "keys": keys}),
    ):
        bad(session, name, **values)


def test_nodes_are_added_linked_and_read(session):
    clip = main(session)[0].id
    assert good(session, "add_node", clip=clip, kind="effect", settings={"glow": 0.5}).endswith("3")
    good(session, "add_node", clip=clip, kind="mask", after=3)
    good(session, "set_settings", clips=[clip], node=4, settings={"x": 0.2, "shape": "rectangle"})
    good(session, "add_node", clip=clip, kind="blend", settings={"mode": "screen"})
    good(session, "link_node", clip=clip, node=5, source=1, entry=1)
    keys = [{"at": 0, "value": 0}, {"at": 1, "value": 1}]
    good(session, "animate", clip=clip, setting="glow", keys=keys, node=3)
    text = good(session, "read_timeline")
    assert "nœud 5 (blend mode='screen' entrées 3, 1, libre)" in text and "nodes=" not in text
    assert "nœud 4 (mask" in text and "x=0.2" in text and "node3.glow" in text
    bad(session, "link_node", clip=clip, node=3, source=5)
    bad(session, "set_settings", clips=[clip], node=9, settings={"glow": 1})
    bad(session, "set_settings", clips=[clip], node=3, zone=1, settings={"glow": 1})
    good(session, "remove_node", clip=clip, node=4)
    bad(session, "remove_node", clip=clip, node=1)


def test_a_camera_is_added_and_animated(session):
    clip = main(session)[0].id
    good(session, "add_rig", kind="camera", settings={"z": 0.2})
    good(session, "add_rig", kind="light", clips=[clip], settings={"light_color": "#ffb060"})
    camera = next(c for c in session.model.clips if c.rig == "camera")
    keys = [{"at": 0, "value": -20}, {"at": 1, "value": 20}]
    good(session, "animate", clip=camera.id, setting="turn_y", keys=keys)
    text = good(session, "read_timeline")
    assert "caméra" in text and "light_color='#ffb060'" in text and "space=oui" in text
    bad(session, "add_rig", kind="drone")
    bad(session, "add_rig", kind="light", settings={"light_color": "rouge"})


def test_a_screen_is_removed_and_put_back(session, tmp_path):
    Image.new("RGB", (160, 90), (70, 185, 85)).save(tmp_path / "studio.png")
    session.engine.run("add_media", **probe(str(tmp_path / "studio.png")))
    good(session, "add_clip", media=session.model.media[-1].id)
    gray, green = (clip.id for clip in main(session))
    assert good(session, "remove_screen", clips=[green]) == f"Fait : clip {green}, fond #46b955"
    good(session, "set_settings", clips=[green], settings={"screen_soft": 0.2})
    text = good(session, "read_timeline")
    assert "screen='#46b955'" in text and "screen_soft=0.2" in text
    assert "Aucun fond" in bad(session, "remove_screen", clips=[green, gray])
    assert "#rrggbb" in bad(session, "remove_screen", clips=[gray], color="vert")
    good(session, "remove_screen", clips=[gray], color="#3a6fd0")
    done = good(session, "remove_screen", clips=[gray, green], restore=True)
    assert done == f"Fait : clip {gray}, fond remis ; clip {green}, fond remis"
    assert "screen=" not in good(session, "read_timeline")
    good(session, "add_zone", clips=[green], shape="rectangle")
    good(session, "set_settings", clips=[green], zone=1, settings={"erase": 1, "invert": True})
    assert "erase=1" in good(session, "read_timeline")


def test_silences_are_found_then_cut(session):
    clip = main(session)[0].id
    found = good(session, "find_silences", clip=clip).splitlines()
    spans = [tuple(map(float, line.split(" à "))) for line in found]
    passages = [{"start": a, "end": b} for a, b in spans]
    good(session, "cut_passages", clip=clip, passages=passages)
    assert len(main(session)) > 1 and session.model.duration < 60


def test_a_wrong_call_changes_nothing(session):
    clip = main(session)[0].id
    assert "manque" in bad(session, "split")
    assert "inconnu" in bad(session, "split", at=1, clip=clip, where=2)
    assert "nombre" in bad(session, "split", at="1")
    assert "nombre" in bad(session, "split", at=float("nan"))
    assert "entre" in bad(session, "set_settings", clips=[clip], settings={"scale": 90})
    assert "choix" in bad(session, "set_transition", clip=clip, kind="star")
    assert "liste" in bad(session, "delete_clips", clips=[])
    bad(session, "delete_clips", clips=[999])
    bad(session, "add_clip", media=999)
    bad(session, "set_settings", clips=[clip, 999], settings={"scale": 2})  # le premier non plus
    assert "inconnu" in bad(session, "run_python", code="1")


def test_speech_is_read_and_becomes_subtitles(session, monkeypatch):
    assert "Texte" in good(session, "read_speech")
    said = Transcript("fr", (Word(0.2, 0.6, "Bonjour"), Word(0.7, 1, "toi."), Word(2, 2.5, "Fin")))
    monkeypatch.setattr(tools, "recall", lambda *_args: said)
    lines = good(session, "read_speech").splitlines()
    assert lines[0].startswith("0.20 à 1.00") and lines[0].endswith("Bonjour toi.")
    assert len(lines) == 2 and len(good(session, "read_speech", start=1.5).splitlines()) == 1
    good(session, "add_subtitles")
    assert [c.title.text for c in session.model.clips if c.title] == ["Bonjour toi.", "Fin"]


# --- Discussion


class Service:
    """Rend les réponses prévues, dans l'ordre, et garde les demandes reçues."""

    def __init__(self):
        self.asked, self.answers = [], []
        service = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_GET(self):
                self._send(200, json.dumps({"models": [{"name": "petit"}]}).encode())

            def do_POST(self):
                size = int(self.headers["Content-Length"])
                service.asked.append((self.headers, json.loads(self.rfile.read(size))))
                self._send(*service.answers.pop(0))

            def _send(self, status, body):
                kind = "text/event-stream" if body.startswith(b"event") else "application/json"
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self):
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def service(monkeypatch):
    service = Service()
    monkeypatch.setattr(models, "OLLAMA", service.url)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", service.url)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    yield service
    service.close()


def claude_says(*blocks, stop="end_turn"):
    start = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-6",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 1000, "output_tokens": 1},
    }
    events = [{"type": "message_start", "message": start}]
    for index, block in enumerate(blocks):
        kind = block["type"]
        empty = {"text": {"text": ""}, "tool_use": {"input": {}}, "thinking": {"thinking": ""}}
        first = block | empty[kind]
        if kind == "thinking":
            first["signature"] = ""
            deltas = [{"type": "signature_delta", "signature": block["signature"]}]
        elif kind == "text":
            deltas = [{"type": "text_delta", "text": block["text"]}]
        else:
            deltas = [{"type": "input_json_delta", "partial_json": json.dumps(block["input"])}]
        events.append({"type": "content_block_start", "index": index, "content_block": first})
        events += [{"type": "content_block_delta", "index": index, "delta": d} for d in deltas]
        events.append({"type": "content_block_stop", "index": index})
    delta = {"stop_reason": stop, "stop_sequence": None}
    events.append({"type": "message_delta", "delta": delta, "usage": {"output_tokens": 100}})
    events.append({"type": "message_stop"})
    return 200, "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def tool_use(name, number=1, /, **values):
    return {"type": "tool_use", "id": f"toolu_{number}", "name": name, "input": values}


def ollama_says(*parts, done="stop"):
    lines = [{"message": part, "done": False} for part in parts]
    lines.append({"message": {"content": ""}, "done": True, "done_reason": done})
    return 200, "".join(json.dumps(line) + "\n" for line in lines).encode()


def test_claude_edits_then_answers(session, service):
    pytest.importorskip("anthropic")
    clip, said, acts = main(session)[0].id, [], []
    thought = {"type": "thinking", "thinking": "", "signature": "abc"}
    service.answers = [
        claude_says(thought, tool_use("split", at=1, clip=clip), stop="tool_use"),
        claude_says(tool_use("split", 2, at="?"), tool_use("read_timeline", 3), stop="tool_use"),
        claude_says({"type": "text", "text": "Coupé à 1 s."}),
        claude_says({"type": "text", "text": "De rien."}),
    ]
    model = models.Claude("claude-opus-5-6", "clé".encode().hex(), SYSTEM)
    history, cost = converse(
        model, session, [], "Coupe à 1 s", said.append, lambda *act: acts.append(act)
    )
    assert "".join(said) == "Coupé à 1 s." and len(main(session)) == 2
    assert acts == [("Coupe", True), ("Coupe", False), ("Lecture du montage", True)]
    assert cost == pytest.approx(3 * (1000 * 4 + 100 * 20) / 1e6)
    headers, first = service.asked[0]
    assert model.key in headers["Authorization"] and len(first["tools"]) == len(TOOLS)
    assert history[1]["content"][0] == thought  # rendu tel quel
    results = service.asked[2][1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["toolu_2", "toolu_3"] and results[0]["is_error"]
    json.dumps(history)

    longer, _cost = converse(model, session, history, "Merci")
    sent = service.asked[3][1]["messages"]
    assert sent[: len(history)] == history and longer[: len(history)] == history


def test_claude_problems_are_explained(session, service):
    pytest.importorskip("anthropic")
    model = models.Claude("claude-opus-5-6", "k", SYSTEM)
    clip = main(session)[0].id
    refused = {"type": "error", "error": {"type": "authentication_error", "message": "no"}}
    cases = (
        ((401, json.dumps(refused).encode()), "Clé API"),
        (claude_says(tool_use("split", at=1, clip=clip), stop="refusal"), "refusé"),
        (claude_says(tool_use("split", at=1, clip=clip), stop="max_tokens"), "trop longue"),
    )
    for answer, text in cases:
        service.answers = [answer]
        with pytest.raises(ProjectError, match=text):
            converse(model, session, [], "Coupe")
    assert len(main(session)) == 1


def test_a_local_model_edits_then_answers(session, service):
    clip = main(session)[0].id
    call = {"function": {"index": 0, "name": "split", "arguments": {"at": 1, "clip": clip}}}
    service.answers = [
        ollama_says({"thinking": "Je coupe."}, {"content": "", "tool_calls": [call]}),
        ollama_says({"content": "C'est "}, {"content": "coupé."}),
    ]
    session.selection = [clip]
    model, said = models.Local("petit", SYSTEM), []
    history, cost = converse(model, session, [], "Coupe à 1 s", said.append)
    assert said == ["C'est ", "coupé."] and len(main(session)) == 2 and cost == 0
    sent = service.asked[1][1]
    assert [m["role"] for m in sent["messages"]] == ["system", "user", "assistant", "tool"]
    assert sent["messages"][3]["tool_name"] == "split" and sent["options"]["num_ctx"] >= 16000
    assert context(session) in history[0]["content"]

    service.answers = [(404, b'{"error": "model not found"}')]
    with pytest.raises(ProjectError, match="model not found"):
        converse(model, session, [], "Coupe")
    service.answers = [ollama_says({"content": "a"}, done="length")]
    with pytest.raises(ProjectError, match="place"):
        converse(model, session, [], "Coupe")


def test_no_local_service(monkeypatch):
    monkeypatch.setattr(models, "OLLAMA", "http://127.0.0.1:9")
    with pytest.raises(ProjectError, match="Ollama"):
        models.local_models()


def test_the_separate_process_returns_the_montage(session, service, tmp_path):
    pytest.importorskip("anthropic")
    clip = main(session)[0].id
    service.answers = [
        claude_says(tool_use("split", at=1, clip=clip), stop="tool_use"),
        claude_says({"type": "text", "text": "Fait."}),
    ]
    task = {
        "kind": "claude",
        "model": "claude-opus-5-6",
        "text": "Coupe",
        "history": [],
        "project": to_dict(session.model),
        "selection": [],
        "frame": 0,
    }
    path = tmp_path / "task.json"
    path.write_text(json.dumps(task), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "simplecut", "assist-job", str(path)],
        env=os.environ | {KEY: "secret"},
        capture_output=True,
        timeout=60,
    )
    messages = [json.loads(line) for line in result.stdout.splitlines()]
    assert {"action": "Coupe", "good": True} in messages and {"text": "Fait."} in messages
    final = messages[-1]
    assert len(from_dict(final["project"]).clips) == 4 and b"secret" not in result.stdout
    replay = Engine(session.model)
    replay.run_many([(name, values) for name, values in final["commands"]])
    assert to_dict(replay.project) == final["project"]


def test_the_assistant_works_on_sound(session):
    clip = main(session)[0].id
    sound = session.model.partners(session.model.get_clip(clip))[0].id
    assert good(session, "add_sound", kind="echo", clips=[clip]) == "Ajouté : effet sonore 1"
    good(session, "set_sound", sound=1, clips=[clip], settings={"time": 0.4, "on": False})
    keys = [{"at": 0, "value": 0}, {"at": 1, "value": 1}]
    good(session, "animate", clip=clip, setting="mix", keys=keys, sound=1)
    good(session, "set_track", track=1, volume=-4, solo=True)
    good(session, "add_sound", chain="glue", output=True)
    [echo] = session.model.get_clip(sound).look.sounds
    assert (echo.time, echo.on) == (0.4, False)
    read = good(session, "read_timeline")
    assert "effet sonore 1 (echo" in read and "on=non" in read
    assert "en solo, volume=-4" in read and "Sortie du son : effet sonore 1" in read

    assert "un seul des trois" in bad(session, "add_sound", kind="echo")
    assert "pistes de son" in bad(session, "add_sound", kind="echo", track=9)
    assert "Réglage inconnu" in bad(
        session, "set_sound", sound=1, clips=[clip], settings={"bits": 4}
    )
    assert "introuvable" in bad(session, "set_sound", sound=7, clips=[clip], settings={"mix": 1})
    assert "solo" in bad(session, "set_track", output=True, solo=True)
    good(session, "set_sound", sound=1, clips=[clip], remove=True)
    assert not session.model.get_clip(sound).look.sounds


def test_the_assistant_reads_made_sounds(session):
    """Il n'en pose plus, mais un ancien projet peut en contenir."""
    session.engine.run("add_made", kind="whoosh", start=30, pitch=2)
    assert "son fabriqué whoosh (length=" in good(session, "read_timeline")


def test_the_assistant_works_with_the_rhythm(session, tmp_path):
    data, times = drums(120, bars=2)
    session.engine.run("add_media", **probe(write_sound(tmp_path / "musique.wav", data)))
    media = session.model.media[-1].id
    session.engine.run("add_clip", media_id=media, start=0, track_id=0)
    music = session.model.clips[-1].id
    shot = session.model.on_track(session.model.main_track.id)[0].id
    told = good(session, "use_rhythm", clip=music, find="beats", use="list")
    assert int(told.split()[0]) == pytest.approx(len(times), abs=1)
    assert "targets" in bad(session, "use_rhythm", clip=music, find="beats", use="cut")
    good(session, "use_rhythm", clip=music, find="hits", use="markers")
    assert session.model.shown_markers
    good(session, "use_rhythm", clip=music, find="beats", use="zoom", every=2, targets=[shot])
    assert session.model.get_clip(shot).animation("scale")
    good(session, "react_to_sound", clips=[shot], sound=music, setting="glow", peak=0.5)
    assert session.model.get_clip(shot).animation("glow")
    before = len(session.model.on_track(session.model.main_track.id))
    good(session, "use_rhythm", clip=music, find="beats", use="cut", every=2, targets=[shot])
    assert len(session.model.on_track(session.model.main_track.id)) > before


def test_surround(session):
    assert "son en stéréo" in good(session, "read_timeline")
    good(session, "set_speakers", layout="7.1")
    assert session.model.speakers == 8
    track = next(t for t in session.model.tracks if t.kind == "audio")
    sound = next(c for c in session.model.clips if c.track_id == track.id)
    good(session, "set_settings", clips=[sound.id], settings={"around": 90, "spread": 0})
    index = [t.id for t in session.model.tracks if t.kind == "audio"].index(track.id) + 1
    good(session, "set_track", track=index, around=-90)
    good(session, "set_track", output=True, sub=0.5)
    text = good(session, "read_timeline")
    assert "surround 7.1" in text and "around=-90" in text and "reach" not in text
    bad(session, "set_speakers", layout="9.1")
