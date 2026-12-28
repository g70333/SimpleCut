"""Serveur de calcul : identité, envois, et tâches faites à distance."""

import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
from test_motion import film, studio, wanted  # noqa: F401

from simplecut.core.commands import Engine
from simplecut.core.model import ProjectError, to_dict
from simplecut.export.job import Settings, describe
from simplecut.media import peaks, proxy
from simplecut.media.source import probe, read_peaks
from simplecut.motion import follow
from simplecut.server import awake, identity, known, link
from simplecut.server import store as store_module
from simplecut.server.host import Host, near
from simplecut.server.store import Store, fingerprint_of, named
from simplecut.speech.transcript import MODELS


@pytest.fixture
def host(tmp_path, monkeypatch):
    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "data"))
    host = Host(tmp_path / "server", port=0)
    host.start()
    yield host
    host.close()


@pytest.fixture
def paired(host):
    return link.pair(f"127.0.0.1:{host.port}", host.authority.new_code(), "Portable")


def relay(kind, server, job, tmp_path, stop=None):
    path = tmp_path / "asked.json"
    path.write_text(json.dumps(job), encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, "-m", "simplecut", "server-job", kind, server.seen, str(path)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8",
    )  # fmt: skip
    messages = []
    for line in process.stdout:
        messages.append(json.loads(line))
        if stop and stop(messages[-1]):
            process.stdin.close()
    process.stdin.close()
    process.wait(20)
    return messages


# --- Identité


def test_pairing_gives_a_named_access(host, paired):
    assert list(host.authority.clients().values()) == ["Portable"]
    assert known.servers() == [paired] and paired.name
    with link.Link(paired) as line:
        assert line.check()["waiting"] == 0


def test_a_code_works_once_and_stops_after_five_errors(host):
    address, code = f"127.0.0.1:{host.port}", host.authority.new_code()
    link.pair(address, code.lower().replace("-", " "))
    with pytest.raises(ProjectError, match="Aucun code"):
        link.pair(address, code)
    code = host.authority.new_code()
    for _ in range(4):
        with pytest.raises(ProjectError, match="incorrect"):
            link.pair(address, "AAAA-AAAA-AAAA")
    with pytest.raises(ProjectError, match="Trop d'essais"):
        link.pair(address, "AAAA-AAAA-AAAA")
    with pytest.raises(ProjectError, match="Aucun code"):
        link.pair(address, code)


def test_an_old_code_is_refused(host, monkeypatch):
    code, now = host.authority.new_code(), time.time()
    monkeypatch.setattr(identity.time, "time", lambda: now + 601)
    with pytest.raises(ProjectError, match="Aucun code"):
        link.pair(f"127.0.0.1:{host.port}", code)


def test_a_proof_is_tied_to_one_server_and_one_request():
    right = identity.proof("ABCD-EFGH-JKLM", "client", "00" * 32, b"asked")
    assert right == identity.proof("abcdefghjklm", "client", "00" * 32, b"asked")
    others = [("client", "01" * 32, b"asked"), ("server", "00" * 32, b"asked")]
    others += [("client", "00" * 32, b"other"), ("client", "00" * 32, b"ask", b"ed")]
    assert right not in [identity.proof("ABCD-EFGH-JKLM", *other) for other in others]


def test_nothing_answers_without_a_certificate(host):
    import http.client
    import ssl

    context = ssl.create_default_context()
    context.check_hostname, context.verify_mode = False, ssl.CERT_NONE
    for verb, path in (
        ("GET", "/about"), ("POST", "/tasks/render"), ("GET", "/files/" + "0" * 64),
    ):  # fmt: skip
        line = http.client.HTTPSConnection("127.0.0.1", host.port, context=context, timeout=10)
        line.request(verb, path, b"{}")
        assert line.getresponse().status == 403
        line.close()


def test_a_forgotten_pc_is_refused(host, paired):
    host.authority.forget(*host.authority.clients())
    with link.Link(paired) as line, pytest.raises(ProjectError, match="pas appairé"):
        line.check()


def test_another_server_at_the_same_address_is_refused(host, paired, tmp_path):
    other = Host(tmp_path / "other", port=0)
    other.start()
    moved = known.Server(paired.seen, "x", f"127.0.0.1:{other.port}")
    with link.Link(moved, patience=60) as line, pytest.raises(ProjectError, match="appairage"):
        line.check()
    other.close()


def test_only_near_addresses_are_heard():
    for address in ("192.168.1.4", "10.8.0.2", "127.0.0.1", "100.101.2.3", "fe80::1%3", "::1"):
        assert near(address)
    assert not near("8.8.8.8") and not near("2001:4860:4860::8888") and not near("100.0.0.1")


def test_addresses_typed_by_hand():
    assert link.split("192.168.1.20") == ("192.168.1.20", 7420)
    assert link.split(" https://studio:9000/ ") == ("studio", 9000)
    assert link.split("[fe80::1]:9000") == ("fe80::1", 9000)
    assert link.split("fe80::1") == ("fe80::1", 7420)
    for wrong in ("", "studio:", "studio:abc", "studio:70000"):
        with pytest.raises(ProjectError):
            link.split(wrong)


def test_another_version_is_refused(paired, monkeypatch):
    monkeypatch.setattr(link, "__version__", "0.1")
    with link.Link(paired) as line, pytest.raises(ProjectError, match="même des deux côtés"):
        line.check()


# --- Envois


def test_a_file_travels_once_and_resumes(host, paired, tmp_path, monkeypatch):
    monkeypatch.setattr(link, "_PIECE", 1 << 20)
    data = np.random.default_rng(1).integers(0, 256, 5 << 20, np.uint8).tobytes()
    path = tmp_path / "Été.MP4"
    path.write_bytes(data)
    seen = []

    def cut(done, _total):
        seen.append(done)
        if done == 2 << 20:
            raise KeyboardInterrupt

    with link.Link(paired) as line:
        with pytest.raises(KeyboardInterrupt):
            line.send(str(path), cut)
        name = line.send(str(path), lambda done, _total: seen.append(done))
        assert seen == [n << 20 for n in (1, 2, 3, 4, 5, 5)]
        assert name.endswith(".mp4") and host.store.held(name).read_bytes() == data
        seen.clear()
        line.send(str(path), lambda done, _total: seen.append(done))
        assert seen == [5 << 20]


def test_a_damaged_file_is_not_kept(tmp_path):
    store = Store(tmp_path / "files", 1 << 20)
    chunks = [b"abc", b""]
    with pytest.raises(ProjectError, match="abîmé"):
        store.receive("0" * 64, 0, 3, 3, lambda _count: chunks.pop(0))
    assert store.have("0" * 64) == (0, False)


@pytest.mark.parametrize("name", ["../clients.json", "/etc/passwd", "0" * 63, "0" * 64 + ".a/b"])
def test_only_fingerprints_are_names(tmp_path, name):
    with pytest.raises(ProjectError, match="refusé"):
        Store(tmp_path / "files", 1 << 20).path(name)


def test_room_is_made_from_what_no_task_needs(tmp_path):
    store, names = Store(tmp_path / "files", 1000), []
    for number in range(3):
        source = tmp_path / str(number)
        source.write_bytes(bytes([number]) * 400)
        names.append(named(fingerprint_of(source), "a.mov"))
        if number == 2:
            for name in names[:2]:
                os.utime(store.path(name), (1000, 1000))
            store.needed = lambda: {names[0]}
        with open(source, "rb") as file:
            store.receive(names[-1], 0, 400, 400, file.read)
    assert [store.have(name)[1] for name in names] == [True, False, True]


# --- Tâches


def project(video):
    engine = Engine()
    engine.run("add_media", **probe(video))
    engine.run("set_format", fps="30", width=320, height=180)
    engine.run("add_clip", media_id=engine.project.media[0].id, start=0)
    return engine


def test_a_render_is_the_same_as_here(opengl, paired, video, tmp_path):
    engine = project(video)
    engine.run("add_title", start=0, text="Loin", font="Anton")
    output = tmp_path / "loin.mp4"
    job = describe(engine.project, str(output), Settings(hardware=False))
    messages = relay("render", paired, job, tmp_path)
    result = messages[-1]["result"]
    assert result["output"] == str(output) and result["frames"] == 150
    assert {"send", "fetch"} <= {m.get("step") for m in messages}
    assert any("done" in m for m in messages)
    here = tmp_path / "ici.mp4"
    subprocess.run(
        [sys.executable, "-m", "simplecut", "render-job", str(_written(tmp_path, job, here))]
    )
    assert output.read_bytes() == here.read_bytes()
    assert not [p for p in tmp_path.iterdir() if ".partial" in p.name]


def _written(tmp_path, job, output):
    path = tmp_path / "here.json"
    path.write_text(json.dumps(job | {"output": str(output)}), encoding="utf-8")
    return path


def test_images_come_back_in_their_folder(opengl, host, paired, video, tmp_path):
    engine = project(video)
    engine.run("trim_clip", clip_id=engine.project.clips[0].id, edge="end", frame=4)
    job = describe(engine.project, str(tmp_path / "suite.png"), Settings(format="png"))
    result = relay("render", paired, job, tmp_path)[-1]["result"]
    assert result["output"] == str(tmp_path / "suite")
    names = sorted(p.name for p in (tmp_path / "suite").iterdir())
    assert len(names) == result["frames"] and names[0] == "suite_000001.png"
    assert not list((tmp_path / "server" / "tasks").iterdir())  # rien ne traîne là-bas


def test_stopping_here_stops_there(opengl, host, paired, video, tmp_path):
    engine = project(video)
    for number in range(1, 11):
        engine.run("add_clip", media_id=engine.project.media[0].id, start=number * 120)
    output = tmp_path / "long.mp4"
    job = describe(engine.project, str(output), Settings(hardware=False, short_side=1080))
    messages = relay("render", paired, job, tmp_path, stop=lambda m: "done" in m)
    assert "result" not in messages[-1] and not output.exists()
    assert host.workshop.waiting == 0


def test_a_missing_font_is_said(opengl, paired, video, tmp_path):
    engine = project(video)
    engine.run("add_title", start=0, text="Loin", font="Police Inconnue")
    job = describe(engine.project, str(tmp_path / "x.mp4"), Settings())
    assert "Police Inconnue" in relay("render", paired, job, tmp_path)[-1]["error"]


def test_a_server_that_restarts_starts_the_task_again(opengl, host, paired, video, tmp_path):
    engine, again = project(video), []

    def stop_server(message):
        if "done" in message and not again:
            port = host.port
            host.close()
            again.append(Host(tmp_path / "server", port=port))
            again[0].start()

    job = describe(engine.project, str(tmp_path / "x.mp4"), Settings(hardware=False))
    messages = relay("render", paired, job, tmp_path, stop=stop_server)
    assert again and "result" in messages[-1]
    again[0].close()


def test_no_path_of_the_server_can_be_asked(paired, video, tmp_path):
    job = describe(project(video).project, "x.mp4", Settings())
    asked = {"project": job["project"], "settings": job["settings"], "families": []}
    with link.Link(paired) as line:
        with pytest.raises(ProjectError, match="Nom de fichier refusé"):
            line.ask("POST", "/tasks/render", asked)
        with pytest.raises(ProjectError, match="ne sait pas faire"):
            line.ask("POST", "/tasks/script", {"code": "1"})
        with pytest.raises(ProjectError, match="mal décrite"):
            line.ask("POST", "/tasks/speech", {})


def test_a_task_belongs_to_the_pc_that_asked(fake, host, paired, video):
    with link.Link(paired) as line:
        name = line.send(video)
        asked = {"files": [name], "model": "turbo", "language": "", "device": "cpu", "key": "k"}
        number = line.ask("POST", "/tasks/speech", asked)["id"]
        assert line.ask("POST", "/tasks/speech", asked)["id"] == number  # reçue deux fois
    other = link.pair(paired.address, host.authority.new_code(), "Autre")
    with link.Link(other) as line, pytest.raises(ProjectError, match="ne connaît plus"):
        line.ask("GET", f"/tasks/{number}")


def test_only_the_sound_leaves_for_a_transcript(fake, host, paired, video, tmp_path):
    from simplecut.speech.transcript import recall

    job = {"files": [video], "model": "turbo", "language": "", "device": "auto"}
    assert relay("speech", paired, job, tmp_path)[-1] == {"done": True}
    assert [w.text for w in recall(video, "turbo").words] == ["mot0", "mot1", "mot2", "mot3"]
    received = list((tmp_path / "server" / "files").iterdir())
    assert [p.suffix for p in received] == [".flac"]


def test_a_mask_comes_back(matting, paired, video, tmp_path):
    from simplecut.matting import subject

    engine = project(video)
    job = subject.job(engine.project, engine.project.clips[:1], "fast")
    messages = relay("subject", paired, job, tmp_path)
    ((path, mask),) = messages[-1]["masks"].items()
    assert path == video and os.path.getsize(mask) > 0
    assert mask == str(subject.place(video, subject.passages(
        engine.project, engine.project.clips[:1])[video], "fast"))  # fmt: skip


def test_pictures_for_a_slow_clip_come_back(matting, paired, video, tmp_path):
    from simplecut.media import between

    engine = project(video)
    clip = engine.project.clips[0]
    engine.run("trim_clip", clip_id=clip.id, edge="end", frame=clip.start + 8)
    engine.run("set_speed", clip_ids=[clip.id], speed="1/2")
    clips = [engine.project.get_clip(clip.id)]
    job = between.job(engine.project, clips)
    [[made, mask]] = relay("between", paired, job, tmp_path)[-1]["made"]
    assert mask == "" and made == str(between.places(job["files"][0])[0])
    engine.run("set_look", clip_ids=[clip.id], between=made)
    assert between.current(engine.project, engine.project.get_clip(clip.id))


# --- Gros envois et coupures


def test_a_long_check_is_followed_and_not_taken_for_an_error(host, paired, tmp_path, monkeypatch):
    """Relire des centaines de Go prend plus de temps que n'en attend une demande."""
    monkeypatch.setattr(link, "_PATIENCE", 0.5)
    monkeypatch.setattr(store_module, "_SOON", 0.1)
    path = tmp_path / "gros.mov"
    path.write_bytes(os.urandom(3 << 20))
    right = store_module.fingerprint_of

    def slow(path, progress=lambda done: None):
        progress(1 << 20)
        time.sleep(1.5)
        return right(path)

    monkeypatch.setattr(store_module, "fingerprint_of", slow)
    checked = []
    with link.Link(paired) as line:
        name = line.send(str(path), checking=lambda done, total: checked.append((done, total)))
    assert (1 << 20, 3 << 20) in checked
    assert host.store.held(name).read_bytes() == path.read_bytes()


def test_a_check_cut_by_a_restart_is_done_again(host, paired, tmp_path):
    path = tmp_path / "a.mov"
    path.write_bytes(os.urandom(2 << 20))
    name = named(fingerprint_of(path), path)
    (host.store.path(name).with_name(name + ".partial")).write_bytes(path.read_bytes())
    with link.Link(paired) as line:
        assert line.send(str(path)) == name
    assert host.store.have(name) == (2 << 20, True)


def test_an_announced_project_may_be_larger_than_the_reserved_room(tmp_path, monkeypatch):
    store, names = Store(tmp_path / "files", 1000), []
    for number in range(4):
        source = tmp_path / str(number)
        source.write_bytes(bytes([number]) * 400)
        names.append(named(fingerprint_of(source), "a.mov"))
    store.expect(dict.fromkeys(names, 400))
    assert store.busy
    for number, name in enumerate(names):
        with open(tmp_path / str(number), "rb") as file:
            store.receive(name, 0, 400, 400, file.read)
        os.utime(store.path(name), (1000, 1000))  # envoyé il y a des heures
    assert all(store.have(name)[1] for name in names)
    with pytest.raises(ProjectError, match="pas assez de place"):
        store.expect({"0" * 64: 1 << 60})


def test_a_silent_server_is_said_at_once_and_a_lost_one_is_waited_for(host, paired, monkeypatch):
    monkeypatch.setattr(link, "_FIRST", 0)
    line, _about = link.patient(paired, lambda: None)
    host.close()
    with pytest.raises(ProjectError, match="Aucun serveur|injoignable"):
        link.patient(paired, lambda: None)
    tries = []

    def lost():
        tries.append(1)
        if len(tries) == 2:
            raise KeyboardInterrupt

    line._lost = lost
    with pytest.raises(KeyboardInterrupt):
        line.ask("GET", "/about")


def test_sleep_is_held_only_while_there_is_work(monkeypatch):
    asked = []
    monkeypatch.setattr(awake.sys, "platform", "linux")
    monkeypatch.setattr(awake.Awake, "_inhibit", lambda self: asked.append(True))
    monkeypatch.setattr(awake.Awake, "_release", lambda self: asked.append(False))
    with awake.Awake() as held:
        held.hold(True)
    assert asked == [True, False]


def test_holding_sleep_really_works_here():
    with awake.Awake():
        pass


def test_an_unknown_server_needs_its_code(host, paired, tmp_path):
    other = Host(tmp_path / "other", port=0)
    other.start()
    with pytest.raises(ProjectError, match="Premier ajout"):
        link.move(f"127.0.0.1:{other.port}")
    other.close()
    assert known.servers() == [paired]
    assert link.state(paired) == (True, "En ligne")
    host.authority.forget(next(iter(host.authority.clients())))
    assert link.state(paired) == (False, "Appairage à refaire")


# --- Répartition et tâches courtes


def test_the_server_decides_who_does_what(host, paired, video, tmp_path):
    with link.Link(paired) as line:
        assert set(line.check()["duties"].values()) == {"server"}
    host.duties.give("peaks", "client")
    host.duties.give("media", "client")
    with link.Link(paired) as line:
        duties = line.check()["duties"]
    assert [name for name, side in duties.items() if side == "client"] == ["peaks", "media"]
    with pytest.raises(ProjectError, match="Répartition"):
        host.duties.give("script", "client")
    messages = relay("peaks", paired, {"path": video}, tmp_path)
    assert messages == [{"peaks": True}] and peaks.kept(video) is not None
    assert relay("media", paired, {"files": [video]}, tmp_path) == []
    assert not host.store.have(named(fingerprint_of(video), video))[1]


def test_peaks_and_proxies_come_back(host, paired, video, tmp_path, monkeypatch):
    messages = relay("peaks", paired, {"path": video}, tmp_path)
    assert messages[-1] == {"peaks": True} and any(m.get("step") == "send" for m in messages)
    assert (peaks.kept(video) == read_peaks(video)).all()
    job = {"path": video, "seconds": str(probe(video)["duration"])}
    messages = relay("proxy", paired, job, tmp_path)
    assert messages[-1] == {"proxy": proxy.find(video)}
    reader = proxy.ProxyReader(proxy.find(video))
    assert reader.picture_at(1) is not None
    reader.close()
    assert not any("step" in m and m["step"] == "send" and m["percent"] < 100 for m in messages)
    assert not list((tmp_path / "server" / "tasks").iterdir())


def test_a_lost_server_leaves_short_tasks_to_this_pc(host, paired, video, tmp_path):
    host.close()
    job = {"path": video, "seconds": str(probe(video)["duration"])}
    messages = relay("proxy", paired, job, tmp_path)
    assert messages[-1] == {"proxy": proxy.find(video)} and "error" not in messages[-1]
    asked = {"files": [video]}
    assert not any("sent" in m for m in relay("media", paired, asked, tmp_path))


def test_movement_is_the_same_as_here(host, paired, studio, tmp_path):  # noqa: F811
    asked = wanted(studio, 20, 10, 30)
    here = follow.trace(studio.project, asked, lambda _part: None)
    messages = relay("follow", paired, follow.job(to_dict(studio.project), asked), tmp_path)
    assert messages[-1] == {"path": [[s.x, s.y, s.size, s.turn, s.seen] for s in here]}


def test_rushes_leave_in_advance_and_only_once(host, paired, video, tmp_path):
    asked = {"files": [video, str(tmp_path / "parti.mp4")]}
    messages = relay("media", paired, asked, tmp_path)
    assert messages[0] == {"file": video} and messages[-1] == {"sent": video}
    assert host.store.have(named(fingerprint_of(video), video))[1]


def test_a_short_task_does_not_wait_for_a_long_one(host, paired, video, monkeypatch):
    began, free = [], threading.Event()

    def run(task):
        began.append(task.kind)
        if task.kind == "speech":
            free.wait(10)
        host.workshop._end(task, "done", {})

    monkeypatch.setattr(host.workshop, "_run", run)
    with link.Link(paired) as line:
        name = line.send(video)
        speech = {"files": [name], "model": next(iter(MODELS)), "language": "fr", "device": "cpu"}
        line.ask("POST", "/tasks/speech", speech)
        line.ask("POST", "/tasks/speech", speech)
        last = line.ask("POST", "/tasks/peaks", {"path": name})["id"]
        while line.ask("GET", f"/tasks/{last}?known=-1")["state"] != "done":
            time.sleep(0.05)
    assert sorted(began) == ["peaks", "speech"]
    free.set()


def test_a_file_being_read_is_replaced_a_little_later(tmp_path, monkeypatch):
    path, replace, refused = tmp_path / "cles.json", os.replace, []

    def busy(source, target):  # comme Windows, quand un autre programme lit le fichier
        if len(refused) < 3:
            refused.append(source)
            raise PermissionError(5, "Accès refusé")
        replace(source, target)

    monkeypatch.setattr(identity.os, "replace", busy)
    identity.write_secret(path, b"neuf")
    assert path.read_bytes() == b"neuf" and [p.name for p in tmp_path.iterdir()] == ["cles.json"]


def test_two_tasks_may_send_the_same_file(host, paired, tmp_path, monkeypatch):
    path = tmp_path / "gros.bin"
    path.write_bytes(os.urandom(5 << 20))
    monkeypatch.setattr(link, "_PIECE", 1 << 18)
    names = []

    def send() -> None:
        with link.Link(paired) as line:
            names.append(line.send(str(path)))

    threads = [threading.Thread(target=send) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert len(names) == 3 and len(set(names)) == 1
    assert host.store.have(names[0])[1]
