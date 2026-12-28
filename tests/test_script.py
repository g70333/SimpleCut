"""Scripts : l'API, l'exécution à part et la ligne de commande."""

import json
import subprocess
import sys

import av
import numpy as np
import pytest
from conftest import add_h264

from simplecut.core.commands import Engine
from simplecut.core.model import ProjectError, from_dict, to_dict
from simplecut.core.storage import load, save
from simplecut.media.source import probe
from simplecut.script.api import SETTINGS, ZONE_SETTINGS, Clip, Project, Session, Zone
from simplecut.script.examples import EXAMPLES, reference
from simplecut.script.runner import ScriptError, execute


@pytest.fixture
def session(engine):
    return Session(engine)


@pytest.fixture
def project(session):
    return Project(session)


@pytest.fixture
def tl(project):
    project.timeline.add(project.media[0])
    return project.timeline


def spans(track):
    return [(round(c.start, 2), round(c.end, 2)) for c in track.clips]


def test_extracts_are_placed_in_seconds(project):
    rush, track = project.find("rush"), project.timeline.video[0]
    first = track.append(rush[1:2.5])
    track.append(rush[3:])
    assert spans(track) == [(0, 1.5), (1.5, 2.5)]
    assert first.media == rush and first.sound.track.kind == "audio"
    assert track.insert(rush[0:1], 1.5).start == 1.5
    assert spans(track) == [(0, 1.5), (1.5, 2.5), (2.5, 3.5)]
    with pytest.raises(ProjectError):
        rush[3:2]
    with pytest.raises(ProjectError):
        project.find("absent")


def test_same_file_is_imported_once(project, video):
    assert project.add(video) == project.media[0] and len(project.media) == 1


def test_clip_settings_read_and_write(tl):
    clip = tl.clips[0]
    clip.scale = 1.5
    clip.set(x=0.2, flip_h=True)
    clip.volume = -6  # porté par le son lié
    assert (clip.scale, clip.x, clip.flip_h, clip.sound.volume) == (1.5, 0.2, True, -6)
    assert clip._data.look.volume == 0
    with pytest.raises(AttributeError):
        clip.scael = 2
    with pytest.raises(ProjectError):
        clip.scale = 1000


def test_nodes_are_added_linked_animated_and_removed(tl):
    clip = tl.video[0].clips[0]
    assert clip.nodes == []
    blur = clip.add_node("effect", blur=0.3)
    mask = clip.add_node("mask", after=blur, shape="rectangle")
    fill = clip.add_node("fill", linked=False, fill="#ff0000")
    mix = clip.add_node("blend", mode="screen")
    mix.link(fill, 1)
    blur.glow = 0.4
    mask.pick("#3a6fd0")
    mask.animate("x", {0: -0.2, 2: 0.3}, ease="linéaire")
    assert (blur.glow, blur.blur, clip.glow, mix.mode) == (0.4, 0.3, 0, "screen")
    assert [node and node.number for node in mix.inputs] == [3, 5, None]
    assert mask.keys("x") == {0: -0.2, 2: 0.3} and repr(mask) == "<Nœud 4, masque>"
    for wrong in (
        lambda: blur.set(shake=1),
        lambda: blur.set(inputs=[1]),
        lambda: clip.add_node("flou"),
        lambda: clip.add_node("color", left=3),
        lambda: blur.link(mix),
        lambda: tl.video[0].clips[0].nodes[0].remove(),
    ):
        with pytest.raises(ProjectError):
            wrong()
    mask.remove()
    assert not clip._data.animations and len(clip.nodes) == 5
    clip.clear_nodes()
    assert clip.nodes == []


def test_a_camera_and_a_light_are_added(tl):
    clip = tl.video[0].clips[0]
    camera = tl.camera(z=0.2, lens=60)
    camera.animate("turn_y", -20, 20)
    light = tl.light(1, 2, [clip], light_color="#ffb060")
    assert clip.space and (camera.start, camera.duration) == (0, tl.duration)
    assert (light.start, light.duration, light.light_color) == (1, 2, "#ffb060")
    assert set(camera.keys("turn_y").values()) == {-20, 20}
    with pytest.raises(ProjectError):
        tl.camera(taille=3)


def test_every_setting_is_exposed():
    assert all(isinstance(getattr(Clip, name), property) for name in SETTINGS)
    assert all(isinstance(getattr(Zone, name), property) for name in ZONE_SETTINGS)


def test_zones_are_added_set_animated_and_removed(tl):
    clip = tl.video[0].clips[0]
    face = clip.add_zone("ellipse", x=-0.2, exposure=0.5)
    sky = clip.add_zone("all")
    sky.pick("#3a6fd0")
    face.set(soft=1, saturation=1.2)
    face.exposure = 0.8
    sky.curve = [(0, 0), (0.5, 0.4), (1, 1)]
    assert (face.exposure, face.soft, face.shape) == (0.8, 1, "ellipse")
    assert sky.hue == pytest.approx(0.608, abs=0.001) and sky.hue_width < 0.1
    assert sky.curve[1] == (0.5, 0.4) and clip.exposure == 0
    face.animate("x", {0: -0.2, 2: 0.3}, ease="linéaire")
    assert face.keys("x") == {0: -0.2, 2: 0.3}
    assert clip._data.look_at(30).zone(1).x == pytest.approx(0.05)
    assert [repr(zone) for zone in clip.zones] == ["<Zone 1, ellipse>", "<Zone 2, toute l'image>"]
    face.remove()
    assert [zone.number for zone in clip.zones] == [2] and not clip._data.animations
    for wrong in (
        lambda: face.exposure,
        lambda: face.set(exposure=1),
        lambda: clip.add_zone("étoile"),
        lambda: clip.add_zone(scale=2),
        lambda: sky.set(scale=2),
        lambda: sky.set(lift=3),
        lambda: sky.pick("bleu"),
        lambda: sky.animate("curve", 0, 1),
    ):
        with pytest.raises(ProjectError):
            wrong()
    with pytest.raises(AttributeError):
        sky.expo = 1


def test_a_screen_is_found_and_removed(project, tmp_path):
    """Une seconde devant un fond bleu, puis une devant un fond vert."""
    path, back = tmp_path / "studio.mp4", ((40, 70, 200), (70, 185, 85))
    with av.open(str(path), "w") as container:
        stream = add_h264(container, 12)
        stream.width, stream.height, stream.pix_fmt = 160, 90, "yuv420p"
        for number in range(60):
            image = np.full((90, 160, 3), back[number // 30], np.uint8)
            image[30:, 60:100] = 128
            frame = av.VideoFrame.from_ndarray(image, "rgb24")
            frame.pts = number
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    track = project.timeline.video[0]
    clip = track.append(project.add(str(path)))

    def seen(color):
        return [int(color[i : i + 2], 16) for i in (1, 3, 5)]

    clip.remove_screen(screen_soft=0.1)  # au milieu du clip
    assert seen(clip.screen) == pytest.approx(back[1], abs=12) and clip.screen_soft == 0.1
    assert seen(clip.find_screen(0.2)) == pytest.approx(back[0], abs=12)
    assert seen(clip.find_screen(99)) == pytest.approx(back[1], abs=12)
    clip.remove_screen("#00b140")
    assert clip.screen == "#00b140" and clip.screen_soft == 0.1
    clip.screen = ""
    assert clip._data.look.cutout is None
    gray, title = track.append(project.find("rush")), project.timeline.title("Bonjour", 0, 1)
    for wrong, message in (
        (gray.remove_screen, "Aucun fond de couleur vive"),
        (gray.sound.find_screen, "Aucun fond de couleur vive"),
        (title.find_screen, "pas d'image à analyser"),
        (lambda: clip.remove_screen("vert"), "#rrggbb"),
    ):
        with pytest.raises(ProjectError, match=message):
            wrong()


def test_animation_replaces_the_previous_one(tl):
    clip = tl.video[0].clips[0]
    clip.animate("opacity", {0: 0, 1.5: 1}, ease="linéaire")
    assert clip.keys("opacity") == {0: 0, 1.5: 1}
    assert clip._data.look_at(15).opacity == pytest.approx(1 / 3)
    clip.animate("opacity", 1, 0.5, ease="smooth")
    assert list(clip.keys("opacity").values()) == [1, 0.5]
    clip.animate("volume", 0, -20)
    assert clip.sound.keys("volume") and not clip._data.animation("volume")
    with pytest.raises(ProjectError):
        clip.animate("fade_in", 0, 1)


def test_cut_move_trim_and_delete(tl):
    clip = tl.video[0].clips[0]
    right = clip.split(1)
    assert spans(tl.video[0]) == [(0, 1), (1, 4)]
    right.trim(end=3)
    right.transition("circle", 0.4)
    right.speed = 2
    assert right.duration == 1 and right.speed == 2
    right.transition(None)
    assert right._data.transition is None
    clip.delete()
    assert not clip.exists and "supprimé" in repr(clip)
    assert spans(tl.video[0]) == [(0, 1)] and len(tl.audio[0].clips) == 1


def test_titles(tl):
    title = tl.title("Bonjour", 1, 2, size=60)
    title.text = "Salut"
    title.style(color="#ff0000")
    assert (title.start, title.duration, title.text) == (1, 2, "Salut")
    assert title.media is None and title._data.title.size == 60


def test_silences_follow_the_sound(tl):
    """Le rush de test bipe un dixième de seconde au début de chaque seconde."""
    clip = tl.video[0].clips[0]
    found = clip.silences(shortest=0.5, margin=0)
    assert len(found) == 4
    for second, (start, end) in enumerate(found):
        assert start == pytest.approx(second + 0.1, abs=0.07)
        assert end == pytest.approx(second + 1, abs=0.07)
    clip.set_speed(2)
    assert clip.silences(shortest=0.2, margin=0)[1][0] == pytest.approx(0.55, abs=0.07)


def test_removing_silences_closes_the_gaps(tl):
    clip = tl.video[0].clips[0]
    gone = clip.remove_silences(shortest=0.5, margin=0.05)
    pieces = tl.video[0].clips
    assert len(pieces) == 4 and tl.duration == pytest.approx(4 - gone)
    assert all(a.end == b.start for a, b in zip(pieces, pieces[1:], strict=False))
    assert [(c.start, c.end) for c in tl.audio[0].clips] == [(c.start, c.end) for c in pieces]


def test_remove_merges_passages_and_can_empty_the_clip(tl):
    clip = tl.video[0].clips[0]
    assert clip.remove([(2, 3), (2.5, 3.5), (-5, 0.5)]) == 2
    assert spans(tl.video[0]) == [(0, 1.5), (1.5, 2)]
    for clip in tl.video[0].clips:
        clip.remove([(0, 10)])
    assert tl.duration == 0


@pytest.mark.parametrize("name", EXAMPLES)
def test_examples_run(session, name, capsys):
    timeline = Project(session).timeline
    timeline.add(Project(session).media[0]).split(2)
    execute(EXAMPLES[name], session)


def test_reference_covers_the_api():
    text = reference()
    assert "remove_silences(level=-40" in text and "scale" in text and "dissolve" in text
    assert "link(source, entry=0)" in text and text.count("  pick(color)") == 2


def test_last_value_is_shown_and_errors_point_at_the_script(session, capsys):
    execute("a = 20\na * 2 + 2", session)
    assert capsys.readouterr().out == "42\n"
    execute("import sys\nsys.exit()", session)
    with pytest.raises(ScriptError) as error:
        execute("def f():\n    return 1 / 0\nf()", session)
    assert error.value.line == 2 and "ZeroDivisionError" in str(error.value)
    assert "Ligne 3 : f()" in str(error.value) and "runner.py" not in str(error.value)
    with pytest.raises(ScriptError) as error:
        execute("x = (", session)
    assert error.value.line == 1


# --- Dans un autre processus


def launch(tmp_path, engine, source, **more):
    task = {"source": source, "project": to_dict(engine.project), "selection": [], "frame": 0}
    path = tmp_path / "tâche.json"
    path.write_text(json.dumps(task | {"folder": str(tmp_path)} | more), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "simplecut", "script-job", str(path)],
        capture_output=True, timeout=60, stdin=subprocess.DEVNULL,
    )  # fmt: skip
    return [json.loads(line) for line in result.stdout.splitlines()], result


def test_result_comes_back_as_one_step(tmp_path, engine):
    source = (
        "clip = timeline.add(project.media[0])\nclip.split(1)\nclip.scale = 2\n"
        "timeline.selection = [clip]\ntimeline.playhead = 1.5\nprint('été')"
    )
    messages, _ = launch(tmp_path, engine, source)
    assert messages[0] == {"text": "été\n"}
    end = messages[-1]
    before, steps = engine.project, len(engine.journal())
    engine.adopt(from_dict(end["project"]), end["commands"], "Script")
    assert len(engine.project.clips) == 4 and end["frame"] == 45 and len(end["selection"]) == 1
    # Le journal rejoué donne le même montage : il reste la trace exacte de ce qui a été fait.
    replayed = Engine(before)
    replayed.run_many(engine.journal()[steps:])
    assert replayed.project == engine.project
    engine.undo()
    assert engine.project == before and engine.redo_label == "Script"


def test_failure_sends_no_project(tmp_path, engine):
    messages, result = launch(tmp_path, engine, "timeline.add(project.media[0])\nproject.nope")
    assert "project" not in messages[-1] and messages[-1]["line"] == 2
    assert result.returncode == 1
    messages, _ = launch(tmp_path, engine, "input()")
    assert "error" in messages[-1]


def test_endless_text_is_cut(tmp_path, engine):
    messages, _ = launch(tmp_path, engine, "for i in range(400000): print('ligne', i)")
    text = "".join(m.get("text", "") for m in messages)
    assert len(text) < 1_100_000 and "trop de texte" in text and "project" in messages[-1]


def test_command_line_edits_exports_and_saves(tmp_path, video):
    engine = Engine()
    engine.run("add_media", **probe(video))
    engine.run("set_format", fps="30", width=320, height=180)
    save(engine.project, tmp_path / "a.scut")
    script = tmp_path / "montage.py"
    script.write_text(
        "timeline.add(project.media[0][0:1])\nprint(project.export('son.wav'))", encoding="utf-8"
    )
    command = [sys.executable, "-m", "simplecut", "run", str(script), str(tmp_path / "a.scut")]
    result = subprocess.run(
        [*command, "--save", str(tmp_path / "b.scut")], capture_output=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "son.wav").exists() and load(tmp_path / "b.scut").duration == 30
    assert not load(tmp_path / "a.scut").clips


def test_sound_effects_on_clips_tracks_and_the_output(tl):
    clip, track, output = tl.video[0].clips[0], tl.audio[0], tl.output
    echo = clip.add_sound("echo", time=0.25)
    assert clip.sound.sounds[0].time == 0.25 and echo.kind == "echo"
    echo.feedback = 0.7
    echo.set(mix=0.3, on=False)
    assert (echo.feedback, echo.mix, echo.on) == (0.7, 0.3, False)
    echo.animate("mix", 0, 1)
    assert list(echo.keys("mix").values()) == [0, 1]
    hall = clip.add_sound("reverb", mode="cave")
    hall.move(0)
    assert [s.kind for s in clip.sounds] == ["reverb", "echo"]
    echo.remove()
    assert [s.kind for s in clip.sounds] == ["reverb"]
    clip.sound_chain("phone")
    assert len(clip.sounds) > 1
    clip.clear_sounds()
    assert clip.sounds == []

    for place in track, output:
        place.volume, place.pan = -6, 0.5
        place.add_sound("limiter").gain = 3
        assert (place.volume, place.pan, place.sounds[0].gain) == (-6, 0.5, 3)
        with pytest.raises(ProjectError, match="d'un clip s'animent"):
            place.sounds[0].animate("gain", 0, 1)
    track.solo, track.name = True, "Voix"
    assert track.solo and track.name == "Voix"

    with pytest.raises(ProjectError, match="Effet sonore inconnu"):
        clip.add_sound("magic")
    with pytest.raises(ProjectError, match="Réglage inconnu"):
        clip.add_sound("echo", semitones=3)
    with pytest.raises(ProjectError, match="Réglage inconnu"):
        output.set(scale=2)
    with pytest.raises(ProjectError, match="pas de son"):
        tl.video[0].add_sound("echo")


def test_made_sounds_are_added_and_changed(tl):
    boom = tl.sound("boom", 1.5, pitch=-3)
    assert boom.start == 1.5 and boom.recipe[0] == "boom" and boom.recipe[1]["pitch"] == -3
    boom.remake(length=1)
    assert boom.recipe[1]["length"] == 1 and boom.duration == pytest.approx(1, abs=0.04)
    boom.remake("bell")
    assert boom.recipe[0] == "bell" and tl.video[0].clips[0].recipe is None
    with pytest.raises(ProjectError, match="Son inconnu"):
        tl.sound("magie")
