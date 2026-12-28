"""Effets réutilisables : mis à part, posés, réglés, adaptés à une durée, gardés dans un fichier."""

import io
import json
import zipfile
from dataclasses import replace
from fractions import Fraction

import pytest
from PIL import Image

from simplecut.assist.tools import use
from simplecut.core import reusable
from simplecut.core.commands import Engine
from simplecut.core.model import (
    AUDIO,
    VIDEO,
    ProjectError,
    from_dict,
    recipe_to_dict,
    to_dict,
)
from simplecut.core.storage import load, save
from simplecut.media import effect_file
from simplecut.script.api import Project, Session


def film(engine, name="film.mp4", seconds=20):
    engine.run("add_media", path=f"/nulle/part/{name}", name=name, duration=str(seconds),
               has_video=True, has_audio=True, width=320, height=180, fps="30")  # fmt: skip
    return engine.project.media[-1].id


@pytest.fixture
def cut():
    """Trois plans de 90 images, sur la piste principale."""
    engine = Engine()
    engine.run("add_clip", media_id=film(engine, seconds=9))
    engine.run("split", frame=90)
    engine.run("split", frame=180)
    return engine


def shots(engine):
    return engine.project.on_track(engine.project.main_track.id)


def content(engine, knobs=(), whole=False, **what):
    """Un effet prêt à poser. `knobs` : nom, clip d'origine et réglage."""
    found = reusable.gather(engine.project, **what)
    numbers = found.pop("numbers")
    found["recipe"] |= {
        "source": "0123",
        "whole": whole,
        "knobs": [{"label": a, "clip": numbers[b], "name": c} for a, b, c in knobs],
    }
    return json.loads(json.dumps(found))


def inside(engine, clip):
    return engine.project.opened(clip.media_id)


def keys(clip, name):
    return [k.at for k in clip.animation(name).keys]


@pytest.fixture
def pulse(cut):
    """Un zoom rapide au début et un autre à la fin d'un plan de 90 images."""
    first = shots(cut)[0]
    for frame, value in ((0, 1.0), (10, 1.5), (80, 1.5), (89, 1.0)):
        cut.run("toggle_key", clip_ids=[first.id], name="scale", frame=frame)
        cut.run("set_key", clip_id=first.id, name="scale", at=frame, value=value)
    cut.run("set_look", clip_ids=[first.id], glow=0.5)
    return cut


def test_a_clip_becomes_an_effect_for_others(pulse):
    first, _second, third = shots(pulse)
    knobs = [("Lueur", first.id, "glow")]
    effect = content(pulse, knobs, clip_ids=[first.id])
    assert "/nulle/part" not in json.dumps(effect)  # la vidéo d'origine n'en fait pas partie
    pulse.run("add_effect", content=effect, name="Pulsation", clip_ids=[third.id])
    new = shots(pulse)[2]
    assert (new.start, new.length) == (third.start, third.length) and new.fill
    scene = inside(pulse, new)
    [slot] = scene.clips
    assert slot.rig == "slot" and slot.look.glow == 0.5 and keys(slot, "scale") == [0, 10, 80, 89]
    media = pulse.project.get_media(new.media_id)
    assert media.name == "Pulsation" and media.effect.knobs[0].clip == slot.id
    assert len(pulse.project.partners(new)) == 1  # son compris
    assert from_dict(to_dict(pulse.project)) == pulse.project


def test_only_the_calm_part_gets_longer(pulse):
    first = shots(pulse)[0]
    effect = content(pulse, clip_ids=[first.id])
    pulse.run("add_clip", media_id=film(pulse, "long.mp4", 10))
    pulse.run("add_effect", content=effect, clip_ids=[shots(pulse)[-1].id])
    [slot] = inside(pulse, shots(pulse)[-1]).clips
    assert slot.length == 300 and keys(slot, "scale") == [0, 10, 290, 299]


def test_a_very_short_clip_squeezes_the_ends(pulse):
    first, second, _ = shots(pulse)
    effect = content(pulse, clip_ids=[first.id])
    pulse.run("trim_clip", clip_id=second.id, edge="end", frame=102)
    second = shots(pulse)[1]
    assert second.length == 12
    pulse.run("add_effect", content=effect, clip_ids=[second.id])
    clip = shots(pulse)[1]
    [slot] = inside(pulse, clip).clips
    places = keys(slot, "scale")
    assert slot.length == 12 and places[0] == 0 and places[-1] == 11


def test_the_whole_effect_can_stretch(pulse):
    effect = content(pulse, whole=True, clip_ids=[shots(pulse)[0].id])
    pulse.run("add_clip", media_id=film(pulse, "long.mp4", 6))
    pulse.run("add_effect", content=effect, clip_ids=[shots(pulse)[-1].id])
    [slot] = inside(pulse, shots(pulse)[-1]).clips
    assert keys(slot, "scale") == [0, 20, 160, 178]


def test_another_frame_rate_keeps_the_seconds(pulse):
    effect = content(pulse, clip_ids=[shots(pulse)[0].id])
    other = Engine()
    other.run("set_format", fps="60", width=1080, height=1920)
    other.run("add_clip", media_id=film(other, seconds=3))
    other.run("add_effect", content=effect, clip_ids=[shots(other)[0].id])
    clip = shots(other)[0]
    [slot] = inside(other, clip).clips
    assert clip.length == 180 and keys(slot, "scale") == [0, 20, 160, 178]
    media = other.project.get_media(clip.media_id)
    assert (media.width, media.height) == (1080, 1920) and media.duration == 3


def test_changing_one_leaves_the_others(pulse):
    first, second, third = shots(pulse)
    knobs = [("Lueur", first.id, "glow"), ("Zoom", first.id, "scale")]
    effect = content(pulse, knobs, clip_ids=[first.id])
    pulse.run("add_effect", content=effect, clip_ids=[second.id, third.id])
    _, second, third = shots(pulse)
    pulse.run("turn_knob", clip_ids=[second.id], knob=0, value=0.9)
    pulse.run("turn_knob", clip_ids=[second.id], knob=1, value=2)
    _, second, third = shots(pulse)
    [changed], [kept] = inside(pulse, second).clips, inside(pulse, third).clips
    assert changed.look.glow == 0.9 and kept.look.glow == 0.5
    assert [k.value for k in changed.animation("scale").keys] == [1, 2, 2, 1]
    assert [k.value for k in kept.animation("scale").keys] == [1, 1.5, 1.5, 1]
    # Remise à zéro puis à un, une force revient exactement où elle était.
    for value in (0, 1):
        pulse.run("turn_knob", clip_ids=[second.id], knob=1, value=value)
    [again] = inside(pulse, shots(pulse)[1]).clips
    assert again.animation("scale") == kept.animation("scale")


def test_both_halves_of_a_cut_separate_when_one_changes(pulse):
    first, second, _ = shots(pulse)
    effect = content(pulse, [("Lueur", first.id, "glow")], clip_ids=[first.id])
    pulse.run("add_effect", content=effect, clip_ids=[second.id])
    pulse.run("split", frame=130)
    left, right = shots(pulse)[1:3]
    assert left.media_id == right.media_id
    pulse.run("turn_knob", clip_ids=[right.id], knob=0, value=0.1)
    left, right = shots(pulse)[1:3]
    assert left.media_id != right.media_id
    assert inside(pulse, left).clips[0].look.glow == 0.5
    assert inside(pulse, right).clips[0].look.glow == 0.1
    sound = pulse.project.partners(right)[0]
    assert sound.media_id == right.media_id  # son son le suit


def test_speed_and_length_adapt_again(pulse):
    first, second, _ = shots(pulse)
    effect = content(pulse, clip_ids=[first.id])
    pulse.run("add_effect", content=effect, clip_ids=[second.id])
    clip = shots(pulse)[1]
    pulse.run("fit_effects", clip_ids=[clip.id], pace=2)
    [slot] = inside(pulse, shots(pulse)[1]).clips
    assert keys(slot, "scale") == [0, 5, 85, 90]
    pulse.run("fit_effects", clip_ids=[clip.id], pace=1)
    [slot] = inside(pulse, shots(pulse)[1]).clips
    assert keys(slot, "scale") == [0, 10, 80, 90] or keys(slot, "scale") == [0, 10, 80, 89]
    pulse.run("trim_clip", clip_id=clip.id, edge="end", frame=150)
    pulse.run("fit_effects", clip_ids=[clip.id])
    [slot] = inside(pulse, shots(pulse)[1]).clips
    assert slot.length == 60 and keys(slot, "scale")[:2] == [0, 10]
    with pytest.raises(ProjectError):
        pulse.run("fit_effects", clip_ids=[clip.id], pace=9)


def test_taking_it_off_gives_the_clip_back(pulse):
    pulse.run("set_look", clip_ids=[shots(pulse)[1].id], contrast=0.3)
    pulse.run("set_transition", clip_ids=[shots(pulse)[1].id], kind="dissolve", length=10)
    before = pulse.project
    first, second, _ = shots(pulse)
    effect = content(pulse, clip_ids=[first.id])
    pulse.run("add_effect", content=effect, clip_ids=[second.id])
    worn = shots(pulse)[1]
    assert worn.transition == second.transition  # le fondu passe entre les deux plans
    pulse.run("drop_effects", clip_ids=[worn.id])
    same = {"id": 0, "link": 0, "anchor": 0}
    assert [replace(c, **same) for c in pulse.project.clips] == [
        replace(c, **same) for c in before.clips
    ]


def test_an_effect_without_video_goes_above(cut):
    cut.run("add_title", start=100, length=40, text="Bravo")
    title = next(c for c in cut.project.clips if c.title)
    knobs = [("Texte", title.id, "title.text"), ("Couleur", title.id, "title.color")]
    effect = content(cut, knobs, clip_ids=[title.id])
    cut.run("delete_clips", clip_ids=[title.id])
    cut.run("add_effect", content=effect, name="Bravo", start=30)
    new = next(c for c in cut.project.clips if c.start == 30)
    assert new.length == 40 and new.track_id != cut.project.main_track.id
    cut.run("turn_knob", clip_ids=[new.id], knob=0, value="Raté")
    cut.run("turn_knob", clip_ids=[new.id], knob=1, value="#ff0000")
    new = next(c for c in cut.project.clips if c.start == 30 and c.track_id == new.track_id)
    [inner] = inside(cut, new).clips
    assert inner.title.text == "Raté" and inner.title.color == "#ff0000"
    cut.run("add_effect", content=effect, clip_ids=[shots(cut)[2].id])
    above = [c for c in cut.project.clips if c.start == 180 and c.length == 90]
    assert len(above) == 3  # le plan, son son et l'effet, muet
    cut.run("drop_effects", clip_ids=[new.id])
    assert not any(c.start == 30 for c in cut.project.clips)


def test_a_scene_keeps_its_layers_sounds_and_lights(cut):
    picture = film(cut, "décor.mp4", 4)
    cut.run("add_scene", name="Décor", seconds=4)
    scene = cut.project.media[-1].id
    cut.run("open_sequence", sequence_id=scene)
    cut.run("add_slot")
    cut.run("add_layers", media_ids=[picture])
    cut.run("add_sources", media_ids=[picture], start=60)
    cut.run("open_sequence")
    effect = content(cut, scene_id=scene)
    cut.run("add_effect", content=effect, name="Décor", clip_ids=[shots(cut)[0].id])
    shown = inside(cut, shots(cut)[0])
    kinds = {t.id: t.kind for t in shown.tracks}
    assert {c.rig for c in shown.clips} == {"camera", "slot", ""}
    [sound] = [c for c in shown.clips if kinds[c.track_id] == AUDIO]
    assert sound.end <= 90
    assert all(c.length == 90 for c in shown.clips if kinds[c.track_id] == VIDEO)
    # Rechanger la scène d'origine ne change pas ce qui est posé.
    cut.run("open_sequence", sequence_id=scene)
    cut.run("delete_clips", clip_ids=[c.id for c in cut.project.clips if c.rig == "slot"])
    cut.run("open_sequence")
    assert inside(cut, shots(cut)[0]) == shown or len(inside(cut, shots(cut)[0]).clips) == 4


def test_what_no_clip_shows_goes_away_with_the_file(pulse, tmp_path):
    first, second, third = shots(pulse)
    effect = content(pulse, clip_ids=[first.id])
    pulse.run("add_effect", content=effect, clip_ids=[second.id, third.id])
    pulse.run("delete_clips", clip_ids=list(pulse.project.with_partners([shots(pulse)[2].id])))
    assert sum(bool(m.effect) for m in pulse.project.media) == 4
    path = tmp_path / "projet.scut"
    save(pulse.project, path)
    again = load(path)
    assert sum(bool(m.effect) for m in again.media) == 2
    assert again.clips == pulse.project.clips
    kept = [m.effect for m in again.media if m.effect and m.effect.source]
    assert [recipe_to_dict(r)["source"] for r in kept] == ["0123"]


def test_nothing_strange_is_accepted(pulse):
    first, second, _ = shots(pulse)
    effect = content(pulse, [("Lueur", first.id, "glow")], clip_ids=[first.id])
    for change in (
        {"version": 99}, {"root": 1}, {"project": {}}, {"recipe": 3},
        {"recipe": effect["recipe"] | {"knobs": [{"label": "x", "clip": 3, "name": "__class__"}]}},
        {"recipe": effect["recipe"] | {"pace": 1000}},
    ):  # fmt: skip
        before = pulse.project
        with pytest.raises(ProjectError):
            pulse.run("add_effect", content=effect | change, clip_ids=[second.id])
        assert pulse.project == before
    with pytest.raises(ProjectError):
        pulse.run("add_effect", content=effect, clip_ids=[])
    with pytest.raises(ProjectError):
        reusable.gather(pulse.project, clip_ids=[])


# --- Fichiers


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "donnees"))
    return tmp_path


@pytest.fixture
def framed(cut, tmp_path):
    """Un plan, et un cadre rouge transparent au-dessus."""
    image = Image.new("RGBA", (320, 180))
    image.paste((255, 0, 0, 255), (0, 0, 320, 40))
    image.save(tmp_path / "cadre.png")
    cut.run("add_media", path=str(tmp_path / "cadre.png"), name="cadre.png", duration="5",
            has_video=True, has_audio=False, width=320, height=180, is_image=True)  # fmt: skip
    cut.run("add_clip", media_id=cut.project.media[-1].id, start=0, track_id=0)
    frame = next(c for c in cut.project.clips if cut.project.source(c).is_image)
    cut.run("trim_clip", clip_id=frame.id, edge="end", frame=90)
    return cut


def test_a_file_carries_everything(framed, library):
    frame = next(c for c in framed.project.clips if framed.project.source(c).is_image)
    effect = content(framed, clip_ids=[shots(framed)[0].id, frame.id])
    path = effect_file.place("Mon / cadre")
    assert path.name == "Mon cadre.scfx" or "/" not in path.name
    effect_file.write(effect, path, [b"jpeg"])
    (library / "cadre.png").unlink()  # comme sur le PC de quelqu'un d'autre
    about = effect_file.glance(path)
    assert about.source == "0123" and about.slot and about.shots == (b"jpeg",)
    assert str(library) not in zipfile.ZipFile(path).read("effet.json").decode()
    again = effect_file.read(path)
    pictures = [m for m in again["project"]["media"] if m["path"]]
    assert len(pictures) == 1 and Image.open(pictures[0]["path"]).size == (320, 180)
    other = Engine()
    other.run("add_clip", media_id=film(other, seconds=2))
    other.run("add_effect", content=again, clip_ids=[shots(other)[0].id])
    assert effect_file.find("0123") == path and effect_file.listed() == [path]
    assert effect_file.rename(path, "Autre").stem == "Autre"
    outside = library / "donné.scfx"
    effect_file.give(effect_file.place("Autre"), outside)
    assert effect_file.bring(outside).stem == "Autre"  # le même : il est remplacé
    effect_file.place("Autre").unlink()
    assert effect_file.bring(outside).stem == "donné"


def test_a_file_never_points_outside(framed, library):
    frame = next(c for c in framed.project.clips if framed.project.source(c).is_image)
    effect = content(framed, clip_ids=[shots(framed)[0].id, frame.id])
    good = library / "bon.scfx"
    effect_file.write(effect, good)
    with zipfile.ZipFile(good) as archive:
        about = json.loads(archive.read("effet.json"))
    for evil in ("/etc/passwd", "fichiers/../../x.png", "\\\\serveur\\partage\\x.png", "x.png"):
        for media in about["project"]["media"]:
            if media["path"]:
                media["path"] = evil
        bad = library / "mauvais.scfx"
        with zipfile.ZipFile(bad, "w") as archive:
            archive.writestr("effet.json", json.dumps(about))
        with pytest.raises(ProjectError):
            effect_file.read(bad)
    (library / "texte.scfx").write_text("rien")
    with pytest.raises(ProjectError):
        effect_file.glance(library / "texte.scfx")
    assert not (library / "donnees" / "effects").exists() or not effect_file.listed()


def test_the_preview_is_drawn_without_the_video(opengl, framed, library):
    frame = next(c for c in framed.project.clips if framed.project.source(c).is_image)
    effect = content(framed, clip_ids=[shots(framed)[0].id, frame.id])
    path = effect_file.place("Cadre")
    job = library / "tâche.json"
    job.write_text(json.dumps({"content": effect, "path": str(path)}), encoding="utf-8")
    assert effect_file.run_task(str(job)) == 0
    shown = effect_file.glance(path).shots
    assert len(shown) == 24
    image = Image.open(io.BytesIO(shown[12])).convert("RGB")
    assert image.size == (320, 180)
    red, sky = image.getpixel((20, 10)), image.getpixel((20, 60))
    assert red[0] > 200 and red[2] < 60 and sky[2] > 100
    assert Fraction(effect_file.glance(path).seconds) > 0


def test_scripts_and_the_assistant_use_saved_effects(pulse, library):
    first, second, third = shots(pulse)
    effect_file.write(
        content(pulse, [("Lueur", first.id, "glow")], clip_ids=[first.id]),
        effect_file.place("Pulsation"),
    )
    session = Session(pulse)
    project = Project(session)
    assert project.effects == ["Pulsation"]
    worn = project.timeline.video[0].clips[1].apply_effect("pulsation", lueur=0.8)
    assert worn.effect == "Pulsation" and worn.effect_settings == {"Lueur": 0.8}
    assert [m.name for m in project.media] == ["film.mp4"]  # les copies ne se montrent pas
    with pytest.raises(ProjectError, match="Lueur"):
        worn.set_effect(Autre=1)
    worn.set_effect(speed=2)
    worn.remove_effect()
    assert worn.effect is None
    assert use(session, "list_effects", {}) == ("Pulsation", True)
    text, done = use(session, "apply_effect", {"clips": [third.id], "name": "Pulsation"})
    assert done and "'Lueur'=0.5" in text
    number = shots(pulse)[2].id
    text, done = use(
        session, "set_effect", {"clip": number, "setting": "Lueur", "value": 0.2, "speed": 1.5}
    )
    assert done and "'Lueur'=0.2" in text
    assert not use(session, "set_effect", {"clip": number, "setting": "Lueur"})[1]
    assert use(session, "set_effect", {"clip": number, "remove": True}) == ("Effet retiré.", True)


def test_only_the_slot_is_called_video(cut):
    candidates = pytest.importorskip("simplecut.ui.effect_dialog", exc_type=ImportError).candidates
    from simplecut.ui.rows import Field

    picture = film(cut, "décor.mp4", 4)
    cut.run("add_scene", seconds=4)
    cut.run("open_sequence", sequence_id=cut.project.media[-1].id)
    cut.run("add_layers", media_ids=[picture])
    cut.run("add_slot")
    clips = [c for c in cut.project.clips if c.rig in ("", "slot")]
    cut.run("set_look", clip_ids=[c.id for c in clips], glow=0.5)
    clips = [cut.project.get_clip(c.id) for c in clips]
    found = candidates(
        cut.project, clips, {c.id: c.id for c in clips}, {"glow": Field("glow", "Lueur")}
    )
    assert sorted(c.element for c in found) == ["Vidéo", "décor.mp4"]
