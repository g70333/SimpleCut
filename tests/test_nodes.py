"""Nœuds : structure du graphe, commandes, et image obtenue."""

import numpy as np
import pytest
from PIL import Image
from test_effects import compositor, flats, shot  # noqa: F401

from simplecut.core.model import ProjectError, from_dict, to_dict
from simplecut.core.nodes import FIXED, MODES, NODES
from simplecut.export.job import Settings, describe, run
from simplecut.media.timeline import TimelineVideo


@pytest.fixture
def clip(engine, flats):  # noqa: F811
    """Un plan rouge vif, seul à l'image."""
    return engine.project.clips[0].id


def nodes(engine, clip):
    return engine.project.get_clip(clip).look.nodes


def wires(engine, clip):
    return {n.id: n.inputs for n in nodes(engine, clip)}


def test_nodes_follow_one_another(engine, clip):
    engine.run("add_node", clip_ids=[clip], kind="color", exposure=1)
    assert wires(engine, clip) == {1: (), 3: (1, 0), 2: (3,)}
    engine.run("add_node", clip_ids=[clip], kind="effect", after=1, glow=0.5)
    assert wires(engine, clip) == {1: (), 4: (1, 0), 3: (4, 0), 2: (3,)}
    engine.run("add_node", clip_ids=[clip], kind="mask", after=3)
    engine.run("add_node", clip_ids=[clip], kind="blend", after=3)
    engine.run("add_node", clip_ids=[clip], kind="fill", after=6)
    engine.run("add_node", clip_ids=[clip], kind="cut", after=0)
    found = wires(engine, clip)
    assert found[3] == (4, 5) and found[5] == (4,)  # le masque lit ce que voit le nœud servi
    assert found[6] == (3, 7, 0) and found[2] == (6,) and found[8] == (0, 0)
    places = [(n.left, n.top) for n in nodes(engine, clip)]
    assert len(set(places)) == len(places)
    left = {n.id: n.left for n in nodes(engine, clip)}
    assert left[1] < left[4] < left[3] < left[6] < left[2]
    assert from_dict(to_dict(engine.project)) == engine.project


def test_removed_nodes_let_the_picture_through(engine, clip):
    for kind in ("color", "blend", "effect"):
        engine.run("add_node", clip_ids=[clip], kind=kind)
    engine.run("add_node", clip_ids=[clip], kind="mask", after=3)
    engine.run("toggle_key", clip_ids=[clip], name="node4.amount", frame=0)
    engine.run("remove_nodes", clip_ids=[clip], nodes=[3, 4, 6])
    assert wires(engine, clip) == {1: (), 5: (1, 0), 2: (5,)}
    assert not engine.project.get_clip(clip).animations
    with pytest.raises(ProjectError, match="Aucun nœud"):
        engine.run("remove_nodes", clip_ids=[clip], nodes=[1, 2])
    engine.run("clear_nodes", clip_ids=[clip])
    assert nodes(engine, clip) == ()


def test_impossible_wires_are_refused(engine, clip):
    engine.run("add_node", clip_ids=[clip], kind="color")
    engine.run("add_node", clip_ids=[clip], kind="effect")
    link = {"clip_ids": [clip]}
    for node, slot, source, reason in (
        (3, 0, 4, "en rond"), (3, 0, 3, "en rond"), (3, 1, 2, "après le résultat"),
        (3, 2, 1, "cette entrée"), (3, 0, 9, "introuvable"), (1, 0, 3, "cette entrée"),
    ):  # fmt: skip
        with pytest.raises(ProjectError, match=reason):
            engine.run("link_node", **link, node=node, slot=slot, source=source)
    with pytest.raises(ProjectError):
        engine.run("add_node", clip_ids=[clip], kind="output")
    with pytest.raises(ProjectError, match="Réglage inconnu"):
        engine.run("set_look", clip_ids=[clip], **{"node3.inputs": [4, 0]})
    with pytest.raises(ProjectError, match="Nœud introuvable"):
        engine.run("set_look", clip_ids=[clip], **{"node9.exposure": 1})
    engine.run("link_node", **link, node=2, slot=0, source=0)
    assert wires(engine, clip)[2] == (0,)


def test_several_clips_change_together(engine, flats):  # noqa: F811
    both = [c.id for c in engine.project.clips]
    engine.run("add_node", clip_ids=both[:1], kind="color")
    engine.run("add_node", clip_ids=both, kind="effect", blur=0.5)
    assert [nodes(engine, c)[-1].id for c in both] == [4, 4]
    engine.run("move_nodes", clip_ids=both, places={"4": [500, 20]})
    assert all(nodes(engine, c)[-1].left == 500 for c in both)
    engine.run("set_look", clip_ids=both, frame=0, **{"node4.blur": 0.2})
    assert all(engine.project.get_clip(c).look.zone(-4).blur == 0.2 for c in both)


# --- L'image


def paint(compositor, project, frame=0):  # noqa: F811
    return shot(compositor, project, frame)


def mean(picture):
    return picture[..., :3].astype(int).reshape(-1, 3).mean(axis=0)


def test_an_empty_graph_changes_nothing(compositor, engine, clip):  # noqa: F811
    before = paint(compositor, engine.project)
    engine.run("set_look", clip_ids=[clip], nodes=[
        {"id": 1, "kind": "input"}, {"id": 2, "kind": "output", "inputs": [1]}
    ])  # fmt: skip
    assert np.array_equal(paint(compositor, engine.project), before)
    engine.run("link_node", clip_ids=[clip], node=2, slot=0, source=0)
    assert mean(paint(compositor, engine.project)).max() == 0  # rien de branché : rien à voir


def test_a_color_node_matches_the_clip_setting(compositor, engine, clip):  # noqa: F811
    engine.run("set_look", clip_ids=[clip], exposure=-1, temperature=0.5)
    wanted = paint(compositor, engine.project)
    engine.undo()
    engine.run("add_node", clip_ids=[clip], kind="color", exposure=-1, temperature=0.5)
    assert np.abs(paint(compositor, engine.project).astype(int) - wanted).max() <= 1


def test_a_mask_limits_a_node(compositor, engine, clip):  # noqa: F811
    engine.run("add_node", clip_ids=[clip], kind="color", exposure=-5)
    engine.run("add_node", clip_ids=[clip], kind="mask", after=3, shape="rectangle", soft=0.0,
               x=-0.25, width=0.5, height=2.0)  # fmt: skip
    seen = paint(compositor, engine.project)
    middle = seen.shape[1] // 2
    assert seen[:, : middle - 2, 0].max() < 90 and seen[:, middle + 2 :, 0].min() > 250
    engine.run("set_look", clip_ids=[clip], **{"node4.invert": True})
    seen = paint(compositor, engine.project)
    assert seen[:, : middle - 2, 0].min() > 250 and seen[:, middle + 2 :, 0].max() < 90
    # Une couleur visée qui n'est pas dans l'image ne prend rien.
    engine.run("set_look", clip_ids=[clip], **{
        "node4.invert": False, "node4.shape": "all", "node4.hue": 0.6, "node4.hue_width": 0.05
    })  # fmt: skip
    assert paint(compositor, engine.project)[..., 0].min() > 250


@pytest.mark.parametrize("mode", MODES)
def test_blend_modes(compositor, engine, clip, mode):  # noqa: F811
    engine.run("set_look", clip_ids=[clip], saturation=0.0)
    below = mean(paint(compositor, engine.project))[0] / 255
    engine.run("add_node", clip_ids=[clip], kind="blend", mode=mode)
    engine.run("add_node", clip_ids=[clip], kind="fill", after=3, fill="#408040")
    red, green, _blue = mean(paint(compositor, engine.project)) / 255
    for got, above in ((red, 64 / 255), (green, 128 / 255)):
        d = below**0.5 if below > 0.25 else ((16 * below - 12) * below + 4) * below
        wanted = {
            "normal": above,
            "add": min(1, below**2.4 + above**2.4) ** (1 / 2.4),
            "screen": below + above - below * above,
            "multiply": below * above,
            "overlay": 2 * below * above if below < 0.5 else 1 - 2 * (1 - below) * (1 - above),
            "soft": below - (1 - 2 * above) * below * (1 - below) if above < 0.5
            else below + (2 * above - 1) * (d - below),
            "lighten": max(below, above),
            "darken": min(below, above),
            "difference": abs(below - above),
        }[mode]  # fmt: skip
        assert got == pytest.approx(wanted, abs=0.012)


def test_cut_place_and_transparency(compositor, engine, clip):  # noqa: F811
    engine.run("add_node", clip_ids=[clip], kind="place", scale=0.5, x=0.25)
    seen = paint(compositor, engine.project)
    height, width = seen.shape[:2]
    assert seen[height // 2, width * 3 // 4, 0] > 250 and seen[height // 2, width // 4].max() < 256
    assert seen[4, 4, 0] == 0 and seen[height // 2, width // 2 - 4, 0] == 0
    engine.run("set_look", clip_ids=[clip], **{"node3.rotation": 90.0, "node3.x": 0.0})
    seen = paint(compositor, engine.project)
    assert seen[height // 2 - round(0.4 * height), width // 2, 0] > 250  # debout, l'image dépasse
    engine.run("set_look", clip_ids=[clip], **{"node3.rotation": 0.0, "node3.scale": 1.0})
    engine.run("add_node", clip_ids=[clip], kind="cut")
    engine.run("add_node", clip_ids=[clip], kind="mask", after=4, width=0.4, height=0.4, soft=0.0)
    seen = paint(compositor, engine.project)
    assert seen[4, 4, 0] == 0 and seen[height // 2, width // 2, 0] > 250


def test_key_and_effect_nodes(compositor, engine, clip):  # noqa: F811
    engine.run("add_node", clip_ids=[clip], kind="key")
    assert paint(compositor, engine.project)[..., 0].min() > 250  # aucune couleur choisie
    engine.run("set_look", clip_ids=[clip], **{"node3.screen": "#ff0000"})
    assert paint(compositor, engine.project).max(axis=(0, 1))[0] < 5
    engine.run("remove_nodes", clip_ids=[clip], nodes=[3])
    engine.run("add_node", clip_ids=[clip], kind="effect", vignette=1.0)
    seen = paint(compositor, engine.project)
    assert seen[seen.shape[0] // 2, seen.shape[1] // 2, 0] > 240 and seen[2, 2, 0] < 150
    engine.run("set_look", clip_ids=[clip], **{"node3.amount": 0.0})
    assert paint(compositor, engine.project)[..., 0].min() > 250


def test_a_node_can_be_shown_alone(compositor, engine, clip):  # noqa: F811
    engine.run("add_node", clip_ids=[clip], kind="fill", after=0, fill="#0000ff")
    video, project = TimelineVideo(), engine.project
    target = compositor.render(project, video.layers(project, 0), 0, {clip: -3})
    data = np.frombuffer(target.read(components=3, alignment=1), np.uint8).reshape(-1, 3)
    assert tuple(data[0]) == (0, 0, 255)
    assert tuple(paint(compositor, project)[0, 0]) != (0, 0, 255)


def test_node_settings_are_animated(engine, clip):
    engine.run("add_node", clip_ids=[clip], kind="color")
    engine.run("toggle_key", clip_ids=[clip], name="node3.exposure", frame=0)
    engine.run("set_look", clip_ids=[clip], frame=10, **{"node3.exposure": -4.0})
    assert -4 < engine.project.get_clip(clip).look_at(5).zone(-3).exposure < 0


def test_every_kind_is_drawn_without_any_input(compositor, engine, clip):  # noqa: F811
    for kind in NODES:
        if kind in FIXED:
            continue
        engine.run("add_node", clip_ids=[clip], kind=kind, after=0)
        number = nodes(engine, clip)[-1].id
        engine.run("link_node", clip_ids=[clip], node=2, slot=0, source=number)
        paint(compositor, engine.project)


def test_export_matches_the_preview(compositor, engine, clip, tmp_path):  # noqa: F811
    engine.run("add_node", clip_ids=[clip], kind="effect", vignette=0.6)
    engine.run("add_node", clip_ids=[clip], kind="blend", mode="screen")
    engine.run("add_node", clip_ids=[clip], kind="fill", after=4, fill="#204060")
    engine.run("add_node", clip_ids=[clip], kind="mask", after=4, soft=0.5)
    seen = shot(compositor, engine.project, 5)
    run(describe(engine.project, str(tmp_path / "noeuds.png"), Settings("png")))
    made = sorted((tmp_path / "noeuds").iterdir())[5]
    made = np.asarray(Image.open(made).convert("RGB")).astype(int)
    assert made.shape == seen.shape
    assert abs(made - seen).max() < 3 and seen.std() > 20
