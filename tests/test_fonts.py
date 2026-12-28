"""Polices des titres : fournies, ajoutées, graisses, capitales et espacements."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from simplecut.core.commands import Engine
from simplecut.core.model import ProjectError, Title, from_dict, to_dict
from simplecut.media import fonts
from simplecut.media.title import draw_title, prepare, title_size

FOLDER = Path(fonts.__file__).parent.parent / "fonts"


@pytest.fixture(autouse=True)
def ready(tmp_path, monkeypatch):
    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "data"))
    prepare()
    fonts.families.cache_clear()
    yield
    fonts.families.cache_clear()


def ink(**values):
    """Part de l'image couverte par le titre, et ses pixels."""
    plane = draw_title(Title("Hamburg", **values), 1080, 1.0).planes[0]
    return plane[..., 3].astype(float).sum() / 255, plane


def test_bundled_fonts_are_there_with_their_licence():
    names = fonts.families()["Fournies avec SimpleCut"]
    assert len(names) == len(list(FOLDER.iterdir())) == 21
    assert {"Anton", "Bangers", "Inter", "Montserrat", "Press Start 2P"} <= set(names)
    for folder in FOLDER.iterdir():
        text = (folder / "LICENSE.txt").read_text(encoding="utf-8")
        assert "SIL OPEN FONT LICENSE" in text.upper() or "Apache License" in text
    pictures = {name: ink(font=name, bold=False)[1].tobytes() for name in names}
    assert len(set(pictures.values())) == len(names)  # aucune n'est remplacée par une autre


def test_a_weight_is_not_listed_as_a_font():
    every = [name for names in fonts.families().values() for name in names]
    assert "Montserrat" in every and "Montserrat Black" not in every
    assert len(every) == len(set(every))


def test_weights_are_those_of_the_font():
    assert {400, 700, 900} <= set(fonts.weights("Montserrat"))
    assert fonts.weights("Anton") == [400, 700]  # un gras calculé reste possible
    assert fonts.drawn("Anton", 700) == 400  # mais n'est jamais choisi d'office
    assert fonts.drawn("Montserrat", 800) in (700, 800, 900)
    light, bold, black = (ink(font="Montserrat", weight=w)[0] for w in (400, 700, 900))
    assert light < bold < black
    assert ink(font="Montserrat", bold=True)[0] == bold


def test_bold_from_a_script_wins_over_an_older_weight():
    engine = Engine()
    engine.run("add_title", start=0, font="Montserrat", weight=900)
    [clip] = engine.project.clips
    engine.run("set_title", clip_ids=[clip.id], bold=False)
    assert engine.project.clips[0].title.weight == 0
    engine.run("set_title", clip_ids=[clip.id], bold=True, weight=900, upper=True, spacing=0.1)
    assert engine.project.clips[0].title.weight == 900
    assert from_dict(to_dict(engine.project)) == engine.project
    for wrong in ({"spacing": 9}, {"leading": 0}, {"weight": 5000}):
        with pytest.raises(ProjectError):
            engine.run("set_title", clip_ids=[clip.id], **wrong)


def test_spacing_and_capitals():
    plain = Title("ab\ncd", font="Inter", size=100)
    width, height = title_size(plain, 1080)
    wide = title_size(Title("ab\ncd", font="Inter", size=100, spacing=0.5), 1080)
    assert wide[0] - width == pytest.approx(50, abs=1)  # un seul écart entre deux lettres
    tall = title_size(Title("ab\ncd", font="Inter", size=100, leading=2.0), 1080)
    assert tall[1] - height == pytest.approx(121, abs=3) and tall[0] == width
    same = draw_title(Title("AB", font="Inter"), 1080, 1.0).planes[0]
    assert np.array_equal(draw_title(Title("ab", font="Inter", upper=True), 1080, 1.0).planes[0],
                          same)  # fmt: skip


def test_titles_are_drawn_again_when_a_font_arrives(tmp_path):
    title = Title("a", font="Anton")
    before = draw_title(title, 1080, 1.0)
    assert draw_title(title, 1080, 1.0) is before
    fonts.add(str(next(FOLDER.glob("anton/*.ttf"))))
    assert draw_title(title, 1080, 1.0) is not before


def test_a_font_can_be_added(tmp_path):
    source = tmp_path / "ma police.ttf"
    shutil.copy(next(FOLDER.glob("anton/*.ttf")), source)
    assert fonts.add(str(source)) == "Anton"
    assert (tmp_path / "data/fonts/ma police.ttf").exists()
    assert "Anton" in fonts.families()["Ajoutées"]
    assert "Anton" not in fonts.families()["Fournies avec SimpleCut"]
    (tmp_path / "faux.ttf").write_text("rien")
    with pytest.raises(ProjectError, match="faux.ttf"):
        fonts.add(str(tmp_path / "faux.ttf"))
    assert not fonts.exists("Police Inconnue") and fonts.exists("Anton")
