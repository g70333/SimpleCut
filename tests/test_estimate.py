from pathlib import Path

import pytest

from simplecut.export.estimate import estimate
from simplecut.export.job import Settings, describe, run


@pytest.mark.parametrize(
    "key", ["mp4-h264", "mov-prores-422", "mpg-mpeg2", "gif", "png", "son-flac", "son-mp3"]
)
def test_estimated_size_is_close_to_the_real_one(engine, tmp_path, opengl, key):
    from simplecut.export.formats import FORMATS

    engine.run("add_clip", media_id=engine.project.media[0].id)
    kind = FORMATS[key]
    path = tmp_path / f"film.{kind.extension}"
    job = describe(engine.project, str(path), Settings(format=key, hardware=False))
    guess = estimate(job).size
    output = Path(run(job)["output"])
    files = list(output.iterdir()) if kind.images else [output]
    real = sum(f.stat().st_size for f in files)
    assert guess == pytest.approx(real, rel=0.35)


def test_very_large_pictures_are_estimated_without_being_rendered(
    engine, tmp_path, opengl, monkeypatch
):
    monkeypatch.setattr("simplecut.export.estimate._MOST_PIXELS", 640 * 360)
    engine.run("add_clip", media_id=engine.project.media[0].id, length=30)
    guesses = [
        estimate(
            describe(
                engine.project, str(tmp_path / "f.mp4"), Settings(format="mp4-av1", short_side=side)
            )
        )
        for side in (1080, 4320, 8640)
    ]
    assert guesses[0].size < guesses[1].size < guesses[2].size
    assert guesses[0].seconds < guesses[1].seconds < guesses[2].seconds
