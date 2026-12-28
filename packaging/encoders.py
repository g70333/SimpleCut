"""Essaie chaque encodeur vidéo de l'application installée, par une vraie conversion."""

import os
import tempfile
from fractions import Fraction
from pathlib import Path
from time import perf_counter

FOLDER = Path(tempfile.mkdtemp())
os.environ["SIMPLECUT_DATA"] = str(FOLDER / "data")  # rien dans les réglages de la personne

import av  # noqa: E402
import numpy as np  # noqa: E402

from simplecut.core.model import ProjectError  # noqa: E402
from simplecut.export import job, outside  # noqa: E402
from simplecut.export.convert import conversion, read  # noqa: E402
from simplecut.media.timed import TimedVideo  # noqa: E402

COUNT, WIDTH, HEIGHT = 90, 1920, 1080
TRIED = (
    ("mp4-h264", "h264_nvenc"), ("mp4-h264", "h264_mf"), ("mp4-h264", "libopenh264"),
    ("mp4-h265", "hevc_nvenc"), ("mp4-h265", "hevc_mf"), ("mp4-av1", "libsvtav1"),
    ("mp4-h264", "libx264"), ("mp4-h265", "libx265"), ("webm-vp9", "libvpx-vp9"),
)  # fmt: skip
NEEDED = {"libopenh264", "libsvtav1", *outside.ENCODERS}


def source(path: str) -> None:
    """Un bruit doux qui glisse, plus lourd à encoder qu'un aplat."""
    rng = np.random.default_rng(1)
    small = rng.integers(40, 216, (HEIGHT // 8 + 1, WIDTH // 8 + COUNT), np.uint8)
    video = TimedVideo(path, (WIDTH, HEIGHT), 12, 30)
    chroma = np.full((HEIGHT // 2, WIDTH), 128, np.uint8)
    chroma[: HEIGHT // 4] = 90  # du bleu en moins : une erreur de plans se verrait
    for i in range(COUNT):
        luma = small[:, i : i + WIDTH // 8].repeat(8, 0).repeat(8, 1)[:HEIGHT]
        image = av.VideoFrame.from_ndarray(np.concatenate([luma, chroma]), format="yuv420p")
        video.put(Fraction(i, 30), image)
    video.finish()
    video.close()


def pictures(path: str) -> list[np.ndarray]:
    with av.open(path) as container:
        frames = (f.reformat(format="yuv420p").to_ndarray() for f in container.decode(video=0))
        return [f[::4, ::4].astype(float) for f in frames]


def opens(encoder: str) -> bool:
    if encoder in outside.ENCODERS:
        return outside.usable(encoder)
    codec = av.CodecContext.create(encoder, "w")
    codec.width, codec.height, codec.pix_fmt = WIDTH, HEIGHT, "yuv420p"
    codec.time_base, codec.framerate = Fraction(1, 30), Fraction(30)
    codec.open()
    return True


def main() -> None:
    outside.install()
    try:
        job.create_context().release()
    except ProjectError as reason:  # les machines de GitHub : l'export y est impossible
        print(f"{reason}. Les encodeurs sont seulement ouverts, sans conversion.")
        if missing := [e for e in sorted(NEEDED) if not opens(e)]:
            raise SystemExit(f"En échec : {missing}") from None
        print("Ouverts :", ", ".join(sorted(NEEDED)))
        return
    film = str(FOLDER / "film.mp4")
    source(film)
    media, wanted = read(film), pictures(film)
    choose, failed = job._Render._choose_encoder, []
    for key, encoder in TRIED:

        def forced(render, encoder=encoder):
            return encoder if render._works(encoder) else ""

        job._Render._choose_encoder = forced
        path = FOLDER / f"{key}-{encoder}.{key[: key.index('-')]}"
        try:
            before = perf_counter()
            job.run(conversion(media, str(path), job.Settings(format=key)))
            spent, found = perf_counter() - before, pictures(str(path))
            error = np.mean([np.mean((a - b) ** 2) for a, b in zip(wanted, found, strict=True)])
            quality = 10 * np.log10(255**2 / max(error, 1e-9))
            print(f"{encoder:12} {COUNT / spent:5.0f} i/s {path.stat().st_size / 1e6:6.2f} Mo "
                  f"fidélité {quality:.1f} dB")  # fmt: skip
            if quality < 28:
                failed.append(encoder)
        except Exception as reason:
            print(f"{encoder:12} absent : {str(reason)[:90]}")
            if encoder in NEEDED:
                failed.append(encoder)
    job._Render._choose_encoder = choose
    done = job.run(conversion(media, str(FOLDER / "choix.mp4"), job.Settings()))
    print("Choix pour le MP4 H.264 :", done["encoder"])
    if failed:
        raise SystemExit(f"En échec : {failed}")


if __name__ == "__main__":
    main()
