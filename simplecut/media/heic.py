"""Photos HEIC et HEIF des téléphones : une copie JPEG ou PNG, gardée à part, est lue à leur place.

FFmpeg n'en rend que les tuiles, une par une, sans les assembler.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from io import BytesIO
from pathlib import Path

from ..core.model import ProjectError

EXTENSIONS = (".heic", ".heif", ".hif")
_FORMAT = 1
ATONCE = 4  # photos converties à la fois : chacune prend beaucoup de mémoire
_turns = threading.Semaphore(ATONCE)


def is_heic(path: str) -> bool:
    return path.lower().endswith(EXTENSIONS)


def _base(path: str) -> Path:
    from ..speech.transcript import data_folder

    state = os.stat(path)
    parts = [os.path.abspath(path), state.st_size, state.st_mtime_ns, _FORMAT]
    name = hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:32]
    return data_folder() / "photos" / name


def known(path: str) -> str:
    """Copie déjà faite de cette photo, ou rien."""
    base = _base(path)
    copies = (base.with_suffix(ending) for ending in (".jpg", ".png"))
    return next((str(copy) for copy in copies if copy.exists()), "")


def stored(path: str) -> str:
    """Copie lisible de cette photo, faite la première fois."""
    if found := known(path):
        return found
    with _turns:
        return known(path) or str(_convert(path, _base(path)))


def _convert(path: str, base: Path) -> Path:
    try:
        from PIL import Image, ImageCms
        from pillow_heif import HeifImagePlugin  # noqa: F401  apprend ce format à Pillow
    except ImportError as error:
        raise ProjectError(
            "Module des photos HEIC absent : relancer l'installation de SimpleCut"
        ) from error
    try:
        with Image.open(path) as opened:  # déjà redressée
            clear = "A" in opened.getbands()
            picture = opened.convert("RGBA" if clear else "RGB")
            if profile := opened.info.get("icc_profile"):
                # Les téléphones enregistrent en Display P3, plus large que l'espace du montage.
                try:
                    picture = ImageCms.profileToProfile(
                        picture, ImageCms.ImageCmsProfile(BytesIO(profile)),
                        ImageCms.createProfile("sRGB"), outputMode=picture.mode,
                    )  # fmt: skip
                except ImageCms.PyCMSError:
                    pass  # profil illisible : les valeurs telles quelles
    except (OSError, ValueError, SyntaxError, RuntimeError, Image.DecompressionBombError) as error:
        raise OSError(f"photo HEIC illisible ({error})") from error
    target = base.with_suffix(".png" if clear else ".jpg")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(
        f"{target.stem}.{os.getpid()}-{threading.get_ident()}{target.suffix}"
    )
    options = {"compress_level": 1} if clear else {"quality": 95, "subsampling": 0}
    picture.info.clear()  # ni profil ni orientation : c'est déjà fait
    try:
        picture.save(partial, **options)
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return target
