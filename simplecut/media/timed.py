"""Écrit une vidéo dont chaque image garde l'instant qu'on lui donne."""

from __future__ import annotations

from fractions import Fraction

import av
import numpy as np

_TICKS = 90000  # par seconde


def _encoder(quality: int, hdr: int) -> tuple[str, dict[str, str]]:
    """OpenH264, livré avec SimpleCut, ou x264 si PyAV vient d'ailleurs. En 10 bits, AV1."""
    if hdr:
        return "libsvtav1", {
            "crf": str(quality + 14), "preset": "12",
            # Quatre morceaux par image : se placer dans la vidéo va quatre fois plus vite.
            "svtav1-params": "pred-struct=1:fast-decode=1:tile-columns=1:tile-rows=1",
        }  # fmt: skip
    if "libopenh264" in av.codec.codecs_available:
        level = str(quality - 2)
        return "libopenh264", {
            "rc_mode": "quality", "qmin": level, "qmax": level, "b": "20M",
            "allow_skip_frames": "0", "profile": "high",
        }  # fmt: skip
    return "libx264", {"crf": str(quality), "preset": "veryfast", "tune": "fastdecode"}


class TimedVideo:
    """Sert aux fichiers que l'application se fabrique : masques et proxies."""

    def __init__(
        self, path: str, size: tuple[int, int], quality: int, gop: int, hdr: int = 0,
        about: str = "",
    ):  # fmt: skip
        """`quality` : pas du quantificateur, plus petit pour une image plus fidèle.
        `about` : texte gardé dans le fichier."""
        encoder, options = _encoder(quality, hdr)
        self._output = av.open(path, "w")
        if about:
            self._output.metadata["comment"] = about
        stream = self._stream = self._output.add_stream(encoder, rate=30)
        context = stream.codec_context
        context.width, context.height = size
        context.pix_fmt = "yuv420p10le" if hdr else "yuv420p"
        if hdr:
            context.color_trc = hdr
        stream.time_base = context.time_base = Fraction(1, _TICKS)
        context.gop_size = gop
        context.max_b_frames = 0  # sinon les instants seraient décalés
        context.options = options
        self._last = -1

    def put(self, time: Fraction, frame: av.VideoFrame) -> None:
        self._last = max(self._last + 1, round(time * _TICKS))
        frame.pts, frame.time_base = self._last, Fraction(1, _TICKS)
        self._output.mux(self._stream.encode(frame))

    def finish(self) -> None:
        self._output.mux(self._stream.encode(None))

    def close(self) -> None:
        self._output.close()


def gray_frame(levels: np.ndarray) -> av.VideoFrame:
    """Des niveaux de gris écrits tels quels : une conversion les réduirait à ceux d'une vidéo."""
    chroma = np.full((levels.shape[0] // 2, levels.shape[1]), 128, np.uint8)
    return av.VideoFrame.from_ndarray(np.concatenate([levels, chroma]), format="yuv420p")
