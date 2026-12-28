"""Catalogue des formats d'export. Ajouter un format, c'est ajouter une ligne ici."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

import av

from .outside import ENCODERS, usable

QUALITIES = ("max", "high", "standard", "light")
_BASE_RATES = (12, 15, 24, 25, 30, 48, 50, 60, 90, 100, 120, 144, 165, 240, 360)
FRAME_RATES = sorted(
    [*map(Fraction, _BASE_RATES), *(Fraction(n * 1000, 1001) for n in (24, 30, 60, 120))]
)
# FFmpeg refuse les images au-delà du 16K, tous formats confondus.
# Petit côté de l'image : « 1080p » donne 1920×1080 en paysage et 1080×1920 en portrait.
RESOLUTIONS = {
    "144p": 144,
    "240p": 240,
    "360p": 360,
    "480p": 480,
    "576p": 576,
    "720p HD": 720,
    "900p": 900,
    "1080p Full HD": 1080,
    "1440p QHD": 1440,
    "2160p 4K": 2160,
    "2880p 5K": 2880,
    "3160p 6K": 3160,
    "4320p 8K": 4320,
    "5760p 10K": 5760,
    "6480p 12K": 6480,
    "8640p 16K": 8640,
}

# Voies que chaque codec sait enregistrer. Les absents s'arrêtent à la stéréo.
_VOICES = {
    "aac": 8, "libopus": 8, "flac": 8, "pcm_s16le": 8, "pcm_s24le": 8, "pcm_f32le": 8,
    "alac": 6, "ac3": 6, "eac3": 6, "pcm_s16be": 6,
}  # fmt: skip
_RICHER = {2: 1.0, 6: 2.0, 8: 2.5}  # débit du son, comparé à celui de la stéréo

# Réglages de l'encodeur, selon son nom, le niveau de qualité et le grand côté de l'image.
Options = Callable[[str, int, int], dict[str, str]]


def _scale(name: str, levels: tuple[int, int, int, int], **fixed: str) -> Options:
    """Une option de qualité, dont la valeur dépend du niveau choisi."""
    return lambda _encoder, quality, _side: {name: str(levels[quality]), **fixed}


def _fixed(**values: str) -> Options:
    return lambda _encoder, _quality, _side: values


def _constant(levels: tuple[int, int, int, int]) -> Options:
    """Vieux codecs : la qualité constante s'obtient en bloquant le quantificateur."""
    return lambda _encoder, quality, _side: dict.fromkeys(("qmin", "qmax"), str(levels[quality]))


def _modern(levels: tuple[int, int, int, int], *software: dict[str, str]) -> Options:
    """H.264, H.265 et AV1, par la carte graphique ou par le processeur.

    `software` : réglages du processeur pour un côté d'au plus 4096 pixels, 8192, puis au-delà.
    Mesuré en 8K et en 16K : jusqu'à trois fois plus rapide, pour un fichier à peine plus lourd.
    """

    def options(encoder: str, quality: int, side: int) -> dict[str, str]:
        level = str(levels[quality])
        if encoder.endswith("_nvenc"):
            return {"preset": "p5", "rc": "vbr", "cq": level, "b": "0"}
        if encoder.endswith("_mf"):
            return {"hw_encoding": "1", "rate_control": "quality", "quality": _WINDOWS[quality]}
        if encoder == "libopenh264":  # son mode à qualité constante demande aussi un débit
            level = str(levels[quality] - 2)
            return {"rc_mode": "quality", "qmin": level, "qmax": level, "b": "20M",
                    "allow_skip_frames": "0", "profile": "high"}  # fmt: skip
        size = (side > 4096) + (side > 8192)
        return {"crf": level, **software[min(size, len(software) - 1)]}

    return options


# Encodeurs des cartes graphiques : nom courant du format, et plus grand côté accepté. Ceux qui
# finissent par « _mf » passent par Windows, pour les cartes d'AMD et d'Intel.
CARDS = {
    "h264_nvenc": ("H.264", 4096), "hevc_nvenc": ("H.265", 8192), "av1_nvenc": ("AV1", 8192),
    "h264_mf": ("H.264", 4096), "hevc_mf": ("H.265", 8192),
}  # fmt: skip
_WINDOWS = ("90", "80", "70", "50")  # qualité sur 100, du meilleur niveau au plus léger
_H264 = _modern((14, 18, 22, 28), {"preset": "medium"}, {"preset": "veryfast"})
_H265 = _modern(
    (16, 20, 24, 30),
    {"preset": "medium", "x265-params": "log-level=error"},
    {"preset": "veryfast", "x265-params": "log-level=error"},
    # Sans ces limites, un encodeur demande plus de 16 Go de mémoire en 16K.
    {
        "preset": "superfast",
        "x265-params": "log-level=error:frame-threads=1:rc-lookahead=5:bframes=0",
    },
)
_AV1 = _modern(
    (18, 26, 34, 45),
    {"preset": "8"},
    {"preset": "12"},
    {"preset": "12", "svtav1-params": "lp=3:lookahead=0:hierarchical-levels=2"},
)
_VP9 = _scale("crf", (15, 24, 32, 42), b="0", deadline="good", **{"cpu-used": "4", "row-mt": "1"})
_NONE = _fixed()


@dataclass(frozen=True)
class Format:
    key: str
    group: str
    label: str
    extension: str
    container: str
    encoders: tuple[str, ...] = ()  # par ordre de préférence, vide pour le son seul
    pixels: str = "yuv420p"
    options: Options = _NONE
    audio: str | None = "aac"
    audio_rate: int = 0  # débit du son en bit/s, 0 si sans objet
    adjustable: bool = True  # la qualité change-t-elle quelque chose ?
    alpha_pixels: str | None = None  # format de pixels gardant la transparence
    images: bool = False  # suite de fichiers numérotés
    max_rate: int = 1000
    tag: str | None = None
    full_range: bool = False
    jpeg_colors: bool = False  # JPEG et WebP imposent la vieille matrice de couleurs BT.601

    @property
    def deep(self) -> bool:
        return "10" in self.pixels or "12" in self.pixels or "16" in self.pixels

    @property
    def cards(self) -> list[str]:
        """Encodeurs des cartes graphiques pour ce format."""
        return [e for e in self.encoders if e in CARDS and usable(e)]

    @property
    def missing(self) -> bool:
        """Vrai si ce format demande de télécharger d'abord les encodeurs à part."""
        return bool(self.encoders) and not any(map(usable, self.encoders))

    @property
    def voices(self) -> int:
        """Voies de son que ce format garde au plus."""
        return _VOICES.get(self.audio, 2)

    def audio_rate_for(self, channels: int) -> int:
        rate = round(self.audio_rate * _RICHER[channels])
        return min(rate, 640_000) if self.audio in ("ac3", "eac3") else rate

    @property
    def available(self) -> bool:
        known = av.codec.codecs_available
        video = not self.encoders or any(e in known or e in ENCODERS for e in self.encoders)
        return video and (self.audio is None or self.audio in known)


_X264 = ("h264_nvenc", "h264_mf", "libx264", "libopenh264")
_X265 = ("hevc_nvenc", "hevc_mf", "libx265")
_SVT = ("av1_nvenc", "libsvtav1")
_WEB, _EDIT, _OLD = "Diffusion", "Montage et archives", "Compatibilité"
_MOVING, _STILLS, _SOUND = "Images animées", "Suite d'images", "Son seul"


def _video(key, group, label, extension, container, encoders, pixels, options, **more) -> Format:
    more.setdefault("audio_rate", 256_000)
    return Format(key, group, label, extension, container, encoders, pixels, options, **more)


def _prores(key: str, label: str, profile: int, pixels: str = "yuv422p10le", **more) -> Format:
    options = _fixed(profile=str(profile), vendor="apl0")
    return _video(
        f"mov-prores-{key}", _EDIT, f"MOV ProRes {label}", "mov", "mov", ("prores_ks",), pixels,
        options, audio="pcm_s24le", audio_rate=0, adjustable=False, **more,
    )  # fmt: skip


def _dnxhr(key: str, label: str, pixels: str = "yuv422p") -> Format:
    return _video(
        f"mov-dnxhr-{key}", _EDIT, f"MOV DNxHR {label}", "mov", "mov", ("dnxhd",), pixels,
        _fixed(profile=f"dnxhr_{key}"), audio="pcm_s24le", audio_rate=0, adjustable=False,
    )  # fmt: skip


def _sound(key: str, label: str, container: str, codec: str, rate: int = 0) -> Format:
    return Format(
        f"son-{key}", _SOUND, label, key.split("-")[0], container, audio=codec, audio_rate=rate,
        adjustable=False,
    )  # fmt: skip


_ALL = [
    _video("mp4-h264", _WEB, "MP4 H.264, lisible partout", "mp4", "mp4", _X264, "yuv420p", _H264),
    _video("mp4-h264-dolby", _WEB, "MP4 H.264, son Dolby pour home cinéma", "mp4", "mp4", _X264,
           "yuv420p", _H264, audio="ac3", audio_rate=320_000),
    _video("mp4-h265", _WEB, "MP4 H.265, plus léger", "mp4", "mp4", _X265, "yuv420p", _H265,
           tag="hvc1"),
    _video("mp4-h265-10", _WEB, "MP4 H.265 10 bits", "mp4", "mp4", ("libx265",), "yuv420p10le",
           _H265, tag="hvc1"),
    _video("mp4-av1", _WEB, "MP4 AV1, le plus léger", "mp4", "mp4", _SVT, "yuv420p", _AV1),
    _video("mov-h264", _WEB, "MOV H.264", "mov", "mov", _X264, "yuv420p", _H264),
    _video("mov-h265", _WEB, "MOV H.265", "mov", "mov", _X265, "yuv420p", _H265, tag="hvc1"),
    _video("mkv-h264", _WEB, "MKV H.264", "mkv", "matroska", _X264, "yuv420p", _H264),
    _video("mkv-h265", _WEB, "MKV H.265", "mkv", "matroska", _X265, "yuv420p", _H265),
    _video("mkv-av1", _WEB, "MKV AV1 10 bits", "mkv", "matroska", ("libsvtav1",), "yuv420p10le",
           _AV1, audio="libopus"),
    _video("webm-vp9", _WEB, "WebM VP9", "webm", "webm", ("libvpx-vp9",), "yuv420p", _VP9,
           audio="libopus", alpha_pixels="yuva420p"),
    _video("webm-av1", _WEB, "WebM AV1", "webm", "webm", _SVT, "yuv420p", _AV1, audio="libopus"),
    _video("webm-vp8", _WEB, "WebM VP8", "webm", "webm", ("libvpx",), "yuv420p",
           _scale("crf", (4, 8, 16, 30), b="50M", deadline="good", **{"cpu-used": "4"}),
           audio="libopus"),
    _prores("proxy", "Proxy", 0),
    _prores("lt", "LT", 1),
    _prores("422", "422", 2),
    _prores("hq", "422 HQ", 3),
    _prores("4444", "4444", 4, "yuv444p10le", alpha_pixels="yuva444p10le"),
    _dnxhr("lb", "LB, léger"),
    _dnxhr("sq", "SQ"),
    _dnxhr("hq", "HQ"),
    _dnxhr("hqx", "HQX 10 bits", "yuv422p10le"),
    _dnxhr("444", "444 10 bits", "yuv444p10le"),
    _video("mkv-ffv1", _EDIT, "MKV FFV1, sans perte", "mkv", "matroska", ("ffv1",), "yuv444p10le",
           _fixed(level="3", slices="16"), audio="flac", audio_rate=0, adjustable=False),
    _video("mkv-h264-lossless", _EDIT, "MKV H.264 sans perte", "mkv", "matroska", ("libx264",),
           "yuv444p", _fixed(qp="0", preset="fast"), audio="flac", audio_rate=0, adjustable=False),
    _video("avi-utvideo", _EDIT, "AVI UtVideo, sans perte", "avi", "avi", ("utvideo",), "yuv422p",
           _NONE, audio="pcm_s16le", audio_rate=0, adjustable=False),
    _video("mov-cineform", _EDIT, "MOV CineForm 10 bits", "mov", "mov", ("cfhd",), "yuv422p10le",
           _scale("quality", (0, 3, 5, 9)), audio="pcm_s24le", audio_rate=0),
    _video("avi-mjpeg", _OLD, "AVI MJPEG", "avi", "avi", ("mjpeg",), "yuvj422p",
           _constant((1, 2, 5, 12)), audio="pcm_s16le", audio_rate=0, full_range=True,
           jpeg_colors=True),
    _video("avi-mpeg4", _OLD, "AVI MPEG-4", "avi", "avi", ("mpeg4",), "yuv420p",
           _constant((1, 2, 5, 12)), audio="libmp3lame"),
    _video("mpg-mpeg2", _OLD, "MPG MPEG-2", "mpg", "mpeg", ("mpeg2video",), "yuv420p",
           _constant((1, 2, 5, 12)), audio="mp2", max_rate=60),
    _video("ts-h264", _OLD, "TS H.264, télévision et direct", "ts", "mpegts", _X264, "yuv420p",
           _H264),
    _video("wmv", _OLD, "WMV Windows Media", "wmv", "asf", ("wmv2",), "yuv420p",
           _constant((1, 2, 5, 12)), audio="wmav2"),
    _video("flv", _OLD, "FLV H.264", "flv", "flv", _X264[2:], "yuv420p", _H264),
    _video("3gp", _OLD, "3GP H.264, vieux téléphones", "3gp", "3gp", _X264[2:], "yuv420p",
           _H264, audio_rate=128_000),
    Format("gif", _MOVING, "GIF animé", "gif", "gif", ("gif",), "pal8", audio=None,
           adjustable=False, max_rate=50),
    Format("webp", _MOVING, "WebP animé", "webp", "webp", ("libwebp_anim",), "yuv420p",
           _scale("quality", (95, 85, 75, 50)), audio=None, alpha_pixels="yuva420p", max_rate=100,
           jpeg_colors=True),
    Format("apng", _MOVING, "PNG animé", "png", "apng", ("apng",), "rgb24", audio=None,
           adjustable=False, alpha_pixels="rgba"),
    Format("png", _STILLS, "PNG", "png", "image2", ("png",), "rgb24", audio=None,
           adjustable=False, alpha_pixels="rgba", images=True),
    Format("png-16", _STILLS, "PNG 16 bits", "png", "image2", ("png",), "rgb48be", audio=None,
           adjustable=False, alpha_pixels="rgba64be", images=True),
    Format("jpg", _STILLS, "JPEG", "jpg", "image2", ("mjpeg",), "yuvj444p",
           _constant((1, 2, 5, 12)), audio=None, images=True, full_range=True,
           jpeg_colors=True),
    Format("tiff", _STILLS, "TIFF", "tiff", "image2", ("tiff",), "rgb24", audio=None,
           adjustable=False, alpha_pixels="rgba", images=True),
    Format("bmp", _STILLS, "BMP", "bmp", "image2", ("bmp",), "bgr24", audio=None,
           adjustable=False, images=True),
    _sound("mp3", "MP3 320 kbit/s", "mp3", "libmp3lame", 320_000),
    _sound("m4a", "M4A AAC 256 kbit/s", "ipod", "aac", 256_000),
    _sound("wav", "WAV 16 bits", "wav", "pcm_s16le"),
    _sound("wav-24", "WAV 24 bits", "wav", "pcm_s24le"),
    _sound("wav-32", "WAV 32 bits flottant", "wav", "pcm_f32le"),
    _sound("flac", "FLAC, sans perte", "flac", "flac"),
    _sound("opus", "Opus 192 kbit/s", "opus", "libopus", 192_000),
    _sound("m4a-alac", "M4A ALAC, sans perte", "ipod", "alac"),
    _sound("aiff", "AIFF", "aiff", "pcm_s16be"),
    _sound("ac3", "AC-3, Dolby Digital", "ac3", "ac3", 448_000),
    _sound("eac3", "E-AC-3, Dolby Digital Plus", "eac3", "eac3", 384_000),
]  # fmt: skip

FORMATS: dict[str, Format] = {f.key: f for f in _ALL if f.available}


def output_size(width: int, height: int, short_side: int) -> tuple[int, int]:
    """Taille d'export aux proportions du projet, toujours paire. 0 garde la taille du projet."""
    if not short_side:
        return width, height
    ratio = Fraction(short_side, min(width, height))
    return tuple(max(2, round(side * ratio / 2) * 2) for side in (width, height))
