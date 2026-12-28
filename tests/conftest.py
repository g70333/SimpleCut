import gc
import os
import sys
import time
from fractions import Fraction

import av
import numpy as np
import pytest
from PIL import Image

from simplecut.core.commands import Engine
from simplecut.media.source import SAMPLE_RATE, probe
from simplecut.speech import transcript as speech


def add_h264(container, level, rate=30, gop=None):
    """Piste H.264 à qualité constante, avec x264 ou ce que cette installation a."""
    options = {"crf": str(level)}
    encoder = "libx264"
    if encoder not in av.codec.codecs_available:
        encoder, quantizer = "libopenh264", str(max(1, level - 2))
        options = {"rc_mode": "quality", "qmin": quantizer, "qmax": quantizer, "b": "20M"}
        options |= {"allow_skip_frames": "0", "profile": "high"}
    if gop:
        options["g"] = str(gop)
    return container.add_stream(encoder, rate=rate, options=options)


def write_video(path, seconds=4, fps=Fraction(30), size=(320, 180), sound_offset=0.0):
    """Chaque seconde pile : image blanche et bip d'un dixième de seconde.

    La ligne du haut code le numéro d'image en blocs noirs et blancs.
    """
    width, height = size
    with av.open(str(path), "w") as container:
        video = add_h264(container, 12, fps, 48)
        context = video.codec_context
        context.width, context.height, context.pix_fmt = width, height, "yuv420p"
        audio = container.add_stream("aac", rate=SAMPLE_RATE, layout="stereo")
        for i in range(int(seconds * fps)):
            image = np.full((height, width, 3), 60, np.uint8)
            if (i / fps) % 1 < Fraction(1, 10):
                image[:] = 235
            for bit in range(12):
                image[:32, bit * 24 : bit * 24 + 24] = 255 if i >> bit & 1 else 0
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = i, 1 / fps
            container.mux(video.encode(frame))
        t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE - sound_offset
        tone = np.where((t % 1 < 0.1) & (t >= 0), 0.5 * np.sin(2 * np.pi * 1000 * t), 0)
        for start in range(0, len(tone), 1024):
            part = np.repeat(tone[start : start + 1024].astype(np.float32), 2).reshape(1, -1)
            block = av.AudioFrame.from_ndarray(part, "flt", "stereo")
            block.sample_rate, block.pts = SAMPLE_RATE, start
            container.mux(audio.encode(block))
        container.mux(video.encode(None))
        container.mux(audio.encode(None))
    return str(path)


def read_number(luma):
    """Relit le numéro d'image écrit par `write_video`."""
    return sum(int(luma[8:24, b * 24 + 8 : b * 24 + 16].mean() > 128) << b for b in range(12))


def texture(width, height, seed=1):
    """Couleurs au hasard, assez douces pour ressembler à une vraie image."""
    small = np.random.default_rng(seed).integers(0, 256, (height // 8 + 2, width // 8 + 2, 3))
    image = Image.fromarray(small.astype(np.uint8)).resize((width, height), Image.BICUBIC)
    return np.asarray(image)


@pytest.fixture(scope="session")
def video(tmp_path_factory):
    return write_video(tmp_path_factory.mktemp("media") / "rush.mp4")


@pytest.fixture
def engine(video):
    engine = Engine()
    engine.run("add_media", **probe(video))
    engine.run("set_format", fps="30", width=320, height=180)
    return engine


@pytest.fixture(scope="session")
def opengl():
    from simplecut.export.job import create_context

    try:
        create_context().release()
    except Exception as error:
        pytest.skip(f"pas d'OpenGL : {error}")


@pytest.fixture(scope="session", autouse=True)
def application():
    """Une seule application Qt par processus : la vraie, avant que les titres n'en créent une."""
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        return None  # sans écran, les titres se contentent d'une application minimale
    try:
        from simplecut.ui.app import create_application
    except ImportError:
        return None
    return create_application()


# Faux modules, placés devant les vrais. Le « modèle » trouve un mot par bip du rush de test.
FAKE_WHISPER = """
import os
from types import SimpleNamespace as Bag
import numpy as np

class WhisperModel:
    def __init__(self, folder, device, compute_type):
        self.device = device
    def transcribe(self, sound, language=None, word_timestamps=False, vad_filter=False):
        if self.device == "cuda":
            os._exit(3)  # comme une bibliothèque NVIDIA absente
        def segments():
            for second in range(len(sound) // 16000):
                loud = np.flatnonzero(np.abs(sound[second * 16000:][:16000]) > 0.1)
                if not len(loud):
                    continue
                start = second + loud[0] / 16000
                word = Bag(start=np.float64(start), end=start + 0.4, word=f" mot{second}")
                yield Bag(start=start, end=start + 0.4, words=[word])
        return segments(), Bag(language=language or "fr")
"""


@pytest.fixture
def fake(tmp_path, monkeypatch):
    modules = tmp_path / "modules"
    modules.mkdir()
    (modules / "faster_whisper.py").write_text(FAKE_WHISPER, encoding="utf-8")
    cuda = "import os\ndef get_cuda_device_count(): return int(os.environ.get('FAKE_CUDA', 0))"
    (modules / "ctranslate2.py").write_text(cuda, encoding="utf-8")
    monkeypatch.syspath_prepend(str(modules))
    monkeypatch.setenv("PYTHONPATH", str(modules))
    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "data"))
    for name in ("faster_whisper", "ctranslate2"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    folder = speech.model_folder("turbo")
    folder.mkdir(parents=True)
    (folder / "ready").touch()
    yield
    for name in ("faster_whisper", "ctranslate2"):
        sys.modules.pop(name, None)


@pytest.fixture(scope="module")
def app(application, tmp_path_factory):
    from PySide6.QtCore import QSettings

    from simplecut.ui.app import create_application

    app = application or create_application()
    # Un fichier par exécution : deux suites lancées ensemble ne se dérangent pas.
    ini, user = QSettings.Format.IniFormat, QSettings.Scope.UserScope
    QSettings.setDefaultFormat(ini)
    QSettings.setPath(ini, user, str(tmp_path_factory.mktemp("settings")))
    app.setOrganizationName("SimpleCutTest")
    QSettings().clear()
    return app


@pytest.fixture
def window(app, tmp_path, video, monkeypatch):
    """L'application ouverte, avec un rush importé et posé."""
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QMessageBox

    if app.property("undrawable"):
        pytest.skip("pas d'OpenGL 3.3")
    from simplecut.ui.app import MainWindow

    monkeypatch.setattr(QMessageBox, "warning", lambda *args: None)  # une fenêtre modale bloquerait
    window = MainWindow(tmp_path / "recovery")
    window.show()
    window.activateWindow()
    QTest.qWaitForWindowActive(window, 1000)
    drawn = window.preview._compositor is not None
    if drawn:
        window.import_files([video])
        window.append(window.engine.project.media[0].id)
        yield window
        window.engine.mark_saved()
    window.close()
    # Fermée, elle garderait une centaine de mégaoctets jusqu'à la fin de la suite.
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    del window
    gc.collect()
    if not drawn:  # une seule fenêtre suffit pour le savoir : par centaines, elles épuisent Windows
        app.setProperty("undrawable", True)
        pytest.skip("pas d'OpenGL 3.3")


def pause(milliseconds):
    """Comme `QTest.qWait`, qui, lui, empêche les autres threads Python d'avancer."""
    from PySide6.QtCore import QEventLoop, QTimer

    loop = QEventLoop()
    QTimer.singleShot(milliseconds, loop.quit)
    loop.exec()


def wait(condition, seconds=20):
    limit = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < limit, "délai dépassé"
        pause(10)


# Faux modèle de détourage : le sujet est ce qui est clair.
FAKE_ONNX = """
import os
import numpy as np
from types import SimpleNamespace as Bag

SessionOptions = Bag

def get_available_providers():
    return ["CPUExecutionProvider"]

class InferenceSession:
    def __init__(self, path, options, providers):
        assert os.path.exists(path)
        self.names = ["img0", "img1", "timestep"] if "rife" in path else ["image"]
    def get_inputs(self):
        return [Bag(name=name) for name in self.names]
    def run(self, names, given):
        if os.environ.get("FAKE_FAILURE"):
            raise RuntimeError("mémoire insuffisante")
        if "img0" in given:
            part = given["timestep"][0]
            return [given["img0"] * (1 - part) + given["img1"] * part]
        light = given["image"].mean(axis=1, keepdims=True) + 0.5
        return [np.clip((light - 0.5) * 8 + 0.5, 0, 1)]
"""


@pytest.fixture
def matting(tmp_path, monkeypatch):
    """Un modèle de détourage déjà installé, sans rien télécharger."""
    from simplecut.matting import engine

    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "data"))
    folder = engine._package_folder()
    folder.mkdir(parents=True)
    (folder / "onnxruntime.py").write_text(FAKE_ONNX, encoding="utf-8")
    (folder / "ready").touch()
    (folder.parent.parent / "models").mkdir()
    for name in ("fast", "between"):
        engine._model_file(name).touch()
    monkeypatch.syspath_prepend(str(folder))
    monkeypatch.delitem(sys.modules, "onnxruntime", raising=False)
    yield
    sys.modules.pop("onnxruntime", None)
