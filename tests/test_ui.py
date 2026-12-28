"""L'application réelle, pilotée à la souris et au clavier. Demande un écran et OpenGL 3.3."""

from fractions import Fraction

import pytest

pytest.importorskip("PySide6.QtOpenGLWidgets", exc_type=ImportError)

from conftest import pause, read_number, wait, write_video
from PIL import Image
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QDragMoveEvent, QDropEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox

from simplecut.core.commands import Engine
from simplecut.core.model import ProjectError, to_dict
from simplecut.core.storage import load
from simplecut.export.estimate import Guess
from simplecut.media.source import VideoReader, probe
from simplecut.ui.app import MainWindow
from simplecut.ui.estimator import _habit, about_text, learn
from simplecut.ui.preferences import export_to, import_from
from simplecut.ui.timeline import _volume_y, key_frames

LEFT = Qt.MouseButton.LeftButton
NONE = Qt.KeyboardModifier.NoModifier
CTRL = Qt.KeyboardModifier.ControlModifier
ALT = Qt.KeyboardModifier.AltModifier


def point(window, frame, clip=None):
    """Point de la timeline sur une image donnée, à la hauteur d'un clip ou du plan principal."""
    project = window.engine.project
    track = clip.track_id if clip else project.main_track.id
    top, height = window.timeline._rows(project)[track]
    return QPoint(round(window.timeline._x(frame)), round(top + height / 2))


def drag(window, start, end, modifiers=NONE):
    area = window.timeline.viewport()
    QTest.mousePress(area, LEFT, modifiers, start)
    QTest.mouseMove(area, (start + end) / 2)
    QTest.mouseMove(area, end)
    QTest.mouseRelease(area, LEFT, modifiers, end)


def main(window):
    project = window.engine.project
    return project.on_track(project.main_track.id)


def sounds(window):
    project = window.engine.project
    return [c for t in project.tracks_of("audio") for c in project.on_track(t.id)]


def starts(window):
    return [(c.start, c.length) for c in main(window)]


def key(window, code, modifiers=NONE):
    QTest.keyClick(window, code, modifiers)


def test_first_import_sets_the_format(window):
    project = window.engine.project
    assert (project.width, project.height, project.fps) == (320, 180, 30)
    assert starts(window) == [(0, 120)]
    assert len(sounds(window)) == 1


def test_cut_and_delete_with_the_keyboard(window):
    for frame in (40, 80):
        window.player.seek(frame)
        key(window, Qt.Key.Key_S)
    assert starts(window) == [(0, 40), (40, 40), (80, 40)]
    QTest.mouseClick(window.timeline.viewport(), LEFT, pos=point(window, 60))
    key(window, Qt.Key.Key_Delete)
    assert starts(window) == [(0, 40), (40, 40)] and len(sounds(window)) == 2
    key(window, Qt.Key.Key_Z, CTRL)
    QTest.mouseClick(window.timeline.viewport(), LEFT, pos=point(window, 60))
    window.act_ripple.trigger()  # recalage automatique coupé
    key(window, Qt.Key.Key_Delete)
    assert starts(window) == [(0, 40), (80, 40)]
    window.act_ripple.trigger()


def test_cut_away_left_and_right_of_the_playhead(window):
    window.player.seek(60)
    key(window, Qt.Key.Key_S)
    window.player.seek(80)
    key(window, Qt.Key.Key_Q)
    assert starts(window) == [(0, 60), (60, 40)]
    assert main(window)[1].source_in == Fraction(80, 30)
    assert window.player.frame == 60  # la tête reste sur la même image
    window.player.seek(20)
    key(window, Qt.Key.Key_D)
    assert starts(window) == [(0, 20), (20, 40)]
    assert [(c.start, c.length) for c in sounds(window)] == [(0, 20), (20, 40)]


def test_mouse_trims_then_moves(window):
    window.act_ripple.trigger()
    drag(window, point(window, 119.5), point(window, 60))
    [(start, length)] = starts(window)
    assert start == 0 and abs(length - 60) <= 1
    drag(window, point(window, 20), point(window, 50))
    [(start, moved_length)] = starts(window)
    assert abs(start - 30) <= 1 and moved_length == length
    window.timeline.zoom(0.25)
    drag(window, point(window, start + 20), point(window, 22))
    assert starts(window)[0][0] == 0  # aimanté au début
    window.act_ripple.trigger()


def test_sound_and_picture_can_be_edited_apart(window):
    lane = 45
    assert window.timeline.selection == set()
    QTest.mouseClick(window.timeline.viewport(), LEFT, pos=point(window, 60))
    assert len(window.timeline.selection) == 2
    key(window, Qt.Key.Key_L)
    [sound] = sounds(window)
    assert sound.link == 0 and sound.anchor == main(window)[0].id
    where = point(window, 60, sound)
    drag(window, where, where + QPoint(round(10 * window.timeline.scale), 0))
    assert sounds(window)[0].start in (9, 10, 11) and starts(window) == [(0, 120)]
    drag(window, point(window, 60), point(window, 60) + QPoint(0, -lane))
    assert len(window.engine.project.tracks_of("video")) == 2 and not main(window)


def test_alt_click_takes_one_half(window):
    QTest.mouseClick(window.timeline.viewport(), LEFT, ALT, point(window, 60, sounds(window)[0]))
    key(window, Qt.Key.Key_Delete)
    assert not sounds(window) and starts(window) == [(0, 120)]


def test_track_button_mutes(window):
    top, height = window.timeline._rows(window.engine.project)[sounds(window)[0].track_id]
    QTest.mouseClick(window.timeline.viewport(), LEFT, pos=QPoint(42, round(top + height / 2)))
    assert not window.engine.project.tracks_of("audio")[0].enabled


@pytest.fixture
def logo(window, tmp_path):
    """Un carré blanc transparent autour, posé à la tête de lecture."""
    path = tmp_path / "logo.png"
    picture = Image.new("RGBA", (320, 180), (0, 0, 0, 0))
    picture.paste((255, 255, 255, 255), (110, 40, 210, 140))
    picture.save(path)
    window.import_files([str(path)])
    window.player.seek(45)
    window.append(window.engine.project.media[-1].id)
    [clip] = window.engine.project.on_track(window.engine.project.tracks_of("video")[1].id)
    return clip


def pixel(window, x, y):
    """Niveau affiché à une position du cadre, de 0 à 1."""
    area = window.preview.picture_area()
    image = window.preview.grabFramebuffer()
    ratio = image.width() / window.preview.width()
    x, y = area.left() + x * area.width(), area.top() + y * area.height()
    return image.pixelColor(int(x * ratio), int(y * ratio)).red()


def test_drop_from_the_media_list(window):
    data = window.media.list.mimeData([window.media.list.item(0)])
    timeline = window.timeline
    timeline.zoom(0.4)
    top = min(y for y, _ in timeline._rows(window.engine.project).values())
    where = QPointF(timeline._x(50), top - 10)  # au-dessus : nouvelle piste
    copy, none = Qt.DropAction.CopyAction, Qt.MouseButton.NoButton
    timeline.dragMoveEvent(QDragMoveEvent(where.toPoint(), copy, data, none, NONE))
    assert len(window.engine.project.clips) == 2  # simple aperçu tant qu'on n'a pas lâché
    timeline.dropEvent(QDropEvent(where, copy, data, none, NONE))
    tracks = window.engine.project.tracks_of("video")
    [clip] = window.engine.project.on_track(tracks[1].id)
    assert abs(clip.start - 50) <= 1 and clip.anchor == main(window)[0].id


def test_photo_is_anchored_and_placed_with_the_mouse(window, logo):
    assert logo.start == 45 and logo.anchor == main(window)[0].id
    wait(lambda: pixel(window, 0.5, 0.5) > 250 and pixel(window, 0.1, 0.5) < 80)
    window.timeline.select({logo.id})
    overlay, area = window.preview.overlay, window.preview.picture_area()
    start = area.center().toPoint()
    end = (area.center() + QPointF(-area.width() * 0.3, 0)).toPoint()
    QTest.mousePress(overlay, LEFT, pos=start)
    QTest.mouseMove(overlay, (start + end) / 2)
    QTest.mouseMove(overlay, end)
    wait(lambda: pixel(window, 0.2, 0.5) > 250)  # visible pendant le geste
    assert window.engine.project.get_clip(logo.id).look.x == 0
    QTest.mouseRelease(overlay, LEFT, pos=end)
    look = window.engine.project.get_clip(logo.id).look
    assert abs(look.x + 0.3) < 0.01 and look.y == 0
    corner = overlay._corners(window.engine.project.get_clip(logo.id))[2].toPoint()
    center = overlay._center(window.engine.project.get_clip(logo.id)).toPoint()
    half = (corner + center) / 2
    QTest.mousePress(overlay, LEFT, pos=corner)
    QTest.mouseMove(overlay, half + QPoint(5, 5))
    QTest.mouseMove(overlay, half)
    QTest.mouseRelease(overlay, LEFT, pos=half)
    assert abs(window.engine.project.get_clip(logo.id).look.scale - 0.5) < 0.02
    key(window, Qt.Key.Key_Z, CTRL)
    key(window, Qt.Key.Key_Z, CTRL)
    assert window.engine.project.get_clip(logo.id).look.x == 0


def test_inspector_changes_picture_and_sound(window):
    QTest.mouseClick(window.timeline.viewport(), LEFT, pos=point(window, 60))
    window.player.seek(45)
    wait(lambda: 40 < pixel(window, 0.5, 0.5) < 80)
    inspector = window.inspector
    inspector._choose("Couleur")
    row = inspector.rows["exposure"][0]
    row.slider.setSliderDown(True)
    row.slider.setValue(900)
    wait(lambda: pixel(window, 0.5, 0.5) > 100)  # en direct
    assert main(window)[0].look.exposure == 0
    row.slider.setSliderDown(False)
    assert main(window)[0].look.exposure == pytest.approx(2.4)
    row._reset()
    assert main(window)[0].look.exposure == 0
    wait(lambda: pixel(window, 0.5, 0.5) < 80)
    inspector._choose("Son")
    inspector.rows["fade_in"][1].box.setValue(1.5)
    assert sounds(window)[0].look.fade_in == 1.5 and main(window)[0].look.fade_in == 0


def test_media_can_be_sorted_searched_and_shown_as_list(window, tmp_path):
    for name in ("zebre", "Abeille"):
        Image.new("RGB", (20, 20)).save(tmp_path / f"{name}.png")
    window.import_files([str(tmp_path / "zebre.png"), str(tmp_path / "Abeille.png")])
    panel = window.media
    assert panel.names() == ["rush.mp4", "zebre.png", "Abeille.png"]
    panel._sort.setCurrentText("Nom")
    assert panel.names() == ["Abeille.png", "rush.mp4", "zebre.png"]
    panel._reverse()
    assert panel.names() == ["zebre.png", "rush.mp4", "Abeille.png"]
    panel._search.setText("abe")
    assert panel.names() == ["Abeille.png"]
    grid = panel.grid
    panel._toggle_view()
    assert panel.grid != grid
    panel._search.clear()
    panel._reverse()
    panel._sort.setCurrentText("Ajout")


def test_project_format_and_theme(window):
    window.inspector._ratio.setCurrentText("9:16")
    window.inspector._size.setCurrentText("1080p")
    window.inspector._format_picked(0)
    assert (window.engine.project.width, window.engine.project.height) == (1080, 1920)
    for name in ("light", "gray", "dark"):
        window._set_theme(name)
        window.grab()


def test_preview_shows_the_right_frame(window):
    for frame in (0, 77, 13):
        window.player.seek(frame)
        wait(
            lambda frame=frame: (
                window.preview.layers
                and read_number(window.preview.layers[0][1].planes[0]) == frame
            )
        )


def test_preview_reaches_the_screen(window):
    """Image claire à 1 s, sombre à 1,5 s : on vérifie les pixels affichés, pas l'état interne."""

    def level():
        image = window.preview.grabFramebuffer()
        return image.pixelColor(image.width() // 2, image.height() // 2).red()

    window.player.seek(30)
    wait(lambda: level() > 220)
    window.player.seek(45)
    wait(lambda: 40 < level() < 80)


def test_playback_stops_at_the_end(window):
    window.player.seek(60)
    QTest.keyClick(window, Qt.Key.Key_Space)
    assert window.player.playing
    wait(lambda: not window.player.playing)
    assert window.player.frame == 120


def outcome(window):
    """Attend la fin de la file et renvoie sa dernière tâche."""
    wait(lambda: not window.queue.busy, 60)
    return window.queue.tasks[-1]


def test_export_runs_beside_the_editor(window, tmp_path):
    window._open_export()
    dialog = window._export
    dialog._path.setText(str(tmp_path / "film"))
    dialog._begin()
    assert window._queue_window.isVisible() and not dialog.isVisible()
    window.player.seek(30)
    window._split()  # le montage continue sans toucher à l'export
    task = outcome(window)
    assert "Terminé" in task.text, task.text
    assert Fraction(probe(str(tmp_path / "film.mp4"))["duration"]) == 4
    reader = VideoReader(str(tmp_path / "film.mp4"))
    assert read_number(reader.picture_at(Fraction(50, 30)).planes[0]) == 50


def test_export_window_only_shows_useful_settings(window, tmp_path):
    window._open_export()
    dialog, form = window._export, window._export.settings
    form.search.setText("flac sans perte")
    assert form.formats.count() >= 2
    form.choose("son-mp3")
    assert dialog._path.text().endswith(".mp3") and not form.rate.isVisible()
    form.search.clear()
    form.choose("mkv-h264")
    form.size.setCurrentIndex(form.size.findText("480p"))
    form.rate.setCurrentIndex(form.rate.findText("15 i/s"))
    dialog._path.setText(str(tmp_path / "petit.mkv"))
    assert form.summary.text().startswith("854×480, 15 i/s")
    wait(lambda: dialog._guess, 60)
    guess = dialog._guess
    assert dialog._weight.text().startswith("Environ") and dialog._time.text().startswith("Environ")
    dialog._begin()
    task = outcome(window)
    assert "Terminé" in task.text, task.text
    assert 0.6 < guess.size / (tmp_path / "petit.mkv").stat().st_size < 1.4
    info = probe(str(tmp_path / "petit.mkv"))
    assert (info["width"], info["height"], info["fps"]) == (854, 480, "15")


def test_expected_duration_says_who_encodes_and_why(window):
    window._open_export()
    dialog, form = window._export, window._export.settings

    def text(key, size, encoder, oversized=False):
        form.choose(key)
        form.size.setCurrentIndex(form.size.findText(size))
        return dialog._pace_text(Guess(1, 12_000, encoder, oversized))

    assert text("mp4-h265", "4320p 8K", "hevc_nvenc") == "Environ 3 h 20, par la carte graphique"
    assert text("mp4-h264", "720p HD", "libx264") == "Environ 3 h 20, par le processeur"
    limit = (
        "Environ 3 h 20, par le processeur : en H.264, la carte graphique s'arrête à 4096 pixels"
        " de côté"
    )
    assert text("mp4-h264", "4320p 8K", "libx264", True) == limit + ", contre 8192 en H.265"
    assert text("mp4-h264", "8640p 16K", "libx264", True) == limit
    assert text("mov-prores-422", "720p HD", "prores_ks") == "Environ 3 h 20"


def test_expected_durations_learn_from_finished_exports(app):
    texts = {3: "5 s", 43: "45 s", 58: "1 min", 3500: "58 min", 3590: "1 h", 60_223: "16 h 40"}
    assert {s: about_text(s) for s in texts} == {s: f"environ {t}" for s, t in texts.items()}
    learn(Guess(1, 100, "essai"), 10)
    assert _habit("essai") == 1  # trop court pour compter
    for _ in range(12):  # cet ordinateur met toujours une fois et demie la durée calculée
        learn(Guess(1, 100 * _habit("essai"), "essai"), 150)
    assert _habit("essai") == pytest.approx(1.5, rel=0.01)
    learn(Guess(1, 100, "essai"), 90_000)  # mis en veille pendant la nuit
    assert _habit("essai") < 2.3


def test_cancelled_export_leaves_nothing_and_the_next_one_starts(window, tmp_path):
    window.import_files([write_video(tmp_path / "long.mp4", seconds=20)])
    window.append(window.engine.project.media[-1].id)
    folder = tmp_path / "sortie"
    folder.mkdir()
    for name in ("film.mp4", "son.mp3"):
        window._open_export()
        window._export.settings.choose("mp4-h264" if name == "film.mp4" else "son-mp3")
        window._export._path.setText(str(folder / name))
        window._export._begin()
    first, second = window.queue.tasks
    wait(lambda: list(folder.iterdir()))
    assert (first.state, second.state) == ("running", "waiting")
    window.queue.cancel(first)
    assert outcome(window) is second and second.state == "done", second.text
    assert [f.name for f in folder.iterdir()] == ["son.mp3"]


def test_presets_follow_the_settings(window, monkeypatch):
    window._open_export()
    form = window._export.settings
    form.preset.setCurrentText("Discord, léger")
    form._preset_chosen(form.preset.currentIndex())
    assert (form.settings().short_side, form.settings().fps) == (720, "30")
    form.quality.setCurrentText("Haute")
    assert form.preset.currentText() == "Réglages libres"
    monkeypatch.setattr(QInputDialog, "getText", lambda *args, **more: ("Le mien", True))
    form._keep_preset()
    assert form.preset.currentText() == "Le mien"
    window._open_converter()  # les préréglages sont communs
    assert window._converter.settings.preset.findText("Le mien") > 0
    form._forget_preset()
    assert form.preset.findText("Le mien") < 0


def test_converter_turns_a_batch_into_new_files(window, tmp_path, video):
    photo = tmp_path / "photo.png"
    Image.new("RGB", (33, 21), "white").save(photo)
    window._open_converter([video, str(photo)])
    converter = window._converter
    converter.settings.choose("jpg")
    assert converter._start.text() == "Convertir 2 fichiers"
    wait(lambda: converter._weight.text().startswith("Environ"), 60)
    assert converter._time.text().endswith("en tout")
    converter.settings.choose("son-mp3")  # la photo n'a pas de son
    assert "Ignoré" in converter._list.item(1).text()
    converter.settings.choose("jpg")
    converter._folder.setText(str(tmp_path))
    converter._begin()
    assert window.queue.tasks, converter._status.text()
    outcome(window)
    assert [t.state for t in window.queue.tasks] == ["done", "done"], window.queue.tasks
    assert Image.open(tmp_path / "photo.jpg").size == (33, 21)
    assert len(list((tmp_path / "rush").iterdir())) == 120


def test_title_and_animation_from_the_interface(window):
    window.player.seek(0)
    window._add_title()
    title = window._selection()[0]
    assert title.title and window.inspector.title.isVisible()
    window.inspector.title.text.setPlainText("Minos")
    wait(lambda: window._selection()[0].title.text == "Minos")

    row = window.inspector.rows["x"][0]
    row.key.click()
    window.player.seek(30)
    row.box.setValue(50)
    row.box.editingFinished.emit()
    clip = window._selection()[0]
    assert [k.at for k in clip.animation("x").keys] == [0, 30]
    assert clip.look_at(15).x == pytest.approx(0.25)
    window.player.seek(15)
    wait(lambda: row.box.value() == pytest.approx(25))  # l'inspecteur suit la tête de lecture

    window.inspector.show_curve("x")
    curve = window.inspector.curves.editor
    assert curve.current().at == 0
    spot = curve._spot(30, 0.5).toPoint()
    QTest.mousePress(curve, LEFT, NONE, spot)
    QTest.mouseMove(curve, spot + QPoint(20, 0))
    QTest.mouseRelease(curve, LEFT, NONE, spot + QPoint(20, 0))
    moved = window._selection()[0].animation("x").keys[-1]
    assert moved.at > 30 and moved.value == pytest.approx(0.5, abs=0.02)
    window.inspector.curves.eases["Fixe"].click()
    window.engine.undo()


def test_speed_transition_and_nested_sequence_from_the_interface(window):
    window.player.seek(60)
    window._split()
    window._add_transition("circle")
    first, second = [c for c in window.engine.project.clips
                     if c.track_id == window.engine.project.main_track.id]  # fmt: skip
    assert second.transition.kind == "circle"
    window.timeline.select({second.id})
    speed = window.inspector._speeds[0]
    speed.start.box.setValue(200)
    speed.start.box.editingFinished.emit()
    assert window.engine.project.get_clip(second.id).length == 30
    speed.variable.click()
    assert speed.curve.isVisible() and window.engine.project.get_clip(second.id).length == 30

    window.timeline.select({c.id for c in window.engine.project.clips})
    window._nest()
    project = window.engine.project
    inner = next(m for m in project.media if m.is_sequence)
    clip = next(c for c in project.clips if c.media_id == inner.id)
    area = window.timeline.viewport()
    QTest.mouseDClick(area, LEFT, NONE, point(window, clip.start + 5, clip))
    assert window.engine.project.current == inner.id and window._back.isVisible()
    pause(100)
    window._back.click()
    assert window.engine.project.current == 0


def test_typing_a_title_shows_at_once_and_makes_one_step(window):
    window.player.seek(0)
    window._add_title()
    text = window.inspector.title.text
    clip = window._selection()[0]
    text.clear()
    for size, letter in enumerate("Prime", 1):
        QTest.keyClicks(text, letter)
        seen = window.preview.project.get_clip(clip.id).title.text
        assert seen == "Prime"[:size]  # sans attendre
    assert window.engine.project.get_clip(clip.id).title.text == "Titre"
    window.timeline.select(set())  # changer de clip garde la frappe
    wait(lambda: window.engine.project.get_clip(clip.id).title.text == "Prime")
    window.engine.undo()
    assert window.engine.project.get_clip(clip.id).title.text == "Titre"


def test_transition_settings_from_the_interface(window):
    window.player.seek(60)
    window._split()
    window._add_transition("wipe")
    second = max((c for c in window.engine.project.clips if c.transition), key=lambda c: c.start)
    window.timeline.select({second.id})
    section = window.inspector._transitions[0]
    now = lambda: window.engine.project.get_clip(second.id).transition  # noqa: E731
    assert section.sliders["angle"].isVisibleTo(section)
    assert not section.sliders["amount"].isVisibleTo(section)
    section.sliders["angle"].box.setValue(90)
    section.sliders["angle"].box.editingFinished.emit()
    section.align.setCurrentIndex(1)
    section.align.activated.emit(1)
    assert (now().kind, now().angle, now().align) == ("wipe", 90, "after")
    window._add_transition("")  # X reprend le dernier effet et ses réglages
    assert (now().kind, now().angle) == ("wipe", 90)


def test_shortcuts_are_chosen_by_pressing_a_key(window, tmp_path):
    shortcuts = window.shortcuts
    window._open_settings()
    window._settings.names.setCurrentRow(4)
    QTest.qWaitForWindowActive(window._settings, 1000)
    editor = window._settings.shortcuts

    def press(name, key, modifiers=NONE):
        capture = editor.rows[name].keys
        QTest.mouseClick(capture, LEFT)
        assert capture.listening
        QTest.keyClick(capture, key, modifiers)

    press("split", Qt.Key.Key_K)
    assert window.act_split.shortcut().toString() == "K"
    press("title", Qt.Key.Key_K, CTRL)
    assert window.act_title.shortcut().toString() == "Ctrl+K"
    press("nest", Qt.Key.Key_Escape)  # annule
    assert window.act_nest.shortcut().toString() == "Ctrl+G"
    press("link", Qt.Key.Key_K)  # prise : l'ancienne action la perd, et on le dit
    assert window.act_split.shortcut().isEmpty() and "Couper" in editor.status.text()
    press("play", Qt.Key.Key_Tab)
    assert window.act_play.shortcut().toString() == "Tab"

    export_to(str(tmp_path / "reglages.json"))
    shortcuts.restore()
    assert window.act_split.shortcut().toString() == "S"
    import_from(str(tmp_path / "reglages.json"))
    window._reload_settings()
    assert window.act_link.shortcut().toString() == "K" and window.act_split.shortcut().isEmpty()
    shortcuts.restore()
    window._settings.close()
    window.activateWindow()
    window.player.seek(60)
    QTest.keyClick(window, Qt.Key.Key_S)
    assert len(window.engine.project.clips) == 4


def test_a_bad_settings_file_changes_nothing(window, tmp_path):
    window.shortcuts.assign("split", "K")
    for text in ("", "[]", '{"simplecut": 1, "settings": {"theme": 3}}', '{"simplecut": 9}'):
        (tmp_path / "abime.json").write_text(text)
        with pytest.raises(ProjectError):
            import_from(str(tmp_path / "abime.json"))
    assert window.act_split.shortcut().toString() == "K"
    window.shortcuts.restore()


def test_save_and_recover_after_a_crash(window, tmp_path, monkeypatch, app):
    path = str(tmp_path / "projet.scut")
    window._write(path)
    assert not window.isWindowModified()
    window.player.seek(50)
    window._split()
    assert window.isWindowModified()
    window.recovery.write()
    project = window.engine.project
    assert load(path) != project

    window.recovery._lock.unlock()  # comme si le processus avait disparu
    window.recovery._path.rename(tmp_path / "recovery" / "1.scut")
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Yes)
    other = MainWindow(tmp_path / "recovery")
    other.offer_recovery()
    assert other.engine.project == project
    assert other._path == path and other.engine.dirty
    assert not (tmp_path / "recovery" / "1.scut").exists()
    other.engine.mark_saved()
    other.close()


def test_the_window_opens_before_saying_the_picture_cannot_be_drawn(app, tmp_path, monkeypatch):
    said = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *words: said.append(words[-1]))

    def refuse(**_options):
        raise ValueError("version 1.1")

    monkeypatch.setattr("simplecut.ui.preview.moderngl.create_context", refuse)
    window = MainWindow(tmp_path / "recovery")
    window.show()
    assert window.isVisible() and not said
    wait(lambda: said)
    assert "OpenGL 3.3" in said[0] and "version 1.1" in said[0]
    window.close()


def test_keys_are_reached_from_the_timeline_and_the_keyboard(window):
    clip = main(window)[0]
    window.timeline.select({clip.id})
    for frame in (20, 60):
        window.player.seek(frame)
        key(window, Qt.Key.Key_K)
    assert key_frames(main(window)[0]) == {20, 60}
    key(window, Qt.Key.Key_Left, CTRL)
    assert window.player.frame == 20
    key(window, Qt.Key.Key_Right, CTRL)
    assert window.player.frame == 60
    window.timeline.zoom_to_fit()
    spot = point(window, 20)
    top, height = window.timeline._rows(window.engine.project)[clip.track_id]
    spot.setY(round(top + height - 9))
    QTest.mouseClick(window.timeline.viewport(), LEFT, NONE, spot)
    assert window.player.frame == 20 and main(window)[0].start == clip.start


def test_leaving_the_full_screen_gives_the_window_back_as_it_was(window):
    for show, was in ((window.showMaximized, True), (window.showNormal, False)):
        show()
        window._toggle_full()
        assert window.isFullScreen() and not window.inspector.isVisible()
        QTest.keyClick(window, Qt.Key.Key_Escape)
        assert not window.isFullScreen() and window.isMaximized() == was
        assert window.inspector.isVisible()


def test_script_edits_the_montage_in_one_step(window, monkeypatch):
    window._open_scripts()
    scripts, runner = window._scripts, window.runner
    before = window.engine.project

    def run(source):
        scripts.editor.setPlainText(source)
        scripts.run()
        assert runner.busy

    run("clip = timeline.video[0].clips[0]\ntimeline.selection = [clip.split(1)]\nprint('fait')")
    wait(lambda: not runner.busy)
    assert starts(window) == [(0, 30), (30, 90)] and scripts.output.toPlainText() == "fait\n"
    assert window.timeline.selection == {main(window)[1].id}
    window.act_undo.trigger()
    assert window.engine.project == before

    run("timeline.split(1)\nrate")
    wait(lambda: not runner.busy)
    assert window.engine.project == before and "NameError" in scripts.output.toPlainText()
    assert scripts.editor.textCursor().blockNumber() == 1

    run("while True: pass")
    pause(300)
    scripts._stop.click()
    assert not runner.busy and window.engine.project == before

    run("import time\ntime.sleep(0.5)\ntimeline.split(1)")
    window.engine.run("split", frame=60)  # le montage change entre-temps
    wait(lambda: not runner.busy)
    assert starts(window) == [(0, 60), (60, 60)] and "a changé" in scripts.output.toPlainText()


def test_script_editor_indents(window):
    window._open_scripts()
    editor = window._scripts.editor
    editor.setPlainText("")
    QTest.keyClicks(editor, "for a in b:")
    QTest.keyClick(editor, Qt.Key.Key_Return)
    QTest.keyClicks(editor, "c")
    assert editor.toPlainText() == "for a in b:\n    c"
    editor.selectAll()
    QTest.keyClick(editor, Qt.Key.Key_Tab)
    assert editor.toPlainText() == "    for a in b:\n        c"
    QTest.keyClick(editor, Qt.Key.Key_Backtab, Qt.KeyboardModifier.ShiftModifier)
    assert editor.toPlainText() == "for a in b:\n    c"


def test_silences_are_shown_then_cut(window):
    window._open_silences()
    silences = window._silences
    wait(lambda: silences._found)
    assert len(window.timeline._marks) == 4 and "4 silences" in silences._status.text()
    before = window.engine.project
    silences._fields["shortest"].setValue(5)
    wait(lambda: not silences._found)
    assert not window.timeline._marks and not silences._go.isEnabled()
    silences._fields["shortest"].setValue(0.5)
    wait(lambda: silences._found)
    silences.apply()
    assert len(main(window)) == 4 and window.engine.project.duration < 60
    assert not window.timeline._marks and not silences.isVisible()
    window.act_undo.trigger()
    assert window.engine.project == before


def test_subtitles_from_the_interface(window, fake, monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_CUDA", "1")  # la carte graphique échoue, le processeur prend le relais
    window._open_captions()
    captions = window._captions
    captions._style.setCurrentIndex(captions._style.findData("word"))
    captions._go.click()
    assert window.speech.busy and not captions._go.isEnabled()
    wait(lambda: not window.speech.busy)
    texts = [c.title.text for c in window.engine.project.clips if c.title]
    assert texts == ["mot0", "mot1", "mot2", "mot3"], captions._status.text()
    captions._size.setValue(80)
    captions._go.click()  # déjà transcrit : immédiat, et remplace les précédents
    titles = [c.title for c in window.engine.project.clips if c.title]
    assert len(titles) == 4 and titles[0].size == 80
    path = tmp_path / "a.srt"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(path), ""))
    captions._export.click()
    assert "mot3" in path.read_text(encoding="utf-8")


def test_deleting_words_cuts_the_video(window, fake):
    window.left_tabs["Texte"].click()
    panel = window.words
    assert not panel.text.isVisible() and panel._make.isVisible()
    panel._make.click()
    wait(lambda: not window.speech.busy)
    assert panel.text.toPlainText() == "mot0 mot1 mot2 mot3" and not panel._make.isVisible()

    window.player.seek(31)
    wait(lambda: panel._current == 1)  # le mot entendu
    panel.search.setText("MOT2")
    panel.search.returnPressed.emit()
    assert panel.text.textCursor().selectedText() == "mot2" and window.player.frame == 60
    assert window.timeline._marks and "Supprimer" in panel._erase.text()

    before = window.engine.project
    window.timeline.select({main(window)[0].id})
    panel.text.setFocus()
    key(panel.text, Qt.Key.Key_Delete)
    wait(lambda: panel.text.toPlainText() == "mot0 mot1 mot3")
    clips = main(window)
    assert len(clips) == 2 and clips[1].start == clips[0].end
    assert 85 < window.engine.project.duration < 95  # la seconde de mot2 a disparu
    window.act_undo.trigger()
    assert window.engine.project == before
    wait(lambda: "mot2" in panel.text.toPlainText())
    window.left_tabs["Médias"].click()
    assert not window.timeline._marks


def test_text_follows_the_montage(window, fake):
    window.left_tabs["Texte"].click()
    window.words._make.click()
    wait(lambda: not window.speech.busy)
    window.engine.run("split", frame=60)
    window.engine.run("move_clip", clip_id=main(window)[1].id, start=0)
    wait(lambda: window.words.text.toPlainText() == "mot2 mot3 mot0 mot1")
    window.words.text.selectAll()
    window.words.erase()
    assert not window.words._words or window.engine.project.duration < 60


def test_keys_are_dragged_chosen_and_deleted_on_the_timeline(window):
    clip = main(window)[0]
    window.timeline.zoom_to_fit()
    window.timeline.select({clip.id})
    for frame in (20, 60):
        window.player.seek(frame)
        key(window, Qt.Key.Key_K)

    def spot(frame):
        top, height = window.timeline._rows(window.engine.project)[clip.track_id]
        return QPoint(round(window.timeline._x(frame)), round(top + height - 9))

    drag(window, spot(20), spot(33))
    assert key_frames(main(window)[0]) == {33, 60} and main(window)[0].start == 0
    assert window.timeline.keys == {(clip.id, 33)}
    QTest.mouseClick(window.timeline.viewport(), LEFT, CTRL, spot(60))
    drag(window, spot(60), spot(200))  # les deux ensemble, sans sortir du clip
    assert key_frames(main(window)[0]) == {92, 119}
    window.timeline.viewport().repaint()
    key(window, Qt.Key.Key_Delete)
    assert not key_frames(main(window)[0]) and len(main(window)) == 1


def test_fades_and_volume_are_dragged_on_the_clip(window):
    window.timeline.zoom_to_fit()
    timeline, clip, sound = window.timeline, main(window)[0], sounds(window)[0]
    start = timeline._fade_spot(clip, "fade_in", timeline._body(clip)).toPoint()
    drag(window, start, QPoint(round(timeline._x(30)), start.y() + 3))
    assert main(window)[0].look.fade_in == pytest.approx(1, abs=0.05)
    assert main(window)[0].start == 0 and main(window)[0].length == clip.length

    body = timeline._body(sound)
    level = QPoint(round(timeline._x(60)), round(_volume_y(0, body)))
    drag(window, level, level + QPoint(0, 8))
    assert -40 < sounds(window)[0].look.volume < -3
    now = QPoint(level.x(), round(_volume_y(sounds(window)[0].look.volume, body)))
    QTest.mouseClick(timeline.viewport(), LEFT, CTRL, now)
    assert key_frames(sounds(window)[0]) == {60}
    QTest.mouseDClick(timeline.viewport(), LEFT, NONE, now)
    assert not key_frames(sounds(window)[0]) and sounds(window)[0].look.volume == 0


def test_copy_paste_duplicate_and_markers(window):
    clip = main(window)[0]
    window.timeline.select(window.engine.project.with_partners({clip.id}))
    key(window, Qt.Key.Key_D, CTRL)
    assert starts(window) == [(0, 120), (120, 120)] and len(sounds(window)) == 2
    assert window.timeline.selection.isdisjoint({clip.id}) and not window.act_paste.isEnabled()
    key(window, Qt.Key.Key_X, CTRL)
    assert starts(window) == [(0, 120)]
    window.player.seek(120)
    key(window, Qt.Key.Key_V, CTRL)
    assert starts(window) == [(0, 120), (120, 120)]
    window._set_look({"scale": 2.0})
    key(window, Qt.Key.Key_C, CTRL)
    window.timeline.select({clip.id})
    window.act_paste_look.trigger()
    assert main(window)[0].look.scale == 2

    window.player.seek(50)
    key(window, Qt.Key.Key_M)
    window.player.seek(0)
    key(window, Qt.Key.Key_Down)
    assert window.player.frame == 50
    window.timeline.zoom_to_fit()
    y = 6
    drag(window, *(QPoint(round(window.timeline._x(f)), y) for f in (50, 90)))
    assert [m.at for m in window.engine.project.markers] == [90]


def test_markers_are_chosen_and_removed_together(window):
    window.timeline.zoom_to_fit()
    window.engine.run("add_markers", frames=[20, 40, 60, 80, 100])
    line, area = window.timeline, window.timeline.viewport()
    marks = lambda: [m.at for m in window.engine.project.markers]  # noqa: E731
    at = lambda frame: QPoint(round(line._x(frame)), 6)  # noqa: E731
    line.select({main(window)[0].id})
    QTest.mouseClick(area, LEFT, NONE, at(20))
    assert line.markers == {20} and not line.selection  # Suppr ne peut viser qu'une chose
    key(window, Qt.Key.Key_Delete)
    assert marks() == [40, 60, 80, 100] and len(main(window)) == 1
    drag(window, at(30), at(70), Qt.KeyboardModifier.ShiftModifier)
    assert line.markers == {40, 60}
    QTest.mouseClick(area, LEFT, CTRL, at(80))
    assert line.markers == {40, 60, 80}
    window.act_snap.setChecked(False)
    drag(window, at(60), at(65))  # les autres suivent
    assert marks() == pytest.approx([45, 65, 85, 100], abs=1) and len(line.markers) == 3
    window.act_snap.setChecked(True)
    key(window, Qt.Key.Key_Delete)
    assert marks() == [100] and not line.markers
    window.engine.undo()
    assert len(marks()) == 4
    drag(window, at(5), at(110), Qt.KeyboardModifier.ShiftModifier)
    assert len(line.markers) == 4
    line.select({main(window)[0].id})
    assert not line.markers
    key(window, Qt.Key.Key_Delete)
    assert not main(window) and len(marks()) == 4


@pytest.fixture
def titles(window):
    """Trois titres de 20 images qui se suivent sur une piste, à 10, 40 et 80. Rien n'aimante."""
    window.engine.run("add_title", start=10, length=20)
    track = window.engine.project.tracks_of("video")[1].id
    for start in (40, 80):
        window.engine.run("add_title", start=start, length=20, track_id=track)
    window.timeline.snapping = False
    window.timeline.zoom_to_fit()
    return lambda: window.engine.project.on_track(track)


def test_timeline_gestures_apply_to_the_whole_selection(window, titles):
    timeline, (a, b, c) = window.timeline, titles()
    timeline.select({a.id, b.id})
    drag(window, point(window, 50, b), point(window, 55, b))
    assert [(t.start, t.length) for t in titles()] == [(15, 20), (45, 20), (80, 20)]
    assert timeline.selection == {a.id, b.id} and window.engine.undo_label == "Déplacer"
    drag(window, point(window, 64.7, b), point(window, 57, b))  # le bord droit
    first, second, _ = titles()
    assert (first.start, second.start) == (15, 45) and first.length == second.length < 14
    key(window, Qt.Key.Key_Z, CTRL)
    assert [t.length for t in titles()] == [20, 20, 20]  # un seul geste, une seule étape

    corner = point(window, 75, c) - QPoint(0, 40)  # Ctrl : le cadre s'ajoute à la sélection
    drag(window, corner, point(window, 90, c), CTRL)
    assert timeline.selection == {a.id, b.id, c.id}
    QTest.mouseClick(timeline.viewport(), LEFT, CTRL, point(window, 90, c))
    assert timeline.selection == {a.id, b.id}
    QTest.mouseClick(timeline.viewport(), LEFT, NONE, point(window, 50, b))
    assert timeline.selection == {b.id}  # un simple clic ne garde que lui

    key(window, Qt.Key.Key_A, CTRL)
    assert len(timeline.selection) == 5
    window.player.seek(45)
    key(window, Qt.Key.Key_A, CTRL | Qt.KeyboardModifier.ShiftModifier)
    assert timeline.selection == {b.id, c.id}


def test_fades_and_volume_apply_to_the_whole_selection(window):
    window.player.seek(60)
    key(window, Qt.Key.Key_S)
    timeline, (quiet, loud) = window.timeline, sounds(window)
    window.engine.run("set_look", clip_ids=[quiet.id], volume=-6)
    timeline.zoom_to_fit()
    key(window, Qt.Key.Key_A, CTRL)
    body = timeline._body(loud)
    level = QPoint(round(timeline._x(90)), round(_volume_y(0, body)))
    drag(window, level, level + QPoint(0, 8))
    before, after = (c.look.volume for c in sounds(window))
    assert after < -3 and before == pytest.approx(after - 6)  # l'écart entre eux reste

    first, second = main(window)
    spot = timeline._fade_spot(second, "fade_out", timeline._body(second)).toPoint()
    drag(window, spot, QPoint(round(timeline._x(105)), spot.y()))
    assert [c.look.fade_out for c in main(window)] == [pytest.approx(0.5, abs=0.05)] * 2
    assert all(c.look.fade_out == 0 for c in sounds(window))
    spot = timeline._fade_spot(main(window)[0], "fade_out", timeline._body(first)).toPoint()
    QTest.mouseDClick(timeline.viewport(), LEFT, NONE, spot)
    assert [c.look.fade_out for c in main(window)] == [0, 0]

    window.act_transition.trigger()
    assert [bool(c.transition) for c in main(window)] == [False, True]


def test_preview_gestures_apply_to_the_whole_selection(window, titles):
    overlay, area = window.preview.overlay, window.preview.picture_area()
    a, b, _ = titles()
    window.engine.run("set_look", clip_ids=[a.id], x=0.2, scale=2)
    window.timeline.select({a.id, b.id})
    window.player.seek(45)  # seul le deuxième titre est à l'écran

    def pull(start, end):
        QTest.mousePress(overlay, LEFT, NONE, start.toPoint())
        QTest.mouseMove(overlay, ((start + end) / 2).toPoint())
        QTest.mouseMove(overlay, end.toPoint())
        QTest.mouseRelease(overlay, LEFT, NONE, end.toPoint())
        return [t.look for t in titles()[:2]]

    first, second = pull(area.center(), area.center() + QPointF(area.width() * 0.1, 0))
    assert second.x == pytest.approx(0.1, abs=0.01) and first.x == pytest.approx(second.x + 0.2)
    b = titles()[1]
    center, corner = overlay._center(b), overlay._corners(b)[2]
    first, second = pull(corner, center + (corner - center) * 1.5)
    assert second.scale == pytest.approx(1.5, abs=0.05)
    assert first.scale == pytest.approx(2 * second.scale, abs=0.001)
    knob = overlay._knob(titles()[1])
    first, second = pull(knob, center + QPointF(center.y() - knob.y(), 0))  # un quart de tour
    assert first.rotation == second.rotation == 90
    assert titles()[2].look.x == titles()[2].look.rotation == 0

    # Ctrl + clic ajoute ce qu'on vise, un simple clic ne garde que lui.
    wait(lambda: len(window.preview.layers) == 2)
    QTest.mouseClick(overlay, LEFT, CTRL, (area.topLeft() + QPointF(9, 9)).toPoint())
    assert main(window)[0].id in window.timeline.selection
    QTest.mouseClick(overlay, LEFT, NONE, center.toPoint())
    assert window.timeline.selection == {b.id}


def test_several_media_are_added_dropped_and_removed_together(window, tmp_path):
    for name in ("un", "deux"):
        Image.new("RGB", (32, 18)).save(tmp_path / f"{name}.png")
    window.import_files([str(tmp_path / "un.png"), str(tmp_path / "deux.png")])
    engine, media, timeline = window.engine, window.media.list, window.timeline
    photos = [m.id for m in engine.project.media if m.is_image]
    for row in (2, 1):  # l'ordre des clics ne compte pas
        media.item(row).setSelected(True)
    media.item(0).setSelected(False)
    assert window.media.chosen() == photos
    data = media.mimeData(media.selectedItems())
    where = QPointF(
        timeline._x(30), timeline._rows(engine.project)[main(window)[0].track_id][0] - 10
    )
    copy, none = Qt.DropAction.CopyAction, Qt.MouseButton.NoButton
    timeline.dragMoveEvent(QDragMoveEvent(where.toPoint(), copy, data, none, NONE))
    timeline.dropEvent(QDropEvent(where, copy, data, none, NONE))
    first, second = on_new_track(window)
    assert (first.media_id, second.media_id) == tuple(photos)
    assert abs(first.start - 30) <= 1 and second.start == first.end
    key(window, Qt.Key.Key_Z, CTRL)

    window.player.seek(20)
    window.append(*photos)
    first, second = on_new_track(window)
    assert (first.start, second.start) == (20, first.end)
    key(window, Qt.Key.Key_Z, CTRL)
    window.media.remove_requested.emit(photos)
    assert len(engine.project.media) == 1
    key(window, Qt.Key.Key_Z, CTRL)
    assert len(engine.project.media) == 3


def on_new_track(window):
    return window.engine.project.on_track(window.engine.project.tracks_of("video")[1].id)


def test_the_timeline_scrolls_when_a_gesture_reaches_its_edge(window, titles):
    timeline, title = window.timeline, titles()[0]
    timeline.set_scale(30)
    timeline.horizontalScrollBar().setValue(0)
    area, start = timeline.viewport(), point(window, 15, title)
    edge = QPoint(area.width() - 5, start.y())
    seen = timeline._frame(edge.x())
    QTest.mousePress(area, LEFT, NONE, start)
    QTest.mouseMove(area, start + QPoint(20, 0))
    QTest.mouseMove(area, edge)
    wait(lambda: timeline.horizontalScrollBar().value() > 300)  # sans bouger la souris
    QTest.mouseRelease(area, LEFT, NONE, edge)
    there = timeline.horizontalScrollBar().value()
    assert window.engine.project.get_clip(title.id).start > seen
    pause(100)
    assert timeline.horizontalScrollBar().value() == there  # le geste fini, elle s'arrête


def test_the_assistant_edits_in_one_step(window, monkeypatch):
    from simplecut.ui import assistant

    monkeypatch.setattr(assistant, "choice", lambda: ("local", "petit"))
    window.left_tabs["Assistant"].click()
    panel, before = window.helper, window.engine.project
    tasks = []
    monkeypatch.setattr(window.assistant, "start", lambda task, key: tasks.append(task))
    panel.entry.setFocus()
    QTest.keyClicks(panel.entry, "Coupe <ici>")
    QTest.keyClick(panel.entry, Qt.Key.Key_Return)
    assert tasks[0]["text"] == "Coupe <ici>" and "<ici>" in panel.talk.toPlainText()
    assert window.engine.project is before

    copy = Engine(before)
    copy.run("split", frame=60)
    copy.run("toggle_marker", frame=10)
    window.assistant.spoke.emit("C'est <fait>.")
    window.assistant.acted.emit("Coupe", True)
    done = {"project": to_dict(copy.project), "commands": copy.journal(), "history": [{}]}
    window.assistant.finished.emit("", done | {"cost": 0.0})
    assert len(main(window)) == 2 and "C'est <fait>." in panel.talk.toPlainText()
    window.engine.undo()
    assert window.engine.project == before

    panel.entry.setPlainText("Encore")
    panel.send()
    assert tasks[1]["history"] == [{}]
    window.assistant.finished.emit("Panne", {})  # la demande revient dans la zone de saisie
    assert panel.entry.toPlainText() == "Encore" and window.engine.project == before
    assert "Panne" in panel.talk.toPlainText()
