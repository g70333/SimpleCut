"""Page Effets de l'inspecteur : les effets, le détourage et le suivi."""

from __future__ import annotations

from PySide6.QtCore import QSettings, Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ..core.model import Look
from ..matting.engine import MODELS, USUAL, missing
from .rows import LABEL
from .servers import ServerChoice, chosen
from .widgets import Check, Choice, Segments, Swatch, number

# Tout prêts : nom, réglages, et durée en secondes de ceux qui ne durent qu'un instant.
PRESETS: dict[str, tuple[str, dict[str, float], float]] = {
    "impact": ("Impact, à la tête de lecture", {"shake": 0.9, "aberration": 0.8}, 0.45),
    "burst": ("Glitch bref, à la tête de lecture", {"glitch": 0.7}, 0.3),
    "rush": ("Accélération, à la tête de lecture", {"zoom_blur": 0.7, "aberration": 0.5}, 0.5),
    "cinema": ("Cinéma", {"flare": 0.3, "halation": 0.3, "vignette": 0.4, "grain": 0.15}, 0),
    "film": ("Pellicule", {"halation": 0.4, "grain": 0.3, "vignette": 0.25}, 0),
    "tape": ("Vieille cassette", {"fringe": 0.4, "grain": 0.3, "blur": 0.1, "glitch": 0.06}, 0),
    "tube": ("Télévision à tube", {"scan": 0.7, "bulge": 0.15, "vignette": 0.4, "glow": 0.3}, 0),
    "helmet": ("Caméra embarquée", {"bulge": 0.5, "aberration": 0.3, "vignette": 0.35}, 0),
    "handheld": ("Caméra à l'épaule", {"shake": 0.15}, 0),
    "dream": ("Rêve", {"glow": 0.5, "blur": 0.12, "vignette": 0.2}, 0),
    "comic": ("Bande dessinée", {"halftone": 0.5, "posterize": 0.5, "outline": 0.8}, 0),
}


def effect_shown(name: str, look: Look) -> bool:
    """Vrai si cet effet, ou celui que ce réglage complète, est en service."""
    return getattr(look, "motion" if name == "motion_angle" else name) != 0


class ScreenTool(QWidget):
    """Ce qu'on retire de l'image : rien, un fond vert, ou tout sauf le sujet."""

    changed = Signal(dict)
    wanted = Signal()  # trouver la couleur du fond et le retirer
    subject_wanted = Signal(str)  # détourer le sujet, avec ce modèle
    stopped = Signal()
    revealed = Signal()  # montrer ou non le masque

    def __init__(self):
        super().__init__()
        self._clip, self._page = 0, ""  # "", "screen" ou "subject"
        self._color, self._subject = "", ""
        self.busy = False
        self._only_screen = False
        ways = self._ways = Segments(
            ("Aucun", "Garder toute l'image"),
            ("Fond vert", "Retirer un fond uni. Sa couleur est cherchée dans l'image affichée"),
            ("Sujet", "Garder la personne ou l'objet principal, sans fond vert"),
        )
        self.none, self.find, self.person = ways.buttons
        self.none.clicked.connect(self._drop)
        self.find.clicked.connect(self._key)
        self.person.clicked.connect(lambda: self._turn("subject"))

        self.color = Swatch("Couleur du fond")
        self.color.picked.connect(lambda color: self.changed.emit({"screen": color}))
        self.pick = QPushButton("Pipette", checkable=True)
        self.pick.setToolTip("Cliquer dans l'image sur la couleur du fond")
        self.pick.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.search = _button("Détecter", self.wanted)
        self.search.setToolTip("Chercher à nouveau la couleur du fond dans l'image affichée")

        self.model = Choice()
        for name, model in MODELS.items():
            self.model.addItem(model.label, name)
            self.model.setItemData(self.model.count() - 1, model.about, Qt.ItemDataRole.ToolTipRole)
        chosen = self.model.findData(QSettings().value("subject/model", USUAL))
        self.model.setCurrentIndex(max(0, chosen))
        self.model.activated.connect(self._pick)
        self.subject = _button("Détourer le sujet", self._ask)
        self.subject.setToolTip("Calculé pour toute la durée du clip")
        self.server = ServerChoice()
        self.server.changed.connect(self._show_note)
        self._note = QLabel(objectName="quiet")
        self.state = QLabel(objectName="quiet")
        self.stop = _button("Arrêter", self.stopped)

        seen = Segments(
            ("Résultat", "L'image, sans ce qui est retiré"),
            ("Masque", "En blanc ce qui reste de l'image, en noir ce qui est retiré"),
        )
        self.result, self.matte = seen.buttons
        for button in seen.buttons:
            button.clicked.connect(self.revealed)

        self._screen = _line("Couleur", self.color, self.pick, self.search)
        self._model = _line("Modèle", self.model)
        self._where = _line("Calculer sur", self.server)
        self._work = _line("", self.state, self.stop)
        self._seen = _line("Afficher", seen)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 4)
        column.setSpacing(6)
        for widget in (
            ways, self._screen, self._model, self._where, self._note, self.subject,
            self._work, self._seen,
        ):  # fmt: skip
            column.addWidget(widget)
        self.show_cut(0, "", "")

    def _drop(self) -> None:
        if self.pick.isChecked():
            self.pick.click()
        self._page = ""
        if self._color or self._subject:
            self.changed.emit({"screen": "", "subject": ""})
        self._show()

    def _key(self) -> None:
        self._turn("screen")
        if not self._color:
            self.wanted.emit()

    def _turn(self, page: str) -> None:
        self._page = page
        self._show()

    def _ask(self) -> None:
        self.subject_wanted.emit(self.model.currentData())

    def _pick(self, _index: int) -> None:
        QSettings().setValue("subject/model", self.model.currentData())
        self._show_note()

    def _show_note(self) -> None:
        size = 0 if chosen() else missing(self.model.currentData())
        self._note.setText(f"{number(round(size, 1))} Go à télécharger la première fois")
        shown = self._page == "subject" and not self.busy and not self._subject
        self._note.setVisible(size > 0 and shown)

    def show_cut(self, clip: object, color: str, subject: str, only_screen: bool = False) -> None:
        """Ce qui est retiré du clip choisi : une couleur, le décor d'un sujet, ou rien. Un nœud
        n'a que le fond vert."""
        self._only_screen = only_screen
        if (clip, color, subject) != (self._clip, self._color, self._subject):
            kept = self._page if clip == self._clip and not self._color + self._subject else ""
            self._page = "screen" if color else "subject" if subject else kept
        self._clip, self._color, self._subject = clip, color, subject
        self._show()

    def show_progress(self, text: str) -> None:
        """L'avancement du détourage, ou rien s'il n'y en a pas en cours."""
        self.busy = bool(text)
        self.state.setText(text)
        self._show()

    def refresh_servers(self) -> None:
        self.server.refresh()
        self._show()

    def _show(self) -> None:
        page = "screen" if self._only_screen else "subject" if self.busy else self._page
        self._ways.setVisible(not self._only_screen)
        for button, name in ((self.none, ""), (self.find, "screen"), (self.person, "subject")):
            button.setChecked(page == name)
        self._screen.setVisible(page == "screen")
        self.color.setVisible(bool(self._color))
        if self._color:
            self.color.show_color(self._color)
        asking = page == "subject" and not self.busy
        self._model.setVisible(asking)
        self._where.setVisible(asking and self.server.useful)
        self.subject.setText("Refaire le détourage" if self._subject else "Détourer le sujet")
        self.subject.setVisible(asking)
        self._work.setVisible(self.busy and not self._only_screen)
        seen = self._color if page == "screen" else self._subject
        self._seen.setVisible(bool(seen) and not self._only_screen)
        self._show_note()


def _line(label: str, *widgets: QWidget) -> QWidget:
    """Une ligne au pas des curseurs, sous leurs noms."""
    holder = QWidget()
    line = QHBoxLayout(holder)
    line.setContentsMargins(0, 0, 0, 0)
    if label:
        name = QLabel(label, objectName="quiet")
        name.setMinimumWidth(LABEL)
        line.addWidget(name)
    for widget in widgets:
        line.addWidget(widget, 0 if isinstance(widget, Swatch) else 1)
    return holder


def _button(text: str, use) -> QPushButton:
    button = QPushButton(text)
    button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    button.clicked.connect(use)
    return button


class FollowTool(QWidget):
    """Accrocher ce qui est choisi à un élément de l'image, et l'avancement de la recherche."""

    wanted = Signal()
    stopped = Signal()

    def __init__(self):
        super().__init__()
        self.start = QPushButton(checkable=True)
        self.start.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.start.clicked.connect(self.wanted)
        self.size, self.turn = Check("Taille"), Check("Rotation")
        self.size.setToolTip("Grandir et rapetisser avec l'élément")
        self.turn.setToolTip("Tourner avec l'élément")
        for check in (self.size, self.turn):
            check.setChecked(True)
        stop = QPushButton("Arrêter", objectName="small")
        stop.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        stop.clicked.connect(self.stopped)
        self.stop = stop
        self.state = QLabel(objectName="quiet")
        self._line = QWidget()
        line = QHBoxLayout(self._line)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(self.state)
        line.addStretch()
        line.addWidget(stop)
        choices = QHBoxLayout()
        choices.addWidget(self.size)
        choices.addWidget(self.turn)
        choices.addStretch()
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 2)
        column.addWidget(self.start)
        column.addWidget(self._line)
        column.addLayout(choices)
        self.show_progress(None)

    def show_zone(self, around: bool) -> None:
        """`around` : une zone est choisie, et elle entoure déjà ce qu'il faut suivre."""
        self.start.setText("Suivre ce que la zone entoure" if around else "Suivre un élément")
        self.start.setToolTip(
            "La zone reste sur ce qu'elle entoure dans l'image affichée"
            if around
            else "Entourer dans l'image l'élément auquel accrocher ce qui est choisi"
        )

    def show_progress(self, text: str) -> None:
        """L'avancement de la recherche, ou rien s'il n'y en a pas en cours."""
        self.start.setVisible(not text)
        self._line.setVisible(bool(text))
        self.state.setText(text)
