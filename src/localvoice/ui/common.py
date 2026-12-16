"""Composants partagés de l'interface : contexte applicatif, journal, lecteur audio, sélecteurs."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Qt, QUrl, Signal
from PySide6.QtGui import QFont, QTextCursor
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QWidget,
)

from ..database import Database
from ..settings import Settings

LANGUAGES: list[tuple[str, str]] = [("somali", "Somali (Af-Soomaali)"), ("afar", "Afar (Qafar af)")]


class AppContext(QObject):
    """Objets partagés entre les onglets + signaux de rafraîchissement."""

    speakers_changed = Signal()
    datasets_changed = Signal()
    models_changed = Signal()
    sysinfo_changed = Signal(dict)

    def __init__(self, settings: Settings, db: Database) -> None:
        super().__init__()
        self.settings = settings
        self.db = db
        self.sysinfo: dict[str, Any] = {}
        self.player = AudioPlayer(self)

    def set_sysinfo(self, info: dict[str, Any]) -> None:
        self.sysinfo = info
        self.sysinfo_changed.emit(info)

    def best_vram_gb(self) -> float:
        gpus = self.sysinfo.get("gpus") or []
        values = [g.get("total_vram_gb") or 0 for g in gpus if g.get("total_vram_gb")]
        return float(max(values)) if values else 0.0


class AudioPlayer(QObject):
    """Lecteur audio unique de l'application (un seul son à la fois)."""

    state_changed = Signal(bool)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.output = QAudioOutput(self)
        self.output.setVolume(1.0)
        self.player = QMediaPlayer(self)
        self.player.setAudioOutput(self.output)
        self.player.playbackStateChanged.connect(
            lambda s: self.state_changed.emit(s == QMediaPlayer.PlaybackState.PlayingState)
        )

    def play(self, path: str | Path) -> bool:
        path = Path(path)
        if not path.is_file():
            return False
        self.player.stop()
        self.player.setSource(QUrl())  # force le rechargement d'un fichier régénéré au même chemin
        self.player.setSource(QUrl.fromLocalFile(str(path.resolve())))
        self.player.play()
        return True

    def stop(self) -> None:
        self.player.stop()


class LogView(QPlainTextEdit):
    """Zone de journal en lecture seule, limitée en taille, horodatée."""

    def __init__(self, parent: QWidget | None = None, max_lines: int = 5000) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setMaximumBlockCount(max_lines)
        font = QFont("Consolas")
        font.setStyleHint(QFont.StyleHint.Monospace)
        font.setPointSize(9)
        self.setFont(font)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)

    def append_line(self, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.appendPlainText(f"[{stamp}] {text}")
        self.moveCursor(QTextCursor.MoveOperation.End)


class LanguageSpeakerBar(QWidget):
    """Barre « Langue + Locuteur » réutilisée par plusieurs onglets."""

    changed = Signal()

    def __init__(self, ctx: AppContext, parent: QWidget | None = None, with_speaker: bool = True) -> None:
        super().__init__(parent)
        self.ctx = ctx
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Langue :"))
        self.language = QComboBox()
        for code, label in LANGUAGES:
            self.language.addItem(label, code)
        last = ctx.settings.get("last_language")
        index = self.language.findData(last)
        if index >= 0:
            self.language.setCurrentIndex(index)
        layout.addWidget(self.language)
        self.speaker: QComboBox | None = None
        if with_speaker:
            layout.addWidget(QLabel("Locuteur :"))
            self.speaker = QComboBox()
            self.speaker.setMinimumWidth(180)
            layout.addWidget(self.speaker)
            self.speaker.currentIndexChanged.connect(lambda _i: self.changed.emit())
            ctx.speakers_changed.connect(self.reload_speakers)
        layout.addStretch(1)
        self.language.currentIndexChanged.connect(self._language_changed)
        self.reload_speakers()

    def _language_changed(self) -> None:
        self.ctx.settings.set("last_language", self.language_code())
        self.reload_speakers()
        self.changed.emit()

    def language_code(self) -> str:
        return str(self.language.currentData())

    def speaker_id(self) -> int | None:
        if self.speaker is None or self.speaker.currentData() is None:
            return None
        return int(self.speaker.currentData())

    def speaker_name(self) -> str:
        return self.speaker.currentText() if self.speaker is not None else ""

    def reload_speakers(self) -> None:
        if self.speaker is None:
            return
        current = self.speaker.currentData()
        self.speaker.blockSignals(True)
        self.speaker.clear()
        for row in self.ctx.db.speakers(self.language_code()):
            self.speaker.addItem(row["name"], row["id"])
        if current is not None:
            index = self.speaker.findData(current)
            if index >= 0:
                self.speaker.setCurrentIndex(index)
        self.speaker.blockSignals(False)
        self.changed.emit()


def error_box(parent: QWidget, title: str, message: str) -> None:
    QMessageBox.critical(parent, title, message)


def info_box(parent: QWidget, title: str, message: str) -> None:
    QMessageBox.information(parent, title, message)


def confirm(parent: QWidget, title: str, message: str) -> bool:
    answer = QMessageBox.question(parent, title, message,
                                  QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                  QMessageBox.StandardButton.No)
    return answer == QMessageBox.StandardButton.Yes


def format_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours} h {minutes:02d} min {secs:02d} s" if hours else f"{minutes} min {secs:02d} s"


def bold_label(text: str) -> QLabel:
    label = QLabel(text)
    font = label.font()
    font.setBold(True)
    label.setFont(font)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label
