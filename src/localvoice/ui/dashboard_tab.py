"""Onglet 1 : Tableau de bord — détection GPU / FFmpeg, environnement IA, profils de locuteurs."""

from __future__ import annotations

import sqlite3
from typing import Any

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..paths import BASE_DIR
from ..runtime import EngineProcess, ffmpeg_hint
from .common import LANGUAGES, AppContext, LogView, bold_label, confirm, error_box, format_duration


class DashboardTab(QWidget):
    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self.engine = EngineProcess(ctx.settings, self)
        self.engine.event.connect(self._on_event)
        self.engine.line.connect(lambda line: self.log.append_line(line))
        self.engine.finished.connect(self._on_finished)

        root = QVBoxLayout(self)
        top = QHBoxLayout()
        root.addLayout(top, 1)

        # --- Matériel -------------------------------------------------------
        hw_box = QGroupBox("Matériel et logiciels détectés")
        grid = QGridLayout(hw_box)
        self.labels: dict[str, QLabel] = {}
        rows = [
            ("gpu", "GPU"), ("vram", "Mémoire vidéo (totale / libre)"), ("cuda", "CUDA / cuDNN"),
            ("torch", "PyTorch"), ("device", "Périphérique conseillé"), ("ffmpeg", "FFmpeg"),
            ("packages", "Modules IA"), ("python", "Python (moteur)"),
        ]
        for r, (key, title) in enumerate(rows):
            grid.addWidget(QLabel(title + " :"), r, 0, Qt.AlignmentFlag.AlignTop)
            value = bold_label("—")
            value.setWordWrap(True)
            grid.addWidget(value, r, 1)
            self.labels[key] = value
        self.scan_button = QPushButton("Analyser le système")
        self.scan_button.clicked.connect(self.scan)
        grid.addWidget(self.scan_button, len(rows), 0, 1, 2)
        grid.setColumnStretch(1, 1)
        top.addWidget(hw_box, 3)

        # --- Environnement --------------------------------------------------
        env_box = QGroupBox("Environnement IA externe")
        form = QFormLayout(env_box)
        self.python_edit = QLineEdit(str(ctx.settings.get("runtime_python") or ""))
        self.python_edit.setPlaceholderText(str(ctx.settings.runtime_python()))
        browse_python = QPushButton("…")
        browse_python.setFixedWidth(32)
        browse_python.clicked.connect(self._browse_python)
        line = QHBoxLayout()
        line.addWidget(self.python_edit)
        line.addWidget(browse_python)
        form.addRow("Interpréteur Python :", line)

        self.ffmpeg_edit = QLineEdit(str(ctx.settings.get("ffmpeg_path") or ""))
        self.ffmpeg_edit.setPlaceholderText("auto (tools/ffmpeg puis PATH)")
        browse_ffmpeg = QPushButton("…")
        browse_ffmpeg.setFixedWidth(32)
        browse_ffmpeg.clicked.connect(self._browse_ffmpeg)
        line2 = QHBoxLayout()
        line2.addWidget(self.ffmpeg_edit)
        line2.addWidget(browse_ffmpeg)
        form.addRow("FFmpeg :", line2)

        self.device_combo = QComboBox()
        for code, label in (("auto", "Automatique"), ("cuda", "NVIDIA CUDA"), ("mps", "Apple MPS"), ("cpu", "CPU")):
            self.device_combo.addItem(label, code)
        self.device_combo.setCurrentIndex(max(0, self.device_combo.findData(ctx.settings.get("device"))))
        form.addRow("Périphérique :", self.device_combo)

        self.rate_combo = QComboBox()
        for rate in (22050, 24000):
            self.rate_combo.addItem(f"{rate} Hz", rate)
        self.rate_combo.setCurrentIndex(max(0, self.rate_combo.findData(int(ctx.settings.get("sample_rate")))))
        form.addRow("Fréquence des datasets :", self.rate_combo)

        save = QPushButton("Enregistrer les réglages")
        save.clicked.connect(self._save_settings)
        open_dir = QPushButton("Ouvrir le dossier de l'application")
        open_dir.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(BASE_DIR))))
        form.addRow(save)
        form.addRow(open_dir)
        top.addWidget(env_box, 2)

        # --- Locuteurs ------------------------------------------------------
        spk_box = QGroupBox("Profils par langue et par locuteur (Speaker ID)")
        spk_layout = QVBoxLayout(spk_box)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["ID", "Langue", "Locuteur", "Genre", "Segments", "Validés", "Durée validée"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        spk_layout.addWidget(self.table)
        add_line = QHBoxLayout()
        self.new_lang = QComboBox()
        for code, label in LANGUAGES:
            self.new_lang.addItem(label, code)
        self.new_name = QLineEdit()
        self.new_name.setPlaceholderText("Nom du locuteur (ex. amina, cali…)")
        self.new_gender = QComboBox()
        self.new_gender.addItems(["", "femme", "homme"])
        add_button = QPushButton("Ajouter")
        add_button.clicked.connect(self._add_speaker)
        delete_button = QPushButton("Supprimer la sélection")
        delete_button.clicked.connect(self._delete_speaker)
        for widget in (self.new_lang, self.new_name, self.new_gender, add_button, delete_button):
            add_line.addWidget(widget)
        spk_layout.addLayout(add_line)
        root.addWidget(spk_box, 2)

        self.log = LogView()
        self.log.setMaximumHeight(140)
        root.addWidget(self.log)

        ctx.speakers_changed.connect(self.reload_speakers)
        ctx.datasets_changed.connect(self.reload_speakers)
        self.reload_speakers()

    # ------------------------------------------------------------- système
    def scan(self) -> None:
        self._save_settings(silent=True)
        self.scan_button.setEnabled(False)
        self.labels["gpu"].setText("Analyse en cours…")
        self.engine.start("sysinfo.py", [])

    def _on_finished(self, code: int) -> None:
        self.scan_button.setEnabled(True)
        if code != 0 and not self.ctx.sysinfo:
            self.labels["gpu"].setText("Environnement IA non disponible (voir le journal).")

    def _on_event(self, payload: dict[str, Any]) -> None:
        if payload.get("event") != "sysinfo":
            return
        info: dict[str, Any] = payload.get("info", {})
        self.ctx.set_sysinfo(info)
        gpus = info.get("gpus") or []
        if gpus:
            self.labels["gpu"].setText("\n".join(f"#{g['index']} {g['name']}" for g in gpus))
            vram = [f"{g['total_vram_gb']} Go / {g['free_vram_gb']} Go" for g in gpus if g.get("total_vram_gb")]
            self.labels["vram"].setText("\n".join(vram) or "mémoire unifiée (Apple)")
        else:
            self.labels["gpu"].setText("Aucun GPU compatible détecté — l'entraînement sera très lent (CPU).")
            self.labels["vram"].setText("—")
        cuda = info.get("cuda_version") or "non disponible"
        cudnn = info.get("cudnn_version") or "—"
        self.labels["cuda"].setText(f"CUDA {cuda} / cuDNN {cudnn}" if info.get("cuda_available") else
                                    f"non disponible (CUDA du build : {cuda})")
        self.labels["torch"].setText(str(info.get("torch") or info.get("torch_error") or "absent"))
        self.labels["device"].setText(str(info.get("recommended_device", "cpu")).upper())
        ffmpeg = info.get("ffmpeg_version")
        self.labels["ffmpeg"].setText(f"{ffmpeg}\n{info.get('ffmpeg_path')}" if ffmpeg else
                                      f"INTROUVABLE — {ffmpeg_hint()}")
        packages = info.get("packages") or {}
        self.labels["packages"].setText(", ".join(f"{k} {v or '✘'}" for k, v in packages.items()))
        self.labels["python"].setText(f"{info.get('python')} — {info.get('platform')}")

    # ------------------------------------------------------------ réglages
    def _browse_python(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Interpréteur Python du moteur IA", str(BASE_DIR))
        if path:
            self.python_edit.setText(path)

    def _browse_ffmpeg(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Exécutable FFmpeg", str(BASE_DIR))
        if path:
            self.ffmpeg_edit.setText(path)

    def _save_settings(self, silent: bool = False) -> None:
        settings = self.ctx.settings
        settings.data["runtime_python"] = self.python_edit.text().strip()
        settings.data["ffmpeg_path"] = self.ffmpeg_edit.text().strip()
        settings.data["device"] = self.device_combo.currentData()
        settings.data["sample_rate"] = int(self.rate_combo.currentData())
        settings.save()
        if not silent:
            self.log.append_line("Réglages enregistrés.")

    # ----------------------------------------------------------- locuteurs
    def reload_speakers(self) -> None:
        rows = self.ctx.db.speakers()
        self.table.setRowCount(len(rows))
        labels = dict(LANGUAGES)
        for r, row in enumerate(rows):
            stats = self.ctx.db.speaker_stats(int(row["id"]))
            values = [str(row["id"]), labels.get(row["language"], row["language"]), row["name"], row["gender"],
                      str(int(stats["total"])), str(int(stats["valid"])), format_duration(stats["valid_seconds"])]
            for c, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, int(row["id"]))
                self.table.setItem(r, c, item)

    def _add_speaker(self) -> None:
        name = self.new_name.text().strip()
        if not name:
            error_box(self, "Locuteur", "Saisissez un nom de locuteur.")
            return
        try:
            self.ctx.db.add_speaker(self.new_lang.currentData(), name, self.new_gender.currentText())
        except sqlite3.IntegrityError:
            error_box(self, "Locuteur", "Ce locuteur existe déjà pour cette langue.")
            return
        self.new_name.clear()
        self.ctx.speakers_changed.emit()

    def _delete_speaker(self) -> None:
        items = self.table.selectedItems()
        if not items:
            return
        speaker_id = int(items[0].data(Qt.ItemDataRole.UserRole))
        if confirm(self, "Supprimer", "Supprimer ce locuteur et tous ses segments de la base ?\n"
                                      "(les fichiers audio restent sur le disque)"):
            self.ctx.db.delete_speaker(speaker_id)
            self.ctx.speakers_changed.emit()
