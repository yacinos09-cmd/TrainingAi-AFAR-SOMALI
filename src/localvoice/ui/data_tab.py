"""Onglet 2 : Préparation des données (textes, audio, studio d'alignement, export du dataset)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..database import STATUS_PENDING, STATUS_REJECTED, STATUS_VALID, STATUSES
from ..dataset_export import export_dataset
from ..paths import CONFIG_DIR, WORK_DIR, engine_importable
from ..runtime import EngineProcess
from ..text_import import SUPPORTED_TEXT_EXTENSIONS, extract_text
from .common import AppContext, LanguageSpeakerBar, LogView, confirm, error_box, format_duration, info_box
from .recorder import MicRecorder

engine_importable()
from textproc import (  # noqa: E402
    estimate_duration,
    load_language_config,
    normalize_text,
    split_sentences,
    unknown_characters,
)

AUDIO_FILTER = "Audio (*.wav *.mp3 *.m4a *.flac *.ogg *.aac *.wma *.opus *.mp4)"
STATUS_COLORS = {STATUS_VALID: Qt.GlobalColor.darkGreen, STATUS_REJECTED: Qt.GlobalColor.darkRed,
                 STATUS_PENDING: Qt.GlobalColor.darkGray}


# ===========================================================================
# Sous-onglet : Textes
# ===========================================================================

class TextsPage(QWidget):
    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        layout = QVBoxLayout(self)
        self.bar = LanguageSpeakerBar(ctx, with_speaker=False)
        self.bar.changed.connect(self.reload)
        layout.addWidget(self.bar)

        options = QHBoxLayout()
        self.min_s = QDoubleSpinBox()
        self.min_s.setRange(0.5, 20)
        self.min_s.setValue(3.0)
        self.min_s.setSuffix(" s")
        self.max_s = QDoubleSpinBox()
        self.max_s.setRange(2, 30)
        self.max_s.setValue(15.0)
        self.max_s.setSuffix(" s")
        import_button = QPushButton("Importer des textes (.txt .csv .jsonl .docx .pdf)…")
        import_button.clicked.connect(self.import_files)
        for widget in (QLabel("Durée estimée min :"), self.min_s, QLabel("max :"), self.max_s, import_button):
            options.addWidget(widget)
        options.addStretch(1)
        layout.addLayout(options)

        splitter = QSplitter(Qt.Orientation.Vertical)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["ID", "Phrase", "Forme normalisée (lue par le modèle)", "≈ durée", "Utilisée"])
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        splitter.addWidget(self.table)

        test_box = QGroupBox("Tester la normalisation orthographique")
        test_layout = QVBoxLayout(test_box)
        self.test_input = QPlainTextEdit()
        self.test_input.setPlaceholderText("Collez un texte : nombres, sigles, ponctuation… (ex. « 25 qof ayaa yimid 2026 »)")
        self.test_output = QPlainTextEdit()
        self.test_output.setReadOnly(True)
        run_test = QPushButton("Normaliser")
        run_test.clicked.connect(self.test_normalization)
        test_layout.addWidget(self.test_input)
        test_layout.addWidget(run_test)
        test_layout.addWidget(self.test_output)
        splitter.addWidget(test_box)
        layout.addWidget(splitter, 1)

        bottom = QHBoxLayout()
        self.count_label = QLabel()
        delete = QPushButton("Supprimer les phrases sélectionnées")
        delete.clicked.connect(self.delete_selected)
        bottom.addWidget(self.count_label, 1)
        bottom.addWidget(delete)
        layout.addLayout(bottom)
        self.reload()

    def lang_cfg(self) -> dict[str, Any]:
        return load_language_config(self.bar.language_code(), CONFIG_DIR)

    def import_files(self) -> None:
        patterns = " ".join(f"*{ext}" for ext in SUPPORTED_TEXT_EXTENSIONS)
        files, _ = QFileDialog.getOpenFileNames(self, "Importer des textes", "", f"Textes ({patterns})")
        if not files:
            return
        language = self.bar.language_code()
        cfg = self.lang_cfg()
        phonetic = self.ctx.db.phonetic_map(language)
        total = 0
        errors: list[str] = []
        for file in files:
            try:
                text = extract_text(file)
                sentences = split_sentences(text, cfg, self.min_s.value(), self.max_s.value())
                pairs = [(s, normalize_text(s, cfg, phonetic)) for s in sentences]
                pairs = [p for p in pairs if p[1]]
                self.ctx.db.add_text_source(language, file, pairs)
                total += len(pairs)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{Path(file).name} : {exc}")
        self.reload()
        message = f"{total} phrase(s) importée(s)."
        if errors:
            message += "\n\nErreurs :\n" + "\n".join(errors)
        info_box(self, "Import de textes", message)

    def reload(self) -> None:
        rows = self.ctx.db.sentences(self.bar.language_code())
        cfg = self.lang_cfg()
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            values = [str(row["id"]), row["text"], row["normalized"],
                      f"{estimate_duration(row['normalized'] or row['text'], cfg):.1f} s", "oui" if row["used"] else ""]
            for c, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, int(row["id"]))
                self.table.setItem(r, c, item)
        unused = sum(1 for row in rows if not row["used"])
        self.count_label.setText(f"{len(rows)} phrase(s), dont {unused} non utilisée(s) pour l'alignement.")

    def delete_selected(self) -> None:
        ids = {int(i.data(Qt.ItemDataRole.UserRole)) for i in self.table.selectedItems()}
        if ids and confirm(self, "Supprimer", f"Supprimer {len(ids)} phrase(s) ?"):
            self.ctx.db.delete_sentences(ids)
            self.reload()

    def test_normalization(self) -> None:
        cfg = self.lang_cfg()
        text = self.test_input.toPlainText()
        normalized = normalize_text(text, cfg, self.ctx.db.phonetic_map(self.bar.language_code()))
        unknown = unknown_characters(normalized, cfg)
        sentences = split_sentences(text, cfg, self.min_s.value(), self.max_s.value())
        report = [normalized, "", f"Découpage en {len(sentences)} phrase(s) :"]
        report += [f"  • ({estimate_duration(s, cfg):.1f} s) {s}" for s in sentences]
        if unknown:
            report.append(f"\nCaractères hors alphabet : {' '.join(sorted(unknown))}")
        self.test_output.setPlainText("\n".join(report))


# ===========================================================================
# Sous-onglet : Audio
# ===========================================================================

class AudioPage(QWidget):
    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self.engine = EngineProcess(ctx.settings, self)
        self.engine.event.connect(self._on_event)
        self.engine.line.connect(lambda line: self.log.append_line(line))
        self.engine.finished.connect(self._on_finished)
        self.pending_manifest: str | None = None
        self.pending_speaker: int | None = None
        self.pending_language = ""

        layout = QVBoxLayout(self)
        self.bar = LanguageSpeakerBar(ctx)
        layout.addWidget(self.bar)

        files_box = QGroupBox("Fichiers à traiter")
        files_layout = QVBoxLayout(files_box)
        self.files = QListWidget()
        self.files.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        files_layout.addWidget(self.files)
        buttons = QHBoxLayout()
        add = QPushButton("Ajouter des fichiers audio…")
        add.clicked.connect(self.add_files)
        add_dir = QPushButton("Ajouter un dossier…")
        add_dir.clicked.connect(self.add_folder)
        remove = QPushButton("Retirer la sélection")
        remove.clicked.connect(lambda: [self.files.takeItem(self.files.row(i)) for i in self.files.selectedItems()])
        clear = QPushButton("Vider")
        clear.clicked.connect(self.files.clear)
        for b in (add, add_dir, remove, clear):
            buttons.addWidget(b)
        files_layout.addLayout(buttons)
        self.recorder = MicRecorder(WORK_DIR / "recordings")
        self.recorder.recorded.connect(self._on_recorded)
        files_layout.addWidget(self.recorder)
        layout.addWidget(files_box, 2)

        params = QGroupBox("Conversion FFmpeg et découpage Silero VAD")
        form = QFormLayout(params)
        settings = ctx.settings
        self.normalize = QCheckBox("Normaliser le volume (EBU R128, −20 LUFS) + filtre passe-haut 60 Hz")
        self.normalize.setChecked(bool(settings.get("normalize_audio")))
        self.use_vad = QCheckBox("Découper automatiquement sur les silences (Silero VAD)")
        self.use_vad.setChecked(True)
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0.1, 0.95)
        self.threshold.setSingleStep(0.05)
        self.threshold.setValue(float(settings.get("vad_threshold")))
        self.min_silence = QSpinBox()
        self.min_silence.setRange(50, 3000)
        self.min_silence.setSuffix(" ms")
        self.min_silence.setValue(int(settings.get("vad_min_silence_ms")))
        self.pad = QSpinBox()
        self.pad.setRange(0, 1000)
        self.pad.setSuffix(" ms")
        self.pad.setValue(int(settings.get("vad_pad_ms")))
        self.min_s = QDoubleSpinBox()
        self.min_s.setRange(0.5, 20)
        self.min_s.setSuffix(" s")
        self.min_s.setValue(float(settings.get("segment_min_seconds")))
        self.max_s = QDoubleSpinBox()
        self.max_s.setRange(2, 30)
        self.max_s.setSuffix(" s")
        self.max_s.setValue(float(settings.get("segment_max_seconds")))
        form.addRow(self.normalize)
        form.addRow(self.use_vad)
        form.addRow("Seuil de détection de la voix :", self.threshold)
        form.addRow("Silence minimum pour couper :", self.min_silence)
        form.addRow("Marge autour de la parole :", self.pad)
        form.addRow("Durée des segments (min / max) :", self._pair(self.min_s, self.max_s))
        layout.addWidget(params)

        run_line = QHBoxLayout()
        self.run_button = QPushButton("Convertir et découper")
        self.run_button.clicked.connect(self.run)
        self.progress = QProgressBar()
        run_line.addWidget(self.run_button)
        run_line.addWidget(self.progress, 1)
        layout.addLayout(run_line)
        self.log = LogView()
        layout.addWidget(self.log, 1)

    @staticmethod
    def _pair(a: QWidget, b: QWidget) -> QWidget:
        widget = QWidget()
        line = QHBoxLayout(widget)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(a)
        line.addWidget(QLabel("à"))
        line.addWidget(b)
        line.addStretch(1)
        return widget

    def add_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Fichiers audio", "", AUDIO_FILTER)
        for file in files:
            self.files.addItem(file)

    def add_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Dossier audio")
        if not folder:
            return
        extensions = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma", ".opus", ".mp4"}
        for path in sorted(Path(folder).rglob("*")):
            if path.suffix.lower() in extensions:
                self.files.addItem(str(path))

    def _on_recorded(self, path: str) -> None:
        self.files.addItem(path)
        self.log.append_line(f"Prise enregistrée : {path}")

    def run(self) -> None:
        speaker_id = self.bar.speaker_id()
        if speaker_id is None:
            error_box(self, "Audio", "Créez puis sélectionnez un locuteur (onglet Tableau de bord).")
            return
        inputs = [self.files.item(i).text() for i in range(self.files.count())]
        if not inputs:
            error_box(self, "Audio", "Ajoutez au moins un fichier audio ou enregistrez une prise.")
            return
        settings = self.ctx.settings
        for key, value in (("vad_threshold", self.threshold.value()), ("vad_min_silence_ms", self.min_silence.value()),
                           ("vad_pad_ms", self.pad.value()), ("segment_min_seconds", self.min_s.value()),
                           ("segment_max_seconds", self.max_s.value()), ("normalize_audio", self.normalize.isChecked())):
            settings.data[key] = value
        settings.save()
        language = self.bar.language_code()
        out_dir = WORK_DIR / language / f"speaker_{speaker_id}"
        manifest = out_dir / f"manifest_{time.strftime('%Y%m%d_%H%M%S')}.json"
        args = ["--inputs", *inputs, "--out-dir", str(out_dir), "--manifest", str(manifest),
                "--sample-rate", str(settings.get("sample_rate")), "--threshold", f"{self.threshold.value():.2f}",
                "--min-silence-ms", str(self.min_silence.value()), "--pad-ms", str(self.pad.value()),
                "--min-seconds", f"{self.min_s.value():.2f}", "--max-seconds", f"{self.max_s.value():.2f}"]
        if not self.normalize.isChecked():
            args.append("--no-normalize")
        if not self.use_vad.isChecked():
            args.append("--no-vad")
        self.pending_manifest = None
        self.pending_speaker = speaker_id
        self.pending_language = language
        if self.engine.start("audio_processor.py", args):
            self.run_button.setEnabled(False)
            self.progress.setRange(0, len(inputs))
            self.progress.setValue(0)

    def _on_event(self, payload: dict[str, Any]) -> None:
        kind = payload.get("event")
        if kind == "progress":
            self.progress.setMaximum(int(payload.get("total", 1)))
            self.progress.setValue(int(payload.get("current", 0)))
        elif kind == "audio_done":
            self.pending_manifest = payload.get("manifest")

    def _on_finished(self, code: int) -> None:
        self.run_button.setEnabled(True)
        if not self.pending_manifest or self.pending_speaker is None:
            if code != 0:
                self.log.append_line(f"Traitement interrompu (code {code}).")
            return
        manifest = json.loads(Path(self.pending_manifest).read_text(encoding="utf-8"))
        added = 0
        for entry in manifest.get("files", []):
            source_id = self.ctx.db.add_audio_source(self.pending_speaker, entry["source"], entry["converted"],
                                                     entry["duration"], entry["sample_rate"])
            added += self.ctx.db.add_segments(source_id, self.pending_speaker, self.pending_language,
                                              entry["segments"])
        self.log.append_line(f"{added} segment(s) ajouté(s) au studio d'alignement.")
        if manifest.get("errors"):
            self.log.append_line(f"{len(manifest['errors'])} fichier(s) en erreur (voir ci-dessus).")
        self.files.clear()
        self.pending_manifest = None
        self.ctx.speakers_changed.emit()


# ===========================================================================
# Sous-onglet : Studio d'alignement Texte ↔ Audio
# ===========================================================================

class AlignmentPage(QWidget):
    COL_ID, COL_DURATION, COL_STATUS, COL_TEXT = range(4)

    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self._loading = False
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        self.bar = LanguageSpeakerBar(ctx)
        self.bar.changed.connect(self.reload)
        self.filter = QComboBox()
        self.filter.addItem("Tous les statuts", None)
        for status in STATUSES:
            self.filter.addItem(status, status)
        self.filter.currentIndexChanged.connect(self.reload)
        top.addWidget(self.bar, 1)
        top.addWidget(QLabel("Filtre :"))
        top.addWidget(self.filter)
        layout.addLayout(top)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["ID", "Durée", "Statut", "Transcription exacte (double-clic pour éditer)"])
        self.table.horizontalHeader().setSectionResizeMode(self.COL_TEXT, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked |
                                   QAbstractItemView.EditTrigger.EditKeyPressed |
                                   QAbstractItemView.EditTrigger.AnyKeyPressed)
        self.table.itemChanged.connect(self._on_item_changed)
        self.table.cellDoubleClicked.connect(self._on_double_click)
        layout.addWidget(self.table, 1)

        buttons = QHBoxLayout()
        actions = [
            ("▶ Écouter (F5)", self.play_selected),
            ("✔ Valider (Ctrl+Entrée)", lambda: self.set_status(STATUS_VALID, advance=True)),
            ("✘ Rejeter (Ctrl+R)", lambda: self.set_status(STATUS_REJECTED, advance=True)),
            ("Remettre en attente", lambda: self.set_status(STATUS_PENDING)),
            ("Attribuer les phrases importées", self.assign_sentences),
            ("Supprimer", self.delete_selected),
        ]
        for label, slot in actions:
            button = QPushButton(label)
            button.clicked.connect(slot)
            buttons.addWidget(button)
        layout.addLayout(buttons)
        self.stats = QLabel()
        layout.addWidget(self.stats)

        QShortcut(QKeySequence("F5"), self, activated=self.play_selected)
        QShortcut(QKeySequence("Ctrl+Return"), self, activated=lambda: self.set_status(STATUS_VALID, advance=True))
        QShortcut(QKeySequence("Ctrl+R"), self, activated=lambda: self.set_status(STATUS_REJECTED, advance=True))
        ctx.speakers_changed.connect(self.reload)
        self.reload()

    def reload(self) -> None:
        speaker_id = self.bar.speaker_id()
        self._loading = True
        self.table.setRowCount(0)
        if speaker_id is None:
            self.stats.setText("Sélectionnez un locuteur.")
            self._loading = False
            return
        rows = self.ctx.db.segments(speaker_id, self.filter.currentData())
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            self._fill_row(r, row)
        self._loading = False
        stats = self.ctx.db.speaker_stats(speaker_id)
        self.stats.setText(
            f"{int(stats['total'])} segment(s) — {int(stats['valid'])} validé(s) "
            f"({format_duration(stats['valid_seconds'])}) — {int(stats['rejected'])} rejeté(s). "
            "Conseil : visez au moins 1 h d'audio validé pour une voix correcte, 3 h+ pour une voix de production."
        )

    def _fill_row(self, r: int, row: Any) -> None:
        id_item = QTableWidgetItem(str(row["id"]))
        id_item.setData(Qt.ItemDataRole.UserRole, int(row["id"]))
        id_item.setData(Qt.ItemDataRole.UserRole + 1, row["wav_path"])
        id_item.setFlags(id_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        duration = QTableWidgetItem(f"{row['duration']:.2f} s")
        duration.setFlags(duration.flags() & ~Qt.ItemFlag.ItemIsEditable)
        status = QTableWidgetItem(row["status"])
        status.setFlags(status.flags() & ~Qt.ItemFlag.ItemIsEditable)
        status.setForeground(STATUS_COLORS.get(row["status"], Qt.GlobalColor.black))
        text = QTableWidgetItem(row["transcript"])
        for c, item in enumerate((id_item, duration, status, text)):
            self.table.setItem(r, c, item)

    def _segment_id(self, row: int) -> int | None:
        item = self.table.item(row, self.COL_ID)
        return int(item.data(Qt.ItemDataRole.UserRole)) if item else None

    def _selected_rows(self) -> list[int]:
        return sorted({index.row() for index in self.table.selectionModel().selectedRows()})

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._loading or item.column() != self.COL_TEXT:
            return
        segment_id = self._segment_id(item.row())
        if segment_id is not None:
            self.ctx.db.update_segment(segment_id, transcript=" ".join(item.text().split()))

    def _on_double_click(self, row: int, column: int) -> None:
        if column != self.COL_TEXT:
            self.play_row(row)

    def play_row(self, row: int) -> None:
        item = self.table.item(row, self.COL_ID)
        if item and not self.ctx.player.play(item.data(Qt.ItemDataRole.UserRole + 1)):
            error_box(self, "Lecture", "Fichier audio introuvable.")

    def play_selected(self) -> None:
        rows = self._selected_rows()
        if rows:
            self.play_row(rows[0])

    def set_status(self, status: str, advance: bool = False) -> None:
        rows = self._selected_rows()
        if not rows:
            return
        for row in rows:
            segment_id = self._segment_id(row)
            text_item = self.table.item(row, self.COL_TEXT)
            if status == STATUS_VALID and text_item is not None and not text_item.text().strip():
                error_box(self, "Validation", f"Le segment #{segment_id} n'a pas de transcription.")
                return
            if segment_id is not None:
                self.ctx.db.update_segment(segment_id, status=status)
                status_item = self.table.item(row, self.COL_STATUS)
                if status_item:
                    status_item.setText(status)
                    status_item.setForeground(STATUS_COLORS[status])
        if advance and len(rows) == 1 and rows[0] + 1 < self.table.rowCount():
            self.table.selectRow(rows[0] + 1)
            self.play_row(rows[0] + 1)
        self.ctx.speakers_changed.emit()

    def assign_sentences(self) -> None:
        empty = []
        for row in range(self.table.rowCount()):
            text_item = self.table.item(row, self.COL_TEXT)
            if text_item is not None and not text_item.text().strip():
                segment_id = self._segment_id(row)
                if segment_id is not None:
                    empty.append(segment_id)
        if not empty:
            info_box(self, "Attribution", "Tous les segments affichés ont déjà une transcription.")
            return
        assigned = self.ctx.db.assign_sentences(empty, self.bar.language_code())
        self.reload()
        info_box(self, "Attribution",
                 f"{assigned} phrase(s) attribuée(s) dans l'ordre d'import. Écoutez chaque segment et corrigez le "
                 "texte pour qu'il corresponde exactement à l'audio avant de valider.")

    def delete_selected(self) -> None:
        ids = [sid for sid in (self._segment_id(r) for r in self._selected_rows()) if sid is not None]
        if ids and confirm(self, "Supprimer", f"Supprimer {len(ids)} segment(s) de la base et du disque ?"):
            for path in self.ctx.db.delete_segments(ids):
                Path(path).unlink(missing_ok=True)
            self.reload()
            self.ctx.speakers_changed.emit()


# ===========================================================================
# Sous-onglet : Export du dataset
# ===========================================================================

class ExportPage(QWidget):
    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        layout = QVBoxLayout(self)
        self.bar = LanguageSpeakerBar(ctx)
        self.bar.changed.connect(self.reload)
        layout.addWidget(self.bar)
        form = QFormLayout()
        self.test_sentence = QLineEdit()
        self.test_sentence.setPlaceholderText("Phrase test lue à chaque checkpoint (dans la langue du locuteur)")
        form.addRow("Phrase test :", self.test_sentence)
        layout.addLayout(form)
        export = QPushButton("Exporter les segments validés → metadata.csv + wavs/")
        export.clicked.connect(self.export)
        layout.addWidget(export)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["ID", "Dossier", "Phrases", "Durée", "Fréquence"])
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(self.table, 1)
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setMaximumHeight(160)
        layout.addWidget(self.report)
        ctx.datasets_changed.connect(self.reload)
        self.reload()

    def reload(self) -> None:
        speaker_id = self.bar.speaker_id()
        rows = self.ctx.db.datasets(speaker_id) if speaker_id is not None else []
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, value in enumerate([str(row["id"]), row["path"], str(row["items"]),
                                       format_duration(row["duration"]), f"{row['sample_rate']} Hz"]):
                self.table.setItem(r, c, QTableWidgetItem(value))

    def export(self) -> None:
        speaker_id = self.bar.speaker_id()
        if speaker_id is None:
            error_box(self, "Export", "Sélectionnez un locuteur.")
            return
        try:
            report = export_dataset(self.ctx.db, speaker_id, self.test_sentence.text().strip())
        except (ValueError, OSError) as exc:
            error_box(self, "Export", str(exc))
            return
        lines = [f"Dataset créé : {report.path}", f"{report.items} phrase(s), {format_duration(report.duration)}, "
                 f"{report.sample_rate} Hz"]
        if report.unknown_chars:
            lines.append(f"Caractères hors alphabet conservés : {' '.join(sorted(report.unknown_chars))}")
        if report.skipped:
            lines.append("Ignorés :\n  " + "\n  ".join(report.skipped))
        if report.duration < 1800:
            lines.append("⚠ Moins de 30 min d'audio : le modèle risque d'être peu intelligible. "
                         "Préférez l'affinage d'un modèle existant.")
        self.report.setPlainText("\n".join(lines))
        self.ctx.datasets_changed.emit()


# ===========================================================================

class DataTab(QWidget):
    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        tabs = QTabWidget()
        tabs.addTab(TextsPage(ctx), "1. Textes")
        tabs.addTab(AudioPage(ctx), "2. Audio (import, micro, VAD)")
        tabs.addTab(AlignmentPage(ctx), "3. Studio d'alignement")
        tabs.addTab(ExportPage(ctx), "4. Export du dataset")
        layout.addWidget(tabs)
