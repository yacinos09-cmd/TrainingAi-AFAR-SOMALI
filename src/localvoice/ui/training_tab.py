"""Onglet 3 : Entraînement IA (CUDA / MPS / CPU) — préréglages VRAM, suivi en direct, pause/reprise."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from PySide6.QtCharts import QChart, QChartView, QLineSeries, QValueAxis
from PySide6.QtCore import QMargins, Qt, QTimer
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..paths import CONFIG_DIR, MODELS_DIR
from ..runtime import EngineProcess
from .common import AppContext, LanguageSpeakerBar, LogView, error_box, format_duration

STOP_FLAG = "STOP"


def load_presets() -> dict[str, Any]:
    path = CONFIG_DIR / "presets.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"presets": [{"name": "Défaut", "min_vram_gb": 0, "batch_size": 8, "eval_batch_size": 4,
                             "grad_accum": 1, "lr": 0.0002, "epochs": 300, "precision": "fp16",
                             "num_workers": 0}], "fine_tune_lr_factor": 0.5}


class LossChart(QChartView):
    """Courbes de perte entraînement / validation."""

    def __init__(self) -> None:
        chart = QChart()
        chart.setTitle("Perte (mel) — entraînement / validation")
        chart.setMargins(QMargins(4, 4, 4, 4))
        self.train = QLineSeries()
        self.train.setName("Entraînement")
        self.eval = QLineSeries()
        self.eval.setName("Validation")
        chart.addSeries(self.train)
        chart.addSeries(self.eval)
        self.ax = QValueAxis()
        self.ax.setTitleText("Époque")
        self.ax.setLabelFormat("%d")
        self.ax.setTickType(QValueAxis.TickType.TicksDynamic)
        self.ax.setTickAnchor(0)
        self.ax.setTickInterval(1)
        self.ay = QValueAxis()
        self.ay.setTitleText("Perte")
        chart.addAxis(self.ax, Qt.AlignmentFlag.AlignBottom)
        chart.addAxis(self.ay, Qt.AlignmentFlag.AlignLeft)
        for series in (self.train, self.eval):
            series.attachAxis(self.ax)
            series.attachAxis(self.ay)
        super().__init__(chart)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.values: list[float] = []
        self.max_epoch = 1

    def clear(self) -> None:
        self.train.clear()
        self.eval.clear()
        self.values = []
        self.max_epoch = 1
        self._rescale()

    def add(self, epoch: int, train: float | None, evaluation: float | None) -> None:
        if train is not None:
            self.train.append(epoch, train)
            self.values.append(train)
        if evaluation is not None:
            self.eval.append(epoch, evaluation)
            self.values.append(evaluation)
        self.max_epoch = max(self.max_epoch, epoch)
        self._rescale()

    def _rescale(self) -> None:
        top = max(2, self.max_epoch)
        self.ax.setTickInterval(max(1, round(top / 10)))
        self.ax.setRange(0, top)
        if self.values:
            low, high = min(self.values), max(self.values)
            pad = (high - low) * 0.1 or 1.0
            self.ay.setRange(max(0.0, low - pad), high + pad)
        else:
            self.ay.setRange(0, 1)


class TrainingTab(QWidget):
    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self.presets = load_presets()
        self.engine = EngineProcess(ctx.settings, self)
        self.engine.event.connect(self._on_event)
        self.engine.line.connect(self._on_line)
        self.engine.finished.connect(self._on_finished)
        self.run_dir: Path | None = None
        self.db_run_id: int | None = None
        self.total_epochs = 0
        self.started_at = 0.0
        self.last_status = ""
        self.kill_timer = QTimer(self)
        self.kill_timer.setSingleShot(True)
        self.kill_timer.timeout.connect(self._force_kill)

        root = QHBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter)

        # ------------------------------------------------------------ gauche
        left = QWidget()
        left_layout = QVBoxLayout(left)
        self.bar = LanguageSpeakerBar(ctx)
        self.bar.changed.connect(self.reload_lists)
        left_layout.addWidget(self.bar)

        source_box = QGroupBox("Données et modèle de base")
        source_form = QFormLayout(source_box)
        self.dataset_combo = QComboBox()
        source_form.addRow("Dataset :", self.dataset_combo)
        self.mode_scratch = QRadioButton("Entraîner depuis zéro")
        self.mode_finetune = QRadioButton("Affiner un checkpoint existant (recommandé si peu de données)")
        self.mode_scratch.setChecked(True)
        group = QButtonGroup(self)
        group.addButton(self.mode_scratch)
        group.addButton(self.mode_finetune)
        source_form.addRow(self.mode_scratch)
        source_form.addRow(self.mode_finetune)
        base_line = QHBoxLayout()
        self.base_model = QLineEdit()
        self.base_model.setPlaceholderText("Fichier .pth (ex. un modèle somalien pour démarrer l'afar)")
        browse = QPushButton("…")
        browse.setFixedWidth(32)
        browse.clicked.connect(self._browse_base)
        base_line.addWidget(self.base_model)
        base_line.addWidget(browse)
        source_form.addRow("Modèle de base :", base_line)
        self.resume_combo = QComboBox()
        source_form.addRow("Runs existants :", self.resume_combo)
        left_layout.addWidget(source_box)

        params_box = QGroupBox("Hyperparamètres")
        form = QFormLayout(params_box)
        self.preset_combo = QComboBox()
        for preset in self.presets["presets"]:
            self.preset_combo.addItem(preset["name"], preset)
        self.preset_combo.currentIndexChanged.connect(self.apply_preset)
        form.addRow("Préréglage VRAM :", self.preset_combo)
        self.batch = QSpinBox()
        self.batch.setRange(1, 256)
        self.eval_batch = QSpinBox()
        self.eval_batch.setRange(1, 128)
        self.grad_accum = QSpinBox()
        self.grad_accum.setRange(1, 1)
        self.grad_accum.setToolTip("VITS utilise deux optimiseurs (générateur + discriminateur) : "
                                   "Coqui Trainer n'autorise pas l'accumulation de gradient, valeur fixée à 1.")
        self.lr = QDoubleSpinBox()
        self.lr.setDecimals(6)
        self.lr.setRange(0.000001, 0.01)
        self.lr.setSingleStep(0.00005)
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 100000)
        self.precision = QComboBox()
        self.precision.addItems(["fp16", "bf16", "fp32"])
        self.save_every = QSpinBox()
        self.save_every.setRange(1, 1000)
        self.save_every.setValue(5)
        self.workers = QSpinBox()
        self.workers.setRange(0, 16)
        form.addRow("Batch size :", self.batch)
        form.addRow("Batch validation :", self.eval_batch)
        form.addRow("Accumulation de gradient :", self.grad_accum)
        form.addRow("Taux d'apprentissage :", self.lr)
        form.addRow("Époques :", self.epochs)
        form.addRow("Précision mixte :", self.precision)
        form.addRow("Checkpoint + échantillon toutes les :", self._suffix(self.save_every, "époques"))
        form.addRow("Workers de chargement :", self.workers)
        left_layout.addWidget(params_box)

        controls = QHBoxLayout()
        self.start_button = QPushButton("▶ Démarrer")
        self.start_button.clicked.connect(self.start_training)
        self.pause_button = QPushButton("⏸ Pause")
        self.pause_button.clicked.connect(lambda: self.request_stop("pause"))
        self.resume_button = QPushButton("⏯ Reprendre depuis checkpoint")
        self.resume_button.clicked.connect(self.resume_training)
        self.stop_button = QPushButton("■ Arrêter")
        self.stop_button.clicked.connect(lambda: self.request_stop("stop"))
        for b in (self.start_button, self.pause_button, self.resume_button, self.stop_button):
            controls.addWidget(b)
        left_layout.addLayout(controls)
        left_layout.addStretch(1)
        splitter.addWidget(left)

        # ------------------------------------------------------------ droite
        right = QWidget()
        right_layout = QVBoxLayout(right)
        status_line = QHBoxLayout()
        self.status = QLabel("Prêt.")
        self.progress = QProgressBar()
        self.progress.setFormat("Époque %v / %m")
        status_line.addWidget(self.status, 1)
        status_line.addWidget(self.progress, 1)
        right_layout.addLayout(status_line)
        self.chart = LossChart()
        right_layout.addWidget(self.chart, 3)
        samples_box = QGroupBox("Échantillons générés à chaque checkpoint (double-clic pour écouter)")
        samples_layout = QVBoxLayout(samples_box)
        self.samples = QListWidget()
        self.samples.itemDoubleClicked.connect(lambda item: self.ctx.player.play(item.data(Qt.ItemDataRole.UserRole)))
        samples_layout.addWidget(self.samples)
        right_layout.addWidget(samples_box, 1)
        self.log = LogView()
        right_layout.addWidget(self.log, 2)
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 2)

        ctx.datasets_changed.connect(self.reload_lists)
        ctx.sysinfo_changed.connect(lambda _info: self.select_preset_for_vram())
        self.reload_lists()
        self.select_preset_for_vram()
        self._set_running(False)

    # ------------------------------------------------------------ utilitaires
    @staticmethod
    def _suffix(widget: QWidget, text: str) -> QWidget:
        box = QWidget()
        line = QHBoxLayout(box)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(widget)
        line.addWidget(QLabel(text))
        line.addStretch(1)
        return box

    def _browse_base(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Checkpoint de base", str(MODELS_DIR), "Checkpoint (*.pth)")
        if path:
            self.base_model.setText(path)
            self.mode_finetune.setChecked(True)

    def speaker_models_dir(self) -> Path:
        return MODELS_DIR / self.bar.language_code() / self.bar.speaker_name()

    def reload_lists(self) -> None:
        self.dataset_combo.clear()
        speaker_id = self.bar.speaker_id()
        if speaker_id is not None:
            for row in self.ctx.db.datasets(speaker_id):
                label = f"#{row['id']} — {Path(row['path']).name} ({row['items']} phrases, {format_duration(row['duration'])})"
                self.dataset_combo.addItem(label, (int(row["id"]), row["path"]))
        self.resume_combo.clear()
        if speaker_id is not None and self.speaker_models_dir().is_dir():
            runs = sorted((p for p in self.speaker_models_dir().iterdir() if (p / "config.json").is_file()),
                          key=lambda p: p.stat().st_mtime, reverse=True)
            for run in runs:
                status = ""
                metrics = run / "metrics.json"
                if metrics.is_file():
                    try:
                        data = json.loads(metrics.read_text(encoding="utf-8"))
                        status = f" — {data.get('status', '?')}, époque {data.get('epoch', 0)}/{data.get('total_epochs', '?')}"
                    except (OSError, json.JSONDecodeError):
                        pass
                self.resume_combo.addItem(run.name + status, str(run))

    def select_preset_for_vram(self) -> None:
        vram = self.ctx.best_vram_gb()
        best = 0
        for index in range(self.preset_combo.count()):
            if vram >= float(self.preset_combo.itemData(index)["min_vram_gb"]):
                best = index
        self.preset_combo.setCurrentIndex(best)
        self.apply_preset()

    def apply_preset(self) -> None:
        preset = self.preset_combo.currentData()
        if not preset:
            return
        self.batch.setValue(int(preset["batch_size"]))
        self.eval_batch.setValue(int(preset["eval_batch_size"]))
        self.grad_accum.setValue(1)
        self.lr.setValue(float(preset["lr"]))
        self.epochs.setValue(int(preset["epochs"]))
        self.precision.setCurrentText(str(preset["precision"]))
        self.workers.setValue(int(preset.get("num_workers", 0)))

    def _set_running(self, running: bool) -> None:
        self.start_button.setEnabled(not running)
        self.resume_button.setEnabled(not running)
        self.pause_button.setEnabled(running)
        self.stop_button.setEnabled(running)

    def _common_args(self) -> list[str]:
        return [
            "--epochs", str(self.epochs.value()),
            "--batch-size", str(self.batch.value()),
            "--eval-batch-size", str(self.eval_batch.value()),
            "--grad-accum", str(self.grad_accum.value()),
            "--precision", self.precision.currentText(),
            "--num-workers", str(self.workers.value()),
            "--save-every-epochs", str(self.save_every.value()),
            "--device", str(self.ctx.settings.get("device")),
        ]

    # -------------------------------------------------------------- actions
    def start_training(self) -> None:
        speaker_id = self.bar.speaker_id()
        data = self.dataset_combo.currentData()
        if speaker_id is None or data is None:
            error_box(self, "Entraînement", "Sélectionnez un locuteur et un dataset exporté (onglet Préparation).")
            return
        dataset_id, dataset_path = data
        lr = self.lr.value()
        args = ["--dataset-dir", dataset_path, "--language", self.bar.language_code(),
                "--speaker", self.bar.speaker_name(), "--output-dir", str(self.speaker_models_dir()),
                "--run-name", f"vits_{self.bar.language_code()}_{self.bar.speaker_name()}"]
        base = ""
        if self.mode_finetune.isChecked():
            base = self.base_model.text().strip()
            if not base or not Path(base).is_file():
                error_box(self, "Entraînement", "Choisissez un fichier .pth de base pour l'affinage.")
                return
            args += ["--restore-path", base]
            lr = lr * float(self.presets.get("fine_tune_lr_factor", 0.5))
        args += [*self._common_args(), "--lr", f"{lr:.7f}"]
        params = {"batch_size": self.batch.value(), "lr": lr, "epochs": self.epochs.value(),
                  "precision": self.precision.currentText(), "dataset": dataset_path}
        self.db_run_id = self.ctx.db.add_run(speaker_id, self.bar.language_code(), dataset_id, base,
                                             json.dumps(params))
        self.chart.clear()
        self.samples.clear()
        self._launch(args)

    def resume_training(self) -> None:
        run = self.resume_combo.currentData() or (str(self.run_dir) if self.run_dir else None)
        if not run:
            error_box(self, "Reprise", "Aucun run à reprendre pour ce locuteur.")
            return
        run_dir = Path(run)
        if not any(run_dir.glob("*.pth")):
            error_box(self, "Reprise", "Ce run ne contient encore aucun checkpoint.")
            return
        self.chart.clear()
        self.samples.clear()
        self._load_history(run_dir)
        args = ["--continue-path", str(run_dir), *self._common_args(), "--lr", f"{self.lr.value():.7f}"]
        self._launch(args)

    def _launch(self, args: list[str]) -> None:
        self.started_at = time.time()
        self.last_status = ""
        if self.engine.start("train_tts.py", args):
            self._set_running(True)
            self.status.setText("Démarrage…")

    def request_stop(self, mode: str) -> None:
        if not self.engine.is_running():
            return
        if self.run_dir is None:
            # Pas encore de dossier de run (chargement) : arrêt direct.
            self.engine.kill()
            return
        (self.run_dir / STOP_FLAG).write_text(mode, encoding="utf-8")
        self.status.setText("Sauvegarde du checkpoint en cours…" if mode == "pause" else "Arrêt en cours…")
        self.pause_button.setEnabled(False)
        self.stop_button.setEnabled(mode == "pause")  # « Arrêter » reste possible pour forcer
        # Si le processus ne s'arrête pas proprement (fin d'époque très longue), on force après 10 min.
        self.kill_timer.start(10 * 60 * 1000 if mode == "pause" else 3 * 60 * 1000)

    def _force_kill(self) -> None:
        if self.engine.is_running():
            self.log.append_line("Arrêt forcé du processus d'entraînement.")
            self.engine.kill()

    def _load_history(self, run_dir: Path) -> None:
        metrics = run_dir / "metrics.json"
        if not metrics.is_file():
            return
        try:
            data = json.loads(metrics.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        for entry in data.get("history", []):
            self.chart.add(int(entry["epoch"]), entry.get("train_loss"), entry.get("eval_loss"))
        for sample in data.get("samples", []):
            self._add_sample(sample["path"], int(sample.get("epoch", 0)))

    def _add_sample(self, path: str, epoch: int) -> None:
        item = QListWidgetItem(f"Époque {epoch} — {Path(path).name}")
        item.setData(Qt.ItemDataRole.UserRole, path)
        self.samples.insertItem(0, item)

    # -------------------------------------------------------------- événements
    def _on_line(self, line: str) -> None:
        self.log.append_line(line)

    def _on_event(self, payload: dict[str, Any]) -> None:
        kind = payload.get("event")
        if kind == "device":
            gpu = payload.get("gpu") or ""
            self.log.append_line(f"Calcul sur {str(payload.get('device')).upper()} {gpu} ({payload.get('precision')})")
        elif kind == "dataset":
            self.log.append_line(f"Dataset : {payload.get('train')} phrases d'entraînement, {payload.get('eval')} de validation")
        elif kind == "run_started":
            self.run_dir = Path(payload["run_dir"])
            self.total_epochs = int(payload.get("total_epochs", 0))
            self.progress.setRange(0, max(1, self.total_epochs))
            self.progress.setValue(int(payload.get("start_epoch", 0)))
            if self.db_run_id is not None:
                self.ctx.db.update_run(self.db_run_id, run_dir=str(self.run_dir), status="en cours")
            self.status.setText(f"Entraînement en cours — {self.run_dir.name}")
        elif kind == "epoch_start":
            self.status.setText(f"Époque {payload.get('epoch')} / {payload.get('total_epochs')}")
        elif kind == "step":
            loss = payload.get("loss")
            if loss is not None:
                self.status.setText(f"Époque {payload.get('epoch')} — pas {payload.get('step')} — perte {loss:.4f}")
        elif kind == "epoch_end":
            epoch = int(payload.get("epoch", 0))
            self.progress.setValue(epoch)
            self.chart.add(epoch, payload.get("train_loss"), payload.get("eval_loss"))
            elapsed = time.time() - self.started_at
            self.log.append_line(
                f"Époque {epoch} terminée en {payload.get('seconds')} s — train {payload.get('train_loss')} / "
                f"validation {payload.get('eval_loss')} — écoulé {format_duration(elapsed)}")
        elif kind == "checkpoint":
            self.log.append_line(f"Checkpoint sauvegardé : {Path(payload.get('path', '')).name}")
        elif kind == "sample":
            self._add_sample(payload["path"], int(payload.get("epoch", 0)))
        elif kind == "stopping":
            self.status.setText(str(payload.get("message")))
        elif kind == "stopped":
            self.last_status = str(payload.get("status"))
        elif kind == "finished":
            self.last_status = "terminé"
        elif kind == "oom":
            self.last_status = "oom"
            self._handle_oom(payload)
        elif kind == "error":
            self.last_status = "erreur"
            self.status.setText("Erreur — voir le journal.")
            if payload.get("traceback"):
                self.log.append_line(payload["traceback"])

    def _handle_oom(self, payload: dict[str, Any]) -> None:
        suggestion = int(payload.get("suggested_batch_size", max(1, self.batch.value() // 2)))
        answer = QMessageBox.question(
            self, "Mémoire GPU insuffisante",
            f"CUDA Out of Memory avec un batch de {payload.get('batch_size')}.\n\n"
            f"Réduire le batch à {suggestion} et relancer ?\n"
            "(Fermez aussi les autres logiciels utilisant le GPU : navigateur, montage vidéo, jeux…)",
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.batch.setValue(suggestion)
            self.eval_batch.setValue(max(1, min(self.eval_batch.value(), suggestion)))
            QTimer.singleShot(1500, self._restart_after_oom)

    def _restart_after_oom(self) -> None:
        if self.run_dir is not None and any(self.run_dir.glob("*.pth")):
            index = self.resume_combo.findData(str(self.run_dir))
            if index < 0:
                self.resume_combo.addItem(self.run_dir.name, str(self.run_dir))
                index = self.resume_combo.count() - 1
            self.resume_combo.setCurrentIndex(index)
            self.resume_training()
        else:
            self.start_training()

    def _on_finished(self, code: int) -> None:
        self.kill_timer.stop()
        self._set_running(False)
        status = self.last_status or ("terminé" if code == 0 else f"interrompu (code {code})")
        labels = {"paused": "En pause — checkpoint sauvegardé. Cliquez « Reprendre » pour continuer.",
                  "stopped": "Arrêté — checkpoint sauvegardé.", "terminé": "Entraînement terminé ✔",
                  "oom": "Arrêté : mémoire GPU insuffisante."}
        self.status.setText(labels.get(status, f"Fin : {status}"))
        if self.db_run_id is not None:
            self.ctx.db.update_run(self.db_run_id, status=status, ended_at=time.time())
        self.reload_lists()
        if self.run_dir is not None:
            index = self.resume_combo.findData(str(self.run_dir))
            if index >= 0:
                self.resume_combo.setCurrentIndex(index)
        self.ctx.models_changed.emit()
