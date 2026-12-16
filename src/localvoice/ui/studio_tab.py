"""Onglet 4 : Studio voix off et lecture de textes (dictionnaire phonétique, pré-écoute, export, serveur)."""

from __future__ import annotations

import json
import socket
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..pack_export import export_pack
from ..paths import CONFIG_DIR, DB_PATH, EXPORTS_DIR, MODELS_DIR, engine_importable
from ..runtime import EngineProcess
from .common import LANGUAGES, AppContext, LogView, confirm, error_box, info_box

engine_importable()
from textproc import load_language_config, normalize_text, parse_script, script_items_to_json  # noqa: E402

CACHE_DIR = EXPORTS_DIR / "_cache"


def local_addresses() -> list[str]:
    """Adresses IPv4 locales (pour afficher l'URL du serveur aux autres postes)."""
    addresses: set[str] = set()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("10.255.255.255", 1))  # aucun paquet n'est envoyé (UDP non connecté)
            addresses.add(sock.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            addresses.add(str(info[4][0]))
    except OSError:
        pass
    return sorted(a for a in addresses if not a.startswith("127."))


def find_models() -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    if not MODELS_DIR.is_dir():
        return models
    for config in sorted(MODELS_DIR.rglob("config.json")):
        run_dir = config.parent
        if not any(run_dir.glob("*.pth")):
            continue
        info: dict[str, Any] = {}
        if (run_dir / "lvs_run.json").is_file():
            try:
                info = json.loads((run_dir / "lvs_run.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                info = {}
        models.append({"path": str(run_dir), "language": info.get("language", ""),
                       "speaker": info.get("speaker", ""), "name": run_dir.name})
    return models


class PhoneticDictionaryWidget(QWidget):
    """Table du dictionnaire phonétique (mot → écriture phonétique) stockée dans SQLite."""

    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self._loading = False
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel("Langue :"))
        self.language = QComboBox()
        for code, label in LANGUAGES:
            self.language.addItem(label, code)
        self.language.currentIndexChanged.connect(self.reload)
        top.addWidget(self.language)
        top.addStretch(1)
        layout.addLayout(top)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Mot / sigle / emprunt", "Lecture phonétique", "Origine", "Actif"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.itemChanged.connect(self._on_changed)
        layout.addWidget(self.table, 1)

        form = QHBoxLayout()
        self.word = QLineEdit()
        self.word.setPlaceholderText("ex. UNICEF, WhatsApp, Djibouti")
        self.replacement = QLineEdit()
        self.replacement.setPlaceholderText("ex. yuunisef, watsab, jabuuti")
        self.origin = QComboBox()
        self.origin.addItems(["", "français", "arabe", "anglais", "sigle", "nom propre", "autre"])
        add = QPushButton("Ajouter / mettre à jour")
        add.clicked.connect(self.add_entry)
        for widget in (self.word, self.replacement, self.origin, add):
            form.addWidget(widget)
        layout.addLayout(form)
        buttons = QHBoxLayout()
        delete = QPushButton("Supprimer")
        delete.clicked.connect(self.delete_selected)
        import_button = QPushButton("Importer JSON…")
        import_button.clicked.connect(self.import_json)
        export_button = QPushButton("Exporter JSON…")
        export_button.clicked.connect(self.export_json)
        for b in (delete, import_button, export_button):
            buttons.addWidget(b)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        self.reload()

    def language_code(self) -> str:
        return str(self.language.currentData())

    def set_language(self, code: str) -> None:
        index = self.language.findData(code)
        if index >= 0:
            self.language.setCurrentIndex(index)

    def reload(self) -> None:
        self._loading = True
        rows = self.ctx.db.phonetic_entries(self.language_code())
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            word = QTableWidgetItem(row["word"])
            word.setData(Qt.ItemDataRole.UserRole, int(row["id"]))
            word.setFlags(word.flags() & ~Qt.ItemFlag.ItemIsEditable)
            enabled = QTableWidgetItem()
            enabled.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            enabled.setCheckState(Qt.CheckState.Checked if row["enabled"] else Qt.CheckState.Unchecked)
            for c, item in enumerate((word, QTableWidgetItem(row["replacement"]), QTableWidgetItem(row["origin"]),
                                      enabled)):
                self.table.setItem(r, c, item)
        self._loading = False

    def _on_changed(self, item: QTableWidgetItem) -> None:
        if self._loading:
            return
        row = item.row()
        word = self.table.item(row, 0)
        replacement = self.table.item(row, 1)
        origin = self.table.item(row, 2)
        enabled = self.table.item(row, 3)
        if word and replacement and origin and enabled:
            self.ctx.db.upsert_phonetic(self.language_code(), word.text(), replacement.text(), origin.text(),
                                        enabled.checkState() == Qt.CheckState.Checked)

    def add_entry(self) -> None:
        word, replacement = self.word.text().strip(), self.replacement.text().strip()
        if not word or not replacement:
            error_box(self, "Dictionnaire", "Renseignez le mot et sa lecture phonétique.")
            return
        self.ctx.db.upsert_phonetic(self.language_code(), word, replacement, self.origin.currentText())
        self.word.clear()
        self.replacement.clear()
        self.reload()

    def delete_selected(self) -> None:
        ids = {int(self.table.item(i.row(), 0).data(Qt.ItemDataRole.UserRole)) for i in self.table.selectedItems()}
        if ids and confirm(self, "Dictionnaire", f"Supprimer {len(ids)} entrée(s) ?"):
            for entry_id in ids:
                self.ctx.db.delete_phonetic(entry_id)
            self.reload()

    def import_json(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Importer un dictionnaire", "", "JSON (*.json)")
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            entries = data.items() if isinstance(data, dict) else [(e["word"], e["replacement"]) for e in data]
            count = 0
            for word, replacement in entries:
                self.ctx.db.upsert_phonetic(self.language_code(), str(word), str(replacement), "import")
                count += 1
        except (OSError, ValueError, KeyError, TypeError) as exc:
            error_box(self, "Import", f"Fichier invalide : {exc}")
            return
        self.reload()
        info_box(self, "Import", f"{count} entrée(s) importée(s).")

    def export_json(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Exporter le dictionnaire",
                                              f"dictionnaire_{self.language_code()}.json", "JSON (*.json)")
        if path:
            rows = self.ctx.db.phonetic_entries(self.language_code())
            data = [{"word": r["word"], "replacement": r["replacement"], "origin": r["origin"],
                     "enabled": bool(r["enabled"])} for r in rows]
            Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


class StudioTab(QWidget):
    COL_INDEX, COL_TEXT, COL_NORMALIZED, COL_DURATION, COL_STATE = range(5)

    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self.items: list[dict[str, Any]] = []
        self.pending_play: int | None = None
        self.engine = EngineProcess(ctx.settings, self)
        self.engine.event.connect(self._on_event)
        self.engine.line.connect(lambda line: self.log.append_line(line))
        self.engine.finished.connect(self._on_finished)
        self.server = EngineProcess(ctx.settings, self)
        self.server.line.connect(lambda line: self.log.append_line(f"[serveur] {line}"))
        self.server.finished.connect(self._on_server_finished)

        root = QVBoxLayout(self)
        tabs = QTabWidget()
        root.addWidget(tabs)

        # ---------------------------------------------------------- éditeur
        editor_page = QWidget()
        editor_layout = QVBoxLayout(editor_page)
        model_line = QHBoxLayout()
        model_line.addWidget(QLabel("Voix (modèle entraîné) :"))
        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(380)
        self.model_combo.currentIndexChanged.connect(self._model_changed)
        refresh = QPushButton("↻")
        refresh.setFixedWidth(32)
        refresh.clicked.connect(self.reload_models)
        browse = QPushButton("Autre dossier…")
        browse.clicked.connect(self._browse_model)
        export_pack = QPushButton("Exporter un pack pour l'agent…")
        export_pack.setToolTip("Crée un fichier .lvspack (voix + règles de langue + dictionnaire) "
                               "à importer dans l'application Agent vocal.")
        export_pack.clicked.connect(self.export_agent_pack)
        model_line.addWidget(self.model_combo, 1)
        model_line.addWidget(refresh)
        model_line.addWidget(browse)
        model_line.addWidget(export_pack)
        editor_layout.addLayout(model_line)

        splitter = QSplitter(Qt.Orientation.Vertical)
        script_box = QGroupBox("Script voix off (ligne vide = nouveau paragraphe, [pause:800] = pause de 800 ms)")
        script_layout = QVBoxLayout(script_box)
        self.script = QPlainTextEdit()
        self.script.setPlaceholderText("Collez ou saisissez votre texte en afar ou en somalien…")
        script_layout.addWidget(self.script)
        settings_line = QHBoxLayout()
        self.speed = self._slider(50, 200, 100)
        self.speed_label = QLabel("1.00×")
        self.speed.valueChanged.connect(lambda v: self.speed_label.setText(f"{v / 100:.2f}×"))
        self.expressivity = self._slider(0, 100, 50)
        self.expr_label = QLabel("50 %")
        self.expressivity.valueChanged.connect(lambda v: self.expr_label.setText(f"{v} %"))
        self.sentence_pause = QSpinBox()
        self.sentence_pause.setRange(0, 3000)
        self.sentence_pause.setValue(350)
        self.sentence_pause.setSuffix(" ms")
        self.paragraph_pause = QSpinBox()
        self.paragraph_pause.setRange(0, 5000)
        self.paragraph_pause.setValue(900)
        self.paragraph_pause.setSuffix(" ms")
        for widget in (QLabel("Vitesse"), self.speed, self.speed_label, QLabel("Expressivité"), self.expressivity,
                       self.expr_label, QLabel("Pause phrase"), self.sentence_pause, QLabel("Pause paragraphe"),
                       self.paragraph_pause):
            settings_line.addWidget(widget)
        script_layout.addLayout(settings_line)
        split_button = QPushButton("Découper le script en phrases")
        split_button.clicked.connect(self.split_script)
        script_layout.addWidget(split_button)
        splitter.addWidget(script_box)

        sentences_box = QGroupBox("Phrases (texte modifiable — double-clic sur une ligne pour écouter)")
        sentences_layout = QVBoxLayout(sentences_box)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["#", "Texte", "Lecture normalisée", "Durée", "État"])
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(self.COL_TEXT, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(self.COL_NORMALIZED, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.cellDoubleClicked.connect(lambda row, col: self.play_row(row) if col != self.COL_TEXT else None)
        self.table.itemChanged.connect(self._on_sentence_edited)
        sentences_layout.addWidget(self.table)
        actions = QHBoxLayout()
        for label, slot in (("Pré-écouter tout", self.preview_all), ("▶ Écouter la phrase", self.play_selected),
                            ("↻ Régénérer la phrase", self.regenerate_selected),
                            ("Exporter WAV 48 kHz + MP3 + SRT…", self.export)):
            button = QPushButton(label)
            button.clicked.connect(slot)
            actions.addWidget(button)
        self.progress = QProgressBar()
        actions.addWidget(self.progress, 1)
        sentences_layout.addLayout(actions)
        splitter.addWidget(sentences_box)
        editor_layout.addWidget(splitter, 1)
        tabs.addTab(editor_page, "Éditeur de script voix off")

        # ------------------------------------------------------- dictionnaire
        self.dictionary = PhoneticDictionaryWidget(ctx)
        tabs.addTab(self.dictionary, "Dictionnaire phonétique")

        # ------------------------------------------------------------- serveur
        server_page = QWidget()
        server_form = QFormLayout(server_page)
        self.host = QLineEdit(str(ctx.settings.get("server_host")))
        self.port = QSpinBox()
        self.port.setRange(1024, 65535)
        self.port.setValue(int(ctx.settings.get("server_port")))
        self.lan_check = QCheckBox("Accessible depuis les autres PC du réseau local (0.0.0.0)")
        self.lan_check.setChecked(self.host.text() == "0.0.0.0")
        self.lan_check.toggled.connect(lambda on: self.host.setText("0.0.0.0" if on else "127.0.0.1"))
        self.server_button = QPushButton("Démarrer le serveur API REST")
        self.server_button.clicked.connect(self.toggle_server)
        self.server_info = QLabel("Serveur arrêté.")
        self.server_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.server_info.setWordWrap(True)
        server_form.addRow("Adresse d'écoute :", self.host)
        server_form.addRow("Port :", self.port)
        server_form.addRow(self.lan_check)
        server_form.addRow(self.server_button)
        server_form.addRow(self.server_info)
        tabs.addTab(server_page, "Serveur réseau local")

        self.log = LogView()
        self.log.setMaximumHeight(150)
        root.addWidget(self.log)
        ctx.models_changed.connect(self.reload_models)
        self.reload_models()

    # ---------------------------------------------------------- utilitaires
    @staticmethod
    def _slider(low: int, high: int, value: int) -> QSlider:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(low, high)
        slider.setValue(value)
        slider.setMinimumWidth(110)
        return slider

    def reload_models(self) -> None:
        current = self.model_combo.currentData()
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        labels = dict(LANGUAGES)
        for model in find_models():
            self.model_combo.addItem(
                f"{labels.get(model['language'], model['language'] or '?')} — {model['speaker']} — {model['name']}",
                model)
        if current:
            for index in range(self.model_combo.count()):
                if self.model_combo.itemData(index)["path"] == current["path"]:
                    self.model_combo.setCurrentIndex(index)
        self.model_combo.blockSignals(False)
        self._model_changed()

    def _browse_model(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Dossier d'un modèle (config.json + .pth)", str(MODELS_DIR))
        if folder and (Path(folder) / "config.json").is_file():
            self.model_combo.addItem(Path(folder).name, {"path": folder, "language": "", "speaker": "",
                                                         "name": Path(folder).name})
            self.model_combo.setCurrentIndex(self.model_combo.count() - 1)
        elif folder:
            error_box(self, "Modèle", "Ce dossier ne contient pas de config.json.")

    def export_agent_pack(self) -> None:
        model = self.current_model()
        if model is None:
            error_box(self, "Pack agent", "Sélectionnez d'abord un modèle entraîné.")
            return
        name = f"{model.get('language') or 'voix'}_{model.get('speaker') or 'locuteur'}_{time.strftime('%Y%m%d')}"
        path, _ = QFileDialog.getSaveFileName(self, "Exporter un pack pour l'agent", str(EXPORTS_DIR / f"{name}.lvspack"),
                                              "Pack LocalVoiceStudio (*.lvspack)")
        if not path:
            return
        try:
            target = export_pack(model["path"], path, self.ctx.db, name)
        except (OSError, ValueError) as exc:
            error_box(self, "Pack agent", str(exc))
            return
        size = target.stat().st_size / 1024 ** 2
        self.log.append_line(f"Pack exporté : {target} ({size:.0f} Mo)")
        info_box(self, "Pack agent", f"Pack créé :\n{target}\n\nImportez-le dans l'application Agent "
                                     "(tableau de bord → Voix → Importer un pack).")

    def current_model(self) -> dict[str, Any] | None:
        return self.model_combo.currentData()

    def current_language(self) -> str:
        model = self.current_model()
        return (model or {}).get("language") or self.dictionary.language_code()

    def _model_changed(self) -> None:
        model = self.current_model()
        if model and model.get("language"):
            self.dictionary.set_language(model["language"])
        for item in self.items:
            item.pop("path", None)
        self._refresh_states()

    # ------------------------------------------------------------- phrases
    def split_script(self) -> None:
        language = self.current_language()
        cfg = load_language_config(language, CONFIG_DIR)
        parsed = parse_script(self.script.toPlainText(), cfg, self.sentence_pause.value(), self.paragraph_pause.value())
        self.items = script_items_to_json(parsed)
        phonetic = self.ctx.db.phonetic_map(language)
        for index, item in enumerate(self.items):
            item["id"] = index
            item["seed"] = 1234
            if item["kind"] == "sentence":
                item["normalized"] = normalize_text(item["text"], cfg, phonetic)
        self._fill_table()

    def sentence_rows(self) -> list[dict[str, Any]]:
        return [item for item in self.items if item["kind"] == "sentence"]

    def _fill_table(self) -> None:
        self.table.blockSignals(True)
        sentences = self.sentence_rows()
        self.table.setRowCount(len(sentences))
        for row, item in enumerate(sentences):
            number = QTableWidgetItem(str(row + 1))
            number.setData(Qt.ItemDataRole.UserRole, item["id"])
            cells = [number, QTableWidgetItem(item["text"]), QTableWidgetItem(item.get("normalized", "")),
                     QTableWidgetItem(f"{item['duration']:.2f} s" if item.get("duration") else ""),
                     QTableWidgetItem("prête" if item.get("path") else "à générer")]
            for col, cell in enumerate(cells):
                if col != self.COL_TEXT:
                    cell.setFlags(cell.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(row, col, cell)
        self.table.blockSignals(False)

    def _refresh_states(self) -> None:
        self._fill_table()

    def _item_for_row(self, row: int) -> dict[str, Any] | None:
        cell = self.table.item(row, self.COL_INDEX)
        if cell is None:
            return None
        item_id = int(cell.data(Qt.ItemDataRole.UserRole))
        return next((i for i in self.items if i["id"] == item_id), None)

    def _on_sentence_edited(self, cell: QTableWidgetItem) -> None:
        if cell.column() != self.COL_TEXT:
            return
        item = self._item_for_row(cell.row())
        if item is None:
            return
        language = self.current_language()
        cfg = load_language_config(language, CONFIG_DIR)
        item["text"] = cell.text()
        item["normalized"] = normalize_text(cell.text(), cfg, self.ctx.db.phonetic_map(language))
        item.pop("path", None)
        item.pop("duration", None)
        self._fill_table()

    def _selected_row(self) -> int | None:
        rows = self.table.selectionModel().selectedRows()
        return rows[0].row() if rows else None

    # ----------------------------------------------------------- synthèse
    def _write_items(self, items: list[dict[str, Any]]) -> Path:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = CACHE_DIR / f"items_{time.strftime('%Y%m%d_%H%M%S')}_{id(items) % 10000}.json"
        clean = [{k: v for k, v in item.items() if k in ("id", "kind", "text", "pause_ms", "seed", "paragraph")}
                 for item in items]
        path.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def _run(self, items: list[dict[str, Any]], force_ids: list[int] | None = None, export: Path | None = None) -> None:
        model = self.current_model()
        if model is None:
            error_box(self, "Voix off", "Aucun modèle entraîné. Entraînez une voix dans l'onglet Entraînement.")
            return
        if not any(i["kind"] == "sentence" for i in items):
            error_box(self, "Voix off", "Découpez d'abord le script en phrases.")
            return
        args = ["--model", model["path"], "--items", str(self._write_items(items)), "--cache-dir", str(CACHE_DIR),
                "--db", str(DB_PATH), "--speed", f"{self.speed.value() / 100:.2f}",
                "--expressivity", f"{self.expressivity.value() / 100:.2f}", "--device",
                str(self.ctx.settings.get("device"))]
        if model.get("language"):
            args += ["--language", model["language"]]
        if force_ids:
            args += ["--force-ids", ",".join(str(i) for i in force_ids)]
        if export is not None:
            args += ["--export", str(export)]
        if self.engine.start("infer_tts.py", args):
            total = sum(1 for i in items if i["kind"] == "sentence")
            self.progress.setRange(0, total)
            self.progress.setValue(0)

    def preview_all(self) -> None:
        self.pending_play = None
        self._run(self.items)

    def play_row(self, row: int) -> None:
        item = self._item_for_row(row)
        if item is None:
            return
        if item.get("path") and Path(item["path"]).is_file():
            self.ctx.player.play(item["path"])
            return
        self.pending_play = item["id"]
        self._run([item])

    def play_selected(self) -> None:
        row = self._selected_row()
        if row is not None:
            self.play_row(row)

    def regenerate_selected(self) -> None:
        row = self._selected_row()
        item = self._item_for_row(row) if row is not None else None
        if item is None:
            return
        item["seed"] = int(item.get("seed", 1234)) + 1  # nouvelle prise (variation aléatoire différente)
        item.pop("path", None)
        self.pending_play = item["id"]
        self._run([item], force_ids=[item["id"]])

    def export(self) -> None:
        EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        default = EXPORTS_DIR / f"voix_off_{time.strftime('%Y%m%d_%H%M%S')}.wav"
        path, _ = QFileDialog.getSaveFileName(self, "Exporter la voix off", str(default), "WAV (*.wav)")
        if not path:
            return
        self.pending_play = None
        self._run(self.items, export=Path(path).with_suffix(""))

    def _on_event(self, payload: dict[str, Any]) -> None:
        kind = payload.get("event")
        if kind == "sentence":
            item = next((i for i in self.items if i["id"] == payload.get("id")), None)
            if item is not None:
                item["path"] = payload["path"]
                item["duration"] = float(payload.get("duration", 0))
                item["normalized"] = payload.get("normalized", item.get("normalized", ""))
            self.progress.setValue(int(payload.get("current", 0)))
            self._fill_table()
            if self.pending_play is not None and payload.get("id") == self.pending_play:
                self.ctx.player.play(payload["path"])
                self.pending_play = None
        elif kind == "export_done":
            outputs = payload.get("outputs", {})
            self.log.append_line(f"Export terminé ({payload.get('duration')} s) :")
            for fmt, path in outputs.items():
                self.log.append_line(f"  {fmt.upper()} → {path}")
            info_box(self, "Export", "Voix off exportée :\n" + "\n".join(outputs.values()))
        elif kind == "model_loaded":
            self.log.append_line(f"Modèle chargé ({payload.get('device')}) : {Path(payload['checkpoint']).name}")

    def _on_finished(self, code: int) -> None:
        if code != 0:
            self.log.append_line(f"La synthèse s'est terminée avec le code {code}.")

    # -------------------------------------------------------------- serveur
    def toggle_server(self) -> None:
        if self.server.is_running():
            self.server.terminate()
            self.server_button.setText("Démarrer le serveur API REST")
            return
        self.ctx.settings.data["server_host"] = self.host.text().strip() or "0.0.0.0"
        self.ctx.settings.data["server_port"] = self.port.value()
        self.ctx.settings.save()
        args = ["--host", self.ctx.settings.get("server_host"), "--port", str(self.port.value()),
                "--models-dir", str(MODELS_DIR), "--db", str(DB_PATH), "--device", str(self.ctx.settings.get("device"))]
        if self.server.start("server.py", args):
            self.server_button.setText("Arrêter le serveur")
            port = self.port.value()
            urls = [f"http://127.0.0.1:{port}/docs"]
            if self.ctx.settings.get("server_host") == "0.0.0.0":
                urls += [f"http://{ip}:{port}/docs" for ip in local_addresses()]
            self.server_info.setText(
                "Serveur démarré. Documentation interactive :\n" + "\n".join(urls) +
                "\n\nSous Windows, autorisez le port dans le pare-feu si un autre PC n'arrive pas à se connecter.")

    def _on_server_finished(self, code: int) -> None:
        self.server_button.setText("Démarrer le serveur API REST")
        self.server_info.setText(f"Serveur arrêté (code {code}).")

    def shutdown(self) -> None:
        for process in (self.server, self.engine):
            if process.is_running():
                process.kill()
