"""Base de données locale SQLite de LocalVoiceStudio.

Schéma :
    speakers        profils de locuteurs par langue (Speaker ID)
    text_sources    fichiers texte importés
    sentences       phrases découpées (3-15 s estimées), réutilisables pour l'alignement
    audio_sources   fichiers audio importés (original + version convertie)
    segments        segments audio issus du découpage VAD + transcription + statut de validation
    datasets        exports metadata.csv / wavs/ prêts pour l'entraînement
    training_runs   historique des entraînements (dossier, paramètres, statut)
    phonetic_dict   dictionnaire phonétique personnalisé (mots difficiles, sigles, emprunts)
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

STATUS_PENDING = "en_attente"
STATUS_VALID = "validé"
STATUS_REJECTED = "rejeté"
STATUSES = (STATUS_PENDING, STATUS_VALID, STATUS_REJECTED)

SCHEMA = f"""
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS speakers (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    language    TEXT NOT NULL CHECK (language IN ('afar', 'somali')),
    name        TEXT NOT NULL,
    gender      TEXT NOT NULL DEFAULT '',
    notes       TEXT NOT NULL DEFAULT '',
    created_at  REAL NOT NULL,
    UNIQUE (language, name)
);

CREATE TABLE IF NOT EXISTS text_sources (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    language    TEXT NOT NULL,
    path        TEXT NOT NULL,
    imported_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS sentences (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id   INTEGER REFERENCES text_sources(id) ON DELETE CASCADE,
    language    TEXT NOT NULL,
    position    INTEGER NOT NULL DEFAULT 0,
    text        TEXT NOT NULL,
    normalized  TEXT NOT NULL DEFAULT '',
    used        INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_sentences_lang ON sentences(language, used, position);

CREATE TABLE IF NOT EXISTS audio_sources (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    speaker_id     INTEGER NOT NULL REFERENCES speakers(id) ON DELETE CASCADE,
    original_path  TEXT NOT NULL,
    converted_path TEXT NOT NULL,
    duration       REAL NOT NULL DEFAULT 0,
    sample_rate    INTEGER NOT NULL DEFAULT 22050,
    imported_at    REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS segments (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id   INTEGER REFERENCES audio_sources(id) ON DELETE CASCADE,
    speaker_id  INTEGER NOT NULL REFERENCES speakers(id) ON DELETE CASCADE,
    language    TEXT NOT NULL,
    wav_path    TEXT NOT NULL UNIQUE,
    start_s     REAL NOT NULL DEFAULT 0,
    end_s       REAL NOT NULL DEFAULT 0,
    duration    REAL NOT NULL DEFAULT 0,
    transcript  TEXT NOT NULL DEFAULT '',
    sentence_id INTEGER REFERENCES sentences(id) ON DELETE SET NULL,
    status      TEXT NOT NULL DEFAULT '{STATUS_PENDING}'
                CHECK (status IN ('{STATUS_PENDING}', '{STATUS_VALID}', '{STATUS_REJECTED}')),
    updated_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_segments_speaker ON segments(speaker_id, status);

CREATE TABLE IF NOT EXISTS datasets (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    speaker_id  INTEGER NOT NULL REFERENCES speakers(id) ON DELETE CASCADE,
    language    TEXT NOT NULL,
    path        TEXT NOT NULL,
    items       INTEGER NOT NULL,
    duration    REAL NOT NULL,
    sample_rate INTEGER NOT NULL,
    created_at  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS training_runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    speaker_id  INTEGER REFERENCES speakers(id) ON DELETE SET NULL,
    language    TEXT NOT NULL,
    dataset_id  INTEGER REFERENCES datasets(id) ON DELETE SET NULL,
    run_dir     TEXT NOT NULL DEFAULT '',
    base_model  TEXT NOT NULL DEFAULT '',
    params_json TEXT NOT NULL DEFAULT '{{}}',
    status      TEXT NOT NULL DEFAULT 'créé',
    best_loss   REAL,
    started_at  REAL NOT NULL,
    ended_at    REAL
);

CREATE TABLE IF NOT EXISTS phonetic_dict (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    language    TEXT NOT NULL,
    word        TEXT NOT NULL,
    replacement TEXT NOT NULL,
    origin      TEXT NOT NULL DEFAULT '',
    enabled     INTEGER NOT NULL DEFAULT 1,
    UNIQUE (language, word)
);
"""


class Database:
    """Accès à la base SQLite (une connexion par instance, utilisée dans le thread de l'interface)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.executescript(SCHEMA)
        self.conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # ------------------------------------------------------------------ outils
    def query(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        return self.conn.execute(sql, params).fetchall()

    def execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        cursor = self.conn.execute(sql, params)
        self.conn.commit()
        return int(cursor.lastrowid or 0)

    # --------------------------------------------------------------- locuteurs
    def add_speaker(self, language: str, name: str, gender: str = "", notes: str = "") -> int:
        return self.execute(
            "INSERT INTO speakers(language, name, gender, notes, created_at) VALUES (?, ?, ?, ?, ?)",
            (language, name.strip(), gender, notes, time.time()),
        )

    def delete_speaker(self, speaker_id: int) -> None:
        self.execute("DELETE FROM speakers WHERE id = ?", (speaker_id,))

    def speakers(self, language: str | None = None) -> list[sqlite3.Row]:
        if language:
            return self.query("SELECT * FROM speakers WHERE language = ? ORDER BY name", (language,))
        return self.query("SELECT * FROM speakers ORDER BY language, name")

    def speaker(self, speaker_id: int) -> sqlite3.Row | None:
        rows = self.query("SELECT * FROM speakers WHERE id = ?", (speaker_id,))
        return rows[0] if rows else None

    def speaker_stats(self, speaker_id: int) -> dict[str, float]:
        row = self.query(
            """SELECT COUNT(*) AS total,
                      SUM(CASE WHEN status = ? THEN 1 ELSE 0 END) AS valid,
                      SUM(CASE WHEN status = ? THEN duration ELSE 0 END) AS valid_seconds,
                      SUM(CASE WHEN status = ? THEN 1 ELSE 0 END) AS rejected
               FROM segments WHERE speaker_id = ?""",
            (STATUS_VALID, STATUS_VALID, STATUS_REJECTED, speaker_id),
        )[0]
        return {k: float(row[k] or 0) for k in ("total", "valid", "valid_seconds", "rejected")}

    # ------------------------------------------------------------------ textes
    def add_text_source(self, language: str, path: str, sentences: Iterable[tuple[str, str]]) -> int:
        source_id = self.execute(
            "INSERT INTO text_sources(language, path, imported_at) VALUES (?, ?, ?)", (language, path, time.time())
        )
        rows = [(source_id, language, index, text, normalized) for index, (text, normalized) in enumerate(sentences)]
        self.conn.executemany(
            "INSERT INTO sentences(source_id, language, position, text, normalized) VALUES (?, ?, ?, ?, ?)", rows
        )
        self.conn.commit()
        return source_id

    def sentences(self, language: str, only_unused: bool = False, limit: int = 5000) -> list[sqlite3.Row]:
        sql = "SELECT * FROM sentences WHERE language = ?"
        if only_unused:
            sql += " AND used = 0"
        sql += " ORDER BY source_id, position LIMIT ?"
        return self.query(sql, (language, limit))

    def delete_sentences(self, ids: Iterable[int]) -> None:
        self.conn.executemany("DELETE FROM sentences WHERE id = ?", [(i,) for i in ids])
        self.conn.commit()

    # ------------------------------------------------------------------- audio
    def add_audio_source(self, speaker_id: int, original: str, converted: str, duration: float,
                         sample_rate: int) -> int:
        return self.execute(
            """INSERT INTO audio_sources(speaker_id, original_path, converted_path, duration, sample_rate, imported_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (speaker_id, original, converted, duration, sample_rate, time.time()),
        )

    def add_segments(self, source_id: int, speaker_id: int, language: str,
                     segments: Iterable[dict[str, Any]]) -> int:
        now = time.time()
        rows = [
            (source_id, speaker_id, language, s["path"], s.get("start", 0.0), s.get("end", 0.0),
             s.get("duration", 0.0), s.get("transcript", ""), now)
            for s in segments
        ]
        self.conn.executemany(
            """INSERT OR IGNORE INTO segments(source_id, speaker_id, language, wav_path, start_s, end_s, duration,
                                               transcript, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            rows,
        )
        self.conn.commit()
        return len(rows)

    def segments(self, speaker_id: int, status: str | None = None) -> list[sqlite3.Row]:
        sql = "SELECT * FROM segments WHERE speaker_id = ?"
        params: list[Any] = [speaker_id]
        if status:
            sql += " AND status = ?"
            params.append(status)
        sql += " ORDER BY source_id, start_s, id"
        return self.query(sql, params)

    def update_segment(self, segment_id: int, *, transcript: str | None = None, status: str | None = None) -> None:
        if transcript is not None:
            self.conn.execute("UPDATE segments SET transcript = ?, updated_at = ? WHERE id = ?",
                              (transcript, time.time(), segment_id))
        if status is not None:
            if status not in STATUSES:
                raise ValueError(f"Statut invalide : {status}")
            self.conn.execute("UPDATE segments SET status = ?, updated_at = ? WHERE id = ?",
                              (status, time.time(), segment_id))
        self.conn.commit()

    def delete_segments(self, ids: Iterable[int]) -> list[str]:
        paths: list[str] = []
        for segment_id in ids:
            rows = self.query("SELECT wav_path FROM segments WHERE id = ?", (segment_id,))
            if rows:
                paths.append(rows[0]["wav_path"])
            self.conn.execute("DELETE FROM segments WHERE id = ?", (segment_id,))
        self.conn.commit()
        return paths

    def assign_sentences(self, segment_ids: Sequence[int], language: str) -> int:
        """Attribue dans l'ordre les phrases importées non utilisées aux segments sans transcription."""
        free = self.sentences(language, only_unused=True, limit=len(segment_ids) + 10)
        assigned = 0
        sentences_iter = iter(free)
        for segment_id in segment_ids:
            sentence = next(sentences_iter, None)
            if sentence is None:
                break
            cursor = self.conn.execute(
                "UPDATE segments SET transcript = ?, sentence_id = ?, updated_at = ? WHERE id = ? AND transcript = ''",
                (sentence["text"], sentence["id"], time.time(), segment_id),
            )
            if cursor.rowcount:
                self.conn.execute("UPDATE sentences SET used = 1 WHERE id = ?", (sentence["id"],))
                assigned += 1
            else:
                sentences_iter = iter([sentence, *sentences_iter])
        self.conn.commit()
        return assigned

    # ---------------------------------------------------------------- datasets
    def add_dataset(self, speaker_id: int, language: str, path: str, items: int, duration: float,
                    sample_rate: int) -> int:
        return self.execute(
            """INSERT INTO datasets(speaker_id, language, path, items, duration, sample_rate, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (speaker_id, language, path, items, duration, sample_rate, time.time()),
        )

    def datasets(self, speaker_id: int | None = None) -> list[sqlite3.Row]:
        if speaker_id is None:
            return self.query("SELECT * FROM datasets ORDER BY created_at DESC")
        return self.query("SELECT * FROM datasets WHERE speaker_id = ? ORDER BY created_at DESC", (speaker_id,))

    # ------------------------------------------------------------ entraînements
    def add_run(self, speaker_id: int | None, language: str, dataset_id: int | None, base_model: str,
                params_json: str) -> int:
        return self.execute(
            """INSERT INTO training_runs(speaker_id, language, dataset_id, base_model, params_json, status, started_at)
               VALUES (?, ?, ?, ?, ?, 'en cours', ?)""",
            (speaker_id, language, dataset_id, base_model, params_json, time.time()),
        )

    def update_run(self, run_id: int, **fields: Any) -> None:
        allowed = {"run_dir", "status", "best_loss", "ended_at", "params_json"}
        keys = [k for k in fields if k in allowed]
        if not keys:
            return
        sql = "UPDATE training_runs SET " + ", ".join(f"{k} = ?" for k in keys) + " WHERE id = ?"
        self.execute(sql, [fields[k] for k in keys] + [run_id])

    def runs(self, speaker_id: int | None = None) -> list[sqlite3.Row]:
        if speaker_id is None:
            return self.query("SELECT * FROM training_runs ORDER BY started_at DESC")
        return self.query("SELECT * FROM training_runs WHERE speaker_id = ? ORDER BY started_at DESC", (speaker_id,))

    # ---------------------------------------------------- dictionnaire phonétique
    def phonetic_entries(self, language: str) -> list[sqlite3.Row]:
        return self.query("SELECT * FROM phonetic_dict WHERE language = ? ORDER BY word COLLATE NOCASE", (language,))

    def upsert_phonetic(self, language: str, word: str, replacement: str, origin: str = "",
                        enabled: bool = True) -> None:
        self.execute(
            """INSERT INTO phonetic_dict(language, word, replacement, origin, enabled) VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(language, word) DO UPDATE SET replacement = excluded.replacement,
                   origin = excluded.origin, enabled = excluded.enabled""",
            (language, word.strip(), replacement.strip(), origin, int(enabled)),
        )

    def delete_phonetic(self, entry_id: int) -> None:
        self.execute("DELETE FROM phonetic_dict WHERE id = ?", (entry_id,))

    def phonetic_map(self, language: str) -> dict[str, str]:
        return {r["word"]: r["replacement"] for r in self.phonetic_entries(language) if r["enabled"]}
