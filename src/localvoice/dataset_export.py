"""Export d'un dataset prêt pour l'entraînement : wavs/ + metadata.csv (format LJSpeech)."""

from __future__ import annotations

import json
import re
import shutil
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .database import STATUS_VALID, Database
from .paths import CONFIG_DIR, DATASETS_DIR, engine_importable

engine_importable()
from textproc import load_language_config, normalize_text, unknown_characters  # noqa: E402


@dataclass
class ExportReport:
    path: Path
    items: int = 0
    duration: float = 0.0
    sample_rate: int = 0
    skipped: list[str] = field(default_factory=list)
    unknown_chars: set[str] = field(default_factory=set)


def wav_info(path: Path) -> tuple[int, float]:
    """(fréquence, durée) d'un fichier WAV PCM."""
    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate()
        return rate, handle.getnframes() / float(rate)


def export_dataset(db: Database, speaker_id: int, test_sentence: str = "") -> ExportReport:
    speaker = db.speaker(speaker_id)
    if speaker is None:
        raise ValueError("Locuteur introuvable")
    language = speaker["language"]
    lang_cfg = load_language_config(language, CONFIG_DIR)
    phonetic = db.phonetic_map(language)
    segments = db.segments(speaker_id, STATUS_VALID)
    if not segments:
        raise ValueError("Aucun segment validé pour ce locuteur. Validez des segments dans le Studio d'alignement.")

    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", speaker["name"]).strip("_") or f"speaker{speaker_id}"
    target = DATASETS_DIR / f"{language}_{slug}_{time.strftime('%Y%m%d_%H%M%S')}"
    wavs = target / "wavs"
    wavs.mkdir(parents=True, exist_ok=True)
    report = ExportReport(path=target)
    lines: list[str] = []
    rates: set[int] = set()
    for segment in segments:
        source = Path(segment["wav_path"])
        raw = " ".join(str(segment["transcript"]).split())
        if not source.is_file():
            report.skipped.append(f"#{segment['id']} : fichier audio manquant")
            continue
        normalized = normalize_text(raw, lang_cfg, phonetic)
        if len(normalized) < 2:
            report.skipped.append(f"#{segment['id']} : transcription vide")
            continue
        report.unknown_chars |= unknown_characters(normalized, lang_cfg)
        rate, duration = wav_info(source)
        rates.add(rate)
        utt_id = f"{language[:2]}_{speaker_id:03d}_{segment['id']:06d}"
        shutil.copy2(source, wavs / f"{utt_id}.wav")
        lines.append(f"{utt_id}|{raw.replace('|', ' ')}|{normalized.replace('|', ' ')}")
        report.items += 1
        report.duration += duration
    if len(rates) > 1:
        shutil.rmtree(target, ignore_errors=True)
        raise ValueError(f"Fréquences d'échantillonnage mélangées {sorted(rates)} : réimportez l'audio à une seule fréquence.")
    if not lines:
        shutil.rmtree(target, ignore_errors=True)
        raise ValueError("Aucun segment exportable (transcriptions vides ou fichiers manquants).")
    (target / "metadata.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    report.sample_rate = rates.pop()
    info: dict[str, Any] = {
        "language": language,
        "speaker": speaker["name"],
        "speaker_id": speaker_id,
        "sample_rate": report.sample_rate,
        "items": report.items,
        "duration_seconds": round(report.duration, 2),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "format": "ljspeech",
        "test_sentence": test_sentence,
    }
    (target / "dataset_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    db.add_dataset(speaker_id, language, str(target), report.items, report.duration, report.sample_rate)
    return report
