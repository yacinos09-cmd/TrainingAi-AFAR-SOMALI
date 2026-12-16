"""Réglages persistants de l'application (config/app_config.json)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .paths import SETTINGS_PATH, default_runtime_python

DEFAULTS: dict[str, Any] = {
    "runtime_python": "",          # vide = runtime_cuda/ à côté de l'exécutable
    "ffmpeg_path": "",             # vide = tools/ffmpeg puis PATH
    "device": "auto",              # auto | cuda | mps | cpu
    "sample_rate": 22050,          # 22050 ou 24000 Hz pour les datasets
    "vad_threshold": 0.5,
    "vad_min_silence_ms": 300,
    "vad_pad_ms": 120,
    "segment_min_seconds": 3.0,
    "segment_max_seconds": 15.0,
    "normalize_audio": True,
    "server_host": "0.0.0.0",
    "server_port": 8080,
    "last_language": "somali",
}


class Settings:
    """Accès simple aux réglages avec valeurs par défaut et sauvegarde immédiate."""

    def __init__(self, path: Path = SETTINGS_PATH) -> None:
        self.path = path
        self.data: dict[str, Any] = dict(DEFAULTS)
        if path.is_file():
            try:
                with path.open("r", encoding="utf-8") as handle:
                    stored = json.load(handle)
                if isinstance(stored, dict):
                    self.data.update(stored)
            except (OSError, json.JSONDecodeError):
                pass

    def get(self, key: str) -> Any:
        return self.data.get(key, DEFAULTS.get(key))

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(self.data, handle, ensure_ascii=False, indent=2)
        tmp.replace(self.path)

    def runtime_python(self) -> Path:
        custom = str(self.get("runtime_python") or "").strip()
        return Path(custom) if custom else default_runtime_python()
