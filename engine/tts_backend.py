"""Chargement d'un modèle VITS entraîné et synthèse d'une phrase.

Partagé par infer_tts.py (studio voix off) et server.py (API REST locale).
"""

from __future__ import annotations

import glob
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from common import BASE_DIR, load_phonetic_dictionary, read_json, select_device
from textproc import load_language_config, normalize_text


def find_checkpoint(model_path: str | Path) -> tuple[Path, Path]:
    """Renvoie (config.json, checkpoint.pth) pour un dossier de run ou un fichier .pth."""
    path = Path(model_path)
    if path.is_file() and path.suffix == ".pth":
        config = path.parent / "config.json"
        if not config.is_file():
            raise FileNotFoundError(f"config.json absent à côté de {path}")
        return config, path
    if not path.is_dir():
        raise FileNotFoundError(f"Modèle introuvable : {path}")
    config = path / "config.json"
    if not config.is_file():
        raise FileNotFoundError(f"config.json absent dans {path}")
    best = sorted(glob.glob(str(path / "best_model*.pth")), key=os.path.getmtime)
    if best:
        # best_model.pth est le plus récent « meilleur » modèle selon la perte de validation.
        plain = path / "best_model.pth"
        return config, plain if plain.is_file() else Path(best[-1])

    def step_of(name: str) -> int:
        match = re.search(r"checkpoint_(\d+)", name)
        return int(match.group(1)) if match else -1

    checkpoints = sorted(glob.glob(str(path / "checkpoint_*.pth")), key=step_of)
    if not checkpoints:
        raise FileNotFoundError(f"Aucun checkpoint .pth dans {path}")
    return config, Path(checkpoints[-1])


@dataclass
class SynthesisSettings:
    speed: float = 1.0          # 0.5 (lent) → 2.0 (rapide)
    expressivity: float = 0.5   # 0 (monotone, stable) → 1 (expressif, variable)
    seed: int = 1234


class VoiceModel:
    """Modèle de voix prêt pour l'inférence (thread-safe pour le serveur)."""

    def __init__(self, model_path: str | Path, language: str | None = None, device: str = "auto",
                 db_path: str | Path | None = None, config_dir: str | Path | None = None) -> None:
        import torch
        from TTS.config import load_config
        from TTS.tts.models.vits import Vits

        self.config_path, self.checkpoint_path = find_checkpoint(model_path)
        run_dir = self.config_path.parent
        run_info = read_json(run_dir / "lvs_run.json") if (run_dir / "lvs_run.json").is_file() else {}
        self.language: str = language or run_info.get("language") or "somali"
        self.speaker: str = run_info.get("speaker", "")
        self.db_path = db_path
        self.lang_cfg = load_language_config(self.language, config_dir or BASE_DIR / "config")
        self.device = select_device(device)
        self.config = load_config(str(self.config_path))
        self.model = Vits(self.config)
        self.model.load_checkpoint(self.config, str(self.checkpoint_path), eval=True)
        self.model.to(self.device)
        self.sample_rate: int = int(self.config.audio.sample_rate)
        self._lock = threading.Lock()
        self._torch = torch
        self._defaults = (
            float(self.model.length_scale),
            float(self.model.inference_noise_scale),
            float(self.model.inference_noise_scale_dp),
        )

    @property
    def identity(self) -> str:
        """Identifiant utilisé pour le cache (change si le checkpoint change)."""
        stat = self.checkpoint_path.stat()
        return f"{self.checkpoint_path.resolve()}:{stat.st_mtime_ns}:{stat.st_size}"

    def normalize(self, text: str) -> str:
        entries = load_phonetic_dictionary(self.db_path, self.language)
        return normalize_text(text, self.lang_cfg, entries)

    def synthesize(self, text: str, settings: SynthesisSettings | None = None,
                   already_normalized: bool = False) -> tuple[np.ndarray, str]:
        """Synthétise une phrase et renvoie (audio float32 mono, texte normalisé)."""
        settings = settings or SynthesisSettings()
        normalized = text if already_normalized else self.normalize(text)
        if not normalized.strip():
            return np.zeros(int(0.2 * self.sample_rate), dtype=np.float32), normalized
        speed = min(2.0, max(0.5, settings.speed))
        expressivity = min(1.0, max(0.0, settings.expressivity))
        with self._lock:
            self.model.length_scale = self._defaults[0] / speed
            # 0 → 0.33 / 0.4 (voix posée) ; 0.5 → ≈ valeurs d'origine ; 1 → 0.9 / 1.0 (voix vivante)
            self.model.inference_noise_scale = 0.33 + expressivity * 0.57
            self.model.inference_noise_scale_dp = 0.4 + expressivity * 0.6
            self._torch.manual_seed(settings.seed)
            with self._torch.no_grad():
                outputs = self.model.synthesize(normalized, language=None)
        wav: Any = outputs["wav"]
        if hasattr(wav, "detach"):
            wav = wav.detach().cpu().numpy()
        wav = np.asarray(wav, dtype=np.float32).squeeze()
        peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        if peak > 0.99:
            wav = wav * (0.99 / peak)
        return wav, normalized


def list_models(models_dir: str | Path) -> list[dict[str, Any]]:
    """Liste les modèles disponibles (dossiers contenant config.json et un .pth)."""
    results: list[dict[str, Any]] = []
    for config in sorted(Path(models_dir).rglob("config.json")):
        run_dir = config.parent
        if not any(run_dir.glob("*.pth")):
            continue
        info = read_json(run_dir / "lvs_run.json") if (run_dir / "lvs_run.json").is_file() else {}
        results.append({
            "id": str(run_dir.relative_to(models_dir)).replace("\\", "/"),
            "path": str(run_dir.resolve()),
            "language": info.get("language"),
            "speaker": info.get("speaker"),
        })
    return results
