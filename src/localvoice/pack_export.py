"""Export d'un « pack » de voix pour l'application Agent (fichier .lvspack = archive zip).

Contenu d'un pack :
    manifest.json            description (format, langue, locuteur, fréquence, date…)
    voice/config.json        configuration du modèle VITS
    voice/model.pth          checkpoint retenu (best_model.pth, sinon le plus récent)
    voice/lvs_run.json       informations du run d'entraînement
    languages/<langue>.json  règles de normalisation de la langue
    phonetic_dict.json       dictionnaire phonétique actif de la langue

L'agent importe ce fichier sans avoir besoin du Studio ni de ses données d'entraînement.
"""

from __future__ import annotations

import json
import re
import time
import zipfile
from pathlib import Path
from typing import Any

from . import __version__
from .database import Database
from .paths import CONFIG_DIR

PACK_FORMAT = "lvs-pack"
PACK_VERSION = 1


def select_checkpoint(run_dir: Path) -> Path:
    """Même règle que le moteur : best_model.pth, sinon le checkpoint au plus grand numéro."""
    best = run_dir / "best_model.pth"
    if best.is_file():
        return best
    others = sorted(run_dir.glob("best_model*.pth"), key=lambda p: p.stat().st_mtime)
    if others:
        return others[-1]

    def step_of(path: Path) -> int:
        match = re.search(r"checkpoint_(\d+)", path.name)
        return int(match.group(1)) if match else -1

    checkpoints = sorted(run_dir.glob("checkpoint_*.pth"), key=step_of)
    if not checkpoints:
        raise FileNotFoundError(f"Aucun checkpoint .pth dans {run_dir}")
    return checkpoints[-1]


def export_pack(run_dir: str | Path, target: str | Path, db: Database, display_name: str = "") -> Path:
    """Crée le fichier .lvspack à partir d'un dossier de run entraîné."""
    run_dir = Path(run_dir)
    config_path = run_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"config.json introuvable dans {run_dir}")
    checkpoint = select_checkpoint(run_dir)
    run_info: dict[str, Any] = {}
    if (run_dir / "lvs_run.json").is_file():
        run_info = json.loads((run_dir / "lvs_run.json").read_text(encoding="utf-8"))
    language = str(run_info.get("language") or "")
    if language not in ("afar", "somali"):
        raise ValueError("Langue du modèle inconnue (lvs_run.json manquant ou incomplet).")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    speaker = str(run_info.get("speaker") or "voix")
    manifest = {
        "format": PACK_FORMAT,
        "version": PACK_VERSION,
        "name": display_name or f"{language}-{speaker}",
        "language": language,
        "speaker": speaker,
        "engine": "coqui-vits",
        "sample_rate": int(config.get("audio", {}).get("sample_rate", 22050)),
        "checkpoint": checkpoint.name,
        "run": run_dir.name,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "studio_version": __version__,
    }
    phonetic = [
        {"word": row["word"], "replacement": row["replacement"], "origin": row["origin"]}
        for row in db.phonetic_entries(language) if row["enabled"]
    ]
    target = Path(target)
    if target.suffix.lower() != ".lvspack":
        target = target.with_suffix(".lvspack")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        archive.write(config_path, "voice/config.json")
        archive.write(checkpoint, "voice/model.pth", compress_type=zipfile.ZIP_STORED)
        archive.writestr("voice/lvs_run.json", json.dumps(run_info, ensure_ascii=False, indent=2))
        archive.write(CONFIG_DIR / "languages" / f"{language}.json", f"languages/{language}.json")
        archive.writestr("phonetic_dict.json", json.dumps(phonetic, ensure_ascii=False, indent=2))
    tmp.replace(target)
    return target
