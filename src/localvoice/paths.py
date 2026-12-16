"""Résolution des dossiers de l'application (mode source, .exe PyInstaller ou .app macOS).

Tous les dossiers lourds (datasets, modèles, runtime IA, exports) restent en dehors
de l'exécutable, à côté de celui-ci :

    LocalVoiceStudio/               (ou le dossier qui contient LocalVoiceStudio.app)
    ├── LocalVoiceStudio.exe
    ├── engine/        scripts du moteur IA (exécutés par le runtime externe)
    ├── config/        réglages, langues, préréglages VRAM
    ├── runtime_cuda/  environnement Python + PyTorch (CUDA ou MPS)
    ├── tools/ffmpeg/  FFmpeg (facultatif si présent dans le PATH)
    ├── datasets/  models/  exports/  data/  logs/
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _detect_base_dir() -> Path:
    override = os.environ.get("LVS_HOME")
    if override:
        return Path(override).resolve()
    if getattr(sys, "frozen", False):
        exe = Path(sys.executable).resolve()
        # macOS : …/LocalVoiceStudio.app/Contents/MacOS/LocalVoiceStudio → dossier contenant le .app
        for parent in exe.parents:
            if parent.suffix == ".app":
                return parent.parent
        return exe.parent
    # Mode source : src/localvoice/paths.py → racine du dépôt
    return Path(__file__).resolve().parents[2]


BASE_DIR: Path = _detect_base_dir()
ENGINE_DIR: Path = BASE_DIR / "engine"
CONFIG_DIR: Path = BASE_DIR / "config"
DATASETS_DIR: Path = BASE_DIR / "datasets"
WORK_DIR: Path = DATASETS_DIR / "_work"
MODELS_DIR: Path = BASE_DIR / "models"
EXPORTS_DIR: Path = BASE_DIR / "exports"
DATA_DIR: Path = BASE_DIR / "data"
LOGS_DIR: Path = BASE_DIR / "logs"
RUNTIME_DIR: Path = BASE_DIR / "runtime_cuda"
DB_PATH: Path = DATA_DIR / "localvoice.db"
SETTINGS_PATH: Path = CONFIG_DIR / "app_config.json"


def ensure_directories() -> None:
    for directory in (CONFIG_DIR, DATASETS_DIR, WORK_DIR, MODELS_DIR, EXPORTS_DIR, DATA_DIR, LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def default_runtime_python() -> Path:
    """Interpréteur Python de l'environnement IA externe."""
    if os.name == "nt":
        return RUNTIME_DIR / "Scripts" / "python.exe"
    return RUNTIME_DIR / "bin" / "python"


def engine_importable() -> None:
    """Rend engine/textproc.py importable depuis l'interface (module 100 % bibliothèque standard)."""
    path = str(ENGINE_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)
