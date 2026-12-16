"""Utilitaires partagés par les scripts du moteur IA.

Protocole de communication avec l'interface : chaque événement est écrit sur la
sortie standard sous la forme d'une ligne ``@@EVENT {json}``. Toutes les autres
lignes sont affichées telles quelles dans le journal de l'interface.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

EVENT_PREFIX = "@@EVENT "
ENGINE_DIR = Path(__file__).resolve().parent
BASE_DIR = ENGINE_DIR.parent

# Les consoles Windows ne sont pas toujours en UTF-8 : on force l'encodage.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass


def emit(event: str, **payload: Any) -> None:
    """Envoie un événement structuré à l'interface graphique."""
    message = {"event": event, "time": time.time(), **payload}
    sys.stdout.write(EVENT_PREFIX + json.dumps(message, ensure_ascii=False, default=str) + "\n")
    sys.stdout.flush()


def log(message: str) -> None:
    """Écrit une ligne de journal lisible."""
    sys.stdout.write(message.rstrip() + "\n")
    sys.stdout.flush()


def fail(message: str, code: int = 1, **payload: Any) -> None:
    """Signale une erreur à l'interface puis termine le processus."""
    emit("error", message=message, **payload)
    sys.exit(code)


def find_ffmpeg() -> str | None:
    """Localise FFmpeg : variable LVS_FFMPEG, dossier tools/ffmpeg, puis PATH."""
    candidates: list[Path] = []
    env_path = os.environ.get("LVS_FFMPEG")
    if env_path:
        candidates.append(Path(env_path))
    exe = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    candidates.append(BASE_DIR / "tools" / "ffmpeg" / "bin" / exe)
    candidates.append(BASE_DIR / "tools" / "ffmpeg" / exe)
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    found = shutil.which("ffmpeg")
    if found:
        return found
    for extra in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if Path(extra).is_file():
            return extra
    return None


def run_ffmpeg(args: list[str]) -> None:
    """Exécute FFmpeg et lève une erreur lisible en cas d'échec."""
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("FFmpeg introuvable. Lancez le script d'installation ou placez ffmpeg dans tools/ffmpeg/bin.")
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", *args]
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                            creationflags=creationflags, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg a échoué ({result.returncode}) : {result.stderr.strip()[-800:]}")


def select_device(preferred: str = "auto") -> str:
    """Choisit le périphérique de calcul : cuda, mps (Apple Silicon) ou cpu."""
    import torch

    if preferred not in ("auto", "cuda", "mps", "cpu"):
        preferred = "auto"
    if preferred in ("auto", "cuda") and torch.cuda.is_available():
        return "cuda"
    if preferred in ("auto", "mps") and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, data: Any) -> None:
    """Écriture atomique d'un fichier JSON (lu en parallèle par l'interface)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, path)


def load_phonetic_dictionary(db_path: str | Path | None, language: str) -> dict[str, str]:
    """Lit le dictionnaire phonétique d'une langue dans la base SQLite de l'application."""
    if not db_path or not Path(db_path).is_file():
        return {}
    import sqlite3

    connection = sqlite3.connect(str(db_path))
    try:
        rows = connection.execute(
            "SELECT word, replacement FROM phonetic_dict WHERE language = ? AND enabled = 1", (language,)
        ).fetchall()
    except sqlite3.Error:
        return {}
    finally:
        connection.close()
    return {str(word): str(replacement) for word, replacement in rows}
