"""Diagnostic matériel : GPU (CUDA / Apple MPS), versions, FFmpeg et dépendances.

Usage : python engine/sysinfo.py  → émet un événement ``sysinfo`` (JSON).
"""

from __future__ import annotations

import importlib
import platform
import subprocess
import sys

from common import emit, find_ffmpeg


def _module_version(name: str) -> str | None:
    try:
        module = importlib.import_module(name)
    except Exception:  # noqa: BLE001 - toute erreur d'import signifie « absent »
        return None
    return str(getattr(module, "__version__", "installé"))


def collect() -> dict[str, object]:
    info: dict[str, object] = {
        "python": sys.version.split()[0],
        "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "torch": None,
        "cuda_available": False,
        "cuda_version": None,
        "cudnn_version": None,
        "mps_available": False,
        "gpus": [],
        "recommended_device": "cpu",
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = torch.version.cuda
        if torch.backends.cudnn.is_available():
            info["cudnn_version"] = torch.backends.cudnn.version()
        gpus = []
        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                free, total = torch.cuda.mem_get_info(index)
                gpus.append({
                    "index": index,
                    "name": props.name,
                    "total_vram_gb": round(total / 1024**3, 2),
                    "free_vram_gb": round(free / 1024**3, 2),
                    "compute_capability": f"{props.major}.{props.minor}",
                    "bf16": bool(torch.cuda.is_bf16_supported()),
                })
            info["recommended_device"] = "cuda"
        mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        info["mps_available"] = mps
        if mps and not gpus:
            info["recommended_device"] = "mps"
            gpus.append({"index": 0, "name": "Apple Silicon (MPS)", "total_vram_gb": None,
                         "free_vram_gb": None, "compute_capability": None, "bf16": False})
        info["gpus"] = gpus
    except Exception as exc:  # noqa: BLE001
        info["torch_error"] = str(exc)

    ffmpeg = find_ffmpeg()
    info["ffmpeg_path"] = ffmpeg
    info["ffmpeg_version"] = None
    if ffmpeg:
        try:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            out = subprocess.run([ffmpeg, "-version"], capture_output=True, text=True, timeout=15,
                                 creationflags=creationflags, check=False).stdout
            info["ffmpeg_version"] = out.splitlines()[0] if out else "inconnue"
        except (OSError, subprocess.SubprocessError) as exc:
            info["ffmpeg_version"] = f"erreur : {exc}"

    info["packages"] = {
        name: _module_version(name)
        for name in ("torchaudio", "TTS", "trainer", "silero_vad", "soundfile", "numpy", "fastapi", "uvicorn")
    }
    return info


if __name__ == "__main__":
    emit("sysinfo", info=collect())
