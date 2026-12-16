#!/usr/bin/env bash
# ==========================================================================
#  LocalVoiceStudio - installation de l'environnement IA externe (macOS)
#  Crée runtime_cuda/ (Python 3.11 + PyTorch avec accélération Apple MPS
#  + Coqui TTS + Silero VAD) et vérifie FFmpeg.
#
#  Usage (depuis le dossier de l'application ou du dépôt) :
#      bash scripts/setup_env_mac.sh
#  Remarque : CUDA n'existe pas sur Mac. Les Mac Apple Silicon (M1-M4) utilisent
#  MPS ; l'entraînement reste nettement plus lent qu'avec un GPU NVIDIA.
# ==========================================================================
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
PY_VERSION="3.11"
RUNTIME="$ROOT/runtime_cuda"
PY="$RUNTIME/bin/python"
ARCH="$(uname -m)"

echo "=== LocalVoiceStudio : installation du moteur IA (macOS $ARCH) ==="

if ! command -v uv >/dev/null 2>&1; then
    echo "Installation de uv…"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

uv python install "$PY_VERSION"
[ -x "$PY" ] || uv venv "$RUNTIME" --python "$PY_VERSION"

if [ "$ARCH" = "arm64" ]; then
    echo "PyTorch 2.8.0 (Apple Silicon / MPS)…"
    uv pip install --python "$PY" "torch==2.8.0" "torchaudio==2.8.0"
else
    # PyTorch ne publie plus de versions récentes pour les Mac Intel : dernière version disponible.
    echo "Mac Intel détecté : PyTorch 2.2.2 (CPU uniquement)."
    uv pip install --python "$PY" "torch==2.2.2" "torchaudio==2.2.2" "numpy<2"
fi

uv pip install --python "$PY" -r "$ROOT/requirements-engine.txt"

if ! command -v ffmpeg >/dev/null 2>&1 && [ ! -x "$ROOT/tools/ffmpeg/bin/ffmpeg" ]; then
    if command -v brew >/dev/null 2>&1; then
        echo "Installation de FFmpeg via Homebrew…"
        brew install ffmpeg
    else
        echo "[ATTENTION] FFmpeg introuvable. Installez Homebrew (https://brew.sh) puis : brew install ffmpeg"
    fi
fi

"$PY" -c "import torch, TTS; from silero_vad import load_silero_vad; load_silero_vad(); print('torch', torch.__version__, '| MPS :', torch.backends.mps.is_available(), '| Coqui TTS', TTS.__version__)"
"$PY" "$ROOT/engine/sysinfo.py"
echo "=== Installation terminée. Ouvrez LocalVoiceStudio.app ==="
