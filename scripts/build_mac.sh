#!/usr/bin/env bash
# ==========================================================================
#  LocalVoiceStudio - compilation macOS (PyInstaller → LocalVoiceStudio.app)
#  Résultat : dist/LocalVoiceStudio-macOS/
#      LocalVoiceStudio.app, engine/, config/, scripts/, requirements-engine.txt
#  Les dossiers de travail (datasets, models…) sont créés à côté du .app.
# ==========================================================================
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
VENV="$ROOT/.venv_build"
OUT="$ROOT/dist/LocalVoiceStudio-macOS"

if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
[ -x "$VENV/bin/python" ] || uv venv "$VENV" --python 3.11
uv pip install --python "$VENV/bin/python" -r requirements-ui.txt "pyinstaller>=6.6"

"$VENV/bin/python" -m PyInstaller --noconfirm --clean LocalVoiceStudio.spec

rm -rf "$OUT"
mkdir -p "$OUT/scripts"
cp -R dist/LocalVoiceStudio.app "$OUT/"
rsync -a --exclude "__pycache__" engine "$OUT/"
rsync -a --exclude "app_config.json" config "$OUT/"
cp scripts/setup_env_mac.sh "$OUT/scripts/"
cp requirements-engine.txt README.md "$OUT/"
mkdir -p "$OUT"/{datasets,models,exports,data,logs}

echo "=== Terminé : $OUT/LocalVoiceStudio.app ==="
echo "Étape suivante : bash \"$OUT/scripts/setup_env_mac.sh\""
echo "Application non signée : au premier lancement, clic droit → Ouvrir, ou :"
echo "    xattr -dr com.apple.quarantine \"$OUT/LocalVoiceStudio.app\""
