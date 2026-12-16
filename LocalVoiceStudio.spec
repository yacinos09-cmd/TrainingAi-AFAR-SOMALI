# -*- mode: python ; coding: utf-8 -*-
# Fichier PyInstaller pour LocalVoiceStudio (Windows .exe en --onedir, macOS .app).
# Usage : pyinstaller --noconfirm --clean LocalVoiceStudio.spec
#
# Seule l'interface (PySide6 + SQLite) est compilée. Le moteur IA (engine/), la
# configuration (config/) et l'environnement PyTorch (runtime_cuda/) restent à
# côté de l'exécutable : ils sont copiés par scripts/build_exe.bat et build_mac.sh.

import sys
from pathlib import Path

ROOT = Path(SPECPATH)
APP_NAME = "LocalVoiceStudio"

a = Analysis(
    [str(ROOT / "src" / "main.py")],
    pathex=[str(ROOT / "src")],
    binaries=[],
    datas=[],
    hiddenimports=[
        "localvoice",
        "localvoice.ui",
        "localvoice.ui.main_window",
        "PySide6.QtCharts",
        "PySide6.QtMultimedia",
        # Modules de la bibliothèque standard utilisés par engine/textproc.py, importé à l'exécution
        "unicodedata",
        "dataclasses",
        "wave",
        "csv",
        "sqlite3",
        "docx",
        "pypdf",
    ],
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        # L'IA tourne dans runtime_cuda/ : on exclut tout ce qui alourdirait l'exécutable.
        "torch", "torchaudio", "TTS", "trainer", "numpy", "scipy", "librosa", "numba",
        "matplotlib", "pandas", "tkinter", "IPython", "jupyter",
        "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.Qt3DCore", "PySide6.QtQuick3D",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name=APP_NAME,
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name=f"{APP_NAME}.app",
        icon=None,
        bundle_identifier="org.localvoicestudio.app",
        info_plist={
            "CFBundleDisplayName": "LocalVoiceStudio",
            "CFBundleShortVersionString": "1.0.0",
            "NSHighResolutionCapable": True,
            "NSMicrophoneUsageDescription": "LocalVoiceStudio enregistre votre voix pour créer un dataset d'entraînement.",
        },
    )
