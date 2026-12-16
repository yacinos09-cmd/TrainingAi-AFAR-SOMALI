@echo off
REM ==========================================================================
REM  LocalVoiceStudio - installation de l'environnement IA externe (Windows)
REM  Cree runtime_cuda\ (Python 3.11 + PyTorch CUDA + Coqui TTS + Silero VAD)
REM  et telecharge FFmpeg dans tools\ffmpeg\bin.
REM
REM  A lancer depuis le dossier de l'application (ou du depot) :
REM      scripts\setup_cuda_env.bat
REM  Options :
REM      scripts\setup_cuda_env.bat cu126   (autre version CUDA de PyTorch)
REM      scripts\setup_cuda_env.bat cpu     (sans GPU NVIDIA)
REM ==========================================================================
setlocal EnableExtensions
chcp 65001 >nul

cd /d "%~dp0.."
set "ROOT=%CD%"
set "PY_VERSION=3.11"
set "TORCH_VERSION=2.8.0"
set "CUDA_TAG=cu128"
if not "%~1"=="" set "CUDA_TAG=%~1"
set "RUNTIME=%ROOT%\runtime_cuda"
set "PY=%RUNTIME%\Scripts\python.exe"

echo.
echo === LocalVoiceStudio : installation du moteur IA ===
echo Dossier         : %ROOT%
echo PyTorch         : %TORCH_VERSION% (%CUDA_TAG%)
echo.

if not exist "%ROOT%\requirements-engine.txt" (
    echo [ERREUR] requirements-engine.txt introuvable dans %ROOT%
    (echo. & echo === Echec de l'installation, voir les messages ci-dessus. === & pause & exit /b 1)
)

REM --- 1. Pilote NVIDIA ----------------------------------------------------
where nvidia-smi >nul 2>nul
if errorlevel 1 (
    echo [ATTENTION] nvidia-smi introuvable : pilote NVIDIA absent ou GPU non NVIDIA.
    echo             L'entrainement fonctionnera sur CPU, mais tres lentement.
) else (
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
)

REM --- 2. uv (gestionnaire Python rapide) -----------------------------------
where uv >nul 2>nul
if errorlevel 1 (
    echo Installation de uv...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
)
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"
where uv >nul 2>nul
if errorlevel 1 (
    echo [ERREUR] uv n'a pas pu etre installe. Voir https://docs.astral.sh/uv/
    (echo. & echo === Echec de l'installation, voir les messages ci-dessus. === & pause & exit /b 1)
)

REM --- 3. Python 3.11 + environnement virtuel ------------------------------
uv python install %PY_VERSION%
if errorlevel 1 (echo. & echo === Echec de l'installation, voir les messages ci-dessus. === & pause & exit /b 1)
if not exist "%PY%" (
    uv venv "%RUNTIME%" --python %PY_VERSION%
    if errorlevel 1 (echo. & echo === Echec de l'installation, voir les messages ci-dessus. === & pause & exit /b 1)
)

REM --- 4. PyTorch (CUDA) ---------------------------------------------------
echo.
echo Installation de PyTorch %TORCH_VERSION% (%CUDA_TAG%) - plusieurs Go a telecharger...
uv pip install --python "%PY%" "torch==%TORCH_VERSION%" "torchaudio==%TORCH_VERSION%" --index-url https://download.pytorch.org/whl/%CUDA_TAG%
if errorlevel 1 (echo. & echo === Echec de l'installation, voir les messages ci-dessus. === & pause & exit /b 1)

REM --- 5. Coqui TTS, Silero VAD, FastAPI... -------------------------------
echo.
echo Installation des modules IA...
uv pip install --python "%PY%" -r "%ROOT%\requirements-engine.txt"
if errorlevel 1 (echo. & echo === Echec de l'installation, voir les messages ci-dessus. === & pause & exit /b 1)

REM --- 6. FFmpeg ----------------------------------------------------------
if exist "%ROOT%\tools\ffmpeg\bin\ffmpeg.exe" (
    echo FFmpeg deja present.
) else (
    echo.
    echo Telechargement de FFmpeg ^(gyan.dev, build essentials^)...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $zip=Join-Path $env:TEMP 'lvs_ffmpeg.zip'; $dir=Join-Path $env:TEMP 'lvs_ffmpeg'; Invoke-WebRequest -Uri 'https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip' -OutFile $zip; if (Test-Path $dir) { Remove-Item $dir -Recurse -Force }; Expand-Archive -Path $zip -DestinationPath $dir; $bin=(Get-ChildItem $dir -Recurse -Filter ffmpeg.exe | Select-Object -First 1).Directory.FullName; New-Item -ItemType Directory -Force -Path 'tools\ffmpeg\bin' | Out-Null; Copy-Item (Join-Path $bin '*') 'tools\ffmpeg\bin' -Force; Remove-Item $zip -Force; Remove-Item $dir -Recurse -Force"
    if errorlevel 1 (
        echo [ATTENTION] Echec du telechargement de FFmpeg. Installez-le manuellement :
        echo             winget install Gyan.FFmpeg   ou copiez ffmpeg.exe dans tools\ffmpeg\bin
    )
)

REM --- 7. Pre-telechargement de Silero VAD + verification -------------------
echo.
echo Verification de l'installation...
"%PY%" -c "import torch, TTS, silero_vad; from silero_vad import load_silero_vad; load_silero_vad(); print('torch', torch.__version__, '| CUDA disponible :', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'pas de GPU'); print('Coqui TTS', TTS.__version__)"
if errorlevel 1 (echo. & echo === Echec de l'installation, voir les messages ci-dessus. === & pause & exit /b 1)
"%PY%" "%ROOT%\engine\sysinfo.py"

echo.
echo === Installation terminee. Lancez LocalVoiceStudio.exe ===
endlocal
pause
exit /b 0
