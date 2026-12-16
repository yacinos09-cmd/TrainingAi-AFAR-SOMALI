@echo off
REM ==========================================================================
REM  LocalVoiceStudio - compilation Windows (PyInstaller --onedir)
REM  Resultat : dist\LocalVoiceStudio\
REM      LocalVoiceStudio.exe, _internal\, engine\, config\, scripts\,
REM      requirements-engine.txt  (+ runtime_cuda\ et tools\ s'ils existent)
REM ==========================================================================
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0.."
set "ROOT=%CD%"
set "VENV=%ROOT%\.venv_build"
set "BPY=%VENV%\Scripts\python.exe"
set "DIST=%ROOT%\dist\LocalVoiceStudio"

where uv >nul 2>nul
if errorlevel 1 (
    echo Installation de uv...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
)
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"

if not exist "%BPY%" (
    uv venv "%VENV%" --python 3.11
    if errorlevel 1 (echo === Echec de la compilation === & exit /b 1)
)
uv pip install --python "%BPY%" -r "%ROOT%\requirements-ui.txt" "pyinstaller>=6.6"
if errorlevel 1 (echo === Echec de la compilation === & exit /b 1)

echo.
echo === Compilation de l'interface ===
"%BPY%" -m PyInstaller --noconfirm --clean "%ROOT%\LocalVoiceStudio.spec"
if errorlevel 1 (echo === Echec de la compilation === & exit /b 1)

echo.
echo === Copie du moteur IA et de la configuration a cote de l'exe ===
robocopy "%ROOT%\engine" "%DIST%\engine" /E /XD __pycache__ /NFL /NDL /NJH /NJS >nul
robocopy "%ROOT%\config" "%DIST%\config" /E /XF app_config.json /NFL /NDL /NJH /NJS >nul
robocopy "%ROOT%\scripts" "%DIST%\scripts" setup_cuda_env.bat /NFL /NDL /NJH /NJS >nul
copy /Y "%ROOT%\requirements-engine.txt" "%DIST%\" >nul
copy /Y "%ROOT%\README.md" "%DIST%\" >nul
for %%D in (datasets models exports data logs) do if not exist "%DIST%\%%D" mkdir "%DIST%\%%D"

REM Reutilise l'environnement IA et FFmpeg deja installes dans le depot (facultatif).
if exist "%ROOT%\tools\ffmpeg\bin\ffmpeg.exe" robocopy "%ROOT%\tools" "%DIST%\tools" /E /NFL /NDL /NJH /NJS >nul
if exist "%ROOT%\runtime_cuda\Scripts\python.exe" (
    echo Remarque : runtime_cuda\ n'est pas copie ^(plusieurs Go^). Lancez scripts\setup_cuda_env.bat
    echo            dans %DIST% ou indiquez le chemin de l'interpreteur dans le Tableau de bord.
)

echo.
echo === Termine : %DIST%\LocalVoiceStudio.exe ===
echo Etape suivante sur le PC cible : %DIST%\scripts\setup_cuda_env.bat
endlocal
exit /b 0
