"""Pilotage des scripts du moteur IA exécutés par l'interpréteur Python externe (runtime_cuda)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal

from .paths import BASE_DIR, ENGINE_DIR
from .settings import Settings

EVENT_PREFIX = "@@EVENT "


class EngineProcess(QObject):
    """Exécute un script de engine/ en arrière-plan sans bloquer l'interface.

    Signaux :
        event(dict)   événement structuré ``@@EVENT`` émis par le script
        line(str)     ligne de journal brute
        finished(int) code de sortie (−1 si le processus n'a pas pu démarrer)
    """

    event = Signal(dict)
    line = Signal(str)
    finished = Signal(int)

    def __init__(self, settings: Settings, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.process: QProcess | None = None
        self._buffer = ""

    # ------------------------------------------------------------------ état
    def is_running(self) -> bool:
        return self.process is not None and self.process.state() != QProcess.ProcessState.NotRunning

    def python_path(self) -> Path:
        return self.settings.runtime_python()

    def runtime_available(self) -> bool:
        return self.python_path().is_file()

    # -------------------------------------------------------------- lancement
    def start(self, script: str, args: list[str]) -> bool:
        if self.is_running():
            self.line.emit("Un traitement est déjà en cours.")
            return False
        python = self.python_path()
        if not python.is_file():
            self.line.emit(
                f"Environnement IA introuvable : {python}\n"
                "→ Lancez scripts/setup_cuda_env.bat (Windows) ou scripts/setup_env_mac.sh (macOS), "
                "ou indiquez l'interpréteur dans le Tableau de bord."
            )
            self.finished.emit(-1)
            return False
        process = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONUTF8", "1")
        env.insert("LVS_HOME", str(BASE_DIR))
        ffmpeg = str(self.settings.get("ffmpeg_path") or "").strip()
        if ffmpeg:
            env.insert("LVS_FFMPEG", ffmpeg)
        process.setProcessEnvironment(env)
        process.setWorkingDirectory(str(BASE_DIR))
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        process.readyReadStandardOutput.connect(self._read_output)
        process.finished.connect(self._on_finished)
        process.errorOccurred.connect(self._on_error)
        self.process = process
        self._buffer = ""
        script_path = ENGINE_DIR / script
        self.line.emit(f"$ {python.name} {script} {' '.join(_quote(a) for a in args)}")
        process.start(str(python), ["-u", str(script_path), *args])
        return True

    def kill(self) -> None:
        if self.is_running() and self.process is not None:
            self.process.kill()

    def terminate(self) -> None:
        if self.is_running() and self.process is not None:
            self.process.terminate()

    # ---------------------------------------------------------------- lecture
    def _read_output(self) -> None:
        if self.process is None:
            return
        chunk = bytes(self.process.readAllStandardOutput().data()).decode("utf-8", errors="replace")
        self._buffer += chunk.replace("\r\n", "\n").replace("\r", "\n")
        while "\n" in self._buffer:
            raw, self._buffer = self._buffer.split("\n", 1)
            self._handle_line(raw)

    def _handle_line(self, raw: str) -> None:
        if not raw.strip():
            return
        if raw.startswith(EVENT_PREFIX):
            try:
                payload: dict[str, Any] = json.loads(raw[len(EVENT_PREFIX):])
            except json.JSONDecodeError:
                self.line.emit(raw)
                return
            self.event.emit(payload)
            if payload.get("event") == "error":
                self.line.emit(f"ERREUR : {payload.get('message', '')}")
            return
        self.line.emit(raw)

    def _on_finished(self, code: int, _status: QProcess.ExitStatus) -> None:
        if self._buffer.strip():
            self._handle_line(self._buffer)
            self._buffer = ""
        self.finished.emit(int(code))

    def _on_error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self.line.emit("Impossible de démarrer l'interpréteur Python du moteur IA.")
            self.finished.emit(-1)


def _quote(value: str) -> str:
    return f'"{value}"' if " " in value else value


def ffmpeg_hint() -> str:
    if os.name == "nt":
        return "Relancez scripts\\setup_cuda_env.bat (télécharge FFmpeg dans tools\\ffmpeg)."
    return "macOS : brew install ffmpeg (ou relancez scripts/setup_env_mac.sh)."
