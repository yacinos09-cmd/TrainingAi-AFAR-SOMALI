"""Enregistrement direct au microphone (WAV PCM 16 bits) avec vumètre."""

from __future__ import annotations

import array
import math
import time
import wave
from pathlib import Path

from PySide6.QtCore import QIODevice, QTimer, Signal
from PySide6.QtMultimedia import QAudioFormat, QAudioSource, QMediaDevices
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QProgressBar, QPushButton, QWidget


class MicRecorder(QWidget):
    """Widget « Enregistrer / Arrêter » : émet ``recorded(path)`` à la fin d'une prise."""

    recorded = Signal(str)

    def __init__(self, output_dir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.output_dir = output_dir
        self.source: QAudioSource | None = None
        self.device_io: QIODevice | None = None
        self.buffer = bytearray()
        self.format = QAudioFormat()
        self.started_at = 0.0
        self.prefix = "prise"

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.devices = QComboBox()
        for device in QMediaDevices.audioInputs():
            self.devices.addItem(device.description(), device)
        default = QMediaDevices.defaultAudioInput()
        index = self.devices.findText(default.description())
        if index >= 0:
            self.devices.setCurrentIndex(index)
        self.button = QPushButton("● Enregistrer")
        self.button.clicked.connect(self.toggle)
        self.level = QProgressBar()
        self.level.setRange(0, 100)
        self.level.setTextVisible(False)
        self.level.setMaximumWidth(160)
        self.timer_label = QLabel("00:00")
        layout.addWidget(QLabel("Micro :"))
        layout.addWidget(self.devices, 1)
        layout.addWidget(self.button)
        layout.addWidget(self.level)
        layout.addWidget(self.timer_label)
        self.clock = QTimer(self)
        self.clock.setInterval(250)
        self.clock.timeout.connect(self._tick)
        if self.devices.count() == 0:
            self.button.setEnabled(False)
            self.button.setText("Aucun micro détecté")

    def set_prefix(self, prefix: str) -> None:
        self.prefix = prefix or "prise"

    def is_recording(self) -> bool:
        return self.source is not None

    def toggle(self) -> None:
        if self.is_recording():
            self.stop()
        else:
            self.start()

    def start(self) -> None:
        device = self.devices.currentData()
        if device is None:
            return
        fmt = QAudioFormat()
        fmt.setSampleRate(48000)
        fmt.setChannelCount(1)
        fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
        if not device.isFormatSupported(fmt):
            fmt = device.preferredFormat()
            fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
        self.format = fmt
        self.buffer = bytearray()
        self.source = QAudioSource(device, fmt, self)
        self.device_io = self.source.start()
        if self.device_io is None:
            self.source = None
            return
        self.device_io.readyRead.connect(self._read)
        self.started_at = time.time()
        self.clock.start()
        self.button.setText("■ Arrêter")
        self.devices.setEnabled(False)

    def _read(self) -> None:
        if self.device_io is None:
            return
        data = bytes(self.device_io.readAll().data())
        if not data:
            return
        self.buffer.extend(data)
        samples = array.array("h")
        usable = len(data) - (len(data) % 2)
        samples.frombytes(data[:usable])
        if samples:
            rms = math.sqrt(sum(s * s for s in samples[:: max(1, len(samples) // 512)]) /
                            max(1, len(samples[:: max(1, len(samples) // 512)])))
            db = 20 * math.log10(max(rms, 1.0) / 32768.0)
            self.level.setValue(int(max(0.0, min(100.0, (db + 60) * 100 / 60))))

    def _tick(self) -> None:
        elapsed = int(time.time() - self.started_at)
        self.timer_label.setText(f"{elapsed // 60:02d}:{elapsed % 60:02d}")

    def stop(self) -> None:
        if self.source is None:
            return
        self._read()
        self.source.stop()
        self.source = None
        self.device_io = None
        self.clock.stop()
        self.level.setValue(0)
        self.button.setText("● Enregistrer")
        self.devices.setEnabled(True)
        if not self.buffer:
            return
        channels = max(1, self.format.channelCount())
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / f"{self.prefix}_{time.strftime('%Y%m%d_%H%M%S')}.wav"
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(channels)
            handle.setsampwidth(2)
            handle.setframerate(self.format.sampleRate())
            handle.writeframes(bytes(self.buffer))
        self.buffer = bytearray()
        self.recorded.emit(str(path))
