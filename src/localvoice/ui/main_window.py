"""Fenêtre principale de LocalVoiceStudio."""

from __future__ import annotations

from PySide6.QtCore import QTimer
from PySide6.QtGui import QAction, QCloseEvent
from PySide6.QtWidgets import QMainWindow, QMessageBox, QTabWidget

from .. import __version__
from ..paths import BASE_DIR
from .common import AppContext, confirm
from .dashboard_tab import DashboardTab
from .data_tab import DataTab
from .studio_tab import StudioTab
from .training_tab import TrainingTab


class MainWindow(QMainWindow):
    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self.setWindowTitle(f"LocalVoiceStudio {__version__} — Afar & Somali TTS")
        self.resize(1360, 860)

        self.tabs = QTabWidget()
        self.dashboard = DashboardTab(ctx)
        self.data = DataTab(ctx)
        self.training = TrainingTab(ctx)
        self.studio = StudioTab(ctx)
        self.tabs.addTab(self.dashboard, "Tableau de bord")
        self.tabs.addTab(self.data, "Préparation des données")
        self.tabs.addTab(self.training, "Entraînement IA")
        self.tabs.addTab(self.studio, "Studio voix off")
        self.setCentralWidget(self.tabs)

        about = QAction("À propos", self)
        about.triggered.connect(self.show_about)
        self.menuBar().addMenu("Aide").addAction(about)
        self.statusBar().showMessage(f"Dossier de travail : {BASE_DIR}")
        QTimer.singleShot(300, self.dashboard.scan)

    def show_about(self) -> None:
        QMessageBox.about(
            self,
            "À propos",
            f"<b>LocalVoiceStudio {__version__}</b><br>"
            "Préparation de données, entraînement VITS et voix off en afar et en somalien, 100 % hors ligne.<br><br>"
            f"Dossier de l'application : {BASE_DIR}",
        )

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 (API Qt)
        if self.training.engine.is_running():
            if not confirm(self, "Quitter", "Un entraînement est en cours. Le mettre en pause (checkpoint) et quitter ?"):
                event.ignore()
                return
            self.training.request_stop("pause")
            process = self.training.engine.process
            if process is not None:
                process.waitForFinished(120_000)
        self.studio.shutdown()
        self.ctx.player.stop()
        self.ctx.db.close()
        event.accept()
