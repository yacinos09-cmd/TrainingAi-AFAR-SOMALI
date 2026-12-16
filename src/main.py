"""Point d'entrée de LocalVoiceStudio (mode source et exécutable compilé).

Lancement en mode développement :
    python src/main.py
"""

from __future__ import annotations

import logging
import sys
import traceback
from pathlib import Path

# Permet « python src/main.py » sans installation du paquet.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from localvoice import __version__  # noqa: E402
from localvoice.database import Database  # noqa: E402
from localvoice.paths import DB_PATH, LOGS_DIR, ensure_directories  # noqa: E402
from localvoice.settings import Settings  # noqa: E402
from localvoice.ui.common import AppContext  # noqa: E402
from localvoice.ui.main_window import MainWindow  # noqa: E402


def install_exception_hook() -> None:
    """Journalise les erreurs non gérées et les affiche au lieu de fermer l'application."""

    def hook(exc_type: type[BaseException], exc: BaseException, tb: object) -> None:
        text = "".join(traceback.format_exception(exc_type, exc, tb))  # type: ignore[arg-type]
        logging.getLogger("localvoice").error(text)
        if QApplication.instance() is not None:
            QMessageBox.critical(None, "Erreur inattendue", f"{exc}\n\nDétails dans logs/localvoice.log")

    sys.excepthook = hook


def main() -> int:
    ensure_directories()
    logging.basicConfig(
        filename=str(LOGS_DIR / "localvoice.log"),
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        encoding="utf-8",
    )
    install_exception_hook()
    app = QApplication(sys.argv)
    app.setApplicationName("LocalVoiceStudio")
    app.setApplicationVersion(__version__)
    app.setOrganizationName("LocalVoiceStudio")
    app.setStyle("Fusion")
    settings = Settings()
    db = Database(DB_PATH)
    ctx = AppContext(settings, db)
    window = MainWindow(ctx)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
