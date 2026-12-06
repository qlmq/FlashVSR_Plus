"""Start the GUI:  python -m gui   (from the repository root, in the venv).

Also runs under pythonw.exe (no console, see run-gui.vbs): uncaught errors are
then appended to gui/state/gui-error.log and shown in a message box.
"""

import os
import sys
import traceback
from datetime import datetime
from pathlib import Path


def _load_project_env() -> None:
    """Same as inference.project_env.load_project_env (kept separate so the
    GUI does not import the inference package and PyTorch)."""
    try:
        from dotenv import dotenv_values
    except ImportError:
        return
    path = Path(__file__).resolve().parents[1] / ".env"
    if not path.is_file():
        return
    for key, value in dotenv_values(path, encoding="utf-8-sig").items():
        if value is not None:  # the file wins, as TEMP / TMP are always set
            os.environ[key] = os.path.expandvars(value)


# Before gui.jobs reads FLASHVSR_GUI_STATE; jobs inherit the variables.
_load_project_env()

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from gui.jobs import STATE_DIR  # noqa: E402
from gui.main_window import MainWindow  # noqa: E402

ERROR_LOG = STATE_DIR / "gui-error.log"


def _install_error_handler() -> None:
    if sys.stdout is None:  # pythonw: printing would raise
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    def handle(kind, value, tb):
        text = "".join(traceback.format_exception(kind, value, tb))
        try:
            STATE_DIR.mkdir(parents=True, exist_ok=True)
            with open(ERROR_LOG, "a", encoding="utf-8") as log:
                log.write(f"--- {datetime.now():%Y-%m-%d %H:%M:%S}\n{text}\n")
        except OSError:
            pass
        sys.__stderr__ and sys.__stderr__.write(text)
        if QApplication.instance() is not None:
            QMessageBox.critical(None, "FlashVSR+ GUI エラー",
                                 f"予期しないエラーが発生しました。\n記録先: {ERROR_LOG}\n\n{value}")

    sys.excepthook = handle


def main() -> int:
    _install_error_handler()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
