"""Start the GUI:  python -m gui   (from the repository root, in the venv).

Also runs under pythonw.exe (no console; make-shortcut.bat creates a shortcut
that starts it that way): uncaught errors are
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


def _activate_venv() -> None:
    """What activating the venv does, for a start from a shortcut to its
    pythonw.exe: VIRTUAL_ENV and its Scripts folder first in PATH (jobs and
    the DLLs they load inherit them)."""
    if sys.prefix == sys.base_prefix:
        return
    os.environ.setdefault("VIRTUAL_ENV", sys.prefix)
    scripts = str(Path(sys.executable).resolve().parent)
    paths = os.environ.get("PATH", "").split(os.pathsep)
    if not any(os.path.normcase(p) == os.path.normcase(scripts) for p in paths):
        os.environ["PATH"] = os.pathsep.join([scripts] + paths)


_activate_venv()
# Before gui.jobs reads FLASHVSR_GUI_STATE; jobs inherit the variables.
_load_project_env()

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from gui import i18n  # noqa: E402
from gui.i18n import tr  # noqa: E402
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
            QMessageBox.critical(None, tr("FlashVSR+ GUI error"),
                                 tr("An unexpected error occurred.") + "\n"
                                 + tr("Logged to: {path}").format(path=ERROR_LOG) + f"\n\n{value}")

    sys.excepthook = handle


ICON = Path(__file__).resolve().parent / "assets" / "icon.ico"


def main() -> int:
    _install_error_handler()
    if sys.platform == "win32":
        # Own taskbar entry and icon instead of python(w).exe's.
        import ctypes

        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("FlashVSRPlus.GUI")
        except (AttributeError, OSError):
            pass
    app = QApplication(sys.argv)
    from gui import single_instance

    instance = None
    if not single_instance.disabled():
        instance = single_instance.SingleInstance(STATE_DIR)
        if not instance.acquire():
            return 0  # the running GUI comes to the front instead
    app.setStyle("Fusion")
    from PySide6.QtGui import QIcon

    app.setWindowIcon(QIcon(str(ICON)))
    from gui import theme

    theme.apply_accent(theme.saved_accent(STATE_DIR))
    problem = i18n.load(i18n.saved_language(STATE_DIR))
    window = MainWindow()
    if problem:
        window.log_event("error", f"Cannot read the translation: {problem}")
    window.show()
    if instance is not None:
        instance.listen(window.bring_to_front)
    try:
        return app.exec()
    finally:
        if instance is not None:
            instance.release()


if __name__ == "__main__":
    sys.exit(main())
