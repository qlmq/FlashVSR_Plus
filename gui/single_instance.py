"""One GUI per state folder.

A second start finds the lock file held, asks the running GUI to come to the
front, and exits. The lock is per state folder, so a test GUI started with
another FLASHVSR_GUI_STATE runs alongside; FLASHVSR_GUI_MULTI_INSTANCE=1
turns the check off altogether.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QLockFile, QObject
from PySide6.QtNetwork import QLocalServer, QLocalSocket

DISABLE_VARIABLE = "FLASHVSR_GUI_MULTI_INSTANCE"
_ACTIVATE = b"activate"


def disabled() -> bool:
    return os.environ.get(DISABLE_VARIABLE, "").strip().lower() in ("1", "true", "yes", "on")


class SingleInstance(QObject):
    def __init__(self, state_dir: Path):
        super().__init__()
        state_dir.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha1(str(state_dir.resolve()).lower().encode()).hexdigest()[:12]
        self.server_name = f"FlashVSRPlus.GUI-{key}"
        self.lock = QLockFile(str(state_dir / "gui.lock"))
        self.lock.setStaleLockTime(0)  # a crashed GUI's lock is taken over by PID check
        self.server: QLocalServer | None = None

    def acquire(self) -> bool:
        """True if this is the only GUI for the folder; else ask the running
        one to come to the front and return False."""
        if self.lock.tryLock(0):
            return True
        if self.lock.error() != QLockFile.LockError.LockFailedError:
            # Not held by another GUI: the lock file cannot be written. Start
            # without the check rather than not at all.
            print(f"single instance check skipped: cannot lock {self.lock.fileName()}",
                  file=sys.stderr)
            return True
        if sys.platform == "win32":
            # Let the running GUI take the foreground (Windows allows that
            # only to the process the user started last, or one it permits).
            import ctypes

            try:
                ctypes.windll.user32.AllowSetForegroundWindow(-1)  # ASFW_ANY
            except (AttributeError, OSError):
                pass
        socket = QLocalSocket()
        socket.connectToServer(self.server_name)
        if socket.waitForConnected(1000):
            socket.write(_ACTIVATE)
            socket.waitForBytesWritten(1000)
            socket.disconnectFromServer()
        return False

    def listen(self, on_activate: Callable[[], None]) -> None:
        """Bring the window up when another start asks for it."""
        QLocalServer.removeServer(self.server_name)
        self.server = QLocalServer(self)
        if not self.server.listen(self.server_name):
            return

        def connection() -> None:
            socket = self.server.nextPendingConnection()
            if socket is None:
                return

            def read() -> None:
                if bytes(socket.readAll()).startswith(_ACTIVATE):
                    on_activate()
                socket.disconnectFromServer()

            socket.readyRead.connect(read)
            socket.disconnected.connect(socket.deleteLater)

        self.server.newConnection.connect(connection)

    def release(self) -> None:
        if self.server is not None:
            self.server.close()
        self.lock.unlock()
