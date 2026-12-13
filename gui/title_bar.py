"""Title bar that holds the menu and the toolbar (Windows).

The window keeps its native frame styles (so resizing from the edges, moving
and Aero Snap, the Windows 11 snap layouts on the maximize button, the drop
shadow, the minimize / maximize animations and the Alt+Space menu still come
from Windows), but its non-client area is removed (WM_NCCALCSIZE) and the
window answers WM_NCHITTEST itself: resize edges, the caption (empty parts of
the title bar) and the maximize button. Everything in the title bar is drawn
by Qt.

Used on Windows unless FLASHVSR_GUI_NATIVE_FRAME=1 (then, and on other
systems, the menu and toolbar sit under a normal title bar).
"""

from __future__ import annotations

import ctypes
import os
import sys
from ctypes import wintypes

from PySide6.QtCore import QEvent, QPoint, QRect, Qt, QTimer
from PySide6.QtGui import QCursor, QFontDatabase, QGuiApplication
from PySide6.QtWidgets import QHBoxLayout, QLabel, QToolBar, QToolButton, QWidget

TITLE_HEIGHT = 36
RESIZE_BORDER = 6       # logical pixels inside the window edge that resize it

# Win32 constants
GWL_STYLE = -16
WS_CAPTION, WS_THICKFRAME, WS_SYSMENU = 0x00C00000, 0x00040000, 0x00080000
WS_MINIMIZEBOX, WS_MAXIMIZEBOX = 0x00020000, 0x00010000
SWP_FLAGS = 0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0020   # NOSIZE NOMOVE NOZORDER NOACTIVATE FRAMECHANGED
WM_MOUSEMOVE, WM_NCCALCSIZE, WM_NCHITTEST = 0x0200, 0x0083, 0x0084
WM_NCMOUSEMOVE, WM_NCLBUTTONDOWN, WM_NCLBUTTONUP, WM_NCLBUTTONDBLCLK = 0x00A0, 0x00A1, 0x00A2, 0x00A3
HTCLIENT, HTCAPTION, HTMAXBUTTON = 1, 2, 9
HTLEFT, HTRIGHT, HTTOP, HTTOPLEFT, HTTOPRIGHT = 10, 11, 12, 13, 14
HTBOTTOM, HTBOTTOMLEFT, HTBOTTOMRIGHT = 15, 16, 17
SM_CXSIZEFRAME, SM_CYSIZEFRAME, SM_CXPADDEDBORDER = 32, 33, 92
DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND = 33, 2


def custom_frame_wanted() -> bool:
    return (sys.platform == "win32" and QGuiApplication.platformName() == "windows"
            and os.environ.get("FLASHVSR_GUI_NATIVE_FRAME") != "1")


class _Margins(ctypes.Structure):
    _fields_ = [("left", ctypes.c_int), ("right", ctypes.c_int),
                ("top", ctypes.c_int), ("bottom", ctypes.c_int)]


class _NcCalcSizeParams(ctypes.Structure):
    _fields_ = [("rgrc", wintypes.RECT * 3), ("lppos", ctypes.c_void_p)]


def _icon_font() -> str | None:
    families = set(QFontDatabase.families())
    return next((f for f in ("Segoe Fluent Icons", "Segoe MDL2 Assets") if f in families), None)


class CaptionButton(QToolButton):
    """Minimize / maximize / close button drawn in the Windows style."""

    def __init__(self, glyph: str, fallback: str, close: bool, parent: QWidget,
                 glyph_px: int = 10):
        super().__init__(parent)
        self._font = _icon_font()
        self.set_glyph(glyph, fallback)
        self.setFixedSize(46, TITLE_HEIGHT)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAutoRaise(True)
        hover = "#c42b1c" if close else "rgba(0, 0, 0, 0.09)"
        pressed = "#b0281a" if close else "rgba(0, 0, 0, 0.16)"
        text = "color: white;" if close else ""
        family = f"font-family: '{self._font}'; font-size: {glyph_px}px;" if self._font else ""
        self.setStyleSheet(
            f"QToolButton {{ border: none; background: transparent; {family} }}"
            f"QToolButton:hover, QToolButton[hot=\"true\"] {{ background: {hover}; {text} }}"
            f"QToolButton:pressed, QToolButton[down=\"true\"] {{ background: {pressed}; {text} }}")

    def set_glyph(self, glyph: str, fallback: str) -> None:
        self.setText(glyph if self._font else fallback)

    def set_state(self, name: str, value: bool) -> None:
        """Hover / pressed state for the maximize button, whose mouse input
        Windows keeps (it is reported as HTMAXBUTTON for the snap layouts)."""
        if bool(self.property(name)) != value:
            self.setProperty(name, value)
            self.style().unpolish(self)
            self.style().polish(self)


class TitleBar(QWidget):
    """App name, then the given toolbar, then the preferences and caption buttons."""

    def __init__(self, window: QWidget, toolbar: QToolBar):
        super().__init__(window)
        self.window_ = window
        self.setFixedHeight(TITLE_HEIGHT)
        self.setAutoFillBackground(True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 0, 0, 0)
        layout.setSpacing(6)
        icon = QLabel(self)
        icon.setPixmap(window.windowIcon().pixmap(18, 18))
        layout.addWidget(icon)
        self.title = QLabel(window.windowTitle(), self)
        self.title.setStyleSheet("font-weight: bold;")
        layout.addWidget(self.title)
        toolbar.setStyleSheet("QToolBar { background: transparent; border: none; }")
        layout.addWidget(toolbar, 1)
        self.prefs_button = CaptionButton("\uE713", "⚙", False, self, 14)  # gear
        self.min_button = CaptionButton("\uE921", "—", False, self)
        self.max_button = CaptionButton("\uE922", "□", False, self)
        self.close_button = CaptionButton("\uE8BB", "✕", True, self)
        for button in (self.prefs_button, self.min_button, self.max_button, self.close_button):
            layout.addWidget(button)
        self.min_button.clicked.connect(window.showMinimized)
        self.max_button.clicked.connect(self.toggle_maximized)
        self.close_button.clicked.connect(window.close)
        window.installEventFilter(self)
        self._update_state()

    def toggle_maximized(self) -> None:
        if self.window_.isMaximized():
            self.window_.showNormal()
        else:
            self.window_.showMaximized()

    def eventFilter(self, watched, event) -> bool:
        if watched is self.window_ and event.type() in (
                QEvent.Type.WindowStateChange, QEvent.Type.ActivationChange,
                QEvent.Type.WindowTitleChange):
            self._update_state()
        return False

    def _update_state(self) -> None:
        maximized = self.window_.isMaximized()
        self.max_button.set_glyph("\uE923" if maximized else "\uE922", "❐" if maximized else "□")
        self.title.setText(self.window_.windowTitle())
        self.title.setEnabled(self.window_.isActiveWindow())

    def is_caption(self, point: QPoint) -> bool:
        """Whether a point (title bar coordinates) is a place to drag the window
        by: empty space and labels, not buttons, menus or combo boxes. Nor
        labels with a tooltip: Qt gets no mouse moves over a caption, so it
        would never show (the job counts with the time left)."""
        child = self.childAt(point)
        if child is not None and child.toolTip():
            return False
        return child is None or type(child) in (QWidget, QLabel) or isinstance(child, QToolBar)


class WindowsFrame:
    """Native frame handling for a window with a TitleBar (see the module docstring)."""

    def __init__(self, window: QWidget, title_bar: TitleBar):
        self.window = window
        self.title_bar = title_bar
        self._user32 = ctypes.windll.user32
        self._user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
        self._user32.SetWindowLongPtrW.argtypes = (wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t)
        self._hover = QTimer(window, interval=100)
        self._hover.timeout.connect(self._check_hover)

    def install(self) -> None:
        hwnd = int(self.window.winId())
        style = self._user32.GetWindowLongPtrW(hwnd, GWL_STYLE)
        style |= WS_CAPTION | WS_THICKFRAME | WS_SYSMENU | WS_MINIMIZEBOX | WS_MAXIMIZEBOX
        self._user32.SetWindowLongPtrW(hwnd, GWL_STYLE, style)
        try:
            dwm = ctypes.windll.dwmapi
            # A 1-pixel frame extension keeps the DWM drop shadow.
            dwm.DwmExtendFrameIntoClientArea(hwnd, ctypes.byref(_Margins(0, 0, 1, 0)))
            corner = ctypes.c_int(DWMWCP_ROUND)
            dwm.DwmSetWindowAttribute(hwnd, DWMWA_WINDOW_CORNER_PREFERENCE,
                                      ctypes.byref(corner), ctypes.sizeof(corner))
        except OSError:
            pass
        self._user32.SetWindowPos(hwnd, None, 0, 0, 0, 0, SWP_FLAGS)

    # -- native events -----------------------------------------------------------
    def handle(self, message) -> tuple[bool, int]:
        msg = wintypes.MSG.from_address(int(message))
        kind = msg.message
        if kind == WM_NCCALCSIZE and msg.wParam:
            if self._user32.IsZoomed(msg.hWnd):
                # A maximized window reaches past the screen by its frame: keep
                # the client area on the screen.
                params = _NcCalcSizeParams.from_address(msg.lParam)
                dpi = self._user32.GetDpiForWindow(msg.hWnd)
                metric = self._user32.GetSystemMetricsForDpi
                padding = metric(SM_CXPADDEDBORDER, dpi)
                dx, dy = metric(SM_CXSIZEFRAME, dpi) + padding, metric(SM_CYSIZEFRAME, dpi) + padding
                rect = params.rgrc[0]
                rect.left, rect.top, rect.right, rect.bottom = (
                    rect.left + dx, rect.top + dy, rect.right - dx, rect.bottom - dy)
            return True, 0
        if kind == WM_NCHITTEST:
            return True, self._hit_test(msg.hWnd, msg.lParam)
        if kind in (WM_NCLBUTTONDOWN, WM_NCLBUTTONDBLCLK) and msg.wParam == HTMAXBUTTON:
            self.title_bar.max_button.set_state("down", True)
            return True, 0
        if kind == WM_NCLBUTTONUP and msg.wParam == HTMAXBUTTON:
            self.title_bar.max_button.set_state("down", False)
            self.title_bar.toggle_maximized()
            return True, 0
        if kind == WM_NCMOUSEMOVE:
            self._set_hover(msg.wParam == HTMAXBUTTON)
        elif kind == WM_MOUSEMOVE:
            self._set_hover(False)
        return False, 0

    def _hit_test(self, hwnd, lparam) -> int:
        x = ctypes.c_short(lparam & 0xFFFF).value
        y = ctypes.c_short((lparam >> 16) & 0xFFFF).value
        origin = wintypes.POINT(0, 0)  # the client area (it is offset when maximized)
        self._user32.ClientToScreen(hwnd, ctypes.byref(origin))
        ratio = self.window.devicePixelRatioF() or 1.0
        lx, ly = (x - origin.x) / ratio, (y - origin.y) / ratio
        width, height = self.window.width(), self.window.height()
        if not self._user32.IsZoomed(hwnd):
            left, right = lx < RESIZE_BORDER, lx >= width - RESIZE_BORDER
            top, bottom = ly < RESIZE_BORDER, ly >= height - RESIZE_BORDER
            if top and left:
                return HTTOPLEFT
            if top and right:
                return HTTOPRIGHT
            if bottom and left:
                return HTBOTTOMLEFT
            if bottom and right:
                return HTBOTTOMRIGHT
            if left:
                return HTLEFT
            if right:
                return HTRIGHT
            if top:
                return HTTOP
            if bottom:
                return HTBOTTOM
        bar = self.title_bar
        point = bar.mapFrom(self.window, QPoint(int(lx), int(ly)))
        if bar.rect().contains(point):
            if bar.max_button.geometry().contains(point):
                return HTMAXBUTTON
            if bar.is_caption(point):
                return HTCAPTION
        return HTCLIENT

    def _set_hover(self, hot: bool) -> None:
        self.title_bar.max_button.set_state("hot", hot)
        if not hot:
            self.title_bar.max_button.set_state("down", False)
        if hot:
            self._hover.start()
        else:
            self._hover.stop()

    def _check_hover(self) -> None:
        button = self.title_bar.max_button
        area = QRect(button.mapToGlobal(QPoint(0, 0)), button.size())
        if not area.contains(QCursor.pos()):
            self._set_hover(False)
