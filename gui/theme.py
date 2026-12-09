"""Accent color: the selection / progress color, the system's or one chosen in
Preferences (stored in the state folder's window.ini; empty = the system's)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

_KEY = "accent_color"
_system_palette: QPalette | None = None


def _settings(state_dir: Path):
    from PySide6.QtCore import QSettings

    state_dir.mkdir(parents=True, exist_ok=True)
    return QSettings(str(state_dir / "window.ini"), QSettings.Format.IniFormat)


def saved_accent(state_dir: Path) -> str:
    """'#rrggbb', or '' for the system accent color."""
    value = str(_settings(state_dir).value(_KEY, "") or "")
    return value if QColor.isValidColorName(value) else ""


def save_accent(state_dir: Path, color: str) -> None:
    _settings(state_dir).setValue(_KEY, color)


def system_accent() -> QColor:
    palette = _system_palette or QApplication.palette()
    return palette.color(QPalette.ColorGroup.Active, QPalette.ColorRole.Highlight)


def apply_accent(color: str) -> None:
    """Use ``color`` ('' = the system's) for selections, progress bars and
    the other highlight / accent uses, in every window from now on."""
    global _system_palette
    app = QApplication.instance()
    if _system_palette is None:
        _system_palette = QPalette(app.palette())
    palette = QPalette(_system_palette)
    if color:
        accent = QColor(color)
        # Black or white text, whichever reads better on the accent.
        text = QColor("#000000") if accent.lightnessF() > 0.6 else QColor("#ffffff")
        roles = [QPalette.ColorRole.Highlight]
        if hasattr(QPalette.ColorRole, "Accent"):  # Qt 6.6+
            roles.append(QPalette.ColorRole.Accent)
        for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
            for role in roles:
                palette.setColor(group, role, accent)
            palette.setColor(group, QPalette.ColorRole.HighlightedText, text)
    app.setPalette(palette)
