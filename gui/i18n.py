"""GUI translations.

The GUI is written in English; ``tr(text)`` returns the translation of an
English source string from the chosen language's JSON file in
``gui/translations`` (``{"_language": "<native name>", "<English>": "<translation>"}``),
or the text itself when there is none. Strings with values are translated as
templates first and filled in afterwards: ``tr("{count} selected").format(count=n)``.

The language is chosen in the GUI's Language menu and stored in the state
folder (window.ini); English is the default. It applies from the next start.
``python -m gui.check_options`` reports source strings a translation lacks
and entries no longer used.
"""

from __future__ import annotations

import json
from pathlib import Path

TRANSLATIONS_DIR = Path(__file__).resolve().parent / "translations"
DEFAULT_LANGUAGE = "en"
_LANGUAGE_KEY = "_language"

_strings: dict[str, str] = {}
_language = DEFAULT_LANGUAGE


def tr(text: str) -> str:
    return _strings.get(text, text) if text else text


def languages() -> dict[str, str]:
    """Language code -> native name, English first."""
    found = {DEFAULT_LANGUAGE: "English"}
    for path in sorted(TRANSLATIONS_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        found[path.stem] = str(data.get(_LANGUAGE_KEY) or path.stem)
    return found


def read_translation(code: str) -> dict[str, str]:
    path = TRANSLATIONS_DIR / f"{code}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if k != _LANGUAGE_KEY and isinstance(v, str) and v}


def load(code: str) -> str | None:
    """Use language ``code``; returns a problem description if it cannot be read
    (the GUI then stays in English)."""
    global _strings, _language
    _strings, _language = {}, DEFAULT_LANGUAGE
    if not code or code == DEFAULT_LANGUAGE:
        return None
    try:
        _strings = read_translation(code)
    except (OSError, ValueError) as error:
        return f"{code}: {error}"
    _language = code
    _load_qt_translation(code)
    return None


def _load_qt_translation(code: str) -> None:
    """Qt's own texts (Yes / No / Cancel buttons, edit menus) in the same language."""
    from PySide6.QtCore import QCoreApplication, QLibraryInfo, QTranslator

    app = QCoreApplication.instance()
    if app is None:
        return
    translator = QTranslator(app)
    if translator.load(f"qtbase_{code}", QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)):
        app.installTranslator(translator)


def current() -> str:
    return _language


def _settings(state_dir: Path):
    from PySide6.QtCore import QSettings

    state_dir.mkdir(parents=True, exist_ok=True)
    return QSettings(str(state_dir / "window.ini"), QSettings.Format.IniFormat)


def saved_language(state_dir: Path) -> str:
    return str(_settings(state_dir).value("language", DEFAULT_LANGUAGE) or DEFAULT_LANGUAGE)


def save_language(state_dir: Path, code: str) -> None:
    _settings(state_dir).setValue("language", code)
