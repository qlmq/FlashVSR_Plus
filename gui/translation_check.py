"""Find the GUI's translatable strings and check the translation files.

    python -m gui.translation_check            # report (also run by gui.check_options)
    python -m gui.translation_check --missing  # print the missing entries as JSON

Translatable strings are the string literals passed to ``tr`` or
``settings_panel.by_kind`` in gui/*.py, plus the English texts held as data
(option labels, tooltips, choice labels, group titles, status names, ...).
Does not import torch.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

GUI_DIR = Path(__file__).resolve().parent
_CALLS = {"tr", "by_kind"}
_FIELD = re.compile(r"\{(\w*)[^{}]*\}")


def _literal_calls() -> set[str]:
    found = set()
    for path in sorted(GUI_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name not in _CALLS:
                continue
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value:
                    found.add(arg.value)
    return found


def _data_strings() -> set[str]:
    from gui import jobs, options, preferences, probe, settings_panel

    found = set()
    for option in options.OPTIONS:
        for key in ("label", "description", "quality", "speed", "vram", "ram", "requires"):
            found.add(getattr(option, key))
        found.add(option.row)
        if isinstance(option.placeholder, str):
            found.add(option.placeholder)
        found.update(option.choice_labels.values())
    found.update(options.GROUPS)
    found.update(caption for _, caption in options.IMPACTS)
    found.update(jobs.STATUS_LABELS.values())
    found.update(jobs.COLUMNS)
    found.update(settings_panel.PRESET_LABELS.values())
    found.add(settings_panel.MIXED_TEXT)
    found.add(probe.NO_VIDEO_STREAM)
    found.add(preferences.RESTART_NOTE)
    return found


def source_strings() -> set[str]:
    return {text for text in _literal_calls() | _data_strings() if text}


def problems() -> list[str]:
    from gui.i18n import TRANSLATIONS_DIR, read_translation

    sources = source_strings()
    found = []
    for path in sorted(TRANSLATIONS_DIR.glob("*.json")):
        try:
            strings = read_translation(path.stem)
        except (OSError, ValueError) as error:
            found.append(f"{path.name}: cannot read ({error})")
            continue
        for text in sorted(sources - set(strings)):
            found.append(f"{path.name}: missing {text!r}")
        for text in sorted(set(strings) - sources):
            found.append(f"{path.name}: unused {text!r}")
        for text in sorted(sources & set(strings)):
            if sorted(_FIELD.findall(text)) != sorted(_FIELD.findall(strings[text])):
                found.append(f"{path.name}: fields of {text!r} differ in the translation")
    return found


def main() -> int:
    if "--missing" in sys.argv:
        from gui.i18n import TRANSLATIONS_DIR, read_translation

        code = next((a for a in sys.argv[1:] if not a.startswith("-")), "ja")
        have = read_translation(code) if (TRANSLATIONS_DIR / f"{code}.json").exists() else {}
        missing = {text: "" for text in sorted(source_strings() - set(have))}
        print(json.dumps(missing, ensure_ascii=False, indent=2))
        return 0
    found = problems()
    for line in found:
        print("NG", line)
    print("translations OK" if not found else f"{len(found)} translation problem(s)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
