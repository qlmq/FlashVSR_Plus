"""Load machine-specific environment variables from the repository's ``.env``.

Called by the command-line entry points only (not on package import), so a
host application that imports ``inference`` is unaffected. Variables already
set in the environment win. Values may reference ``${VAR}`` (python-dotenv)
or ``%VAR%`` (Windows style). Without python-dotenv nothing happens.

The GUI keeps its own copy in ``gui/__main__.py`` so it does not import this
package (and PyTorch).
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def load_project_env(path: Path = ENV_FILE) -> list[str]:
    """Set unset variables from ``path``; returns the names that were set."""
    try:
        from dotenv import dotenv_values
    except ImportError:
        return []
    if not path.is_file():
        return []
    loaded = []
    # utf-8-sig accepts files saved with a BOM (Notepad).
    for key, value in dotenv_values(path, encoding="utf-8-sig").items():
        if value is None or key in os.environ:
            continue
        os.environ[key] = os.path.expandvars(value)
        loaded.append(key)
    return loaded
