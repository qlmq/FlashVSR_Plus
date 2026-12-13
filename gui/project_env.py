"""The repository's ``.env`` for the GUI process, kept out of the jobs' environment.

A copy of ``inference.project_env.load_project_env`` (which would import
PyTorch with its package). Jobs load the file themselves, from the
environment the GUI was started with: applied twice, a line that refers to
the variable it sets (``PATH=C:\\x;%PATH%``) would add its part twice, and
an edit of ``.env`` would not reach the jobs of a running GUI cleanly.
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
# Variables set from the file -> their value before (None: not set).
REPLACED: dict[str, str | None] = {}


def load(path: Path = ENV_FILE) -> None:
    try:
        from dotenv import dotenv_values
    except ImportError:
        return
    if not path.is_file():
        return
    for key, value in dotenv_values(path, encoding="utf-8-sig").items():
        if value is not None:  # the file wins, as TEMP / TMP are always set
            REPLACED.setdefault(key, os.environ.get(key))
            os.environ[key] = os.path.expandvars(value)
