"""Load project .env into process env (supports KEY=value and export KEY=value)."""

from __future__ import annotations

import os
from pathlib import Path

_LOADED = False


def load_env(env_path: Path | None = None) -> None:
    """Read .env once so API keys are available to the answer stage.

    Later lines in the file win (so a second GEMINI_API_KEY= overrides an earlier export).
    Does not override variables already set in the real process environment.
    """
    global _LOADED
    if _LOADED:
        return

    path = env_path or Path.cwd() / ".env"
    if not path.exists():
        path = Path(__file__).resolve().parents[2] / ".env"
    if not path.exists():
        _LOADED = True
        return

    file_vars: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key:
            file_vars[key] = value  # last assignment in file wins

    for key, value in file_vars.items():
        if key not in os.environ:
            os.environ[key] = value
    _LOADED = True
