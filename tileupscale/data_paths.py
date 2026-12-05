"""Where the non-Python files (web UI, locales, help) live."""

from __future__ import annotations

from pathlib import Path

_PACKAGE = Path(__file__).resolve().parent
# Wheels carry a copy in ``tileupscale/_data`` (see setup.py); a source checkout or a
# frozen desktop build has ``ui/``, ``locales/`` and ``docs/`` next to the package.
DATA_ROOT = _PACKAGE / "_data" if (_PACKAGE / "_data").is_dir() else _PACKAGE.parent
