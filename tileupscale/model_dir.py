"""Choose where model weights are stored."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parent


def user_models_dir() -> Path:
    """Per-user weights folder (shared with the Windows desktop build)."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "Upscale" / "models"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Upscale" / "models"
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "upscale" / "models"


def default_weights_dir(package: Path = _PACKAGE) -> Path:
    """``UPSCALE_MODELS_DIR``, else the checkout's ``models/``, else the per-user folder.

    Installs up to 0.7.6 stored weights next to the package. Those keep being used
    until the per-user folder exists, so nothing is downloaded twice.
    """
    override = os.environ.get("UPSCALE_MODELS_DIR")
    if override:
        return Path(override)
    beside = package.parent / "models"
    if (package.parent / "pyproject.toml").is_file():
        return beside
    user = user_models_dir()
    has_old = (beside / "registry.json").is_file() or any(beside.glob("*.pth"))
    if has_old and not user.exists() and os.access(beside, os.W_OK):
        return beside
    return user
