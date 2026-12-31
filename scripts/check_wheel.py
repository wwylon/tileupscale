"""Build the sdist and wheel, then fail if the web UI, locales or help are missing."""

import subprocess
import tempfile
import zipfile
from pathlib import Path

REQUIRED = (
    "ui/index.html",
    "ui/simple.html",
    "ui/fonts/fonts.css",
    "ui/fonts/geist-latin-wght-normal.woff2",
    "ui/bridge/core.js",
    "ui/bridge/run.js",
    "ui/bridge/panel.js",
    "locales/en.json",
    "docs/help/first_run.md",
    "docs/help/pl/first_run.md",
)

with tempfile.TemporaryDirectory() as out:
    subprocess.run(["uv", "build", "--out-dir", out], check=True)
    (wheel,) = Path(out).glob("*.whl")
    names = set(zipfile.ZipFile(wheel).namelist())

missing = [name for name in REQUIRED if f"tileupscale/_data/{name}" not in names]
if missing:
    raise SystemExit(f"wheel is missing: {missing}")
print("wheel data OK")
