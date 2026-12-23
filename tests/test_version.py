"""Every place that names the version agrees."""

from __future__ import annotations

import runpy
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_versions_agree_and_bump_changes_all(tmp_path):
    script = ROOT / "scripts" / "bump_version.py"
    mod = runpy.run_path(str(script))
    found = mod["versions"](ROOT)
    assert len(set.union(*found.values())) == 1, found
    for name in found:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, tmp_path / name)
    mod["bump"]("9.9.9", tmp_path)
    assert set.union(*mod["versions"](tmp_path).values()) == {"9.9.9"}
