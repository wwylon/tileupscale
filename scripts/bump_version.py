"""Set the version everywhere it is written: ``python scripts/bump_version.py 0.8.8``.

Without an argument it checks that all places agree (exit code 1 if not).
The changelog entry and the publish tasks stay manual. Run ``uv lock`` afterwards.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V = r"(\d+\.\d+\.\d+)"
PLACES = [
    ("pyproject.toml", rf'(?m)^version = "{V}"'),
    ("tileupscale/__init__.py", rf'__version__ = "{V}"'),
    ("server.json", rf'"version": "{V}"'),
    ("desktop/installer.iss", rf'MyAppVersion "{V}"'),
    ("site/index.html", rf'"softwareVersion": "{V}"'),
    ("site/index.html", rf"releases/tag/v{V}"),
    ("site/index.html", rf">v{V}</a>"),
    ("plan/publish/glama.Dockerfile", rf"tileupscale=={V}"),
    ("spaces/tileupscale/requirements.txt", rf"tileupscale=={V}"),
]


def versions(root: Path = ROOT) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for name, pattern in PLACES:
        path = root / name
        if not path.is_file():  # the public export has no plan/ folder
            continue
        hits = re.findall(pattern, path.read_text(encoding="utf-8"))
        found.setdefault(name, set()).update(hits or {"missing"})
    return found


def bump(new: str, root: Path = ROOT) -> None:
    for name, pattern in PLACES:
        path = root / name
        if not path.is_file():
            continue
        text = path.read_bytes().decode("utf-8")  # keep the line endings
        text = re.sub(pattern, lambda m: m[0].replace(m[1], new), text)
        path.write_bytes(text.encode("utf-8"))


def main() -> int:
    if len(sys.argv) > 1:
        if not re.fullmatch(V, sys.argv[1]):
            print("Version must look like 1.2.3")
            return 2
        bump(sys.argv[1])
    found = versions()
    for name, values in found.items():
        print(f"{name}: {', '.join(sorted(values))}")
    return 0 if len(set.union(*found.values())) == 1 else 1


if __name__ == "__main__":
    raise SystemExit(main())
