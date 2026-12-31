"""The app promises that it only goes online for models and update checks: no page may load outside files."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LOADS = re.compile(
    r"""@import\s+(?:url\()?\s*['"]?(?:https?:)?//"""
    r"""|url\(\s*['"]?(?:https?:)?//"""
    r"""|<(?:script|img|iframe|source|video|audio)\b[^>]*\ssrc=["'](?:https?:)?//"""
    r"""|<link\b(?=[^>]*rel=["'](?:stylesheet|preconnect|preload|icon|dns-prefetch)["'])[^>]*href=["'](?:https?:)?//"""
    r"""|fonts\.(?:googleapis|gstatic)\.com""",
    re.IGNORECASE,
)


@pytest.mark.parametrize(
    "line",
    [
        "@import url('https://fonts.example/css');",
        '<link href="https://a.example/x.css" rel="stylesheet">',
        '<script async src="//a.example/x.js"></script>',
        "background: url(https://a.example/x.png)",
    ],
)
def test_the_pattern_finds_outside_files(line: str) -> None:
    assert LOADS.search(line)


@pytest.mark.parametrize("folder", ["ui", "site"])
def test_pages_load_no_outside_files(folder: str) -> None:
    if not (ROOT / folder).is_dir():
        pytest.skip(f"no {folder}/ here")
    found = [
        f"{path.relative_to(ROOT)}: {match[0][:80]}"
        for path in (ROOT / folder).rglob("*")
        if path.suffix in {".html", ".css", ".js"}
        for match in LOADS.finditer(path.read_text(encoding="utf-8"))
    ]
    assert found == []


@pytest.mark.parametrize("folder", ["ui/fonts", "site/fonts"])
def test_font_files_exist(folder: str) -> None:
    if not (ROOT / folder).is_dir():
        pytest.skip(f"no {folder}/ here")
    css = (ROOT / folder / "fonts.css").read_text(encoding="utf-8")
    files = re.findall(r'url\("([^"]+)"\)', css)
    assert len(files) == 6
    assert all((ROOT / folder / name).read_bytes()[:4] == b"wOF2" for name in files)
