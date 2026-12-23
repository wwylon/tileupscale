"""Startup garbage collection for orphaned memmap / temp spill files (F-018)."""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from pathlib import Path

# Default: remove orphans older than 24 hours.
DEFAULT_ORPHAN_TTL_S = int(os.environ.get("UPSCALE_ORPHAN_TTL_S", str(24 * 3600)))

_MMAP_SUFFIXES = (".uint8.mmap", ".uint16.mmap", ".float32.mmap")
_TEMP_DIR_PREFIXES = ("upscale_", "upscale-", "upscale_ui_", "upscale-suggest-", "upscale-decode-")


def _is_orphan_mmap(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith(_MMAP_SUFFIXES) or name.endswith(".mmap.tmp") or (
        name.endswith(".mmap") and ("pass_" in name or "spill" in name)
    )


def _age_s(path: Path, now: float) -> float | None:
    try:
        return now - path.stat().st_mtime
    except OSError:
        return None


def _walk(root: Path, *, is_system_temp: bool):
    """Paths to inspect. The system temp is shared and can be huge: only enter our own dirs."""
    if not is_system_temp:
        yield from root.rglob("*")
        return
    for child in root.iterdir():
        yield child
        if child.name.startswith(_TEMP_DIR_PREFIXES) and child.is_dir():
            yield from child.rglob("*")


def sweep_orphan_temps(
    *,
    older_than_s: float | None = None,
    jobs_root: Path | None = None,
    temp_root: Path | None = None,
) -> int:
    """Delete orphaned upscale temp dirs and loose memmap files older than TTL.

    Returns the number of paths removed.
    """
    ttl = float(DEFAULT_ORPHAN_TTL_S if older_than_s is None else older_than_s)
    now = time.time()
    removed = 0
    roots: list[Path] = []
    tr = Path(temp_root) if temp_root is not None else Path(tempfile.gettempdir())
    roots.append(tr)
    if jobs_root is not None:
        roots.append(Path(jobs_root))
    else:
        # Best-effort default jobs root (mirrors server._default_jobs_root).
        override = os.environ.get("UPSCALE_JOBS_DIR")
        if override:
            roots.append(Path(override))
        else:
            local = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_DATA_HOME")
            if local:
                roots.append(Path(local) / "Upscale" / "jobs")
            roots.append(Path(tempfile.gettempdir()) / "upscale-jobs")

    job_roots = {r.resolve() for r in roots[1:]}
    seen: set[Path] = set()
    for root in roots:
        try:
            root = root.resolve()
        except OSError:
            continue
        if root in seen or not root.is_dir():
            continue
        seen.add(root)

        # Orphan TemporaryDirectory leftovers under system temp.
        if root == tr or root == Path(tempfile.gettempdir()).resolve():
            try:
                children = list(root.iterdir())
            except OSError:
                children = []
            for child in children:
                if not child.is_dir():
                    continue
                if not any(child.name.startswith(p) for p in _TEMP_DIR_PREFIXES):
                    continue
                if child.name == "upscale-jobs" or child in job_roots:
                    continue  # the jobs folder has its own expiry
                age = _age_s(child, now)
                if age is None or age < ttl:
                    continue
                # Only remove if it looks like our spill/mmap workspace.
                try:
                    has_mmap = any(
                        _is_orphan_mmap(p) for p in child.rglob("*") if p.is_file()
                    )
                except OSError:
                    has_mmap = False
                if not has_mmap and not child.name.startswith("upscale_"):
                    continue
                try:
                    shutil.rmtree(child, ignore_errors=True)
                    removed += 1
                except OSError:
                    pass

        # Loose mmap files under jobs / temp trees (left after hard kill).
        try:
            for path in _walk(root, is_system_temp=root == tr.resolve()):
                # Name check first: it is free, is_file() costs a stat.
                if not _is_orphan_mmap(path) or not path.is_file():
                    continue
                age = _age_s(path, now)
                if age is None or age < ttl:
                    continue
                # Keep files a job can still resume from (the job expiry owns those).
                folder = path.parent
                if (folder / "checkpoints" / "strip.json").is_file() or any(
                    folder.glob("pass_*_complete.json")
                ):
                    continue
                try:
                    path.unlink(missing_ok=True)
                    removed += 1
                except OSError:
                    pass
                # Companion .tmp
                for extra in (path.with_suffix(path.suffix + ".tmp"), Path(str(path) + ".tmp")):
                    if extra.is_file():
                        try:
                            extra.unlink(missing_ok=True)
                        except OSError:
                            pass
        except OSError:
            pass

    return removed
