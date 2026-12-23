"""Run the test suite in parallel groups: ``python scripts/test_parallel.py [groups]``."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else min(4, max(1, (os.cpu_count() or 2) // 3))
    files = sorted(str(p) for p in (ROOT / "tests").glob("test_*.py"))
    env = {**os.environ, "OMP_NUM_THREADS": "3"}
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as td:
        jobs = []
        for g in range(n):
            log = open(Path(td) / f"{g}.log", "w+", encoding="utf-8")  # noqa: SIM115
            cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--durations=5",
                   f"--basetemp={td}/t{g}", *files[g::n]]
            jobs.append((subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log,
                                          stderr=subprocess.STDOUT), log))
        code = 0
        for proc, log in jobs:
            code = max(code, abs(proc.wait()))
            log.seek(0)
            print(log.read())
            log.close()
    print(f"{n} groups, {time.monotonic() - start:.0f} s, {'FAILED' if code else 'passed'}")
    return min(code, 1)


if __name__ == "__main__":
    raise SystemExit(main())
