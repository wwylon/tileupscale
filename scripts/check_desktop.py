"""Check a built desktop app the way a new user would run it: empty profile, real jobs.

``python scripts/check_desktop.py [dist/Upscale/Upscale.exe]``  (under a minute; downloads the 1.7 MB SPAN model)
Starts the app on a free port with a temporary LOCALAPPDATA, opens the pages, upscales small images and
saves every TIFF kind. Prints one line per check; exit code 1 when one fails.
"""

from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from PIL import Image, ImageDraw


def main() -> int:
    if "-h" in sys.argv or "--help" in sys.argv:
        print(__doc__)
        return 0
    exe = Path(sys.argv[1] if len(sys.argv) > 1 else "dist/Upscale/Upscale.exe").resolve()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    picture = Image.new("RGB", (96, 64), "white")
    ImageDraw.Draw(picture).ellipse((10, 10, 60, 50), fill="red")
    data = io.BytesIO()
    picture.save(data, "PNG")
    span = {"model": "4x-spanx4-ch48", "scale": 4}
    jobs: dict[str, dict] = {
        "SPAN 4x": span,
        "print size": {"model": span["model"], "print_size": "2x2in", "print_dpi": 150},
        "vectorize": {"algorithm": "vectorize_scale", "scale": 2},
    }
    for depth in (8, 16):
        for comp in ("lzw", "deflate", "zstd", "none") + (("jpeg",) if depth == 8 else ()):
            jobs[f"TIFF {depth}-bit {comp}"] = {
                "algorithm": "lanczos3", "scale": 2, "format": "tiff", "bit_depth": depth,
                "tiff_compression": comp,
            }
    failed = 0

    def report(name: str, problem: str) -> None:
        nonlocal failed
        failed += bool(problem)
        print(f"{'FAIL' if problem else 'ok  '} {name} {problem}".rstrip(), flush=True)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        app = subprocess.Popen([exe], env={**os.environ, "LOCALAPPDATA": profile, "UPSCALE_PORT": str(port)})
        try:
            web = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=60, follow_redirects=True)
            for _ in range(60):
                try:
                    if web.get("/api/system").status_code == 200:
                        break
                except httpx.HTTPError:
                    time.sleep(1)
            print("version", web.get("/api/about").json().get("version"))
            for page in ("/en/", "/en/index.html", "/pl/", "/en/library.html"):
                code = web.get(page).status_code
                report(page, "" if code == 200 else str(code))
            for name, settings in jobs.items():
                reply = web.post(
                    "/api/jobs",
                    files={"file": ("a.png", data.getvalue(), "image/png")},
                    data={"settings": json.dumps(settings)},
                )
                if reply.status_code != 200:
                    report(name, reply.text[:200])
                    continue
                job, end = f"/api/jobs/{reply.json()['id']}", time.time() + 60
                state = web.get(job).json()
                while state["state"] not in ("done", "error", "cancelled") and time.time() < end:
                    time.sleep(0.3)
                    state = web.get(job).json()
                if state["state"] != "done":
                    report(name, f"{state['state']}: {state.get('error')}")
                    continue
                result = web.get(job + "/result").content
                report(name, "" if len(result) > 100 else "empty result")
        finally:
            app.kill()
            app.wait()
    print("all ok" if not failed else f"{failed} check(s) failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
