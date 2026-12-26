"""Half against full precision on the GPU: speed, pixel difference and broken pixels.

``python scripts/bench_half.py [--models a,b] [--tile 256] [--rounds 5]``  (1-3 minutes; run it through tq)
For each model and image it prints the largest difference in 8-bit levels, the share of values more than
one level apart and whether the result is broken (over 50 levels off, or flat where full precision is not).
Speed is the median over --rounds. Needs CUDA. Log results in plan/optimization_log.md.
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tileupscale.backends.torch_infer import make_infer_fn
from tileupscale.models import load_model

ROOT = Path(__file__).resolve().parents[1]
MODELS = (
    "RealESRGAN_x4plus,RealESRGAN_x4plus_anime_6B,RealESRNet_x4plus,4x-UltraSharp,"
    "realesr-general-x4v3,4x-spanx4-ch48,4xNomosUni_span_multijpg"
)


def images(tile: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    out = {
        "black": np.zeros((tile, tile, 3), np.uint8),
        "white": np.full((tile, tile, 3), 255, np.uint8),
        "noise": rng.integers(0, 256, (tile, tile, 3), np.uint8),
        "checker": np.repeat(((np.indices((tile, tile)).sum(0) % 2) * 255)[..., None], 3, 2).astype(np.uint8),
    }
    for path in sorted((ROOT / "docs" / "assets").glob("*.[jp][pn]g"))[:4]:
        img = Image.open(path).convert("RGB")
        x, y = max(0, (img.width - tile) // 2), max(0, (img.height - tile) // 2)
        if min(img.size) >= tile:
            out[path.stem] = np.asarray(img.crop((x, y, x + tile, y + tile)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=MODELS)
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=5)
    args = ap.parse_args()
    dev = torch.device("cuda")
    print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), torch.__version__, flush=True)
    tests = images(args.tile)
    names = args.models.split(",")
    for i, name in enumerate(names):
        path = ROOT / "models" / f"{name}.pth"
        fns = {}
        for h in (False, True):
            desc = load_model(path, dev, False)
            if h:
                desc.model.half()  # directly: load_model keeps unsafe models in full precision
            fns[h] = make_infer_fn(desc, dev, h)
        times: dict[bool, list[float]] = {False: [], True: []}
        for r in range(args.rounds + 1):
            for h, fn in fns.items():
                t0 = time.perf_counter()
                fn(tests["noise"])
                if r:  # the first round is warm-up
                    times[h].append(time.perf_counter() - t0)
        full, half = statistics.median(times[False]), statistics.median(times[True])
        print(f"{name}: full {full * 1000:.0f} ms, half {half * 1000:.0f} ms, {full / half:.2f}x", flush=True)
        for tag, tile in tests.items():
            a, b = fns[False](tile).astype(int), fns[True](tile).astype(int)
            d = np.abs(a - b)
            broken = bool(d.max() > 50 or b.std() < 0.5 < a.std())
            print(f"  {tag:18} max {d.max():3d}  over 1 level {100 * (d > 1).mean():.4f}%  broken {broken}")
        del fns
        torch.cuda.empty_cache()
        print(f"({100 * (i + 1) / len(names):.1f}%)", flush=True)


if __name__ == "__main__":
    main()
