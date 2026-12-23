"""Speed and peak memory of the image work around the model (no weights needed).

``python scripts/bench.py [--mp 24]``: takes well under a minute. The "model" repeats
pixels, so this measures tiling, blending, resizing, filters and saving only.
Put results in plan/optimization_log.md.
"""

from __future__ import annotations

import argparse
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np

from tileupscale import filters, pipeline
from tileupscale.io_utils import save_image
from tileupscale.job_prep import apply_strength
from tileupscale.schema import FilterSettings


def x4(patch: np.ndarray) -> np.ndarray:
    return patch.repeat(4, axis=0).repeat(4, axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mp", type=float, default=24, help="output megapixels")
    edge = int((ap.parse_args().mp * 1e6) ** 0.5) // 4 * 4
    yy, xx = np.mgrid[0 : edge // 4, 0 : edge // 4]
    noise = np.random.default_rng(0).integers(0, 30, (edge // 4, edge // 4, 3))
    small = (np.stack([xx, yy, xx + yy], -1) % 220 + noise).astype(np.uint8)
    big = x4(small)

    def run(scale: float) -> np.ndarray:
        return pipeline.run(
            small, scale=scale, descriptor=None, device=None, fp16=False, tile=256, overlap=32,
            show_progress=False, model_scale=4, infer_fn=x4,
        )

    with tempfile.TemporaryDirectory() as td:
        cases = {
            "tiled pass 4x": lambda: run(4),
            "tiled pass 4x, resized to 2x": lambda: run(2),
            "strength blend": lambda: apply_strength(big, small, edge, edge, 0.5),
            "halo + grain + contrast": lambda: filters.apply_post_filters(
                big, FilterSettings(halo_reduce=0.5, grain=0.3, color_contrast=0.3)
            ),
            "save PNG": lambda: save_image(big, Path(td) / "o.png", "RGB", None, "lzw"),
        }
        print(f"output {edge}x{edge}, {big.nbytes / 1e6:.0f} MB\n{'case':32}{'s':>7}{'extra memory':>15}")
        for name, fn in cases.items():
            t0 = time.perf_counter()
            fn()
            seconds = time.perf_counter() - t0
            tracemalloc.start()  # slows the code down, so it gets its own run
            fn()
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            print(f"{name:32}{seconds:7.2f}{peak / big.nbytes:13.1f}x")


if __name__ == "__main__":
    main()
