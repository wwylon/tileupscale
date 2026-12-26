"""End-to-end check on an NVIDIA GPU: no model may give a broken result with a GPU preset.

``python scripts/check_half_gpu.py``  (about a minute; run it through tq; needs CUDA and the weights in models/)
Upscales noise and a photo crop with ``half=True`` (what ``--gpu`` presets set) and in full precision, and
fails when they are more than 20 levels apart. Also checks the automatic choice on an RTX card.
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tileupscale.config import UpscaleConfig
from tileupscale.engine import execute, release_models

ROOT = Path(__file__).resolve().parents[1]
MODELS = {  # name -> automatic half on RTX
    "RealESRGAN_x4plus": True,
    "realesr-animevideov3": True,
    "4x-spanx4-ch48": False,
    "4x-UltraSharpV2": False,
    "HAT-Real_GAN_sharper": False,
}


def main() -> int:
    if "-h" in sys.argv or "--help" in sys.argv:
        print(__doc__)
        return 0
    rtx = "RTX" in torch.cuda.get_device_name(0)
    bad = 0
    with tempfile.TemporaryDirectory() as td:
        noise = np.random.default_rng(0).integers(0, 256, (128, 128, 3), np.uint8)
        photo = Image.open(ROOT / "docs/assets/hero.jpg").convert("RGB")
        x, y = photo.width // 2, photo.height // 2
        images = {"noise": Image.fromarray(noise), "photo": photo.crop((x, y, x + 128, y + 128))}
        for i, (model, auto) in enumerate(MODELS.items()):
            got_auto = UpscaleConfig(model=model).resolved_half()
            ok = got_auto == (auto and rtx)
            for tag, image in images.items():
                src = Path(td) / f"{tag}.png"
                image.save(src)
                out = {}
                for half in (False, True):
                    dest = Path(td) / f"{model}-{tag}-{half}.png"
                    t0 = time.perf_counter()
                    execute(
                        UpscaleConfig(
                            input=src, output=dest, scale=4, model=model, device="cuda", half=half,
                            tile=704, quiet=True, weights_dir=ROOT / "models",
                        )
                    )
                    out[half] = (np.asarray(Image.open(dest)).astype(int), time.perf_counter() - t0)
                diff = int(np.abs(out[True][0] - out[False][0]).max())
                ok = ok and diff <= 20
                print(f"{model:24} {tag:6} max diff {diff:3d}  {out[False][1]:.1f} s / {out[True][1]:.1f} s")
            print(f"{'OK  ' if ok else 'FAIL'} {model} automatic half: {got_auto} ({100 * (i + 1) / len(MODELS):.1f}%)",
                  flush=True)
            bad += not ok
            release_models()
    print("all OK" if not bad else f"{bad} model(s) failed")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
