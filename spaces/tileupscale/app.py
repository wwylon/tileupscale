"""Restricted Hugging Face Space demo for tileupscale.

Limits: SPAN ``4x-spanx4-ch48`` only, max input long edge 512 px, CPU.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import gradio as gr
from PIL import Image

MAX_EDGE = 512
MODEL = "4x-spanx4-ch48"
SCALE = 4


def _downscale_if_needed(img: Image.Image) -> Image.Image:
    w, h = img.size
    long_edge = max(w, h)
    if long_edge <= MAX_EDGE:
        return img
    scale = MAX_EDGE / float(long_edge)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    return img.resize((nw, nh), Image.Resampling.LANCZOS)


def upscale(image: Image.Image | None) -> Image.Image | None:
    if image is None:
        raise gr.Error("Upload an image first.")
    image = image.convert("RGB")
    image = _downscale_if_needed(image)

    from tileupscale import UpscaleConfig, execute

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        inp = td_path / "in.png"
        out = td_path / "out.png"
        image.save(inp)
        cfg = UpscaleConfig(
            input=inp,
            output=out,
            scale=SCALE,
            model=MODEL,
            cpu=True,
            quiet=True,
            tile=256,
        )
        execute(cfg)
        return Image.open(out).convert("RGB")


demo = gr.Interface(
    fn=upscale,
    inputs=gr.Image(type="pil", label=f"Input (max {MAX_EDGE}px long edge)"),
    outputs=gr.Image(type="pil", label=f"Output (×{SCALE}, {MODEL})"),
    title="tileupscale demo",
    description=(
        "Restricted CPU demo — SPAN only, 512px max input. "
        "For full local 16K / BigTIFF / MCP: "
        "[tileupscale.dev](https://tileupscale.dev/) · "
        "`pip install tileupscale`"
    ),
    allow_flagging="never",
)

if __name__ == "__main__":
    demo.launch()
