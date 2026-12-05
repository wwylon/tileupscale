"""GPU readiness report for ``tileupscale setup``."""

from __future__ import annotations

import shutil
import sys

CUDA_FIX = (
    "pip install --upgrade --force-reinstall torch torchvision "
    "--index-url https://download.pytorch.org/whl/cu126"
)


def gpu_report() -> list[str]:
    """Return human-readable lines about the device upscaling will use."""
    try:
        import torch
    except ImportError:
        return ["PyTorch not installed: using the ONNX Runtime backend."]

    if torch.cuda.is_available():
        return [f"GPU ready: {torch.cuda.get_device_name(0)} (CUDA)."]
    mps = getattr(torch.backends, "mps", None)
    if mps and mps.is_available():
        return ["GPU ready: Apple Silicon (MPS)."]
    if sys.platform != "darwin" and shutil.which("nvidia-smi"):
        return [
            "NVIDIA GPU tools found, but this PyTorch cannot use CUDA: upscaling runs on CPU.",
            "To enable the GPU (pick the build for your driver at "
            "https://pytorch.org/get-started/locally/):",
            f"  {CUDA_FIX}",
        ]
    return ["No GPU detected: upscaling runs on CPU (--fast is the quicker choice)."]
