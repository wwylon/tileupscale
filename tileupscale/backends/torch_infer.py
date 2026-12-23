"""Torch TilePredictor factory (moved out of tiling.py — C-001)."""

from __future__ import annotations

import numpy as np


def make_infer_fn(descriptor, device, fp16: bool):
    """
    Returns a callable (uint8 HxWxC np.ndarray) -> (uint8 HxWxC np.ndarray).
    Handles tensor conversion and dtype. OOM retry lives in pipeline._upscale_pass.
    Torch is imported lazily so the ONNX/slim desktop path can use tiled_upscale
    without shipping PyTorch.

    Opt-in ``UPSCALE_TORCH_COMPILE=1`` wraps the model with
    ``torch.compile(dynamic=False)`` once (fixed tile shapes work best). Off by
    default — inductor hangs have been reported on some PyTorch builds.
    """
    import os
    import warnings

    import torch

    model = descriptor.model
    use_cuda = getattr(device, "type", None) == "cuda"
    use_half = bool(fp16 and use_cuda)
    dtype = torch.float16 if use_half else torch.float32
    # OPT-003: channels_last helps CNN/SPAN/Real-ESRGAN on Tensor Cores.
    try:
        model = model.to(memory_format=torch.channels_last)
    except Exception:  # noqa: BLE001
        pass

    compile_flag = os.environ.get("UPSCALE_TORCH_COMPILE", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    if compile_flag and hasattr(torch, "compile"):
        try:
            model = torch.compile(model, dynamic=False)  # type: ignore[assignment]
            warnings.warn(
                "UPSCALE_TORCH_COMPILE enabled (dynamic=False). "
                "First tiles may be slow; disable if the GPU hangs.",
                stacklevel=2,
            )
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"torch.compile skipped: {exc}", stacklevel=2)

    def _upload(patches: list):
        """HWC patches of one shape as an NCHW batch in 0..1 on the device.

        Bytes are sent as bytes and converted there: a quarter of the transfer, and no
        float copy on the CPU (measured 2026-12-22, plan/optimization_log.md OPT-006).
        """
        from ..infer_util import patches_to_nchw_float

        if patches[0].dtype == np.uint8:
            stacked = np.stack([p if p.ndim == 3 else p[:, :, None] for p in patches])
            t = torch.from_numpy(stacked).to(device).permute(0, 3, 1, 2).to(dtype).div_(255)
        else:
            nchw = np.ascontiguousarray(patches_to_nchw_float(patches))
            t = torch.from_numpy(nchw).to(device=device, dtype=dtype)
        return t.contiguous(memory_format=torch.channels_last)

    def _forward(patches: list, *, as_uint8: bool):
        from ..infer_util import nchw_float_batch_to_hwc, nchw_float_to_hwc

        t = _upload(patches)
        with torch.inference_mode():
            out = model(t)
            out = out.float().clamp_(0, 1)
            if as_uint8:
                out = out.mul_(255.0).round_().to(torch.uint8)
                if out.ndim == 4 and out.shape[0] == 1:
                    host_out = out.squeeze(0).permute(1, 2, 0).contiguous().cpu().numpy()
                elif out.ndim == 4:
                    host_out = [
                        out[i].permute(1, 2, 0).contiguous().cpu().numpy()
                        for i in range(out.shape[0])
                    ]
                else:
                    host_out = out.permute(1, 2, 0).contiguous().cpu().numpy()
            else:
                cpu = out.contiguous().cpu().numpy()
                host_out = (
                    nchw_float_batch_to_hwc(cpu, as_uint8=False)
                    if cpu.ndim == 4 and cpu.shape[0] > 1
                    else nchw_float_to_hwc(cpu, as_uint8=False)
                )

        del t, out
        return host_out

    def infer(patch: np.ndarray) -> np.ndarray:
        return _forward([patch], as_uint8=not np.issubdtype(patch.dtype, np.floating))

    def infer_batch(patches: list) -> list:
        if not patches:
            return []
        # Unequal spatial sizes → fall back one-by-one.
        if len({p.shape for p in patches}) != 1:
            return [infer(p) for p in patches]
        out = _forward(patches, as_uint8=not np.issubdtype(patches[0].dtype, np.floating))
        return out if isinstance(out, list) else [out]

    infer.infer_batch = infer_batch  # type: ignore[attr-defined]
    return infer
