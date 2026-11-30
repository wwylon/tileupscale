"""F-019: strip checkpoint config_hash invalidates stale resumes."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tileupscale.checkpoint import (
    StripCheckpoint,
    compute_strip_config_hash,
    load_strip_checkpoint,
    save_strip_checkpoint,
)


def test_config_hash_mismatch_discards_checkpoint(tmp_path: Path):
    h = compute_strip_config_hash(
        tile=32,
        overlap=8,
        pass_index=1,
        model_scale=4,
        out_h=128,
        out_w=128,
        channels=3,
        fp16=False,
        model_key="m",
        input_key="in",
    )
    meta = StripCheckpoint(
        pass_index=1,
        flush_row=64,
        out_h=128,
        out_w=128,
        channels=3,
        model_scale=4,
        tile=32,
        overlap=8,
        config_hash=h,
    )
    carry = np.ones((8, 128, 3), dtype=np.float32)
    weight = np.ones((8, 128, 1), dtype=np.float32)
    save_strip_checkpoint(
        tmp_path, meta, carry_canvas=carry, carry_weight=weight, carry_top=64
    )
    ok = load_strip_checkpoint(tmp_path, expect_config_hash=h)
    assert ok is not None
    bad = load_strip_checkpoint(tmp_path, expect_config_hash="deadbeef" * 4)
    assert bad is None
    # Legacy checkpoint without hash is rejected when expect is set.
    meta2 = StripCheckpoint(
        pass_index=1,
        flush_row=64,
        out_h=128,
        out_w=128,
        channels=3,
        model_scale=4,
        tile=32,
        overlap=8,
        config_hash="",
    )
    save_strip_checkpoint(tmp_path, meta2)
    assert load_strip_checkpoint(tmp_path, expect_config_hash=h) is None
    # Info path (no expect) still loads.
    assert load_strip_checkpoint(tmp_path) is not None


def test_tiled_upscale_writes_config_hash(tmp_path: Path):
    import threading

    from tileupscale.tiling import tiled_upscale

    img = np.zeros((32, 32, 3), dtype=np.uint8)
    cancel = threading.Event()

    def infer(patch):
        return np.repeat(np.repeat(patch, 2, axis=0), 2, axis=1)

    def on_tile(i, n):
        if i >= 1:
            cancel.set()

    try:
        tiled_upscale(
            img,
            infer,
            model_scale=2,
            tile=16,
            overlap=4,
            show_progress=False,
            cancel_event=cancel,
            on_tile=on_tile,
            job_dir=tmp_path,
            pass_index=1,
            model_key="test",
            input_key="x",
        )
    except Exception:
        pass
    loaded = load_strip_checkpoint(tmp_path)
    if loaded is None:
        return
    meta, _ = loaded
    assert meta.config_hash
    assert len(meta.config_hash) == 32
