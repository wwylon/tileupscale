"""F-017: ONNX session.run is serialized per session."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from tileupscale.backends.onnx_rt import make_onnx_infer_fn


def test_onnx_infer_serializes_concurrent_runs():
    lock = threading.Lock()
    active = {"n": 0, "max": 0}
    gate = threading.Lock()

    class FakeSession:
        def run(self, _outs, feeds):
            with gate:
                active["n"] += 1
                active["max"] = max(active["max"], active["n"])
            # Hold briefly so overlapping calls would bump max > 1 without the lock.
            import time

            time.sleep(0.02)
            x = feeds["input"]
            y = np.repeat(np.repeat(x, 2, axis=2), 2, axis=3)
            with gate:
                active["n"] -= 1
            return [y]

        def get_inputs(self):
            class I:
                name = "input"

            return [I()]

    infer = make_onnx_infer_fn(FakeSession(), "input", run_lock=lock)
    patch = np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8)

    def once():
        out = infer(patch)
        assert out.shape == (32, 32, 3)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: once(), range(8)))

    assert active["max"] == 1
