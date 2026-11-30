"""C-001 Step 3: tiling stays free of torch; TilePredictor protocol works."""

from __future__ import annotations

import numpy as np

from tileupscale.backends.predictor import TilePredictor
from tileupscale.tiling import tiled_upscale


def test_tiling_module_does_not_import_torch():
    import tileupscale.tiling as tiling

    # Importing tiling must not pull torch into sys.modules via tiling itself.
    # (torch may already be loaded by the test process — check source graph.)
    src = open(tiling.__file__, encoding="utf-8").read()
    assert "import torch" not in src
    assert "make_infer_fn" in src  # re-export only


def test_dummy_predictor_protocol_and_seams():
    def infer(patch: np.ndarray) -> np.ndarray:
        return np.repeat(np.repeat(patch, 2, axis=0), 2, axis=1)

    assert isinstance(infer, TilePredictor)
    img = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
    out = tiled_upscale(img, infer, model_scale=2, tile=8, overlap=2, show_progress=False)
    assert out.shape == (32, 32, 3)
