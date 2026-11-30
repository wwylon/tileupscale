"""TilePredictor protocol — tiling stays backend-agnostic (C-001)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class TilePredictor(Protocol):
    """Callable patch → upscaled patch; optional micro-batch helper."""

    def __call__(self, patch: np.ndarray) -> np.ndarray: ...

    # Optional attribute used by tiled_upscale when batch_size > 1:
    # infer_batch: Callable[[list[np.ndarray]], list[np.ndarray]]
