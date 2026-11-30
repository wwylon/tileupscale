"""C-001 Step 1: geometry helpers agree across preflight and job prep."""

from __future__ import annotations

from tileupscale.config import UpscaleConfig
from tileupscale.estimates import output_dimensions
from tileupscale.geometry import (
    compute_passes,
    resolve_scale_and_targets,
    scaled_size,
)


def test_resolve_scale_and_targets_matches_estimates_scale():
    cfg = UpscaleConfig(scale=4.0)
    scale, tw, th = resolve_scale_and_targets(cfg, 100, 50)
    ow, oh, eff = output_dimensions(100, 50, scale=4.0)
    assert (tw, th, scale) == (ow, oh, eff)


def test_resolve_scale_and_targets_matches_estimates_target_size():
    cfg = UpscaleConfig(target_size=800)
    scale, tw, th = resolve_scale_and_targets(cfg, 200, 100)
    ow, oh, eff = output_dimensions(200, 100, target_size=800)
    assert (tw, th, scale) == (ow, oh, eff)


def test_resolve_scale_and_targets_matches_estimates_wh():
    cfg = UpscaleConfig(width=640, height=480)
    scale, tw, th = resolve_scale_and_targets(cfg, 320, 240)
    ow, oh, eff = output_dimensions(320, 240, width=640, height=480)
    assert (tw, th) == (ow, oh)
    assert abs(scale - eff) < 1e-9


def test_scaled_size_and_passes():
    assert scaled_size(10, 20, 2.5) == (25, 50)
    assert compute_passes(4.0, 4) == 1
    assert compute_passes(16.0, 4) == 2
