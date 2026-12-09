from __future__ import annotations

import pytest
from PIL import Image

from tileupscale.estimates import print_sizes
from tileupscale.image_report import inspect_image_report


def test_report_matches_print_table(tmp_path):
    p = tmp_path / "a.png"
    Image.new("RGB", (3000, 2000), (120, 90, 60)).save(p, dpi=(300, 300))
    r = inspect_image_report(p)
    assert (r["width"], r["height"]) == (3000, 2000)
    assert r["megapixels"] == 6.0
    assert r["dpi_tag"] == [300, 300]
    assert r["has_alpha"] is False and r["bit_depth"] == 8
    at300 = next(s for s in print_sizes(3000, 2000) if s.dpi == 300)
    assert r["print_at_300dpi_cm"] == [at300.width_cm, at300.height_cm]
    assert r["print_at_300dpi_after_4x_cm"][0] == pytest.approx(at300.width_cm * 4, rel=0.01)
    assert r["max_scale_within_budget"] == pytest.approx((200_000_000 / 6_000_000) ** 0.5, abs=0.01)
    assert r["suggested_model"] and r["recommendation"]


def test_alpha_and_missing_file(tmp_path):
    p = tmp_path / "b.png"
    Image.new("RGBA", (64, 64), (0, 0, 0, 0)).save(p)
    assert inspect_image_report(p)["has_alpha"] is True
    with pytest.raises(FileNotFoundError):
        inspect_image_report(tmp_path / "none.png")


def test_huge_image_leaves_little_headroom(tmp_path):
    p = tmp_path / "c.png"
    Image.new("L", (9000, 9000)).save(p)
    r = inspect_image_report(p)
    assert r["max_scale_within_budget"] < 2
    assert "200 megapixel" in r["recommendation"]
