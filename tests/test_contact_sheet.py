"""C-005: compare writes one labelled contact sheet next to the per-model files."""

from pathlib import Path

from PIL import Image

from tileupscale.compare import make_contact_sheet


def _png(path: Path, size: tuple[int, int], colour: tuple[int, int, int]) -> Path:
    Image.new("RGB", size, colour).save(path)
    return path


def test_sheet_has_original_plus_each_variant(tmp_path):
    src = _png(tmp_path / "src.png", (64, 64), (10, 20, 30))
    rows = [
        {"label": "A", "seconds": 1.5, "path": str(_png(tmp_path / "a.png", (32, 32), (200, 0, 0)))},
        {"label": "B", "seconds": 2.0, "path": str(_png(tmp_path / "b.png", (32, 32), (0, 200, 0)))},
        {"label": "C", "seconds": 0.0, "path": None, "error": "boom"},
    ]
    out = make_contact_sheet(src, rows, tmp_path / "sheet.png", crop=(0, 0, 8, 8), columns=3)
    assert out is not None and out.is_file()
    w, h = Image.open(out).size
    # 3 cells (original + A + B) in one row of 32 px cells plus gaps and a label strip
    assert w == 3 * 32 + 4 * 6
    assert h == 1 * (32 + 22) + 2 * 6


def test_sheet_wraps_into_rows(tmp_path):
    src = _png(tmp_path / "src.png", (64, 64), (10, 20, 30))
    rows = [
        {"label": str(i), "seconds": 1, "path": str(_png(tmp_path / f"{i}.png", (16, 16), (i * 40, 0, 0)))}
        for i in range(4)
    ]
    out = make_contact_sheet(src, rows, tmp_path / "sheet.png", crop=(0, 0, 4, 4), columns=3)
    assert Image.open(out).size[1] == 2 * (16 + 22) + 3 * 6  # 5 cells -> 2 rows


def test_no_successful_variant_gives_no_sheet(tmp_path):
    src = _png(tmp_path / "src.png", (64, 64), (0, 0, 0))
    rows = [{"label": "A", "seconds": 0, "path": None, "error": "x"}]
    assert make_contact_sheet(src, rows, tmp_path / "s.png", crop=(0, 0, 4, 4)) is None
    assert not (tmp_path / "s.png").exists()
