from __future__ import annotations

from click.testing import CliRunner

from tileupscale import system
from tileupscale.cli import cli
from tileupscale.schema import SystemInfo
from tileupscale.system import doctor_report


def _info(**kw) -> SystemInfo:
    base = dict(
        device="cuda:0", cuda_available=True, gpu_name="Test GPU", vram_total_mb=8192,
        vram_free_mb=7000, ram_total_mb=32000, ram_available_mb=16000, disk_free_mb=200_000,
        auto_tile=512, models_dir="m", backend="torch",
    )
    base.update(kw)
    return SystemInfo(**base)


def test_healthy_machine_has_no_advice():
    r = doctor_report(_info(), ["RealESRGAN_x4plus"])
    assert r["healthy"] and r["advice"] == []
    assert r["recommended_tile"] == 512 and r["gpu_preset"] == "8gb"
    assert r["system"]["vram_total_mb"] == 8192 and r["system"]["backend"] == "torch"


def test_cpu_only_low_disk_no_models():
    r = doctor_report(
        _info(device="cpu", cuda_available=False, gpu_name=None, vram_total_mb=None,
              vram_free_mb=None, disk_free_mb=2000, ram_available_mb=1000),
        [],
    )
    text = " ".join(r["advice"])
    assert not r["healthy"]
    assert "--fast" in text and "2000 MB free" in text and "No model downloaded" in text
    assert "1000 MB RAM" in text


def test_busy_gpu_memory_warns():
    r = doctor_report(_info(vram_free_mb=1000), ["x"])
    assert any("GPU memory" in a for a in r["advice"])


def test_onnx_gpu_counts_as_gpu():
    r = doctor_report(_info(device="onnx/directml", cuda_available=False, backend="onnx",
                            vram_total_mb=None, vram_free_mb=None, gpu_name="DirectML"), ["x"])
    assert r["healthy"]


def test_cli_doctor_prints_checks(monkeypatch):
    monkeypatch.setattr(system, "gather_system_info", lambda **k: _info(device="cpu", cuda_available=False, vram_total_mb=None))
    monkeypatch.setattr("tileupscale.models.all_models", lambda *a, **k: {})
    out = CliRunner().invoke(cli, ["doctor"])
    assert out.exit_code == 0
    assert "[!!] device" in out.output and "Suggested tile size" in out.output
    js = CliRunner().invoke(cli, ["doctor", "--json"])
    assert '"healthy": false' in js.output
