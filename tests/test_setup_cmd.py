from __future__ import annotations

from click.testing import CliRunner

from tileupscale import setup_check
from tileupscale.cli import cli


def test_setup_downloads_default_model_and_reports(monkeypatch, tmp_path):
    seen = []

    def fake_ensure(name, weights_dir):
        seen.append((name, weights_dir))
        return tmp_path / f"{name}.pth"

    monkeypatch.setattr("tileupscale.models.ensure_model", fake_ensure)
    monkeypatch.setattr("tileupscale.cli.ensure_model", fake_ensure, raising=False)
    monkeypatch.setattr(setup_check, "gpu_report", lambda: ["device line"])
    result = CliRunner().invoke(cli, ["setup", "--weights-dir", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert seen == [("RealESRGAN_x4plus", tmp_path)]
    assert "device line" in result.output


def test_gpu_report_suggests_cuda_build(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(setup_check.sys, "platform", "win32")
    monkeypatch.setattr(setup_check.shutil, "which", lambda _: "nvidia-smi")

    assert setup_check.CUDA_FIX in "\n".join(setup_check.gpu_report())
