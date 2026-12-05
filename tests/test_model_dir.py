from __future__ import annotations

from tileupscale import model_dir


def _setup(monkeypatch, tmp_path):
    monkeypatch.delenv("UPSCALE_MODELS_DIR", raising=False)
    user = tmp_path / "user"
    monkeypatch.setattr(model_dir, "user_models_dir", lambda: user)
    package = tmp_path / "site-packages" / "tileupscale"
    package.mkdir(parents=True)
    return package, user


def test_installed_package_uses_user_folder(monkeypatch, tmp_path):
    package, user = _setup(monkeypatch, tmp_path)
    assert model_dir.default_weights_dir(package) == user


def test_old_weights_stay_until_user_folder_exists(monkeypatch, tmp_path):
    package, user = _setup(monkeypatch, tmp_path)
    old = package.parent / "models"
    old.mkdir()
    (old / "a.pth").write_bytes(b"x")
    assert model_dir.default_weights_dir(package) == old
    user.mkdir()
    assert model_dir.default_weights_dir(package) == user


def test_checkout_and_override(monkeypatch, tmp_path):
    package, _ = _setup(monkeypatch, tmp_path)
    (package.parent / "pyproject.toml").write_text("")
    assert model_dir.default_weights_dir(package) == package.parent / "models"
    monkeypatch.setenv("UPSCALE_MODELS_DIR", str(tmp_path / "o"))
    assert model_dir.default_weights_dir(package) == tmp_path / "o"
