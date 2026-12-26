# Desktop smoke checklist (Windows)

Locale: shell opens `/{UPSCALE_LANG|system}/` (default `en`). Override with `$env:UPSCALE_LANG='pl'`.

## Dev mode (Python)

- [ ] `pip install -e ".[desktop,server]"` + `onnxruntime`
- [ ] `py -3 scripts/export_onnx.py 4x-spanx4-ch48`
- [ ] `$env:UPSCALE_BACKEND='onnx'; py -3 desktop/app.py` opens design UI
- [ ] Upscale a small PNG; before/after shows result

*(2026-11-19 deep-review session: code path updated; checklist not re-run on a clean PC.)*

## Release slim build (ship this)

- [ ] `.\desktop\build_windows_slim.ps1`
- [ ] `dist\Upscale\` has **no** `torch*.dll`
- [ ] `py -3 scripts/check_desktop.py` passes (pages, model download, every TIFF kind)
- [ ] Onedir size well under ~400 MB (ideally &lt; 150 MB)
- [ ] `Upscale-Setup-slim.exe` or portable zip installs/runs without Python
- [ ] First upscale (or Models → Download now) fetches `4x-spanx4-ch48.onnx` from GitHub Releases into `%LOCALAPPDATA%\Upscale\models` (or place the Release asset there manually)
- [ ] Banner/help mention Releases — not Torch/Ollama
- [ ] Upscale works on CPU (and DirectML if ORT reports it)

## Do not ship

- Torch/CUDA PyInstaller builds from `build_windows.ps1` (multi‑GB) — local experiment only.
