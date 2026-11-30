# Changelog

All notable changes to this project are documented here.
Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
this project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.7.0] - 2026-11-30

### Changed
- Renamed the Python package and command to `tileupscale` (matches the PyPI name). `import tileupscale`, `tileupscale …`, `python -m tileupscale`.
- Upscaling is now the default command: `tileupscale in.png out.png --scale 8` (the explicit `tileupscale upscale …` still works).
- Web UI defaults to the dark theme matching tileupscale.dev; light stays available in Settings.
- Site rebuilt with an interactive before/after slider and WebP crops (~0.6 MB of images instead of ~7 MB).

### Deprecated
- The `upscale` command, `python -m upscale` and `import upscale` remain as aliases and emit a deprecation warning on import. They will be removed in a future release.

## [0.6.2] - 2026-11-30

### Changed

- Marketing refresh: new hero/social/icon/wordmark, Simple Web UI screenshot, clearer compare legends, CLI/Web/MCP-first landing and README.
- README images use absolute `raw.githubusercontent.com/wwylon/tileupscale` URLs so PyPI renders the hero.
- Repository URLs and badges point at `wwylon/tileupscale`.

## [0.6.1] - 2026-11-30

### Changed

- Marketing proof panels: static ×8 / ×16 / ×32 detail crops (bicubic vs tileupscale) replace the old GIF; model `4x-spanx4-ch48` (SPAN), fits 6 GB VRAM.
- Landing (`site/`), README, and `llms.txt` rewritten around those panels, ~200 MP budget, formats, and local compare.

## [0.6.0] - 2026-11-29

### Changed

- **PyPI distribution renamed to `tileupscale`** (`pip install tileupscale`). Import name and CLI command stay `upscale`. The old `upscale` PyPI name is no longer this project’s release channel.
- Public brand and homepage: [tileupscale.dev](https://tileupscale.dev/) (GitHub Pages + custom domain when DNS is live).
- Marketing `site/` landing rebuilt for the tileupscale name; canonicals and `CNAME` point at `tileupscale.dev`.

## [0.5.2] - 2026-11-22

### Changed

- README install leads with `pip install upscale` / `pipx install upscale` (PyPI), plus Release and PyPI badges next to CI.
- `docs/develop.md` documents why `ui/vendor/babel.min.js` (~3 MB) is vendored for offline in-browser JSX.

## [0.5.1] - 2026-11-11

### Fixed

- Windows desktop app crashed on startup (`signal only works in main thread`); the server now registers Ctrl+C handlers only on the main thread.
- README no longer implies `upscale[slim]` removes PyTorch; the PyTorch-free build is the Windows desktop app.
- Build scripts no longer run the design-sync step that overwrote `ui/`; `scripts/sync_design_ui.py` now requires `--force`.


## [0.5.0] - 2026-11-11

### Changed

- **Renamed the Python package from `upscaler` to `upscale`** (import name, distribution name and command now match the repo). Use `import upscale` / `python -m upscale`.
- `LICENSE` is now plain MIT; third-party notes moved to `NOTICE`.
- Added package classifiers, homepage, issue/PR templates and Dependabot config; README documents the lighter `slim` install.

## [0.4.0] - 2026-11-09

### Added

- Web UI localization: every string keyed in `locales/`, language picker, Polish, Chinese and Arabic layouts (including right-to-left).
- Landing site (`site/`) deployed with GitHub Pages, `llms.txt`, and a shorter README.
- `uv.lock` for reproducible installs (`uv sync --locked`).

### Fixed

- Library model listing, resume gating, and Test-tab scale controls in the web UI.
- Job-safety and correctness fixes from a full review of the job API and tiling path.

### Changed

- README slimmed to install and first run; CLI and desktop details live in `docs/`.

## [0.3.0] - 2026-10-31

### Added

- CLI and library upscaler with chained Real-ESRGAN passes and feather-blended tiles.
- FastAPI web UI / job API (`upscale serve`), MCP stdio tools, and Windows slim desktop packaging path.
- Docs under `docs/` (API, help EN/PL), locales, and CI (ruff, mypy subset, pytest, CPU smoke).
