# Changelog

All notable changes to this project are documented here.
Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
this project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.9.3] - 2026-12-31

### Fixed
- Privacy: the web UI, the desktop app and the website no longer load fonts from Google; the fonts ship with tileupscale.

### Changed
- The privacy wording is exact now: your pictures stay on your computer, and the app goes online only for model downloads and an update check you start. The README says that the Windows app window (Microsoft Edge WebView2) contacts Microsoft on its own.

## [0.9.2] - 2026-12-26

### Changed
- Half precision is now automatic: on for NVIDIA RTX cards with the RealESRGAN models it was tested on, off otherwise. `--no-half` turns it off; `--half` still forces it on. The Web UI, the HTTP API and the MCP tools follow the same rule when nothing is chosen.
- Windows desktop build: `build_windows_slim.ps1 -Python PATH` builds from a chosen environment, so the shipped packages can come from the lock file.
- README: x16 and x32 comparisons, how the tiles work, and a first GPU timing.

### Fixed
- Half precision is no longer used with SPAN models (`--fast`), HAT or UltraSharpV2, even with `--half` or a `--gpu` preset. HAT and UltraSharpV2 gave ruined pictures with it, SPAN gave wrong pixels on noise and fine patterns.
- Windows desktop build: the first installer since 0.8.4, with the fixes and security updates made since then.

## [0.9.1] - 2026-12-23

### Changed
- Python 3.11 or newer is required. Python 3.10 no longer gets security updates, and the fixed Pillow and filelock do not support it. On 3.10, pip installs tileupscale 0.9.0.

### Fixed
- With Pillow 13, strips of one image could be resized in a different order and not match where they meet. The order is now fixed; results are the same as with Pillow 12.

### Security
- Development lock file: Pillow 13.0.0, filelock 4.7.0, gradio 6.34.0 (which replaces orjson with meteorjson).

## [0.9.0] - 2026-12-23

### Fixed
- Results are no longer deleted too early: a job's age counts from when it finishes, and large batches keep all results.
- An error while a web job starts no longer stops every later job.
- `batch` and `watch` check the real output name first: no silent overwriting, no repeated work, no loop when `watch` gets the same input and output folder.
- Files are written under a temporary name first, so a crash cannot leave a broken result.
- Results above 179 megapixels can be previewed and used as input again.
- `--dry-run` uses `--crop`, `--fast` and the output format; memory estimates follow the real passes; rotated phone photos show the right size.
- Resuming never reuses pass files made with other settings.
- A tile size lowered after running out of memory is kept for the following passes.
- A comparison or benchmark no longer hangs behind a paused job.
- Strength blend and film grain round instead of cutting off (they darkened by up to one level). Transparent images saved as JPEG get a white background. PNG and JPEG keep the DPI value.
- 16-bit PNG input keeps its full depth with `--bit-depth 16` or `auto`, and 16-bit grayscale PNGs no longer turn white.
- The desktop app picks a free port when 8787 is used by another program.
- After a page reload, the web app finds its running jobs again.
- Windows app: download buttons can save files. The window had downloads switched off.
- Filters keep 16-bit detail; they used to round to 8 bits.
- `--print-size` writes the chosen DPI into the file, so it opens at that paper size.
- Web app: the CLI line shows `--algorithm` for classical methods.

### Added
- `--resume`, `--draft`, `--keep-metadata`, `--low-priority`, `batch --recursive` and `--device cuda:1`.
- Web app: 16-bit colour, keep metadata and draft. A batch is sent to the server ahead of time.
- Web app: a **Jobs** window (History → All jobs) with progress, time left, disk use, download, open folder, cancel and delete.
- Web app and API: size by paper (`print_size` + `print_dpi`) and zoomable tiles (Deep Zoom or XYZ), downloaded as a ZIP.
- Fully transparent areas skip the model.

### Changed
- `upscale a.png a.png` no longer replaces the original without asking; `--on-exists overwrite` allows it.
- `--bit-depth auto` with a 16-bit PNG now writes a 16-bit TIFF, as it already did for TIFF input.
- Much less memory: 2x output no longer builds the full 4x image, and strength and filters work in row bands (strength 13x → 1.6x the image size in our benchmark, filters 20x → 2.6x).
- The model stays loaded between images of a batch, and is freed after 5 idle minutes in the web and MCP servers.
- NVIDIA GPUs: tiles are sent as bytes. With half precision RealESRGAN ran about 1.5x faster on an RTX 1000 laptop GPU.
- PNG saving is faster, for files 5–11% larger.
- `--denoise` is off unless you set it. Exactly 0.5 still means off in this release, with a warning.
- `psutil` is now installed, so memory checks have real numbers.

### Deprecated
- The Gradio UI (`tileupscale ui --gradio`) will be removed in a later release. Use `tileupscale serve`.

### Removed
- The "seam score" in the web app and API: it did not measure tile seams.

## [0.8.7] - 2026-12-21

### Changed
- README and landing page: a central "try it online" block for the Hugging Face demo, with its limits.

## [0.8.6] - 2026-12-19

### Changed
- README: plain first screen (what it is, one before/after panel, why), a Download table, a Models "best for" table and a "Tested on" table with measured CPU timings.

### Added
- Links to wwylon.com from the README, the site footer and the package URLs.
- `docs/model-licensing.md` (licence status per model, honest about what is unverified) and `docs/hardware-support.md` (measured, run-but-not-timed, not tested).

## [0.8.5] - 2026-12-09

### Changed
- MCP: every tool now has a full description (when to use it instead of another tool, what it writes, what it returns), described parameters, and read-only/destructive/idempotent hints, so agents pick and call the tools correctly. Needs `mcp` 1.8 or newer.

## [0.8.4] - 2026-12-09

### Added
- MCP: `start_upscale`, `job_status` and `list_jobs` run an upscale in the background; `cancel_job` now stops queued and running jobs (before, it could not be called while a blocking tool ran).
- MCP: `inspect_image` reports size, print sizes at 72–600 DPI and a suggested model without running anything; `doctor` reports device, memory, disk and models with advice.
- `tileupscale doctor [--json]` prints the same health check.
- An agent skill file (`skills/tileupscale/SKILL.md`) and client set-up snippets in the README.

### Removed
- The face restore option (`--face-restore`, the `face_restore` setting and the `tileupscale[face]` extra). It never did anything; jobs and API calls that still send it are accepted and ignore it.

## [0.8.3] - 2026-12-09

### Security
- Local server: other web pages can no longer send requests to it, and unknown host names are refused (`UPSCALE_ALLOWED_HOSTS` adds names, for example behind a reverse proxy).
- Local server: a job id such as `C:` could reach files outside the jobs folder on Windows.
- Oversized uploads are refused before they are read into memory.

### Changed
- "Vectorize & scale" now warns that small text and thin lines often break.

### Fixed
- 16-bit: RGB and RGBA 16-bit TIFFs were processed as 8-bit. With `--bit-depth 16` or `auto` they now keep 16-bit precision.
- 16-bit: transparency was destroyed, resuming a stopped job could produce a black image, and some algorithms returned black.
- TIFF output keeps the source colour profile and DPI; CMYK and gray profiles are no longer attached to RGB results.
- Web UI: two open tabs no longer split a job's progress between them, and a reconnect no longer misses "done".
- MCP: `batch_upscale` into the source folder no longer overwrites the originals; a bad `compare_models` crop returns an error message.
- Tiled results are rounded instead of truncated (they were up to 1/255 darker). Jobs interrupted by an older version restart from the beginning.
- Batch ZIP download is much faster (images are no longer re-compressed); the server stays responsive while decoding large uploads.
- Pausing a queued job could stall the queue, and cancel plus resume could run a job twice.
- Errors mentioning words like "zoom" are no longer treated as out-of-memory.
- Online demo: abandoned uploads can no longer fill the queue, and cancel now stops the GPU work.
- Web UI: algorithm names and descriptions follow the chosen language instead of showing the server's English text.
- "Vectorize & scale" (`vectorize_scale`) crashed with `vtracer` 1.x; both 0.6 and 1.x are now supported.

## [0.8.2] - 2026-12-07

### Fixed
- Web UI viewer: zoomed in, the upscaled side now uses the full result (not the reduced preview) and sharp pixels, matching the original side.

## [0.8.1] - 2026-12-07

### Changed
- The Hugging Face Space now runs the web UI with demo limits instead of a small Gradio form; the website links to it.

### Fixed
- Web UI: after leaving the advanced view (for example to Models) and returning, a finished single-image result was lost and the original was shown labelled "Upscaled".

## [0.8.0] - 2026-12-07

0.7.9 was prepared but never published; its fixes are included here.

### Added
- `tileupscale compare` and the MCP `compare_models` tool now also write `compare_sheet.png` in the output folder: the source crop (nearest-neighbour) next to every model's result, each cell labelled with the model name and run time.

### Changed
- The MCP server works with both `mcp` 1.x (`FastMCP`) and 2.x (`MCPServer`); the dependency is `mcp>=1.0,<3`.
- Time estimate: CUDA SPAN speed set from a clean measurement (the old value was a lower bound from a contended run).

### Fixed
- On a fresh install of 0.7.5 to 0.7.8, `tileupscale mcp` could not start, because `mcp` 2.x removed `mcp.server.fastmcp`. The MCP tests now fail instead of skipping when the server class is missing.
- `--json-events`: model-download progress and other stray prints no longer mix into the JSON lines on stdout; they go to stderr.

## [0.7.8] - 2026-12-06

### Fixed
- Time estimates were far too optimistic before a first run on a machine (a 48 MP job on a 6 GB laptop GPU was estimated at 4-8 s and took 192 s). Default speeds now come from measurements and err slow, uncalibrated ranges are wider and say so, and CLI/MCP runs now teach the estimator like web jobs do.
- System info no longer crashes when CUDA is reported but no GPU is usable (for example `CUDA_VISIBLE_DEVICES` empty); VRAM is reported as unknown.

### Changed
- Headline claims now state only what is measured: a 48-megapixel (8000x6000) result runs on a 6 GB GPU, and tiled output blends to within 5/255 of a single pass (README, site, `llms.txt`). The unmeasured "zero seams, zero OOM" wording is removed.
- README: first-win table for CLI, Web UI and MCP.

### Added
- `tileupscale IN OUT --json-events`: progress as JSON lines (`started`, engine events, `completed` / `error`) for scripts and agents.
- `tileupscale IN OUT --dry-run [--json]` and MCP tool `estimate_upscale`: output size, pass count, time range and resource check before running; nothing is written.
- `--print-size 60x90cm|8.5x11in|200x300mm` with `--dpi` (default 300): fits the image inside the print size, keeping its aspect ratio.
- `server.json` for the Official MCP Registry (submission needs the next PyPI release, which carries the `mcp-name` line).

## [0.7.7] - 2026-12-06

### Changed
- Pip installs store model weights in a per-user folder (Windows `%LOCALAPPDATA%\Upscale\models`, macOS `~/Library/Application Support/Upscale/models`, Linux `~/.local/share/upscale/models`) instead of inside the Python install. `UPSCALE_MODELS_DIR` overrides it. Weights from earlier versions keep being used until the per-user folder exists.

### Added
- Windows desktop build rebuilt for 0.7.7 (`tileupscale-0.7.7-windows-setup-slim.exe` and portable zip on the release); the site button now points to it.

## [0.7.6] - 2026-12-05

### Fixed
- PyPI installs now include the Web UI, translations and help pages; `tileupscale serve` had no interface in 0.7.5 and likely earlier.

## [0.7.5] - 2026-12-05

### Added
- `tileupscale setup` downloads the default model and reports whether the GPU is usable, with the fix if not.

### Fixed
- Commands could take minutes to start on machines with a large system temp folder: startup cleanup now only enters tileupscale's own temp folders.

### Changed
- `pip install tileupscale` now includes the Web UI and MCP server. The `[server]` and `[mcp]` extras still work.

## [0.7.4] - 2026-12-05

### Added
- Chinese and Arabic translations brought up to date.
- Localized preset names, model descriptions, desktop menu and Windows installer.

### Fixed
- Previously untranslated strings in the Web UI (including parameter sweep).
- `web.bat` refuses to start when its port is already taken.
- `tileupscale.__version__` and the About panel report the released version.

## [0.7.3] - 2026-11-30

### Added
- `--batch-size N` — optional tile micro-batching on CUDA when VRAM allows.
- `--export-tiles xyz` — XYZ tile pyramid sidecar (alongside existing DZI).
- GPU preset `mps` for Apple Silicon (`--device mps` / `--gpu` presets).
- Advanced Web UI seam-score tag from `/api/jobs/{id}/quality`.
- Windows ONNX slim desktop artifacts on GitHub Releases (`*-windows-setup-slim.exe`, portable zip, SPAN `.onnx`); landing CTA restored.
- Slim/ONNX first-run: SPAN `.onnx` downloads from GitHub Releases (hash-pinned).

### Fixed
- 16-bit / float01 SR path handling for print/archival outputs.
- ONNX Runtime session lock for concurrent tile inference.
- Orphan temp-dir GC after interrupted jobs.
- Strip checkpoint resume rejects mismatched `config_hash`.

### Changed
- In-app help (`docs/help/`, EN+PL) covers `watch`, face restore, `--bit-depth`, and tile exports.
- Shared job geometry / config resolver across CLI, REST, and MCP (internal; same CLI surface).

## [0.7.2] - 2026-11-30

### Added
- `tileupscale watch IN OUT` — poll a folder for new images (same path as `batch`; `--once` for tests/cron).
- `--face-restore` (GFPGAN via spandrel; opt-in `tileupscale[face]`).
- `--bit-depth 8|16|auto` — uint16 BigTIFF output for print/archival.
- `--export-tiles dzi` — Deep Zoom pyramid sidecar for huge outs.
- Restricted Hugging Face Space scaffold under `spaces/tileupscale/`.
- Landing page: Upscayl/ComfyUI comparison, JSON-LD `SoftwareApplication`, outcome-led hero/meta.

### Changed
- README / PyPI description / Web UI dropzone copy emphasize 16K+ BigTIFF, zero OOM, zero uploads.
- `4xNomosUni_span_multijpg` SHA-256 pinned (no longer a PLACEHOLDER).

## [0.7.1] - 2026-11-30

### Fixed
- Site: interface tabs (CLI / Python / Web UI / MCP) now switch panels.

### Added
- GPU memory presets from 2 GB to 80 GB, plus `cpu`: `--gpu 6gb` picks tile size, fp16 and device; `tileupscale presets gpus` lists them and marks the one that fits this machine. Also in the Web UI (Advanced › GPU memory preset) and `/api/presets` (`gpus`, `kind: "gpu"` in `/api/presets/apply`).
- Clear notice in the CLI log and both Web UI views when no GPU is found: upscaling still works on the CPU, just much slower.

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
