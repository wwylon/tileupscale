# HTTP & MCP API

## FastAPI server

Start with `tileupscale serve` (default `http://127.0.0.1:8787`). Prefer this over legacy `tileupscale ui` (Gradio).

Bind is loopback by default. Non-loopback `--host` requires `UPSCALE_ALLOW_REMOTE=1` (API is unauthenticated). Prefer a reverse proxy with auth if you ever bind beyond localhost.

Browser protection: requests whose `Host` is not `localhost`, an IP address or a name in `UPSCALE_ALLOWED_HOSTS` (comma-separated) get 403, and so do state-changing requests from another origin. Scripts and MCP clients send no `Origin` header and are unaffected. A reverse proxy must pass the original `Host`, and that name must be listed. `UPSCALE_ALLOW_REMOTE=1` turns the host check off.

**Jobs directory:** `%LOCALAPPDATA%/Upscale/jobs` (or `$XDG_DATA_HOME/Upscale/jobs`), overridable via `UPSCALE_JOBS_DIR`.

**SSE** (`/events`) is session-scoped to the in-memory job worker — reconnect after process restart returns 404; use `GET /api/jobs/interrupted` + `resume-checkpoint` for strip resume.

**Zip** resolves results from disk via the job id even after in-memory eviction (as long as `result.*` remains under the jobs root).

**Resume-checkpoint** sets an explicit `resume_from_checkpoint` flag so strip tiling reopens the output mmap with `r+` instead of truncating.

**Torch vs ONNX:** see [help/backends.md](help/backends.md). ONNX/slim: auto tile prefers CUDA free VRAM when available else host RAM; no continuous DNI; no `--blend-model`; Lanczos alpha only (`--sr-alpha` warned and ignored).

**Upload validation:** `/api/jobs`, `/api/compare`, `/api/suggest`, and `/api/decode-preview` all reject vector inputs and unknown suffixes via the same `require_raster_suffix` / `is_vector_input` guards.

**Print size:** send `print_size` (such as `60x90cm`, `8.5x11in`, `200x300mm`) with `print_dpi` (default 300) instead of `scale`. The image is fitted inside the paper, which turns with the image, and the result is tagged with that DPI.

**Pixel budget:** `POST /api/jobs` resolves output size from the uploaded image + settings (scale / target / W×H) and returns **400** if it exceeds ~200 megapixels (same as CLI `job_prep`).

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Redirect to `/{locale}/` (cookie / Accept-Language / `en`) |
| GET | `/{locale}/` | Web UI simple view for an enabled locale (`en`, `pl`) |
| GET | `/{locale}/{page}.html` | Static UI pages (`index`, `simple`, `library`, `cli`) |
| GET | `/{page}.html` | Legacy redirect to `/{locale}/{page}.html` |
| POST | `/api/jobs` | Upload image + JSON `settings`, returns `{id}` |
| GET | `/api/jobs` | All jobs with files on disk (active first), disk use, free space |
| DELETE | `/api/jobs/{id}` | Delete a finished job and its files; 409 while it is active |
| POST | `/api/jobs/{id}/open-folder` | Show the job folder in the file manager; only from the same computer |
| GET | `/api/jobs/{id}/tiles` | Exported tile pyramid (`export_tiles`) as a ZIP |
| GET | `/api/jobs/{id}` | Job state / last pct / CLI hint |
| GET | `/api/jobs/{id}/events` | SSE progress stream |
| POST | `/api/jobs/{id}/cancel` | Cooperative cancel |
| POST | `/api/jobs/{id}/pause` | Pause between tiles |
| POST | `/api/jobs/{id}/resume` | Resume after pause (`type: resumed` event) |
| GET | `/api/jobs/interrupted` | Jobs with on-disk strip checkpoints |
| POST | `/api/jobs/{id}/resume-checkpoint` | Re-queue cancelled/error job from strip flush_row |
| GET | `/api/jobs/{id}/result` | Output file |
| GET | `/api/jobs/{id}/preview` | Input thumbnail |
| GET | `/api/jobs/{id}/display` | Result preview ≤4096 edge |
| GET | `/api/jobs/{id}/quality` | Difference from a Lanczos resize of the input; writes `quality_diff.png` |
| GET | `/api/jobs/{id}/passes/{n}` | Mid-pass preview |
| POST | `/api/estimate` | Time / VRAM fit estimate |
| POST | `/api/preflight` | Structured resource / sizing check before queue (`ok`, `checks`, target size) |
| POST | `/api/decode-preview` | Decode exotic formats to PNG preview |
| GET | `/api/models` | Model catalog |
| POST | `/api/models` | Add external model (name `^[A-Za-z0-9._-]+$`; https allowlisted hosts only) |
| POST | `/api/models/upload` | Multipart weights upload + register |
| POST | `/api/models/{name}/download` | Download built-in weights |
| GET | `/api/algorithms` | Classical / plugin algorithms (`algorithms` names + `items` metadata) |
| GET | `/api/system` | Device / VRAM / auto tile |
| GET | `/api/about` | App / models dir summary |
| GET | `/api/license` | MIT text |
| GET | `/api/updates` | Optional update check |
| GET | `/api/help` | Help topic index |
| GET | `/api/help/{topic}` | Help markdown (path-confined) |
| GET | `/api/locales/{code}` | UI locale JSON (path-confined) |
| GET | `/api/presets` | Target & option presets |
| POST | `/api/presets/apply` | Resolve preset → settings fragment |
| POST | `/api/suggest` | Model suggestion from upload |
| POST | `/api/benchmark` | Tiny-crop timing (path must be under jobs temp) |
| POST | `/api/compare` | Start crop compare (returns `{id}` immediately) |
| GET | `/api/compare/{id}/status` | Compare state / results (`running`/`done`/`cancelled`) |
| POST | `/api/compare/{id}/cancel` | Cancel an in-flight compare |
| GET | `/api/compare/{id}/{model}` | Compare result image |
| POST | `/api/zip` | Zip completed job results (`job_ids`) |
| GET | `/mcp` | MCP tool **catalog** only (not streamable HTTP MCP) |

Job `settings` follow `JobSettings`. `name_pattern` defaults to `null` so the server writes `result{ext}` unless a pattern is set.

Limits (env override): `UPSCALE_MAX_UPLOAD_BYTES`, `UPSCALE_MAX_QUEUE`, `UPSCALE_MAX_JOBS` (1000), `UPSCALE_JOB_TTL_S` (6 h after a job finishes), `UPSCALE_CHECKPOINT_TTL_S` (7 days for jobs that can still be resumed), `UPSCALE_MIN_FREE_BYTES` (new jobs get 507 below 1 GB free). A comparison takes at most 16 variants at up to 16x, 4 at a time.

`UPSCALE_HIDE_PATHS=1` returns file names instead of full paths, for public hosts. `UPSCALE_MODEL_CACHE=0` loads the model again for every image instead of keeping the last one in memory.

## MCP (stdio)

```bash
pip install tileupscale
tileupscale mcp
```

Tools: `inspect_image` (read-only: size, megapixels, print sizes at 72–600 DPI, suggested model), `estimate_upscale` (dry run: sizes, passes, time, resource check; accepts `scale`, `target_size` or `print_size` + `dpi`), `start_upscale` / `job_status` / `list_jobs` / `cancel_job` (background jobs), `upscale_image` and `batch_upscale` (blocking), `compare_models` (returns `contact_sheet`: path of the labelled comparison image), `list_models`, `add_model`, `system_info`, `doctor` (health report with advice), `get_help`.

This is a **subset** of the HTTP job API (scale/model/device/half primarily). Full filters/crop/format live on REST. `GET /mcp` is a JSON catalog for discovery, not an HTTP MCP transport.

`start_upscale` returns a `job_id` at once; poll `job_status` (`state`: `queued`, `running`, `done`, `error`, `cancelled`; plus `pct` 0–1, `eta_s`, `output`, `error`). Jobs run one at a time on one worker, so extra jobs wait as `queued`; records live in memory for the session and the newest 50 finished ones are kept. `cancel_job` stops a queued or running job. `upscale_image` and `batch_upscale` still block until done; `cancel_job` can stop them only if the client sends it while they run.

An agent skill file for these tools is in [`skills/tileupscale/SKILL.md`](../skills/tileupscale/SKILL.md).
