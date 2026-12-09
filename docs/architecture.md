# Architecture

One engine, four front ends (CLI, web API, MCP, Hugging Face Space).

## Flow

`engine.execute` → `job_prep.prepare_job` (load, crop, pre-filters, seamless pad)
→ `pipeline.run` (passes) → `tiling.tiled_upscale` (strip-wise feathered blend)
→ `job_prep.finalize_result` (resize, strength, post-filters, save).

| Area | Modules |
|---|---|
| Front ends | `cli.py`, `server.py` + `api/`, `mcp_server.py`, `desktop/app.py`, `spaces/tileupscale/` |
| Settings | `schema.py`, `config.py`, `config_resolver.py`, `presets.py`, `naming.py` |
| Core | `engine.py`, `job_prep.py`, `pipeline.py`, `tiling.py`, `geometry.py`, `run_context.py` |
| Inference | `models.py`, `backends/` (Torch, ONNX Runtime), `infer_util.py`, `weight_blend.py` |
| Non-neural | `algorithms/` (built-in resizers and plugins) |
| Images | `io_utils.py`, `alpha_policy.py`, `filters.py`, `face_restore.py`, `dzi.py` |
| Resume and temp files | `checkpoint.py`, `memmap_util.py`, `temp_gc.py` |
| Job service | `server.py` (queue, worker), `events.py` (progress log), `api/uploads.py` |

## Pixel types

8-bit jobs use `uint8`; 16-bit jobs use `float32` in [0, 1]. Convert with
`io_utils.to_uint8`; never cast float pixels with `astype(np.uint8)`.

## Local server security

No authentication. `api/guard.py` checks `Host` (DNS rebinding) and `Origin`
(cross-site requests); job ids are an allow-list (`server._safe_job_dir`);
uploads are size-limited (`api/uploads.py`). See [api.md](api.md).

## Compatibility points

Tests and the Space replace attributes on `tileupscale.server` (`JOBS_ROOT`, `_jobs`,
`_ensure_worker`, `_job_queue`). Moving them needs both updated in the same change.
The Space installs a pinned release from PyPI.
