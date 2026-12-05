# First run

## Python (pip)

1. Install: `pip install tileupscale`, then `tileupscale setup` (downloads the default model, checks the GPU).
2. Run `tileupscale models list` — first upscale downloads weights into your per-user data folder (Windows: `%LOCALAPPDATA%\Upscale\models`; set `UPSCALE_MODELS_DIR` to change it).
3. Try `tileupscale suggest samples/tiny.png` for a model hint.
4. Upscale: `tileupscale input.png out.png --scale 4 --cpu` on machines without CUDA.
5. Web UI: `tileupscale serve` → http://127.0.0.1:8787/en/ (opens **Simple** by default; last **Simple** / **Advanced** choice is remembered).
6. Folder automation: `tileupscale batch ./in ./out -s 4` or `tileupscale watch ./in ./out -s 4`.

Use `tileupscale presets list` for FHD/4K targets.

## Windows desktop (ONNX slim)

No Python, Torch, or Ollama. Install the Setup or unzip the portable build from [Releases](https://github.com/wwylon/tileupscale/releases).

1. First upscale (or **Models → Download now**) fetches `4x-spanx4-ch48.onnx` from GitHub Releases into `%LOCALAPPDATA%\Upscale\models`.
2. Or download that `.onnx` yourself from the same Release and place it in that folder (**Models → Open models folder**).
3. Classical resize works with no model file.
