# Model licensing

tileupscale is MIT-licensed. It ships **no model weights**: each model is downloaded on first use, from the
publisher's own host, and checked against a pinned SHA-256. The weights stay under the publisher's licence, not ours.
Read that licence before you sell, redistribute or build a product on the output of a model.

| Model | Best for | Source | Licence status |
|---|---|---|---|
| `RealESRGAN_x4plus` | Photos, general purpose (default) | [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | BSD-3-Clause (project code); weights: see upstream |
| `RealESRNet_x4plus` | Smoother result, less sharpening | Real-ESRGAN | as above |
| `RealESRGAN_x4plus_anime_6B` | Anime and illustration | Real-ESRGAN | as above |
| `realesr-general-x4v3` | Light general model, fewer artefacts | Real-ESRGAN | as above |
| `realesr-general-wdn-x4v3` | Noisy or compressed photos | Real-ESRGAN | as above |
| `realesr-animevideov3` | Anime frames | Real-ESRGAN | as above |
| `HAT-Real_GAN_sharper` | Highest fidelity, slow and heavy | HAT, weights hosted on Hugging Face (`anchuang`) | **not verified by us**, check upstream |
| `4x-spanx4-ch48` | Fast general baseline, CPU friendly (`--fast`) | SPAN, weights on OpenModelDB storage | **not verified by us**, check upstream |
| `4xNomosUni_span_multijpg` | Compressed JPEG photos, fast | community SPAN fine-tune | **not verified by us**, check upstream |
| `4x-UltraSharp`, `4x-UltraSharpV2`, `4x-ClearRealityV1` | Strong texture, community photo models | Hugging Face | **possibly non-commercial**, check upstream |

"Not verified by us" means we have not confirmed the licence of that exact weight file. Do not assume it allows
commercial use. The registry marks the uncertain community models with `license: check upstream`; the table above is the
complete list.

## External models you add yourself

`tileupscale models add` (or the MCP `add_model` tool) registers a weights file or an https link. Only add models
you trust: `.pth` files are Python pickles, which are a known risk, so prefer `.safetensors` or `.onnx` when the
publisher offers them, and give `--sha256` so a download is verified. The licence of an added model is yours to check.

## Third-party software

Dependencies (PyTorch, ONNX Runtime, spandrel, OpenCV, Pillow) keep their own licences. See [NOTICE](../NOTICE).
