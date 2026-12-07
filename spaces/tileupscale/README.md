---
title: tileupscale demo
emoji: 🔍
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: "6.33.0"
python_version: "3.12.12"
app_file: app.py
pinned: false
license: mit
short_description: The tileupscale web app, online with demo limits
---

# tileupscale — online demo

The [tileupscale](https://tileupscale.dev/) web app, running online with limits:

- Models: `4x-spanx4-ch48`, `RealESRGAN_x4plus`, `RealESRGAN_x4plus_anime_6B`,
  `realesr-general-wdn-x4v3`
- Input up to **4 megapixels**, upscaled at full resolution; results up to 8192 px and 8x
- Switched off (a pop-up explains why): adding models, model comparison, benchmark,
  pause and resume, ZIP download, face restore
- A first visit opens with a small example already upscaled
- Runs on ZeroGPU: daily GPU time is limited per visitor
- Uploads and results are temporary; old jobs are cleared after about 30 minutes

## Deploy (maintainer)

```bash
hf upload wwylon/tileupscale spaces/tileupscale . --repo-type=space --exclude "__pycache__/*"
```

Hardware (ZeroGPU) is selected in the Space settings, not in this file.

For unlimited local use:

```bash
pip install tileupscale
tileupscale serve
```

Homepage: https://tileupscale.dev/ · GitHub: https://github.com/wwylon/tileupscale
