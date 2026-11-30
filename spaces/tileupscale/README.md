---
title: tileupscale demo
emoji: 🔍
colorFrom: teal
colorTo: gray
sdk: gradio
sdk_version: "4.44.0"
app_file: app.py
pinned: false
license: mit
short_description: Restricted CPU demo of tileupscale (SPAN, max 512px)
---

# tileupscale — live demo (restricted)

Zero-install preview of [tileupscale](https://tileupscale.dev/). **Not** the full product:

- Model: `4x-spanx4-ch48` only
- Max input long edge: **512 px**
- CPU / ZeroGPU — expect slow jobs

For unlimited local use:

```bash
pip install tileupscale
tileupscale serve
```

Homepage: https://tileupscale.dev/ · GitHub: https://github.com/wwylon/tileupscale
