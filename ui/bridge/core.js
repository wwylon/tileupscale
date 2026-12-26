/** Upscale bridge: shared helpers, server error texts, JobSettings mapping. Shares window.__UpscaleBridge (B) with the other parts. */
(function (B) {
  B.API = B.API != null ? B.API : "";
  // Methods the page calls as window.UpscaleBackend.*; every part adds its own.
  window.UpscaleBackend = B.actions = B.actions || {};

  /** Design sliders are often 0–100; API expects 0–1. */
  function _unit(v, fallback) {
    if (v == null || v === "") return fallback;
    const n = +v;
    if (Number.isNaN(n)) return fallback;
    return n > 1 ? n / 100 : n;
  }

  // Server error details (upscale/api, listed by `llm-localize server-copy`) -> catalogue keys.
  // Unknown text is shown as the server sent it.
  const SERVER_TEXT = {
    "No completed results to zip": () => i18n.t("server.compare.nothing_to_zip"),
    "Select at least one model, classical algorithm, or filter": () => i18n.t("server.compare.pick_one"),
    "Compare run not found": () => i18n.t("server.compare.run_missing"),
    "Compare result not found": () => i18n.t("server.compare.result_missing"),
    "Specify both width and height, or neither.": () => i18n.t("server.job.size_pair"),
    "Output dimensions exceed the pixel budget.": () => i18n.t("server.job.too_many_pixels"),
    "Scale exceeds the allowed maximum (64).": () => i18n.t("server.job.scale_max"),
    "Vector images are not supported. Rasterize to PNG, TIFF, or another supported bitmap format first.": () => i18n.t("server.job.vector"),
    "Could not read uploaded image": () => i18n.t("server.job.unreadable_upload"),
    "Job not found": () => i18n.t("server.job.missing"),
    "No strip checkpoint to resume": () => i18n.t("server.job.no_checkpoint"),
    "Input file missing for this job": () => i18n.t("server.job.input_missing"),
    "Input image is corrupt or unreadable; checkpoint cleared. Start a new upscale instead.": () => i18n.t("server.job.input_corrupt"),
    "Job is already active": () => i18n.t("server.job.already_active"),
    "job_ids required": () => i18n.t("server.compare.job_ids_required"),
    "too many jobs": () => i18n.t("server.compare.too_many_jobs"),
    "resuming from checkpoint": () => i18n.t("server.job.resuming"),
    "Result not ready": () => i18n.t("server.job.result_not_ready"),
    "Input not found": () => i18n.t("server.job.input_not_found"),
    "Preview not found": () => i18n.t("server.job.preview_missing"),
    "Display preview not ready": () => i18n.t("server.job.preview_not_ready"),
    "Pass preview not found": () => i18n.t("server.job.pass_preview_missing"),
    "Cancel the job before deleting it.": () => i18n.t("server.job.cancel_first"),
    "Some files are still in use. Try again in a moment.": () => i18n.t("server.job.files_in_use"),
    "Could not open the folder.": () => i18n.t("server.job.folder_failed"),
    "Folders open only on the computer that runs tileupscale.": () => i18n.t("server.job.folder_local_only"),
    "This job has no tiles.": () => i18n.t("server.job.no_tiles"),
  };

  const SERVER_PATTERNS = [
    [/^Output \S+ exceeds the [\d,]+ pixel budget\.$/, () => i18n.t("server.job.too_many_pixels")],
    [/^Invalid compare body: (.+)$/s, (m) => i18n.t("server.compare.bad_body", { reason: m[1] })],
    [/^Invalid settings JSON: (.+)$/s, (m) => i18n.t("server.job.bad_settings", { reason: m[1] })],
    [/^Upload exceeds limit of (\d+) bytes$/, (m) => i18n.t("server.upload.too_big", { bytes: m[1] })],
    [/^Job queue full \(max (\d+)\)$/, (m) => i18n.t("server.job.queue_full", { max: m[1] })],
    [/^Cannot pause job in state (\w+)$/, (m) => i18n.t("server.job.cannot_pause", { state: m[1] })],
    [/^Cannot resume job in state (\w+)$/, (m) => i18n.t("server.job.cannot_resume", { state: m[1] })],
    [/^Cannot resume-checkpoint from state (\w+)$/, (m) => i18n.t("server.job.cannot_resume_checkpoint", { state: m[1] })],
    [/^Refusing to shadow built-in model (.+)$/, (m) => i18n.t("server.model.shadows_builtin", { name: m[1] })],
    [/^Unsupported weights extension: (.+)$/, (m) => i18n.t("server.model.bad_extension", { ext: m[1] })],
    [/^Unknown model: (.+)$/, (m) => i18n.t("server.model.unknown", { name: m[1] })],
  ];

  async function serverError(res) {
    let text = await res.text();
    try {
      const j = JSON.parse(text);
      if (j && typeof j.detail === "string") text = j.detail;
    } catch (_) { /* plain text body */ }
    if (Object.hasOwn(SERVER_TEXT, text)) return new Error(SERVER_TEXT[text]());
    for (const [rx, fmt] of SERVER_PATTERNS) {
      const m = rx.exec(text);
      if (m) return new Error(fmt(m));
    }
    return new Error(text || String(res.status));
  }

  function isCancelledError(e) {
    return !!(e && (e.cancelled || /cancel/i.test(String(e.message || e))));
  }

  function fmtDims(w, h) {
    if (!w) return "—";
    return Number(w).toLocaleString("en") + "×" + Number(h).toLocaleString("en");
  }

  function revokeUrl(u) {
    if (u && typeof u === "string" && u.indexOf("blob:") === 0) {
      try {
        URL.revokeObjectURL(u);
      } catch (_) {}
    }
  }

  function revokeStateBlobs(comp, keys) {
    if (!comp || !comp.state) return;
    const s = comp.state;
    (keys || ["displayUrl", "urlAfter", "resultUrl", "url", "urlBefore"]).forEach((k) => {
      revokeUrl(s[k]);
    });
  }

  function settingsFromAdvanced(comp) {
    const s = comp.state;
    const k = typeof comp.curScale === "function" ? comp.curScale() : +s.scale || 4;
    const filt = s.filt || {};
    const f = (key) => (filt[key] && filt[key].on ? (filt[key].v || 0) / 100 : 0);
    const settings = {
      // A test crop must be enlarged like the whole image, not to the whole paper.
      scale: s.mode === "scale" || (s.mode === "print" && s.test) ? k : null,
      print_size: s.mode === "print" && !s.test ? +s.pw + "x" + +s.ph + (s.punit || "cm") : null,
      print_dpi: +s.dpi || 300,
      target_size: s.mode === "target" ? +s.target || null : null,
      width: s.mode === "dims" ? +s.dw || null : null,
      height: s.mode === "dims" ? +s.dh || null : null,
      model: s.model,
      format: s.fmt || "auto",
      quality: s.q || 90,
      tiff_compression: s.tiff || "lzw",
      // Advanced UI no longer exposes strength/blend; keep neutral defaults.
      strength: 1,
      // Only the general models have a denoise twin; 0.5 is the untouched slider.
      denoise: /^realesr-general/.test(s.model || "") && +s.denoise !== 0.5 ? _unit(s.denoise, null) : null,
      blend_model: null,
      blend: 0.5,
      device: s.device || "auto",
      half: s.half == null ? null : !!s.half, // null = automatic
      tile: s.tile === "auto" ? "auto" : +s.tile || "auto",
      overlap: +s.overlap || 32,
      filters: {
        pre_denoise: f("denoise"),
        jpeg_clean: f("jpeg"),
        deblur: f("deblur"),
        edge: f("edge"),
        grain: f("grain"),
        color_contrast: f("color"),
        halo_reduce: f("halo"),
        seamless: !!s.seamless,
      },
      mid_pass_previews: true,
      fast: !!s.fast,
      sr_alpha: !!s.srAlpha,
      bit_depth: s.deep ? 16 : 8,
      draft: !!s.draft,
      keep_metadata: !!s.keepMeta,
      export_tiles: s.tilesOut && !s.test ? s.tilesOut : null,
    };
    if (s.namePattern) {
      settings.name_pattern = {
        pattern: s.namePattern,
        on_exists: s.onExists || "number",
      };
    }
    if (s.method === "classical" && s.algorithm) {
      settings.algorithm = s.algorithm;
      if (s.algorithm === "vectorize_scale") {
        const n = (v, d) => {
          const x = Number(v);
          return Number.isFinite(x) ? x : d;
        };
        settings.vectorize = {
          engine: s.vecEngine === "autotrace" ? "autotrace" : "vtracer",
          color_precision: Math.max(1, Math.min(8, n(s.vecColors, 6))),
          filter_speckle: Math.max(0, Math.min(64, n(s.vecSpeckle, 4))),
          corner_threshold: Math.max(0, Math.min(180, n(s.vecCorners, 60))),
          mode: s.vecMode === "polygon" ? "polygon" : "spline",
          max_trace_edge: Math.max(256, Math.min(4096, n(s.vecTrace, 1024))),
        };
      }
    }
    if (s.test && s.w) {
      const size = +s.cropSize || 128;
      const cx = s.cx != null ? s.cx : 0.5;
      const cy = s.cy != null ? s.cy : 0.5;
      const x = Math.max(0, Math.round(cx * s.w - size / 2));
      const y = Math.max(0, Math.round(cy * s.h - size / 2));
      settings.crop = { x, y, w: Math.min(size, s.w - x), h: Math.min(size, s.h - y) };
    }
    return settings;
  }

  function settingsFromSimple(comp) {
    const s = comp.state;
    const map = {
      photo: "RealESRGAN_x4plus",
      art: "RealESRGAN_x4plus_anime_6B",
      old: "realesr-general-wdn-x4v3",
    };
    const kind = s.type || s.kind || "photo";
    const scale = +(s.scale || 4);
    const settings = {
      scale,
      model: map[kind] || map.photo,
      format: "auto",
      device: "auto",
      mid_pass_previews: true,
    };
    if (s.preview && s.w) {
      const size = 512;
      const x = Math.max(0, Math.round(s.w / 2 - size / 2));
      const y = Math.max(0, Math.round(s.h / 2 - size / 2));
      settings.crop = {
        x,
        y,
        w: Math.min(size, s.w - x),
        h: Math.min(size, s.h - y),
      };
    }
    return settings;
  }

  Object.assign(B, {
    serverError,
    isCancelledError,
    fmtDims,
    revokeUrl,
    revokeStateBlobs,
    settingsFromAdvanced,
    settingsFromSimple,
  });
})(window.__UpscaleBridge = window.__UpscaleBridge || {});
