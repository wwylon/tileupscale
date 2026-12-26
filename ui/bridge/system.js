/** Upscale bridge: device, models, presets, estimates, benchmark, about. Shares window.__UpscaleBridge (B) with the other parts. */
(function (B) {
  const API = B.API;

  /** Server preset names and notes are English; show the catalogue text when there is one. */
  function localizePresets(presets) {
    const tr = (key, fallback) => {
      const s = i18n.t(key);
      return s === key ? fallback : s;
    };
    return {
      ...presets,
      options: (presets.options || []).map((p) => ({ ...p, label: tr(`presets.opt.${p.id}`, p.label) })),
      gpus: (presets.gpus || []).map((g) => ({
        ...g,
        label: tr(`presets.gpu.${g.id}`, g.label),
        description: g.description ? tr(`presets.gpu_note.${g.id}`, g.description) : g.description,
      })),
    };
  }

  function applyModelStatus(models) {
    const list = Array.isArray(models) ? models : [];
    window.__UPSCALE_MODELS__ = list;
    const installed = list.filter((m) => m.status === "installed").map((m) => m.name);
    const failed = {};
    list
      .filter((m) => m.status === "failed")
      .forEach((m) => {
        failed[m.name] = i18n.t("models.failed_to_load");
      });
    window.__UPSCALE_DOWNLOADED__ = installed;
    window.__UPSCALE_MODEL_ERR__ = failed;

    // Patch any live DCLogic instance that tracks DOWNLOADED / ERR / models table
    const roots = document.querySelectorAll("x-dc");
    roots.forEach((el) => {
      const inst = el._dc || el.__dc || el._component || el.component;
      if (!inst) return;
      if (Array.isArray(inst.DOWNLOADED)) {
        inst.DOWNLOADED = installed.slice();
        inst.ERR = Object.assign({}, failed);
        if (typeof inst.forceUpdate === "function") inst.forceUpdate();
        else if (typeof inst.setState === "function") inst.setState({});
      }
      if (Array.isArray(inst.state && inst.state.models) && inst.state.models[0] && Array.isArray(inst.state.models[0])) {
        const byName = Object.fromEntries(list.map((m) => [m.name, m]));
        const next = inst.state.models.map((row) => {
          const info = byName[row[0]];
          if (!info) return row;
          const st =
            info.status === "installed" ? "ok" : info.status === "failed" ? "err" : "dl";
          const copy = row.slice();
          copy[6] = st;
          if (info.size_bytes) copy[4] = Math.max(1, Math.round(info.size_bytes / 1e6));
          return copy;
        });
        // Append API-only models not in the design table
        list.forEach((m) => {
          if (!next.some((r) => r[0] === m.name)) {
            next.push([
              m.name,
              m.description || "",
              m.tags && m.tags[0] ? m.tags[0] : i18n.t("models.kind.custom"),
              m.scale || 4,
              m.size_bytes ? Math.max(1, Math.round(m.size_bytes / 1e6)) : 0,
              m.source === "built-in" ? i18n.t("models.source.builtin") : i18n.t("models.source.external"),
              m.status === "installed" ? "ok" : m.status === "failed" ? "err" : "dl",
            ]);
          }
        });
        inst.setState({ models: next });
      }
    });
  }

  async function hydrateSystem(comp) {
    try {
      const s = (comp && comp.state) || {};
      const qs = new URLSearchParams();
      if (s.model && s.model !== "__custom") qs.set("model", s.model);
      if (s.tile && s.tile !== "auto") qs.set("tile", String(s.tile));
      if (s.half != null) qs.set("half", String(!!s.half));
      if (s.device && s.device !== "auto") qs.set("device", s.device);
      const sysUrl = API + "/api/system" + (qs.toString() ? "?" + qs.toString() : "");
      const sys = await (await fetch(sysUrl)).json();
      const models = await (await fetch(API + "/api/models")).json();
      window.__UPSCALE_SYS__ = sys;
      try {
        localStorage.setItem(
          "upscale.sys",
          JSON.stringify({ at: Date.now(), sys })
        );
      } catch (_) {}
      applyModelStatus(models);
      let algorithms = null;
      try {
        const al = await (await fetch(API + "/api/algorithms")).json();
        if (al.items && al.items.length) {
          algorithms = al.items.map((it) => ({
            name: it.name,
            label: it.label || it.name.replace(/_/g, " "),
            group: it.group || "plugin",
            description: it.description || "",
          }));
        } else {
          algorithms = (al.algorithms || []).map((n) => ({
            name: n,
            label: n.replace(/_/g, " "),
            group: "builtin",
            description: "",
          }));
        }
      } catch (_) {}
      let presets = null;
      try {
        presets = await (await fetch(API + "/api/presets")).json();
      } catch (_) {}
      const label =
        (sys.gpu_name || sys.device || "CPU") +
        (sys.vram_free_mb != null ? " · " + i18n.t("sys.vram_free", { mb: Math.round(sys.vram_free_mb) }) : "");
      const patch = { deviceLabel: label, noGpu: !sys.cuda_available && !sys.mps_available };
      if (algorithms && algorithms.length) patch.apiAlgorithms = algorithms;
      if (presets) patch.apiPresets = localizePresets(presets);
      if (sys.backend) patch.backend = sys.backend;
      if (sys.backend === "onnx") {
        const missing = (models || []).filter(
          (m) => m.status === "not_downloaded" && /span|RealESRGAN_x4plus$/.test(m.name)
        );
        if (missing.length) {
          const dir = sys.models_dir || "models/";
          patch.onnxHint =
            i18n.t("sys.onnx_missing", { dir }) +
            " https://github.com/wwylon/tileupscale/releases/latest";
        }
      }
      const roots = document.querySelectorAll("x-dc");
      roots.forEach((el) => {
        const inst = el._dc || el.__dc || el._component || el.component;
        if (inst && typeof inst.setState === "function") {
          inst.setState(patch);
          if (typeof inst.forceUpdate === "function") inst.forceUpdate();
        }
      });
      if (comp && typeof comp.setState === "function") {
        comp.setState(patch);
      }
    } catch (e) {
      console.warn("system hydrate failed", e);
    }
  }

  async function addModel(body) {
    const res = await fetch(API + "/api/models", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) throw await B.serverError(res);
    const out = await res.json();
    await hydrateSystem(null);
    return out;
  }

  async function uploadModel(file, { name, scale, description } = {}) {
    const fd = new FormData();
    fd.append("file", file, file.name || "model.pth");
    if (name) fd.append("name", name);
    if (scale != null) fd.append("scale", String(scale));
    if (description) fd.append("description", description);
    const res = await fetch(API + "/api/models/upload", { method: "POST", body: fd });
    if (!res.ok) throw await B.serverError(res);
    const out = await res.json();
    await hydrateSystem(null);
    return out;
  }

  async function downloadModel(name) {
    const res = await fetch(API + "/api/models/" + encodeURIComponent(name) + "/download", {
      method: "POST",
    });
    if (!res.ok) throw await B.serverError(res);
    const body = await res.json();
    await hydrateSystem(null);
    return body;
  }

  function _fmtBytes(n) {
    if (n == null) return "?";
    if (n < 1024) return n + " B";
    if (n < 1024 * 1024) return (n / 1024).toFixed(1) + " KB";
    if (n < 1024 * 1024 * 1024) return (n / (1024 * 1024)).toFixed(1) + " MB";
    return (n / (1024 * 1024 * 1024)).toFixed(2) + " GB";
  }

  async function showAbout() {
    try {
      const a = await (await fetch(API + "/api/about")).json();
      const m = a.models || {};
      alert(
        "Upscale " +
          (a.version || "") +
          "\n\n" +
          (a.description || "") +
          "\n\n" + i18n.t("about.license") + " " +
          (a.license || "MIT") +
          "\n" + i18n.t("about.models_folder") + " " +
          (a.models_dir || "") +
          "\n" + i18n.t("about.installed") + " " +
          (m.installed_count || 0) +
          " (" +
          _fmtBytes(m.total_bytes) +
          ")\n\n" +
          (a.models_policy || "")
      );
    } catch (e) {
      alert(i18n.t("about.load_failed", { err: e }));
    }
  }

  async function showLicense() {
    try {
      const L = await (await fetch(API + "/api/license")).json();
      const text = L.text || "MIT";
      alert(text.length > 3500 ? text.slice(0, 3500) + "\n…" : text);
    } catch (e) {
      alert(i18n.t("about.license_failed", { err: e }));
    }
  }

  async function checkUpdates() {
    try {
      const u = await (await fetch(API + "/api/updates")).json();
      let msg = u.message || i18n.t("about.current_version", { version: u.current || "?" });
      if (u.update_available && u.url) msg += "\n\n" + u.url;
      alert(msg);
    } catch (e) {
      alert(i18n.t("about.update_failed", { err: e }));
    }
  }

  Object.assign(B, {
    hydrateSystem,
    addModel,
    uploadModel,
    downloadModel,
  });

  // Expose helpers the synced design HTML can call for after-image URLs
  window.UpscaleUI = {
    afterUrl(s) {
      return s && s.status === "done" && s.resultUrl ? s.resultUrl : s && s.url;
    },
    beforeUrl(s) {
      return s && s.url;
    },
    modelStatus(name) {
      const list = window.__UPSCALE_MODELS__;
      if (Array.isArray(list)) {
        const m = list.find((x) => x.name === name);
        if (m) {
          if (m.status === "failed") return "err";
          return m.status === "installed" ? "ok" : "dl";
        }
      }
      if (window.__UPSCALE_MODEL_ERR__ && window.__UPSCALE_MODEL_ERR__[name]) return "err";
      if (window.__UPSCALE_DOWNLOADED__ && window.__UPSCALE_DOWNLOADED__.includes(name)) return "ok";
      return "dl";
    },
    showAbout,
    showLicense,
    checkUpdates,
  };

  Object.assign(B.actions, {
    async runBenchmark(comp) {
      const s = (comp && comp.state) || {};
      let path = null;
      const stageBlob = async (blob, name) => {
        const f = new FormData();
        f.append("file", blob, name || "bench.png");
        f.append(
          "settings",
          JSON.stringify({
            scale: 1,
            algorithm: "nearest",
            device: "cpu",
          })
        );
        const jobRes = await fetch(API + "/api/jobs", { method: "POST", body: f });
        if (!jobRes.ok) throw await B.serverError(jobRes);
        const job = await jobRes.json();
        fetch(API + "/api/jobs/" + job.id + "/cancel", { method: "POST" }).catch(
          () => {}
        );
        return job.input || null;
      };
      if (s.file) {
        let blob = s.file;
        if (s.test && s.w) {
          const size = +s.cropSize || 128;
          const cx = s.cx != null ? s.cx : 0.5;
          const cy = s.cy != null ? s.cy : 0.5;
          const x = Math.max(0, Math.round(cx * s.w - size / 2));
          const y = Math.max(0, Math.round(cy * s.h - size / 2));
          const w = Math.min(size, s.w - x);
          const h = Math.min(size, s.h - y);
          const canvas = document.createElement("canvas");
          canvas.width = w;
          canvas.height = h;
          const img = await createImageBitmap(s.file);
          const ctx = canvas.getContext("2d");
          ctx.drawImage(img, x, y, w, h, 0, 0, w, h);
          blob = await new Promise((resolve) =>
            canvas.toBlob(resolve, "image/png")
          );
        }
        path = await stageBlob(blob, "bench.png");
      } else if (comp && comp._jobId) {
        const meta = await (await fetch(API + "/api/jobs/" + comp._jobId)).json();
        path = meta.input || null;
      }
      if (!path) {
        throw new Error(
          i18n.t("adv.bench_needs_image")
        );
      }
      const res = await fetch(API + "/api/benchmark", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          path,
          model: s.model || "RealESRGAN_x4plus",
          device: s.device === "cuda" ? "cuda" : "cpu",
          crop_size: 64,
          scale: 2,
        }),
      });
      if (!res.ok) throw await B.serverError(res);
      return res.json();
    },

    async fetchEstimate(body) {
      const res = await fetch(API + "/api/estimate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) throw await B.serverError(res);
      return res.json();
    },

    /** Decode TGA/PSD/PSB/JP2/etc. to a PNG preview blob + dimensions. */
    async decodePreview(file) {
      const fd = new FormData();
      fd.append("file", file, file.name || "image.bin");
      const res = await fetch(API + "/api/decode-preview", { method: "POST", body: fd });
      if (!res.ok) throw await B.serverError(res);
      const blob = await res.blob();
      return {
        blob,
        w: +(res.headers.get("X-Image-Width") || 0),
        h: +(res.headers.get("X-Image-Height") || 0),
        hasAlpha: res.headers.get("X-Has-Alpha") === "1",
      };
    },

    async fetchAlgorithms() {
      const res = await fetch(API + "/api/algorithms");
      if (!res.ok) return null;
      return res.json();
    },

    async fetchPresets() {
      const res = await fetch(API + "/api/presets");
      if (!res.ok) return null;
      return res.json();
    },

    async applyPreset(id, kind) {
      const res = await fetch(API + "/api/presets/apply", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id, kind: kind || "option" }),
      });
      if (!res.ok) throw await B.serverError(res);
      return res.json();
    },

    async suggest(file, fast) {
      const fd = new FormData();
      fd.append("file", file, file.name || "image.png");
      fd.append("fast", fast ? "true" : "false");
      const res = await fetch(API + "/api/suggest", { method: "POST", body: fd });
      if (!res.ok) throw await B.serverError(res);
      return res.json();
    },

    /**
     * Debounced server estimate → comp.state.apiEtaLow/High + apiVramFit.
     * Call from renderVals / after settings change.
     */
    maybeEstimate(comp, body) {
      if (!comp || !body || !body.src_w || !body.src_h || !body.scale) return;
      const key = JSON.stringify(body);
      if (comp._estKey === key) return;
      comp._estKey = key;
      clearTimeout(comp._estTimer);
      comp._estTimer = setTimeout(async () => {
        try {
          // Server looks up learned MP/s from past jobs; do not override with a
          // single global localStorage rate (that poisoned every model the same).
          const est = await this.fetchEstimate(body);
          if (comp._estKey !== key) return;
          comp.setState({
            apiEtaLow: est.seconds_low,
            apiEtaHigh: est.seconds_high,
            apiVramFit: est.vram_fit,
            apiEtaCalibrated: !!est.calibrated,
            apiEtaSamples: est.samples || 0,
            apiEstimateAt: Date.now(),
          });
        } catch (e) {
          console.warn("estimate failed", e);
          if (comp._estKey === key) comp._estKey = null;
        }
      }, 280);
    },

    /** Force a fresh estimate after a completed run (stats file just updated). */
    invalidateEstimate(comp) {
      if (!comp) return;
      comp._estKey = null;
      clearTimeout(comp._estTimer);
    },

    downloadModel,
    hydrateSystem,
    addModel,
    uploadModel,
  });
})(window.__UpscaleBridge = window.__UpscaleBridge || {});
