/** Upscale bridge: save and restore the page between visits (localStorage + IndexedDB). Shares window.__UpscaleBridge (B) with the other parts. */
(function (B) {
  const API = B.API;

  const WS_KEY = "upscale.workspace";

  const IDB_NAME = "upscale-db";

  const IDB_STORE = "session";

  const IDB_IMAGE = "image";

  const IDB_BATCH = "images";

  const MAX_PERSIST_BYTES = 80 * 1024 * 1024;

  const WS_SETTINGS_KEYS = [
    "mode",
    "scale",
    "target",
    "pw",
    "ph",
    "punit",
    "tilesOut",
    "model",
    "custom",
    "device",
    "tile",
    "overlap",
    "half",
    "tiff",
    "fmt",
    "deep",
    "draft",
    "keepMeta",
    "q",
    "denoise",
    "strength",
    "blendModel",
    "blend",
    "method",
    "algorithm",
    "vecEngine",
    "vecMode",
    "vecColors",
    "vecSpeckle",
    "vecCorners",
    "vecTrace",
    "test",
    "cropSize",
    "cx",
    "cy",
    "dpi",
    "dw",
    "dh",
    "filt",
    "cmpSel",
    "cmpAlgoSel",
    "cmpBig",
    "cmpZ",
    "split",
    "zoom",
    "px",
    "py",
    "tool",
    "type",
    "preview",
    "name",
    "adv",
    "history",
  ];

  function historyRow(entry) {
    return {
      name: entry.name || "image",
      info: entry.info || "",
      time: entry.time || "",
      jobId: entry.jobId || null,
      resultUrl: entry.resultUrl || null,
      displayUrl: entry.displayUrl || null,
      at: Date.now(),
    };
  }

  function withHistory(prevHistory, entry) {
    const row = historyRow(entry);
    return [row, ...(prevHistory || []).filter((h) => h.jobId !== row.jobId)].slice(
      0,
      12
    );
  }

  function pushHistory(comp, entry) {
    if (!comp || typeof comp.setState !== "function") return;
    comp.setState((st) => ({ history: withHistory(st.history, entry) }));
  }

  function idbOpen() {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(IDB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(IDB_STORE)) db.createObjectStore(IDB_STORE);
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error || new Error("idb open failed"));
    });
  }

  async function idbPut(key, value) {
    const db = await idbOpen();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, "readwrite");
      tx.objectStore(IDB_STORE).put(value, key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  async function idbGet(key) {
    const db = await idbOpen();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, "readonly");
      const req = tx.objectStore(IDB_STORE).get(key);
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }

  async function idbDel(key) {
    const db = await idbOpen();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, "readwrite");
      tx.objectStore(IDB_STORE).delete(key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  function workspaceFromState(s, comp) {
    const out = {};
    for (const k of WS_SETTINGS_KEYS) {
      if (s[k] !== undefined) out[k] = s[k];
    }
    if (s.file && s.file.name) out.fileName = s.file.name;
    if (s.activeId) out.activeId = s.activeId;
    // Prefer explicit state.jobId. Never fall back to comp._jobId after Clear
    // (state.jobId is null but _jobId may still hold the last run).
    // While a job runs only comp._jobId knows it; a reload picks the job up again.
    const jobId = s.jobId || (s.status === "running" && comp && comp._jobId) || null;
    if (jobId) out.jobId = jobId;
    if (s.status === "done" || s.status === "idle" || s.status === "running") {
      out.status = s.status === "running" ? "idle" : s.status;
    }
    const files = s.files || [];
    if (files.length) {
      out.batch = files.map((f) => ({
        id: f.id,
        name: f.name,
        w: f.w || 0,
        h: f.h || 0,
        st: f.st || "queued",
        pct: f.pct || 0,
        jobId: f.jobId || null,
        hasAlpha: !!f.hasAlpha,
      }));
      if (s.hasAlpha != null) out.hasAlpha = !!s.hasAlpha;
    } else if (!s.file && !s.jobId) {
      // Cleared workspace — do not keep a lone global jobId for ghost restore.
      // A simple-view image has state.file / state.jobId and an empty files list.
      delete out.jobId;
      out.status = "idle";
    }
    out.savedAt = Date.now();
    return out;
  }

  async function persistWorkspace(comp) {
    if (!comp || comp._wsRestoring) return;
    try {
      const s = comp.state || {};
      const files = s.files || [];
      const empty = !s.file && !files.length;
      if (empty) {
        comp._wsBlobKey = null;
        // Cleared UI — wipe storage instead of writing a settings-only ghost.
        localStorage.removeItem(WS_KEY);
        try {
          localStorage.removeItem("upscale.lastJobId");
        } catch (_) {}
        await idbDel(IDB_IMAGE);
        await idbDel(IDB_BATCH);
        return;
      }
      localStorage.setItem(WS_KEY, JSON.stringify(workspaceFromState(s, comp)));
      const file = s.file;
      // Images are written only when they change, not on every settings change.
      const blobKey = [file, ...files.map((f) => f && f.file)]
        .map((f, i) => (f instanceof Blob ? [i ? files[i - 1].id : "", f.name, f.size, f.lastModified].join("/") : "-"))
        .join("|");
      if (comp._wsBlobKey === blobKey) return;
      comp._wsBlobKey = blobKey;
      if (file instanceof Blob) {
        if (file.size > MAX_PERSIST_BYTES) {
          console.warn("Image too large to persist across refresh");
          await idbDel(IDB_IMAGE);
        } else {
          await idbPut(IDB_IMAGE, {
            name: file.name || s.name || "image.png",
            type: file.type || "image/png",
            blob: file,
            at: Date.now(),
          });
        }
      } else if (!file) {
        await idbDel(IDB_IMAGE);
      }

      const batchFiles = files.filter((f) => f && f.file instanceof Blob);
      let total = 0;
      for (const f of batchFiles) total += f.file.size || 0;
      if (!batchFiles.length) {
        await idbDel(IDB_BATCH);
      } else if (total > MAX_PERSIST_BYTES) {
        console.warn("Batch images too large to persist across refresh");
        await idbDel(IDB_BATCH);
      } else {
        await idbPut(
          IDB_BATCH,
          batchFiles.map((f) => ({
            id: f.id,
            name: f.name || "image.png",
            type: (f.file && f.file.type) || "image/png",
            blob: f.file,
          }))
        );
      }
    } catch (e) {
      console.warn("persistWorkspace failed", e);
    }
  }

  async function clearWorkspace(comp) {
    try {
      if (comp) {
        comp._wsRestoring = true;
        comp._wsBlobKey = null;
        comp._jobId = null;
        comp._batchJobIds = null;
        try {
          if (comp._jobEs) {
            comp._jobEs.close();
            comp._jobEs = null;
          }
        } catch (_) {}
      }
      localStorage.removeItem(WS_KEY);
      try {
        localStorage.removeItem("upscale.lastJobId");
      } catch (_) {}
      await idbDel(IDB_IMAGE);
      await idbDel(IDB_BATCH);
    } catch (e) {
      console.warn("clearWorkspace failed", e);
    } finally {
      if (comp) {
        // Allow a beat so Clear's setState + didUpdate persist do not race-rewrite.
        setTimeout(() => {
          if (comp) comp._wsRestoring = false;
        }, 500);
      }
    }
  }

  function loadImageSize(url) {
    return new Promise((resolve) => {
      const im = new Image();
      im.onload = () => resolve({ w: im.naturalWidth, h: im.naturalHeight });
      im.onerror = () => resolve({ w: 0, h: 0 });
      im.src = url;
    });
  }

  function detectAlphaUrl(url) {
    return new Promise((resolve) => {
      const im = new Image();
      im.onload = () => {
        try {
          const max = 96;
          const sc = Math.min(1, max / Math.max(im.naturalWidth, im.naturalHeight, 1));
          const w = Math.max(1, Math.round(im.naturalWidth * sc));
          const h = Math.max(1, Math.round(im.naturalHeight * sc));
          const cv = document.createElement("canvas");
          cv.width = w;
          cv.height = h;
          const g = cv.getContext("2d", { willReadFrequently: true });
          g.drawImage(im, 0, 0, w, h);
          const d = g.getImageData(0, 0, w, h).data;
          for (let i = 3; i < d.length; i += 4) {
            if (d[i] < 254) {
              resolve(true);
              return;
            }
          }
        } catch (_) {}
        resolve(false);
      };
      im.onerror = () => resolve(false);
      im.src = url;
    });
  }

  async function hydrateJobResult(jobId) {
    if (!jobId) return null;
    try {
      const st = await (await fetch(API + "/api/jobs/" + jobId)).json();
      if (st && ["queued", "running", "paused"].includes(st.state)) return { live: true };
      if (!st || st.state !== "done") return null;
      const resultUrl = API + "/api/jobs/" + jobId + "/result";
      const displayUrl = API + "/api/jobs/" + jobId + "/display";
      return {
        resultUrl,
        displayUrl,
        urlAfter: displayUrl,
        jobId,
        st: "done",
        pct: 100,
      };
    } catch (_) {
      return null;
    }
  }

  function rememberView(view) {
    const v = view === "advanced" ? "advanced" : "simple";
    try {
      localStorage.setItem("upscale.view", v);
    } catch (_) {}
    try {
      document.cookie =
        "upscale_view=" + encodeURIComponent(v) + ";path=/;max-age=31536000;SameSite=Lax";
    } catch (_) {}
  }

  async function stashSession(comp, view) {
    try {
      rememberView(view || "simple");
      await persistWorkspace(comp);
    } catch (e) {
      console.warn("stashSession failed", e);
    }
  }

  function bindWorkspace(comp) {
    if (!comp || comp._wsBound) return;
    comp._wsBound = true;
    let timer = null;
    const schedule = () => {
      if (comp._wsRestoring) return;
      clearTimeout(timer);
      timer = setTimeout(() => persistWorkspace(comp), 1000);
    };
    const prev = comp.componentDidUpdate;
    comp.componentDidUpdate = function (...args) {
      if (typeof prev === "function") prev.apply(this, args);
      schedule();
    };
    const flush = () => {
      clearTimeout(timer);
      persistWorkspace(comp);
    };
    window.addEventListener("pagehide", flush);
    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "hidden") flush();
    });
  }

  async function restoreSession(comp) {
    if (!comp) return;
    comp._wsRestoring = true;
    try {
      let data = {};
      try {
        data = JSON.parse(localStorage.getItem(WS_KEY) || "{}") || {};
      } catch (_) {
        data = {};
      }

      const patch = {};
      for (const k of WS_SETTINGS_KEYS) {
        if (data[k] !== undefined) patch[k] = data[k];
      }
      if (data.typeKind && patch.type == null) patch.type = data.typeKind;

      let batchStored = null;
      try {
        batchStored = await idbGet(IDB_BATCH);
      } catch (e) {
        console.warn("idb batch restore failed", e);
      }

      const batchMeta = Array.isArray(data.batch) ? data.batch : [];
      if (batchMeta.length && Array.isArray(batchStored) && batchStored.length) {
        const files = [];
        let live = false;
        for (const meta of batchMeta) {
          const stored =
            batchStored.find((x) => x && x.id === meta.id) ||
            batchStored.find((x) => x && x.name === meta.name);
          if (!stored || !stored.blob) continue;
          const file = new File(
            [stored.blob],
            meta.name || stored.name || "image.png",
            { type: stored.type || "image/png" }
          );
          const url = URL.createObjectURL(file);
          let w = meta.w || 0;
          let h = meta.h || 0;
          if (!w || !h) {
            const sz = await loadImageSize(url);
            w = sz.w;
            h = sz.h;
          }
          const item = {
            id: meta.id || Math.random().toString(36).slice(2),
            file,
            url,
            name: file.name,
            w,
            h,
            st: meta.st || "queued",
            pct: meta.pct || 0,
            jobId: meta.jobId || (meta.id === data.activeId && data.jobId) || null,
            hasAlpha: !!meta.hasAlpha,
            resultUrl: null,
            displayUrl: null,
            urlAfter: null,
          };
          if (!item.hasAlpha) item.hasAlpha = await detectAlphaUrl(url);
          if (item.jobId) {
            const hydrated = await hydrateJobResult(item.jobId);
            if (hydrated && hydrated.live) {
              item.st = "queued";
              item.pct = 0;
              live = true;
            } else if (hydrated) {
              item.st = "done";
              item.pct = 100;
              item.resultUrl = hydrated.resultUrl;
              item.displayUrl = hydrated.displayUrl;
              item.urlAfter = hydrated.urlAfter;
            } else {
              item.st = "queued";
              item.pct = 0;
              item.jobId = null;
            }
          }
          files.push(item);
        }
        if (files.length) {
          const active =
            files.find((f) => f.id === data.activeId) ||
            files.find((f) => f.st === "done") ||
            files[0];
          const base = {
            ...patch,
            files,
            file: active.file,
            url: active.url,
            name: active.name,
            w: active.w,
            h: active.h,
            activeId: active.id,
            hasAlpha: !!active.hasAlpha,
            jobId: active.jobId || null,
            resultUrl: active.resultUrl || null,
            displayUrl: active.displayUrl || null,
            urlAfter: active.urlAfter || active.displayUrl || null,
            // "done" without a result would show the original labelled as upscaled.
            status: active.st === "done" ? "done" : "idle",
            pct: active.st === "done" ? 100 : 0,
          };
          if (base.dw == null) base.dw = Math.round(active.w * (base.scale || 4));
          if (base.dh == null) base.dh = Math.round(active.h * (base.scale || 4));
          if (active.jobId) comp._jobId = active.jobId;
          if (base.status === "running") base.status = "idle";
          comp.setState(base);
          if (live) setTimeout(() => window.UpscaleBackend.runBatch(comp, { follow: true }), 0);
          return;
        }
      }

      let file = null;
      try {
        const stored = await idbGet(IDB_IMAGE);
        if (stored && stored.blob) {
          file = new File([stored.blob], stored.name || data.fileName || "image.png", {
            type: stored.type || "image/png",
          });
        }
      } catch (e) {
        console.warn("idb image restore failed", e);
      }

      const finish = async (base) => {
        const hasImage =
          !!(base.file || base.url || (base.files && base.files.length));
        const jobId = hasImage ? data.jobId : null;
        if (jobId) {
          const hydrated = await hydrateJobResult(jobId);
          if (hydrated && hydrated.live) {
            base.status = "idle";
            base.jobId = null;
            setTimeout(() => B.runOne(comp, base.file, null, jobId).catch(() => {}), 0);
          } else if (hydrated) {
            base.status = "done";
            base.resultUrl = hydrated.resultUrl;
            base.displayUrl = hydrated.displayUrl;
            base.urlAfter = hydrated.urlAfter;
            base.pct = 100;
            base.jobId = jobId;
            if (comp) comp._jobId = jobId;
            if (base.files && base.files[0]) {
              base.files = base.files.map((f, i) =>
                i === 0
                  ? {
                      ...f,
                      st: "done",
                      pct: 100,
                      jobId,
                      resultUrl: hydrated.resultUrl,
                      displayUrl: hydrated.displayUrl,
                      urlAfter: hydrated.urlAfter,
                    }
                  : f
              );
            }
          }
        } else {
          base.resultUrl = null;
          base.displayUrl = null;
          base.urlAfter = null;
          base.jobId = null;
          if (!hasImage) base.status = "idle";
        }
        if (base.status === "running") base.status = "idle";
        comp.setState(base);
      };

      if (file) {
        const url = URL.createObjectURL(file);
        await new Promise((resolve) => {
          const im = new Image();
          im.onload = async () => {
            const hasAlpha = await detectAlphaUrl(url);
            const it = {
              id: Math.random().toString(36).slice(2),
              file,
              url,
              name: file.name,
              w: im.naturalWidth,
              h: im.naturalHeight,
              st: "queued",
              pct: 0,
              hasAlpha,
            };
            const base = {
              ...patch,
              file,
              url,
              name: file.name,
              w: it.w,
              h: it.h,
              files: [it],
              activeId: it.id,
              hasAlpha,
              pct: patch.pct || 0,
            };
            if (base.dw == null) base.dw = Math.round(it.w * (base.scale || 4));
            if (base.dh == null) base.dh = Math.round(it.h * (base.scale || 4));
            await finish(base);
            resolve();
          };
          im.onerror = () => {
            comp.setState(patch);
            resolve();
          };
          im.src = url;
        });
      } else if (Object.keys(patch).length) {
        await finish(patch);
      }
    } catch (e) {
      console.warn("restoreSession failed", e);
    } finally {
      comp._wsRestoring = false;
      bindWorkspace(comp);
      persistWorkspace(comp);
    }
  }

  try {
    const cached = JSON.parse(localStorage.getItem("upscale.sys") || "null");
    if (cached && cached.sys && Date.now() - (cached.at || 0) < 86400000) {
      window.__UPSCALE_SYS__ = cached.sys;
    }
  } catch (_) {}

  Object.assign(B, {
    withHistory,
    pushHistory,
    persistWorkspace,
    clearWorkspace,
    rememberView,
    stashSession,
    bindWorkspace,
    restoreSession,
  });

  Object.assign(B.actions, {
    exportSettings(comp) {
      const data = workspaceFromState((comp && comp.state) || {}, comp);
      const blob = new Blob([JSON.stringify(data, null, 2)], {
        type: "application/json",
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "upscale-settings.json";
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 30_000);
    },

    importSettings(comp, data) {
      if (!comp || !data || typeof data !== "object") return;
      const patch = {};
      for (const k of WS_SETTINGS_KEYS) {
        if (data[k] !== undefined) patch[k] = data[k];
      }
      comp.setState(patch, () => persistWorkspace(comp));
    },

    openHistory(comp, entry) {
      if (!comp || !entry) return;
      B.revokeStateBlobs(comp, ["displayUrl", "urlAfter", "resultUrl"]);
      const patch = { status: "done", pct: 100, paused: false };
      if (entry.jobId) {
        comp._jobId = entry.jobId;
        patch.jobId = entry.jobId;
        patch.resultUrl = API + "/api/jobs/" + entry.jobId + "/result";
        patch.displayUrl = API + "/api/jobs/" + entry.jobId + "/display";
        patch.urlAfter = patch.displayUrl;
        // Prefer stored source preview when available.
        if (entry.sourceUrl) patch.url = entry.sourceUrl;
        else if (entry.url) patch.url = entry.url;
        else patch.url = API + "/api/jobs/" + entry.jobId + "/preview";
        B.waitForJobImage(patch.displayUrl, 8, 100).then((url) => {
          if (comp._jobId !== entry.jobId) return;
          comp.setState({ displayUrl: url, urlAfter: url, status: "done", pct: 100 });
        });
      } else if (entry.displayUrl || entry.resultUrl) {
        patch.displayUrl = entry.displayUrl || entry.resultUrl;
        patch.resultUrl = entry.resultUrl || entry.displayUrl;
        patch.urlAfter = patch.displayUrl;
        if (entry.sourceUrl || entry.url) patch.url = entry.sourceUrl || entry.url;
      }
      if (entry.name) patch.name = entry.name;
      if (entry.w) patch.w = entry.w;
      if (entry.h) patch.h = entry.h;
      comp.setState(patch);
    },

    rememberView,
    stashSession,
    restoreSession,
    persistWorkspace,
    clearWorkspace,
    bindWorkspace,
    pushHistory,
  });
})(window.__UpscaleBridge = window.__UpscaleBridge || {});
