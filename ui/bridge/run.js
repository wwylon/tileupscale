/** Upscale bridge: upload, follow and cancel jobs; single image and batch. Shares window.__UpscaleBridge (B) with the other parts. */
(function (B) {
  const API = B.API;

  async function postJob(file, settings) {
    const fd = new FormData();
    fd.append("file", file, file.name || "image.png");
    fd.append("settings", JSON.stringify(settings));
    const res = await fetch(API + "/api/jobs", { method: "POST", body: fd });
    if (!res.ok) throw await B.serverError(res);
    return res.json();
  }

  /**
   * onError(forced) should return true to tear the stream down and settle.
   * Return false on a transient error so EventSource can reconnect.
   * closeEs() calls onError(true) so a waiting runOne/compare promise cannot hang.
   */
  function listenEvents(jobId, onEvent, onError) {
    const es = new EventSource(API + "/api/jobs/" + jobId + "/events");
    es._onError = typeof onError === "function" ? onError : null;
    es.onmessage = (ev) => {
      try {
        onEvent(JSON.parse(ev.data));
      } catch (_) {}
    };
    es.onerror = () => {
      if (typeof es._onError !== "function") return;
      let settle = false;
      try {
        settle = es._onError(false) === true;
      } catch (_) {
        settle = true;
      }
      if (!settle) return;
      es._onError = null;
      try {
        es.close();
      } catch (_) {}
    };
    return es;
  }

  function closeEs(es) {
    if (!es) return;
    const hook = es._onError;
    es._onError = null;
    try {
      es.close();
    } catch (_) {}
    if (typeof hook === "function") {
      try {
        hook(true);
      } catch (_) {}
    }
  }

  function trackEs(comp, es) {
    if (!comp) return es;
    if (!comp._extraEs) comp._extraEs = [];
    comp._extraEs.push(es);
    return es;
  }

  function closeExtraEs(comp) {
    if (!comp) return;
    const extras = comp._extraEs || [];
    comp._extraEs = [];
    for (const es of extras) closeEs(es);
  }

  function closeAllEs(comp) {
    if (!comp) return;
    if (comp._jobEs) {
      const es = comp._jobEs;
      comp._jobEs = null;
      closeEs(es);
    }
    closeExtraEs(comp);
  }

  /** True when this listener must not write results (cleared, replaced, or cancelled). */
  function runResultStale(comp, id, gen) {
    if (!comp) return true;
    if (gen != null && comp._runGen !== gen) return true;
    if (comp._jobId !== id) return true;
    if (comp._cancelGen === gen) return true;
    return false;
  }

  function stageMessage(ev) {
    const t = ev.type || "progress";
    if (t === "loading_model") return i18n.t("stage.loading_model");
    if (t === "pre_filters") return i18n.t("stage.applying_filters");
    if (t === "filters") return i18n.t("stage.applying_filters");
    if (t === "writing") return i18n.t("stage.writing");
    if (t === "paused") return i18n.t("stage.paused");
    if (t === "downloading") return i18n.t("stage.downloading");
    if (t === "tile" && ev.pass != null && ev.tile != null) {
      return i18n.t("stage.pass_tile", {
        pass: ev.pass + (ev.passes != null ? "/" + ev.passes : ""),
        tile: ev.tile + (ev.tiles != null ? "/" + ev.tiles : ""),
      });
    }
    if (ev.message) return ev.message;
    if (ev.pass) return i18n.t("stage.pass", { pass: ev.pass + (ev.passes != null ? "/" + ev.passes : "") });
    return i18n.t("stage.working");
  }

  async function waitForJobImage(url, attempts, delayMs, prevBlob) {
    const n = attempts == null ? 40 : attempts;
    const delay = delayMs == null ? 120 : delayMs;
    const urls = Array.isArray(url) ? url : [url];
    for (let i = 0; i < n; i++) {
      for (const u of urls) {
        if (!u) continue;
        try {
          const res = await fetch(u + (u.includes("?") ? "&" : "?") + "t=" + Date.now(), {
            cache: "no-store",
          });
          if (res.ok) {
            const blob = await res.blob();
            if (blob && blob.size > 32) {
              const obj = URL.createObjectURL(blob);
              if (prevBlob && prevBlob !== obj) B.revokeUrl(prevBlob);
              return obj;
            }
          }
        } catch (_) {}
      }
      await new Promise((r) => setTimeout(r, delay));
    }
    return urls.find(Boolean) || url;
  }

  /** Upload and follow a job; with ``jobId``, follow one that is already on the server. */
  async function runOne(comp, file, settings, jobId) {
    const gen = (comp._runGen = (comp._runGen || 0) + 1);
    closeAllEs(comp);
    B.revokeStateBlobs(comp, ["displayUrl", "urlAfter", "resultUrl"]);
    comp.setState({ status: "running", paused: false, blocked: false, pct: 0, stage: i18n.t("stage.starting") });
    const id = jobId || (await postJob(file, settings)).id;
    if (comp._runGen !== gen) {
      const err = new Error("cancelled");
      err.cancelled = true;
      throw err;
    }
    comp._jobId = id;
    B.persistWorkspace(comp);
    return new Promise((resolve, reject) => {
      let settled = false;
      const finish = (fn, val) => {
        if (settled) return;
        settled = true;
        if (comp._jobEs) comp._jobEs._onError = null;
        fn(val);
      };
      // forced===true means the stream was closed (new run / clear extras).
      // Otherwise settle only after cancel or when this generation was replaced,
      // so a transient EventSource error can reconnect instead of hanging.
      const onStreamError = (forced) => {
        const cancelThis = comp._cancelGen === gen;
        const replaced = comp._runGen !== gen;
        if (forced !== true && !cancelThis && !replaced) return false;
        if (settled) return true;
        const err = new Error("cancelled");
        err.cancelled = true;
        if (cancelThis && comp._runGen === gen && comp._jobId === id) {
          comp.setState({ status: "idle", pct: 0, paused: false, stage: i18n.t("stage.cancelled") });
        }
        finish(reject, err);
        return true;
      };
      comp._jobEs = listenEvents(
        id,
        (ev) => {
        const t = ev.type || "progress";
        const stale = () => comp._runGen !== gen || comp._jobId !== id;
        const quiet = () => stale() || comp._cancelGen === gen;
        if (t === "paused") {
          if (quiet()) return;
          comp.setState({ paused: true, status: "running", stage: stageMessage(ev) });
          return;
        }
        if (t === "resumed" || (t === "progress" && ev.message === "resumed")) {
          if (quiet()) return;
          comp.setState({ paused: false, status: "running", stage: stageMessage(ev) || i18n.t("stage.resumed") });
          return;
        }
        if (
          t === "progress" ||
          t === "tile" ||
          t === "pass_complete" ||
          t === "loading_model" ||
          t === "filters" ||
          t === "pre_filters" ||
          t === "writing" ||
          t === "queued"
        ) {
          if (quiet()) return;
          const msg = stageMessage(ev);
          comp.setState((st) => {
            let pct = Math.floor((ev.pct != null ? ev.pct : 0) * 100);
            if (t === "loading_model" && ev.pct == null) pct = Math.max(st.pct || 0, 2);
            const patch = { pct, stage: msg, status: "running" };
            if (st.paused) patch.paused = true;
            if (st.activeId && Array.isArray(st.files) && st.files.length) {
              patch.files = st.files.map((x) =>
                x.id === st.activeId && x.st !== "done" && x.st !== "error" && x.st !== "cancelled"
                  ? { ...x, pct, st: "run" }
                  : x
              );
            }
            return patch;
          });
          if (ev.artifact) {
            const url = API + "/api/jobs/" + id + "/passes/" + (ev.pass || 1);
            comp.setState((st) => ({
              film: [...(st.film || []), url],
            }));
          }
        } else if (t === "done") {
          if (comp._jobEs) {
            comp._jobEs._onError = null;
            try { comp._jobEs.close(); } catch (_) {}
          }
          if (runResultStale(comp, id, gen)) {
            if (comp._cancelGen === gen || comp._runGen !== gen) {
              const err = new Error("cancelled");
              err.cancelled = true;
              finish(reject, err);
            } else {
              finish(resolve, null);
            }
            return;
          }
          const resultUrl = API + "/api/jobs/" + id + "/result";
          const displayApi = API + "/api/jobs/" + id + "/display";
          // Show result URL immediately (quoted CSS); refine to blob when ready.
          comp.setState({
            status: "done",
            pct: 100,
            paused: false,
            stage: i18n.t("stage.loading_preview"),
            jobId: id,
            resultUrl,
            displayUrl: resultUrl,
            urlAfter: resultUrl,
            split: 50,
            zoom: 1,
            px: 0,
            py: 0,
          });
          waitForJobImage([displayApi, resultUrl])
            .then(async (displayUrl) => {
              if (runResultStale(comp, id, gen)) {
                B.revokeUrl(displayUrl);
                if (comp._cancelGen === gen || comp._runGen !== gen) {
                  const err = new Error("cancelled");
                  err.cancelled = true;
                  finish(reject, err);
                } else {
                  finish(resolve, null);
                }
                return;
              }
              const patch = {
                status: "done",
                pct: 100,
                split: 50,
                zoom: 1,
                px: 0,
                py: 0,
                paused: false,
                stage: "",
                resultUrl,
                displayUrl,
                urlAfter: displayUrl,
                jobId: id,
              };
              if (ev.cli) patch.cliHint = ev.cli;
              const s = comp.state || {};
              const srcW = s.test
                ? Math.min(+s.cropSize || s.w || 0, s.w || 0)
                : s.w || 0;
              const srcH = s.test
                ? Math.min(+s.cropSize || s.h || 0, s.h || 0)
                : s.h || 0;
              let scaleLabel = "—";
              try {
                scaleLabel =
                  typeof comp.curScale === "function"
                    ? (+comp.curScale()).toFixed(1) + "×"
                    : (+s.scale || 1).toFixed(1) + "×";
              } catch (_) {}
              let outLabel = "—";
              try {
                outLabel =
                  typeof comp.outDims === "function" ? comp.outDims(s) : "—";
              } catch (_) {}
              patch.history = B.withHistory(s.history, {
                name: s.name || "image",
                info: B.fmtDims(srcW, srcH) + " → " + outLabel,
                time: scaleLabel,
                jobId: id,
                resultUrl,
                displayUrl: API + "/api/jobs/" + id + "/display", // a blob URL dies with the next run
              });
              comp.setState(patch);
              B.persistWorkspace(comp);
              if (window.UpscaleBackend && window.UpscaleBackend.invalidateEstimate) {
                window.UpscaleBackend.invalidateEstimate(comp);
              }
              try {
                if (window.UpscaleDesktop && window.UpscaleDesktop.notifyDone) {
                  window.UpscaleDesktop.notifyDone(comp.state.name || "image");
                } else if (
                  typeof Notification !== "undefined" &&
                  Notification.permission === "granted"
                ) {
                  new Notification(i18n.t("notify.finished"), {
                    body: comp.state.name || i18n.t("notify.image_ready"),
                  });
                }
              } catch (_) {}
              finish(resolve, resultUrl);
            })
            .catch((err) => finish(reject, err));
        } else if (t === "cancelled") {
          if (comp._jobEs) {
            comp._jobEs._onError = null;
            try { comp._jobEs.close(); } catch (_) {}
          }
          const err = new Error("cancelled");
          err.cancelled = true;
          if (!stale()) {
            comp.setState({ status: "idle", pct: 0, paused: false, stage: i18n.t("stage.cancelled") });
          }
          finish(reject, err);
        } else if (t === "error") {
          if (comp._jobEs) {
            comp._jobEs._onError = null;
            try { comp._jobEs.close(); } catch (_) {}
          }
          if (stale() || comp._cancelGen === gen) {
            const err = new Error("cancelled");
            err.cancelled = true;
            finish(reject, err);
            return;
          }
          comp.setState({ status: "idle", pct: 0, paused: false, stage: ev.message || t });
          finish(reject, new Error(ev.message || t));
        }
      },
        onStreamError
      );
    });
  }

  /* Natural sizes of viewer images; null while loading or if the browser cannot show it. */
  const viewSizes = new Map();

  const MAX_VIEW_PIXELS = 100e6;

  function viewSize(comp, url) {
    if (!viewSizes.has(url)) {
      viewSizes.set(url, null);
      const im = new Image();
      im.onload = () => {
        viewSizes.set(url, { w: im.naturalWidth, h: im.naturalHeight });
        comp.setState({});
      };
      im.src = url;
    }
    return viewSizes.get(url);
  }

  Object.assign(B, {
    postJob,
    listenEvents,
    closeEs,
    trackEs,
    waitForJobImage,
    runOne,
  });

  Object.assign(B.actions, {
    /**
     * Image and CSS sampling for the "after" layer. Zoomed in, show the full result
     * instead of the reduced preview, and keep its pixels sharp like the original's.
     */
    viewLayer(comp, previewUrl, resultUrl, zoom, stageW, stageH) {
      let url = previewUrl;
      let size = null;
      if (zoom > 1 && resultUrl) {
        const full = viewSize(comp, resultUrl);
        if (full && full.w * full.h <= MAX_VIEW_PIXELS) {
          url = resultUrl;
          size = full;
        }
      }
      if (!size && url) size = viewSize(comp, url);
      const sharp = !!size && Math.min(stageW / size.w, stageH / size.h) * zoom > 1;
      return { url, rendering: sharp ? "pixelated" : "auto" };
    },

    async runJob(comp, opts) {
      const epoch = comp ? (comp._uiEpoch = (comp._uiEpoch || 0) + 1) : 0;
      try {
        const force = !!(opts && opts.force);
        if (force && comp && typeof comp.setState === "function") {
          comp.setState({ blocked: false });
        }
        const settings = B.settingsFromAdvanced(comp);
        await runOne(comp, comp.state.file, settings);
        if (comp && comp._uiEpoch !== epoch) return;
        // Record the result on the strip item too, or it is lost on page return.
        comp.setState((st) => {
          const jobId = st.jobId;
          if (st.status !== "done" || !jobId) return null;
          const display = API + "/api/jobs/" + jobId + "/display";
          return {
            files: (st.files || []).map((x) =>
              x.id === st.activeId
                ? {
                    ...x,
                    st: "done",
                    pct: 100,
                    jobId,
                    resultUrl: API + "/api/jobs/" + jobId + "/result",
                    displayUrl: display,
                    urlAfter: display,
                  }
                : x
            ),
          };
        });
        this.refreshInterrupted(comp);
      } catch (e) {
        if (comp && comp._uiEpoch !== epoch) return;
        console.error(e);
        const cleared = !!(comp && comp._jobId == null && comp.state && !comp.state.file && comp.state.status !== "running");
        if (!B.isCancelledError(e) && !cleared) {
          alert(i18n.t("alert.upscale_failed", { err: e.message || e }));
        }
        if (!cleared) {
          comp.setState({ status: "idle", paused: false, stage: B.isCancelledError(e) ? i18n.t("stage.cancelled") : (comp.state.stage || "") });
        }
        this.refreshInterrupted(comp);
      }
    },

    /** Upscale only the current test crop with the selected model/settings. */
    async runCropJob(comp) {
      const epoch = comp ? (comp._uiEpoch = (comp._uiEpoch || 0) + 1) : 0;
      try {
        if (!comp.state.file) {
          alert(i18n.t("alert.choose_image"));
          return;
        }
        const settings = B.settingsFromAdvanced(comp);
        // Force crop even if Scale tab somehow called us.
        const s = comp.state;
        const size = +s.cropSize || 128;
        const cx = s.cx != null ? s.cx : 0.5;
        const cy = s.cy != null ? s.cy : 0.5;
        const x = Math.max(0, Math.round(cx * s.w - size / 2));
        const y = Math.max(0, Math.round(cy * s.h - size / 2));
        settings.crop = {
          x,
          y,
          w: Math.min(size, s.w - x),
          h: Math.min(size, s.h - y),
        };
        await runOne(comp, comp.state.file, settings);
        if (comp._uiEpoch !== epoch) return;
        this.refreshInterrupted(comp);
      } catch (e) {
        if (comp && comp._uiEpoch !== epoch) return;
        console.error(e);
        const cleared = !!(comp._jobId == null && comp.state && !comp.state.file && comp.state.status !== "running");
        if (!B.isCancelledError(e) && !cleared) {
          alert(i18n.t("alert.crop_failed", { err: e.message || e }));
        }
        if (!cleared) {
          comp.setState({
            status: "idle",
            paused: false,
            stage: B.isCancelledError(e) ? i18n.t("stage.cancelled") : comp.state.stage || "",
          });
        }
      }
    },

    /**
     * Run all images. Uploads go ahead of the running job, so the server keeps working
     * when the tab is closed. ``follow`` only picks up jobs that are already there.
     */
    async runBatch(comp, opts) {
      const follow = !!(opts && opts.follow);
      const files = (comp.state.files || []).filter((f) => !follow || (f.jobId && f.st !== "done"));
      const settings = B.settingsFromAdvanced(comp);
      delete settings.crop;
      const posted = new Map(); // item id -> promise of the job id
      const finished = new Set();
      let uploads = Promise.resolve();
      const submit = (it) => {
        if (!it || posted.has(it.id)) return;
        const job = follow
          ? Promise.resolve(it.jobId)
          : uploads.then(async () => {
              if (comp._batchAbort) throw Object.assign(new Error("cancelled"), { cancelled: true });
              const { id } = await postJob(it.file, settings);
              comp.setState(
                (st) => ({ files: (st.files || []).map((x) => (x.id === it.id ? { ...x, jobId: id, ...(x.st === "done" ? { st: "queued", pct: 0 } : {}) } : x)) }),
                () => B.persistWorkspace(comp)
              );
              return id;
            });
        uploads = job.catch(() => {});
        posted.set(it.id, job);
      };
      // The online demo starts jobs itself, one at a time.
      const ahead = window.__UPSCALE_DEMO__ ? 0 : 6;
      comp._batchJobIds = [];
      comp._batchAbort = false;
      comp._cancelRequested = false;
      comp.setState({ status: "running", paused: false, pct: 0 });
      let aborted = false;
      for (let i = 0; i < files.length; i++) {
        if (comp._batchAbort) {
          aborted = true;
          break;
        }
        const it = files[i];
        const itemId = it.id;
        files.slice(i, i + 1 + ahead).forEach(submit);
        comp.setState((st) => ({
          stage: i18n.t("stage.batch_item", { n: i + 1, total: files.length, name: it.name }),
          activeId: itemId,
          file: it.file,
          url: it.url,
          name: it.name,
          w: it.w,
          h: it.h,
          hasAlpha: !!it.hasAlpha,
          resultUrl: null,
          displayUrl: null,
          urlAfter: null,
          jobId: null,
          files: (st.files || []).map((x) =>
            x.id === itemId ? { ...x, st: "run", pct: 0 } : x
          ),
        }));
        try {
          await runOne(comp, it.file, settings, await posted.get(itemId));
          finished.add(itemId);
          if (comp._batchAbort) {
            aborted = true;
            break;
          }
          const jobId = comp._jobId || null;
          if (jobId) comp._batchJobIds.push(jobId);
          // Stable per-job API URLs so strip switching never reuses another
          // image's blob preview from the last completed runOne().
          const stableResult = jobId
            ? API + "/api/jobs/" + jobId + "/result"
            : null;
          const stableDisplay = jobId
            ? API + "/api/jobs/" + jobId + "/display"
            : stableResult;
          B.revokeStateBlobs(comp, ["displayUrl", "urlAfter"]);
          comp.setState((st) => ({
            files: st.files.map((x) =>
              x.id === itemId
                ? {
                    ...x,
                    st: "done",
                    pct: 100,
                    jobId,
                    resultUrl: stableResult,
                    displayUrl: stableDisplay,
                    urlAfter: stableDisplay,
                  }
                : x
            ),
            // Keep the just-finished image selected with matching result URLs.
            resultUrl: stableResult,
            displayUrl: stableDisplay,
            urlAfter: stableDisplay,
            jobId,
          }));
        } catch (e) {
          const cancelled = B.isCancelledError(e) || comp._batchAbort;
          comp.setState((st) => ({
            files: st.files.map((x) =>
              x.id === itemId
                ? { ...x, st: cancelled ? "cancelled" : "error" }
                : x
            ),
          }));
          if (cancelled) {
            aborted = true;
            break;
          }
        }
      }
      if (aborted) {
        // Jobs sent ahead must not run on without this page.
        for (const [itemId, job] of posted) {
          if (finished.has(itemId)) continue;
          job
            .then((id) => fetch(API + "/api/jobs/" + id + "/cancel", { method: "POST" }))
            .catch(() => {});
        }
        comp.setState((st) => ({
          files: (st.files || []).map((x) => (x.st === "done" ? x : { ...x, jobId: null })),
        }));
        const cleared = comp.state && !comp.state.file && !(comp.state.files || []).length;
        if (!cleared) {
          comp.setState({
            status: "idle",
            pct: 0,
            paused: false,
            stage: i18n.t("stage.cancelled"),
            resultUrl: null,
            displayUrl: null,
            urlAfter: null,
            jobId: null,
          });
        }
        comp._jobId = null;
        await B.persistWorkspace(comp);
        this.refreshInterrupted(comp);
        return;
      }
      // Reselect first completed item so the canvas matches a strip pick.
      const doneFiles = (comp.state.files || []).filter((f) => f.st === "done");
      const active =
        doneFiles.find((f) => f.id === (comp.state && comp.state.activeId)) ||
        doneFiles[doneFiles.length - 1] ||
        null;
      if (active) {
        const resultUrl =
          active.resultUrl ||
          (active.jobId ? API + "/api/jobs/" + active.jobId + "/result" : null);
        const displayUrl =
          active.displayUrl ||
          active.urlAfter ||
          (active.jobId ? API + "/api/jobs/" + active.jobId + "/display" : null) ||
          resultUrl;
        comp._jobId = active.jobId || null;
        comp.setState({
          status: "done",
          pct: 100,
          activeId: active.id,
          file: active.file,
          url: active.url,
          name: active.name,
          w: active.w,
          h: active.h,
          hasAlpha: !!active.hasAlpha,
          jobId: active.jobId || null,
          resultUrl,
          displayUrl,
          urlAfter: displayUrl,
        });
      } else {
        comp.setState({ status: "done", pct: 100 });
      }
      await B.persistWorkspace(comp);
      if (comp._batchJobIds.length > 1) {
        try {
          await this.zipJobs(comp._batchJobIds);
        } catch (e) {
          console.warn("batch zip failed", e);
        }
      }
    },

    async runSimple(comp) {
      const epoch = comp ? (comp._uiEpoch = (comp._uiEpoch || 0) + 1) : 0;
      try {
        const file = comp.state.file;
        if (!file) throw new Error(i18n.t("alert.no_image"));
        const settings = B.settingsFromSimple(comp);
        const url = await runOne(comp, file, settings);
        if (comp._uiEpoch !== epoch) return;
        // Do not overwrite source url — before/after slider needs both
        if (url && comp._jobId) {
          const displayUrl = comp.state.displayUrl || url;
          comp.setState({
            status: "done",
            pct: 100,
            split: 50,
            resultUrl: url,
            displayUrl,
            urlAfter: displayUrl,
          });
        }
      } catch (e) {
        if (comp && comp._uiEpoch !== epoch) return;
        const cleared = !!(comp._jobId == null && comp.state && !comp.state.file && comp.state.status !== "running");
        if (!B.isCancelledError(e) && !cleared) {
          alert(i18n.t("alert.upscale_failed", { err: e.message || e }));
        }
        if (!cleared) {
          comp.setState({
            status: "idle",
            stage: B.isCancelledError(e) ? i18n.t("stage.cancelled") : "",
          });
        }
      }
    },

    cancel(comp) {
      // Stop batch from starting the next image after this job dies.
      if (comp) {
        comp._batchAbort = true;
        comp._cancelRequested = true;
        if (comp._runGen != null) comp._cancelGen = comp._runGen;
      }
      // Keep the job EventSource open until runOne sees cancelled/done/error
      // (or onerror after cancel). Only drop compare/extra streams.
      closeExtraEs(comp);
      const resetBatchRows = () => {
        if (!comp || !comp.setState) return;
        comp.setState((st) => ({
          files: (st.files || []).map((f) =>
            f && f.st === "run" ? { ...f, st: "queued", pct: 0 } : f
          ),
        }));
      };
      if (comp && comp._compareAbort) {
        try {
          comp._compareAbort.abort();
        } catch (_) {}
      }
      const compareId = comp && comp._compareId;
      if (compareId) {
        fetch(API + "/api/compare/" + compareId + "/cancel", { method: "POST" }).catch(
          () => {}
        );
        comp._compareId = null;
        if (comp) {
          resetBatchRows();
          comp.setState({
            status: "idle",
            pct: 0,
            paused: false,
            stage: i18n.t("stage.cancelled"),
          });
        }
        return;
      }
      const id =
        (comp && comp._jobId) ||
        (comp && comp.state && comp.state.jobId) ||
        null;
      if (!id) {
        if (comp) {
          resetBatchRows();
          comp.setState({
            status: "idle",
            pct: 0,
            paused: false,
            stage: i18n.t("stage.cancelled"),
          });
        }
        return;
      }
      resetBatchRows();
      comp._jobId = id;
      try {
        localStorage.setItem("upscale.lastJobId", id);
      } catch (_) {}
      comp.setState({ stage: i18n.t("stage.cancelling"), status: "running", paused: false });
      // Also clear pause so the worker can notice cancel while waiting.
      fetch(API + "/api/jobs/" + id + "/resume", { method: "POST" }).catch(() => {});
      fetch(API + "/api/jobs/" + id + "/cancel", { method: "POST" })
        .then((res) => {
          if (!res.ok) throw new Error("cancel HTTP " + res.status);
        })
        .catch((e) => {
          console.warn("cancel request failed", e);
          comp.setState({
            status: "idle",
            pct: 0,
            paused: false,
            stage: i18n.t("stage.cancel_failed"),
          });
        });
      // Keep EventSource open until cancelled/done/error arrives (runOne handler).
      // Reminder if the worker is mid-tile (cancel applies between tiles).
      clearTimeout(comp._cancelFallback);
      comp._cancelFallback = setTimeout(() => {
        if (comp.state && comp.state.status === "running" && comp._batchAbort) {
          comp.setState({
            stage: i18n.t("stage.cancelling_tile"),
            paused: false,
          });
        }
        this.refreshInterrupted(comp);
      }, 1500);
    },

    pause(comp) {
      if (!comp._jobId) return;
      fetch(API + "/api/jobs/" + comp._jobId + "/pause", { method: "POST" });
    },

    resume(comp) {
      if (!comp._jobId) return;
      fetch(API + "/api/jobs/" + comp._jobId + "/resume", { method: "POST" });
    },

    async zipJobs(jobIds) {
      const res = await fetch(API + "/api/zip", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ job_ids: jobIds }),
      });
      if (!res.ok) throw await B.serverError(res);
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "upscale-batch.zip";
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 30_000);
    },

    async downloadBatchZip(comp) {
      const ids = (comp._batchJobIds || []).filter(Boolean);
      if (!ids.length) {
        alert(i18n.t("alert.no_batch_zip"));
        return;
      }
      await this.zipJobs(ids);
    },
  });
})(window.__UpscaleBridge = window.__UpscaleBridge || {});
