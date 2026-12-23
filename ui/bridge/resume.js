/** Upscale bridge: continue a job from its checkpoint. Shares window.__UpscaleBridge (B) with the other parts. */
(function (B) {
  const API = B.API;

  Object.assign(B.actions, {
    async refreshInterrupted(comp) {
      try {
        const data = await (await fetch(API + "/api/jobs/interrupted")).json();
        const jobs = (data.jobs || []).filter(
          (j) => j && j.id && j.checkpoint && Number(j.checkpoint.flush_row) > 0
        );
        const first = jobs[0] || null;
        if (comp && typeof comp.setState === "function") {
          comp.setState({ interrupted: first, interruptedAll: jobs });
        }
        return jobs;
      } catch (e) {
        console.warn("interrupted poll failed", e);
        if (comp && typeof comp.setState === "function") {
          comp.setState({ interrupted: null, interruptedAll: [] });
        }
        return [];
      }
    },

    async resumeInterrupted(comp) {
      const interrupted = (comp.state && comp.state.interrupted) || null;
      const ck = (interrupted && interrupted.checkpoint) || null;
      const id = interrupted && interrupted.id;
      if (!id || !ck || !(Number(ck.flush_row) > 0)) {
        if (comp && typeof comp.setState === "function") {
          comp.setState({ interrupted: null, interruptedAll: [] });
        }
        alert(i18n.t("alert.no_interrupted"));
        return;
      }
      const passIdx = ck.pass_index;
      const passLabel =
        passIdx == null || passIdx === "" ? "?" : String(passIdx);
      const pct0 =
        ck.pct_approx != null
          ? Math.floor(Number(ck.pct_approx) * 100)
          : ck.flush_row && ck.out_h
            ? Math.floor((Number(ck.flush_row) / Number(ck.out_h)) * 100)
            : 0;
      const previewUrl = API + "/api/jobs/" + id + "/preview?t=" + Date.now();
      // Keep original source blob for before/after; show checkpoint as separate preview.
      const patch = {
        status: "running",
        paused: false,
        pct: pct0,
        stage: i18n.t("stage.resuming_checkpoint", { pass: passLabel }),
        interrupted: null,
        jobId: id,
        name: (interrupted && interrupted.input) || (comp.state && comp.state.name) || "image",
        checkpointPreview: previewUrl,
      };
      if (!(comp.state && comp.state.url)) {
        patch.url = previewUrl;
        patch.urlBefore = previewUrl;
      }
      const settings = interrupted && interrupted.settings;
      if (settings && typeof settings === "object") {
        if (settings.model) patch.model = settings.model;
        if (settings.scale != null) {
          patch.mode = "scale";
          patch.scale = settings.scale;
        }
        if (settings.algorithm) {
          patch.method = "classical";
          patch.algorithm = settings.algorithm;
          const vz = settings.vectorize || {};
          if (vz.engine) patch.vecEngine = vz.engine === "autotrace" ? "autotrace" : "vtracer";
          if (vz.color_precision != null) patch.vecColors = +vz.color_precision;
          if (vz.filter_speckle != null) patch.vecSpeckle = +vz.filter_speckle;
          if (vz.corner_threshold != null) patch.vecCorners = +vz.corner_threshold;
          if (vz.mode) patch.vecMode = vz.mode === "polygon" ? "polygon" : "spline";
          if (vz.max_trace_edge != null) patch.vecTrace = +vz.max_trace_edge;
        } else if (settings.model) {
          patch.method = "neural";
        }
        if (settings.format) patch.fmt = settings.format;
        if (settings.device) patch.device = settings.device;
        if (settings.tile != null) patch.tile = settings.tile;
        if (settings.overlap != null) patch.overlap = settings.overlap;
      }
      comp._batchAbort = false;
      comp._cancelRequested = false;
      comp._cancelGen = null;
      try {
        const res = await fetch(API + "/api/jobs/" + id + "/resume-checkpoint", {
          method: "POST",
        });
        if (!res.ok) throw await B.serverError(res);
        comp._jobId = id;
        const gen = (comp._runGen = (comp._runGen || 0) + 1);
        if (comp._jobEs) {
          const old = comp._jobEs;
          comp._jobEs = null;
          B.closeEs(old);
        }
        comp.setState(patch);
        return await new Promise((resolve, reject) => {
          let settled = false;
          const finish = (fn, val) => {
            if (settled) return;
            settled = true;
            if (comp._jobEs) comp._jobEs._onError = null;
            fn(val);
          };
          const onStreamError = (forced) => {
            const cancelThis = comp._cancelGen === gen || comp._cancelRequested || comp._batchAbort;
            const replaced = comp._runGen !== gen || comp._jobId !== id;
            if (forced !== true && !cancelThis && !replaced) return false;
            if (settled) return true;
            const err = new Error("cancelled");
            err.cancelled = true;
            if (cancelThis && !replaced) {
              comp.setState({ status: "idle", stage: i18n.t("stage.cancelled"), paused: false });
            }
            finish(reject, err);
            return true;
          };
          comp._jobEs = B.listenEvents(id, (ev) => {
            const t = ev.type || "progress";
            const stale = comp._runGen !== gen || comp._jobId !== id;
            if (t === "done") {
              if (comp._jobEs) {
                comp._jobEs._onError = null;
                try { comp._jobEs.close(); } catch (_) {}
              }
              if (stale || comp._cancelGen === gen) {
                const err = new Error("cancelled");
                err.cancelled = true;
                finish(reject, err);
                return;
              }
              const resultUrl = API + "/api/jobs/" + id + "/result";
              const displayUrl = API + "/api/jobs/" + id + "/display";
              const hist = B.withHistory(comp.state && comp.state.history, {
                name: (comp.state && comp.state.name) || "image",
                info: i18n.t("history.resumed_job"),
                time: i18n.t("history.resume_tag"),
                jobId: id,
                resultUrl,
                displayUrl: API + "/api/jobs/" + id + "/display", // a blob URL dies with the next run
              });
              B.waitForJobImage(displayUrl, 8, 100).then((url) => {
                if (comp._runGen !== gen || comp._jobId !== id || comp._cancelGen === gen) {
                  B.revokeUrl(url);
                  const err = new Error("cancelled");
                  err.cancelled = true;
                  finish(reject, err);
                  return;
                }
                comp.setState({
                  status: "done",
                  pct: 100,
                  paused: false,
                  resultUrl,
                  displayUrl: url,
                  urlAfter: url,
                  jobId: id,
                  history: hist,
                  stage: "",
                });
                B.persistWorkspace(comp);
                this.refreshInterrupted(comp);
                finish(resolve, resultUrl);
              });
            } else if (t === "error" || t === "cancelled") {
              if (comp._jobEs) {
                comp._jobEs._onError = null;
                try { comp._jobEs.close(); } catch (_) {}
              }
              if (!stale) {
                comp.setState({ status: "idle", stage: ev.message || t, paused: false });
              }
              this.refreshInterrupted(comp);
              const err = new Error(ev.message || t);
              if (t === "cancelled") err.cancelled = true;
              finish(reject, err);
            } else if (ev.pct != null || ev.message) {
              if (stale) return;
              const patchEv = {
                pct: ev.pct != null ? Math.floor(ev.pct * 100) : pct0,
                stage: ev.message || i18n.t("stage.resuming"),
                status: "running",
              };
              if (t !== "resumed" && comp.state && comp.state.paused) patchEv.paused = true;
              if (t === "resumed") patchEv.paused = false;
              comp.setState(patchEv);
            }
          }, onStreamError);
        });
      } catch (e) {
        console.error(e);
        if (!B.isCancelledError(e)) {
          alert(i18n.t("alert.resume_failed", { err: e.message || e }));
          comp.setState({ status: "idle", stage: "" });
        } else if (comp.state && comp.state.status === "running") {
          comp.setState({ status: "idle", stage: i18n.t("stage.cancelled"), paused: false });
        }
        this.refreshInterrupted(comp);
      }
    },
  });
})(window.__UpscaleBridge = window.__UpscaleBridge || {});
