/** Upscale bridge: compare models, classical methods and filters on one crop. Shares window.__UpscaleBridge (B) with the other parts. */
(function (B) {
  const API = B.API;

  Object.assign(B.actions, {
    async compareModels(comp) {
      try {
        await this.compareViaApi(comp);
      } catch (e) {
        if (B.isCancelledError(e) || (e && e.name === "AbortError") || (comp && comp._batchAbort)) {
          comp.setState({ status: "idle", paused: false, stage: i18n.t("stage.cancelled") });
          return;
        }
        console.warn("compare API failed, falling back to sequential jobs", e);
        const s = comp.state;
        const sel = this._compareSelection(comp);
        if (!s.file || !sel.total) return;
        const size = +s.cropSize || 128;
        const cx = s.cx != null ? s.cx : 0.5;
        const cy = s.cy != null ? s.cy : 0.5;
        const x = Math.max(0, Math.round(cx * s.w - size / 2));
        const y = Math.max(0, Math.round(cy * s.h - size / 2));
        const crop = {
          x,
          y,
          w: Math.min(size, s.w - x),
          h: Math.min(size, s.h - y),
        };
        const variants = [
          ...sel.models.map((n) => ({
            id: n,
            name: n,
            kind: "model",
            settings: { model: n, algorithm: null, filters: {} },
          })),
          ...sel.algorithms.map((n) => ({
            id: "algo:" + n,
            name: i18n.t("cmp.variant_classical", { name: n }),
            kind: "algorithm",
            settings: { model: sel.base_model, algorithm: n, filters: {} },
          })),
          ...sel.filters.map((n) => {
            const filters = {
              pre_denoise: 0,
              jpeg_clean: 0,
              deblur: 0,
              edge: 0,
              grain: 0,
              color_contrast: 0,
              halo_reduce: 0,
            };
            const map = {
              denoise: "pre_denoise",
              jpeg: "jpeg_clean",
              deblur: "deblur",
              edge: "edge",
              grain: "grain",
              color: "color_contrast",
              halo: "halo_reduce",
            };
            if (n !== "none" && map[n]) {
              filters[map[n]] = sel.filter_amounts[n] != null ? sel.filter_amounts[n] : 0.35;
            }
            return {
              id: "filt:" + n,
              name: n === "none" ? i18n.t("cmp.variant_no_filters") : i18n.t("cmp.variant_filter", { name: n }),
              kind: "filter",
              settings: {
                model: sel.base_model,
                algorithm: sel.base_algorithm,
                filters,
              },
            };
          }),
        ];
        const items = variants.map((v) => ({
          id: v.id,
          name: v.name,
          kind: v.kind,
          done: false,
          secs: 0,
          url: null,
        }));
        comp.setState({ cmp: items, cpx: 0, cpy: 0, status: "running" });
        for (let i = 0; i < variants.length; i++) {
          if (comp._batchAbort) break;
          const v = variants[i];
          const t0 = performance.now();
          try {
            const base = B.settingsFromAdvanced(comp);
            const settings = {
              ...base,
              scale:
                typeof comp.curScale === "function" ? comp.curScale() : base.scale || 4,
              target_size: null,
              width: null,
              height: null,
              model: v.settings.model,
              algorithm: v.settings.algorithm || null,
              filters: { ...(base.filters || {}), ...(v.settings.filters || {}) },
              crop,
              format: "png",
              mid_pass_previews: false,
            };
            if (!settings.algorithm) delete settings.algorithm;
            const { id } = await B.postJob(s.file, settings);
            comp._jobId = id;
            await new Promise((resolve, reject) => {
              let settled = false;
              const done = (fn, val) => {
                if (settled) return;
                settled = true;
                fn(val);
              };
              const es = B.trackEs(
                comp,
                B.listenEvents(
                  id,
                  (ev) => {
                    if (ev.type === "done") {
                      es._onError = null;
                      try { es.close(); } catch (_) {}
                      done(resolve);
                    } else if (ev.type === "error" || ev.type === "cancelled") {
                      es._onError = null;
                      try { es.close(); } catch (_) {}
                      done(
                        reject,
                        Object.assign(new Error(ev.message || ev.type), {
                          cancelled: ev.type === "cancelled",
                        })
                      );
                    }
                  },
                  (forced) => {
                    if (forced !== true && !(comp._batchAbort || comp._cancelRequested)) return false;
                    done(reject, Object.assign(new Error("cancelled"), { cancelled: true }));
                    return true;
                  }
                )
              );
            });
            if (comp._batchAbort) break;
            const secs = (performance.now() - t0) / 1000;
            const url = API + "/api/jobs/" + id + "/result";
            comp.setState((st) => ({
              cmp: st.cmp.map((c, xi) =>
                xi === i ? { ...c, done: true, secs, url } : c
              ),
            }));
          } catch (err) {
            if (comp._batchAbort || B.isCancelledError(err)) break;
            comp.setState((st) => ({
              cmp: st.cmp.map((c, xi) =>
                xi === i ? { ...c, done: true, secs: 0, error: String(err) } : c
              ),
            }));
          }
        }
        comp._jobId = null;
        comp.setState({
          status: "idle",
          stage: comp._batchAbort ? i18n.t("stage.cancelled") : "",
        });
      }
    },

    _compareSelection(comp) {
      const s = comp.state || {};
      const models = s.cmpSel || [];
      const algorithms = s.cmpAlgoSel || [];
      const filters = [];
      const filter_amounts = {};
      if (s.cmpIncludeFilters && s.filt) {
        Object.entries(s.filt).forEach(([k, x]) => {
          if (x && x.on) {
            filters.push(k);
            filter_amounts[k] = (x.v != null ? +x.v : 0) / 100;
          }
        });
      }
      return {
        models,
        algorithms,
        filters,
        filter_amounts,
        base_model: s.model || "RealESRGAN_x4plus",
        base_algorithm:
          s.method === "classical" && s.algorithm ? s.algorithm : null,
        total: models.length + algorithms.length + filters.length,
      };
    },

    async compareViaApi(comp) {
      const s = comp.state;
      const sel = this._compareSelection(comp);
      if (!s.file || !sel.total) return;
      const size = +s.cropSize || 128;
      const cx = s.cx != null ? s.cx : 0.5;
      const cy = s.cy != null ? s.cy : 0.5;
      const x = Math.max(0, Math.round(cx * s.w - size / 2));
      const y = Math.max(0, Math.round(cy * s.h - size / 2));
      const fd = new FormData();
      fd.append("file", s.file, s.file.name || "image.png");
      fd.append(
        "body",
        JSON.stringify({
          models: sel.models,
          algorithms: sel.algorithms,
          filters: sel.filters,
          filter_amounts: sel.filter_amounts,
          base_model: sel.base_model,
          base_algorithm: sel.base_algorithm,
          crop: { x, y, w: Math.min(size, s.w - x), h: Math.min(size, s.h - y) },
          scale:
            typeof comp.curScale === "function" ? comp.curScale() : s.scale || 4,
          device: s.device || "auto",
          half: s.half == null ? null : !!s.half,
        })
      );
      const placeholder = [
        ...sel.models.map((n) => ({ id: n, name: n, kind: "model" })),
        ...sel.algorithms.map((n) => ({
          id: "algo:" + n,
          name: i18n.t("cmp.variant_classical", { name: n }),
          kind: "algorithm",
        })),
        ...(sel.filters || []).map((n) => ({
          id: "filt:" + n,
          name: i18n.t("cmp.variant_filter", { name: n }),
          kind: "filter",
        })),
      ].map((x) => ({ ...x, done: false, secs: 0, url: null }));
      const ac = new AbortController();
      comp._compareAbort = ac;
      comp._compareId = null;
      comp._batchAbort = false;
      comp._cancelRequested = false;
      comp.setState({
        cmp: placeholder,
        cpx: 0,
        cpy: 0,
        status: "running",
        stage: i18n.t("stage.comparing"),
        pct: 0,
        paused: false,
      });
      const mapResults = (runId, rows) =>
        (rows || []).map((r) => {
          const id = r.id || r.model;
          return {
            id,
            name: r.label || id,
            kind: r.kind || "model",
            done: true,
            secs: r.seconds || 0,
            url: r.path
              ? API + "/api/compare/" + runId + "/" + encodeURIComponent(id)
              : null,
            error: r.error || null,
          };
        });
      const mergePartial = (runId, rows, stMsg, doneCount, totalCount) => {
        const doneMap = {};
        mapResults(runId, rows).forEach((r) => {
          doneMap[r.id] = r;
        });
        const total = totalCount || placeholder.length || 1;
        const done = doneCount != null ? doneCount : Object.keys(doneMap).length;
        const pct = Math.max(0, Math.min(99, Math.round((done / total) * 100)));
        comp.setState((st) => ({
          cmp: (st.cmp || placeholder).map((c) => doneMap[c.id] || c),
          stage: stMsg || i18n.t("stage.comparing"),
          pct,
        }));
      };
      try {
        const res = await fetch(API + "/api/compare", {
          method: "POST",
          body: fd,
          signal: ac.signal,
        });
        if (!res.ok) throw await B.serverError(res);
        const started = await res.json();
        const runId = started.id;
        if (!runId) throw new Error("compare returned no id");
        comp._compareId = runId;
        const sleep = (ms) =>
          new Promise((resolve, reject) => {
            const onAbort = () => {
              clearTimeout(t);
              reject(Object.assign(new Error("cancelled"), { cancelled: true }));
            };
            const t = setTimeout(() => {
              ac.signal.removeEventListener("abort", onAbort);
              resolve();
            }, ms);
            ac.signal.addEventListener("abort", onAbort, { once: true });
          });
        while (true) {
          if (comp._batchAbort || ac.signal.aborted) {
            fetch(API + "/api/compare/" + runId + "/cancel", { method: "POST" }).catch(
              () => {}
            );
            throw Object.assign(new Error("cancelled"), { cancelled: true });
          }
          const stRes = await fetch(API + "/api/compare/" + runId + "/status", {
            signal: ac.signal,
          });
          if (!stRes.ok) throw new Error(await stRes.text());
          const st = await stRes.json();
          const total =
            st.total != null ? st.total : placeholder.length || sel.total || 1;
          const doneCount =
            st.done_count != null
              ? st.done_count
              : (st.results && st.results.length) || 0;
          if (st.results && st.results.length)
            mergePartial(runId, st.results, st.message, doneCount, total);
          else if (st.message || doneCount) {
            comp.setState({
              stage: st.message || i18n.t("stage.comparing"),
              pct: Math.max(
                0,
                Math.min(99, Math.round((doneCount / total) * 100))
              ),
            });
          }
          if (st.state === "done") {
            const results = mapResults(runId, st.results);
            // Keep placeholder slots for variants that never ran.
            const byId = {};
            results.forEach((r) => {
              byId[r.id] = r;
            });
            comp.setState({
              cmp: placeholder.map((c) => byId[c.id] || { ...c, done: true }),
              status: "idle",
              stage: "",
              pct: 100,
            });
            return st;
          }
          if (st.state === "cancelled") {
            const results = mapResults(runId, st.results);
            const byId = {};
            results.forEach((r) => {
              byId[r.id] = r;
            });
            comp.setState({
              cmp: placeholder.map((c) => byId[c.id] || c),
              status: "idle",
              stage: i18n.t("stage.cancelled"),
            });
            throw Object.assign(new Error("cancelled"), { cancelled: true });
          }
          if (st.state === "error") {
            throw new Error(st.error || i18n.t("cmp.failed"));
          }
          await sleep(400);
        }
      } catch (e) {
        if (B.isCancelledError(e) || (e && e.name === "AbortError") || comp._batchAbort) {
          comp.setState({ status: "idle", paused: false, stage: i18n.t("stage.cancelled") });
          throw Object.assign(e instanceof Error ? e : new Error("cancelled"), {
            cancelled: true,
          });
        }
        throw e;
      } finally {
        comp._compareId = null;
        comp._compareAbort = null;
      }
    },
  });
})(window.__UpscaleBridge = window.__UpscaleBridge || {});
