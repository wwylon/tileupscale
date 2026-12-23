/** Upscale bridge: job panel (queue, history, disk use). Shares window.__UpscaleBridge (B) with the other parts. */
(function (B) {
  const API = B.API;
  const REFRESH_MS = 2000;
  const STATES = {
    queued: () => i18n.t("jobs.state.queued"),
    running: () => i18n.t("jobs.state.running"),
    paused: () => i18n.t("jobs.state.paused"),
    done: () => i18n.t("jobs.state.done"),
    error: () => i18n.t("jobs.state.error"),
    cancelled: () => i18n.t("jobs.state.cancelled"),
    cancelling: () => i18n.t("jobs.state.cancelling"),
  };

  function fmtBytes(n) {
    if (n >= 1e9) return (n / 1e9).toFixed(1) + " GB";
    if (n >= 1e6) return Math.round(n / 1e6) + " MB";
    return Math.max(1, Math.round(n / 1e3)) + " KB";
  }

  function fmtSeconds(s) {
    if (s < 60) return Math.max(1, Math.round(s)) + " s";
    if (s < 3600) return Math.round(s / 60) + " min";
    return Math.floor(s / 3600) + " h " + Math.round((s % 3600) / 60) + " min";
  }

  /** One line about a job, such as "Running · 40% · about 2 min left". */
  function jobLine(job) {
    const parts = [(STATES[job.cancelling ? "cancelling" : job.state] || (() => job.state))()];
    if (job.state === "running" || job.state === "paused") parts.push(Math.floor((job.pct || 0) * 100) + "%");
    if (job.seconds_left != null) parts.push(i18n.t("jobs.left", { time: fmtSeconds(job.seconds_left) }));
    if (!job.active) {
      parts.push(new Date(job.time * 1000).toLocaleString(i18n.locale, { dateStyle: "short", timeStyle: "short" }));
      parts.push(fmtBytes(job.bytes));
    }
    if (job.error) parts.push(job.error);
    return parts.join(" · ");
  }

  function el(tag, props, ...children) {
    const node = Object.assign(document.createElement(tag), props || {});
    node.append(...children.filter(Boolean));
    return node;
  }

  function button(text, onclick, kind) {
    return el("button", { type: "button", className: "btn " + (kind || "btn-secondary"), textContent: text, onclick });
  }

  function link(text, href) {
    const a = el("a", { className: "btn btn-secondary", textContent: text, href });
    a.setAttribute("download", "");
    return a;
  }

  async function send(path, method) {
    const res = await fetch(API + path, { method });
    if (!res.ok) throw await B.serverError(res);
  }

  function actionsFor(job, act) {
    const url = "/api/jobs/" + job.id;
    if (job.cancelling) return [];
    if (job.active) return [button(i18n.t("action.cancel"), () => act(() => send(url + "/cancel", "POST")), "btn-ghost")];
    return [
      job.has_result && link(i18n.t("jobs.download"), API + url + "/result"),
      job.has_tiles && link(i18n.t("jobs.tiles"), API + url + "/tiles"),
      button(i18n.t("jobs.folder"), () => act(() => send(url + "/open-folder", "POST"))),
      button(
        i18n.t("jobs.delete"),
        () => {
          if (confirm(i18n.t("jobs.delete_confirm", { name: job.name }))) act(() => send(url, "DELETE"));
        },
        "btn-ghost"
      ),
    ];
  }

  function row(job, act) {
    const box = el("div", { className: "job-row" });
    box.style.cssText =
      "display:flex;flex-wrap:wrap;justify-content:space-between;gap:12px;align-items:center;padding:12px 0;border-bottom:1px solid var(--color-neutral-300)";
    const name = el("div", { textContent: job.name, title: job.name });
    name.style.cssText = "font-weight:700;overflow:hidden;text-overflow:ellipsis;white-space:nowrap";
    const info = el("div", { textContent: jobLine(job) });
    info.style.cssText = "font-size:calc(13px*var(--fs,1))";
    const text = el("div", {}, name, info);
    text.style.cssText = "flex:1 1 240px;min-width:0";
    if (job.active) {
      const bar = el("progress", { max: 1, value: job.pct || 0 });
      bar.setAttribute("aria-label", job.name);
      bar.style.cssText = "width:100%;accent-color:var(--color-accent)";
      text.append(bar);
    }
    const buttons = el("div", {}, ...actionsFor(job, act));
    buttons.style.cssText = "display:flex;flex-wrap:wrap;gap:8px";
    box.append(text, buttons);
    return box;
  }

  function openJobs() {
    if (document.getElementById("upscale-jobs")) return;
    const list = el("div");
    const summary = el("div");
    summary.style.cssText = "font-size:calc(13px*var(--fs,1))";
    const dialog = el("dialog", { id: "upscale-jobs" });
    dialog.setAttribute("aria-label", i18n.t("jobs.title"));
    dialog.style.cssText =
      "width:min(760px,94vw);max-height:86vh;overflow:auto;padding:24px;border:2px solid var(--color-divider);background:var(--color-bg);color:var(--color-text);font-family:var(--font-body)";
    const heading = el("h2", { textContent: i18n.t("jobs.title") });
    heading.style.cssText = "margin:0;font-size:calc(26px*var(--fs,1))";
    const head = el("div", {}, heading, button(i18n.t("common.close"), () => dialog.close(), "btn-ghost"));
    head.style.cssText = "display:flex;justify-content:space-between;align-items:center;gap:12px";
    dialog.append(head, summary, list);

    let shown = "";
    let timer = null;
    const refresh = async () => {
      clearTimeout(timer);
      try {
        const res = await fetch(API + "/api/jobs");
        if (!res.ok) throw await B.serverError(res);
        const data = await res.json();
        if (!dialog.isConnected) return;
        summary.textContent = i18n.t("jobs.space", {
          used: fmtBytes(data.bytes),
          free: fmtBytes(data.free_bytes),
          hours: data.keep_hours,
        });
        // Redraw only on a change, so a button keeps the keyboard focus.
        const now = JSON.stringify(data.jobs);
        if (now !== shown) {
          shown = now;
          list.replaceChildren(...data.jobs.map((job) => row(job, act)));
          if (!data.jobs.length) list.textContent = i18n.t("history.empty");
        }
      } catch (e) {
        summary.textContent = String(e.message || e);
      }
      if (dialog.isConnected) timer = setTimeout(refresh, REFRESH_MS);
    };
    const act = async (work) => {
      try {
        await work();
      } catch (e) {
        alert(e.message || e);
      }
      refresh();
    };
    dialog.addEventListener("close", () => {
      clearTimeout(timer);
      dialog.remove();
    });
    document.body.append(dialog);
    dialog.showModal();
    refresh();
  }

  async function downloadTiles(jobId) {
    try {
      const res = await fetch(API + "/api/jobs/" + jobId + "/tiles");
      if (!res.ok) throw await B.serverError(res);
      const url = URL.createObjectURL(await res.blob());
      const a = el("a", { href: url, download: "tiles.zip" });
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 30_000);
    } catch (e) {
      alert(e.message || e);
    }
  }

  Object.assign(B, { jobLine });
  Object.assign(B.actions, { openJobs, downloadTiles });
})(window.__UpscaleBridge = window.__UpscaleBridge || {});
