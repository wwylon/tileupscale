/* Online-demo layer, loaded before the app's own scripts. */
(() => {
  "use strict";
  window.__UPSCALE_DEMO__ = true; // the app must not send jobs ahead
  const realFetch = window.fetch.bind(window);
  let client = null;
  let lastShown = "";
  const LANG = "__DEMO_LANG__"; // filled in by the server
  const STRINGS = {
    en: {
      title: "Online demo",
      getApp: "Get the full app",
      ok: "OK",
      introTitle: "Prepare images for printing",
      introText: "tileupscale enlarges pictures for posters, canvas prints and large formats. At 300 dpi, an image 8,000 px wide prints about 68 cm (27 in) wide.",
      plain: "Ordinary resize, 8x",
      ours: "tileupscale, 8x",
      tryIt: "Try it",
      uploaded: "This is an online demo with limits. Your pictures are uploaded to Hugging Face.",
      cannotShow: "This file type cannot be shown here. Download the result to inspect it.",
      original: "Original (ordinary resize)",
      upscaled: "Upscaled",
      drag: "Drag to move.",
      reduced: "Showing a reduced preview.",
      close: "Close",
      details: "Details at full size",
      inspect: "Inspect details",
      about: "About / example",
      gpuFailed: "The GPU could not run this job: ",
    },
    pl: {
      title: "Wersja online",
      getApp: "Pobierz pełną aplikację",
      ok: "OK",
      introTitle: "Przygotuj obrazy do druku",
      introText: "tileupscale powiększa obrazy na plakaty, wydruki na płótnie i duże formaty. Przy 300 dpi obraz o szerokości 8000 px daje wydruk szeroki na około 68 cm.",
      plain: "Zwykłe powiększenie, 8x",
      ours: "tileupscale, 8x",
      tryIt: "Wypróbuj",
      uploaded: "To wersja online z ograniczeniami. Twoje obrazy są wysyłane na serwery Hugging Face.",
      cannotShow: "Tego typu pliku nie można tu wyświetlić. Pobierz wynik, aby go obejrzeć.",
      original: "Oryginał (zwykłe powiększenie)",
      upscaled: "Po powiększeniu",
      drag: "Przeciągnij, aby przesunąć.",
      reduced: "Widoczny jest pomniejszony podgląd.",
      close: "Zamknij",
      details: "Szczegóły w pełnym rozmiarze",
      inspect: "Obejrzyj szczegóły",
      about: "O programie / przykład",
      gpuFailed: "GPU nie mogło wykonać tego zadania: ",
    },
    zh: {
      title: "在线演示",
      getApp: "获取完整版应用",
      ok: "确定",
      introTitle: "为打印准备图片",
      introText: "tileupscale 可将图片放大，用于海报、油画布打印和大幅面输出。按 300 dpi 计算，8000 像素宽的图片可打印约 68 厘米宽。",
      plain: "普通放大，8 倍",
      ours: "tileupscale，8 倍",
      tryIt: "试一试",
      uploaded: "这是有使用限制的在线演示。您的图片会上传到 Hugging Face。",
      cannotShow: "此处无法显示该文件类型。请下载结果后查看。",
      original: "原图（普通放大）",
      upscaled: "放大后",
      drag: "拖动可移动。",
      reduced: "当前显示缩小的预览。",
      close: "关闭",
      details: "原始尺寸细节",
      inspect: "查看细节",
      about: "关于 / 示例",
      gpuFailed: "GPU 无法运行此任务：",
    },
    ar: {
      title: "نسخة تجريبية على الإنترنت",
      getApp: "احصل على التطبيق الكامل",
      ok: "حسنًا",
      introTitle: "جهّز الصور للطباعة",
      introText: "يكبّر tileupscale الصور للملصقات وطباعة القماش والمقاسات الكبيرة. بدقة 300 dpi تُطبع صورة عرضها 8000 بكسل بعرض يقارب 68 سم.",
      plain: "تكبير عادي، 8x",
      ours: "tileupscale، 8x",
      tryIt: "جرّبه",
      uploaded: "هذه نسخة تجريبية محدودة. تُرفع صورك إلى Hugging Face.",
      cannotShow: "لا يمكن عرض هذا النوع من الملفات هنا. نزّل النتيجة لفحصها.",
      original: "الأصل (تكبير عادي)",
      upscaled: "بعد التكبير",
      drag: "اسحب للتحريك.",
      reduced: "تُعرض معاينة مصغّرة.",
      close: "إغلاق",
      details: "التفاصيل بالحجم الكامل",
      inspect: "فحص التفاصيل",
      about: "حول / مثال",
      gpuFailed: "تعذّر على GPU تنفيذ هذه المهمة: ",
    },
  };
  const T = STRINGS[LANG] || STRINGS.en;

  function popup(message) {
    if (message === lastShown) return;
    lastShown = message;
    const show = () => {
      const box = document.createElement("dialog");
      box.dir = LANG === "ar" ? "rtl" : "ltr";
      box.style.cssText =
        "max-width:26rem;padding:1.25rem;border:1px solid #888;border-radius:8px;" +
        "font:15px/1.45 system-ui,sans-serif;background:#fff;color:#111";
      const title = document.createElement("strong");
      title.textContent = T.title;
      const text = document.createElement("p");
      text.textContent = message;
      const link = document.createElement("a");
      link.href = "https://tileupscale.dev/";
      link.target = "_blank";
      link.rel = "noopener";
      link.textContent = T.getApp;
      const close = document.createElement("button");
      close.textContent = T.ok;
      close.style.cssText = "float:right;padding:.35rem 1.1rem";
      close.onclick = () => box.close();
      box.onclose = () => {
        box.remove();
        lastShown = "";
      };
      box.append(title, text, link, close);
      document.body.append(box);
      box.showModal();
    };
    if (document.body) show();
    else document.addEventListener("DOMContentLoaded", show);
  }

  const SITE = "https://tileupscale.dev/";
  const REPO = "https://github.com/wwylon/tileupscale";
  let last = null; // the newest job: {id, file, crop, done}
  let inspectButton = null;

  function el(tag, css, text) {
    const node = document.createElement(tag);
    if (css) node.style.cssText = css;
    if (text) node.textContent = text;
    return node;
  }

  const BUTTON =
    "padding:.4rem .8rem;border:1px solid #2ec4b6;border-radius:6px;cursor:pointer;" +
    "font:600 13px system-ui,sans-serif;background:#0b0e11;color:#2ec4b6;text-decoration:none";
  const DIALOG =
    "padding:1.25rem;border:1px solid #444;border-radius:10px;background:#12161b;color:#eee;" +
    "font:15px/1.5 system-ui,sans-serif;max-width:min(56rem,94vw);max-height:92vh";

  function button(text, onClick) {
    const node = el("button", BUTTON, text);
    node.type = "button";
    node.onclick = onClick;
    return node;
  }

  function openDialog(css) {
    const box = el("dialog", DIALOG + (css || ""));
    box.onclose = () => box.remove();
    box.dir = LANG === "ar" ? "rtl" : "ltr";
    document.body.append(box);
    return box;
  }

  function intro() {
    const box = openDialog();
    box.append(
      el("strong", "font-size:20px", T.introTitle),
      el(
        "p",
        "",
        T.introText
      )
    );
    const pair = el("div", "display:flex;gap:8px;flex-wrap:wrap");
    [
      ["img/x8-a-bic.webp", T.plain],
      ["img/x8-a-out.webp", T.ours],
    ].forEach(([path, label]) => {
      const figure = el("figure", "margin:0;flex:1 1 14rem");
      const image = el("img", "width:100%;height:auto;max-height:46vh;object-fit:contain");
      image.src = SITE + path;
      image.alt = label;
      figure.append(image, el("figcaption", "text-align:center;font-size:13px", label));
      pair.append(figure);
    });
    const row = el("div", "display:flex;gap:8px;justify-content:flex-end;margin-top:1rem");
    const repo = el("a", BUTTON, "GitHub");
    repo.href = REPO;
    repo.target = "_blank";
    repo.rel = "noopener";
    row.append(repo, button(T.tryIt, () => box.close()));
    box.append(
      pair,
      el(
        "p",
        "font-size:13px;color:#aaa",
        T.uploaded
      ),
      row
    );
    box.showModal();
  }

  function loadImage(url) {
    return new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = reject;
      image.src = url;
    });
  }

  /* Same spot of the original and the result, at the result's real pixels. */
  async function inspect() {
    if (!last || !last.done) return;
    const sourceUrl = URL.createObjectURL(last.file);
    let before, after;
    let reduced = false;
    try {
      before = await loadImage(sourceUrl);
      try {
        after = await loadImage("/api/jobs/" + last.id + "/result");
      } catch (_) {
        after = await loadImage("/api/jobs/" + last.id + "/display"); // e.g. TIFF
        reduced = true;
      }
    } catch (_) {
      popup(T.cannotShow);
      return;
    } finally {
      URL.revokeObjectURL(sourceUrl);
    }
    const src = last.crop || { x: 0, y: 0, w: before.naturalWidth, h: before.naturalHeight };
    const factor = after.naturalWidth / src.w;
    let zoom = 1;
    let cx = after.naturalWidth / 2;
    let cy = after.naturalHeight / 2;

    const box = openDialog(";width:94vw;max-width:94vw");
    const views = el("div", "display:flex;gap:8px;margin:.75rem 0");
    const canvases = [T.original, T.upscaled].map((label) => {
      const figure = el("figure", "margin:0;flex:1;min-width:0");
      const canvas = el("canvas", "width:100%;height:62vh;cursor:grab;touch-action:none");
      figure.append(el("figcaption", "font-size:13px", label), canvas);
      views.append(figure);
      return canvas;
    });

    function draw() {
      canvases.forEach((canvas, index) => {
        canvas.width = canvas.clientWidth;
        canvas.height = canvas.clientHeight;
        const w = canvas.width / zoom;
        const h = canvas.height / zoom;
        const g = canvas.getContext("2d");
        g.imageSmoothingQuality = "high";
        const s = index ? 1 : factor;
        const ox = index ? 0 : src.x;
        const oy = index ? 0 : src.y;
        g.drawImage(
          index ? after : before,
          ox + (cx - w / 2) / s,
          oy + (cy - h / 2) / s,
          w / s,
          h / s,
          0,
          0,
          canvas.width,
          canvas.height
        );
      });
    }

    canvases.forEach((canvas) => {
      canvas.onpointerdown = (down) => {
        canvas.setPointerCapture(down.pointerId);
        let { clientX: x, clientY: y } = down;
        canvas.onpointermove = (move) => {
          cx = Math.min(after.naturalWidth, Math.max(0, cx - (move.clientX - x) / zoom));
          cy = Math.min(after.naturalHeight, Math.max(0, cy - (move.clientY - y) / zoom));
          x = move.clientX;
          y = move.clientY;
          draw();
        };
        canvas.onpointerup = () => (canvas.onpointermove = null);
      };
    });

    const row = el("div", "display:flex;gap:8px;align-items:center;flex-wrap:wrap");
    [1, 2, 4].forEach((value) =>
      row.append(
        button(value * 100 + "%", () => {
          zoom = value;
          draw();
        })
      )
    );
    row.append(
      el(
        "span",
        "flex:1;font-size:13px;color:#aaa",
        reduced ? T.drag + " " + T.reduced : T.drag
      ),
      button(T.close, () => box.close())
    );
    box.append(el("strong", "", T.details), views, row);
    box.showModal();
    draw();
  }

  function toolbar() {
    const bar = el(
      "div",
      "position:fixed;left:50%;bottom:8px;transform:translateX(-50%);z-index:1000;" +
        "display:flex;gap:6px;white-space:nowrap"
    );
    inspectButton = button(T.inspect, inspect);
    inspectButton.hidden = !(last && last.done);
    const repo = el("a", BUTTON, "GitHub");
    repo.href = REPO;
    repo.target = "_blank";
    repo.rel = "noopener";
    bar.append(inspectButton, button(T.about, intro), repo);
    document.body.append(bar);
  }

  const SAMPLE_ID = "e".repeat(32);

  /* On a first visit, save the example the way the app saves its own work. */
  async function seedExample() {
    if (localStorage.getItem("upscale.workspace") || localStorage.getItem("demo_seeded")) return;
    const reply = await realFetch("/demo/sample.png");
    if (!reply.ok) return;
    const blob = await reply.blob();
    const name = "example-sunflower.png";
    const db = await new Promise((resolve, reject) => {
      const open = indexedDB.open("upscale-db", 1);
      open.onupgradeneeded = () => open.result.createObjectStore("session");
      open.onsuccess = () => resolve(open.result);
      open.onerror = () => reject(open.error);
    });
    await new Promise((resolve, reject) => {
      const tx = db.transaction("session", "readwrite");
      tx.objectStore("session").put([{ id: "example", name, type: "image/png", blob }], "images");
      tx.oncomplete = resolve;
      tx.onerror = () => reject(tx.error);
    });
    db.close();
    const item = { id: "example", name, w: 96, h: 90, st: "done", pct: 100, jobId: SAMPLE_ID };
    localStorage.setItem(
      "upscale.workspace",
      JSON.stringify({ batch: [item], activeId: item.id, jobId: SAMPLE_ID, status: "done", scale: 4 })
    );
    localStorage.setItem("demo_seeded", "1"); // not again after "Clear"
  }

  /* Run the seeding just before the app restores its saved work. */
  let backend;
  Object.defineProperty(window, "UpscaleBackend", {
    configurable: true,
    get: () => backend,
    set: (value) => {
      backend = value;
      const restore = value && value.restoreSession;
      if (!restore) return;
      value.restoreSession = async (comp) => {
        await seedExample().catch((err) => console.warn("example not loaded", err));
        return restore(comp);
      };
    },
  });

  document.addEventListener("DOMContentLoaded", () => {
    // The app renders into <body>; add our parts after it has done so.
    setTimeout(() => {
      toolbar();
      if (!sessionStorage.getItem("demo_intro")) {
        sessionStorage.setItem("demo_intro", "1");
        intro();
      }
    }, 800);
  });

  async function runOnGpu(jobId) {
    try {
      if (!client) {
        const lib = await import("https://cdn.jsdelivr.net/npm/@gradio/client/dist/index.min.js");
        client = await lib.Client.connect(location.origin);
      }
      const reply = await client.predict("/run_job", { job_id: jobId });
      if (reply.data[0] === "done" && last && last.id === jobId) {
        last.done = true;
        if (inspectButton) inspectButton.hidden = false;
      }
    } catch (err) {
      client = null;
      popup(T.gpuFailed + ((err && err.message) || err));
      realFetch("/api/jobs/" + jobId + "/cancel", { method: "POST" }).catch(() => {});
    }
  }

  window.fetch = async (input, init) => {
    const res = await realFetch(input, init);
    const url = new URL(typeof input === "string" ? input : input.url || input, location.href);
    const method = ((init && init.method) || "GET").toUpperCase();
    const isNewJob = method === "POST" && url.pathname === "/api/jobs";
    if (res.headers.get("X-Demo-Blocked") || (isNewJob && res.status === 400)) {
      res
        .clone()
        .json()
        .then((body) => popup(body.detail))
        .catch(() => {});
    } else if (isNewJob && res.ok) {
      res
        .clone()
        .json()
        .then((body) => {
          const form = init.body;
          const settings = JSON.parse(form.get("settings") || "{}");
          last = { id: body.id, file: form.get("file"), crop: settings.crop, done: false };
          if (inspectButton) inspectButton.hidden = true;
          runOnGpu(body.id);
        });
    }
    return res;
  };
})();
