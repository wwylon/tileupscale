/**
 * Starts the bridge between the design-doc UI (DCLogic) and the FastAPI job API.
 * Load last, after every file in ui/bridge/ (core.js first). The code lives there.
 */
(function (B) {
  function boot() {
    B.hydrateSystem(null);
    // Design components mount slightly later — re-apply once
    setTimeout(() => B.hydrateSystem(null), 800);
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})(window.__UpscaleBridge);
