import type { ModelLoader } from "../engine/model-loader.js";
import { offlinePackVerified } from "../engine/model-session.js";
import { text } from "../i18n";

/** Registers the offline service worker and keeps the status bar's connection line current.
 * Neural offline readiness requires both the service worker cache and a verified complete cached pack + runtime. */
export function startRuntimeStatus(models?: ModelLoader) {
  const offline = document.querySelector<HTMLElement>("#offline-status")!;
  let swReady = false;
  let failed = false;
  let modelSaved = models ? models.current.kind === "ready" && models.current.saved : false;
  let verifiedOffline = false;
  let verifySeq = 0;

  function render() {
    const ready = swReady && modelSaved && verifiedOffline;
    offline.classList.toggle("ready", ready && navigator.onLine);
    offline.textContent = !navigator.onLine ? text("offline")
      : ready ? text("ready") : failed ? text("offlineUnavailable")
      : import.meta.env.PROD ? text("preparing") : "";
  }

  function refresh() {
    const seq = ++verifySeq;
    if (!swReady || !modelSaved) {
      verifiedOffline = false;
      render();
      return;
    }
    render();
    void offlinePackVerified().then((ok) => {
      if (seq !== verifySeq) return;
      verifiedOffline = ok;
      render();
    });
  }

  models?.subscribe((phase) => {
    modelSaved = phase.kind === "ready" && phase.saved;
    refresh();
  });

  window.addEventListener("online", render);
  window.addEventListener("offline", render);
  refresh();
  if (import.meta.env.PROD && "serviceWorker" in navigator) {
    if (navigator.serviceWorker.controller) {
      swReady = true;
      refresh();
    }
    navigator.serviceWorker.addEventListener("controllerchange", () => {
      swReady = Boolean(navigator.serviceWorker.controller);
      failed = false;
      refresh();
    });
    void navigator.serviceWorker.register("/sw.js", { updateViaCache: "none" }).then(async (registration) => {
      const worker = registration.installing;
      worker?.addEventListener("statechange", () => {
        if (worker.state === "redundant" && !registration.active && !navigator.serviceWorker.controller) {
          failed = true;
          render();
        }
      });
      await navigator.serviceWorker.ready;
      if (navigator.serviceWorker.controller) {
        swReady = true;
        refresh();
      }
    }).catch(() => {
      if (!navigator.serviceWorker.controller) {
        failed = true;
        render();
      }
    });
  }
}
