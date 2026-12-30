const SHELL = "__SHELL_VERSION__";
const ASSETS = __ASSET_LIST__;
const knownAssets = new Set(ASSETS);

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(SHELL).then(async (cache) => {
    // Use bounded groups to avoid downloading the larger runtime files all at once.
    for (let start = 0; start < ASSETS.length; start += 8) {
      await cache.addAll(ASSETS.slice(start, start + 8));
    }
    await self.skipWaiting();
  }));
});

self.addEventListener("activate", (event) => {
  event.waitUntil((async () => {
    const names = await caches.keys();
    await Promise.all(names.filter((name) => name.startsWith("localats-shell-") && name !== SHELL)
      .map((name) => caches.delete(name)));
    await self.clients.claim();
  })());
});

self.addEventListener("message", (event) => {
  if (event.data?.type === "localats-shell-info" && event.ports?.[0]) {
    event.ports[0].postMessage({ shell: SHELL, assets: ASSETS });
  }
});

self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.method !== "GET") return;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;
  const path = request.mode === "navigate" && ["/", "/index.html"].includes(url.pathname) ? "/" : url.pathname;
  if (!knownAssets.has(path)) {
    // Offline, an address the app does not know gets the page-not-found game instead of the browser's error page.
    if (request.mode === "navigate") event.respondWith(fetch(request).catch(async () =>
      (await (await caches.open(SHELL)).match("/play/")) ?? Response.error()));
    return;
  }
  event.respondWith(caches.open(SHELL).then(async (cache) => {
    const entry = await cache.match(path);
    if (entry) return entry;
    // A controlled worker must never fetch inference code when an offline
    // audit loses a cached worker, runtime module, or WASM binary during initialization.
    if (path.endsWith(".js") || path.endsWith(".mjs") || path.endsWith(".wasm") || path.endsWith(".wasm.gz")) {
      return Response.error();
    }
    return fetch(request);
  }));
});
