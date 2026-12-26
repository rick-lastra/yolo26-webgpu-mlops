/* coi-serviceworker - habilita COOP/COEP en hosts estáticos como GitHub Pages */
if (typeof window === "undefined") {
  self.addEventListener("install", () => self.skipWaiting());
  self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

  self.addEventListener("fetch", (event) => {
    const req = event.request;
    if (req.cache === "only-if-cached" && req.mode !== "same-origin") {
      return;
    }

    event.respondWith(
      fetch(req)
        .then((response) => {
          if (response.status === 0) {
            return response;
          }
          const headers = new Headers(response.headers);
          headers.set("Cross-Origin-Embedder-Policy", "require-corp");
          headers.set("Cross-Origin-Opener-Policy", "same-origin");
          headers.set("Cross-Origin-Resource-Policy", "cross-origin");
          return new Response(response.body, {
            status: response.status,
            statusText: response.statusText,
            headers,
          });
        })
        .catch((err) => {
          console.error("COI fetch error:", err);
          return fetch(req);
        })
    );
  });
} else {
  (() => {
    const shouldReload = !window.crossOriginIsolated && "serviceWorker" in navigator;
    if (!shouldReload) return;

    navigator.serviceWorker
      .register("./coi-serviceworker.js")
      .then((registration) => {
        registration.addEventListener("updatefound", () => {
          const worker = registration.installing;
          if (!worker) return;
          worker.addEventListener("statechange", () => {
            if (worker.state === "activated" && !window.crossOriginIsolated) {
              window.location.reload();
            }
          });
        });
        if (registration.active && !window.crossOriginIsolated) {
          window.location.reload();
        }
      })
      .catch((err) => {
        console.warn("No se pudo registrar coi-serviceworker:", err);
      });
  })();
}