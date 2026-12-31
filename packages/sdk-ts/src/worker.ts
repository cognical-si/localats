import type { Reply, Request } from "./runtime/onnx-worker.js";

// Keep this module entrypoint free of static imports that use top-level await
// (such as core/bindings.ts). In ES module Web Workers, registering onmessage
// after a top-level await causes early postMessage() calls from the main thread
// to be dropped while WASM initialization is in flight.
const worker = self as unknown as DedicatedWorkerGlobalScope;
const runtimePromise = import("./runtime/worker-entry.js");

worker.onmessage = ({ data }: MessageEvent<Request>) => {
  if (data.action === "abort") {
    void runtimePromise.then(({ abortWorkerRequest }) => abortWorkerRequest(data.id)).catch(() => undefined);
    return;
  }
  void runtimePromise.then(
    ({ handleWorkerRequest }) => handleWorkerRequest(worker, data),
    (error: unknown) => {
      worker.postMessage({
        id: data.id,
        error: error instanceof Error ? error.message : String(error),
        name: error instanceof Error ? error.name : "Error",
      } satisfies Reply);
    },
  );
};
