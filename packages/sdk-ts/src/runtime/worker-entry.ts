import { LocalAtsLimitError } from "../inference/pipeline.js";
import { extractDocument } from "../ingest/index.js";
import { PackLoadError } from "./pack-store.js";
import { WorkerSession } from "./worker-session.js";
import type { Reply, Request } from "./onnx-worker.js";

const MAX_TEXT = 200_000;
const controllers = new Map<number, AbortController>();
const abortedBeforeStart = new Set<number>();
const session = new WorkerSession();

export function abortWorkerRequest(id: number): void {
  const controller = controllers.get(id);
  if (controller) {
    controller.abort();
  } else {
    abortedBeforeStart.add(id);
  }
}

export async function handleWorkerRequest(
  worker: DedicatedWorkerGlobalScope,
  data: Exclude<Request, { action: "abort" }>,
): Promise<void> {
  const { id, action } = data;
  const controller = new AbortController();
  if (abortedBeforeStart.delete(id)) {
    controller.abort(new DOMException("Aborted", "AbortError"));
  }
  controllers.set(id, controller);
  const send = (message: Reply) => worker.postMessage(message);
  try {
    controller.signal.throwIfAborted();
    if (action === "create") {
      const result = await session.load(id, data.options, controller.signal,
        (loaded, total) => send({ id, progress: [loaded, total] }));
      send({ id, result });
    } else if (action === "extract") {
      const { prepared } = await extractDocument(data.input, undefined, controller.signal);
      if (prepared.text.length > MAX_TEXT) throw new Error("The extracted text is too long. Paste a shorter version.");
      send({ id, result: prepared });
    } else {
      send({ id, result: await session.audit(data.loadId, { ...data.input, signal: controller.signal }, data.identity) });
    }
  } catch (error) {
    send({
      id,
      error: error instanceof Error ? error.message : String(error),
      name: error instanceof Error ? error.name : "Error",
      ...(error instanceof PackLoadError
        ? { code: error.code }
        : error instanceof LocalAtsLimitError
          ? { code: "FILE_LIMIT_EXCEEDED" as const }
          : {}),
    });
  } finally {
    controllers.delete(id);
    abortedBeforeStart.delete(id);
  }
}
