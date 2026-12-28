import { audit } from "../inference/pipeline.js";
import type { AuditInput, LocalATS, Policy } from "../types.js";
import type { ReaderBackend } from "./backend.js";
import type { IngestOptions } from "../ingest/index.js";

export interface CommonOptions extends IngestOptions {
  policy?: Policy;
  signal?: AbortSignal;
  jdOnlyBioPass?: boolean;
}

export async function createWithBackend(
  backend: ReaderBackend, { policy, signal, pdfWorkerUrl, jdOnlyBioPass }: CommonOptions = {},
): Promise<LocalATS> {
  if (policy !== undefined && policy !== "strict" && policy !== "balanced") {
    throw new Error("Unknown LocalATS scoring policy");
  }
  try {
    signal?.throwIfAborted();
    await backend.load(signal);
    signal?.throwIfAborted();
  } catch (error) {
    await backend.dispose().catch(() => undefined);
    throw error;
  }
  let queue: Promise<void> = Promise.resolve();
  let disposal: Promise<void> | undefined;
  const performAudit = (input: AuditInput) => {
    if (disposal) return Promise.reject(new Error("LocalATS is disposed"));
    const effectiveInput = input.jdOnlyBioPass === undefined && jdOnlyBioPass !== undefined
      ? { ...input, jdOnlyBioPass } : input;
    const result = queue.then(() => audit(backend, effectiveInput, input.policy === undefined ? policy : input.policy, { pdfWorkerUrl }));
    queue = result.then(() => undefined, () => undefined);
    return result;
  };
  return {
    audit: performAudit,
    auditResume: performAudit,
    dispose() {
      disposal ??= queue.then(() => backend.dispose());
      return disposal;
    },
  };
}
