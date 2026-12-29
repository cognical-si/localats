import { executionProfileId, LOCALATS_V1_EXECUTION_PROFILE as qualified } from "../catalog/default-catalog.js";
import { extractJobRequirements } from "../inference/pipeline.js";
import { normalizeText } from "../ingest/normalize.js";
import type { AuditInput, LocalATS, ModelManifest, PreparedJob, SessionIdentity } from "../types.js";
import type { ReaderBackend } from "./backend.js";
import { createWithBackend } from "./client.js";
import { createBrowserBackend, prepareBrowserPack } from "./onnx-browser.js";
import { validateContextLimits } from "./onnx-reader.js";
import type { WorkerOptions } from "./onnx-worker.js";
import type { LoadedPack, Progress } from "./pack-store.js";

export function sameSessionIdentity(a: SessionIdentity, b: SessionIdentity): boolean {
  return a.modelId === b.modelId && a.modelVersion === b.modelVersion && a.modelSha256 === b.modelSha256
    && a.tokenizerSha256 === b.tokenizerSha256 && a.executionProfileId === b.executionProfileId && a.runtime === b.runtime;
}

function identityFor(pack: LoadedPack, options: WorkerOptions, runtime: string): SessionIdentity {
  const max = Math.min(pack.manifest.maxTokens, options.maxTokens ?? qualified.maxTokens, runtime === "wasm" ? 4096 : 7999);
  const window = options.windowMaxTokens ?? qualified.windowMaxTokens;
  const overlap = options.windowOverlapTokens ?? qualified.windowOverlapTokens;
  const policy = options.policy ?? qualified.policy;
  return { modelId: pack.manifest.id, modelVersion: pack.manifest.version, modelSha256: pack.manifest.sha256,
    tokenizerSha256: pack.tokenizerSha256, executionProfileId: executionProfileId(max, window, overlap, policy, pack.manifest.version), runtime };
}
async function digestBytes(bytes: ArrayBuffer | Uint8Array): Promise<string> {
  const view = bytes instanceof Uint8Array
    ? bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength)
    : bytes;
  const hash = await globalThis.crypto.subtle.digest("SHA-256", view as ArrayBuffer);
  return Array.from(new Uint8Array(hash), (b) => b.toString(16).padStart(2, "0")).join("");
}

async function runtimeBindingFingerprint(options: WorkerOptions): Promise<string> {
  const wasmBinarySha256 = options.wasmBinary ? await digestBytes(options.wasmBinary) : null;
  return JSON.stringify({
    runtime: options.runtime ?? "wasm",
    wasmSha256: options.wasmSha256 ?? null,
    wasmGzipUrl: options.wasmGzipUrl ?? null,
    wasmPaths: options.wasmPaths ?? null,
    wasmBinarySha256,
  });
}

async function inferenceFingerprint(manifest: ModelManifest, options: WorkerOptions, runtimeBinding: string): Promise<string> {
  const effectiveJdOnly = options.jdOnlyBioPass ?? (manifest.jdOnlyBio === true || manifest.jdOnlyBioPass === true);
  return JSON.stringify({
    jdOnlyBio: effectiveJdOnly,
    includeNullSlot: manifest.includeNullSlot === true,
    supportHeadType: manifest.supportHeadType ?? "flat",
    calibration: manifest.calibration,
    runtimeBinding,
  });
}

interface Resident {
  sdk: LocalATS;
  backend: WorkerBackend;
  identity: SessionIdentity;
  loadId: number;
  requestedRuntime: string;
  pdfWorkerUrl?: string;
  jdOnlyBioPass?: boolean;
  inferenceConfig: string;
  effectiveJdOnlyBio: boolean;
  jdCache?: { key: string; preparedJob: PreparedJob };
}
export interface WorkerLoadResult { identity: SessionIdentity; persisted: boolean }
interface WorkerBackend extends ReaderBackend {
  readonly persisted: boolean;
  getSessionIdentity(profileId: string): SessionIdentity;
}
type CreateBackend = (...parameters: Parameters<typeof createBrowserBackend>) => WorkerBackend;

/** The mailbox serializes complete audits and session switches in arrival order. */
export class WorkerSession {
  private queue = Promise.resolve();
  private resident?: Resident;
  private initializedRuntimeBinding?: string;
  private releaseFailed = false;

  constructor(private readonly prepare = prepareBrowserPack, private readonly create: CreateBackend = createBrowserBackend) {}

  private enqueue<T>(run: () => Promise<T>): Promise<T> {
    const result = this.queue.then(run);
    this.queue = result.then(() => undefined, () => undefined);
    return result;
  }

  load(loadId: number, options: WorkerOptions, signal: AbortSignal, progress?: Progress): Promise<WorkerLoadResult> {
    return this.enqueue(async () => {
      signal.throwIfAborted();
      if (this.releaseFailed) throw new Error("The previous model session could not be released");
      const requestedRuntime = options.runtime ?? "wasm";
      validateContextLimits(options.maxTokens ?? qualified.maxTokens, options.windowMaxTokens, options.windowOverlapTokens);
      if (options.policy !== undefined && !["strict", "balanced"].includes(options.policy)) throw new Error("Unknown LocalATS scoring policy");
      if (!["wasm", "webgpu", "auto"].includes(requestedRuntime)) throw new Error("Unknown browser model runtime");
      if (options.cacheOnly && requestedRuntime !== "wasm") throw new Error("cacheOnly requires the WASM runtime");
      const { pack, wasm } = await this.prepare(options.model, options, progress, signal);
      signal.throwIfAborted();
      const nextRuntimeBinding = await runtimeBindingFingerprint(options);
      signal.throwIfAborted();
      if (this.initializedRuntimeBinding !== undefined && this.initializedRuntimeBinding !== nextRuntimeBinding) {
        throw new Error("Cannot change WASM runtime configuration in an initialized worker; dispose and create a new worker");
      }
      const previous = this.resident;
      const nextInferenceConfig = await inferenceFingerprint(pack.manifest, options, nextRuntimeBinding);
      signal.throwIfAborted();
      if (previous?.requestedRuntime === requestedRuntime && previous.pdfWorkerUrl === options.pdfWorkerUrl
        && previous.jdOnlyBioPass === options.jdOnlyBioPass
        && previous.inferenceConfig === nextInferenceConfig
        && sameSessionIdentity(previous.identity, identityFor(pack, options, previous.identity.runtime))) {
        previous.loadId = loadId;
        return { identity: previous.identity, persisted: pack.persisted };
      }

      await this.releaseResident();
      signal.throwIfAborted();
      const backend = this.create(options.model, options, progress, pack, wasm);
      const sdk = await createWithBackend(backend, {
        policy: options.policy, pdfWorkerUrl: options.pdfWorkerUrl, signal,
        ...(options.jdOnlyBioPass !== undefined ? { jdOnlyBioPass: options.jdOnlyBioPass } : {}),
      });
      try {
        signal.throwIfAborted();
        const runtime = backend.getInfo().runtime;
        if (runtime !== "wasm" && (runtime !== "webgpu" || requestedRuntime === "wasm")) {
          throw new Error("Unexpected browser model runtime");
        }
        const expected = identityFor(pack, options, runtime);
        const actualProfileId = executionProfileId(backend.maxTokens, backend.windowMaxTokens ?? qualified.windowMaxTokens,
          backend.windowOverlapTokens ?? qualified.windowOverlapTokens, options.policy ?? qualified.policy, pack.manifest.version);
        const identity = backend.getSessionIdentity(actualProfileId);
        if (!sameSessionIdentity(expected, identity)) throw new Error("Browser model session identity mismatch");
        const effectiveJdOnlyBio = options.jdOnlyBioPass ?? (pack.manifest.jdOnlyBio === true || pack.manifest.jdOnlyBioPass === true);
        this.initializedRuntimeBinding = nextRuntimeBinding;
        this.resident = {
          sdk, backend, identity, loadId, requestedRuntime, pdfWorkerUrl: options.pdfWorkerUrl,
          jdOnlyBioPass: options.jdOnlyBioPass, inferenceConfig: nextInferenceConfig, effectiveJdOnlyBio,
        };
        return { identity, persisted: backend.persisted };
      } catch (error) {
        await this.release(sdk);
        throw error;
      }
    });
  }

  audit(loadId: number, input: AuditInput, identity?: SessionIdentity) {
    return this.enqueue(async () => {
      input.signal?.throwIfAborted();
      const resident = this.resident;
      if (!resident || resident.loadId !== loadId || identity && !sameSessionIdentity(resident.identity, identity)) {
        throw new Error("Requested model session is unavailable");
      }
      let effectiveInput = input;
      if (resident.effectiveJdOnlyBio && input.jdOnlyBioPass !== false && input.preparedJob === undefined
        && input.preExtractedRequirements === undefined && input.requirements === undefined
        && typeof resident.backend.tokenizer !== "undefined") {
        const normalizedJob = normalizeText(input.jobDescription);
        if (resident.jdCache?.key !== normalizedJob) {
          const extracted = await extractJobRequirements(normalizedJob, resident.backend, resident.backend.tokenizer, {
            signal: input.signal,
          });
          if (extracted.preparedJob) {
            resident.jdCache?.preparedJob.dispose();
            resident.jdCache = { key: normalizedJob, preparedJob: extracted.preparedJob };
          }
        }
        if (resident.jdCache?.key === normalizedJob) {
          effectiveInput = { ...input, preparedJob: resident.jdCache.preparedJob };
        }
      }
      return resident.sdk.audit(effectiveInput);
    });
  }

  private async release(sdk?: LocalATS) {
    try {
      await sdk?.dispose();
    } catch (error) {
      this.releaseFailed = true;
      throw error;
    }
  }

  private releaseResident() {
    this.resident?.jdCache?.preparedJob.dispose();
    const sdk = this.resident?.sdk;
    this.resident = undefined;
    return this.release(sdk);
  }

  dispose() { return this.enqueue(() => this.releaseResident()); }
}
