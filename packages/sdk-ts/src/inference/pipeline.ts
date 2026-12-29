import { wasm, type WasmPreparedJob } from "../core/bindings.js";
import type {
  AuditInput, AuditReportV1, ExtractedJobRequirements, JobExtractionDiagnostics, Policy,
  PreparedJob, PreviewReport, Requirement,
} from "../types.js";
import type { ReaderBackend, ReaderInput, ReaderOutput } from "../runtime/backend.js";
import { ingest } from "../ingest/index.js";
import type { IngestOptions } from "../ingest/index.js";
import { WASM_TOKENIZER, type BpeToken, type ByteLevelBpeTokenizer } from "../tokenizer/bpe-tokenizer.js";

export interface JobBatch { tokens: BpeToken[] }
export interface ExtractJobRequirementsOptions {
  signal?: AbortSignal;
}

const WASM_PREPARED_JOB = Symbol("localats.wasmPreparedJob");
const PREPARED_JOB_SNAPSHOT = Symbol("localats.preparedJobSnapshot");

const preparedJobRegistry = typeof FinalizationRegistry !== "undefined"
  ? new FinalizationRegistry<WasmPreparedJob>((handle) => {
    try { handle.free(); } catch { /* already freed */ }
  })
  : undefined;

const LIMIT_EXCEEDED_PREFIX = "[LOCALATS_LIMIT_EXCEEDED] ";

export class LocalAtsLimitError extends Error {
  readonly code = "FILE_LIMIT_EXCEEDED" as const;
  constructor(message: string) {
    super(message);
    this.name = "LocalAtsLimitError";
  }
}

function rethrowCoreError(error: unknown): never {
  if (error instanceof Error && error.message.startsWith(LIMIT_EXCEEDED_PREFIX)) {
    throw new LocalAtsLimitError(error.message.slice(LIMIT_EXCEEDED_PREFIX.length));
  }
  throw error;
}

function requirementsMatch(a: readonly Requirement[], b: readonly Requirement[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    const y = b[i];
    if (!x || !y || x.reqId !== y.reqId || x.quote !== y.quote ||
        x.charStart !== y.charStart || x.charEnd !== y.charEnd || x.necessity !== y.necessity ||
        x.subSkills.length !== y.subSkills.length) {
      return false;
    }
    for (let j = 0; j < x.subSkills.length; j++) {
      if (x.subSkills[j]?.id !== y.subSkills[j]?.id || x.subSkills[j]?.label !== y.subSkills[j]?.label) {
        return false;
      }
    }
  }
  return true;
}

function cloneRequirements(reqs: readonly Requirement[]): Requirement[] {
  return reqs.map((req) => ({
    ...req,
    subSkills: req.subSkills.map((skill) => ({ ...skill })),
  }));
}

function freezeRequirements(reqs: Requirement[]): Requirement[] {
  for (const req of reqs) {
    for (const skill of req.subSkills) {
      Object.freeze(skill);
    }
    Object.freeze(req.subSkills);
    Object.freeze(req);
  }
  return Object.freeze(reqs) as Requirement[];
}

class WasmPreparedJobHandle implements PreparedJob {
  #inner: WasmPreparedJob | undefined;
  readonly #requirementsSnapshot: readonly Requirement[];
  readonly normalizedJdSha256!: string;
  readonly modelId!: string;
  readonly modelSha256!: string;
  readonly tokenizerSha256!: string;
  readonly extractionMaxTokens!: number;
  readonly requirements!: Requirement[];
  readonly diagnostics!: JobExtractionDiagnostics;

  constructor(handle: WasmPreparedJob) {
    this.#inner = handle;
    preparedJobRegistry?.register(this, handle, this);
    const frozenReqs = freezeRequirements(JSON.parse(handle.requirements_json()) as Requirement[]);
    this.#requirementsSnapshot = frozenReqs;
    const parsedDiag = JSON.parse(handle.diagnostics_json()) as JobExtractionDiagnostics;
    Object.freeze(parsedDiag.warnings);
    Object.freeze(parsedDiag);
    Object.defineProperties(this, {
      normalizedJdSha256: { value: handle.normalized_jd_sha256(), enumerable: true, writable: false, configurable: false },
      modelId: { value: handle.model_id(), enumerable: true, writable: false, configurable: false },
      modelSha256: { value: handle.model_sha256(), enumerable: true, writable: false, configurable: false },
      tokenizerSha256: { value: handle.tokenizer_sha256(), enumerable: true, writable: false, configurable: false },
      extractionMaxTokens: { value: handle.extraction_max_tokens(), enumerable: true, writable: false, configurable: false },
      requirements: { value: frozenReqs, enumerable: true, writable: false, configurable: false },
      diagnostics: { value: parsedDiag, enumerable: true, writable: false, configurable: false },
    });
  }

  /** @internal */
  [WASM_PREPARED_JOB](): WasmPreparedJob {
    if (!this.#inner) throw new Error("PreparedJob has been disposed");
    return this.#inner;
  }

  /** @internal */
  [PREPARED_JOB_SNAPSHOT](): readonly Requirement[] {
    return this.#requirementsSnapshot;
  }

  dispose(): void {
    const handle = this.#inner;
    if (!handle) return;
    this.#inner = undefined;
    preparedJobRegistry?.unregister(this);
    handle.free();
  }
}

function getWasmPreparedJob(job: PreparedJob | undefined): WasmPreparedJob | undefined {
  if (!job) return undefined;
  if (!(job instanceof WasmPreparedJobHandle)) {
    throw new Error("preparedJob must be created by extractJobRequirements");
  }
  return job[WASM_PREPARED_JOB]();
}

export function planJobBatches(job: string, tokens: BpeToken[], limitInput: number): JobBatch[] {
  return JSON.parse(wasm.plan_job_batches_json(job, JSON.stringify(tokens), Math.max(1, limitInput))) as JobBatch[];
}

interface ReaderRequestStep {
  kind: "reader_request";
  requestId: number;
  resumeStart: number;
  seqLen: number;
  membershipRows: number;
}

interface PackedReaderOutput {
  bioFlat: Float64Array;
  seqLen: number;
  supportFlat: Float64Array;
  nReqs: number;
  evidenceFlat: Float64Array;
  evidenceCols: number;
  nullProb?: Float64Array;
  nullLogit?: Float64Array;
}

function packReaderOutput(request: ReaderInput, output: ReaderOutput): PackedReaderOutput {
  const n = request.inputIds.length;
  const r = request.membership.length;
  const nullProbRaw = output.nullEvidenceProbability ?? output.nullEvidenceProb ?? output.null_evidence_prob;
  const nullLogitRaw = output.evidenceNullLogits ?? output.nullEvidenceLogits ?? output.evidence_null_logits;

  if (!Array.isArray(output.bio) || output.bio.length !== n) {
    throw new Error("Reader returned invalid BIO, support, or evidence logits");
  }
  const bioFlat = new Float64Array(n * 5);
  for (let i = 0; i < n; i++) {
    const row = output.bio[i];
    if (!Array.isArray(row) || row.length !== 5) {
      throw new Error("Reader returned invalid BIO, support, or evidence logits");
    }
    for (let j = 0; j < 5; j++) {
      const value = row[j];
      if (!Number.isFinite(value)) throw new Error("Reader returned invalid BIO, support, or evidence logits");
      bioFlat[i * 5 + j] = value;
    }
  }

  if (!Array.isArray(output.support) || !Array.isArray(output.evidence)) {
    throw new Error("Reader returned invalid BIO, support, or evidence logits");
  }
  const validRows = (count: number) => (r === 0 ? count === 0 || count === 1 : count === r);
  if (!validRows(output.support.length) || !validRows(output.evidence.length) ||
      output.support.length !== output.evidence.length) {
    throw new Error("Reader returned invalid BIO, support, or evidence logits");
  }
  const nReqs = output.support.length;
  const supportFlat = new Float64Array(nReqs * 4);
  for (let i = 0; i < nReqs; i++) {
    const row = output.support[i];
    if (!Array.isArray(row) || row.length !== 4) {
      throw new Error("Reader returned invalid BIO, support, or evidence logits");
    }
    for (let j = 0; j < 4; j++) {
      const value = row[j];
      if (!Number.isFinite(value)) throw new Error("Reader returned invalid BIO, support, or evidence logits");
      supportFlat[i * 4 + j] = value;
    }
  }

  const evidenceCols = nReqs === 0 ? 0 : output.evidence[0].length;
  if (nReqs > 0 && evidenceCols !== n && evidenceCols !== n + 1) {
    throw new Error("Reader returned invalid BIO, support, or evidence logits");
  }
  const evidenceFlat = new Float64Array(nReqs * evidenceCols);
  for (let i = 0; i < nReqs; i++) {
    const row = output.evidence[i];
    if (!Array.isArray(row) || row.length !== evidenceCols) {
      throw new Error("Reader returned invalid BIO, support, or evidence logits");
    }
    for (let j = 0; j < evidenceCols; j++) {
      const value = row[j];
      if (!Number.isFinite(value)) throw new Error("Reader returned invalid BIO, support, or evidence logits");
      evidenceFlat[i * evidenceCols + j] = value;
    }
  }

  let nullProb: Float64Array | undefined;
  if (nullProbRaw !== undefined) {
    if (!Array.isArray(nullProbRaw) || nullProbRaw.length !== r) {
      throw new Error("Reader returned invalid BIO, support, or evidence logits");
    }
    nullProb = new Float64Array(r);
    for (let i = 0; i < r; i++) {
      const value = nullProbRaw[i];
      if (!Number.isFinite(value) || value < 0 || value > 1) {
        throw new Error("Reader returned invalid BIO, support, or evidence logits");
      }
      nullProb[i] = value;
    }
  }

  let nullLogit: Float64Array | undefined;
  if (nullLogitRaw !== undefined) {
    if (!Array.isArray(nullLogitRaw) || nullLogitRaw.length !== r) {
      throw new Error("Reader returned invalid BIO, support, or evidence logits");
    }
    nullLogit = new Float64Array(r);
    for (let i = 0; i < r; i++) {
      const value = nullLogitRaw[i];
      if (!Number.isFinite(value)) throw new Error("Reader returned invalid BIO, support, or evidence logits");
      nullLogit[i] = value;
    }
  }

  return { bioFlat, seqLen: n, supportFlat, nReqs, evidenceFlat, evidenceCols, nullProb, nullLogit };
}

function buildReaderInput(
  step: ReaderRequestStep,
  inputIds: Uint32Array,
  membershipFlat: Float32Array,
): ReaderInput {
  const ids = Array.from(inputIds);
  const membership: number[][] = [];
  for (let row = 0; row < step.membershipRows; row++) {
    const start = row * step.seqLen;
    membership.push(Array.from(membershipFlat.subarray(start, start + step.seqLen)));
  }
  return { inputIds: ids, resumeStart: step.resumeStart, membership };
}

function resolveJdOnlyBioPass(option: boolean | undefined, backend: ReaderBackend): boolean {
  if (option !== undefined) return option;
  return backend.jdOnlyBio === true || backend.jdOnlyBioPass === true || backend.supportsJdOnlyBio === true;
}

/** Runs the JD-only BIO extraction pass and returns resolved requirements plus JD diagnostics. */
export async function extractJobRequirements(
  jobInput: string, backend: ReaderBackend, tokenizer: ByteLevelBpeTokenizer = backend.tokenizer,
  options: ExtractJobRequirementsOptions = {},
): Promise<ExtractedJobRequirements> {
  const { signal } = options;
  signal?.throwIfAborted();
  let session: InstanceType<typeof wasm.WasmExtractJobSession>;
  try {
    session = new wasm.WasmExtractJobSession(
      tokenizer[WASM_TOKENIZER](),
      backend.maxTokens,
      JSON.stringify(backend.getInfo()),
      jobInput,
    );
  } catch (error) {
    rethrowCoreError(error);
  }
  const onAbort = () => session.cancel();
  signal?.addEventListener("abort", onAbort, { once: true });
  try {
    for (;;) {
      signal?.throwIfAborted();
      let step: ReaderRequestStep | { kind: "complete" };
      try {
        step = JSON.parse(session.next_step_json()) as ReaderRequestStep | { kind: "complete" };
      } catch (error) {
        rethrowCoreError(error);
      }
      if (step.kind === "complete") {
        const prepared = new WasmPreparedJobHandle(session.take_prepared_job());
        const result = cloneRequirements(prepared.requirements) as ExtractedJobRequirements;
        Object.defineProperties(result, {
          requirements: { value: result, enumerable: false },
          diagnostics: { value: prepared.diagnostics, enumerable: false },
          preparedJob: { value: prepared, enumerable: false },
        });
        return result;
      }
      const request = buildReaderInput(step, session.take_input_ids(), session.take_membership_f32());
      signal?.throwIfAborted();
      const output = await backend.score(request, signal);
      signal?.throwIfAborted();
      const packed = packReaderOutput(request, output);
      try {
        session.submit(
          step.requestId,
          packed.bioFlat,
          packed.seqLen,
          packed.supportFlat,
          packed.nReqs,
          packed.evidenceFlat,
          packed.evidenceCols,
          packed.nullProb,
          packed.nullLogit,
        );
      } catch (error) {
        rethrowCoreError(error);
      }
    }
  } finally {
    signal?.removeEventListener("abort", onAbort);
    session.free();
  }
}

export async function audit(
  backend: ReaderBackend,
  input: AuditInput,
  policy?: Policy,
  options?: IngestOptions,
): Promise<AuditReportV1> {
  const effectivePolicy = policy ?? input.policy ?? "strict";
  if (effectivePolicy !== "strict" && effectivePolicy !== "balanced") {
    throw new Error("Unknown LocalATS scoring policy");
  }
  const reqInputsCount = Number(input.preparedJob !== undefined) +
    Number(input.preExtractedRequirements !== undefined) +
    Number(input.requirements !== undefined);
  if (reqInputsCount > 1) {
    throw new Error("Provide only one requirements input");
  }
  const { evaluationDate, signal } = input;
  signal?.throwIfAborted();
  const document = await ingest(input.resume, options, signal);
  signal?.throwIfAborted();

  if (!document.text.trim() && document.warnings.length > 0) {
    throw new Error(document.warnings[0]);
  }

  const provided = input.preExtractedRequirements ?? input.requirements;
  const embeddedCandidate = provided && "preparedJob" in provided
    ? (provided as ExtractedJobRequirements).preparedJob
    : undefined;
  const embeddedSnapshot = embeddedCandidate instanceof WasmPreparedJobHandle
    ? embeddedCandidate[PREPARED_JOB_SNAPSHOT]()
    : embeddedCandidate?.requirements;
  const embeddedPrepared = embeddedCandidate && embeddedSnapshot && provided &&
      requirementsMatch(provided, embeddedSnapshot)
    ? embeddedCandidate
    : undefined;
  const boundPrepared = input.preparedJob ?? embeddedPrepared;
  const wasmPrepared = boundPrepared ? getWasmPreparedJob(boundPrepared) : undefined;
  const preExtractedJson = !wasmPrepared && provided !== undefined ? JSON.stringify(provided) : undefined;

  const jdOnlyBio = wasmPrepared === undefined && preExtractedJson === undefined &&
    resolveJdOnlyBioPass(input.jdOnlyBioPass, backend);

  const config = {
    modelInfo: backend.getInfo(),
    maxTokens: backend.maxTokens,
    ...(backend.windowMaxTokens !== undefined ? { windowMaxTokens: backend.windowMaxTokens } : {}),
    ...(backend.windowOverlapTokens !== undefined ? { windowOverlapTokens: backend.windowOverlapTokens } : {}),
    jdOnlyBio,
    independentBio: backend.independentBio === true,
    calibration: backend.calibration,
    policy: effectivePolicy,
    documentMetadata: {
      ...(document.pdfLayout ? { pdfLayout: document.pdfLayout } : {}),
      ...(document.hiddenTextDetected ? { hiddenTextDetected: true } : {}),
      warnings: [...document.warnings],
    },
    ...(document.uncertainLayout !== undefined ? { uncertainLayoutOverride: document.uncertainLayout } : {}),
  };

  let session: InstanceType<typeof wasm.WasmAuditSession>;
  try {
    session = wasmPrepared
      ? wasm.WasmAuditSession.start_with_prepared_job(
        backend.tokenizer[WASM_TOKENIZER](),
        JSON.stringify(config),
        document.text,
        input.jobDescription,
        evaluationDate,
        wasmPrepared,
      )
      : new wasm.WasmAuditSession(
        backend.tokenizer[WASM_TOKENIZER](),
        JSON.stringify(config),
        document.text,
        input.jobDescription,
        evaluationDate,
        preExtractedJson,
      );
  } catch (error) {
    rethrowCoreError(error);
  }

  const onAbort = () => session.cancel();
  signal?.addEventListener("abort", onAbort, { once: true });
  try {
    for (;;) {
      signal?.throwIfAborted();
      let step: ReaderRequestStep | { kind: "complete"; report: AuditReportV1 };
      try {
        step = JSON.parse(session.next_step_json()) as
          | ReaderRequestStep
          | { kind: "complete"; report: AuditReportV1 };
      } catch (error) {
        rethrowCoreError(error);
      }
      if (step.kind === "complete") return step.report;
      const request = buildReaderInput(step, session.take_input_ids(), session.take_membership_f32());
      signal?.throwIfAborted();
      const output = await backend.score(request, signal);
      signal?.throwIfAborted();
      const packed = packReaderOutput(request, output);
      try {
        session.submit(
          step.requestId,
          packed.bioFlat,
          packed.seqLen,
          packed.supportFlat,
          packed.nReqs,
          packed.evidenceFlat,
          packed.evidenceCols,
          packed.nullProb,
          packed.nullLogit,
        );
      } catch (error) {
        rethrowCoreError(error);
      }
    }
  } finally {
    signal?.removeEventListener("abort", onAbort);
    session.free();
  }
}

export interface PreviewAuditInput {
  resume: string | {
    text: string;
    pdfLayout?: AuditReportV1["documentDiagnostics"]["pdfLayout"];
    hiddenTextDetected?: boolean;
    uncertainLayout?: boolean;
    warnings?: string[];
  };
  jobDescription: string;
  evaluationDate: string;
  signal?: AbortSignal;
}

/** Deterministic rule-based preview audit powered by the canonical Rust core (no neural model). */
export function auditPreview(input: PreviewAuditInput): PreviewReport {
  input.signal?.throwIfAborted();
  const resumeText = typeof input.resume === "string" ? input.resume : input.resume.text;
  const meta = typeof input.resume === "string"
    ? undefined
    : JSON.stringify({
      ...(input.resume.pdfLayout ? { pdfLayout: input.resume.pdfLayout } : {}),
      ...(input.resume.hiddenTextDetected ? { hiddenTextDetected: true } : {}),
      warnings: input.resume.warnings ?? [],
    });
  const uncertain = typeof input.resume === "string" ? undefined : input.resume.uncertainLayout;
  try {
    return JSON.parse(
      wasm.audit_preview_json(resumeText, input.jobDescription, input.evaluationDate, meta, uncertain),
    ) as PreviewReport;
  } catch (error) {
    rethrowCoreError(error);
  }
}

/** Auditing alias matching the Python audit_resume entry point. */
export const auditResume = audit;
