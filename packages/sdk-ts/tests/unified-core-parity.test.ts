import { describe, expect, it } from "vitest";
import {
  ByteLevelBpeTokenizer,
  createLocalATS,
  extractJobRequirements,
  LocalAtsLimitError,
  normalizeWithOffsets,
} from "../src/index.js";
import { flaggedCopyHasIndependentEvidence } from "../src/guardrails/copy-guard.js";
import { runReader } from "../src/runtime/onnx-reader.js";
import {
  auditPreview,
  matchTechSkills,
  parseTimeline,
  productionScopeRescue,
  resolveRequirements,
  skillGuard,
} from "../src/rules.js";
import { MockReader } from "./helpers/reader.js";

const tokenizerJson = { model: { type: "BPE", vocab: { "[CLS]": 1, "[SEP]": 2, "[UNK]": 3 } } };
const tokenizer = new ByteLevelBpeTokenizer(tokenizerJson);

describe("unified Rust/WASM deterministic core parity", () => {
  it("projects exact UTF-16 offsets across emoji surrogate pairs and ligatures", () => {
    const resume = "🚀 Built Python and Kubernetes services in production (Jan 2021 - Present).";
    const hits = matchTechSkills(resume);
    const py = hits.find((h) => h.id === "lang:python");
    const k8s = hits.find((h) => h.id === "devops:kubernetes");
    expect(py).toBeDefined();
    expect(k8s).toBeDefined();
    expect(resume.slice(py!.start, py!.end)).toBe("Python");
    expect(resume.slice(k8s!.start, k8s!.end)).toBe("Kubernetes");

    const tl = parseTimeline(resume, "2026-12-18");
    expect(tl.intervals.length).toBe(1);
    expect(resume.slice(tl.intervals[0].charStart, tl.intervals[0].charEnd)).toBe("Jan 2021 - Present");

    const norm = normalizeWithOffsets("🚀 ﬁle\r\n");
    expect(norm.text).toBe("🚀 file\n");
    expect(norm.offsets.length).toBe(norm.text.length);
  });

  it("enforces hardened Rust guardrail semantics in TS/WASM", () => {
    // OR-alternative with satisfied sibling branch passes even when other branch has version mismatch.
    expect(productionScopeRescue(
      "Production experience with Java 21 or Python.",
      "Experience:\n- Maintained Java 17 services in production.\n- Deployed Python services in production.",
    )).toBe(true);
    expect(productionScopeRescue(
      "Production experience with Java 21 or Go.",
      "Experience:\n- Maintained Java 17 services in production.\n- Deployed Python services in production.",
    )).toBe(false);

    // Third-party team ownership cannot rescue candidate production scope.
    expect(productionScopeRescue(
      "Production experience with Kubernetes.",
      "Experience:\n- Worked alongside the platform team that managed Kubernetes clusters in production.",
    )).toBe(false);

    // Explicit denial overrides affirmative mentions and produces explicit_denial evidence.
    const sg = skillGuard(
      "Experience with Rust",
      "Experience:\n- No production experience with Rust.",
    );
    expect(sg.denials.length).toBeGreaterThan(0);
    expect(sg.denials[0].source).toBe("explicit_denial");
  });

  it("preserves coverageComplete with bound PreparedJob and fails closed on untrusted arrays", async () => {
    const job = "Requirements:\n- Experience with Python\n- Experience with Redis";
    const resume = "Experience:\n- Built Python and Redis services in production (2020 - Present).";
    const reader = new MockReader(tokenizer);
    const extracted = await extractJobRequirements(job, reader, tokenizer);
    expect(extracted.preparedJob).toBeDefined();
    expect(extracted.preparedJob!.normalizedJdSha256).toHaveLength(64);

    const ats = await createLocalATS({ backend: reader, jdOnlyBioPass: true });
    try {
      const boundReport = await ats.audit({
        resume,
        jobDescription: job,
        evaluationDate: "2026-12-18",
        preparedJob: extracted.preparedJob,
      });
      expect(boundReport.documentDiagnostics.coverageComplete).toBe(true);
      expect(boundReport.documentDiagnostics.warnings).not.toContain("caller_supplied_requirements");

      // Plain copied Requirement[] array without bound PreparedJob triggers fail-closed caller_supplied_requirements.
      const plainArray = [...extracted];
      const untrustedReport = await ats.audit({
        resume,
        jobDescription: job,
        evaluationDate: "2026-12-18",
        preExtractedRequirements: plainArray,
      });
      expect(untrustedReport.documentDiagnostics.warnings).toContain("caller_supplied_requirements");
      expect(untrustedReport.documentDiagnostics.coverageComplete).toBe(false);
    } finally {
      extracted.preparedJob?.dispose();
      await ats.dispose();
    }
  });

  it("runs deterministic auditPreview via Rust core with UTF-16 spans and distinct preview schema", () => {
    const job = "Requirements:\n- Production experience with Python\n- Active TS/SCI clearance";
    const resume = "🚀 Experience:\n- Built and operated Python services in production (2021 - Present).";
    const preview = auditPreview({
      resume,
      jobDescription: job,
      evaluationDate: "2026-12-18",
    });
    expect(preview.schemaVersion).toBe("localats.preview.v1");
    expect(preview.model.backend).toBe("preview");
    expect(preview.findings.length).toBeGreaterThanOrEqual(2);
    const pyFinding = preview.findings.find((f) => f.text.includes("Python"));
    expect(pyFinding?.label).toBe("supported");
    for (const span of pyFinding?.evidenceSpans ?? []) {
      expect(resume.slice(span.charStart, span.charEnd)).toBe(span.quote);
    }
    const reqs = resolveRequirements(job);
    expect(reqs.length).toBeGreaterThanOrEqual(2);
  });

  it("throws real JS Error instances from WASM, catches in-place mutation, and fixes UTF-16 copy overlap", async () => {
    // WASM errors must be Error instances with non-empty .message
    let caught: unknown;
    try {
      parseTimeline("Built Python", "not-a-date");
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(Error);
    expect((caught as Error).message.length).toBeGreaterThan(0);

    // Mutating extracted array in place must not silently score original PreparedJob
    const job = "Requirements:\n- Experience with Python\n- Experience with Redis";
    const resume = "Experience:\n- Built Python and Redis services in production (2020 - Present).";
    const reader = new MockReader(tokenizer);
    const extracted = await extractJobRequirements(job, reader, tokenizer);
    extracted.pop();
    const ats = await createLocalATS({ backend: reader, jdOnlyBioPass: true });
    try {
      const report = await ats.audit({
        resume,
        jobDescription: job,
        evaluationDate: "2026-12-18",
        preExtractedRequirements: extracted,
      });
      expect(report.findings).toHaveLength(1);
      expect(report.documentDiagnostics.warnings).toContain("caller_supplied_requirements");
      expect(report.documentDiagnostics.coverageComplete).toBe(false);
    } finally {
      extracted.preparedJob?.dispose();
      await ats.dispose();
    }

    // Nested requirement mutation must be detected and downgrade coverageComplete to false.
    const nestedMut = await extractJobRequirements(job, reader, tokenizer);
    nestedMut[0] = { ...nestedMut[0]!, necessity: "preferred" };
    const nestedAts = await createLocalATS({ backend: reader, jdOnlyBioPass: true });
    try {
      const report = await nestedAts.audit({
        resume,
        jobDescription: job,
        evaluationDate: "2026-12-18",
        preExtractedRequirements: nestedMut,
      });
      expect(report.documentDiagnostics.warnings).toContain("caller_supplied_requirements");
      expect(report.documentDiagnostics.coverageComplete).toBe(false);
    } finally {
      nestedMut.preparedJob?.dispose();
      await nestedAts.dispose();
    }

    // In-place nested property mutation must also be detected without mutating PreparedJob.
    const inPlaceMut = await extractJobRequirements(job, reader, tokenizer);
    inPlaceMut[0]!.necessity = "preferred";
    const inPlaceAts = await createLocalATS({ backend: reader, jdOnlyBioPass: true });
    try {
      const report = await inPlaceAts.audit({
        resume,
        jobDescription: job,
        evaluationDate: "2026-12-18",
        preExtractedRequirements: inPlaceMut,
      });
      expect(report.documentDiagnostics.warnings).toContain("caller_supplied_requirements");
      expect(report.documentDiagnostics.coverageComplete).toBe(false);
      expect(inPlaceMut.preparedJob?.requirements[0]?.necessity).toBe("required");
    } finally {
      inPlaceMut.preparedJob?.dispose();
      await inPlaceAts.dispose();
    }

    // UTF-16 surrogate pair offsets in standalone flaggedCopyHasIndependentEvidence (with and without kind)
    const quote = "😀 one two three COPY";
    const copyStart = quote.indexOf("COPY");
    expect(flaggedCopyHasIndependentEvidence(
      [{ quote, charStart: 0, charEnd: quote.length }],
      [{ quote: "COPY", charStart: copyStart, charEnd: quote.length }],
    )).toBe(false);
    expect(flaggedCopyHasIndependentEvidence(
      [{ quote, charStart: 0, charEnd: quote.length }],
      [{ quote: "COPY", charStart: copyStart, charEnd: quote.length, kind: "verbatim" } as never],
    )).toBe(false);

    // >256 requirements in preview throws LocalAtsLimitError
    const hugeJd = "Requirements:\n" + Array.from({ length: 260 }, (_, i) => `- Build service module ${i} with Python`).join("\n");
    expect(() => auditPreview({ resume, jobDescription: hugeJd, evaluationDate: "2026-12-18" }))
      .toThrow(LocalAtsLimitError);

    // runReader rejects transposed support dims and missing mandatory null slot
    const fakeOrt = {
      Tensor: class {
        constructor(public type: string, public data: ArrayLike<number | bigint>, public dims: number[]) {}
      },
      InferenceSession: { create: async () => { throw new Error("unused"); } },
    };
    const transposedSession = {
      async run() {
        return {
          req_bio_logits: { data: new Float32Array(8 * 5), dims: [1, 8, 5] },
          support_logits: { data: new Float32Array(2 * 4), dims: [4, 2] },
          evidence_logits: { data: new Float32Array(2 * 8), dims: [2, 8] },
        };
      },
      async release() {},
    };
    await expect(runReader(fakeOrt as never, transposedSession as never, {
      inputIds: [1, 3, 3, 2, 3, 3, 3, 2],
      resumeStart: 4,
      membership: [[0, 1, 0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0, 0]],
    }, true, false)).rejects.toThrow("Unexpected ONNX output dimensions");

    const missingNullSession = {
      async run() {
        return {
          req_bio_logits: { data: new Float32Array(8 * 5), dims: [1, 8, 5] },
          support_logits: { data: new Float32Array(2 * 4), dims: [2, 4] },
          evidence_logits: { data: new Float32Array(2 * 8), dims: [2, 8] },
        };
      },
      async release() {},
    };
    // Overwriting preparedJob.requirements at runtime must fail (non-writable property).
    const frozenHandle = await extractJobRequirements(job, reader, tokenizer);
    try {
      expect(() => {
        (frozenHandle.preparedJob as unknown as { requirements: unknown }).requirements = [];
      }).toThrow(TypeError);
    } finally {
      frozenHandle.preparedJob?.dispose();
    }

    // URL-only loadPack must reject spoofed manifests claiming a reserved catalog model ID.
    const origFetch = globalThis.fetch;
    try {
      const spoofedBytes = new Uint8Array([1, 2, 3]);
      const spoofedDigest = Array.from(
        new Uint8Array(await crypto.subtle.digest("SHA-256", spoofedBytes)),
        (b) => b.toString(16).padStart(2, "0"),
      ).join("");
      const spoofedManifest = {
        schemaVersion: "localats.model.v1",
        id: "localats-v2-24m-tech-en",
        version: "2.0.0",
        filename: "localats-v2-24m-tech-en.onnx",
        bytes: spoofedBytes.byteLength,
        sha256: spoofedDigest,
        maxTokens: 4096,
        calibration: { temperature: 1, classBias: [0, 0, 0, 0] },
      };
      globalThis.fetch = (async () => new Response(JSON.stringify(spoofedManifest), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })) as typeof fetch;
      const { loadPack } = await import("../src/runtime/pack-store.js");
      await expect(loadPack({ baseUrl: "https://models.example.test/spoof/" }))
        .rejects.toThrow("does not match pinned catalog manifest");
    } finally {
      globalThis.fetch = origFetch;
    }

    await expect(runReader(fakeOrt as never, missingNullSession as never, {
      inputIds: [1, 3, 3, 2, 3, 3, 3, 2],
      resumeStart: 4,
      membership: [[0, 1, 0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0, 0]],
    }, true, true)).rejects.toThrow("ONNX model omitted required null evidence signal");
  });
});
