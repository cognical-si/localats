import { describe, expect, it } from "vitest";
import { ByteLevelBpeTokenizer, createLocalATS, extractJobRequirements, planJobBatches } from "../src/index.js";
import type { ReaderInput } from "../src/index.js";
import { projectEvidenceDetails } from "../src/inference/evidence.js";
import { runReader } from "../src/runtime/onnx-reader.js";
import type { Ort, OrtSession } from "../src/runtime/onnx-reader.js";
import { MockReader } from "./helpers/reader.js";

const tokenizerJson = { model: { type: "BPE", vocab: { "[CLS]": 1, "[SEP]": 2, "[UNK]": 3 } } };
const tokenizer = new ByteLevelBpeTokenizer(tokenizerJson);
const job = "Requirements:\n- Experience with Python\n- Experience with Redis";
const resumeA = "Built Python and Redis services.";
const resumeB = "Managed spreadsheets and reporting.";
const evaluationDate = "2026-12-18";

function resumeMask(request: ReaderInput): number[] {
  return request.inputIds.map((_, index) =>
    Number(index >= request.resumeStart && index < request.inputIds.length - 1));
}

function requirementBasis(report: Awaited<ReturnType<Awaited<ReturnType<typeof createLocalATS>>["audit"]>>) {
  return report.findings.map(({ text, necessity, subSkills }) => ({
    text, necessity,
    subSkills: subSkills.map(({ id, label }) => ({ id, label })),
  }));
}

class NullEvidenceReader extends MockReader {
  constructor(
    tokenizer: InstanceType<typeof ByteLevelBpeTokenizer>,
    private readonly mode: "v1" | "dominant" | "moderate" | "aux-probability" | "aux-logit",
  ) {
    super(tokenizer);
  }

  override async score(request: ReaderInput) {
    this.calls.push(request);
    const size = request.inputIds.length;
    const count = request.membership.length;
    return {
      bio: request.inputIds.map(() => [1, 0, 0, 0, 0]),
      support: request.membership.map(() => [8, 0, 0, 0]),
      evidence: request.membership.map(() => {
        if (this.mode === "dominant") return [...Array<number>(size).fill(0), 100];
        if (this.mode === "moderate") return [...Array<number>(size).fill(0), -1];
        return Array<number>(size).fill(0);
      }),
      ...(this.mode === "aux-probability" ? { nullEvidenceProbability: request.membership.map(() => 0.99) }
        : this.mode === "aux-logit" ? { evidenceNullLogits: request.membership.map(() => 100) } : {}),
    };
  }
}

class MultiWindowNullReader extends MockReader {
  override async score(request: ReaderInput) {
    this.calls.push(request);
    const size = request.inputIds.length;
    const call = this.calls.length;
    return {
      bio: request.inputIds.map(() => [1, 0, 0, 0, 0]),
      support: request.membership.map(() => [8, 0, 0, 0]),
      evidence: request.membership.map(() => {
        if (call === 1) return Array<number>(size).fill(0);
        if (call === 2) return [...Array<number>(size).fill(0), 100];
        return [...Array<number>(size).fill(0), -100];
      }),
    };
  }
}

describe("v2 phase 3 pipeline", () => {
  it("preserves the exact v1 call sequence and report when jdOnlyBioPass is false", async () => {
    const implicit = new MockReader(tokenizer);
    const explicit = new MockReader(tokenizer);
    const defaultAts = await createLocalATS({ backend: implicit });
    const explicitAts = await createLocalATS({ backend: explicit, jdOnlyBioPass: false });
    try {
      const defaultReport = await defaultAts.audit({ resume: resumeA, jobDescription: job, evaluationDate });
      const explicitReport = await explicitAts.audit({ resume: resumeA, jobDescription: job, evaluationDate });
      expect(explicitReport).toEqual(defaultReport);
      expect(explicit.calls).toEqual(implicit.calls);
      expect(implicit.calls).toHaveLength(2);
      const fullLength = tokenizer.encodeWithOffsets(job).length + tokenizer.encodeWithOffsets(resumeA).length + 3;
      expect(implicit.calls.map((call) => call.inputIds.length)).toEqual([fullLength, fullLength]);
      expect(implicit.calls[1].membership.length).toBeGreaterThan(0);
    } finally {
      await defaultAts.dispose();
      await explicitAts.dispose();
    }
  });

  it("runs one short JD-only pass plus one full scoring pass and keeps requirements candidate-independent", async () => {
    const jdTokens = tokenizer.encodeWithOffsets(job).length;
    const reportFor = async (resume: string) => {
      const reader = new MockReader(tokenizer);
      const ats = await createLocalATS({ backend: reader, jdOnlyBioPass: true });
      try {
        const report = await ats.audit({ resume, jobDescription: job, evaluationDate });
        return { report, calls: reader.calls };
      } finally {
        await ats.dispose();
      }
    };
    const first = await reportFor(resumeA);
    const second = await reportFor(resumeB);
    for (const { calls } of [first, second]) {
      expect(calls).toHaveLength(2);
      expect(calls[0].inputIds).toHaveLength(jdTokens + 2);
      expect(calls[0].membership).toEqual([]);
      expect(calls[0].resumeStart).toBe(jdTokens + 2);
      expect(resumeMask(calls[0])).toEqual(Array<number>(jdTokens + 2).fill(0));
      expect(calls[1].membership.length).toBeGreaterThan(0);
      expect(calls[1].inputIds.length).toBeGreaterThan(jdTokens + 2);
    }
    expect(first.calls.filter((call) => call.membership.length > 0)).toHaveLength(1);
    expect(requirementBasis(first.report)).toEqual(requirementBasis(second.report));
    expect(requirementBasis(first.report)).toHaveLength(2);
  });

  it("extracts JD requirements once and reuses them across two candidates", async () => {
    const reader = new MockReader(tokenizer);
    const extracted = await extractJobRequirements(job, reader, tokenizer);
    expect(Array.isArray(extracted)).toBe(true);
    expect(extracted.requirements).toBe(extracted);
    expect(extracted).toHaveLength(2);
    expect(extracted.diagnostics.jdTokens).toBe(tokenizer.encodeWithOffsets(job).length);
    expect(extracted.diagnostics.resolvedRequirements).toBe(2);
    expect(reader.calls).toHaveLength(1);
    expect(reader.calls[0].membership).toEqual([]);
    expect(reader.calls[0].inputIds).toHaveLength(tokenizer.encodeWithOffsets(job).length + 2);

    const ats = await createLocalATS({ backend: reader, jdOnlyBioPass: true });
    try {
      const reportA = await ats.audit({
        resume: resumeA, jobDescription: job, evaluationDate, preExtractedRequirements: extracted,
      });
      const reportB = await ats.audit({
        resume: resumeB, jobDescription: job, evaluationDate, requirements: extracted.requirements,
      });
      expect(reader.calls).toHaveLength(3);
      expect(reader.calls[0].membership).toEqual([]);
      expect(reader.calls.slice(1).every((call) => call.membership.length > 0)).toBe(true);
      expect(requirementBasis(reportA)).toEqual(requirementBasis(reportB));
      expect(requirementBasis(reportA)).toHaveLength(2);
    } finally {
      await ats.dispose();
    }
  });

  it("supports backend capability opt-in without an explicit execution option", async () => {
    class CapableReader extends MockReader {
      readonly jdOnlyBio = true;
    }
    const reader = new CapableReader(tokenizer);
    const ats = await createLocalATS({ backend: reader });
    try {
      await ats.audit({ resume: resumeA, jobDescription: job, evaluationDate });
      expect(reader.calls).toHaveLength(2);
      expect(reader.calls[0].inputIds).toHaveLength(tokenizer.encodeWithOffsets(job).length + 2);
      expect(reader.calls[0].membership).toEqual([]);
      expect(reader.calls[1].membership.length).toBeGreaterThan(0);
    } finally {
      await ats.dispose();
    }
  });

  it("honors explicit jdOnlyBioPass false even when the backend advertises capability", async () => {
    class CapableReader extends MockReader {
      readonly jdOnlyBio = true;
    }
    const fullLength = tokenizer.encodeWithOffsets(job).length + tokenizer.encodeWithOffsets(resumeA).length + 3;
    for (const [loadOption, auditOption] of [
      [false, undefined],
      [undefined, false],
      [true, false],
    ] as const) {
      const reader = new CapableReader(tokenizer);
      const ats = await createLocalATS({
        backend: reader,
        ...(loadOption !== undefined ? { jdOnlyBioPass: loadOption } : {}),
      });
      try {
        await ats.audit({
          resume: resumeA, jobDescription: job, evaluationDate,
          ...(auditOption !== undefined ? { jdOnlyBioPass: auditOption } : {}),
        });
        expect(reader.calls).toHaveLength(2);
        expect(reader.calls.map((call) => call.inputIds.length)).toEqual([fullLength, fullLength]);
        expect(reader.calls[0].membership.length).toBeGreaterThan(0);
        expect(reader.calls[1].membership.length).toBeGreaterThan(0);
      } finally {
        await ats.dispose();
      }
    }
  });

  it("extracts per-batch BIO and scores each batch under jdOnlyBioPass for long JDs", async () => {
    const longJob = "Requirements:\n" + Array.from({ length: 10 },
      (_, index) => `- Experience with Python service ${index}`).join("\n");
    const allJobTokens = tokenizer.encodeWithOffsets(longJob);
    const jobLimit = Math.floor((256 * 35) / 100);
    const batches = planJobBatches(longJob, allJobTokens, jobLimit);
    expect(batches.length).toBeGreaterThan(1);
    const batchLengths = batches.map((batch) => batch.tokens.length);

    const extractionReader = new MockReader(tokenizer);
    const extracted = await extractJobRequirements(longJob, extractionReader, tokenizer);
    expect(extractionReader.calls).toHaveLength(batches.length);
    expect(extractionReader.calls.map((call) => call.inputIds.length).sort((a, b) => a - b))
      .toEqual(batchLengths.map((length) => length + 2).sort((a, b) => a - b));
    expect(extractionReader.calls.every((call) => call.membership.length === 0)).toBe(true);
    expect(extractionReader.calls.every((call) => resumeMask(call).every((value) => value === 0))).toBe(true);
    expect(extracted.diagnostics.jdTrimmedFromTokens).toBe(allJobTokens.length);
    expect(extracted.diagnostics.jdTokens).toBe(Math.max(...batchLengths));
    expect(extracted.diagnostics.warnings).toContain("jd_trimmed");

    const auditReader = new MockReader(tokenizer);
    const ats = await createLocalATS({ backend: auditReader, jdOnlyBioPass: true });
    try {
      const report = await ats.audit({ resume: resumeA, jobDescription: longJob, evaluationDate });
      expect(report.documentDiagnostics.jdTrimmedFromTokens).toBe(allJobTokens.length);
      expect(report.documentDiagnostics.warnings).toContain("jd_trimmed");
      expect(report.documentDiagnostics.scoredRequirements).toBeGreaterThan(0);
      const shortCalls = auditReader.calls.slice(0, batches.length);
      expect(shortCalls.every((call) => call.membership.length === 0)).toBe(true);
      expect(shortCalls.map((call) => call.inputIds.length).sort((a, b) => a - b))
        .toEqual(batchLengths.map((length) => length + 2).sort((a, b) => a - b));
      const scoringCalls = auditReader.calls.slice(batches.length);
      expect(scoringCalls.length).toBeGreaterThan(0);
      expect(scoringCalls.every((call) => call.membership.length > 0)).toBe(true);
      expect(report.findings.some(({ text }) => text.includes("Python service"))).toBe(true);
    } finally {
      await ats.dispose();
    }
  });

  it("handles R x (N + 1) null slots and auxiliary null heads without renormalizing evidence", async () => {
    const auditWith = async (mode: "v1" | "dominant" | "moderate" | "aux-probability" | "aux-logit") => {
      const reader = new NullEvidenceReader(tokenizer, mode);
      const ats = await createLocalATS({ backend: reader });
      try {
        return await ats.audit({
          resume: "Built Python services.", jobDescription: "Requirements:\n- Experience with Python", evaluationDate,
        });
      } finally {
        await ats.dispose();
      }
    };
    const v1 = await auditWith("v1");
    const dominant = await auditWith("dominant");
    const moderate = await auditWith("moderate");
    const auxProbability = await auditWith("aux-probability");
    const auxLogit = await auditWith("aux-logit");
    expect(v1.findings[0].evidenceSpans.length).toBeGreaterThan(0);
    expect(v1.findings[0].label).toBe("supported");
    expect(v1.score.verdict).toBe("Strong Match");
    expect(dominant.findings[0].evidenceSpans).toEqual([]);
    expect(dominant.findings[0].label).toBe("not_evidenced");
    expect(dominant.findings[0].trace.neuralLabel).toBe("not_evidenced");
    expect(dominant.score.verdict).toBe("Not Strong Match");
    expect(dominant.score.requiredSupported).toBe(0);
    expect(moderate.findings[0].evidenceSpans.length).toBeGreaterThan(0);
    expect(moderate.findings[0].label).toBe("supported");
    expect(moderate.findings[0].evidenceSpans[0].attentionMass).toBeLessThan(
      v1.findings[0].evidenceSpans[0].attentionMass);
    expect(auxProbability.findings[0].evidenceSpans).toEqual([]);
    expect(auxProbability.findings[0].label).toBe("not_evidenced");
    expect(auxProbability.score.verdict).toBe("Not Strong Match");
    expect(auxLogit.findings[0].evidenceSpans).toEqual([]);
    expect(auxLogit.findings[0].label).toBe("not_evidenced");
    expect(auxLogit.score.verdict).toBe("Not Strong Match");

    const tokens = tokenizer.encodeWithOffsets("Built Python services.");
    const logits = tokens.map(() => 0);
    const dominantProjection = projectEvidenceDetails("Built Python services.", tokens, logits, { logit: 100 });
    expect(dominantProjection.nullProbability).toBeGreaterThan(0.99);
    expect(dominantProjection.resumeMass).toBeLessThan(0.01);
    expect(dominantProjection.spans).toEqual([]);
    const moderateProjection = projectEvidenceDetails("Built Python services.", tokens, logits, { logit: -1 });
    expect(moderateProjection.nullProbability).toBeGreaterThan(0);
    expect(moderateProjection.resumeMass).toBeLessThan(1);
    expect(moderateProjection.spans[0].attentionMass).toBeLessThan(1);
  });

  it("keeps Supported with grounded citations when another window is null-dominant", async () => {
    const reader = new MultiWindowNullReader(tokenizer);
    const ats = await createLocalATS({ backend: reader });
    try {
      const report = await ats.audit({
        resume: `Built Python services.\n${"Additional Python engineering work.\n".repeat(6)}`,
        jobDescription: "Requirements:\n- Experience with Python", evaluationDate,
      });
      expect(report.documentDiagnostics.windowCount).toBe(2);
      expect(reader.calls).toHaveLength(3);
      expect(report.findings).toHaveLength(1);
      expect(report.findings[0].label).toBe("supported");
      expect(report.findings[0].evidenceSpans.length).toBeGreaterThan(0);
    } finally {
      await ats.dispose();
    }
  });

  it("parses R x (N + 1) and auxiliary ONNX outputs and feeds a safe zero row for empty membership", async () => {
    class Tensor {
      constructor(readonly type: string, readonly data: ArrayLike<number | bigint>, readonly dims: number[]) {}
    }
    const ort = { Tensor } as unknown as Ort;
    const feedsSeen: Record<string, { data: ArrayLike<number | bigint>; dims: number[] }>[] = [];
    const session = {
      outputNames: ["req_bio_logits", "support_logits", "evidence_logits", "null_evidence_prob", "evidence_null_logits"],
      async run(feeds: Record<string, { data: ArrayLike<number | bigint>; dims: number[] }>, names?: string[]) {
        feedsSeen.push(feeds);
        expect(names).toContain("null_evidence_prob");
        expect(names).toContain("evidence_null_logits");
        const n = feeds.input_ids.dims[1];
        const r = feeds.req_membership.dims[0];
        const evidence = new Float32Array(r * (n + 1));
        for (let row = 0; row < r; row++) evidence[row * (n + 1) + n] = 100;
        return {
          req_bio_logits: new Tensor("float32", new Float32Array(n * 5), [1, n, 5]),
          support_logits: new Tensor("float32", new Float32Array(r * 4), [r, 4]),
          evidence_logits: new Tensor("float32", evidence, [r, n + 1]),
          null_evidence_prob: new Tensor("float32", Float32Array.from({ length: r }, () => 0.25), [r]),
          evidence_null_logits: new Tensor("float32", Float32Array.from({ length: r }, () => 1), [r]),
        };
      },
      async release() {},
    } as unknown as OrtSession;
    const output = await runReader(ort, session, {
      inputIds: [1, 3, 3, 2, 3, 3, 2], resumeStart: 4, membership: [[0, 0, 0, 0, 1, 0, 0]],
    });
    expect(output.evidence[0]).toHaveLength(8);
    expect(output.nullEvidenceProbability?.[0]).toBeGreaterThan(0.99);

    const empty = await runReader(ort, session, {
      inputIds: [1, 3, 3, 2], resumeStart: 4, membership: [],
    });
    expect(feedsSeen[1].req_membership.dims).toEqual([1, 4]);
    expect(Array.from(feedsSeen[1].req_membership.data)).toEqual([0, 0, 0, 0]);
    expect(empty.bio).toHaveLength(4);
    expect(empty.support).toEqual([]);
    expect(empty.evidence).toEqual([]);
  });
});
