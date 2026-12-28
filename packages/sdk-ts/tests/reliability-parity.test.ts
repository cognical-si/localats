import { describe, expect, it } from "vitest";
import { planWindows } from "../src/inference/windowing.js";
import { mergePredictions } from "../src/inference/evidence.js";
import { parseDateRanges } from "../src/structure/date-parser.js";
import { parseTimeline } from "../src/structure/timeline.js";
import { tenureGuard } from "../src/guardrails/tenure-guard.js";
import { analyzeSkill } from "../src/guardrails/skill-guard.js";
import { credentialGuard } from "../src/guardrails/credential-guard.js";
import { auditCopy } from "../src/guardrails/copy-guard.js";
import { planJobBatches, audit } from "../src/inference/pipeline.js";
import { loadPack, sha256, validateManifest } from "../src/runtime/pack-store.js";
import { DEFAULT_PACK_CATALOG, V1_PACK_CATALOG, resolveModelPack } from "../src/catalog/index.js";
import { ByteLevelBpeTokenizer } from "../src/tokenizer/bpe-tokenizer.js";
import type { BpeToken } from "../src/tokenizer/bpe-tokenizer.js";
import type { ReaderBackend } from "../src/runtime/backend.js";

function syntheticTokens(text: string): BpeToken[] {
  const tokens: BpeToken[] = [];
  for (const match of text.matchAll(/\S+/g)) {
    const start = match.index!;
    tokens.push({ id: tokens.length + 10, text: match[0], charStart: start, charEnd: start + match[0].length });
  }
  return tokens;
}

describe("reliability and zero-GPU guardrail parity", () => {
  it("advances window end monotonically on pathological unpunctuated text", () => {
    const text = "word. " + Array.from({ length: 60 }, (_, i) => `tok${i}`).join(" ");
    const tokens = syntheticTokens(text);
    const windows = planWindows(text, tokens, 10, 4);
    expect(windows.length).toBeLessThan(15);
    for (let i = 1; i < windows.length; i++) {
      expect(windows[i].tokenEnd).toBeGreaterThan(windows[i - 1].tokenEnd);
      expect(windows[i].tokenStart).toBeLessThanOrEqual(windows[i - 1].tokenEnd);
      expect(windows[i].tokenEnd - windows[i].tokenStart).toBeLessThanOrEqual(10);
    }
    expect(windows.at(-1)!.tokenEnd).toBe(tokens.length);
  });

  it("never lets an ungrounded Supported window borrow citations from a Partial window", () => {
    const result = mergePredictions([
      {
        label: "supported",
        probabilities: { supported: 0.56, partial: 0.24, not_evidenced: 0.15, contradicted: 0.05 },
        entropy: 0.6,
        confidence: "medium",
        evidence: [],
        nullEvidenceProbability: 0.99,
      },
      {
        label: "partial",
        probabilities: { supported: 0.2, partial: 0.72, not_evidenced: 0.05, contradicted: 0.03 },
        entropy: 0.4,
        confidence: "high",
        evidence: [{ quote: "Used Python in coursework", charStart: 0, charEnd: 25, lineNumber: 1, attentionMass: 0.8, source: "neural" }],
        nullEvidenceProbability: 0.12,
      },
    ], ["lang:python"]);
    expect(result.label).toBe("partial");
    expect(result.evidenceSpans).toHaveLength(1);
  });

  it("advances ending quarters across the full 3-month quarter", () => {
    const parsed = parseDateRanges("Platform Engineer, Q1 2023 - Q4 2023", "2026-12-27");
    expect(parsed.intervals).toHaveLength(1);
    expect(parsed.intervals[0].endMonth - parsed.intervals[0].startMonth).toBe(12);
  });

  it("excludes degrees phrased with 'at' and unions concurrent work and internship intervals", () => {
    const resume = [
      "Education",
      "BSc Computer Science at Example University, 2018-2022",
      "Experience",
      "Software Engineer, Acme Corp, Jan 2023 - Dec 2024",
      "Software Engineering Intern, Beta Labs, Jan 2023 - Dec 2024",
    ].join("\n");
    const timeline = parseTimeline(resume, "2026-12-27");
    expect(timeline.excludedIntervals.some((row) => row.reason === "education")).toBe(true);
    expect(timeline.careerYears).toBeCloseTo(2, 2);
    expect(timeline.internshipYears).toBeCloseTo(2, 2);
    // Concurrent work + internship is 2 total calendar years, not 4.
    const guard = tenureGuard("partial", "5+ years of backend engineering experience", timeline, { denied: true });
    expect(guard.label).toBe("contradicted");
    expect(guard.rule).toBe("tenure_contradiction");
  });

  it("handles 0-year requirements without triggering positive tenure guards or rescue", () => {
    const timeline = parseTimeline("Engineer, Acme, 2024-2025", "2026-12-27");
    const guard = tenureGuard("contradicted", "0 years of Rust experience required", timeline, {
      resume: "Engineer, Acme, 2024-2025\nBuilt Python tools.",
    });
    expect(guard.label).toBe("contradicted");
    expect(guard.rule).toBeUndefined();
  });

  it("detects postfix zero-year denials and stops treating 'including' as an alternative cue", () => {
    const postfix = analyzeSkill("Production Kubernetes experience", "Experience\nKubernetes: 0 years\nPython: 5 years");
    expect(postfix.denials.length).toBeGreaterThan(0);

    const including = analyzeSkill("Python experience including Kubernetes", "Experience\nNo Kubernetes experience.\nBuilt Python APIs at Acme (2020-2025).");
    expect(including.denials.length).toBeGreaterThan(0);
  });

  it("treats parenthetical pending security clearance as pending rather than active", () => {
    const result = credentialGuard("supported", "Active Top Secret clearance required", "Security: Top Secret clearance (pending)");
    expect(result.label).toBe("partial");
    expect(result.rule).toBe("clearance_tier_pending");
  });

  it("flags Partial findings backed solely by verbatim copied JD text", () => {
    const line = "Design and operate distributed backend services with PostgreSQL and Kubernetes in production";
    const copy = auditCopy(
      line,
      `Required:\n- ${line}`,
      [{ reqId: "req_1", quote: line, necessity: "required", charStart: 12, charEnd: 12 + line.length }],
      [{ reqId: "req_1", label: "partial", evidenceSpans: [{ quote: line, charStart: 0, charEnd: line.length }] }],
    );
    expect(copy.flaggedRequirementIds).toContain("req_1");
  });

  it("keeps all JD blocks in planJobBatches instead of dropping unrecognized prose", () => {
    const job = [
      "About the role",
      "We need someone who ships reliable distributed systems at scale daily.",
      "Required",
      "- Python experience",
      "Additional context",
      "Candidates must hold active security certification and pass background review.",
    ].join("\n");
    const tokens = syntheticTokens(job);
    const batches = planJobBatches(job, tokens, 12);
    const coveredStarts = new Set(batches.flatMap((b) => b.tokens.map((t) => t.charStart)));
    for (const token of tokens) expect(coveredStarts.has(token.charStart)).toBe(true);
  });

  it("blocks three-window ungrounded Supported from borrowing Partial evidence", () => {
    const result = mergePredictions([
      {
        label: "supported",
        probabilities: { supported: 0.99, partial: 0.005, not_evidenced: 0.004, contradicted: 0.001 },
        entropy: 0.05, confidence: "high", evidence: [], nullEvidenceProbability: 0.95,
      },
      {
        label: "supported",
        probabilities: { supported: 0.40, partial: 0.38, not_evidenced: 0.15, contradicted: 0.07 },
        entropy: 0.9, confidence: "low",
        evidence: [{ quote: "Used Python once", charStart: 0, charEnd: 16, lineNumber: 1, attentionMass: 0.12, source: "neural" }],
        nullEvidenceProbability: 0.10,
      },
      {
        label: "partial",
        probabilities: { supported: 0.04, partial: 0.92, not_evidenced: 0.03, contradicted: 0.01 },
        entropy: 0.2, confidence: "high",
        evidence: [{ quote: "Python coursework project", charStart: 20, charEnd: 45, lineNumber: 2, attentionMass: 0.90, source: "neural" }],
        nullEvidenceProbability: 0.05,
      },
    ], ["lang:python"]);
    expect(result.label).toBe("partial");
    expect(result.probabilities.supported).toBeLessThan(0.5);
  });

  it("retains Supported window evidence first when Supported wins alongside Partial", () => {
    const result = mergePredictions([
      {
        label: "supported",
        probabilities: { supported: 0.85, partial: 0.10, not_evidenced: 0.03, contradicted: 0.02 },
        entropy: 0.3, confidence: "high",
        evidence: [{ quote: "Built Python backend", charStart: 0, charEnd: 20, lineNumber: 1, attentionMass: 0.15, source: "neural" }],
        nullEvidenceProbability: 0.10,
      },
      {
        label: "partial",
        probabilities: { supported: 0.10, partial: 0.80, not_evidenced: 0.08, contradicted: 0.02 },
        entropy: 0.4, confidence: "high",
        evidence: [{ quote: "Python lab homework", charStart: 30, charEnd: 49, lineNumber: 2, attentionMass: 0.95, source: "neural" }],
        nullEvidenceProbability: 0.05,
      },
    ], ["lang:python"]);
    expect(result.label).toBe("supported");
    expect(result.evidenceSpans[0].quote).toBe("Built Python backend");
  });

  it("does not flag decimal tenure like 1.0 years as explicit denial, while capping major version mismatch", async () => {
    expect(analyzeSkill("Python experience", "Experience\n1.0 years of Python development.").denials).toHaveLength(0);
    expect(analyzeSkill("Python experience", "Experience\n0.0 years of Python development.").denials.length).toBeGreaterThan(0);

    const vocab: Record<string, number> = { "[CLS]": 1, "[SEP]": 2, "[UNK]": 3 };
    let nextId = 4;
    for (const ch of "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 .-\n:") {
      vocab[ch] = nextId++;
    }
    const tokenizer = new ByteLevelBpeTokenizer({ model: { type: "BPE", vocab } });
    const backend: ReaderBackend = {
      tokenizer, maxTokens: 512, calibration: { temperature: 1, classBias: [0, 0, 0, 0] },
      async load() {},
      async score(req) {
        return {
          bio: req.inputIds.map(() => [10, 0, 0, 0, 0]),
          support: req.membership.map(() => [5, 0, 0, 0]),
          evidence: req.membership.map(() => req.inputIds.map((_, idx) => (idx >= req.resumeStart ? 1 : 0))),
        };
      },
      getInfo() { return { id: "localats-v2-24m-tech-en", version: "2.0.0", backend: "mock", runtime: "node-cpu", sha256: "0".repeat(64) }; },
      async dispose() {},
    };
    const rep = await audit(backend, {
      resume: "Experience\nDeveloped applications with Java 8.",
      jobDescription: "Required\n- Experience with Java 17",
      evaluationDate: "2026-12-28",
    }, "strict");
    expect(rep.findings).toHaveLength(1);
    expect(rep.findings[0].label).toBe("partial");
    expect(rep.findings[0].trace.rulesApplied).toContain("major_version_mismatch:lang:java");

    const emptyRep = await audit(backend, {
      resume: "Software engineer with general background.",
      jobDescription: "General overview without explicit items.",
      evaluationDate: "2026-12-28",
      preExtractedRequirements: [],
    }, "strict");
    expect(emptyRep.documentDiagnostics.scoredRequirements).toBe(0);
    expect(emptyRep.documentDiagnostics.coverageComplete).toBe(false);
  });

  it("decodes BIO across all JD batches in joint extraction mode", async () => {
    const vocab: Record<string, number> = { "[CLS]": 1, "[SEP]": 2, "[UNK]": 3 };
    let nextId = 4;
    for (const ch of "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 .-\n:") {
      vocab[ch] = nextId++;
    }
    const tokenizer = new ByteLevelBpeTokenizer({ model: { type: "BPE", vocab } });
    let jointPasses = 0;
    const backend: ReaderBackend = {
      tokenizer, maxTokens: 120, windowMaxTokens: 120, windowOverlapTokens: 16,
      calibration: { temperature: 1, classBias: [0, 0, 0, 0] },
      async load() {},
      async score(req) {
        const bio = req.inputIds.map(() => [10, 0, 0, 0, 0]);
        if (req.membership.length === 1 && req.membership[0][0] === 1) {
          jointPasses++;
          // Mark tokens 1..5 in every batch as B-REQ/I-REQ so batch-2 prose is decoded via BIO
          for (let i = 1; i <= Math.min(5, req.resumeStart - 2); i++) bio[i] = i === 1 ? [0, 10, 0, 0, 0] : [0, 0, 10, 0, 0];
        }
        return {
          bio,
          support: req.membership.map(() => [5, 0, 0, 0]),
          evidence: req.membership.map(() => req.inputIds.map((_, idx) => (idx >= req.resumeStart ? 1 : 0))),
        };
      },
      getInfo() { return { id: "localats-v1-32m-tech-en", version: "1.1.0", backend: "mock", runtime: "node-cpu", sha256: "0".repeat(64) }; },
      async dispose() {},
    };
    const job = [
      "Required",
      "- Python experience for backend services",
      "Additional background paragraph with context words to exceed one job batch window cleanly.",
      "Required",
      "- Rust systems programming experience",
    ].join("\n");
    const rep = await audit(backend, {
      resume: "Built Python services.",
      jobDescription: job,
      evaluationDate: "2026-12-28",
      jdOnlyBioPass: false,
    }, "strict");
    expect(jointPasses).toBeGreaterThanOrEqual(2);
    expect(rep.findings.some((f) => f.text.includes("Rust"))).toBe(true);
  });

  it("defaults standalone router to v2 and enforces strict manifest validation parity", () => {
    const jd = "We are looking for a software engineer who will build Python and AWS services for our team.";
    const res = "I am a software engineer who has built Python and AWS services for our engineering team.";
    const autoRoute = resolveModelPack({ jdText: jd, resumeText: res, runtime: "node-cpu" });
    expect(autoRoute.ok).toBe(true);
    if (autoRoute.ok) expect(autoRoute.pack.id).toBe("localats-v2-24m-tech-en");
    const explicitV2 = resolveModelPack({ jdText: jd, resumeText: res, runtime: "node-cpu", model: "localats-v2-24m-tech-en" });
    expect(explicitV2.ok).toBe(true);
    const legacyRoute = resolveModelPack({ jdText: jd, resumeText: res, runtime: "node-cpu", catalog: V1_PACK_CATALOG });
    expect(legacyRoute.ok).toBe(true);
    if (legacyRoute.ok) expect(legacyRoute.pack.id).toBe("localats-v1-32m-tech-en");

    const base = structuredClone(DEFAULT_PACK_CATALOG.find((p) => p.status === "available" && p.id === "localats-v2-24m-tech-en")!.manifest);
    expect(() => validateManifest(base)).not.toThrow();
    expect(() => validateManifest({ ...base, jdOnlyBioPass: true })).not.toThrow();
    expect(() => validateManifest({ ...base, extraField: 123 })).toThrow();
    expect(() => validateManifest({ ...base, calibration: { temperature: 1, classBias: [0.8, 0, 0, 0] } })).toThrow();
    expect(() => validateManifest({ ...base, supportHeadType: ["flat"] })).toThrow();
  });

  it("sets persisted=false when tokenizer persistence fails even if weights persist", async () => {
    const weights = new TextEncoder().encode("mock-onnx-weights");
    const tokenizer = new TextEncoder().encode(JSON.stringify({ model: { type: "BPE", vocab: { "[CLS]": 1, "[SEP]": 2, "[UNK]": 3 } } }));
    const manifest = {
      schemaVersion: "localats.model.v1" as const,
      id: "localats-v2-24m-tech-en",
      version: "2.0.0",
      filename: "localats-v2-24m-tech-en.onnx",
      bytes: weights.byteLength,
      sha256: await sha256(weights.buffer.slice(0)),
      tokenizerSha256: await sha256(tokenizer.buffer.slice(0)),
      maxTokens: 7999,
      calibration: { temperature: 1, classBias: [0, 0, 0, 0] as [number, number, number, number] },
    };
    const weightsStore = new Map<string, Response>();
    const metaStore = new Map<string, Response>();
    const origFetch = globalThis.fetch;
    const origCaches = globalThis.caches;
    globalThis.fetch = (async (input: RequestInfo | URL) => {
      const u = String(input);
      if (u.endsWith(".onnx")) return new Response(weights);
      if (u.endsWith("tokenizer.json")) return new Response(tokenizer);
      return new Response(JSON.stringify(manifest));
    }) as typeof fetch;
    Object.defineProperty(globalThis, "caches", {
      configurable: true,
      value: {
        async open(name: string) {
          if (name === "localats-v1-packs") {
            return {
              async match(k: string) { return weightsStore.get(k); },
              async put(k: string, r: Response) { weightsStore.set(k, r); },
            };
          }
          return {
            async match(k: string) { return metaStore.get(k); },
            async put(k: string, r: Response) {
              if (k.endsWith("tokenizer.json")) throw new Error("QuotaExceededError");
              metaStore.set(k, r);
            },
          };
        },
      },
    });
    try {
      const loaded = await loadPack({ baseUrl: "https://models.example.test/v2", manifest });
      expect(loaded.persisted).toBe(false);
    } finally {
      globalThis.fetch = origFetch;
      Object.defineProperty(globalThis, "caches", { configurable: true, value: origCaches });
    }
  });
});
