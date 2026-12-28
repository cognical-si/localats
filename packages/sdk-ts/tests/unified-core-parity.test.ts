import { describe, expect, it } from "vitest";
import {
  ByteLevelBpeTokenizer,
  createLocalATS,
  extractJobRequirements,
  normalizeWithOffsets,
} from "../src/index.js";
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

  it("runs deterministic auditPreview via Rust core with UTF-16 spans", () => {
    const job = "Requirements:\n- Production experience with Python\n- Active TS/SCI clearance";
    const resume = "🚀 Experience:\n- Built and operated Python services in production (2021 - Present).";
    const preview = auditPreview({
      resume,
      jobDescription: job,
      evaluationDate: "2026-12-18",
    });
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
});
