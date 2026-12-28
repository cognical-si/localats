import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { ByteLevelBpeTokenizer, createLocalATS } from "../src/index.js";
import type { ReaderInput } from "../src/index.js";
import { MockReader } from "./helpers/reader.js";

const tokenizer = new ByteLevelBpeTokenizer({
  model: { type: "BPE", vocab: { "[CLS]": 1, "[SEP]": 2, "[UNK]": 3 } },
});
const job = "Requirements\n- Production experience with Python.";
const productionResume = "Engineer\nExperience:\n- Deployed Python services in production serving 200k daily users.";
const paddedProductionResume = `${productionResume}\n${"Additional engineering work in production.\n".repeat(12)}`;
const nonProductionResume = "Engineer\nExperience:\n- Built Python services for internal testing.";
const paddedNonProductionResume = `${nonProductionResume}\n${"Additional engineering work for internal testing.\n".repeat(12)}`;

class PartialReader extends MockReader {
  override async score(request: ReaderInput) {
    this.calls.push(request);
    return {
      bio: request.inputIds.map(() => [1, 0, 0, 0, 0]),
      support: request.membership.map(() => [0, 8, 0, 0]),
      evidence: request.membership.map(() => request.inputIds.map(() => 0)),
    };
  }
}

async function auditWithPartialReader(resume: string) {
  const reader = new PartialReader(tokenizer);
  const ats = await createLocalATS({ backend: reader });
  try {
    return await ats.audit({ resume, jobDescription: job, evaluationDate: "2026-12-18" });
  } finally {
    await ats.dispose();
  }
}

describe("v2 phase 0 regressions", () => {
  it("rescues production partials identically for single-window and multi-window resumes", async () => {
    const single = await auditWithPartialReader(productionResume);
    const multi = await auditWithPartialReader(paddedProductionResume);
    expect(single.documentDiagnostics.windowCount).toBe(1);
    expect(multi.documentDiagnostics.windowCount).toBeGreaterThan(1);
    for (const report of [single, multi]) {
      expect(report.findings).toHaveLength(1);
      expect(report.findings[0].label).toBe("supported");
      expect(report.findings[0].trace).toEqual({
        neuralLabel: "partial", rulesApplied: ["production_scope_rescue"], finalLabel: "supported",
      });
    }
    expect(single.findings[0].trace).toEqual(multi.findings[0].trace);
  });

  it("leaves partials unrescued identically when production evidence is absent", async () => {
    const single = await auditWithPartialReader(nonProductionResume);
    const multi = await auditWithPartialReader(paddedNonProductionResume);
    expect(single.documentDiagnostics.windowCount).toBe(1);
    expect(multi.documentDiagnostics.windowCount).toBeGreaterThan(1);
    for (const report of [single, multi]) {
      expect(report.findings).toHaveLength(1);
      expect(report.findings[0].label).toBe("partial");
      expect(report.findings[0].trace.rulesApplied).not.toContain("production_scope_rescue");
    }
    expect(single.findings[0].trace).toEqual(multi.findings[0].trace);
  });

  it("loads compact and pretty tokenizer.json with identical token ids and offsets", () => {
    const fixture = JSON.parse(readFileSync(
      new URL("../../spec/conformance/bpe_tokenizer.golden.json", import.meta.url), "utf8",
    )) as { tokenizer: unknown };
    const pretty = JSON.stringify(fixture.tokenizer, null, 2);
    const compact = JSON.stringify(fixture.tokenizer);
    expect(pretty).toContain("\n");
    expect(compact).not.toContain("\n");
    expect(compact.length).toBeLessThan(pretty.length);
    const compactTokenizer = new ByteLevelBpeTokenizer(JSON.parse(compact));
    const prettyTokenizer = new ByteLevelBpeTokenizer(JSON.parse(pretty));
    for (const source of [
      "Élan, café!", "Élan café!", "😀naïve中文", "ab\t <KEEP> \nab", "ab[SEP]ab", "you're  ready?!\t\n",
    ]) {
      const compactTokens = compactTokenizer.encodeWithOffsets(source);
      const prettyTokens = prettyTokenizer.encodeWithOffsets(source);
      expect(compactTokens).toEqual(prettyTokens);
      expect(compactTokenizer.encode(source)).toEqual(prettyTokenizer.encode(source));
      expect(compactTokens.map(({ id, charStart, charEnd }) => ({ id, charStart, charEnd })))
        .toEqual(prettyTokens.map(({ id, charStart, charEnd }) => ({ id, charStart, charEnd })));
    }
  });
});
