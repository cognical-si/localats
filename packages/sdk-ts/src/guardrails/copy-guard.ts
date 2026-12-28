import { wasm } from "../core/bindings.js";
import type { CopyAudit, Label, Requirement, Span } from "../types.js";

export interface CopyInput { reqId: string; label: Label; evidenceSpans: readonly Span[] }

export function auditCopy(resume: string, job: string, requirements: Requirement[], findings: CopyInput[]): CopyAudit {
  return JSON.parse(
    wasm.audit_copy_json(resume, job, JSON.stringify(requirements), JSON.stringify(findings)),
  ) as CopyAudit;
}

export function flaggedCopyHasIndependentEvidence(
  evidenceSpans: readonly Span[],
  copiedSpans: readonly Span[],
): boolean {
  return wasm.flagged_copy_has_independent_evidence_json(
    JSON.stringify(evidenceSpans),
    JSON.stringify(copiedSpans),
  );
}

export function wordCount(text: string): number {
  return wasm.word_count_wasm(text);
}
