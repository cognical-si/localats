import type { AuditResult } from "../engine/inference-adapter";

export type AuditEngine = AuditResult["engine"];

export const auditModeNotice = (engine: AuditEngine) =>
  engine === "preview"
    ? { dataEngine: "preview" as const, titleKey: "auditModePreviewTitle" as const, bodyKey: "auditModePreviewBody" as const }
    : undefined;

export const runtimeLabel = (engine: AuditEngine) =>
  engine === "preview" ? "Rule-based preview" : engine === "webgpu" ? "ONNX WebGPU" : "ONNX WASM";

const STRONG_THRESHOLD = 80;
const CLOSE_THRESHOLD = 65;

export function scoreLevel({ strongMatch, matchScore, coverageComplete }: AuditResult["coverage"]) {
  if (!coverageComplete) return "fair" as const;
  if (strongMatch || matchScore >= STRONG_THRESHOLD) return "strong" as const;
  if (matchScore >= CLOSE_THRESHOLD) return "close" as const;
  return matchScore >= 50 ? ("fair" as const) : ("weak" as const);
}

export function verdictDecision(coverage: AuditResult["coverage"]):
  | { kind: "incomplete"; titleKey: "incompleteCoverage" }
  | { kind: "strong"; titleKey: "strongMatch"; reasonKey: "reasonStrong" }
  | { kind: "preferred"; titleKey: "almostStrong" | "closeMatch" | "notStrongYet" | "weakMatch"; reasonKey: "reasonPreferred" }
  | { kind: "gaps"; titleKey: "almostStrong" | "closeMatch" | "notStrongYet" | "weakMatch"; count: number; projected: number } {
  if (!coverage.coverageComplete) return { kind: "incomplete", titleKey: "incompleteCoverage" };
  if (coverage.strongMatch) return { kind: "strong", titleKey: "strongMatch", reasonKey: "reasonStrong" };
  const titleKey = coverage.matchScore >= STRONG_THRESHOLD ? "almostStrong"
    : coverage.matchScore >= CLOSE_THRESHOLD ? "closeMatch"
      : coverage.matchScore >= 50 ? "notStrongYet"
        : "weakMatch";
  const count = coverage.mandatoryGaps.length;
  if (!count) return { kind: "preferred", titleKey, reasonKey: "reasonPreferred" };
  const open = new Set(coverage.mandatoryGaps.map(({ reqId }) => reqId));
  const reachable = coverage.breakdown.reduce((sum, item) => sum + (open.has(item.reqId) ? item.weight : item.earned), 0);
  const projected = coverage.totalWeight ? Math.round((reachable / coverage.totalWeight) * 100) : 0;
  return { kind: "gaps", titleKey, count, projected };
}

/** A blank feedback template that carries only the runtime name, never résumé or job text. */
export const feedbackHref = (engine: AuditEngine) => {
  const body = `What went well or what should we fix?\n\nPlease do not include résumé or job description text.\n\nRuntime: ${runtimeLabel(engine)}`;
  return `mailto:feedback@localats.com?subject=${encodeURIComponent("LocalATS feedback")}&body=${encodeURIComponent(body)}`;
};
