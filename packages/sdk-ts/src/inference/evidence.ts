import { wasm } from "../core/bindings.js";
import type { BpeToken } from "../tokenizer/bpe-tokenizer.js";
import type { EvidenceSpan } from "../types.js";
import type { calibrate } from "./calibration.js";

type RankedSpan = EvidenceSpan & { neuralRank?: number };

/** Minimum total resume evidence mass required to emit citations when a null slot exists. */
export const EVIDENCE_MASS_THRESHOLD = 0.5;

export type NullEvidence =
  | number
  | { logit?: number; probability?: number };

export interface EvidenceProjection {
  spans: RankedSpan[];
  nullProbability: number;
  resumeMass: number;
  hasNullSlot: boolean;
}

export function projectEvidenceDetails(
  resume: string,
  tokens: BpeToken[],
  scores: number[],
  nullEvidence?: NullEvidence,
): EvidenceProjection {
  let nullLogit: number | undefined;
  let nullProb: number | undefined;
  if (typeof nullEvidence === "number") {
    nullLogit = nullEvidence;
  } else if (nullEvidence) {
    nullLogit = nullEvidence.logit;
    nullProb = nullEvidence.probability;
  }
  return JSON.parse(
    wasm.project_evidence_details_json(
      resume,
      JSON.stringify(tokens),
      Float64Array.from(scores),
      nullLogit,
      nullProb,
    ),
  ) as EvidenceProjection;
}

export function projectEvidence(
  resume: string,
  tokens: BpeToken[],
  scores: number[],
  nullEvidence?: NullEvidence,
): RankedSpan[] {
  return projectEvidenceDetails(resume, tokens, scores, nullEvidence).spans;
}

export function selectEvidence(spans: RankedSpan[], skillIds: string[]): EvidenceSpan[] {
  const wire = spans.map((span) => ({ ...span, neuralRank: span.neuralRank ?? span.attentionMass }));
  return JSON.parse(wasm.select_evidence_json(JSON.stringify(wire), JSON.stringify(skillIds))) as EvidenceSpan[];
}

export type Prediction = ReturnType<typeof calibrate> & {
  evidence: RankedSpan[];
  nullEvidenceProbability?: number;
};

export function mergePredictions(predictions: Prediction[], skillIds: string[]): ReturnType<typeof calibrate> & { evidenceSpans: EvidenceSpan[] } {
  const wire = predictions.map((pred) => ({
    ...pred,
    evidence: pred.evidence.map((span) => ({ ...span, neuralRank: span.neuralRank ?? span.attentionMass })),
  }));
  return JSON.parse(wasm.merge_predictions_json(JSON.stringify(wire), JSON.stringify(skillIds))) as
    ReturnType<typeof calibrate> & { evidenceSpans: EvidenceSpan[] };
}
