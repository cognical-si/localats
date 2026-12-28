import { wasm } from "../core/bindings.js";
import type { Finding, Policy, Score } from "../types.js";

type ScoreInput = Pick<Finding, "reqId" | "necessity" | "label" | "text" | "duration">;
export const NECESSITY_WEIGHTS = { required: 2, preferred: 1 } as const;

export function requirementPoints(
  row: Pick<ScoreInput, "necessity" | "label" | "text" | "duration">,
  policy: Policy = "strict",
): { weight: number; earned: number; credit: number; isDurationThreshold: boolean } {
  return JSON.parse(
    wasm.requirement_points_json(
      JSON.stringify(row.necessity),
      JSON.stringify(row.label),
      row.text,
      Boolean(row.duration),
      JSON.stringify(policy),
    ),
  ) as { weight: number; earned: number; credit: number; isDurationThreshold: boolean };
}

export interface CoverageContext { coverageComplete?: boolean; omittedMandatoryCount?: number }

export function scoreCoverage(findings: ScoreInput[], policy: Policy = "strict", coverage?: CoverageContext): Score {
  if (policy !== "strict" && policy !== "balanced") throw new Error("Unknown LocalATS scoring policy");
  return JSON.parse(
    wasm.score_coverage_json(
      JSON.stringify(findings),
      JSON.stringify(policy),
      coverage ? JSON.stringify(coverage) : undefined,
    ),
  ) as Score;
}
