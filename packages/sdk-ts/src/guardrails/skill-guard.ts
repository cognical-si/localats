import { wasm } from "../core/bindings.js";
import type { EvidenceSpan, Skill } from "../types.js";

export function analyzeSkill(requirement: string, resume: string): {
  subSkills: Skill[];
  denials: EvidenceSpan[];
  rules: string[];
  productionAffirmative: boolean;
  impliedWorkRescue: EvidenceSpan[];
} {
  return JSON.parse(wasm.analyze_skill_json(requirement, resume)) as {
    subSkills: Skill[];
    denials: EvidenceSpan[];
    rules: string[];
    productionAffirmative: boolean;
    impliedWorkRescue: EvidenceSpan[];
  };
}

export function skillGuard(requirement: string, resume: string): {
  subSkills: Skill[];
  denials: EvidenceSpan[];
  rules: string[];
} {
  return JSON.parse(wasm.skill_guard_json(requirement, resume)) as {
    subSkills: Skill[];
    denials: EvidenceSpan[];
    rules: string[];
  };
}

export function productionScopeRescue(requirement: string, resume: string): boolean {
  return wasm.production_scope_rescue_wasm(requirement, resume);
}

export function impliedSkillWorkRescue(requirement: string, resume: string): EvidenceSpan[] {
  return JSON.parse(wasm.implied_skill_work_rescue_json(requirement, resume)) as EvidenceSpan[];
}
