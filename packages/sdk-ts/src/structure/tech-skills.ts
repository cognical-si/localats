import { wasm } from "../core/bindings.js";

export interface TechSkill {
  id: string;
  canonical: string;
  aliases: string[];
  caseSensitiveAliases: string[];
  blockParentFalseMatches: string[];
  implies: string[];
  versionPattern: string | null;
}

export interface SkillMatch {
  id: string;
  canonical: string;
  matchedText: string;
  start: number;
  end: number;
  version: string | null;
}

export function validateImplicationGraph(skills: readonly TechSkill[]): { skills: number; edges: number } {
  return JSON.parse(wasm.validate_implication_graph_json(JSON.stringify(skills))) as { skills: number; edges: number };
}

export function matchTechSkills(text: string): SkillMatch[] {
  return JSON.parse(wasm.match_tech_skills_json(text)) as SkillMatch[];
}

export function expandImpliedSkills(ids: Iterable<string>): string[] {
  return JSON.parse(wasm.expand_implied_skills_json(JSON.stringify(Array.from(ids)))) as string[];
}
