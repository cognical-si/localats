import { wasm } from "../core/bindings.js";
import type { BpeToken } from "../tokenizer/bpe-tokenizer.js";
import type { Necessity, Requirement, Span } from "../types.js";

export function decodeBio(job: string, tokens: BpeToken[], logits: number[][]): (Span & { necessity: Necessity })[] {
  const flat = new Float64Array(logits.length * 5);
  for (let i = 0; i < logits.length; i++) {
    const row = logits[i];
    if (!row || row.length !== 5) throw new Error("BIO logits rows must each have length 5");
    flat.set(row, i * 5);
  }
  return JSON.parse(wasm.decode_bio_json(job, JSON.stringify(tokens), flat, logits.length)) as (Span & { necessity: Necessity })[];
}

export function resolveRequirements(job: string, decoded: ReturnType<typeof decodeBio> = []): Requirement[] {
  return JSON.parse(wasm.resolve_requirements_json(job, JSON.stringify(decoded))) as Requirement[];
}

export function dropContainedRequirements<T extends Span>(requirements: T[]): T[] {
  // Preserve generic caller properties by filtering via canonical Rust span containment.
  const specs = requirements.map((req, index) => ({
    reqId: `r${index}`,
    necessity: "required" as const,
    quote: req.quote,
    charStart: req.charStart,
    charEnd: req.charEnd,
    subSkills: [],
  }));
  const kept = JSON.parse(wasm.drop_contained_requirements_json(JSON.stringify(specs))) as Requirement[];
  const keptIndices = new Set(kept.map((item) => Number(item.reqId.slice(1))));
  return requirements.filter((_, index) => keptIndices.has(index));
}

export function headingLines(job: string): { charStart: number; charEnd: number }[] {
  return JSON.parse(wasm.heading_lines_json(job)) as { charStart: number; charEnd: number }[];
}

export function trimJob(job: string, tokens: BpeToken[], limit: number): BpeToken[] {
  return JSON.parse(wasm.trim_job_json(job, JSON.stringify(tokens), limit)) as BpeToken[];
}

export function membershipIndexes(requirement: Requirement, tokens: BpeToken[]): number[] {
  return JSON.parse(wasm.membership_indexes_json(JSON.stringify(requirement), JSON.stringify(tokens), undefined)) as number[];
}
