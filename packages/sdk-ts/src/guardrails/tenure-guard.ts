import { wasm } from "../core/bindings.js";
import type { Duration, Label, Timeline } from "../types.js";

export interface TenureContext {
  resume?: string;
  requiredSkillIds?: string[];
  denied?: boolean;
}

export function minimumYears(text: string): number | undefined {
  const value = wasm.minimum_years_wasm(text);
  return value === undefined ? undefined : value;
}

export function alternative(text: string): boolean {
  return wasm.alternative_wasm(text);
}

export function tenureGuard(
  label: Label,
  text: string,
  timeline: Timeline,
  context: TenureContext = {},
): { label: Label; duration?: Duration; rule?: string } {
  return JSON.parse(
    wasm.tenure_guard_json(
      JSON.stringify(label),
      text,
      JSON.stringify(timeline),
      JSON.stringify(context),
    ),
  ) as { label: Label; duration?: Duration; rule?: string };
}
