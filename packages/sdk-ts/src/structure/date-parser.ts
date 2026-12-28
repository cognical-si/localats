import { wasm } from "../core/bindings.js";
import type { Interval } from "../types.js";

export function evaluationMonth(date: string): number {
  return wasm.evaluation_month_wasm(date);
}

export function parseDateRanges(text: string, date: string): { intervals: Interval[]; rejected: number } {
  return JSON.parse(wasm.parse_date_ranges_json(text, date)) as { intervals: Interval[]; rejected: number };
}
