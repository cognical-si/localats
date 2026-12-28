import { wasm } from "../core/bindings.js";
import type { BpeToken } from "../tokenizer/bpe-tokenizer.js";

export interface Window { tokenStart: number; tokenEnd: number; charStart: number; charEnd: number }

export function planWindows(text: string, tokens: BpeToken[], capacity: number, overlap = 256): Window[] {
  return JSON.parse(wasm.plan_windows_json(text, JSON.stringify(tokens), capacity, overlap)) as Window[];
}
