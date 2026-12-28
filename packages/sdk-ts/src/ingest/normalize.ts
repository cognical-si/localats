import { wasm } from "../core/bindings.js";

export function normalizeText(text: string): string {
  return wasm.normalize_text_wasm(text);
}

export interface NormalizedTextOffsets {
  text: string;
  /** Per UTF-16 code unit of normalized text, the raw [start, end) UTF-16 span. */
  offsets: Array<[number, number]>;
}

/** NFC-normalize while retaining raw UTF-16 source spans for anchoring normalized substrings. */
export function normalizeWithOffsets(text: string): NormalizedTextOffsets {
  return JSON.parse(wasm.normalize_with_offsets_json(text)) as NormalizedTextOffsets;
}
