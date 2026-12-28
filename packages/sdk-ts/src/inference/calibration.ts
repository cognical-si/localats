import { wasm } from "../core/bindings.js";
import type { Confidence, Label, ModelManifest } from "../types.js";

export function softmax(values: number[]): number[] {
  return Array.from(wasm.softmax_wasm(Float64Array.from(values)));
}

export function calibrate(
  logits: number[],
  calibration: ModelManifest["calibration"],
): { label: Label; probabilities: Record<Label, number>; entropy: number; confidence: Confidence } {
  return JSON.parse(
    wasm.calibrate_json(Float64Array.from(logits), JSON.stringify(calibration)),
  ) as { label: Label; probabilities: Record<Label, number>; entropy: number; confidence: Confidence };
}
