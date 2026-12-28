import { wasm } from "../core/bindings.js";
import type { Timeline } from "../types.js";

export function parseTimeline(text: string, date: string, uncertainLayout = false): Timeline {
  return JSON.parse(wasm.parse_timeline_json(text, date, uncertainLayout)) as Timeline;
}
