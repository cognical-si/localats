import { auditWindowTokens, modelBytes } from "../engine/model-session.js";
import { formatNumber, formatSize, text } from "../i18n";
import { anchor } from "./anchor";

/** Writes a model fact everywhere it appears: the toolbar panel and the model page. */
function fill(fact: "size" | "context" | "runtime", value: string) {
  for (const element of document.querySelectorAll(`[data-model="${fact}"]`)) element.textContent = value;
}

/** Describes the on-device model. Its download controls are bound with the rest of the model status. */
export async function setupModelPanel() {
  const panel = document.querySelector<HTMLElement>("#model-panel")!;
  const invoker = document.querySelector<HTMLButtonElement>("#model-button")!;
  anchor(panel, invoker, "end");

  fill("context", `${formatNumber(auditWindowTokens)} ${text("tokens")}`);
  fill("runtime", `WASM · ${text("modelRuntimeValue")}`);
  fill("size", formatSize(modelBytes));
}
