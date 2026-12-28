import init, * as wasm from "./generated/core.js";
import { loadVerifiedCoreWasm } from "#core-loader";

const wasmBytes = await loadVerifiedCoreWasm();
await init({ module_or_path: wasmBytes });

export { wasm };
export type {
  WasmAuditSession,
  WasmExtractJobSession,
  WasmPreparedJob,
  WasmTokenizer,
} from "./generated/core.js";
