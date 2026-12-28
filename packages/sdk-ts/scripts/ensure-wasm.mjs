import { existsSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const sdkTsDir = resolve(here, "..");
const wasmFile = join(sdkTsDir, "src", "core", "generated", "core_bg.wasm");
const integrityFile = join(sdkTsDir, "src", "core", "integrity.ts");
if (!existsSync(wasmFile) || !existsSync(integrityFile)) {
  await import("./build-wasm.mjs");
}
