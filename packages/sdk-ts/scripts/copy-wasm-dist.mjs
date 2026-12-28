import { createHash } from "node:crypto";
import { cpSync, mkdirSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const sdkTsDir = resolve(here, "..");
const srcGen = join(sdkTsDir, "src", "core", "generated");
const distGen = join(sdkTsDir, "dist", "core", "generated");
const integrityTs = readFileSync(join(sdkTsDir, "src", "core", "integrity.ts"), "utf8");

const shaMatch = /CORE_WASM_SHA256 = "([0-9a-f]{64})"/.exec(integrityTs);
const bytesMatch = /CORE_WASM_BYTES = (\d+)/.exec(integrityTs);
if (!shaMatch || !bytesMatch) {
  throw new Error("Missing CORE_WASM_SHA256 / CORE_WASM_BYTES in src/core/integrity.ts");
}

mkdirSync(distGen, { recursive: true });
for (const file of ["core.js", "core.d.ts", "core_bg.wasm", "core_bg.wasm.d.ts"]) {
  cpSync(join(srcGen, file), join(distGen, file));
}

const copied = readFileSync(join(distGen, "core_bg.wasm"));
const actualSha = createHash("sha256").update(copied).digest("hex");
if (copied.byteLength !== Number(bytesMatch[1]) || actualSha !== shaMatch[1]) {
  throw new Error(`core_bg.wasm integrity mismatch after copy: expected ${shaMatch[1]}, got ${actualSha}`);
}
