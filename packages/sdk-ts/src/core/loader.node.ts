import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { CORE_WASM_BYTES, CORE_WASM_SHA256 } from "./integrity.js";

const WASM_MAGIC = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00] as const;

export async function loadVerifiedCoreWasm(): Promise<Uint8Array> {
  const bytes = new Uint8Array(await readFile(new URL("./generated/core_bg.wasm", import.meta.url)));
  if (bytes.byteLength !== CORE_WASM_BYTES || bytes.byteLength < 8 ||
      !WASM_MAGIC.every((value, index) => bytes[index] === value)) {
    throw new Error("LocalATS deterministic WASM core failed size or magic validation");
  }
  const digest = createHash("sha256").update(bytes).digest("hex");
  if (digest !== CORE_WASM_SHA256) {
    throw new Error("LocalATS deterministic WASM core failed SHA-256 integrity verification");
  }
  return bytes;
}
