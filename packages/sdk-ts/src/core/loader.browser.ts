import { CORE_WASM_BYTES, CORE_WASM_SHA256 } from "./integrity.js";

const WASM_MAGIC = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00] as const;

function toHex(buffer: ArrayBuffer): string {
  return Array.from(new Uint8Array(buffer), (b) => b.toString(16).padStart(2, "0")).join("");
}

export async function loadVerifiedCoreWasm(): Promise<Uint8Array> {
  const response = await fetch(new URL("./generated/core_bg.wasm", import.meta.url));
  if (!response.ok) {
    throw new Error(`Failed to fetch LocalATS deterministic WASM core: HTTP ${response.status}`);
  }
  const buffer = await response.arrayBuffer();
  const bytes = new Uint8Array(buffer);
  if (bytes.byteLength !== CORE_WASM_BYTES || bytes.byteLength < 8 ||
      !WASM_MAGIC.every((value, index) => bytes[index] === value)) {
    throw new Error("LocalATS deterministic WASM core failed size or magic validation");
  }
  if (!globalThis.crypto?.subtle) {
    throw new Error("Web Crypto SubtleCrypto is required to verify the LocalATS deterministic WASM core");
  }
  const digest = toHex(await globalThis.crypto.subtle.digest("SHA-256", bytes));
  if (digest !== CORE_WASM_SHA256) {
    throw new Error("LocalATS deterministic WASM core failed SHA-256 integrity verification");
  }
  return bytes;
}
