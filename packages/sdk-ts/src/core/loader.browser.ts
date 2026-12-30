import { CORE_WASM_BYTES, CORE_WASM_SHA256 } from "./integrity.js";

const WASM_MAGIC = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00] as const;

function toHex(buffer: ArrayBuffer): string {
  return Array.from(new Uint8Array(buffer), (b) => b.toString(16).padStart(2, "0")).join("");
}

async function readExactBounded(response: Response, expectedBytes: number): Promise<Uint8Array<ArrayBuffer>> {
  const declared = response.headers.get("Content-Length");
  const encoding = response.headers.get("Content-Encoding");
  const isIdentity = !encoding || encoding.trim().toLowerCase() === "identity";
  if (declared !== null && isIdentity) {
    const parsed = Number(declared);
    if (Number.isFinite(parsed) && parsed !== expectedBytes) {
      throw new Error("LocalATS deterministic WASM core failed size or magic validation");
    }
  }
  if (!response.body) {
    const buffer = await response.arrayBuffer();
    if (buffer.byteLength !== expectedBytes) {
      throw new Error("LocalATS deterministic WASM core failed size or magic validation");
    }
    return new Uint8Array(buffer);
  }
  const reader = response.body.getReader();
  const out = new Uint8Array(expectedBytes);
  let offset = 0;
  let completed = false;
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) {
        completed = true;
        break;
      }
      if (offset + value.byteLength > expectedBytes) {
        throw new Error("LocalATS deterministic WASM core failed size or magic validation");
      }
      out.set(value, offset);
      offset += value.byteLength;
    }
  } finally {
    if (!completed) void reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
  if (offset !== expectedBytes) {
    throw new Error("LocalATS deterministic WASM core failed size or magic validation");
  }
  return out;
}

export async function loadVerifiedCoreWasm(): Promise<Uint8Array> {
  const response = await fetch(new URL("./generated/core_bg.wasm", import.meta.url));
  if (!response.ok) {
    throw new Error(`Failed to fetch LocalATS deterministic WASM core: HTTP ${response.status}`);
  }
  const bytes = await readExactBounded(response, CORE_WASM_BYTES);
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
