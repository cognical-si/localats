import type { ModelManifest } from "../types.js";
import { V2_PACK_CATALOG } from "../catalog/default-catalog.js";
import type { AvailablePack } from "../catalog/default-catalog.js";

export interface PackSource {
  baseUrl?: string;
  manifest?: ModelManifest;
  bytes?: Uint8Array | ArrayBuffer;
  tokenizerJson?: unknown;
  tokenizerBytes?: Uint8Array | ArrayBuffer;
}
export type Progress = (loaded: number, total: number) => void;
const hashPattern = /^[0-9a-f]{64}$/;
const metadataCache = "localats-v1-pack-metadata";
const weightsCache = "localats-v1-packs";
const runtimeCache = "localats-v1-wasm-runtime";

export class PackLoadError extends Error {
  constructor(readonly code: "MODEL_NOT_READY" | "MODEL_INTEGRITY_FAILED", message: string) {
    super(message);
    this.name = code;
  }
}

export const modelNotReady = () => new PackLoadError(
  "MODEL_NOT_READY", "Open Model and select Download pack.",
);
export const integrityFailed = (message: string) => new PackLoadError("MODEL_INTEGRITY_FAILED", message);

export function requireBrowserCacheController(): void {
  if (!globalThis.navigator?.serviceWorker?.controller) throw modelNotReady();
}

async function cachedResponse(cacheName: string, address: string) {
  return globalThis.caches?.match(address, { cacheName }).catch(() => undefined);
}

const MANIFEST_KEYS = new Set([
  "schemaVersion", "id", "version", "filename", "bytes", "sha256", "tokenizerSha256",
  "maxTokens", "windowMaxTokens", "windowOverlapTokens", "reduce_range",
  "jdOnlyBio", "jdOnlyBioPass", "includeNullSlot", "supportHeadType", "calibration",
]);
const CALIBRATION_KEYS = new Set(["temperature", "classBias"]);

export function validateManifest(raw: unknown): ModelManifest {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    throw new Error("Invalid LocalATS v1 model manifest");
  }
  const record = raw as Record<string, unknown>;
  if (Object.keys(record).some((key) => !MANIFEST_KEYS.has(key))) {
    throw new Error("Invalid LocalATS v1 model manifest");
  }
  const cal = record.calibration;
  if (!cal || typeof cal !== "object" || Array.isArray(cal) ||
      Object.keys(cal as Record<string, unknown>).some((key) => !CALIBRATION_KEYS.has(key))) {
    throw new Error("Invalid LocalATS v1 model manifest");
  }
  const m = raw as ModelManifest;
  if (m.schemaVersion !== "localats.model.v1" || typeof m.id !== "string" || !/^localats-v[12]-[a-z0-9]+(?:-[a-z0-9]+)*$/.test(m.id) ||
      typeof m.version !== "string" || !/^[12]\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$/.test(m.version) ||
      typeof m.filename !== "string" || m.filename !== `${m.id}.onnx` && m.filename !== `${m.id}.safetensors` ||
      typeof m.sha256 !== "string" || !hashPattern.test(m.sha256) ||
      !Number.isSafeInteger(m.bytes) || m.bytes < 1 || !Number.isInteger(m.maxTokens) || m.maxTokens < 8 || m.maxTokens > 7999 ||
      m.tokenizerSha256 !== undefined && (typeof m.tokenizerSha256 !== "string" || !hashPattern.test(m.tokenizerSha256)) ||
      m.windowMaxTokens !== undefined && (!Number.isInteger(m.windowMaxTokens) || m.windowMaxTokens < 8 || m.windowMaxTokens > 7999) ||
      m.windowOverlapTokens !== undefined && (!Number.isInteger(m.windowOverlapTokens) || m.windowOverlapTokens < 0 || m.windowOverlapTokens > 7999) ||
      m.reduce_range !== undefined && typeof m.reduce_range !== "boolean" ||
      m.jdOnlyBioPass !== undefined && typeof m.jdOnlyBioPass !== "boolean" ||
      m.jdOnlyBio !== undefined && typeof m.jdOnlyBio !== "boolean" ||
      record.includeNullSlot !== undefined && typeof record.includeNullSlot !== "boolean" ||
      record.supportHeadType !== undefined && (typeof record.supportHeadType !== "string" || (record.supportHeadType !== "flat" && record.supportHeadType !== "factored")) ||
      !Number.isFinite(m.calibration.temperature) || m.calibration.temperature <= 0 ||
      !Array.isArray(m.calibration.classBias) || m.calibration.classBias.length !== 4 ||
      !m.calibration.classBias.every((value) => Number.isFinite(value) && value >= -0.75 && value <= 0.75)) {
    throw new Error("Invalid LocalATS v1 model manifest");
  }
  return structuredClone(m);
}

export async function sha256(bytes: ArrayBuffer): Promise<string> {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(digest, (byte) => byte.toString(16).padStart(2, "0")).join("");
}
const buffer = (bytes: Uint8Array | ArrayBuffer): ArrayBuffer =>
  bytes instanceof Uint8Array ? new Uint8Array(bytes).buffer : bytes.slice(0);

function url(base: string, filename: string) {
  const root = new URL(base, globalThis.location?.href);
  if (!/^https?:$/.test(root.protocol) || root.username || root.password || root.search || root.hash) {
    throw new Error("Invalid model base URL");
  }
  root.pathname = root.pathname.replace(/\/?$/, "/") + filename;
  return root.href;
}

async function fetchPack(url: string, signal?: AbortSignal) {
  const response = await fetch(url, { credentials: "omit", redirect: "error", cache: "no-store", signal });
  if (!response.ok) throw new Error(`Model pack request failed (${response.status})`);
  return response;
}

const MAX_MANIFEST_BYTES = 1 * 1024 * 1024;
const MAX_TOKENIZER_BYTES = 32 * 1024 * 1024;
const MAX_CACHED_WASM_BYTES = 32 * 1024 * 1024;
const MAX_BROWSER_MODEL_BYTES = 512 * 1024 * 1024;

function verifyReservedCatalogManifest(
  manifest: ModelManifest,
  pinned: ModelManifest | undefined,
): AvailablePack | undefined {
  const reservedIds = new Set<string>(V2_PACK_CATALOG.map((entry) => entry.id));
  const availableMatch = V2_PACK_CATALOG.find(
    (entry): entry is AvailablePack =>
      entry.status === "available" && entry.id === manifest.id && entry.version === manifest.version,
  );
  if (!pinned && reservedIds.has(manifest.id)) {
    if (!availableMatch) {
      throw integrityFailed(`Unrecognized or unpinned version for reserved catalog model ${manifest.id}@${manifest.version}`);
    }
    if (!sameManifest(availableMatch.manifest, manifest)) {
      throw integrityFailed(`Manifest for known model ${manifest.id}@${manifest.version} does not match pinned catalog manifest`);
    }
    return availableMatch;
  }
  if (availableMatch && sameManifest(availableMatch.manifest, manifest)) {
    return availableMatch;
  }
  return undefined;
}

async function readResponseBounded(response: Response, maxBytes: number, label: string, signal?: AbortSignal): Promise<ArrayBuffer> {
  const declared = response.headers.get("Content-Length");
  if (declared !== null) {
    const parsed = Number(declared);
    if (Number.isFinite(parsed) && parsed > maxBytes) {
      throw integrityFailed(`${label} exceeds its size limit`);
    }
  }
  if (!response.body) {
    const raw = await response.arrayBuffer();
    if (raw.byteLength > maxBytes) throw integrityFailed(`${label} exceeds its size limit`);
    return raw;
  }
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  let completed = false;
  try {
    for (;;) {
      signal?.throwIfAborted();
      const { value, done } = await reader.read();
      if (done) {
        completed = true;
        break;
      }
      total += value.byteLength;
      if (total > maxBytes) throw integrityFailed(`${label} exceeds its size limit`);
      chunks.push(value);
    }
  } finally {
    if (!completed) void reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
  const combined = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    combined.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return combined.buffer;
}

async function metadataBytes(base: string, name: string, signal: AbortSignal | undefined,
  verify: (bytes: ArrayBuffer) => Promise<void>, maxBytes: number, expectedHash?: string, cacheOnly = false): Promise<{ bytes: ArrayBuffer; persisted: boolean }> {
  const address = url(base, name);
  if (cacheOnly) {
    const entry = await cachedResponse(metadataCache, address);
    if (!entry) throw modelNotReady();
    const bytes = await readResponseBounded(entry, maxBytes, name, signal);
    try { await verify(bytes); } catch { throw integrityFailed("Invalid cached model metadata"); }
    signal?.throwIfAborted();
    return { bytes, persisted: true };
  }
  const cache = await globalThis.caches?.open(metadataCache).catch(() => undefined);
  const readCache = async (): Promise<ArrayBuffer | undefined> => {
    const cached = await cache?.match(address).catch(() => undefined);
    if (!cached) return undefined;
    try {
      const bytes = await readResponseBounded(cached, maxBytes, name, signal);
      if (expectedHash && await sha256(bytes) !== expectedHash) return undefined;
      await verify(bytes);
      return bytes;
    } catch {
      return undefined;
    }
  };
  if (expectedHash || globalThis.navigator?.onLine === false) {
    const cached = await readCache();
    if (cached) return { bytes: cached, persisted: true };
  }
  try {
    const response = await fetchPack(address, signal);
    const bytes = await readResponseBounded(response, maxBytes, name, signal);
    await verify(bytes);
    let persisted = false;
    if (cache) {
      try {
        await cache.put(address, new Response(bytes, { headers: { "Content-Type": "application/json" } }));
        persisted = true;
      } catch {
        persisted = false;
      }
    }
    return { bytes, persisted };
  } catch (error) {
    signal?.throwIfAborted();
    const fallback = await readCache();
    if (fallback) return { bytes: fallback, persisted: true };
    throw error;
  }
}

function parseManifestBytes(bytes: ArrayBuffer): ModelManifest {
  return validateManifest(JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes)));
}

function parseTokenizerBytes(bytes: ArrayBuffer): unknown {
  return JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
}

function sameManifest(pinned: ModelManifest, cached: ModelManifest) {
  const ordered = (manifest: ModelManifest) => Object.fromEntries(
    Object.entries(manifest).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0),
  );
  const normalize = (manifest: ModelManifest) => ordered({
    ...manifest, calibration: { temperature: manifest.calibration.temperature, classBias: manifest.calibration.classBias },
  });
  return JSON.stringify(normalize(pinned)) === JSON.stringify(normalize(cached));
}

async function loadPackManifestWithStatus(source: PackSource, signal?: AbortSignal, cacheOnly = false): Promise<{ manifest: ModelManifest; persisted: boolean }> {
  const pinned = source.manifest && validateManifest(source.manifest);
  if (pinned && !cacheOnly) return { manifest: pinned, persisted: false };
  if (!source.baseUrl) {
    if (cacheOnly) throw modelNotReady();
    throw new Error("Pass verified model bytes or a model base URL");
  }
  const { bytes, persisted } = await metadataBytes(source.baseUrl, "model_manifest.json", signal, async (raw) => {
    const manifest = parseManifestBytes(raw);
    if (pinned && !sameManifest(pinned, manifest)) {
      if (cacheOnly && manifest.id !== pinned.id) throw modelNotReady();
      throw integrityFailed("Cached manifest differs from the pinned manifest");
    }
    verifyReservedCatalogManifest(manifest, pinned);
  }, MAX_MANIFEST_BYTES, undefined, cacheOnly);
  const manifest = parseManifestBytes(bytes);
  verifyReservedCatalogManifest(manifest, pinned);
  return { manifest, persisted };
}

export async function loadPackManifest(source: PackSource, signal?: AbortSignal, cacheOnly = false) {
  return (await loadPackManifestWithStatus(source, signal, cacheOnly)).manifest;
}

export async function readCachedWasm(address: string, expectedHash?: string) {
  const entry = await cachedResponse(runtimeCache, address);
  if (!entry) throw modelNotReady();
  const bytes = await readResponseBounded(entry, MAX_CACHED_WASM_BYTES, "Cached WASM");
  const digest = expectedHash ?? entry.headers.get("X-LocalATS-SHA256");
  if (!digest || await sha256(bytes) !== digest) throw integrityFailed("Cached WASM SHA-256 mismatch");
  return bytes;
}

export async function cacheWasm(address: string, bytes: ArrayBuffer, expectedHash?: string) {
  const digest = await sha256(bytes);
  if (expectedHash && digest !== expectedHash) throw integrityFailed("WASM SHA-256 mismatch");
  const cache = await globalThis.caches?.open(runtimeCache).catch(() => undefined);
  await cache?.put(address, new Response(bytes, { headers: { "X-LocalATS-SHA256": digest } })).catch(() => undefined);
}

export async function getCachedModelManifest(baseUrl: string, pinnedManifest?: ModelManifest): Promise<ModelManifest | undefined> {
  try {
    const cache = await globalThis.caches?.open("localats-v1-pack-metadata");
    const manifestResponse = pinnedManifest ? undefined : await cache?.match(url(baseUrl, "model_manifest.json"));
    const manifest = validateManifest(
      pinnedManifest ?? parseManifestBytes(await readResponseBounded(manifestResponse!, MAX_MANIFEST_BYTES, "model_manifest.json")),
    );
    const catalogEntry = verifyReservedCatalogManifest(manifest, pinnedManifest);
    if (manifest.bytes > MAX_BROWSER_MODEL_BYTES) return undefined;
    if (manifest.tokenizerSha256) {
      const tokenizerResponse = await cache?.match(url(baseUrl, "tokenizer.json"));
      if (!tokenizerResponse) return undefined;
      const tokLimit = catalogEntry?.tokenizerBytes ?? MAX_TOKENIZER_BYTES;
      const tokenizerBytes = await readResponseBounded(tokenizerResponse, tokLimit, "tokenizer.json");
      if (catalogEntry?.tokenizerBytes !== undefined && tokenizerBytes.byteLength !== catalogEntry.tokenizerBytes) return undefined;
      if (await sha256(tokenizerBytes) !== manifest.tokenizerSha256) return undefined;
      parseTokenizerBytes(tokenizerBytes);
    }
    const key = `${manifest.id}-${manifest.sha256}`;
    const directory = await globalThis.navigator?.storage?.getDirectory?.().catch(() => undefined);
    const file = await directory?.getFileHandle(key).then((handle) => handle.getFile()).catch(() => undefined);
    if (file?.size === manifest.bytes) {
      const bytes = await file.arrayBuffer();
      if (await sha256(bytes) === manifest.sha256) return manifest;
    }
    const packs = await globalThis.caches?.open("localats-v1-packs").catch(() => undefined);
    const entry = await packs?.match(url(baseUrl, key));
    if (!entry) return undefined;
    const bytes = await readResponseBounded(entry, manifest.bytes, manifest.filename);
    if (bytes.byteLength !== manifest.bytes || await sha256(bytes) !== manifest.sha256) return undefined;
    return manifest;
  } catch {
    return undefined;
  }
}

export async function loadPack(source: PackSource, progress?: Progress, signal?: AbortSignal, cacheOnly = false) {
  const { baseUrl } = source;
  signal?.throwIfAborted();
  const manifestResult = await loadPackManifestWithStatus(source, signal, cacheOnly);
  const manifest = manifestResult.manifest;
  const catalogEntry = verifyReservedCatalogManifest(manifest, source.manifest ? validateManifest(source.manifest) : undefined);
  if (manifest.bytes > MAX_BROWSER_MODEL_BYTES) {
    throw integrityFailed("Model size exceeds browser pack limit");
  }
  let manifestPersisted = manifestResult.persisted;
  if (!manifest.filename.endsWith(".onnx")) throw new Error("Expected an ONNX model pack");
  if (cacheOnly && !manifest.tokenizerSha256) throw integrityFailed("Cached manifest has no tokenizer digest");
  const verified = async (bytes: ArrayBuffer) => bytes.byteLength === manifest.bytes && await sha256(bytes) === manifest.sha256;
  const key = `${manifest.id}-${manifest.sha256}`;
  let bytes: ArrayBuffer | undefined;
  let persisted = false;
  if (source.bytes && !cacheOnly) {
    bytes = buffer(source.bytes);
    if (!await verified(bytes)) throw new Error("Model SHA-256 or size mismatch");
  } else if (baseUrl) {
    const dir = await globalThis.navigator?.storage?.getDirectory?.().catch(() => undefined);
    const cache = cacheOnly ? undefined : await globalThis.caches?.open(weightsCache).catch(() => undefined);
    const address = url(baseUrl, key);
    const file = await dir?.getFileHandle(key).then((h) => h.getFile()).catch(() => undefined);
    if (file?.size === manifest.bytes) {
      const candidate = await file.arrayBuffer();
      if (await verified(candidate)) {
        bytes = candidate;
        persisted = true;
      } else if (cacheOnly) throw integrityFailed("Cached model SHA-256 mismatch");
    } else if (file && cacheOnly) {
      throw integrityFailed("Cached model size mismatch");
    }
    if (!bytes) {
      const entry = cacheOnly ? await cachedResponse(weightsCache, address) : await cache?.match(address).catch(() => undefined);
      if (entry) {
        try {
          const candidate = await readResponseBounded(entry, manifest.bytes, manifest.filename, signal);
          if (await verified(candidate)) {
            bytes = candidate;
            persisted = true;
          } else if (cacheOnly) throw integrityFailed("Cached model SHA-256 or size mismatch");
        } catch (error) {
          if (cacheOnly) throw error instanceof PackLoadError ? error : integrityFailed("Cached model SHA-256 or size mismatch");
        }
      }
    }
    if (!bytes && cacheOnly) throw modelNotReady();
    if (!bytes) {
      const response = await fetchPack(url(baseUrl, manifest.filename), signal);
      if (!response.body) throw new Error("Missing model download body");
      const reader = response.body.getReader();
      const chunks = new Uint8Array(manifest.bytes);
      let offset = 0;
      try {
        for (;;) {
          const { value, done } = await reader.read();
          if (done) break;
          if (offset + value.length > chunks.length) throw new Error("Model exceeds its declared size");
          chunks.set(value, offset);
          offset += value.length;
          progress?.(offset, manifest.bytes);
        }
      } finally {
        await reader.cancel().catch(() => undefined);
      }
      if (offset !== chunks.length || !await verified(chunks.buffer)) throw new Error("Model SHA-256 or size mismatch");
      signal?.throwIfAborted();
      bytes = chunks.buffer;
      let durable = false;
      if (dir) {
        let writer: FileSystemWritableFileStream | undefined;
        try {
          writer = await (await dir.getFileHandle(key, { create: true })).createWritable();
          await writer.write(bytes);
          await writer.close();
          durable = true;
        } catch {
          await writer?.abort().catch(() => undefined);
        }
      }
      if (!durable && cache) {
        try {
          await cache.put(address, new Response(bytes));
          durable = true;
        } catch {
          // The active session can still use the verified in-memory bytes.
        }
      }
      persisted = durable;
    } else progress?.(bytes.byteLength, manifest.bytes);
  } else throw new Error("Pass verified model bytes or a model base URL");
  let tokenizerJson = source.tokenizerJson;
  let tokenizerSha256: string;
  let tokenizerPersisted = false;
  if (cacheOnly || source.tokenizerBytes || tokenizerJson === undefined) {
    let data: ArrayBuffer;
    if (source.tokenizerBytes && !cacheOnly) {
      data = buffer(source.tokenizerBytes);
      if (manifest.tokenizerSha256 && await sha256(data) !== manifest.tokenizerSha256) throw new Error("Tokenizer SHA-256 mismatch");
    } else if (baseUrl) {
      const tokLimit = catalogEntry?.tokenizerBytes ?? MAX_TOKENIZER_BYTES;
      const tokResult = await metadataBytes(baseUrl, "tokenizer.json", signal, async (raw) => {
        if (catalogEntry?.tokenizerBytes !== undefined && raw.byteLength !== catalogEntry.tokenizerBytes) {
          throw integrityFailed("Tokenizer size mismatch");
        }
        parseTokenizerBytes(raw);
        if (manifest.tokenizerSha256 && await sha256(raw) !== manifest.tokenizerSha256) throw new Error("Tokenizer SHA-256 mismatch");
      }, tokLimit, manifest.tokenizerSha256, cacheOnly);
      data = tokResult.bytes;
      tokenizerPersisted = tokResult.persisted;
    } else throw new Error("Pass tokenizerJson, tokenizerBytes, or a model base URL");
    tokenizerJson = parseTokenizerBytes(data);
    tokenizerSha256 = manifest.tokenizerSha256 ?? await sha256(data);
  } else if (manifest.tokenizerSha256) {
    throw new Error("Pass tokenizerBytes to verify the tokenizer SHA-256");
  } else {
    tokenizerSha256 = await sha256(new TextEncoder().encode(JSON.stringify(tokenizerJson)).buffer);
  }
  signal?.throwIfAborted();
  if (baseUrl && source.manifest && !cacheOnly) {
    const cache = await globalThis.caches?.open(metadataCache).catch(() => undefined);
    if (cache) {
      try {
        await cache.put(url(baseUrl, "model_manifest.json"), new Response(JSON.stringify(manifest)));
        manifestPersisted = true;
      } catch {
        manifestPersisted = false;
      }
    } else {
      manifestPersisted = false;
    }
  }
  const completePersisted = Boolean(persisted && tokenizerPersisted && manifestPersisted);
  return { bytes: new Uint8Array(bytes), manifest, tokenizerJson, tokenizerSha256, persisted: completePersisted };
}

export type LoadedPack = Awaited<ReturnType<typeof loadPack>>;

const opfsPackPattern = /^localats-v[12]-[a-z0-9]+(?:-[a-z0-9]+)*-[0-9a-f]{64}$/;

/** Best-effort cleanup of older LocalATS model packs and metadata left in OPFS or CacheStorage
 * after a newer pack has been verified and durably saved. Never throws. */
export async function pruneStaleBrowserPacks(keepBaseUrl: string, keepManifest: ModelManifest): Promise<void> {
  const keepKey = `${keepManifest.id}-${keepManifest.sha256}`;
  let keepWeightUrl: string | undefined;
  let keepManifestUrl: string | undefined;
  let keepTokenizerUrl: string | undefined;
  try {
    keepWeightUrl = url(keepBaseUrl, keepKey);
    keepManifestUrl = url(keepBaseUrl, "model_manifest.json");
    keepTokenizerUrl = url(keepBaseUrl, "tokenizer.json");
  } catch {
    return;
  }

  const dir = await globalThis.navigator?.storage?.getDirectory?.().catch(() => undefined);
  const iterable = dir as (FileSystemDirectoryHandle & {
    keys?: () => AsyncIterableIterator<string>;
  }) | undefined;
  if (dir && typeof iterable?.keys === "function") {
    try {
      const stale: string[] = [];
      for await (const name of iterable.keys()) {
        if (name !== keepKey && opfsPackPattern.test(name)) stale.push(name);
      }
      await Promise.all(stale.map((name) => dir.removeEntry(name).catch(() => undefined)));
    } catch {
      // Ignore storage iteration failures on unsupported browsers.
    }
  }

  if (globalThis.caches) {
    try {
      const packs = await globalThis.caches.open(weightsCache);
      const requests = await packs.keys();
      await Promise.all(
        requests
          .filter((request) => request.url !== keepWeightUrl)
          .map((request) => packs.delete(request).catch(() => undefined)),
      );
    } catch {
      // Ignore CacheStorage cleanup errors.
    }
    try {
      const metadata = await globalThis.caches.open(metadataCache);
      const requests = await metadata.keys();
      await Promise.all(
        requests
          .filter((request) => request.url !== keepManifestUrl && request.url !== keepTokenizerUrl)
          .map((request) => metadata.delete(request).catch(() => undefined)),
      );
    } catch {
      // Ignore CacheStorage cleanup errors.
    }
  }
}
