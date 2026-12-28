import { wasm, type WasmTokenizer } from "../core/bindings.js";

export interface BpeToken {
  id: number;
  /** Exact original input substring covered by this token (`text.slice(charStart, charEnd)`). */
  text: string;
  charStart: number;
  charEnd: number;
  byteStart: number;
  byteEnd: number;
}

export interface PreToken {
  text: string;
  charStart: number;
  charEnd: number;
}

export const DEFAULT_CLS_TOKEN_ID = 50281;
export const DEFAULT_SEP_TOKEN_ID = 50282;

const PRETOKENIZE_RE =
  /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\p{White_Space}\p{L}\p{N}]+|\p{White_Space}+(?![^\p{White_Space}])|\p{White_Space}+/gu;

let cachedByteMap: Record<number, string> | null = null;

/** GPT-2/GPT-NeoX `bytes_to_unicode()` mapping for UTF-8 bytes 0..255. */
export function bytesToUnicode(): Record<number, string> {
  if (cachedByteMap) return cachedByteMap;
  const bs: number[] = [];
  for (let i = 33; i <= 126; i += 1) bs.push(i);
  for (let i = 161; i <= 172; i += 1) bs.push(i);
  for (let i = 174; i <= 255; i += 1) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b += 1) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n += 1;
    }
  }
  const map: Record<number, string> = {};
  for (let i = 0; i < bs.length; i += 1) {
    map[bs[i]] = String.fromCharCode(cs[i]);
  }
  cachedByteMap = map;
  return map;
}

/** Standard ByteLevel regex pre-tokenization with original character offsets. */
export function preTokenizeByteLevel(text: string): PreToken[] {
  const source = String(text ?? "");
  if (!source) return [];
  const re = new RegExp(PRETOKENIZE_RE.source, PRETOKENIZE_RE.flags);
  const out: PreToken[] = [];
  let match: RegExpExecArray | null;
  while ((match = re.exec(source)) !== null) {
    if (!match[0]) {
      re.lastIndex += 1;
      continue;
    }
    out.push({
      text: match[0],
      charStart: match.index,
      charEnd: match.index + match[0].length,
    });
  }
  return out;
}

export const WASM_TOKENIZER = Symbol("localats.wasmTokenizer");

const tokenizerRegistry = typeof FinalizationRegistry !== "undefined"
  ? new FinalizationRegistry<WasmTokenizer>((handle) => {
    try { handle.free(); } catch { /* already freed */ }
  })
  : undefined;

export class ByteLevelBpeTokenizer {
  private inner: WasmTokenizer | undefined;
  readonly clsTokenId: number;
  readonly sepTokenId: number;
  readonly vocabSize: number;
  readonly unkTokenId: number;
  readonly addPrefixSpace: boolean;

  constructor(raw: unknown) {
    const json = typeof raw === "string" ? raw : JSON.stringify(raw);
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
      if (typeof raw !== "string") throw new Error("tokenizer.json must be a JSON object");
    }
    const handle = new wasm.WasmTokenizer(json);
    this.inner = handle;
    tokenizerRegistry?.register(this, handle, this);
    this.clsTokenId = handle.cls_id();
    this.sepTokenId = handle.sep_id();
    this.unkTokenId = handle.unk_id();
    this.vocabSize = handle.vocab_size();
    this.addPrefixSpace = handle.add_prefix_space();
  }

  get clsId(): number {
    return this.clsTokenId;
  }

  get sepId(): number {
    return this.sepTokenId;
  }

  /** @internal Access the resident WASM tokenizer handle without re-parsing. */
  [WASM_TOKENIZER](): WasmTokenizer {
    if (!this.inner) throw new Error("ByteLevelBpeTokenizer has been disposed");
    return this.inner;
  }

  encodeWithOffsets(source: string): BpeToken[] {
    return JSON.parse(this[WASM_TOKENIZER]().tokenize_json(source)) as BpeToken[];
  }

  encode(text: string): number[] {
    return Array.from(this[WASM_TOKENIZER]().encode(text));
  }

  dispose(): void {
    const handle = this.inner;
    if (!handle) return;
    this.inner = undefined;
    tokenizerRegistry?.unregister(this);
    handle.free();
  }
}

export function createByteLevelBpeTokenizer(raw: unknown): ByteLevelBpeTokenizer {
  return new ByteLevelBpeTokenizer(raw);
}
