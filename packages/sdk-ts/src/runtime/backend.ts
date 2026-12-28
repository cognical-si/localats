import type { ModelInfo, ModelManifest } from "../types.js";
import type { ByteLevelBpeTokenizer } from "../tokenizer/bpe-tokenizer.js";

export interface ReaderInput {
  inputIds: number[];
  resumeStart: number;
  membership: number[][];
}
export interface ReaderOutput {
  bio: number[][];
  support: number[][];
  evidence: number[][];
  /** Optional per-requirement null-evidence probability from a v2 model head. */
  nullEvidenceProbability?: number[];
  /** Alias accepted for forward-compatible model heads. */
  nullEvidenceProb?: number[];
  /** Optional per-requirement null-evidence logits from a v2 model head. */
  evidenceNullLogits?: number[];
  /** Alias accepted for forward-compatible model heads. */
  nullEvidenceLogits?: number[];
  /** ONNX-style snake_case aliases accepted from forward-compatible backends. */
  null_evidence_prob?: number[];
  evidence_null_logits?: number[];
}
export interface ReaderBackend {
  load(signal?: AbortSignal): Promise<void>;
  score(input: ReaderInput, signal?: AbortSignal): Promise<ReaderOutput>;
  dispose(): Promise<void>;
  getInfo(): ModelInfo;
  readonly tokenizer: ByteLevelBpeTokenizer;
  readonly maxTokens: number;
  readonly windowMaxTokens?: number;
  readonly windowOverlapTokens?: number;
  readonly persisted?: boolean;
  /** The BIO logits are independent of the requirement membership masks. */
  readonly independentBio?: boolean;
  /** Optional backend capability flag to opt into JD-only BIO extraction. */
  readonly jdOnlyBio?: boolean;
  /** Alias accepted for v2 backends. */
  readonly jdOnlyBioPass?: boolean;
  /** Alias accepted for v2 backends. */
  readonly supportsJdOnlyBio?: boolean;
  readonly calibration: ModelManifest["calibration"];
}
