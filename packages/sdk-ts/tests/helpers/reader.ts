import { ByteLevelBpeTokenizer } from "../../src/index.js";
import type { ModelInfo, ModelManifest, ReaderBackend, ReaderInput } from "../../src/index.js";

export const calibration: ModelManifest["calibration"] = { temperature: 1, classBias: [0, 0, 0, 0] };
export interface MockReaderOptions {
  supportLogits?: number[];
  evidenceNullMode?: "none" | "n_plus_one" | "aux_probability" | "aux_logit";
  nullLogit?: number;
  nullProbability?: number;
}
export class MockReader implements ReaderBackend {
  readonly calibration = calibration;
  readonly maxTokens: number = 256;
  readonly calls: ReaderInput[] = [];
  constructor(readonly tokenizer: ByteLevelBpeTokenizer, private readonly options: MockReaderOptions = {}) {}
  async load() {}
  async dispose() {}
  async score(request: ReaderInput) {
    this.calls.push(request);
    const mode = this.options.evidenceNullMode ?? "none";
    const evidence = request.membership.map(() => {
      const row = request.inputIds.map(() => 0);
      if (mode === "n_plus_one") row.push(this.options.nullLogit ?? 0);
      return row;
    });
    return {
      bio: request.inputIds.map(() => [1, 0, 0, 0, 0]),
      support: request.membership.map(() => [...(this.options.supportLogits ?? [8, 0, 0, 0])]),
      evidence,
      ...(mode === "aux_probability"
        ? { nullEvidenceProbability: request.membership.map(() => this.options.nullProbability ?? 0.99) }
        : mode === "aux_logit"
          ? { evidenceNullLogits: request.membership.map(() => this.options.nullLogit ?? 100) } : {}),
    };
  }
  getInfo(): ModelInfo {
    return { id: "localats-v1-fixture", version: "1.0.0", backend: "mock", runtime: "test", sha256: "0".repeat(64) };
  }
}
