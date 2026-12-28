import type { ModelManifest, Policy } from "../types.js";

export interface ExecutionProfile {
  readonly id: string;
  readonly maxTokens: number;
  readonly windowMaxTokens: number;
  readonly windowOverlapTokens: number;
  readonly policy: Policy;
}
export interface LanguagePair { readonly job: string; readonly resume: string }
export interface PipelineBinding { readonly pipelineId: string; readonly rulesetVersion: string }
export type PackRuntime = "browser-wasm" | "node-cpu" | "python-onnx" | "python-torch";
export interface PackCapabilities {
  readonly runtimes: readonly PackRuntime[];
  readonly languagePairs: readonly LanguagePair[];
  readonly pipeline: PipelineBinding;
}
interface PackDescriptor {
  readonly id: string;
  readonly languages: readonly string[];
  readonly segments: readonly string[];
  readonly tier: "browser-24m" | "browser-32m" | "pro-68m" | "server-1b";
  readonly priority: number;
}
export interface PlannedPack extends PackDescriptor { readonly status: "planned" }
export interface AvailablePack extends PackDescriptor {
  readonly status: "available";
  readonly version: string;
  readonly manifest: ModelManifest & { tokenizerSha256: string };
  readonly tokenizerBytes: number;
  readonly configSha256?: string;
  readonly configBytes?: number;
  readonly executionProfile: ExecutionProfile;
  readonly capabilities: PackCapabilities;
  readonly downloadBaseUrl?: string;
}
export type CatalogEntry = AvailablePack | PlannedPack;
export type PackCatalog = readonly CatalogEntry[];

export const LOCALATS_V1_EXECUTION_PROFILE = Object.freeze({
  id: "localats-v1-4096-strict", maxTokens: 4096, windowMaxTokens: 4096,
  windowOverlapTokens: 256, policy: "strict",
} as const);
export const LOCALATS_V2_EXECUTION_PROFILE = Object.freeze({
  id: "localats-v2-4096-strict", maxTokens: 4096, windowMaxTokens: 4096,
  windowOverlapTokens: 256, policy: "strict",
} as const);
export const LOCALATS_V2_SERVER_EXECUTION_PROFILE = Object.freeze({
  id: "localats-v2-7999-strict", maxTokens: 7999, windowMaxTokens: 4096,
  windowOverlapTokens: 256, policy: "strict",
} as const);
export const SUPPORTED_PIPELINES = Object.freeze(["tech-en-v1", "tech-en-v2"] as const);
const EUROPEAN = ["de", "es", "fr", "it", "nl", "pt"];

export function executionProfileId(max: number, window: number, overlap: number, policy: Policy, modelVersion?: string): string {
  const isV2 = modelVersion?.startsWith("2.") ?? false;
  const qualified = isV2 ? LOCALATS_V2_EXECUTION_PROFILE : LOCALATS_V1_EXECUTION_PROFILE;
  const prefix = isV2 ? "localats-v2" : "localats-v1";
  return max === qualified.maxTokens && window === qualified.windowMaxTokens
    && overlap === qualified.windowOverlapTokens && policy === qualified.policy
    ? qualified.id : `${prefix}-${max}-${window}-${overlap}-${policy}`;
}

function freezeCatalog<T>(value: T): T {
  if (value && typeof value === "object") {
    Object.values(value).forEach(freezeCatalog);
    Object.freeze(value);
  }
  return value;
}

export const V1_PACK_CATALOG: PackCatalog = freezeCatalog([
  {
    status: "available", id: "localats-v1-32m-tech-en", version: "1.1.0", languages: ["en"],
    segments: ["tech"], tier: "browser-32m", priority: 100,
    manifest: {
      schemaVersion: "localats.model.v1", id: "localats-v1-32m-tech-en", version: "1.1.0",
      filename: "localats-v1-32m-tech-en.onnx", bytes: 46292122,
      sha256: "04752fe28e4cd5cc664b09fab98c4834db72491efd7054f29cd636ec1ef7a26c",
      tokenizerSha256: "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30",
      maxTokens: 7999, windowMaxTokens: 4096, windowOverlapTokens: 256,
      calibration: { temperature: 1.2531802920794555, classBias: [0, 0, 0, 0] },
    },
    tokenizerBytes: 3583228, executionProfile: LOCALATS_V1_EXECUTION_PROFILE,
    capabilities: {
      runtimes: ["browser-wasm", "node-cpu", "python-onnx"],
      languagePairs: [{ job: "en", resume: "en" }],
      pipeline: { pipelineId: "tech-en-v1", rulesetVersion: "1.1.3" },
    },
    downloadBaseUrl: "https://models.localats.com",
  },
  ...["tech", "legal", "marketing"].flatMap((segment): PlannedPack[] =>
    (segment === "tech" ? ["eu"] : ["en", "eu"]).map((region) => ({
      status: "planned", id: `${segment}-${region}`, languages: region === "en" ? ["en"] : EUROPEAN,
      segments: [segment], tier: "browser-32m", priority: 0,
    }))),
] satisfies CatalogEntry[]);

export const V2_PACK_CATALOG: PackCatalog = freezeCatalog([
  {
    status: "available", id: "localats-v2-24m-tech-en", version: "2.0.0", languages: ["en"],
    segments: ["tech"], tier: "browser-24m", priority: 200,
    manifest: {
      schemaVersion: "localats.model.v1", id: "localats-v2-24m-tech-en", version: "2.0.0",
      filename: "localats-v2-24m-tech-en.onnx", bytes: 37070972,
      sha256: "bc3d8901b4781939fa313f53d8873d8d158fccb406b556d4159308ace7e92ca8",
      tokenizerSha256: "f64652c0d4292921662f8a34068ed38c9db4a8e78daae667eaff88a30494ef8b",
      maxTokens: 7999, windowMaxTokens: 4096, windowOverlapTokens: 256,
      calibration: { temperature: 1.0, classBias: [-0.75, 0, 0, 0] },
      jdOnlyBio: true, includeNullSlot: true,
    },
    tokenizerBytes: 1571945, executionProfile: LOCALATS_V2_EXECUTION_PROFILE,
    capabilities: {
      runtimes: ["browser-wasm", "node-cpu", "python-onnx"],
      languagePairs: [{ job: "en", resume: "en" }],
      pipeline: { pipelineId: "tech-en-v2", rulesetVersion: "2.0.0" },
    },
    downloadBaseUrl: "https://models.localats.com",
  },
  {
    status: "available", id: "localats-v2-68m-tech-en", version: "2.0.0", languages: ["en"],
    segments: ["tech"], tier: "pro-68m", priority: 180,
    manifest: {
      schemaVersion: "localats.model.v1", id: "localats-v2-68m-tech-en", version: "2.0.0",
      filename: "localats-v2-68m-tech-en.onnx", bytes: 113974595,
      sha256: "b66775d2a15ad4430eb5120c177af74755f5350cb27a695f2f538e44a89d64b8",
      tokenizerSha256: "f64652c0d4292921662f8a34068ed38c9db4a8e78daae667eaff88a30494ef8b",
      maxTokens: 7999, windowMaxTokens: 4096, windowOverlapTokens: 256,
      calibration: { temperature: 1.0, classBias: [-0.75, 0, 0, 0] },
      jdOnlyBio: true, includeNullSlot: true,
    },
    tokenizerBytes: 1571945, executionProfile: LOCALATS_V2_EXECUTION_PROFILE,
    capabilities: {
      runtimes: ["node-cpu", "python-onnx"],
      languagePairs: [{ job: "en", resume: "en" }],
      pipeline: { pipelineId: "tech-en-v2", rulesetVersion: "2.0.0" },
    },
  },
  {
    status: "available", id: "localats-v2-1b-tech-en", version: "2.0.0", languages: ["en"],
    segments: ["tech"], tier: "server-1b", priority: 210,
    manifest: {
      schemaVersion: "localats.model.v1", id: "localats-v2-1b-tech-en", version: "2.0.0",
      filename: "localats-v2-1b-tech-en.safetensors", bytes: 2072663368,
      sha256: "a70617c6beffd0874da8a5a7a47af0e8c75d9786125755295714f8749ea61ba7",
      tokenizerSha256: "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30",
      maxTokens: 7999, windowMaxTokens: 4096, windowOverlapTokens: 256,
      calibration: { temperature: 1.0, classBias: [-0.05, 0, 0.05, 0] },
      jdOnlyBio: true, includeNullSlot: true, supportHeadType: "factored",
    },
    tokenizerBytes: 3583228,
    configSha256: "f407a00298188ba3ca4ba86cc31fd20d8264197930a6266d7ef948b88b793b6f",
    configBytes: 2290,
    executionProfile: LOCALATS_V2_SERVER_EXECUTION_PROFILE,
    capabilities: {
      runtimes: ["python-torch"],
      languagePairs: [{ job: "en", resume: "en" }],
      pipeline: { pipelineId: "tech-en-v2", rulesetVersion: "2.0.0" },
    },
  },
  ...V1_PACK_CATALOG,
] satisfies CatalogEntry[]);

export const DEFAULT_PACK_CATALOG: PackCatalog = V2_PACK_CATALOG;
