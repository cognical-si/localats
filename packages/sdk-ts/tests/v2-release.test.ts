import { readFileSync } from "node:fs";
import { Ajv2020 } from "ajv/dist/2020.js";
import { describe, expect, it } from "vitest";
import { LOCALATS_V1_EXECUTION_PROFILE, V2_PACK_CATALOG } from "../src/catalog/default-catalog.js";
import type { AvailablePack, PackCatalog, PackRuntime } from "../src/catalog/default-catalog.js";
import { resolveModelPack, validatePackCatalog } from "../src/catalog/model-router.js";
import { validateManifest } from "../src/runtime/pack-store.js";

const HEX64 = "a".repeat(64);
const TOK64 = "b".repeat(64);
const EN_JD =
  "We are hiring a senior backend software engineer who has built production APIs with Python, " +
  "PostgreSQL, Docker, and Kubernetes. You will design distributed services, maintain CI/CD pipelines, " +
  "write automated tests, and collaborate with product and infrastructure engineers on our platform.";
const EN_CV =
  "Senior software engineer with six years of experience building distributed backend services and " +
  "production APIs in Python, PostgreSQL, Docker, and Kubernetes. Maintained CI/CD pipelines, wrote " +
  "comprehensive automated tests, and led platform reliability initiatives for engineering teams.";

function makeV2Pack(
  id: string,
  tier: AvailablePack["tier"],
  runtimes: readonly PackRuntime[],
  priority: number,
  ext: ".onnx" | ".safetensors" = ".onnx",
): AvailablePack {
  return {
    status: "available",
    id,
    version: "2.0.0",
    languages: ["en"],
    segments: ["tech"],
    tier,
    priority,
    manifest: {
      schemaVersion: "localats.model.v1",
      id,
      version: "2.0.0",
      filename: `${id}${ext}`,
      bytes: ext === ".onnx" ? 38_000_000 : 2_000_000_000,
      sha256: HEX64,
      tokenizerSha256: TOK64,
      maxTokens: 7999,
      windowMaxTokens: 4096,
      windowOverlapTokens: 256,
      calibration: { temperature: 1.0, classBias: [0, 0, 0, 0] },
      jdOnlyBio: true,
    },
    tokenizerBytes: 1_570_000,
    executionProfile: LOCALATS_V1_EXECUTION_PROFILE,
    capabilities: {
      runtimes,
      languagePairs: [{ job: "en", resume: "en" }],
      pipeline: { pipelineId: "tech-en-v2", rulesetVersion: "2.0.0" },
    },
    downloadBaseUrl: "https://models.localats.com",
  };
}

describe("LocalATS v2 release contracts", () => {
  it("validates v2 manifests across all browser, CPU Pro, and server tiers", () => {
    for (const [id, ext] of [
      ["localats-v2-24m-tech-en", ".onnx"],
      ["localats-v2-68m-tech-en", ".onnx"],
      ["localats-v2-1b-tech-en", ".safetensors"],
    ] as const) {
      const m = validateManifest({
        schemaVersion: "localats.model.v1",
        id,
        version: "2.0.0",
        filename: `${id}${ext}`,
        bytes: 40_000_000,
        sha256: HEX64,
        tokenizerSha256: TOK64,
        maxTokens: 7999,
        windowMaxTokens: 4096,
        windowOverlapTokens: 256,
        calibration: { temperature: 1.0, classBias: [0, 0, 0, 0] },
        jdOnlyBio: true,
        includeNullSlot: true,
        ...(ext === ".safetensors" ? { supportHeadType: "factored" } : {}),
      });
      expect(m.id).toBe(id);
      expect(m.version).toBe("2.0.0");
    }
  });

  it("rejects malformed v2 manifest extensions", () => {
    expect(() => validateManifest({
      schemaVersion: "localats.model.v1",
      id: "localats-v2-24m-tech-en",
      version: "2.0.0",
      filename: "localats-v2-24m-tech-en.onnx",
      bytes: 38_000_000,
      sha256: HEX64,
      maxTokens: 7999,
      calibration: { temperature: 1.0, classBias: [0, 0, 0, 0] },
      includeNullSlot: "yes",
    })).toThrow();
  });

  it("routes v2 browser, CPU Pro, and python-torch server packs cleanly", () => {
    const catalog: PackCatalog = [
      makeV2Pack("localats-v2-24m-tech-en", "browser-24m", ["browser-wasm", "node-cpu", "python-onnx"], 120),
      makeV2Pack("localats-v2-68m-tech-en", "pro-68m", ["node-cpu", "python-onnx"], 110),
      makeV2Pack("localats-v2-1b-tech-en", "server-1b", ["python-torch"], 200, ".safetensors"),
    ];
    validatePackCatalog(catalog);

    const browser = resolveModelPack({ jdText: EN_JD, resumeText: EN_CV, runtime: "browser-wasm", catalog });
    expect(browser.ok).toBe(true);
    if (browser.ok) expect(browser.pack.id).toBe("localats-v2-24m-tech-en");

    const pro = resolveModelPack({
      jdText: EN_JD, resumeText: EN_CV, runtime: "node-cpu",
      model: "localats-v2-68m-tech-en", catalog,
    });
    expect(pro.ok).toBe(true);
    if (pro.ok) expect(pro.pack.id).toBe("localats-v2-68m-tech-en");

    const server = resolveModelPack({ jdText: EN_JD, resumeText: EN_CV, runtime: "python-torch", catalog });
    expect(server.ok).toBe(true);
    if (server.ok) expect(server.pack.id).toBe("localats-v2-1b-tech-en");

    const rejected = resolveModelPack({
      jdText: EN_JD, resumeText: EN_CV, runtime: "browser-wasm",
      model: "localats-v2-1b-tech-en", catalog,
    });
    expect(rejected.ok).toBe(false);
    if (!rejected.ok) expect(rejected.error.code).toBe("UNSUPPORTED_MODEL");
  });

  it("exports a schema-valid frozen V2_PACK_CATALOG with 24M browser hero, 68M CPU Pro, and 1B Server", () => {
    validatePackCatalog(V2_PACK_CATALOG);
    const spec = new URL("../../spec/schema/", import.meta.url);
    const ajv = new Ajv2020({ strictRequired: false, strictTypes: false });
    ajv.addSchema(JSON.parse(readFileSync(new URL("model-manifest-v1.schema.json", spec), "utf8")));
    ajv.addSchema(JSON.parse(readFileSync(new URL("model-catalog-v1.schema.json", spec), "utf8")));
    expect(Boolean(ajv.getSchema("urn:localats:spec:model-catalog-v1")!(V2_PACK_CATALOG))).toBe(true);

    const browser = resolveModelPack({ jdText: EN_JD, resumeText: EN_CV, runtime: "browser-wasm", catalog: V2_PACK_CATALOG });
    expect(browser.ok).toBe(true);
    if (browser.ok) {
      expect(browser.pack.id).toBe("localats-v2-24m-tech-en");
      expect(browser.pack.manifest.bytes + browser.pack.tokenizerBytes).toBeLessThan(40_000_000);
    }

    const server = resolveModelPack({ jdText: EN_JD, resumeText: EN_CV, runtime: "python-torch", catalog: V2_PACK_CATALOG });
    expect(server.ok).toBe(true);
    if (server.ok) expect(server.pack.id).toBe("localats-v2-1b-tech-en");
  });
});
