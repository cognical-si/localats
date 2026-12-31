# @cognical/localats

[![npm](https://img.shields.io/npm/v/@cognical/localats.svg)](https://www.npmjs.com/package/@cognical/localats)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache_2.0-blue.svg)](https://github.com/cognical-si/localats/blob/main/LICENSE)

Offline, evidence-grounded resume-to-job-description auditing for Node.js and the browser.

`@cognical/localats` compares a resume against a job description requirement by requirement, returning weighted coverage scores, timeline checks, and quoted evidence spans from the resume. All parsing, verification, and inference run locally on your device.

## Installation

`@cognical/localats` is published as an ES module (`"type": "module"`).

For **Node.js** (22.13+):

```sh
npm install @cognical/localats onnxruntime-node@1.22.0
```

For TypeScript in Node.js, install `@types/node`. To extract text from PDF files with `@cognical/localats/ingest`, also install the optional peer dependency `pdfjs-dist`.

For the **Browser**:

```sh
npm install @cognical/localats onnxruntime-web@1.22.0
```

## Quick Start (Node.js)

Run inside an ESM file (`.mjs` or a package with `"type": "module"`):

```ts
import { readFile } from "node:fs/promises";
import { createLocalATS } from "@cognical/localats";
import { V2_PACK_CATALOG, type AvailablePack } from "@cognical/localats/catalog";

const pack = V2_PACK_CATALOG.find(
  (entry): entry is AvailablePack =>
    entry.status === "available" && entry.id === "localats-v2-24m-tech-en",
)!;

const client = await createLocalATS({
  runtime: "node",
  model: {
    baseUrl: `${pack.downloadBaseUrl}/${pack.id}`,
    manifest: pack.manifest,
  },
});

const report = await client.audit({
  resume: await readFile("resume.txt", "utf8"),
  jobDescription: await readFile("job.txt", "utf8"),
  evaluationDate: "2026-12-31",
});

console.log(report.score.matchScore, report.score.verdict);
for (const { label, text, evidenceSpans } of report.findings) {
  console.log(label, text, evidenceSpans[0]?.quote ?? "");
}

await client.dispose();
```

## Browser Usage

Use `@cognical/localats/browser` to run model verification, PDF/DOCX extraction, and ONNX WASM inference inside a dedicated Web Worker.

Host the three pack files (`localats-v2-24m-tech-en.onnx`, `tokenizer.json`, `model_manifest.json`) on your own origin or serve them through a same-origin proxy (the official CDN restricts browser CORS to `https://app.localats.com`).

```ts
import { openBrowserWorker } from "@cognical/localats/browser";
import {
  LOCALATS_V2_EXECUTION_PROFILE,
  V2_PACK_CATALOG,
  type AvailablePack,
} from "@cognical/localats/catalog";

const pack = V2_PACK_CATALOG.find(
  (entry): entry is AvailablePack =>
    entry.status === "available" && entry.id === "localats-v2-24m-tech-en",
)!;

const resume = "Senior Backend Engineer (2020 - 2025)\nBuilt TypeScript and PostgreSQL services.";
const jobDescription = "Required:\n- 3+ years of TypeScript experience\n- PostgreSQL experience";

const worker = openBrowserWorker();
await worker.load({
  runtime: "wasm",
  model: {
    baseUrl: `/models/${pack.id}`,
    manifest: pack.manifest,
  },
  maxTokens: LOCALATS_V2_EXECUTION_PROFILE.maxTokens,
  windowMaxTokens: LOCALATS_V2_EXECUTION_PROFILE.windowMaxTokens,
  windowOverlapTokens: LOCALATS_V2_EXECUTION_PROFILE.windowOverlapTokens,
  policy: LOCALATS_V2_EXECUTION_PROFILE.policy,
});

const report = await worker.audit({
  resume,
  jobDescription,
  evaluationDate: "2026-12-31",
});

console.log(report.score.matchScore, report.score.verdict);
await worker.dispose();
```

## Package Entry Points

| Entry point | Purpose |
| --- | --- |
| `@cognical/localats` | Main SDK (`createLocalATS`, types, normalization, scoring). |
| `@cognical/localats/node` | Node.js CPU runtime helpers. |
| `@cognical/localats/browser` | Dedicated Web Worker client and browser cache/integrity helpers. |
| `@cognical/localats/worker` | Bundler entrypoint for the dedicated browser inference Web Worker. |
| `@cognical/localats/catalog` | Pinned model catalog (`V2_PACK_CATALOG`) and language/segment routing. |
| `@cognical/localats/ingest` | Local PDF, DOCX, and plain-text document extraction. |
| `@cognical/localats/rules` | Deterministic rule-based preview helpers. |

## Privacy & Models

- Documents never leave your process or browser tab.
- Model weights and tokenizers are verified against pinned SHA-256 checksums and exact byte sizes before inference.
- See [localats.com](https://localats.com/) and [localats.com/benchmarks/](https://localats.com/benchmarks/) for benchmarks and model licenses.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](https://github.com/cognical-si/localats/blob/main/LICENSE).
