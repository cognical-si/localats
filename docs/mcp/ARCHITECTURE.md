# LocalATS Architecture (Browser App, SDKs, Local MCP & WebMCP)

This document describes the public architecture of `github.com/cognical-si/localats` across the TypeScript SDK, Python SDK, local stdio MCP server/CLI, and offline browser application (`app.localats.com`).

## 1. Public Lineup & Execution Profiles

| Tier | Model ID | Runtime | License | Default Profile |
|---|---|---|---|---|
| Open Browser | `localats-v2-24m-tech-en` | `browser-wasm`, `node-cpu`, `python-onnx` | Apache-2.0 | `localats-v2-4096-strict` |
| Commercial CPU Pro | `localats-v2-68m-tech-en` | `node-cpu`, `python-onnx` | CC BY-NC 4.0 / Commercial | `localats-v2-4096-strict` |
| Commercial Server Flagship | `localats-v2-1b-tech-en` | `python-torch` | CC BY-NC 4.0 / Commercial | `localats-v2-7999-strict` |
| Archived Browser (v1.1) | `localats-v1-32m-tech-en` | `browser-wasm`, `node-cpu`, `python-onnx` | Apache-2.0 | `localats-v1-4096-strict` |

All model packs are resolved through the shared deterministic router (`resolveModelPack` / `resolve_model_pack`) with fail-closed language and segment routing (`allow_fallback: false` by default).

## 2. Packages & Applications

- `packages/spec/`: Canonical JSON Schemas (`audit-report-v1`, `model-manifest-v1`, `model-catalog-v1`, `tool-audit-v1`, `tool-error-v1`, `tool-model-status-v1`, `tool-triage-v1`, `tool-extract-v1`) and cross-runtime conformance fixtures.
- `packages/sdk-rs/` (`localats`): Canonical Rust audit engine, guardrails, timeline/date/JD parsers, tokenizer, DOCX extractor, ONNX backend, and `localats-rs` CLI.
- `packages/sdk-wasm/`: Internal WebAssembly (`wasm-bindgen`) bridge compiling `packages/sdk-rs` for `@cognical/localats`.
- `packages/sdk-ts/` (`@cognical/localats`): TypeScript SDK for Node CPU (`onnxruntime-node`) and Browser WASM (`onnxruntime-web`), document ingestion (`pdfjs-dist`, `fflate`), catalog routing, and bundled deterministic WASM core.
- `packages/sdk-py/` (`localats`): Python SDK (`onnxruntime` and PyTorch `safetensors` backends), PyO3 native core bindings (`maturin`), and `localats-py` CLI.
- `packages/mcp-server/` (`@cognical/localats-mcp`): Offline local stdio MCP server (`localats-mcp`) and Node CLI (`localats`), with dual child-process isolation (parser worker + inference worker), explicit `--allow-dir` and `--allow-document-text` grants, `25 MiB` read caps, and pinned SHA-256 verification.
- `apps/browser/` (`@cognical/localats-browser`): Zero-upload offline PWA on `app.localats.com` with Web Worker WASM inference, OPFS/Cache Storage pack persistence, and both Imperative (`document.modelContext ?? navigator.modelContext`) and Declarative (`<form toolname="audit_resume_form">`) WebMCP support.
- `skills/localats/`: Portable agent skill definition for invoking LocalATS locally.

## 3. Security & Privacy Contracts

1. **Deny-by-default file & text access:** Local MCP/CLI requires explicit `--allow-dir` for file access and `--allow-document-text` for source quotes, extracted text, or original filenames.
2. **Summary-only Browser WebMCP:** Browser WebMCP tools (`audit_resume`, `get_current_report`, `get_model_status`, `load_sample_audit`, and declarative `audit_resume_form`) return structured coverage summaries (`privacyApplied: true`), enforce top-level secure contexts, isolate human drafts (`CONFLICT_HUMAN_WORK`), and operate strictly cache-only without agent-triggered network downloads.
3. **Pinned integrity verification:** Every model weight file, tokenizer, and browser WASM runtime is verified against pinned SHA-256 digests before execution.
4. **Local-only execution:** Hosted remote MCP servers are out of scope; all inference runs on the user's or operator's own hardware.
