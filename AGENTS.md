# Contributor & Agent Guidelines

This repository contains the open-source LocalATS browser app (`apps/browser`), SDKs (`packages/sdk-rs`, `packages/sdk-wasm`, `packages/sdk-ts`, `packages/sdk-py`), local stdio MCP server & CLI (`packages/mcp-server`), JSON Schemas (`packages/spec`), and agent skill (`skills/localats`).

## Engineering Invariants

- **Canonical contracts:** Keep `packages/spec/schema/*.schema.json` backward compatible and synchronized across `packages/sdk-rs`, `packages/sdk-ts`, `packages/sdk-py`, `packages/mcp-server`, and `apps/browser/tests/fixtures/webmcp-schemas.json`.
- **Single deterministic core:** Core text normalization, tokenization, timeline parsing, guardrails, and routing live in `packages/sdk-rs` and are compiled to WASM (`packages/sdk-wasm`) and Python (`packages/sdk-py`). Avoid duplicating guardrail logic in JS or Python.
- **Execution profile:** Keep the default execution profile (`maxTokens: 4096`, `windowMaxTokens: 4096`, `windowOverlapTokens: 256`, `policy: "strict"`) aligned across SDKs, CLI, MCP, and browser.
- **Security & privacy:** Preserve deny-by-default `--allow-dir` and `--allow-document-text` boundaries, streaming 25 MiB file caps, pinned SHA-256 model/tokenizer verification, `#![forbid(unsafe_code)]` in `packages/sdk-rs`, and zero network calls during audits.
- **No tracked binaries or secrets:** Never commit model weights (`*.onnx`, `*.safetensors`, `*.pt`, `*.bin`), `.env` files, tokens, or local user paths.

## Verification

Run the test suites before opening a pull request:

```sh
cargo test --manifest-path packages/sdk-rs/Cargo.toml --all-features --locked -- --test-threads=1
cargo clippy --manifest-path packages/sdk-rs/Cargo.toml --all-targets --all-features --locked -- -D warnings
npm run build && npm test
PYTHONPATH=packages/sdk-py python3 -m unittest discover -s packages/sdk-py/conformance_tests
```
