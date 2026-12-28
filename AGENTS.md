# AGENTS.md: LocalATS Public Open-Source Browser App, SDKs, MCP Server, CLI & Skill (`localats`)

**Read this file before editing any file in this repository.**

## 1. Public Open-Source Isolation Boundary (HARD RULE)

This repository is the **public Apache-2.0 open-source repository** (`github.com/cognical-si/localats`), containing the browser checker (`apps/browser`), SDKs, local MCP server, CLI, schemas, and skill.
- **NEVER** import, copy, reference, or depend on private training or marketing repositories.
- **NEVER** commit binary weights (`*.onnx`, `*.safetensors`, `*.pt`, `*.bin`), `.env` files, API tokens, raw user/sealed datasets, or local machine filesystem paths.
- **NEVER** include internal evaluation/training sample counts, internal codenames, training recipes, or Unicode em-dashes in public docs/READMEs.

## 2. Architecture & Engineering Standards

- Follow the public architecture contracts in `docs/mcp/ARCHITECTURE.md` and canonical JSON Schemas under `packages/spec/schema/`.
- **Backward-compatible canonical schemas:** Treat `packages/spec/schema/*.schema.json` as versioned contracts; keep TS SDK, Python SDK, MCP server, and `apps/browser/tests/fixtures/webmcp-schemas.json` synchronized whenever an approved schema extension lands.
- **Execution profiles:** Keep `maxTokens: 4096, windowMaxTokens: 4096, windowOverlapTokens: 256, policy: "strict"` (`localats-v2-4096-strict`) consistent across TS SDK, Python SDK, Node MCP, Node CLI, and Browser.
- **DRY, clean OOP, proven libraries first:** Use `@modelcontextprotocol/sdk`, `zod`, `node:util` `parseArgs`, `node:crypto`, `@cognical/localats`, `onnxruntime-node`, `pdfjs-dist`, `fflate`. Use cohesive classes for stateful resources/lifecycles and pure functions for routing, validation, projection, and ranking.
- **Security & performance first:** Deny-by-default `--allow-dir` and `--allow-document-text`, streaming `25 MiB` read caps, pinned SHA-256 verification, dual child-process stdout isolation, single resident ONNX session identity, and fail-closed multi-segment/language routing (`resolveModelPack`).
- **Hosted remote MCP (`mcp.localats.com`) is OUT OF SCOPE.**

## 3. Release & Verification Discipline

- Run full TS build + tests and Python conformance tests before committing:
  - `npm run build && npm test`
  - `PYTHONPATH=packages/sdk-py python3 -m unittest discover -s packages/sdk-py/conformance_tests`
- Never run `npm publish`, `twine upload`, or `git push` without explicit owner GO.
