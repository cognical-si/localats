# LocalATS MCP & CLI

[![npm](https://img.shields.io/npm/v/@cognical/localats-mcp.svg)](https://www.npmjs.com/package/@cognical/localats-mcp)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache_2.0-blue.svg)](https://github.com/cognical-si/localats/blob/main/LICENSE)

Local stdio MCP server and command-line tool for offline, evidence-grounded resume auditing.

`@cognical/localats-mcp` provides:
- **`localats-mcp`**: A read-only local stdio MCP server exposing `audit_resume`, `batch_triage`, `extract_document`, and `model_status`.
- **`localats`**: A command-line tool for installing verified model packs, auditing individual resumes, and triaging folders of candidates offline.

Requires **Node.js 22.13** or newer. All auditing tools run offline and never modify your files.

## Install & Provision a Model

```sh
npm install -g @cognical/localats-mcp

# Download and verify the open 24M browser/CPU model pack (under 40 MB)
localats model install localats-v2-24m-tech-en
localats model-status --offline --json
```

To use an existing flat directory containing `model_manifest.json`, `tokenizer.json`, and the `.onnx` file (for example in an air-gapped setup), pass `--model-dir /path/to/model-pack`. That directory is read-only and implies `--offline`.

## Configure an MCP Client

Replace `/path/to/documents` with the absolute directory you authorize LocalATS to read, then restart your client.

### Claude Desktop, Cursor, Gemini CLI, and LM Studio

```json
{
  "mcpServers": {
    "localats": {
      "command": "localats-mcp",
      "args": ["--allow-dir", "/path/to/documents"]
    }
  }
}
```

### Claude Code

```sh
claude mcp add --transport stdio localats -- localats-mcp --allow-dir /path/to/documents
```

### Codex (`~/.codex/config.toml`)

```toml
[mcp_servers.localats]
command = "localats-mcp"
args = ["--allow-dir", "/path/to/documents"]
```

### VS Code (`.vscode/mcp.json`)

```json
{
  "servers": {
    "localats": {
      "type": "stdio",
      "command": "localats-mcp",
      "args": ["--allow-dir", "/path/to/documents"]
    }
  }
}
```

To point an MCP host at a pre-provisioned flat pack directory instead of the managed cache, add `"--model-dir", "/path/to/model-pack"` to `args`.

## Command-Line Usage

```sh
# Audit a single resume against a job description
localats audit /path/to/documents/resume.pdf /path/to/documents/job.txt --allow-dir /path/to/documents --json

# Include supporting resume quotes in structured output
localats audit /path/to/documents/resume.pdf /path/to/documents/job.txt --allow-dir /path/to/documents --allow-document-text --include-quotes --json

# Triage a folder of resumes against one job
localats triage /path/to/documents/resumes /path/to/documents/job.txt --allow-dir /path/to/documents --top-k 5 --json

# Inspect document extraction diagnostics
localats extract /path/to/documents/resume.pdf --allow-dir /path/to/documents --diagnostics-only --json
```

Options: `--language`, `--segment`, `--model`, `--policy strict|balanced`, `--date YYYY-MM-DD`, and `--allow-fallback` (exploratory segment fallback).

| Command | Exit 0 | Exit 2 | Exit 1 |
| --- | --- | --- | --- |
| `model install` | Verified pack installed | | Error |
| `model-status` | Verified pack ready | Pack missing | Integrity failure or error |
| `audit` | Strong Match | Valid non-strong match | Error |
| `triage` | All scored candidates succeeded (or folder has no supported files) | Partial results with candidate errors | Fatal error or non-empty folder with zero scored candidates |
| `extract` | Extracted successfully | | Error |

## Privacy & File Access Boundaries

- **Deny-by-default filesystem access:** Files cannot be read unless explicitly authorized with `--allow-dir`, with a 25 MiB per-file limit.
- **Quiet by default:** Summaries omit resume text, quotes, and original filenames unless the operator passes `--allow-document-text` and the tool call explicitly requests them.
- **Host data boundary:** LocalATS runs locally on your machine, but if your MCP host uses a cloud LLM, tool results returned to the host may be sent to that provider.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](https://github.com/cognical-si/localats/blob/main/LICENSE).
