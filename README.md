<div align="center">

<p>
<a href="https://localats.com/">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/hero-dark.webp">
  <img src=".github/assets/hero-light.webp" alt="LocalATS. See how your résumé matches the job, line by line. A résumé with one line highlighted, and its match report: 88%, strong match.">
</picture>
</a>
</p>

**Private · Local · Instant**

<a href="https://app.localats.com/"><img src=".github/assets/open-app.png" alt="Open the app" height="48"></a>&nbsp;
<a href="https://huggingface.co/cognical/localats-v2-24m-tech-en"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/view-model-dark.png"><img src=".github/assets/view-model-light.png" alt="See our model on Hugging Face" height="48"></picture></a>

[![npm](https://img.shields.io/npm/v/@cognical/localats?label=npm&color=4248e2)](https://www.npmjs.com/package/@cognical/localats)
[![PyPI](https://img.shields.io/pypi/v/localats?label=PyPI&color=4248e2)](https://pypi.org/project/localats/)
[![crates.io](https://img.shields.io/crates/v/localats?label=crates.io&color=4248e2)](https://crates.io/crates/localats)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache_2.0-4248e2)](LICENSE)

[Quick start](#quick-start) · [AI assistants](#use-it-with-your-ai-assistant) · [TypeScript](#typescript) · [Python](#python) · [Rust](#rust) · [Models](#models) · [Privacy](#privacy)

</div>

<br>

LocalATS checks a résumé against a job description, one requirement at a time. You get a score, the résumé lines behind it, and a short list of what's missing.

It runs on your own device, with a model we built for this one job. There's no account, no API key and nothing to upload.

## How it works

1. **It reads the job.** Each requirement is pulled out and marked as required or preferred.
2. **It looks for evidence.** The model finds résumé lines that support each requirement, even when the wording is different.
3. **It shows its work.** Every supported requirement points back to the résumé, so you can check the result yourself.

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/evidence-desk-dark.webp">
  <img src=".github/assets/evidence-desk-light.webp" alt="The LocalATS app with a requirement about building LLM applications open, and the two résumé lines that support it highlighted in green">
</picture>
</p>

Here the job asks for hands-on experience building LLM applications. LocalATS found it on lines 17 and 18.

## Pick your way in

| | What it's for | Get it |
|:---|:---|:---|
| **Browser app** | Check a résumé right now, with nothing to install | [app.localats.com](https://app.localats.com/) |
| **Command line** | Check one résumé, or a whole folder | [`npm i -g @cognical/localats-mcp`](#quick-start) |
| **MCP server** | Let Claude, Cursor, VS Code or Codex run the check | [`npm i -g @cognical/localats-mcp`](#use-it-with-your-ai-assistant) |
| **TypeScript** | Build it into a Node or browser app | [`npm i @cognical/localats`](#typescript) |
| **Python** | Use it in scripts, notebooks and pipelines | [`pip install "localats[onnx]"`](#python) |
| **Rust** | Put it in a native app or service | [`cargo add localats`](#rust) |
| **Agent skill** | Teach a coding agent to use LocalATS carefully | [`SKILL.md`](skills/localats/SKILL.md) |

One Rust core does the parsing, matching rules and scoring for all of them.

## Quick start

**In your browser:** open **[app.localats.com](https://app.localats.com/)**, add your résumé and the job description, and press **Run local audit**.

**In your terminal:** you'll need [Node.js](https://nodejs.org/) 22.13 or newer.

```sh
npm install -g @cognical/localats-mcp

# Download the model once (under 40 MB)
localats model install localats-v2-24m-tech-en

# Check a résumé against a job
localats audit resume.pdf job.txt --allow-dir .
```

```text
Strong Match (90%).
```

After the download, checks work offline. `--allow-dir` is the folder LocalATS may read. It won't open documents anywhere else.

```sh
# The full report, with the résumé lines behind each result
localats audit resume.pdf job.txt --allow-dir . --allow-document-text --include-quotes --json

# A folder of résumés against one job
localats triage ./resumes job.txt --allow-dir . --top-k 5 --json
```

## Use it with your AI assistant

Install the package and model [as above](#quick-start), then add this to the MCP settings in Claude Desktop, Cursor, Gemini CLI or LM Studio:

```json
{
  "mcpServers": {
    "localats": {
      "command": "localats-mcp",
      "args": ["--allow-dir", "/path/to/your/resumes"]
    }
  }
}
```

In Claude Code, it's one line:

```sh
claude mcp add --transport stdio localats -- localats-mcp --allow-dir /path/to/your/resumes
```

Then just ask: *"How well does my résumé match this job, and what am I missing?"*

Your assistant gets four read-only tools: `audit_resume`, `batch_triage`, `extract_document` and `model_status`. The [MCP guide](packages/mcp-server/README.md) covers VS Code, Codex and other setups.

> [!NOTE]
> LocalATS runs on your machine, but your assistant may not. If it uses a cloud model, the results it receives can go there too. Résumé text and filenames stay out of those results unless you turn on `--allow-document-text`.

## Use it in your code

Each example checks `resume.txt` against `job.txt`, then prints the score and the line behind each result. `evaluationDate` is the day used to work out years of experience.

### TypeScript

```sh
npm install @cognical/localats onnxruntime-node@1.22.0
```

```ts
import { readFile } from "node:fs/promises";
import { createLocalATS } from "@cognical/localats";
import { V2_PACK_CATALOG, type AvailablePack } from "@cognical/localats/catalog";

const pack = V2_PACK_CATALOG.find(
  (entry): entry is AvailablePack => entry.status === "available" && entry.id === "localats-v2-24m-tech-en",
)!;

const localats = await createLocalATS({
  runtime: "node",
  model: { baseUrl: `${pack.downloadBaseUrl}/${pack.id}`, manifest: pack.manifest },
});

const report = await localats.audit({
  resume: await readFile("resume.txt", "utf8"),
  jobDescription: await readFile("job.txt", "utf8"),
  evaluationDate: "2026-12-31",
});

console.log(report.score.matchScore, report.score.verdict); // 90 Strong Match

for (const { label, text, evidenceSpans } of report.findings) {
  console.log(label, text, evidenceSpans[0]?.quote ?? "");
}

await localats.dispose();
```

### Python

You'll need Python 3.10 or newer, and the model from the [quick start](#quick-start).

```sh
pip install "localats[onnx]"
```

```python
from pathlib import Path
from localats import LocalATS

model = Path.home() / ".cache/localats/models/localats-v2-24m-tech-en/2.0.0"

with LocalATS.from_onnx(model) as localats:
    report = localats.audit(
        resume=Path("resume.txt").read_text(encoding="utf-8"),
        job_description=Path("job.txt").read_text(encoding="utf-8"),
        evaluation_date="2026-12-31",
    )

print(report.score.match_score, report.score.verdict)  # 90 Strong Match

for finding in report.findings:
    quote = finding.evidenceSpans[0]["quote"] if finding.evidenceSpans else ""
    print(finding.label, finding.text, quote)
```

There's a command too, and it finds the model by itself: `localats-py audit resume.txt job.txt`. More in the [Python guide](packages/sdk-py/README.md).

### Rust

You'll need Rust 1.88 or newer, the model from the [quick start](#quick-start), and [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases) 1.22 or newer.

```sh
cargo add localats --features onnx

# The full path to the library file itself, not a link to it
export ORT_DYLIB_PATH=/path/to/libonnxruntime.1.22.0.dylib
```

```rust
use std::{env, error::Error, fs};

use localats::{
    resolve_desktop_pack, AuditOptions, LocalAts, OnnxBackend, OnnxOptions, Policy,
    RouteResolution,
};

fn main() -> Result<(), Box<dyn Error>> {
    let resume = fs::read_to_string("resume.txt")?;
    let job = fs::read_to_string("job.txt")?;

    // `true` picks the open 24M model
    let RouteResolution::Ok { pack, .. } = resolve_desktop_pack(&job, Some(&resume), true, false)?
    else {
        return Err("No model covers this job yet".into());
    };

    let model = env::home_dir()
        .ok_or("No home folder")?
        .join(".cache/localats/models/localats-v2-24m-tech-en/2.0.0");
    let backend = OnnxBackend::from_pack(model, *pack, OnnxOptions::default())?;
    let mut localats = LocalAts::new(backend, Policy::Strict)?;
    let report = localats.audit(&resume, &job, "2026-12-31", AuditOptions::default())?;

    println!("{} {}", report.score.match_score, report.score.verdict); // 90 Strong Match

    for finding in &report.findings {
        let quote = finding.evidence_spans.first().map_or("", |span| span.quote.as_str());
        println!("{:?} {} {}", finding.label, finding.text, quote);
    }
    Ok(())
}
```

The crate has no unsafe code of its own. DOCX reading, Core ML, DirectML, CUDA and the `localats-rs` command are optional features. See the [crate guide](packages/sdk-rs/README.md) and [docs.rs](https://docs.rs/localats).

## Models

LocalATS doesn't borrow a general-purpose chatbot. Cognical Labs built these models to do one thing well: read a résumé against a job and find the evidence.

| Model | Runs on | Size | Score vs gpt&#8209;6.2&#8209;sol | License |
|:---|:---|---:|---:|:---|
| [**24M**](https://huggingface.co/cognical/localats-v2-24m-tech-en) | Any laptop or browser | 38.64&nbsp;MB | 93% | Apache 2.0 |
| [**68M&nbsp;CPU&nbsp;Pro**](https://huggingface.co/cognical/localats-v2-68m-tech-en) | A standard CPU, no GPU | 115.55&nbsp;MB | 98% | CC BY-NC 4.0 or commercial |
| [**1B**](https://huggingface.co/cognical/localats-v2-1b-tech-en) | Your own GPU server | 2.07&nbsp;GB | 100% | CC BY-NC 4.0 or commercial |

<sub>Each percentage is our model's score divided by OpenAI gpt-6.2-sol's, on unseen English tech jobs, counting only the answers two AI judges agreed on. That leaves out the hardest items, and with a single judge the shares range from 85% to 113%. The 1B result is from a CPU reference run. <a href="https://localats.com/benchmarks/">Every result and its limits</a></sub>

Everything in this README uses the 24M model, which is free to use, including at work. For a commercial license to the others, write to [hello@localats.com](mailto:hello@localats.com).

## Privacy

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/private-dark.webp">
  <img src=".github/assets/private-light.webp" alt="0 bytes uploaded. The résumé, LocalATS and the report all stay inside your device, and 0 bytes go to servers.">
</picture>
</p>

Your résumé is nobody's business but yours.

- **Nothing is uploaded.** Reading, matching and scoring all happen on your device.
- **One download.** The model comes from `models.localats.com`, and it's verified before use.
- **You choose the folders.** The command line and MCP server open only what you allow, up to 25 MiB per file.
- **Quiet by default.** Terminal results leave out résumé text and filenames unless you ask for them.

## Good to know

- **It's made for tech roles.** It can check jobs in other fields too, but we haven't tested or benchmarked those yet, so read the evidence with extra care. On the command line, add `--allow-fallback`.
- **It reads English only, for now.** Other languages aren't supported yet.
- **The browser app is tested in Chrome.** Safari and Firefox haven't been fully tested yet.
- **The score is a guide.** It tells you how much of the job the résumé backs up. It doesn't know what an employer's own system will say.
- **A person should make the call.** Please don't use a score on its own to hire or reject anyone.

## Work on LocalATS

Found a bug or have an idea? [Open an issue](https://github.com/cognical-si/localats/issues). Please leave real résumés out of it.

<details>
<summary><b>Build and test it yourself</b></summary>

<br>

You'll need stable Rust, Node.js 22.13 or newer, and Python 3.10 or newer.

```sh
git clone https://github.com/cognical-si/localats.git
cd localats

# 1. Test the Rust core
cargo test -p localats --all-features

# 2. Build the WASM core, TypeScript SDK, MCP server and browser app
rustup target add wasm32-unknown-unknown
cargo install --locked wasm-bindgen-cli --version 0.2.100
npm ci
npm run build:wasm -w @cognical/localats
npm run build
npm run check
npm test

# 3. Build and test the Python SDK
python3 -m venv .venv
.venv/bin/pip install 'maturin>=1.9,<2'
VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop --manifest-path packages/sdk-py/Cargo.toml --release
.venv/bin/python -m unittest discover -s packages/sdk-py/conformance_tests
```

To run the browser app at `http://localhost:4322/`, use `npm run dev:browser`.

</details>

<details>
<summary><b>What's in each folder</b></summary>

<br>

| Folder | What's inside |
|:---|:---|
| [`packages/sdk-rs`](packages/sdk-rs) | The Rust core, published as the `localats` crate, and the `localats-rs` command |
| [`packages/sdk-wasm`](packages/sdk-wasm) | The Rust core compiled to WebAssembly, for TypeScript and the browser |
| [`packages/sdk-ts`](packages/sdk-ts) | TypeScript SDK (`@cognical/localats`) |
| [`packages/sdk-py`](packages/sdk-py) | Python SDK (`localats`) and the `localats-py` command |
| [`packages/mcp-server`](packages/mcp-server) | MCP server (`@cognical/localats-mcp`) and the `localats` command |
| [`apps/browser`](apps/browser) | The web app at app.localats.com |
| [`packages/spec`](packages/spec) | Shared schemas and test fixtures |
| [`skills/localats`](skills/localats) | Agent skill |

</details>

## License

The code is open source under [Apache 2.0](LICENSE). Each model has its own license, listed [above](#models). The LocalATS name and logo are covered by the [trademark policy](TRADEMARK.md).

<br>

<div align="center">

<a href="https://huggingface.co/cognical"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/cognical-labs-dark.png"><img src=".github/assets/cognical-labs-light.png" alt="More from Cognical Labs on Hugging Face" height="48"></picture></a>

[Website](https://localats.com/) · [Benchmarks](https://localats.com/benchmarks/) · [Press kit](https://localats.com/press/) · [hello@localats.com](mailto:hello@localats.com)

</div>
