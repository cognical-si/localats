# localats

[![crates.io](https://img.shields.io/crates/v/localats.svg)](https://crates.io/crates/localats)
[![docs.rs](https://docs.rs/localats/badge.svg)](https://docs.rs/localats)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache_2.0-blue.svg)](https://github.com/cognical-si/localats/blob/main/LICENSE)

Offline, evidence-grounded resume-to-job-description auditing and ONNX inference for Rust.

`localats` extracts job requirements, matches each requirement to supporting lines in a resume, computes weighted coverage and tenure checks, and returns structured labels (`Supported`, `Partial`, `NotEvidenced`, `Contradicted`) with character-offset evidence spans. Everything runs locally on your machine with zero network calls during an audit.

## Highlights

- **Offline and private:** Runs entirely on-device with no cloud API calls or telemetry.
- **Evidence-grounded findings:** Findings include supporting resume quotes and character offsets when evidence is present, along with timeline duration checks and copy/keyword-stuffing guards.
- **Safe Rust core:** `#![forbid(unsafe_code)]`, linear-time regular expression matching, and zero native dependencies by default.
- **Verified model packs:** Validates parsed manifest metadata against pinned catalog descriptors and checks SHA-256 digests and exact file sizes for ONNX weights and tokenizers before loading.
- **Modular features:** Opt into native ONNX Runtime inference (`onnx`), DOCX extraction (`docx`), or the `localats-rs` CLI (`cli`).

## Installation

```sh
cargo add localats
```

Or add it to `Cargo.toml` with optional features:

```toml
[dependencies]
localats = { version = "2.0", features = ["onnx", "docx"] }
```

## Getting a Model Pack

The `onnx` backend expects a local directory containing three files for a model pack (for example, `localats-v2-24m-tech-en`):

- `localats-v2-24m-tech-en.onnx`
- `tokenizer.json`
- `model_manifest.json`

Download the open Apache-2.0 24M model files from [Hugging Face](https://huggingface.co/cognical/localats-v2-24m-tech-en), or install them into the default cache (`~/.cache/localats/models/localats-v2-24m-tech-en/2.0.0`) with:

```sh
npx @cognical/localats-mcp model install localats-v2-24m-tech-en
```

## Quick Start

### Running an ONNX audit (`onnx` feature)

`init_onnx_runtime` requires an absolute, non-symlink path to your platform ONNX Runtime shared library (`libonnxruntime.dylib`, `libonnxruntime.so`, or `onnxruntime.dll`).

```rust,no_run
use localats::{
    init_onnx_runtime, resolve_desktop_pack, AuditOptions, LocalAts, OnnxBackend, OnnxOptions,
    Policy, RouteResolution,
};

fn main() -> localats::Result<()> {
    // Load the ONNX Runtime shared library once at startup (absolute, non-symlink path).
    init_onnx_runtime("/path/to/libonnxruntime.dylib")?;

    let resume = "\
Alex Rivera - Senior Backend Software Engineer
Experience
Acme Cloud Systems, Senior Backend Engineer (Jan 2020 - Dec 2025)
- Built and operated distributed microservices in Rust and Python for the core billing platform.
- Designed PostgreSQL database schemas, tuned SQL queries for low latency, and led migrations with zero downtime.
- Maintained Kubernetes clusters, Docker containers, and CI/CD pipelines across production environments.";

    let job = "\
We are hiring a Senior Backend Software Engineer to build and operate distributed cloud services for our platform team.
Required:
- 3+ years of production software engineering experience with Rust
- Experience designing and tuning PostgreSQL databases in production
Preferred:
- Hands-on experience operating Kubernetes clusters and Docker containers";

    // Resolve the English technology model pack (true = open 24M model, false = 68M model).
    let pack = match resolve_desktop_pack(job, Some(resume), true, false)? {
        RouteResolution::Ok { pack, .. } => *pack,
        RouteResolution::Err(err) => {
            eprintln!("Routing failed [{}]: {}", err.code, err.message);
            return Ok(());
        }
    };

    let backend = OnnxBackend::from_pack("/path/to/model-pack", pack, OnnxOptions::default())?;
    let mut client = LocalAts::new(backend, Policy::Strict)?;
    let report = client.audit(resume, job, "2026-12-31", AuditOptions::default())?;

    println!("{} ({}%)", report.score.verdict, report.score.match_score);
    for finding in &report.findings {
        let quote = finding
            .evidence_spans
            .first()
            .map(|span| span.quote.as_str())
            .unwrap_or("(no supporting quote)");
        println!("[{:?}] {} -> {}", finding.label, finding.text, quote);
    }
    Ok(())
}
```

### Using a custom `ReaderBackend`

The default feature set builds the full audit pipeline, tokenizer, timeline parser, and scoring guardrails without requiring ONNX Runtime:

```rust
use localats::{AuditOptions, LocalAts, Policy, ReaderBackend};

fn run_audit<B: ReaderBackend>(backend: B, resume: &str, job: &str) -> localats::Result<()> {
    let mut client = LocalAts::new(backend, Policy::Strict)?;
    let report = client.audit(resume, job, "2026-12-31", AuditOptions::default())?;
    println!("{} ({}%)", report.score.verdict, report.score.match_score);
    Ok(())
}
```

## Feature Flags

| Feature | Description |
| --- | --- |
| `default` | Safe Rust audit engine, tokenizer, structure/timeline parsers, guardrails, model routing, and verified local file containment (`native-fs`). |
| `onnx` | Native ONNX Runtime backend (`OnnxBackend`, `init_onnx_runtime`, `ExecutionProvider`) via dynamic library loading. |
| `onnx-coreml` | CoreML execution provider support on macOS (implies `onnx`). |
| `onnx-directml` | DirectML execution provider support on Windows (implies `onnx`). |
| `onnx-cuda` | CUDA execution provider support on NVIDIA GPUs (implies `onnx`). |
| `docx` | Offline DOCX text and hidden-text extraction (`extract_docx_resume`). |
| `cli` | Builds the `localats-rs` command-line binary (implies `onnx`). |

## Models

LocalATS publishes specialist English technology models verified by SHA-256 checksums:

- **`localats-v2-24m-tech-en`** (Apache-2.0, under 40 MB): Compact ONNX model for lightweight local and browser deployments.
- **`localats-v2-68m-tech-en`** (CC BY-NC 4.0 / Commercial): Higher-accuracy CPU ONNX model requiring no GPU.
- **`localats-v2-1b-tech-en`** (CC BY-NC 4.0 / Commercial): Server-grade BF16 safetensors flagship model (supported via the Python `localats[torch]` package).

See [localats.com](https://localats.com/) and [localats.com/benchmarks/](https://localats.com/benchmarks/) for model cards, benchmarks, and usage notes.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](https://github.com/cognical-si/localats/blob/main/LICENSE).
