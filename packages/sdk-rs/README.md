# localats

Offline, evidence-grounded resume-to-job-description audit engine for Rust and Tauri desktop applications.

`localats` implements the LocalATS v2 specification (`localats.audit.v1`) and validates against all 12 golden conformance fixtures shared across the TypeScript and Python SDKs:

- Pure-Rust core with `#![forbid(unsafe_code)]`, linear-time regexes, O(N log N) ByteLevel BPE tokenization, and zero native dependencies by default.
- Exact NFC normalization with offset tracking and UTF-16 wire span projection.
- Deterministic requirement extraction, timeline/date parsing, tech-skill hierarchy DAG matching, and precision guardrails (tenure, skill scope, credential/clearance, JD copy/stuffing, and null-evidence gating).
- Fail-closed model catalog routing (`resolve_model_pack` and `resolve_desktop_pack`) and pinned SHA-256 / exact-byte manifest verification compatible with Node-installed shared model caches.
- Optional `onnx` feature for native ONNX Runtime inference (`localats-v2-68m-tech-en` desktop default and `localats-v2-24m-tech-en` lightweight tier).
- Optional `docx` feature for hardened DOCX extraction with pre-parse ZIP central directory validation, Info-ZIP Unicode path checks, decompression-ratio caps, interned namespace-ID streaming XML parsing, `docDefaults` and memoized style-inherited hidden-text resolution, active section-referenced header/footer gating, document-wide resource budgets, and O(N) table rendering.
- Optional `cli` feature providing the `localats-rs` offline CLI with retained capability-based `--allow-dir`, deny-by-default `--allow-document-text`, and bounded, deadline-enforced child-process inference isolation.

## Installation

Add `localats` to your `Cargo.toml`:

```toml
[dependencies]
localats = "2.0"
```

Enable optional features as needed:

```toml
[dependencies]
localats = { version = "2.0", features = ["onnx", "docx"] }
```

## Quick Start

```rust
use localats::{AuditOptions, LocalAts, Policy, ReaderBackend};

fn run_audit<B: ReaderBackend>(backend: B, resume: &str, job: &str) -> localats::Result<()> {
    let mut client = LocalAts::new(backend, Policy::Strict)?;
    let report = client.audit(
        resume,
        job,
        "2026-12-28",
        AuditOptions::default(),
    )?;
    println!(
        "{} ({}%)",
        report.score.verdict, report.score.match_score
    );
    Ok(())
}
```

## Trusted ONNX Runtime Usage (`onnx` feature)

Production desktop applications should:

1. Initialize their bundled, signed ONNX Runtime shared library once at startup via `init_onnx_runtime(...)` (using an absolute regular non-symlink shared-library path) before calling any `ort` APIs directly. `init_onnx_runtime` pins the canonical path, rejects conflicting re-initialization and committed external environments, and prevents retrying a failed `ort` library load in the same process.
2. Qualify the job and resume with `resolve_desktop_pack(...)` (defaulting to `localats-v2-68m-tech-en`, or `localats-v2-24m-tech-en` when lightweight mode is requested).
3. Construct `OnnxBackend::from_pack(pack_dir, pack, options)` using the trusted catalog `AvailablePack` so `model_manifest.json`, `tokenizer.json`, and the `.onnx` weights are verified against pinned digests and exact byte sizes through a retained directory handle before loading into memory.

```rust,ignore
use localats::{
    init_onnx_runtime, resolve_desktop_pack, AuditOptions, LocalAts, OnnxBackend, OnnxOptions,
    Policy, RouteResolution,
};

init_onnx_runtime("/path/to/bundled/libonnxruntime.dylib")?;
let RouteResolution::Ok { pack, .. } =
    resolve_desktop_pack(job_text, Some(resume_text), false, false)?
else {
    return Ok(());
};
let backend = OnnxBackend::from_pack("/path/to/pack/dir", *pack, OnnxOptions::default())?;
let mut client = LocalAts::new(backend, Policy::Strict)?;
let report = client.audit(resume_text, job_text, "2026-12-28", AuditOptions::default())?;
```

For explicitly trusted custom ONNX models outside the built-in catalog, use `OnnxBackend::from_custom_manifest(path, trusted_manifest, tokenizer_bytes, options)`. Do not trust unverified manifests co-located beside untrusted weights.

## Feature Flags

- `default`: Pure-Rust audit engine, tokenizer, structure parsers, guardrails, router, and manifest verification.
- `onnx`: Native ONNX Runtime backend (`OnnxBackend`, `init_onnx_runtime`, `ExecutionProvider`) via `ort` (`load-dynamic`, ABI 21, verified on macOS ARM64 with ONNX Runtime 1.22.0 and 1.32.0; initializes the ORT global environment with telemetry disabled via `with_telemetry(false)`).
- `onnx-coreml`, `onnx-directml`, `onnx-cuda`: Hardware execution provider support for `onnx` (select via `OnnxOptions::execution_provider`; disables silent CPU graph fallback during hardware session creation and falls back explicitly to CPU with `ModelInfo::fallback_reason` populated when full hardware placement is unavailable).
- `docx`: Hardened DOCX text extractor (`extract_docx_resume`) and `DocumentMetadata::from_docx`.
- `cli`: Builds the `localats-rs` binary (`audit`, `model-status`); implies `onnx`. For shared catalog and cache compatibility with the cross-SDK `localats.tool.audit.v1` contract, the CLI reports `engine.runtime = "node-cpu"` while the embedded `AuditReportV1` records the actual native provider (`CPUExecutionProvider`).

## Security and Validation Boundaries

- `#![forbid(unsafe_code)]` across the entire crate.
- Capability-based directory containment (`ContainedDir` via `cap-primitives`) opening directory grants atomically without following symlink roots (including trailing `/` and `/.`), walking subdirectories via `open_dir_nofollow`, opening regular files with `FollowSymlinks::No` (`O_NONBLOCK | O_NOFOLLOW` on Unix and `FILE_FLAG_OPEN_REPARSE_POINT` on Windows), rejecting hard-linked document files (`nlink > 1`) on Unix, and rejecting UNC/network paths, Windows reserved device names (including `CONIN$`, `CONOUT$`, and superscript `COM¹`-`COM³`/`LPT¹`-`LPT³`), and alternate data streams across public path-taking helpers. OS-level ancestor symlinks above an authorized grant root (such as `/var -> /private/var` on macOS) are handled by the host OS.
- Exact byte-size and SHA-256 verification for pinned model weights and tokenizers through the retained pack directory handle (with Unix `(dev, ino)` directory-identity verification in the worker on the same handle passed to `OnnxBackend::from_pack_dir`), using fallible `try_reserve_exact` bounded buffers (25 MiB document/tokenizer cap, 64 KiB metadata cap, 512 MiB ONNX buffer cap).
- Linear-time Rust `regex` matching, O(N log N) BPE merging, iterative cycle validation in public graph helpers, fail-closed bounded incremental copy-stuffing analysis with cooperative cancellation, and incremental job-batch and resume-window limits.
- Direct validation of finite BIO, support, and evidence logits and exact tensor shapes in `OnnxBackend::score`, plus full reader-output and prepared-job binding checks in the audit pipeline.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
