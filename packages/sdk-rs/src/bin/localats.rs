//! Offline CLI binary for LocalATS (`localats-rs`, enabled via `--features cli`).
//!
//! Enforces a retained capability-based `--allow-dir` directory handle (no symlinks, TOCTOU-free),
//! deny-by-default `--allow-document-text` quotation disclosure, non-UTF-8-safe OS argument
//! handling, and bounded child-process isolation for native ONNX Runtime inference.

#![forbid(unsafe_code)]

use std::collections::hash_map::RandomState;
use std::collections::BTreeSet;
use std::ffi::OsString;
use std::hash::{BuildHasher, Hasher};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use clap::{Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use localats::pack::{
    read_pack_record_file, validate_local_path, verify_open_file, verify_pinned_manifest_in_dir,
    ContainedDir, FileIntegritySpec, MAX_DOCUMENT_FILE_BYTES,
};
use localats::router::{
    default_pack_catalog, resolve_model_pack, AvailablePack, PackDescriptor, RouteRequest,
    RouteResolution, RoutingError,
};
use localats::text::{parse_iso_date, today_utc_iso_date};
use localats::{AuditOptions, LocalAts, OnnxBackend, OnnxOptions, Policy, Verdict};

const RUNTIME: &str = "node-cpu";
const WORKER_FRAME_PREFIX: &str = "LOCALATS_WORKER_JSON_V1:";
const MAX_WORKER_RESPONSE_BYTES: u64 = 32 * 1024 * 1024;
const DEFAULT_WORKER_TIMEOUT_SECS: u64 = 120;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliPolicy {
    Strict,
    Balanced,
}

impl From<CliPolicy> for Policy {
    fn from(value: CliPolicy) -> Self {
        match value {
            CliPolicy::Strict => Policy::Strict,
            CliPolicy::Balanced => Policy::Balanced,
        }
    }
}

#[derive(Debug, Parser)]
#[command(name = "localats-rs", about = "Run LocalATS audits offline.")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Audit two UTF-8 text files offline.
    Audit {
        /// UTF-8 resume file path.
        resume: PathBuf,
        /// UTF-8 job description file path.
        job: PathBuf,
        #[arg(long, default_value = "auto")]
        language: String,
        #[arg(long, default_value = "auto")]
        segment: String,
        #[arg(long, default_value = "auto")]
        model: String,
        #[arg(long)]
        allow_fallback: bool,
        #[arg(long, value_enum, default_value = "strict")]
        policy: CliPolicy,
        /// Evaluation date in YYYY-MM-DD format (defaults to today UTC).
        #[arg(long)]
        date: Option<String>,
        /// Grant explicit permission to emit source quotations/document text (deny-by-default).
        #[arg(long)]
        allow_document_text: bool,
        /// Include report text and source quotations in output (requires --allow-document-text).
        #[arg(long)]
        include_quotes: bool,
        /// Required directory grant: document reads are strictly confined inside this directory.
        #[arg(long)]
        allow_dir: Option<PathBuf>,
        /// Directory containing model, tokenizer, and manifest.
        #[arg(long)]
        model_dir: Option<PathBuf>,
        /// Optional path to the approved ONNX Runtime shared library.
        #[arg(long)]
        runtime_lib: Option<PathBuf>,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Verify local model pack integrity.
    ModelStatus {
        /// Directory containing model, tokenizer, and manifest.
        #[arg(long)]
        model_dir: Option<PathBuf>,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Internal isolated inference worker (not intended for direct invocation).
    #[command(hide = true, name = "__internal-worker")]
    InternalWorker,
}

#[derive(Debug, Serialize, Deserialize)]
struct WorkerRequest {
    frame_nonce: String,
    pack_dir: PathBuf,
    expected_dir_identity: Option<(u64, u64)>,
    require_ready_marker: bool,
    runtime_lib: Option<PathBuf>,
    model_id: String,
    resume: String,
    job: String,
    evaluation_date: String,
    policy: Policy,
}

#[derive(Debug, Serialize, Deserialize)]
enum WorkerResponse {
    Ok(Box<localats::AuditReportV1>),
    Err { code: String, message: String },
}

struct CliError {
    code: String,
    message: String,
    retryable: bool,
    action: Option<String>,
    routing: Option<Box<RoutingError>>,
}

impl CliError {
    fn new(code: &str, message: impl Into<String>) -> Self {
        Self {
            code: code.to_string(),
            message: message.into(),
            retryable: false,
            action: None,
            routing: None,
        }
    }

    fn retryable(code: &str, message: impl Into<String>) -> Self {
        Self {
            code: code.to_string(),
            message: message.into(),
            retryable: true,
            action: None,
            routing: None,
        }
    }

    fn to_json(&self) -> Value {
        let mut obj = serde_json::Map::new();
        obj.insert(
            "schemaVersion".into(),
            Value::String("localats.tool.error.v1".into()),
        );
        obj.insert("code".into(), Value::String(self.code.clone()));
        obj.insert("message".into(), Value::String(self.message.clone()));
        obj.insert("retryable".into(), Value::Bool(self.retryable));
        if let Some(ref action) = self.action {
            obj.insert("action".into(), Value::String(action.clone()));
        }
        if let Some(ref routing) = self.routing {
            obj.insert(
                "supportedLanguages".into(),
                json!(routing.supported_languages),
            );
            obj.insert(
                "supportedSegments".into(),
                json!(routing.supported_segments),
            );
            obj.insert("availableModels".into(), json!(routing.available_models));
        }
        Value::Object(obj)
    }
}

fn check_local_path(path: &Path) -> Result<(), CliError> {
    validate_local_path(path).map_err(|_| {
        CliError::new(
            "ACCESS_DENIED",
            "The path must be a valid local filesystem path.",
        )
    })
}

fn read_utf8_document(
    path: &Path,
    char_limit: usize,
    grant: &ContainedDir,
) -> Result<String, CliError> {
    check_local_path(path)?;

    let (file, meta) = grant.open_regular_file_nofollow(path).map_err(|_| {
        CliError::new(
            "ACCESS_DENIED",
            "The input file could not be read inside the allowed directory.",
        )
    })?;
    if meta.len() > MAX_DOCUMENT_FILE_BYTES {
        return Err(CliError::new(
            "FILE_LIMIT_EXCEEDED",
            "The input exceeds 25 MiB.",
        ));
    }
    let cap = usize::try_from(MAX_DOCUMENT_FILE_BYTES + 1)
        .map_err(|_| CliError::new("FILE_LIMIT_EXCEEDED", "The input exceeds 25 MiB."))?;
    let mut data = Vec::new();
    data.try_reserve_exact(cap)
        .map_err(|_| CliError::new("FILE_LIMIT_EXCEEDED", "The input exceeds 25 MiB."))?;
    let mut bounded = file.take(MAX_DOCUMENT_FILE_BYTES + 1);
    bounded.read_to_end(&mut data).map_err(|_| {
        CliError::new(
            "ACCESS_DENIED",
            "The input file could not be read as a regular file.",
        )
    })?;
    if data.len() as u64 > MAX_DOCUMENT_FILE_BYTES {
        return Err(CliError::new(
            "FILE_LIMIT_EXCEEDED",
            "The input exceeds 25 MiB.",
        ));
    }
    let text_raw = String::from_utf8(data)
        .map_err(|_| CliError::new("PARSE_FAILED", "The input is not valid UTF-8 text."))?;
    let content = text_raw
        .strip_prefix('\u{feff}')
        .unwrap_or(&text_raw)
        .to_string();
    if content.trim().is_empty() || content.contains('\0') {
        return Err(CliError::new(
            "PARSE_FAILED",
            "The input must contain nonempty UTF-8 text.",
        ));
    }
    if content.chars().count() > char_limit {
        return Err(CliError::new(
            "FILE_LIMIT_EXCEEDED",
            "The input exceeds the document text limit.",
        ));
    }
    Ok(content)
}

fn model_root(option: Option<&Path>) -> Result<(PathBuf, &'static str), CliError> {
    if let Some(custom) = option {
        check_local_path(custom)?;
        return Ok((custom.to_path_buf(), "custom"));
    }
    if let Some(env_dir) = std::env::var_os("LOCALATS_MODEL_DIR") {
        let p = PathBuf::from(&env_dir);
        check_local_path(&p)?;
        return Ok((p, "custom"));
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
        let p = PathBuf::from(&xdg);
        if p.is_absolute() {
            check_local_path(&p)?;
            return Ok((p.join("localats").join("models"), "default"));
        }
    }
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .ok_or_else(|| CliError::new("ACCESS_DENIED", "Could not resolve cache directory."))?;
    check_local_path(&home)?;
    Ok((
        home.join(".cache").join("localats").join("models"),
        "default",
    ))
}

fn pack_identity(pack: &AvailablePack) -> Value {
    json!({
        "modelId": pack.id,
        "modelVersion": pack.version,
        "modelSha256": pack.manifest.sha256,
        "tokenizerSha256": pack.manifest.tokenizer_sha256,
    })
}

fn pack_directory(
    root: &Path,
    location: &str,
    pack: &AvailablePack,
) -> Result<Option<(PathBuf, ContainedDir)>, String> {
    let root_dir = match ContainedDir::open(root) {
        Ok(d) => d,
        Err(localats::LocalAtsError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(None);
        }
        Err(e) => return Err(e.to_string()),
    };
    let (directory, pack_dir) = if location == "default" {
        let id_dir = match root_dir.open_subdir_nofollow(&pack.id) {
            Ok(d) => d,
            Err(localats::LocalAtsError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(None);
            }
            Err(e) => return Err(e.to_string()),
        };
        let ver_dir = match id_dir.open_subdir_nofollow(&pack.version) {
            Ok(d) => d,
            Err(localats::LocalAtsError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(None);
            }
            Err(e) => return Err(e.to_string()),
        };
        (root.join(&pack.id).join(&pack.version), ver_dir)
    } else {
        (root.to_path_buf(), root_dir)
    };

    let mut names = vec![
        "model_manifest.json",
        "tokenizer.json",
        pack.manifest.filename.as_str(),
    ];
    if location == "default" {
        names.push("ready.json");
    }
    let mut present = 0usize;
    let mut manifest_present = false;
    for name in &names {
        match pack_dir
            .child_is_regular_file(name)
            .map_err(|e| e.to_string())?
        {
            Some(true) => {
                present += 1;
                if *name == "model_manifest.json" {
                    manifest_present = true;
                }
            }
            Some(false) => return Err("Invalid model pack file".into()),
            None => continue,
        }
    }
    if location == "custom" {
        if present == 0 {
            return Ok(None);
        }
        if manifest_present {
            let (mf, mm) = pack_dir
                .open_child_nofollow("model_manifest.json")
                .map_err(|e| e.to_string())?;
            let rec = read_pack_record_file(mf, &mm).map_err(|e| e.to_string())?;
            let Some(found_id) = rec.get("id").and_then(Value::as_str) else {
                return Err("Invalid model manifest".into());
            };
            if found_id != pack.id {
                let parsed_other = serde_json::from_value::<localats::pack::ModelManifest>(rec)
                    .ok()
                    .filter(|m| localats::pack::validate_manifest(m).is_ok());
                let is_known_available_other = parsed_other.as_ref().is_some_and(|parsed| {
                    default_pack_catalog().iter().any(|entry| {
                        matches!(
                            entry,
                            PackDescriptor::Available(avail)
                                if avail.id == parsed.id && parsed.matches_pinned(&avail.manifest)
                        )
                    })
                });
                if is_known_available_other {
                    return Ok(None);
                }
                return Err("Unknown or malformed model manifest in model_manifest.json".into());
            }
        }
    }
    if present != names.len() {
        return Err("Incomplete model pack".into());
    }
    verify_pinned_manifest_in_dir(&pack_dir, &pack.manifest).map_err(|e| e.to_string())?;
    if location == "default" {
        let expected_marker = json!({
            "modelId": pack.id,
            "modelVersion": pack.version,
            "modelSha256": pack.manifest.sha256,
            "tokenizerSha256": pack.manifest.tokenizer_sha256,
            "executionProfileId": pack.execution_profile.id,
            "runtime": "node-cpu",
        });
        let (rf, rm) = pack_dir
            .open_child_nofollow("ready.json")
            .map_err(|e| e.to_string())?;
        let actual = read_pack_record_file(rf, &rm).map_err(|e| e.to_string())?;
        if actual != expected_marker {
            return Err("Invalid model pack ready marker".into());
        }
    }
    Ok(Some((directory, pack_dir)))
}

fn run_model_status(root: &Path, location: &str) -> (u8, Value) {
    let catalog = default_pack_catalog();
    let available: Vec<&AvailablePack> = catalog
        .iter()
        .filter_map(PackDescriptor::as_available)
        .filter(|p| p.capabilities.runtimes.iter().any(|r| r == RUNTIME))
        .collect();
    let planned: Vec<&PackDescriptor> = catalog
        .iter()
        .filter(|p| matches!(p, PackDescriptor::Planned(_)))
        .collect();

    let mut installed = Vec::new();
    let mut ready = false;
    let mut failed = false;

    for pack in &available {
        let integrity = match pack_directory(root, location, pack) {
            Ok(None) => "missing",
            Ok(Some((_dir, pack_dir))) => {
                let model_ok = pack_dir
                    .open_child_nofollow(&pack.manifest.filename)
                    .and_then(|(f, m)| {
                        verify_open_file(
                            f,
                            &m,
                            &FileIntegritySpec {
                                bytes: pack.manifest.bytes,
                                sha256: pack.manifest.sha256.clone(),
                            },
                        )
                    })
                    .is_ok();
                let tok_ok = pack.manifest.tokenizer_sha256.as_ref().is_some_and(|sha| {
                    pack_dir
                        .open_child_nofollow("tokenizer.json")
                        .and_then(|(f, m)| {
                            verify_open_file(
                                f,
                                &m,
                                &FileIntegritySpec {
                                    bytes: pack.tokenizer_bytes,
                                    sha256: sha.clone(),
                                },
                            )
                        })
                        .is_ok()
                });
                if model_ok && tok_ok {
                    ready = true;
                    "verified"
                } else {
                    failed = true;
                    "failed"
                }
            }
            Err(_) => {
                failed = true;
                "failed"
            }
        };
        let mut entry = pack_identity(pack);
        entry
            .as_object_mut()
            .unwrap()
            .insert("integrity".into(), Value::String(integrity.into()));
        installed.push(entry);
    }

    let supported_languages: Vec<String> = available
        .iter()
        .flat_map(|p| p.languages.iter().cloned())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let supported_segments: Vec<String> = available
        .iter()
        .flat_map(|p| p.segments.iter().cloned())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    let code = if failed {
        1
    } else if ready {
        0
    } else {
        2
    };
    (
        code,
        json!({
            "schemaVersion": "localats.tool.model-status.v1",
            "activeSession": null,
            "installedModels": installed,
            "availableModels": available.iter().map(|p| PackDescriptor::Available(Box::new((*p).clone()))).collect::<Vec<_>>(),
            "plannedModels": planned,
            "supportedLanguages": supported_languages,
            "supportedSegments": supported_segments,
            "offlineReady": ready,
            "cacheLocationKind": location,
        }),
    )
}

fn generate_frame_nonce() -> String {
    let mut h1 = RandomState::new().build_hasher();
    let mut h2 = RandomState::new().build_hasher();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    h1.write_u32(std::process::id());
    h1.write_u128(nanos);
    h2.write_u128(nanos.rotate_left(37));
    h2.write_u32(std::process::id().wrapping_mul(0x9e37_79b1));
    format!("{:016x}{:016x}", h1.finish(), h2.finish())
}

fn worker_timeout() -> Duration {
    let secs = std::env::var("LOCALATS_WORKER_TIMEOUT_SECS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&v| (1..=3600).contains(&v))
        .unwrap_or(DEFAULT_WORKER_TIMEOUT_SECS);
    Duration::from_secs(secs)
}

fn emit_worker_response(nonce: &str, resp: &WorkerResponse) {
    if let Ok(line) = serde_json::to_string(resp) {
        let mut out = std::io::stdout().lock();
        // Leading newline and per-invocation nonce isolate protocol frames from stray native output.
        let _ = writeln!(out, "\n{WORKER_FRAME_PREFIX}{nonce}:{line}");
        let _ = out.flush();
    }
}

fn run_internal_worker() -> ExitCode {
    let mut raw = Vec::new();
    let mut stdin = std::io::stdin().take(MAX_DOCUMENT_FILE_BYTES + 1);
    if stdin.read_to_end(&mut raw).is_err() || raw.len() as u64 > MAX_DOCUMENT_FILE_BYTES {
        emit_worker_response(
            "invalid",
            &WorkerResponse::Err {
                code: "PARSE_FAILED".into(),
                message: "Worker could not read bounded request payload.".into(),
            },
        );
        return ExitCode::from(1);
    }
    let req: WorkerRequest = match serde_json::from_slice(&raw) {
        Ok(r) => r,
        Err(_) => {
            emit_worker_response(
                "invalid",
                &WorkerResponse::Err {
                    code: "PARSE_FAILED".into(),
                    message: "Worker received malformed request payload.".into(),
                },
            );
            return ExitCode::from(1);
        }
    };
    let nonce = req.frame_nonce.clone();
    if nonce.is_empty() || !nonce.bytes().all(|b| b.is_ascii_hexdigit()) {
        emit_worker_response(
            "invalid",
            &WorkerResponse::Err {
                code: "PARSE_FAILED".into(),
                message: "Worker received invalid request nonce.".into(),
            },
        );
        return ExitCode::from(1);
    }

    // Reconstruct the pinned pack identity from the built-in trusted catalog instead of trusting
    // caller-serialized digests or execution profiles.
    let catalog = default_pack_catalog();
    let Some(pack) = catalog
        .into_iter()
        .filter_map(|d| match d {
            PackDescriptor::Available(av) => Some(*av),
            PackDescriptor::Planned(_) => None,
        })
        .find(|p| p.id == req.model_id && p.capabilities.runtimes.iter().any(|r| r == RUNTIME))
    else {
        emit_worker_response(
            &nonce,
            &WorkerResponse::Err {
                code: "UNSUPPORTED_MODEL".into(),
                message: "Requested model is not in the trusted catalog.".into(),
            },
        );
        return ExitCode::from(1);
    };

    // Open the pack directory ONCE, verify its Unix `(dev, ino)` matches the parent's retained
    // directory handle, and pass that exact handle into `OnnxBackend::from_pack_dir` (zero reopen).
    let pack_dir = match ContainedDir::open(&req.pack_dir) {
        Ok(d) => d,
        Err(_) => {
            emit_worker_response(
                &nonce,
                &WorkerResponse::Err {
                    code: "MODEL_INTEGRITY_FAILED".into(),
                    message: "The model pack could not be verified or loaded.".into(),
                },
            );
            return ExitCode::from(1);
        }
    };
    #[cfg(unix)]
    if let Some(expected_id) = req.expected_dir_identity {
        let dir_ok = pack_dir
            .unix_identity()
            .is_ok_and(|actual| actual == expected_id);
        if !dir_ok {
            emit_worker_response(
                &nonce,
                &WorkerResponse::Err {
                    code: "MODEL_INTEGRITY_FAILED".into(),
                    message: "Model pack directory identity changed before worker load.".into(),
                },
            );
            return ExitCode::from(1);
        }
    }

    let profile = pack.execution_profile.clone();
    let backend = match OnnxBackend::from_pack_dir(
        pack_dir,
        pack,
        OnnxOptions {
            runtime_library_path: req.runtime_lib,
            tokenizer_path: None,
            max_tokens: Some(profile.max_tokens),
            window_max_tokens: Some(profile.window_max_tokens),
            window_overlap_tokens: Some(profile.window_overlap_tokens),
            intra_threads: None,
            require_ready_marker: req.require_ready_marker,
            execution_provider: localats::ExecutionProvider::Cpu,
        },
    ) {
        Ok(b) => b,
        Err(_) => {
            emit_worker_response(
                &nonce,
                &WorkerResponse::Err {
                    code: "MODEL_INTEGRITY_FAILED".into(),
                    message: "The model pack could not be verified or loaded.".into(),
                },
            );
            return ExitCode::from(1);
        }
    };

    let mut client = match LocalAts::new(backend, profile.policy) {
        Ok(c) => c,
        Err(err) => {
            let (code, message) = match err {
                localats::LocalAtsError::Backend(_) => (
                    "MODEL_NOT_READY",
                    "ONNX Runtime library is unavailable or failed to initialize.",
                ),
                _ => (
                    "MODEL_INTEGRITY_FAILED",
                    "The model pack could not be verified or loaded.",
                ),
            };
            emit_worker_response(
                &nonce,
                &WorkerResponse::Err {
                    code: code.into(),
                    message: message.into(),
                },
            );
            return ExitCode::from(1);
        }
    };

    match client.audit(
        &req.resume,
        &req.job,
        &req.evaluation_date,
        AuditOptions {
            policy: Some(req.policy),
            ..AuditOptions::default()
        },
    ) {
        Ok(report) => {
            emit_worker_response(&nonce, &WorkerResponse::Ok(Box::new(report)));
            ExitCode::SUCCESS
        }
        Err(err) => {
            let code = match err {
                localats::LocalAtsError::Backend(_)
                | localats::LocalAtsError::State(_)
                | localats::LocalAtsError::InvalidReaderOutput(_) => "MODEL_NOT_READY",
                localats::LocalAtsError::IntegrityFailed(_)
                | localats::LocalAtsError::InvalidManifest(_)
                | localats::LocalAtsError::InvalidTokenizer(_) => "MODEL_INTEGRITY_FAILED",
                localats::LocalAtsError::LimitExceeded(_) => "FILE_LIMIT_EXCEEDED",
                localats::LocalAtsError::Cancelled => "CANCELLED",
                localats::LocalAtsError::InvalidInput(_)
                | localats::LocalAtsError::ParseFailed(_)
                | localats::LocalAtsError::Io(_)
                | localats::LocalAtsError::Json(_) => "PARSE_FAILED",
            };
            emit_worker_response(
                &nonce,
                &WorkerResponse::Err {
                    code: code.into(),
                    message: String::new(),
                },
            );
            ExitCode::from(1)
        }
    }
}

/// Terminate and reap a child process with a bounded wait so cleanup never hangs indefinitely.
fn terminate_child(child: &mut std::process::Child) {
    let _ = child.kill();
    let reap_deadline = Instant::now() + Duration::from_secs(2);
    loop {
        match child.try_wait() {
            Ok(Some(_)) | Err(_) => break,
            Ok(None) => {
                if Instant::now() >= reap_deadline {
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

fn sanitize_worker_error(code: &str, _message: &str) -> CliError {
    // Map only canonical worker error codes to fixed parent-owned messages; never forward
    // arbitrary untrusted worker message strings.
    match code {
        "MODEL_NOT_READY" => CliError::new(
            "MODEL_NOT_READY",
            "ONNX Runtime library is unavailable or failed to initialize.",
        ),
        "MODEL_INTEGRITY_FAILED" => CliError::new(
            "MODEL_INTEGRITY_FAILED",
            "The model pack could not be verified or loaded.",
        ),
        "UNSUPPORTED_MODEL" => CliError::new(
            "UNSUPPORTED_MODEL",
            "Requested model is not in the trusted catalog.",
        ),
        "FILE_LIMIT_EXCEEDED" => CliError::new(
            "FILE_LIMIT_EXCEEDED",
            "Audit input exceeded a configured size or complexity limit.",
        ),
        "CANCELLED" => CliError::new("CANCELLED", "The audit was cancelled."),
        "TIMEOUT" => CliError::retryable("TIMEOUT", "Isolated inference worker timed out."),
        "PARSE_FAILED" => CliError::new("PARSE_FAILED", "The audit could not be completed."),
        _ => CliError::new(
            "MODEL_NOT_READY",
            "Isolated inference worker returned an invalid error response.",
        ),
    }
}

fn validate_worker_report(
    report: &localats::AuditReportV1,
    expected_pack: &AvailablePack,
    expected_eval_date: &str,
    expected_policy: Policy,
    resume_utf16_len: usize,
) -> bool {
    if report.schema_version != localats::AUDIT_REPORT_SCHEMA_VERSION
        || report.model.id != expected_pack.id
        || report.model.version != expected_pack.version
        || report.model.sha256 != expected_pack.manifest.sha256
        || report.model.backend != "onnx"
        || report.model.runtime != "CPUExecutionProvider"
        || report.evaluation_date != expected_eval_date
    {
        return false;
    }
    if report.findings.len() > localats::MAX_REQUIREMENTS_PER_AUDIT {
        return false;
    }
    let diag = &report.document_diagnostics;
    let (Some(scored), Some(omitted), Some(omitted_mandatory), Some(coverage_complete)) = (
        diag.scored_requirements,
        diag.omitted_requirements,
        diag.omitted_mandatory_count,
        diag.coverage_complete,
    ) else {
        return false;
    };
    if scored != report.findings.len() || omitted_mandatory > omitted {
        return false;
    }
    let expected_coverage_complete = omitted == 0 && !report.findings.is_empty();
    if coverage_complete != expected_coverage_complete {
        return false;
    }

    if !report.timeline.career_years.is_finite()
        || report.timeline.career_years < 0.0
        || !report.timeline.internship_years.is_finite()
        || report.timeline.internship_years < 0.0
    {
        return false;
    }
    if !report.copy_audit.copied_ratio.is_finite()
        || !(0.0..=1.0).contains(&report.copy_audit.copied_ratio)
    {
        return false;
    }
    for span in &report.copy_audit.copied_spans {
        if span.char_start > span.char_end || span.char_end > resume_utf16_len {
            return false;
        }
    }
    for iv in &report.timeline.intervals {
        if iv.char_start > iv.char_end
            || iv.char_end > resume_utf16_len
            || iv.start_month < 0
            || iv.end_month < iv.start_month
        {
            return false;
        }
    }
    for ex in &report.timeline.excluded_intervals {
        if ex.char_start > ex.char_end
            || ex.char_end > resume_utf16_len
            || ex.start_month < 0
            || ex.end_month < ex.start_month
        {
            return false;
        }
    }
    for f in &report.findings {
        let p = &f.probabilities;
        let probs = [p.supported, p.partial, p.not_evidenced, p.contradicted];
        if !probs
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
        {
            return false;
        }
        let sum: f64 = probs.iter().sum();
        if (sum - 1.0).abs() > 1e-3 {
            return false;
        }
        // `audit-report-v1.schema.json` normalizes Shannon entropy to `[0.0, 1.0]`.
        if !f.entropy.is_finite() || !(0.0..=1.0).contains(&f.entropy) {
            return false;
        }
        if let Some(ref dur) = f.duration {
            if !dur.years.is_finite()
                || dur.years < 0.0
                || !dur.required.is_finite()
                || dur.required <= 0.0
            {
                return false;
            }
        }
        if f.trace.final_label != f.label {
            return false;
        }
        if f.evidence_spans.len() > 3 {
            return false;
        }
        for span in &f.evidence_spans {
            if span.char_start > span.char_end
                || span.char_end > resume_utf16_len
                || span.line_number == 0
                || !span.attention_mass.is_finite()
                || !(0.0..=1.0).contains(&span.attention_mass)
            {
                return false;
            }
        }
    }

    let score_inputs: Vec<localats::guardrails::scorer::ScoreFindingInput<'_>> = report
        .findings
        .iter()
        .map(|f| localats::guardrails::scorer::ScoreFindingInput {
            req_id: &f.req_id,
            text: &f.text,
            necessity: f.necessity,
            label: f.label,
            duration: f.duration.as_ref(),
        })
        .collect();
    let expected_score = localats::guardrails::scorer::score_coverage(
        &score_inputs,
        expected_policy,
        Some(localats::guardrails::scorer::CoverageStatus {
            coverage_complete,
            omitted_mandatory_count: omitted_mandatory,
        }),
    );
    report.score == expected_score
}

/// Spawn an isolated child worker process with bounded stdout capture, per-invocation frame nonce,
/// fallible thread creation, strict execution deadline, bounded cleanup, exit-status verification,
/// and full response-contract binding so native ONNX Runtime output, hangs, or crashes cannot
/// compromise the parent CLI.
fn run_isolated_onnx_audit(
    req: &WorkerRequest,
    expected_pack: &AvailablePack,
) -> Result<localats::AuditReportV1, CliError> {
    let exe = std::env::current_exe().map_err(|_| {
        CliError::new(
            "MODEL_NOT_READY",
            "Unable to launch isolated inference worker.",
        )
    })?;
    let payload = serde_json::to_vec(req)
        .map_err(|_| CliError::new("PARSE_FAILED", "Unable to serialize worker request."))?;
    let deadline = Instant::now() + worker_timeout();

    let mut child = Command::new(exe)
        .arg("__internal-worker")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|_| {
            CliError::new(
                "MODEL_NOT_READY",
                "Unable to launch isolated inference worker.",
            )
        })?;

    let (stdin_tx, stdin_rx) = mpsc::channel::<std::io::Result<()>>();
    if let Some(mut stdin) = child.stdin.take() {
        if std::thread::Builder::new()
            .name("localats-worker-stdin".into())
            .spawn(move || {
                let res = stdin.write_all(&payload);
                drop(stdin);
                let _ = stdin_tx.send(res);
            })
            .is_err()
        {
            terminate_child(&mut child);
            return Err(CliError::new(
                "MODEL_NOT_READY",
                "Unable to spawn worker I/O thread.",
            ));
        }
    } else {
        let _ = stdin_tx.send(Ok(()));
    }

    let (stdout_tx, stdout_rx) = mpsc::channel::<Result<Vec<u8>, &'static str>>();
    if let Some(stdout) = child.stdout.take() {
        if std::thread::Builder::new()
            .name("localats-worker-stdout".into())
            .spawn(move || {
                let mut raw_stdout = Vec::new();
                let mut bounded = stdout.take(MAX_WORKER_RESPONSE_BYTES + 1);
                let res = match bounded.read_to_end(&mut raw_stdout) {
                    Err(_) => Err("Failed reading output from isolated inference worker."),
                    Ok(_) if raw_stdout.len() as u64 > MAX_WORKER_RESPONSE_BYTES => {
                        Err("Isolated inference worker output exceeded size limit.")
                    }
                    Ok(_) => Ok(raw_stdout),
                };
                let _ = stdout_tx.send(res);
            })
            .is_err()
        {
            terminate_child(&mut child);
            return Err(CliError::new(
                "MODEL_NOT_READY",
                "Unable to spawn worker output thread.",
            ));
        }
    } else {
        let _ = stdout_tx.send(Ok(Vec::new()));
    }

    let remaining = || deadline.saturating_duration_since(Instant::now());

    match stdin_rx.recv_timeout(remaining()) {
        Ok(Ok(())) => {}
        Err(mpsc::RecvTimeoutError::Timeout) => {
            terminate_child(&mut child);
            return Err(CliError::retryable(
                "TIMEOUT",
                "Isolated inference worker timed out while receiving input.",
            ));
        }
        _ => {
            terminate_child(&mut child);
            return Err(CliError::new(
                "MODEL_NOT_READY",
                "Failed sending request to isolated inference worker.",
            ));
        }
    }

    let raw_stdout = match stdout_rx.recv_timeout(remaining()) {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(msg)) => {
            terminate_child(&mut child);
            return Err(CliError::new("MODEL_NOT_READY", msg));
        }
        Err(mpsc::RecvTimeoutError::Timeout) => {
            terminate_child(&mut child);
            return Err(CliError::retryable(
                "TIMEOUT",
                "Isolated inference worker timed out.",
            ));
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            terminate_child(&mut child);
            return Err(CliError::new(
                "MODEL_NOT_READY",
                "Isolated inference worker output channel closed unexpectedly.",
            ));
        }
    };

    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    terminate_child(&mut child);
                    return Err(CliError::retryable(
                        "TIMEOUT",
                        "Isolated inference worker timed out before exiting.",
                    ));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => {
                terminate_child(&mut child);
                return Err(CliError::new(
                    "MODEL_NOT_READY",
                    "Isolated inference worker terminated unexpectedly.",
                ));
            }
        }
    };

    let expected_prefix = format!("{WORKER_FRAME_PREFIX}{}:", req.frame_nonce);
    let Ok(stdout) = std::str::from_utf8(&raw_stdout) else {
        return Err(CliError::new(
            "MODEL_NOT_READY",
            "Isolated inference worker returned non-UTF-8 output.",
        ));
    };
    let mut matching_frames = stdout
        .lines()
        .filter_map(|line| line.strip_prefix(&expected_prefix));
    let framed = match (matching_frames.next(), matching_frames.next()) {
        (Some(single), None) => single,
        _ => {
            return Err(CliError::new(
                "MODEL_NOT_READY",
                "Isolated inference worker failed to return a unique valid response frame.",
            ));
        }
    };

    let resume_utf16_len = localats::normalize::normalize_text(&req.resume)
        .encode_utf16()
        .count();
    match serde_json::from_str::<WorkerResponse>(framed) {
        Ok(WorkerResponse::Ok(report)) if status.success() => {
            if !validate_worker_report(
                &report,
                expected_pack,
                &req.evaluation_date,
                req.policy,
                resume_utf16_len,
            ) {
                return Err(CliError::new(
                    "MODEL_INTEGRITY_FAILED",
                    "Worker response failed contract or identity validation.",
                ));
            }
            Ok(*report)
        }
        Ok(WorkerResponse::Err { code, message }) => Err(sanitize_worker_error(&code, &message)),
        _ => Err(CliError::new(
            "MODEL_NOT_READY",
            "Isolated inference worker failed to complete successfully.",
        )),
    }
}

fn effective_profile_id(pack: &AvailablePack, policy: Policy) -> String {
    let profile = &pack.execution_profile;
    if policy == profile.policy {
        return profile.id.clone();
    }
    let prefix = if pack.version.starts_with("2.") {
        "localats-v2"
    } else {
        "localats-v1"
    };
    format!(
        "{prefix}-{}-{}-{}-{}",
        profile.max_tokens,
        profile.window_max_tokens,
        profile.window_overlap_tokens,
        policy.as_str()
    )
}

fn main() -> ExitCode {
    let raw_args: Vec<OsString> = std::env::args_os().collect();
    let as_json_hint = raw_args
        .iter()
        .skip(1)
        .take_while(|a| a.as_os_str() != "--")
        .any(|a| a.as_os_str() == "--json");

    let cli = match Cli::try_parse_from(&raw_args) {
        Ok(c) => c,
        Err(err) => {
            if matches!(
                err.kind(),
                clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion
            ) {
                let _ = err.print();
                return ExitCode::SUCCESS;
            }
            let e = CliError::new(
                "PARSE_FAILED",
                "Invalid command arguments. See localats-rs --help.",
            );
            if as_json_hint {
                println!("{}", e.to_json());
            } else {
                eprintln!("{}", e.message);
            }
            return ExitCode::from(1);
        }
    };

    match cli.command {
        Commands::InternalWorker => run_internal_worker(),
        Commands::ModelStatus { model_dir, json } => {
            let (root, location) = match model_root(model_dir.as_deref()) {
                Ok(v) => v,
                Err(e) => {
                    if json {
                        println!("{}", e.to_json());
                    } else {
                        eprintln!("{}", e.message);
                    }
                    return ExitCode::from(1);
                }
            };
            let (code, payload) = run_model_status(&root, location);
            if json {
                println!("{payload}");
            } else if let Some(arr) = payload.get("installedModels").and_then(Value::as_array) {
                for item in arr {
                    let id = item.get("modelId").and_then(Value::as_str).unwrap_or("");
                    let integ = item.get("integrity").and_then(Value::as_str).unwrap_or("");
                    println!("{id}: {integ}");
                }
            }
            ExitCode::from(code)
        }
        Commands::Audit {
            resume,
            job,
            language,
            segment,
            model,
            allow_fallback,
            policy,
            date,
            allow_document_text,
            include_quotes,
            allow_dir,
            model_dir,
            runtime_lib,
            json,
        } => {
            let res: Result<(u8, Value), CliError> = (|| {
                if include_quotes && !allow_document_text {
                    return Err(CliError {
                        code: "DISCLOSURE_DENIED".into(),
                        message: "Including document quotations requires --allow-document-text."
                            .into(),
                        retryable: false,
                        action: Some(
                            "Pass --allow-document-text alongside --include-quotes.".into(),
                        ),
                        routing: None,
                    });
                }
                // Validate explicit `--runtime-lib` OR `ORT_DYLIB_PATH` in the same preflight so
                // relative or invalid runtime paths consistently return `PARSE_FAILED`.
                let effective_runtime_lib = match runtime_lib {
                    Some(rt) => Some(rt),
                    None => std::env::var_os("ORT_DYLIB_PATH")
                        .filter(|v| !v.is_empty())
                        .map(PathBuf::from),
                };
                if let Some(ref rt) = effective_runtime_lib {
                    check_local_path(rt)?;
                    if !rt.is_absolute() {
                        return Err(CliError::new(
                            "PARSE_FAILED",
                            "The ONNX Runtime library path must be an absolute local path.",
                        ));
                    }
                }
                let eval_date = match date {
                    None => today_utc_iso_date(),
                    Some(d) => {
                        if parse_iso_date(&d).is_none() {
                            return Err(CliError::new(
                                "PARSE_FAILED",
                                "The evaluation date must be a calendar date in YYYY-MM-DD form.",
                            ));
                        }
                        d
                    }
                };
                let (root, location) = model_root(model_dir.as_deref())?;

                // Open the authorized --allow-dir grant ONCE as a retained capability directory
                // handle and read both resume and job description through it without following symlinks.
                let Some(grant_root) = allow_dir.as_deref() else {
                    return Err(CliError {
                        code: "ACCESS_DENIED".into(),
                        message: "Document access requires an explicit --allow-dir grant.".into(),
                        retryable: false,
                        action: Some(
                            "Pass --allow-dir <directory> containing the input files.".into(),
                        ),
                        routing: None,
                    });
                };
                check_local_path(grant_root)?;
                let grant = ContainedDir::open(grant_root).map_err(|_| {
                    CliError::new(
                        "ACCESS_DENIED",
                        "The allowed directory could not be opened.",
                    )
                })?;

                let resume_text = read_utf8_document(&resume, 200_000, &grant)?;
                let job_text = read_utf8_document(&job, 20_000, &grant)?;
                let catalog = default_pack_catalog();
                let mut req = RouteRequest::new(&job_text, Some(&resume_text), RUNTIME);
                req.language = &language;
                req.segment = &segment;
                req.model = &model;
                req.allow_fallback = allow_fallback;
                req.catalog = Some(&catalog);
                let resolved = resolve_model_pack(&req).map_err(|_| {
                    CliError::new("PARSE_FAILED", "Model catalog validation failed.")
                })?;
                let (pack, routing) = match resolved {
                    RouteResolution::Ok { pack, routing } => (pack, routing),
                    RouteResolution::Err(err) => {
                        return Err(CliError {
                            code: err.code.clone(),
                            message: err.message.clone(),
                            retryable: false,
                            action: None,
                            routing: Some(Box::new(err)),
                        });
                    }
                };
                let directory = pack_directory(&root, location, &pack).map_err(|_| {
                    CliError::new(
                        "MODEL_INTEGRITY_FAILED",
                        "The model pack could not be verified or loaded.",
                    )
                })?;
                let Some((dir, held_pack_dir)) = directory else {
                    let action = if pack.download_base_url.is_some() {
                        Some(format!("Run: localats model install {}", pack.id))
                    } else {
                        Some(format!(
                            "Provide a verified local directory for {} via --model-dir.",
                            pack.id
                        ))
                    };
                    return Err(CliError {
                        code: "MODEL_NOT_INSTALLED".into(),
                        message: "A verified LocalATS model pack is required.".into(),
                        retryable: false,
                        action,
                        routing: None,
                    });
                };

                #[cfg(unix)]
                let expected_dir_identity = Some(held_pack_dir.unix_identity().map_err(|_| {
                    CliError::new(
                        "MODEL_INTEGRITY_FAILED",
                        "Unable to determine verified model pack directory identity.",
                    )
                })?);
                #[cfg(not(unix))]
                let expected_dir_identity: Option<(u64, u64)> = None;

                let pol: Policy = policy.into();
                let worker_req = WorkerRequest {
                    frame_nonce: generate_frame_nonce(),
                    pack_dir: dir,
                    expected_dir_identity,
                    require_ready_marker: location == "default",
                    runtime_lib: effective_runtime_lib,
                    model_id: pack.id.clone(),
                    resume: resume_text,
                    job: job_text,
                    evaluation_date: eval_date,
                    policy: pol,
                };
                // Hold `held_pack_dir` open across the worker invocation so its inode cannot be recycled.
                let report = run_isolated_onnx_audit(&worker_req, &pack)?;
                drop(held_pack_dir);
                let exit = if report.score.verdict == Verdict::StrongMatch {
                    0
                } else {
                    2
                };
                let engine = json!({
                    "modelId": pack.id,
                    "modelVersion": pack.version,
                    "runtime": RUNTIME,
                    "executionProfileId": effective_profile_id(&pack, pol),
                });
                let payload = if include_quotes {
                    json!({
                        "schemaVersion": "localats.tool.audit.v1",
                        "routing": routing,
                        "engine": engine,
                        "privacyApplied": false,
                        "kind": "full",
                        "report": report,
                    })
                } else {
                    json!({
                        "schemaVersion": "localats.tool.audit.v1",
                        "routing": routing,
                        "engine": engine,
                        "privacyApplied": true,
                        "kind": "summary",
                        "evaluationDate": report.evaluation_date,
                        "score": {
                            "matchScore": report.score.match_score,
                            "verdict": report.score.verdict,
                            "requiredSupported": report.score.required_supported,
                            "requiredTotal": report.score.required_total,
                            "preferredSupported": report.score.preferred_supported,
                            "preferredTotal": report.score.preferred_total,
                            "mandatoryGaps": report.score.mandatory_gaps.len(),
                            "coverageComplete": report.document_diagnostics.coverage_complete == Some(true),
                        }
                    })
                };
                Ok((exit, payload))
            })();

            match res {
                Ok((code, payload)) => {
                    if json || include_quotes {
                        println!("{payload}");
                    } else if let Some(score) = payload.get("score") {
                        let verdict = score
                            .get("verdict")
                            .and_then(Value::as_str)
                            .unwrap_or("Not Strong Match");
                        let ms = score.get("matchScore").and_then(Value::as_u64).unwrap_or(0);
                        println!("{verdict} ({ms}%)");
                        if payload
                            .get("routing")
                            .and_then(|r| r.get("fallbackUsed"))
                            .and_then(Value::as_bool)
                            == Some(true)
                        {
                            if let Some(w) = payload
                                .get("routing")
                                .and_then(|r| r.get("warning"))
                                .and_then(Value::as_str)
                            {
                                println!("{w}");
                            }
                        }
                    }
                    ExitCode::from(code)
                }
                Err(err) => {
                    let out = err.to_json();
                    if json {
                        println!("{out}");
                    } else {
                        eprintln!("{}", err.message);
                        if let Some(action) = err.action {
                            eprintln!("{action}");
                        }
                    }
                    ExitCode::from(1)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use localats::guardrails::scorer::{score_coverage, CoverageStatus, ScoreFindingInput};
    use localats::{
        AuditReportV1, Confidence, CopyAudit, DocumentDiagnostics, DurationInfo, Finding,
        FindingTrace, Label, ModelInfo, Necessity, Probabilities, Timeline, TimelineConfidence,
    };

    fn sample_pack() -> AvailablePack {
        default_pack_catalog()
            .into_iter()
            .find_map(|d| match d {
                PackDescriptor::Available(av) => Some(*av),
                PackDescriptor::Planned(_) => None,
            })
            .expect("default catalog must contain an available pack")
    }

    fn build_report(pack: &AvailablePack, findings: Vec<Finding>, policy: Policy) -> AuditReportV1 {
        let inputs: Vec<ScoreFindingInput<'_>> = findings
            .iter()
            .map(|f| ScoreFindingInput {
                req_id: &f.req_id,
                text: &f.text,
                necessity: f.necessity,
                label: f.label,
                duration: f.duration.as_ref(),
            })
            .collect();
        let coverage_complete = !findings.is_empty();
        let score = score_coverage(
            &inputs,
            policy,
            Some(CoverageStatus {
                coverage_complete,
                omitted_mandatory_count: 0,
            }),
        );
        AuditReportV1 {
            schema_version: localats::AUDIT_REPORT_SCHEMA_VERSION.to_string(),
            model: ModelInfo {
                id: pack.id.clone(),
                version: pack.version.clone(),
                backend: "onnx".to_string(),
                runtime: "CPUExecutionProvider".to_string(),
                sha256: pack.manifest.sha256.clone(),
                fallback_reason: None,
            },
            evaluation_date: "2026-12-28".to_string(),
            document_diagnostics: DocumentDiagnostics {
                resume_words: 20,
                resume_tokens: 30,
                jd_tokens: 20,
                window_count: 1,
                jd_trimmed_from_tokens: None,
                scored_requirements: Some(findings.len()),
                omitted_requirements: Some(0),
                omitted_mandatory_count: Some(0),
                coverage_complete: Some(coverage_complete),
                pdf_layout: None,
                hidden_text_detected: None,
                warnings: Vec::new(),
            },
            timeline: Timeline {
                career_years: 2.0,
                internship_years: 0.0,
                confidence: TimelineConfidence::Complete,
                intervals: Vec::new(),
                excluded_intervals: Vec::new(),
                diagnostics: Vec::new(),
            },
            copy_audit: CopyAudit {
                copied_ratio: 0.0,
                copied_spans: Vec::new(),
                flagged_requirement_ids: Vec::new(),
            },
            findings,
            score,
        }
    }

    fn mk_finding(
        req_id: &str,
        text: &str,
        label: Label,
        duration: Option<DurationInfo>,
    ) -> Finding {
        Finding {
            req_id: req_id.to_string(),
            text: text.to_string(),
            necessity: Necessity::Required,
            label,
            probabilities: Probabilities {
                supported: 0.99,
                partial: 0.005,
                not_evidenced: 0.003,
                contradicted: 0.002,
            },
            confidence: Confidence::High,
            entropy: 0.01,
            evidence_spans: Vec::new(),
            sub_skills: Vec::new(),
            duration,
            trace: FindingTrace {
                neural_label: label,
                rules_applied: Vec::new(),
                final_label: label,
            },
        }
    }

    #[test]
    fn validate_worker_report_accepts_balanced_75_strong_match_and_rejects_tampering() {
        let pack = sample_pack();
        let findings = vec![
            mk_finding(
                "r1",
                "5 years of Python experience",
                Label::Partial,
                Some(DurationInfo {
                    years: 2.0,
                    required: 5.0,
                    timeline_confidence: TimelineConfidence::Complete,
                }),
            ),
            mk_finding("r2", "Experience with Docker", Label::Supported, None),
        ];

        // H-R6-1: Balanced 75% StrongMatch with 1 Partial duration gap MUST validate.
        let balanced_report = build_report(&pack, findings.clone(), Policy::Balanced);
        assert_eq!(balanced_report.score.match_score, 75);
        assert_eq!(balanced_report.score.verdict, Verdict::StrongMatch);
        assert!(validate_worker_report(
            &balanced_report,
            &pack,
            "2026-12-28",
            Policy::Balanced,
            200,
        ));
        // Same balanced score MUST be rejected when parent requested Strict policy.
        assert!(!validate_worker_report(
            &balanced_report,
            &pack,
            "2026-12-28",
            Policy::Strict,
            200,
        ));

        // Legitimate Strict 50% NotStrongMatch MUST validate under Strict.
        let strict_report = build_report(&pack, findings, Policy::Strict);
        assert_eq!(strict_report.score.match_score, 50);
        assert_eq!(strict_report.score.verdict, Verdict::NotStrongMatch);
        assert!(validate_worker_report(
            &strict_report,
            &pack,
            "2026-12-28",
            Policy::Strict,
            200,
        ));

        // Tampered zero-score StrongMatch with empty findings MUST be rejected.
        let mut fake_zero = build_report(&pack, Vec::new(), Policy::Strict);
        fake_zero.document_diagnostics.coverage_complete = Some(true);
        fake_zero.score.verdict = Verdict::StrongMatch;
        assert!(!validate_worker_report(
            &fake_zero,
            &pack,
            "2026-12-28",
            Policy::Strict,
            200,
        ));

        // Tampered match_score MUST be rejected.
        let mut tampered_score = strict_report.clone();
        tampered_score.score.match_score = 100;
        assert!(!validate_worker_report(
            &tampered_score,
            &pack,
            "2026-12-28",
            Policy::Strict,
            200,
        ));

        // M-R8-3: Normalized entropy > 1.0 (e.g. 1.1), > 3 evidence spans, line_number == 0,
        // and invalid attention_mass (> 1.0) MUST all be rejected.
        let mut bad_entropy = strict_report.clone();
        bad_entropy.findings[0].entropy = 1.1;
        assert!(!validate_worker_report(
            &bad_entropy,
            &pack,
            "2026-12-28",
            Policy::Strict,
            200,
        ));
        let mut ok_entropy = strict_report.clone();
        ok_entropy.findings[0].entropy = 1.0;
        assert!(validate_worker_report(
            &ok_entropy,
            &pack,
            "2026-12-28",
            Policy::Strict,
            200,
        ));

        let valid_span = localats::EvidenceSpan {
            quote: "Python".to_string(),
            char_start: 0,
            char_end: 6,
            line_number: 1,
            attention_mass: 0.5,
            source: localats::EvidenceSource::Neural,
        };
        let mut too_many_spans = strict_report.clone();
        too_many_spans.findings[0].evidence_spans = vec![valid_span.clone(); 4];
        assert!(!validate_worker_report(
            &too_many_spans,
            &pack,
            "2026-12-28",
            Policy::Strict,
            200,
        ));

        let mut zero_line = strict_report.clone();
        let mut bad_line_span = valid_span.clone();
        bad_line_span.line_number = 0;
        zero_line.findings[0].evidence_spans = vec![bad_line_span];
        assert!(!validate_worker_report(
            &zero_line,
            &pack,
            "2026-12-28",
            Policy::Strict,
            200,
        ));

        let mut bad_attn = strict_report.clone();
        let mut bad_attn_span = valid_span.clone();
        bad_attn_span.attention_mass = 1.5;
        bad_attn.findings[0].evidence_spans = vec![bad_attn_span];
        assert!(!validate_worker_report(
            &bad_attn,
            &pack,
            "2026-12-28",
            Policy::Strict,
            200,
        ));

        // M-R9-5: Schema-invalid negative numbers (career_years, internship_years, interval
        // months, duration years/required) and out-of-bounds UTF-16 span offsets MUST be rejected.
        let mut neg_career = strict_report.clone();
        neg_career.timeline.career_years = -1.0;
        assert!(!validate_worker_report(
            &neg_career,
            &pack,
            "2026-12-28",
            Policy::Strict,
            200,
        ));

        let mut neg_intern = strict_report.clone();
        neg_intern.timeline.internship_years = -0.5;
        assert!(!validate_worker_report(
            &neg_intern,
            &pack,
            "2026-12-28",
            Policy::Strict,
            200,
        ));

        let mut neg_month = strict_report.clone();
        neg_month
            .timeline
            .intervals
            .push(localats::TimelineInterval {
                quote: "Jan 2020 - Dec 2025".to_string(),
                char_start: 0,
                char_end: 19,
                start_month: -1,
                end_month: 2025 * 12,
                kind: localats::IntervalKind::Work,
            });
        assert!(!validate_worker_report(
            &neg_month,
            &pack,
            "2026-12-28",
            Policy::Strict,
            200,
        ));

        let mut inverted_month = strict_report.clone();
        inverted_month
            .timeline
            .excluded_intervals
            .push(localats::ExcludedInterval {
                quote: "2020 - 2024".to_string(),
                char_start: 0,
                char_end: 11,
                start_month: 2024 * 12,
                end_month: 2020 * 12,
                reason: localats::ExclusionReason::Education,
            });
        assert!(!validate_worker_report(
            &inverted_month,
            &pack,
            "2026-12-28",
            Policy::Strict,
            200,
        ));

        let mut neg_dur_years = strict_report.clone();
        neg_dur_years.findings[0].duration.as_mut().unwrap().years = -1.0;
        assert!(!validate_worker_report(
            &neg_dur_years,
            &pack,
            "2026-12-28",
            Policy::Strict,
            200,
        ));

        let mut neg_dur_req = strict_report.clone();
        neg_dur_req.findings[0].duration.as_mut().unwrap().required = -1.0;
        assert!(!validate_worker_report(
            &neg_dur_req,
            &pack,
            "2026-12-28",
            Policy::Strict,
            200,
        ));

        let mut oob_span = strict_report.clone();
        let mut huge_span = valid_span;
        huge_span.char_end = 9_999_999;
        oob_span.findings[0].evidence_spans = vec![huge_span];
        assert!(!validate_worker_report(
            &oob_span,
            &pack,
            "2026-12-28",
            Policy::Strict,
            200,
        ));

        let mut oob_copy = strict_report.clone();
        oob_copy.copy_audit.copied_spans.push(localats::CopiedSpan {
            quote: "copied".to_string(),
            char_start: 0,
            char_end: 201,
            kind: localats::CopyKind::Verbatim,
        });
        assert!(!validate_worker_report(
            &oob_copy,
            &pack,
            "2026-12-28",
            Policy::Strict,
            200,
        ));
    }

    #[test]
    fn sanitize_worker_error_preserves_typed_codes_with_static_messages() {
        let timeout = sanitize_worker_error("TIMEOUT", "untrusted secret leak");
        assert_eq!(timeout.code, "TIMEOUT");
        assert!(timeout.retryable);
        assert!(!timeout.message.contains("secret"));

        let limit = sanitize_worker_error("FILE_LIMIT_EXCEEDED", "raw path /secret");
        assert_eq!(limit.code, "FILE_LIMIT_EXCEEDED");
        assert!(!limit.message.contains("/secret"));

        let cancelled = sanitize_worker_error("CANCELLED", "raw");
        assert_eq!(cancelled.code, "CANCELLED");

        let unknown = sanitize_worker_error("BOGUS_CODE", "raw");
        assert_eq!(unknown.code, "MODEL_NOT_READY");
    }
}
