//! Optional native ONNX Runtime reader backend (`onnx` feature).
//!
//! Production callers should construct [`OnnxBackend::from_pack`] with a trusted
//! [`crate::router::AvailablePack`] descriptor and initialize the approved ONNX Runtime
//! dynamic library once via [`init_onnx_runtime`] (with an absolute path) so initialization
//! errors stay inside [`crate::Result`] without panicking and conflicting runtimes are rejected.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use ort::session::Session;
use ort::value::Tensor;

use crate::error::{LocalAtsError, Result};
use crate::pack::{
    open_canonical_file_nofollow, read_pack_record_file, read_pack_strict_in_dir,
    read_verified_file_bounded, validate_local_path, validate_manifest,
    verify_pinned_manifest_in_dir, ContainedDir, FileIntegritySpec, ModelManifest,
    MAX_ONNX_MODEL_BYTES,
};
use crate::pipeline::MAX_REQUIREMENTS_PER_AUDIT;
use crate::router::{localats_v2_execution_profile, validate_available_pack, AvailablePack};
use crate::tokenizer::ByteLevelBpeTokenizer;
use crate::types::{Calibration, ModelInfo, ReaderBackend, ReaderInput, ReaderOutput};

#[derive(Debug, Clone, PartialEq, Eq)]
enum OrtInitState {
    Uninitialized,
    Ready(PathBuf),
    /// Set if a dynamic-library load or environment commit fails, preventing any subsequent
    /// retry from touching `ort 2.0.0-rc.13`'s `OnceLock` after a failed initializer.
    Failed,
}

static ORT_INIT_STATE: Mutex<OrtInitState> = Mutex::new(OrtInitState::Uninitialized);

/// Verify that `path` begins with a platform shared-library magic header before passing it to
/// `ort::init_from`, so invalid non-library files fail cleanly without touching `ort`'s global once state.
fn verify_shared_library_header(canonical_path: &Path) -> Result<()> {
    use std::io::Read;
    let (mut file, meta) = open_canonical_file_nofollow(canonical_path).map_err(|_| {
        LocalAtsError::Backend(
            "ONNX Runtime library path must be an existing regular non-symlink file".into(),
        )
    })?;
    if meta.len() < 4 {
        return Err(LocalAtsError::Backend(
            "ONNX Runtime library file is too small to be a valid shared library".into(),
        ));
    }
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic)
        .map_err(|_| LocalAtsError::Backend("Failed reading ONNX Runtime library header".into()))?;
    #[cfg(target_os = "macos")]
    let valid_magic = matches!(
        magic,
        [0xfe, 0xed, 0xfa, 0xce]
            | [0xce, 0xfa, 0xed, 0xfe]
            | [0xfe, 0xed, 0xfa, 0xcf]
            | [0xcf, 0xfa, 0xed, 0xfe]
            | [0xca, 0xfe, 0xba, 0xbe]
            | [0xbe, 0xba, 0xfe, 0xca]
            | [0xca, 0xfe, 0xba, 0xbf]
            | [0xbf, 0xba, 0xfe, 0xca]
    );
    #[cfg(all(unix, not(target_os = "macos")))]
    let valid_magic = magic == [0x7f, b'E', b'L', b'F'];
    #[cfg(windows)]
    let valid_magic = magic[0] == b'M' && magic[1] == b'Z';
    #[cfg(not(any(unix, windows)))]
    let valid_magic = true;

    if !valid_magic {
        return Err(LocalAtsError::Backend(
            "ONNX Runtime library path is not a valid platform shared library".into(),
        ));
    }
    Ok(())
}

/// Execution provider preference for [`OnnxBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExecutionProvider {
    /// Portable CPU execution provider (default).
    #[default]
    Cpu,
    /// Apple CoreML execution provider (requires `onnx-coreml` feature).
    #[cfg(feature = "onnx-coreml")]
    CoreMl,
    /// Windows DirectML execution provider (requires `onnx-directml` feature).
    #[cfg(feature = "onnx-directml")]
    DirectMl,
    /// NVIDIA CUDA execution provider (requires `onnx-cuda` feature).
    #[cfg(feature = "onnx-cuda")]
    Cuda,
}

impl ExecutionProvider {
    /// Canonical ONNX Runtime provider name reported in [`ModelInfo::runtime`].
    #[must_use]
    pub const fn runtime_name(self) -> &'static str {
        match self {
            Self::Cpu => "CPUExecutionProvider",
            #[cfg(feature = "onnx-coreml")]
            Self::CoreMl => "CoreMLExecutionProvider",
            #[cfg(feature = "onnx-directml")]
            Self::DirectMl => "DmlExecutionProvider",
            #[cfg(feature = "onnx-cuda")]
            Self::Cuda => "CUDAExecutionProvider",
        }
    }
}

/// Initialize the approved dynamic ONNX Runtime shared library once without panicking.
///
/// Enforces an absolute regular non-symlink shared-library path, pins its canonical identity in
/// process-global synchronized state, rejects committed external initialization and conflicting
/// re-initialization attempts, and poisons local init state on load failure so `ort`'s once-lock
/// is never retried in an invalid state.
///
/// Callers must invoke `init_onnx_runtime` once at startup before calling any `ort` APIs directly.
pub fn init_onnx_runtime(dylib_path: impl AsRef<Path>) -> Result<()> {
    let path = dylib_path.as_ref();
    validate_local_path(path)?;
    if !path.is_absolute() {
        return Err(LocalAtsError::InvalidInput(
            "ONNX Runtime library path must be an absolute path".into(),
        ));
    }
    let meta = std::fs::symlink_metadata(path).map_err(|_| {
        LocalAtsError::Backend("ONNX Runtime library path must be an existing regular file".into())
    })?;
    if !meta.file_type().is_file() || meta.file_type().is_symlink() {
        return Err(LocalAtsError::Backend(
            "ONNX Runtime library path must be an existing regular non-symlink file".into(),
        ));
    }
    let canonical = std::fs::canonicalize(path)?;
    let mut guard = ORT_INIT_STATE
        .lock()
        .map_err(|_| LocalAtsError::State("ONNX Runtime lock poisoned".into()))?;
    match &*guard {
        OrtInitState::Ready(existing) if existing == &canonical => return Ok(()),
        OrtInitState::Ready(_) => {
            return Err(LocalAtsError::State(
                "ONNX Runtime is already initialized with a different library".into(),
            ));
        }
        OrtInitState::Failed => {
            return Err(LocalAtsError::State(
                "ONNX Runtime initialization previously failed in this process".into(),
            ));
        }
        OrtInitState::Uninitialized => {}
    }

    // Validate shared-library header BEFORE touching `ort::init_from`, so non-library files
    // return a clean `Backend` error without permanently poisoning `ort`'s process-global lock.
    verify_shared_library_header(&canonical)?;

    let builder = match ort::init_from(&canonical) {
        Ok(b) => b,
        Err(e) => {
            *guard = OrtInitState::Failed;
            return Err(LocalAtsError::Backend(format!(
                "Failed to load ONNX Runtime library: {e}"
            )));
        }
    };
    // Disable ONNX Runtime telemetry explicitly so official Windows/desktop builds stay
    // strictly offline and never emit ETW/network telemetry events.
    if !builder.with_telemetry(false).commit() {
        *guard = OrtInitState::Failed;
        return Err(LocalAtsError::State(
            "ONNX Runtime global environment was already initialized externally".into(),
        ));
    }
    *guard = OrtInitState::Ready(canonical);
    Ok(())
}

fn ensure_ort_runtime_ready(explicit_dylib: Option<&Path>) -> Result<()> {
    if let Some(p) = explicit_dylib {
        return init_onnx_runtime(p);
    }
    {
        let guard = ORT_INIT_STATE
            .lock()
            .map_err(|_| LocalAtsError::State("ONNX Runtime lock poisoned".into()))?;
        match &*guard {
            OrtInitState::Ready(_) => return Ok(()),
            OrtInitState::Failed => {
                return Err(LocalAtsError::State(
                    "ONNX Runtime initialization previously failed in this process".into(),
                ));
            }
            OrtInitState::Uninitialized => {}
        }
    }
    if let Ok(env_path) = std::env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(env_path);
        return init_onnx_runtime(&p);
    }
    Err(LocalAtsError::Backend(
        "ONNX Runtime is not initialized; call init_onnx_runtime() or set ORT_DYLIB_PATH".into(),
    ))
}

/// Configuration options for [`OnnxBackend`].
#[derive(Debug, Clone, Default)]
pub struct OnnxOptions {
    /// Optional absolute path to the approved `libonnxruntime` dynamic library.
    pub runtime_library_path: Option<PathBuf>,
    /// Optional explicit path to `tokenizer.json`.
    pub tokenizer_path: Option<PathBuf>,
    /// Optional override for `max_tokens` (`8..=7999`).
    pub max_tokens: Option<usize>,
    /// Optional override for `window_max_tokens` (`8..=7999`).
    pub window_max_tokens: Option<usize>,
    /// Optional override for `window_overlap_tokens` (`0..=7999`).
    pub window_overlap_tokens: Option<usize>,
    /// Optional intra-op thread count for CPU execution.
    pub intra_threads: Option<usize>,
    /// Require and verify `ready.json` inside the pack directory (used for default shared-cache installs).
    pub require_ready_marker: bool,
    /// Execution provider preference (defaults to [`ExecutionProvider::Cpu`]).
    pub execution_provider: ExecutionProvider,
}

#[derive(Debug, Clone)]
enum TrustSource {
    PinnedPack(Box<AvailablePack>),
    TrustedCustom {
        manifest: Box<ModelManifest>,
        tokenizer_bytes: Option<u64>,
    },
}

/// Native ONNX Runtime backend implementing [`ReaderBackend`].
pub struct OnnxBackend {
    path: PathBuf,
    pinned_dir: Option<ContainedDir>,
    trust: TrustSource,
    options: OnnxOptions,
    manifest: Option<ModelManifest>,
    tokenizer: Option<ByteLevelBpeTokenizer>,
    calibration: Calibration,
    max_tokens: usize,
    window_max_tokens: Option<usize>,
    window_overlap_tokens: Option<usize>,
    session: Option<Session>,
    runtime_name: String,
    fallback_reason: Option<String>,
}

impl OnnxBackend {
    fn validate_options(options: &OnnxOptions) -> Result<()> {
        if let Some(v) = options.max_tokens {
            if !(8..=7999).contains(&v) {
                return Err(LocalAtsError::InvalidInput(
                    "max_tokens must be an integer between 8 and 7999".into(),
                ));
            }
        }
        if let Some(v) = options.window_max_tokens {
            if !(8..=7999).contains(&v) {
                return Err(LocalAtsError::InvalidInput(
                    "window_max_tokens must be an integer between 8 and 7999".into(),
                ));
            }
        }
        if let Some(v) = options.window_overlap_tokens {
            if v > 7999 {
                return Err(LocalAtsError::InvalidInput(
                    "window_overlap_tokens must be an integer between 0 and 7999".into(),
                ));
            }
        }
        Ok(())
    }

    fn validate_effective_token_bounds(
        manifest_max_tokens: usize,
        default_max: usize,
        default_win: usize,
        default_overlap: usize,
        options: &OnnxOptions,
    ) -> Result<(usize, usize, usize)> {
        let max_tokens = options.max_tokens.unwrap_or(default_max);
        let window_max_tokens = options.window_max_tokens.unwrap_or(default_win);
        let window_overlap_tokens = options.window_overlap_tokens.unwrap_or(default_overlap);
        if !(8 <= window_max_tokens
            && window_max_tokens <= max_tokens
            && max_tokens <= manifest_max_tokens)
            || window_overlap_tokens >= window_max_tokens
        {
            return Err(LocalAtsError::InvalidInput(
                "Effective token profile exceeds manifest bounds or has invalid window overlap"
                    .into(),
            ));
        }
        Ok((max_tokens, window_max_tokens, window_overlap_tokens))
    }

    fn validate_effective_profile(
        pack: &AvailablePack,
        options: &OnnxOptions,
    ) -> Result<(usize, Option<usize>, Option<usize>)> {
        let manifest = validate_available_pack(pack)?;
        if !manifest.filename.ends_with(".onnx") {
            return Err(LocalAtsError::InvalidManifest(
                "Expected an ONNX model pack".into(),
            ));
        }
        let (max_tokens, window_max_tokens, window_overlap_tokens) =
            Self::validate_effective_token_bounds(
                manifest.max_tokens,
                pack.execution_profile.max_tokens,
                pack.execution_profile.window_max_tokens,
                pack.execution_profile.window_overlap_tokens,
                options,
            )?;
        Ok((
            max_tokens,
            Some(window_max_tokens),
            Some(window_overlap_tokens),
        ))
    }

    /// Production constructor: binds an existing pack `directory` to a trusted [`AvailablePack`].
    ///
    /// On [`ReaderBackend::load`], requires `directory` to be an actual non-symlink directory,
    /// verifies `model_manifest.json` against `pack.manifest`, preserves `pack.execution_profile`,
    /// verifies `tokenizer.json` exact byte length and SHA-256, verifies `.onnx` exact byte length
    /// and SHA-256, and optionally verifies `ready.json`.
    pub fn from_pack(
        directory: impl AsRef<Path>,
        pack: AvailablePack,
        options: OnnxOptions,
    ) -> Result<Self> {
        Self::validate_options(&options)?;
        validate_local_path(directory.as_ref())?;
        let (max_tokens, window_max_tokens, window_overlap_tokens) =
            Self::validate_effective_profile(&pack, &options)?;
        let runtime_name = options.execution_provider.runtime_name().to_string();
        Ok(Self {
            path: directory.as_ref().to_path_buf(),
            pinned_dir: None,
            trust: TrustSource::PinnedPack(Box::new(pack)),
            options,
            manifest: None,
            tokenizer: None,
            calibration: Calibration::default(),
            max_tokens,
            window_max_tokens,
            window_overlap_tokens,
            session: None,
            runtime_name,
            fallback_reason: None,
        })
    }

    /// Production constructor binding an already-opened [`ContainedDir`] handle directly to a
    /// trusted [`AvailablePack`], eliminating any pathname reopen between directory identity checks
    /// and model loading.
    pub fn from_pack_dir(
        directory: ContainedDir,
        pack: AvailablePack,
        options: OnnxOptions,
    ) -> Result<Self> {
        Self::validate_options(&options)?;
        let (max_tokens, window_max_tokens, window_overlap_tokens) =
            Self::validate_effective_profile(&pack, &options)?;
        let runtime_name = options.execution_provider.runtime_name().to_string();
        Ok(Self {
            path: PathBuf::new(),
            pinned_dir: Some(directory),
            trust: TrustSource::PinnedPack(Box::new(pack)),
            options,
            manifest: None,
            tokenizer: None,
            calibration: Calibration::default(),
            max_tokens,
            window_max_tokens,
            window_overlap_tokens,
            session: None,
            runtime_name,
            fallback_reason: None,
        })
    }

    /// Advanced constructor for an explicitly trusted custom [`ModelManifest`].
    ///
    /// Never reads an untrusted co-located `model_manifest.json` for expected digests: the caller
    /// supplies the trusted `manifest` independently, and `manifest.tokenizer_sha256` is required.
    pub fn from_custom_manifest(
        path: impl AsRef<Path>,
        trusted_manifest: ModelManifest,
        tokenizer_bytes: Option<u64>,
        options: OnnxOptions,
    ) -> Result<Self> {
        Self::validate_options(&options)?;
        validate_local_path(path.as_ref())?;
        let manifest = validate_manifest(&trusted_manifest)?;
        if !manifest.filename.ends_with(".onnx") {
            return Err(LocalAtsError::InvalidManifest(
                "Expected an ONNX model manifest".into(),
            ));
        }
        if manifest.tokenizer_sha256.is_none() {
            return Err(LocalAtsError::IntegrityFailed(
                "Trusted custom manifest must pin tokenizerSha256".into(),
            ));
        }
        let profile = localats_v2_execution_profile();
        let default_max = manifest.max_tokens.min(profile.max_tokens);
        let default_win = manifest
            .window_max_tokens
            .unwrap_or(profile.window_max_tokens)
            .min(default_max);
        let default_overlap = manifest
            .window_overlap_tokens
            .unwrap_or(profile.window_overlap_tokens);
        let (max_tokens, window_max_tokens, window_overlap_tokens) =
            Self::validate_effective_token_bounds(
                manifest.max_tokens,
                default_max,
                default_win,
                default_overlap,
                &options,
            )?;
        let runtime_name = options.execution_provider.runtime_name().to_string();
        Ok(Self {
            path: path.as_ref().to_path_buf(),
            pinned_dir: None,
            trust: TrustSource::TrustedCustom {
                manifest: Box::new(manifest),
                tokenizer_bytes,
            },
            max_tokens,
            window_max_tokens: Some(window_max_tokens),
            window_overlap_tokens: Some(window_overlap_tokens),
            options,
            manifest: None,
            tokenizer: None,
            calibration: Calibration::default(),
            session: None,
            runtime_name,
            fallback_reason: None,
        })
    }

    /// Return the loaded manifest, if [`ReaderBackend::load`] has succeeded.
    #[must_use]
    pub fn manifest(&self) -> Option<&ModelManifest> {
        self.manifest.as_ref()
    }
}

fn build_session_with_ep(
    raw: &[u8],
    intra_threads: Option<usize>,
    requested_ep: ExecutionProvider,
) -> Result<(Session, String, Option<String>)> {
    let make_base = || -> Result<ort::session::builder::SessionBuilder> {
        let mut builder = Session::builder().map_err(|e| LocalAtsError::Backend(e.to_string()))?;
        if let Some(threads) = intra_threads {
            builder = builder
                .with_intra_threads(threads)
                .map_err(|e| LocalAtsError::Backend(e.to_string()))?;
        }
        Ok(builder)
    };

    match requested_ep {
        ExecutionProvider::Cpu => {
            let session = make_base()?
                .with_execution_providers([ort::ep::CPU::default().build().error_on_failure()])
                .map_err(|e| LocalAtsError::Backend(e.to_string()))?
                .commit_from_memory(raw)
                .map_err(|e| LocalAtsError::Backend(e.to_string()))?;
            Ok((session, "CPUExecutionProvider".to_string(), None))
        }
        #[cfg(any(
            feature = "onnx-coreml",
            feature = "onnx-directml",
            feature = "onnx-cuda"
        ))]
        hw_ep => {
            let hw_attempt: Result<Session> = (|| {
                // Disable silent CPU graph fallback so hardware EP claims reflect true full-graph
                // hardware placement; otherwise fall back explicitly to CPU with fallback_reason.
                let builder = make_base()?
                    .with_disable_cpu_fallback()
                    .map_err(|e| LocalAtsError::Backend(e.to_string()))?;
                let mut configured = match hw_ep {
                    ExecutionProvider::Cpu => unreachable!(),
                    #[cfg(feature = "onnx-coreml")]
                    ExecutionProvider::CoreMl => builder
                        .with_execution_providers([ort::ep::CoreML::default()
                            .build()
                            .error_on_failure()])
                        .map_err(|e| LocalAtsError::Backend(e.to_string()))?,
                    #[cfg(feature = "onnx-directml")]
                    ExecutionProvider::DirectMl => builder
                        .with_memory_pattern(false)
                        .map_err(|e| LocalAtsError::Backend(e.to_string()))?
                        .with_parallel_execution(false)
                        .map_err(|e| LocalAtsError::Backend(e.to_string()))?
                        .with_execution_providers([ort::ep::DirectML::default()
                            .build()
                            .error_on_failure()])
                        .map_err(|e| LocalAtsError::Backend(e.to_string()))?,
                    #[cfg(feature = "onnx-cuda")]
                    ExecutionProvider::Cuda => builder
                        .with_execution_providers([ort::ep::CUDA::default()
                            .build()
                            .error_on_failure()])
                        .map_err(|e| LocalAtsError::Backend(e.to_string()))?,
                };
                configured
                    .commit_from_memory(raw)
                    .map_err(|e| LocalAtsError::Backend(e.to_string()))
            })();

            match hw_attempt {
                Ok(session) => Ok((session, hw_ep.runtime_name().to_string(), None)),
                Err(_) => {
                    let cpu_session = make_base()?
                        .with_execution_providers([ort::ep::CPU::default()
                            .build()
                            .error_on_failure()])
                        .map_err(|e| LocalAtsError::Backend(e.to_string()))?
                        .commit_from_memory(raw)
                        .map_err(|e| LocalAtsError::Backend(e.to_string()))?;
                    let reason = format!(
                        "Requested {} unavailable; fell back to CPUExecutionProvider",
                        hw_ep.runtime_name()
                    );
                    Ok((
                        cpu_session,
                        "CPUExecutionProvider".to_string(),
                        Some(reason),
                    ))
                }
            }
        }
    }
}

fn null_probability_for_row(row: &[f64], resume_start: usize, input_length: usize) -> Result<f64> {
    let end = input_length.saturating_sub(1);
    if resume_start > end || input_length >= row.len() {
        return Err(LocalAtsError::InvalidReaderOutput(
            "Unexpected ONNX evidence_logits dimensions".into(),
        ));
    }
    let mut values: Vec<f64> = Vec::with_capacity((end - resume_start) + 1);
    values.extend_from_slice(&row[resume_start..end]);
    values.push(row[input_length]);
    if !values.iter().all(|v| v.is_finite()) {
        return Err(LocalAtsError::InvalidReaderOutput(
            "ONNX returned non-finite logits".into(),
        ));
    }
    let peak = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut exps = Vec::with_capacity(values.len());
    let mut total = 0.0_f64;
    for v in values {
        let e = (v - peak).exp();
        exps.push(e);
        total += e;
    }
    if !total.is_finite() || total <= 0.0 {
        return Err(LocalAtsError::InvalidReaderOutput(
            "ONNX returned non-finite logits".into(),
        ));
    }
    Ok(exps[exps.len() - 1] / total)
}

fn validate_aux_1d_or_2d_shape(
    shape: &[i64],
    req_count_i64: i64,
    data_len: usize,
    req_count: usize,
) -> bool {
    let shape_ok = (shape.len() == 1 && shape[0] == req_count_i64)
        || (shape.len() == 2 && shape[0] == req_count_i64 && shape[1] == 1);
    shape_ok && data_len == req_count
}

impl ReaderBackend for OnnxBackend {
    fn tokenizer(&self) -> Result<&ByteLevelBpeTokenizer> {
        self.tokenizer
            .as_ref()
            .ok_or_else(|| LocalAtsError::State("Load the LocalATS reader first".into()))
    }

    fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    fn window_max_tokens(&self) -> Option<usize> {
        self.window_max_tokens
    }

    fn window_overlap_tokens(&self) -> Option<usize> {
        self.window_overlap_tokens
    }

    fn jd_only_bio(&self) -> bool {
        self.manifest
            .as_ref()
            .is_some_and(ModelManifest::jd_only_bio_enabled)
    }

    fn calibration(&self) -> &Calibration {
        &self.calibration
    }

    fn load(&mut self) -> Result<()> {
        if self.session.is_some() {
            return Ok(());
        }
        self.dispose();

        let (manifest, tokenizer, raw, effective_max, effective_win, effective_overlap) =
            match &self.trust {
                TrustSource::PinnedPack(pack) => {
                    // Use the pre-opened retained ContainedDir handle if provided (zero pathname
                    // reopen), otherwise atomically open `self.path` without following symlinks.
                    let opened_dir: Option<ContainedDir> = if self.pinned_dir.is_some() {
                        None
                    } else {
                        Some(ContainedDir::open(&self.path).map_err(|_| {
                            LocalAtsError::IntegrityFailed(
                                "Model pack path must be an existing non-symlink directory".into(),
                            )
                        })?)
                    };
                    let pack_dir = self
                        .pinned_dir
                        .as_ref()
                        .or(opened_dir.as_ref())
                        .expect("either pinned_dir or opened_dir is Some");
                    verify_pinned_manifest_in_dir(pack_dir, &pack.manifest)?;
                    if self.options.require_ready_marker {
                        let expected_marker = serde_json::json!({
                            "modelId": pack.id,
                            "modelVersion": pack.version,
                            "modelSha256": pack.manifest.sha256,
                            "tokenizerSha256": pack.manifest.tokenizer_sha256,
                            "executionProfileId": pack.execution_profile.id,
                            "runtime": "node-cpu",
                        });
                        let (rf, rm) = pack_dir.open_child_nofollow("ready.json")?;
                        let actual = read_pack_record_file(rf, &rm)?;
                        if actual != expected_marker {
                            return Err(LocalAtsError::IntegrityFailed(
                                "Invalid model pack ready marker".into(),
                            ));
                        }
                    }
                    let (manifest, tokenizer) = read_pack_strict_in_dir(
                        pack_dir,
                        &pack.manifest,
                        self.options.tokenizer_path.as_deref(),
                        Some(pack.tokenizer_bytes),
                        true,
                    )?;
                    let (mf, mm) = pack_dir.open_child_nofollow(&manifest.filename)?;
                    let raw = read_verified_file_bounded(
                        mf,
                        &mm,
                        &FileIntegritySpec {
                            bytes: manifest.bytes,
                            sha256: manifest.sha256.clone(),
                        },
                        MAX_ONNX_MODEL_BYTES,
                    )?;
                    // Preserve the pinned pack descriptor's execution profile unless explicitly overridden.
                    let max_tok = manifest.max_tokens.min(
                        self.options
                            .max_tokens
                            .unwrap_or(pack.execution_profile.max_tokens),
                    );
                    let win_tok = self
                        .options
                        .window_max_tokens
                        .unwrap_or(pack.execution_profile.window_max_tokens);
                    let ov_tok = self
                        .options
                        .window_overlap_tokens
                        .unwrap_or(pack.execution_profile.window_overlap_tokens);
                    (manifest, tokenizer, raw, max_tok, win_tok, ov_tok)
                }
                TrustSource::TrustedCustom {
                    manifest: trusted_manifest,
                    tokenizer_bytes,
                } => {
                    let (dir_handle, weight_filename) = match ContainedDir::open(&self.path) {
                        Ok(dir) => (dir, trusted_manifest.filename.clone()),
                        Err(_) => {
                            let parent_dir = match self.path.parent() {
                                Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
                                _ => PathBuf::from("."),
                            };
                            let fname = self
                                .path
                                .file_name()
                                .and_then(|s| s.to_str())
                                .ok_or_else(|| {
                                    LocalAtsError::InvalidInput(
                                        "Custom model path must name a regular file".into(),
                                    )
                                })?
                                .to_string();
                            (ContainedDir::open(&parent_dir)?, fname)
                        }
                    };
                    let (manifest, tokenizer) = read_pack_strict_in_dir(
                        &dir_handle,
                        trusted_manifest,
                        self.options.tokenizer_path.as_deref(),
                        *tokenizer_bytes,
                        true,
                    )?;
                    let (mf, mm) = dir_handle.open_child_nofollow(&weight_filename)?;
                    let raw = read_verified_file_bounded(
                        mf,
                        &mm,
                        &FileIntegritySpec {
                            bytes: manifest.bytes,
                            sha256: manifest.sha256.clone(),
                        },
                        MAX_ONNX_MODEL_BYTES,
                    )?;
                    let max_tok = self.max_tokens;
                    let win_tok = self.window_max_tokens.unwrap_or(max_tok);
                    let ov_tok = self.window_overlap_tokens.unwrap_or(0);
                    (manifest, tokenizer, raw, max_tok, win_tok, ov_tok)
                }
            };

        ensure_ort_runtime_ready(self.options.runtime_library_path.as_deref())?;

        let (session, runtime_name, fallback_reason) = build_session_with_ep(
            &raw,
            self.options.intra_threads,
            self.options.execution_provider,
        )?;

        self.max_tokens = effective_max;
        self.window_max_tokens = Some(effective_win);
        self.window_overlap_tokens = Some(effective_overlap);
        self.calibration = manifest.calibration.clone();
        self.runtime_name = runtime_name;
        self.fallback_reason = fallback_reason;
        self.manifest = Some(manifest);
        self.tokenizer = Some(tokenizer);
        self.session = Some(session);
        Ok(())
    }

    fn score(&mut self, request: &ReaderInput) -> Result<ReaderOutput> {
        let Some(session) = self.session.as_mut() else {
            return Err(LocalAtsError::State(
                "Load the LocalATS reader first".into(),
            ));
        };
        let length = request.input_ids.len();
        if length == 0 || length > self.max_tokens {
            return Err(LocalAtsError::InvalidInput(
                "Reader input length is empty or exceeds max_tokens".into(),
            ));
        }
        let start = request.resume_start;
        if start > length {
            return Err(LocalAtsError::InvalidInput(
                "Reader resume_start exceeds input_ids length".into(),
            ));
        }
        let placeholder = request.membership.is_empty();
        let req_count = if placeholder {
            1
        } else {
            request.membership.len()
        };
        if req_count > MAX_REQUIREMENTS_PER_AUDIT {
            return Err(LocalAtsError::LimitExceeded(
                "Reader requirement count exceeds maximum audit limit".into(),
            ));
        }
        let flat_len = req_count.checked_mul(length).ok_or_else(|| {
            LocalAtsError::LimitExceeded("Membership tensor size overflow".into())
        })?;
        for row in &request.membership {
            if row.len() != length {
                return Err(LocalAtsError::InvalidInput(
                    "Membership row length does not match input_ids".into(),
                ));
            }
        }

        let input_ids_vec: Vec<i64> = request.input_ids.iter().map(|&id| i64::from(id)).collect();
        let attention_mask_vec: Vec<i64> = vec![1i64; length];
        let resume_mask_vec: Vec<f32> = (0..length)
            .map(|i| {
                if i >= start && i + 1 < length {
                    1.0_f32
                } else {
                    0.0_f32
                }
            })
            .collect();
        let mut membership_flat: Vec<f32> = Vec::new();
        membership_flat.try_reserve_exact(flat_len).map_err(|_| {
            LocalAtsError::LimitExceeded("Unable to allocate membership tensor".into())
        })?;
        if placeholder {
            membership_flat.resize(length, 0.0_f32);
        } else {
            for row in &request.membership {
                membership_flat.extend_from_slice(row);
            }
        }

        let input_ids = Tensor::from_array(([1usize, length], input_ids_vec))
            .map_err(|e| LocalAtsError::Backend(e.to_string()))?;
        let attention_mask = Tensor::from_array(([1usize, length], attention_mask_vec))
            .map_err(|e| LocalAtsError::Backend(e.to_string()))?;
        let resume_mask = Tensor::from_array(([1usize, length], resume_mask_vec))
            .map_err(|e| LocalAtsError::Backend(e.to_string()))?;
        let req_membership = Tensor::from_array(([req_count, length], membership_flat))
            .map_err(|e| LocalAtsError::Backend(e.to_string()))?;

        let outputs = session
            .run(ort::inputs![
                "input_ids" => input_ids,
                "attention_mask" => attention_mask,
                "resume_mask" => resume_mask,
                "req_membership" => req_membership,
            ])
            .map_err(|e| LocalAtsError::Backend(e.to_string()))?;

        let length_i64 = i64::try_from(length)
            .map_err(|_| LocalAtsError::LimitExceeded("Input length overflow".into()))?;
        let req_count_i64 = i64::try_from(req_count)
            .map_err(|_| LocalAtsError::LimitExceeded("Requirement count overflow".into()))?;

        // Extract BIO logits: [1, length, 5] and verify all values are finite directly.
        let (bio_shape, bio_data) = outputs
            .get("req_bio_logits")
            .ok_or_else(|| {
                LocalAtsError::InvalidReaderOutput("Missing req_bio_logits output".into())
            })?
            .try_extract_tensor::<f32>()
            .map_err(|e| LocalAtsError::Backend(e.to_string()))?;
        let expected_bio = length
            .checked_mul(5)
            .ok_or_else(|| LocalAtsError::LimitExceeded("BIO tensor size overflow".into()))?;
        if bio_shape.len() != 3
            || bio_shape[0] != 1
            || bio_shape[1] != length_i64
            || bio_shape[2] != 5
            || bio_data.len() != expected_bio
        {
            return Err(LocalAtsError::InvalidReaderOutput(
                "Unexpected ONNX req_bio_logits dimensions".into(),
            ));
        }
        if !bio_data.iter().all(|v| v.is_finite()) {
            return Err(LocalAtsError::InvalidReaderOutput(
                "ONNX returned non-finite BIO logits".into(),
            ));
        }
        let mut bio = Vec::with_capacity(length);
        for chunk in bio_data.as_chunks::<5>().0 {
            bio.push([
                f64::from(chunk[0]),
                f64::from(chunk[1]),
                f64::from(chunk[2]),
                f64::from(chunk[3]),
                f64::from(chunk[4]),
            ]);
        }

        if placeholder {
            return Ok(ReaderOutput {
                bio,
                support: Vec::new(),
                evidence: Vec::new(),
                null_evidence_prob: None,
                evidence_null_logits: None,
            });
        }

        // Extract support logits: [req_count, 4] and verify all values are finite directly.
        let (sup_shape, sup_data) = outputs
            .get("support_logits")
            .ok_or_else(|| {
                LocalAtsError::InvalidReaderOutput("Missing support_logits output".into())
            })?
            .try_extract_tensor::<f32>()
            .map_err(|e| LocalAtsError::Backend(e.to_string()))?;
        let expected_sup = req_count
            .checked_mul(4)
            .ok_or_else(|| LocalAtsError::LimitExceeded("Support tensor size overflow".into()))?;
        if sup_shape.len() != 2
            || sup_shape[0] != req_count_i64
            || sup_shape[1] != 4
            || sup_data.len() != expected_sup
        {
            return Err(LocalAtsError::InvalidReaderOutput(
                "Unexpected ONNX support_logits dimensions".into(),
            ));
        }
        if !sup_data.iter().all(|v| v.is_finite()) {
            return Err(LocalAtsError::InvalidReaderOutput(
                "ONNX returned non-finite support logits".into(),
            ));
        }
        let mut support = Vec::with_capacity(req_count);
        for chunk in sup_data.as_chunks::<4>().0 {
            support.push([
                f64::from(chunk[0]),
                f64::from(chunk[1]),
                f64::from(chunk[2]),
                f64::from(chunk[3]),
            ]);
        }

        // Extract evidence logits: [req_count, length] or [req_count, length + 1] and verify finite.
        let (ev_shape, ev_data) = outputs
            .get("evidence_logits")
            .ok_or_else(|| {
                LocalAtsError::InvalidReaderOutput("Missing evidence_logits output".into())
            })?
            .try_extract_tensor::<f32>()
            .map_err(|e| LocalAtsError::Backend(e.to_string()))?;
        let ev_width_i64 = if ev_shape.len() == 2 { ev_shape[1] } else { -1 };
        if ev_shape.len() != 2
            || ev_shape[0] != req_count_i64
            || (ev_width_i64 != length_i64 && ev_width_i64 != length_i64 + 1)
        {
            return Err(LocalAtsError::InvalidReaderOutput(
                "Unexpected ONNX evidence_logits dimensions".into(),
            ));
        }
        let ev_width = usize::try_from(ev_width_i64)
            .map_err(|_| LocalAtsError::InvalidReaderOutput("Negative evidence width".into()))?;
        let expected_ev = req_count
            .checked_mul(ev_width)
            .ok_or_else(|| LocalAtsError::LimitExceeded("Evidence tensor size overflow".into()))?;
        if ev_width == 0 || ev_data.len() != expected_ev {
            return Err(LocalAtsError::InvalidReaderOutput(
                "Unexpected ONNX evidence_logits dimensions".into(),
            ));
        }
        if !ev_data.iter().all(|v| v.is_finite()) {
            return Err(LocalAtsError::InvalidReaderOutput(
                "ONNX returned non-finite evidence logits".into(),
            ));
        }
        let mut evidence = Vec::with_capacity(req_count);
        for chunk in ev_data.chunks_exact(ev_width) {
            evidence.push(chunk.iter().map(|&v| f64::from(v)).collect::<Vec<f64>>());
        }

        // Validate auxiliary null_evidence_prob shape & range whenever present.
        let aux_null_prob: Option<Vec<f64>> = if let Some(val) = outputs.get("null_evidence_prob") {
            let (shape, data) = val
                .try_extract_tensor::<f32>()
                .map_err(|e| LocalAtsError::Backend(e.to_string()))?;
            if !validate_aux_1d_or_2d_shape(shape, req_count_i64, data.len(), req_count) {
                return Err(LocalAtsError::InvalidReaderOutput(
                    "Unexpected ONNX null_evidence_prob dimensions".into(),
                ));
            }
            let parsed: Vec<f64> = data.iter().map(|&v| f64::from(v)).collect();
            if !parsed
                .iter()
                .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v))
            {
                return Err(LocalAtsError::InvalidReaderOutput(
                    "ONNX returned invalid null evidence probability".into(),
                ));
            }
            Some(parsed)
        } else {
            None
        };

        let null_evidence_prob: Option<Vec<f64>> = if !evidence.is_empty() && ev_width == length + 1
        {
            let mut probs = Vec::with_capacity(evidence.len());
            for row in &evidence {
                probs.push(null_probability_for_row(row, start, length)?);
            }
            Some(probs)
        } else {
            aux_null_prob
        };

        let mut evidence_null_logits: Option<Vec<f64>> = None;
        if let Some(val) = outputs.get("evidence_null_logits") {
            let (shape, data) = val
                .try_extract_tensor::<f32>()
                .map_err(|e| LocalAtsError::Backend(e.to_string()))?;
            if !validate_aux_1d_or_2d_shape(shape, req_count_i64, data.len(), req_count) {
                return Err(LocalAtsError::InvalidReaderOutput(
                    "Unexpected ONNX evidence_null_logits dimensions".into(),
                ));
            }
            let parsed: Vec<f64> = data.iter().map(|&v| f64::from(v)).collect();
            if !parsed.iter().all(|v| v.is_finite()) {
                return Err(LocalAtsError::InvalidReaderOutput(
                    "ONNX returned non-finite logits".into(),
                ));
            }
            evidence_null_logits = Some(parsed);
        }

        // L-R8-2: When the trusted manifest declares `includeNullSlot=true`, require an explicit
        // null evidence signal (either width `length + 1` or auxiliary `null_evidence_prob` /
        // `evidence_null_logits`) instead of silently accepting a sequence-width tensor alone.
        let requires_null_signal =
            self.manifest.as_ref().and_then(|m| m.include_null_slot) == Some(true);
        if requires_null_signal
            && !evidence.is_empty()
            && null_evidence_prob.is_none()
            && evidence_null_logits.is_none()
        {
            return Err(LocalAtsError::InvalidReaderOutput(
                "Model manifest declares includeNullSlot=true but ONNX output omitted null evidence signal"
                    .into(),
            ));
        }

        Ok(ReaderOutput {
            bio,
            support,
            evidence,
            null_evidence_prob,
            evidence_null_logits,
        })
    }

    fn dispose(&mut self) {
        self.session = None;
        self.manifest = None;
        self.tokenizer = None;
        self.calibration = Calibration::default();
        self.fallback_reason = None;
    }

    fn get_info(&self) -> Result<ModelInfo> {
        let Some(ref manifest) = self.manifest else {
            return Err(LocalAtsError::State(
                "Load the LocalATS reader first".into(),
            ));
        };
        if self.session.is_none() {
            return Err(LocalAtsError::State(
                "Load the LocalATS reader first".into(),
            ));
        }
        Ok(ModelInfo {
            id: manifest.id.clone(),
            version: manifest.version.clone(),
            backend: "onnx".to_string(),
            runtime: self.runtime_name.clone(),
            sha256: manifest.sha256.clone(),
            fallback_reason: self.fallback_reason.clone(),
        })
    }
}
