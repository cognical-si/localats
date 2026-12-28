//! Local model manifest validation, capability-based TOCTOU-free file opens, and pinned SHA-256 verification.

use std::collections::HashSet;
#[cfg(feature = "native-fs")]
use std::fs::{File, Metadata, OpenOptions};
#[cfg(feature = "native-fs")]
use std::io::Read;
#[cfg(feature = "native-fs")]
use std::path::{Component, Path, PathBuf};
use std::sync::LazyLock;

#[cfg(feature = "native-fs")]
use cap_primitives::fs::{
    open as cap_open, open_dir_nofollow, stat as cap_stat, FollowSymlinks,
    OpenOptions as CapOpenOptions,
};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::error::{LocalAtsError, Result};
use crate::text::encode_hex_lower;
#[cfg(feature = "native-fs")]
use crate::tokenizer::ByteLevelBpeTokenizer;
use crate::types::{Calibration, ModelInfo};

/// Maximum permitted size for JSON metadata files (`model_manifest.json`, `ready.json`).
pub const MAX_PACK_RECORD_BYTES: u64 = 64 * 1024;

/// Maximum permitted size for input resume/JD text documents and tokenizers (25 MiB).
pub const MAX_DOCUMENT_FILE_BYTES: u64 = 25 * 1024 * 1024;

/// Maximum permitted size for an ONNX model buffered into memory (512 MiB).
pub const MAX_ONNX_MODEL_BYTES: u64 = 512 * 1024 * 1024;

const MAX_SAFE_INTEGER: u64 = 9_007_199_254_740_991; // 2^53 - 1

static MODEL_ID_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^localats-v[12]-[a-z0-9]+(?:-[a-z0-9]+)*$").unwrap());
static VERSION_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[12]\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$").unwrap());
static SHA256_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[0-9a-f]{64}$").unwrap());

static MANIFEST_KEYS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    [
        "schemaVersion",
        "id",
        "version",
        "filename",
        "bytes",
        "sha256",
        "tokenizerSha256",
        "maxTokens",
        "windowMaxTokens",
        "windowOverlapTokens",
        "reduce_range",
        "jdOnlyBio",
        "jdOnlyBioPass",
        "includeNullSlot",
        "supportHeadType",
        "calibration",
    ]
    .into_iter()
    .collect()
});

#[cfg(feature = "native-fs")]
const WINDOWS_RESERVED_DEVICES: [&str; 30] = [
    "CON",
    "PRN",
    "AUX",
    "NUL",
    "CONIN$",
    "CONOUT$",
    "COM1",
    "COM2",
    "COM3",
    "COM4",
    "COM5",
    "COM6",
    "COM7",
    "COM8",
    "COM9",
    "COM\u{00b9}",
    "COM\u{00b2}",
    "COM\u{00b3}",
    "LPT1",
    "LPT2",
    "LPT3",
    "LPT4",
    "LPT5",
    "LPT6",
    "LPT7",
    "LPT8",
    "LPT9",
    "LPT\u{00b9}",
    "LPT\u{00b2}",
    "LPT\u{00b3}",
];

/// Canonical `localats.model.v1` manifest structure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelManifest {
    pub schema_version: String,
    pub id: String,
    pub version: String,
    pub filename: String,
    pub bytes: u64,
    pub sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokenizer_sha256: Option<String>,
    pub max_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window_max_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window_overlap_tokens: Option<usize>,
    #[serde(rename = "reduce_range", skip_serializing_if = "Option::is_none")]
    pub reduce_range: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub jd_only_bio: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub jd_only_bio_pass: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_null_slot: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub support_head_type: Option<String>,
    pub calibration: Calibration,
}

impl ModelManifest {
    /// Returns `true` if the manifest requests a dedicated JD-only BIO extraction pass.
    #[must_use]
    pub fn jd_only_bio_enabled(&self) -> bool {
        self.jd_only_bio == Some(true) || self.jd_only_bio_pass == Some(true)
    }

    /// Compare two validated manifests using exact semantic/numeric equality
    /// (treating JSON integer `1` and float `1.0` as equal in calibration values).
    #[must_use]
    pub fn matches_pinned(&self, other: &Self) -> bool {
        self.schema_version == other.schema_version
            && self.id == other.id
            && self.version == other.version
            && self.filename == other.filename
            && self.bytes == other.bytes
            && self.sha256 == other.sha256
            && self.tokenizer_sha256 == other.tokenizer_sha256
            && self.max_tokens == other.max_tokens
            && self.window_max_tokens == other.window_max_tokens
            && self.window_overlap_tokens == other.window_overlap_tokens
            && self.reduce_range == other.reduce_range
            && self.jd_only_bio == other.jd_only_bio
            && self.jd_only_bio_pass == other.jd_only_bio_pass
            && self.include_null_slot == other.include_null_slot
            && self.support_head_type == other.support_head_type
            && self.calibration.temperature == other.calibration.temperature
            && self.calibration.class_bias == other.calibration.class_bias
    }
}

/// File size and SHA-256 integrity expectation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileIntegritySpec {
    pub bytes: u64,
    pub sha256: String,
}

/// Validate a caller-supplied path against local-only cross-platform safety rules.
///
/// Rejects empty paths, NUL bytes, UNC/network paths (`//`, `\\`, `/\`, `\/`), Windows device
/// and extended-length prefixes (`\\?\`, `\\.\`), alternate data streams (`foo:bar`), and
/// Windows reserved device names (`CON`, `NUL`, `COM1`, etc.).
///
/// Call this on untrusted caller-provided paths only; do not re-run it on OS-canonicalized
/// paths (which legitimately carry `\\?\` on Windows).
#[cfg(feature = "native-fs")]
pub fn validate_local_path(path: &Path) -> Result<()> {
    let Some(raw) = path.to_str() else {
        return Err(LocalAtsError::InvalidInput(
            "The path must be valid UTF-8 local filesystem text".into(),
        ));
    };
    if raw.is_empty() || raw.contains('\0') {
        return Err(LocalAtsError::InvalidInput(
            "The path must be a non-empty local filesystem path".into(),
        ));
    }
    let bytes = raw.as_bytes();
    if bytes.len() >= 2
        && matches!(
            (bytes[0], bytes[1]),
            (b'/', b'/') | (b'\\', b'\\') | (b'/', b'\\') | (b'\\', b'/')
        )
    {
        return Err(LocalAtsError::InvalidInput(
            "Network and device namespace paths are not permitted".into(),
        ));
    }
    if raw.starts_with(r"\\?\")
        || raw.starts_with(r"\\.\")
        || raw.starts_with("//?/")
        || raw.starts_with("//./")
    {
        return Err(LocalAtsError::InvalidInput(
            "Windows device and extended namespace paths are not permitted".into(),
        ));
    }
    for (idx, comp) in path.components().enumerate() {
        if let Component::Normal(seg) = comp {
            let Some(s) = seg.to_str() else {
                return Err(LocalAtsError::InvalidInput(
                    "Path segment is not valid UTF-8".into(),
                ));
            };
            let is_drive = idx == 0
                && s.len() == 2
                && s.as_bytes()[0].is_ascii_alphabetic()
                && s.as_bytes()[1] == b':';
            if s.contains(':') && !is_drive {
                return Err(LocalAtsError::InvalidInput(
                    "Alternate data streams are not permitted".into(),
                ));
            }
            let stem = s.split('.').next().unwrap_or(s).trim_end();
            let upper = stem.to_ascii_uppercase();
            if WINDOWS_RESERVED_DEVICES.contains(&upper.as_str()) {
                return Err(LocalAtsError::InvalidInput(
                    "Reserved device filenames are not permitted".into(),
                ));
            }
        }
    }
    Ok(())
}

/// Normalize lexical `.` / `..` components without consulting the filesystem or resolving symlinks.
#[cfg(feature = "native-fs")]
fn lexical_normalize(path: &Path) -> Result<PathBuf> {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    return Err(LocalAtsError::InvalidInput(
                        "Path traverses above filesystem root".into(),
                    ));
                }
            }
            Component::Normal(seg) => out.push(seg),
        }
    }
    Ok(out)
}

/// Normalize trailing host path separators and terminal `/.` segments (except bare roots such as
/// `/`, `C:\`, or `.`) so OS no-follow directory opens cannot be bypassed with `/` or `/.`, while
/// respecting host separator semantics (never stripping literal `\` on Unix).
#[cfg(feature = "native-fs")]
fn strip_trailing_separators_and_dots(path: &Path) -> PathBuf {
    let Some(raw) = path.to_str() else {
        return path.to_path_buf();
    };
    if raw == "." {
        return PathBuf::from(".");
    }
    #[cfg(windows)]
    let is_sep = |c: char| c == '/' || c == '\\';
    #[cfg(not(windows))]
    let is_sep = |c: char| c == '/';

    let mut cur = raw;
    loop {
        let trimmed = cur.trim_end_matches(is_sep);
        if trimmed.is_empty() {
            // Bare root `/` (or `\` on Windows)
            return PathBuf::from(&raw[..1]);
        }
        #[cfg(windows)]
        if trimmed.len() == 2
            && trimmed.as_bytes()[0].is_ascii_alphabetic()
            && trimmed.as_bytes()[1] == b':'
            && cur.len() > 2
        {
            return PathBuf::from(&cur[..3]);
        }
        if let Some(before_dot) = trimmed.strip_suffix('.') {
            if let Some(last_ch) = before_dot.chars().next_back() {
                if is_sep(last_ch) {
                    cur = before_dot;
                    continue;
                }
            }
        }
        return PathBuf::from(trimmed);
    }
}

/// Reject hard-linked regular files on Unix (`nlink > 1`) for document reads, matching Node's file broker.
#[cfg(feature = "native-fs")]
fn reject_hard_linked_file(meta: &Metadata) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.nlink() > 1 {
            return Err(LocalAtsError::InvalidInput(
                "Hard-linked files are not permitted".into(),
            ));
        }
    }
    #[cfg(not(unix))]
    {
        let _ = meta;
    }
    Ok(())
}

/// Capability-backed directory grant providing kernel-atomic, handle-relative, no-symlink,
/// TOCTOU-free file and subdirectory opens on both Unix (`O_DIRECTORY | O_NOFOLLOW` / `openat`)
/// and Windows (handle-relative reparse-protected opens).
#[cfg(feature = "native-fs")]
pub struct ContainedDir {
    dir_file: File,
    root_abs: PathBuf,
    root_canonical: PathBuf,
}

#[cfg(feature = "native-fs")]
impl ContainedDir {
    /// Open and retain a directory handle for `root` atomically without following a symlink grant.
    ///
    /// Trailing host path separators and terminal `/.` components are stripped prior to opening so
    /// a symlinked directory ending in `/` or `/.` is never silently dereferenced.
    pub fn open(root: &Path) -> Result<Self> {
        validate_local_path(root)?;
        let stripped = strip_trailing_separators_and_dots(root);
        let abs = if stripped.is_absolute() {
            lexical_normalize(&stripped)?
        } else {
            lexical_normalize(&std::env::current_dir()?.join(&stripped))?
        };

        let mut opts = OpenOptions::new();
        opts.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC);
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            // FILE_SHARE_READ | FILE_SHARE_WRITE (omit FILE_SHARE_DELETE) +
            // FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT.
            opts.share_mode(0x0000_0001 | 0x0000_0002);
            opts.custom_flags(0x0200_0000 | 0x0020_0000);
        }
        let dir_file = opts.open(&stripped)?;
        let open_meta = dir_file.metadata()?;
        if !open_meta.file_type().is_dir() || open_meta.file_type().is_symlink() {
            return Err(LocalAtsError::InvalidInput(
                "Allowed directory must be a non-symlink directory".into(),
            ));
        }

        let root_canonical = std::fs::canonicalize(&stripped)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let canon_meta = std::fs::symlink_metadata(&root_canonical)?;
            if open_meta.dev() != canon_meta.dev() || open_meta.ino() != canon_meta.ino() {
                return Err(LocalAtsError::InvalidInput(
                    "Directory identity changed during open".into(),
                ));
            }
        }

        Ok(Self {
            dir_file,
            root_abs: abs,
            root_canonical,
        })
    }

    /// Return the OS-level `(dev, ino)` directory identity of this open handle on Unix (used to
    /// verify cross-process directory identity between parent CLI and isolated inference worker).
    #[cfg(unix)]
    pub fn unix_identity(&self) -> Result<(u64, u64)> {
        use std::os::unix::fs::MetadataExt;
        let meta = self.dir_file.metadata()?;
        Ok((meta.dev(), meta.ino()))
    }

    /// Open a direct single-segment subdirectory relative to this directory handle without
    /// following symlinks (atomic `open_dir_nofollow`).
    pub fn open_subdir_nofollow(&self, segment: &str) -> Result<Self> {
        if segment.is_empty()
            || segment.contains(['/', '\\', '\0'])
            || segment == "."
            || segment == ".."
        {
            return Err(LocalAtsError::InvalidInput(
                "Invalid subdirectory segment".into(),
            ));
        }
        let seg_path = Path::new(segment);
        validate_local_path(seg_path)?;
        let sub_file = open_dir_nofollow(&self.dir_file, seg_path)?;
        let meta = sub_file.metadata()?;
        if !meta.file_type().is_dir() || meta.file_type().is_symlink() {
            return Err(LocalAtsError::InvalidInput(
                "Subdirectory must be a non-symlink directory".into(),
            ));
        }
        Ok(Self {
            dir_file: sub_file,
            root_abs: self.root_abs.join(segment),
            root_canonical: self.root_canonical.join(segment),
        })
    }

    fn validate_regular_file_path(path: &Path) -> Result<()> {
        validate_local_path(path)?;
        if path.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err(LocalAtsError::InvalidInput(
                "Parent directory traversal ('..') is not permitted in document paths".into(),
            ));
        }
        if let Some(raw) = path.to_str() {
            #[cfg(windows)]
            let dir_only_end = raw.ends_with('/')
                || raw.ends_with('\\')
                || raw.ends_with("/.")
                || raw.ends_with("\\.")
                || raw == ".";
            #[cfg(not(windows))]
            let dir_only_end = raw.ends_with('/') || raw.ends_with("/.") || raw == ".";
            if dir_only_end {
                return Err(LocalAtsError::InvalidInput(
                    "Document path must name a regular file, not a directory".into(),
                ));
            }
        }
        Ok(())
    }

    /// Open a regular document file strictly inside this directory handle without following
    /// symlinks along intermediate components or the leaf file, rejecting parent traversal (`..`),
    /// directory-only trailing endings (`/` or `/.`), and hard-linked files.
    pub fn open_regular_file_nofollow(&self, target_path: &Path) -> Result<(File, Metadata)> {
        Self::validate_regular_file_path(target_path)?;
        // Determine relative path lexically WITHOUT calling `canonicalize()` on target_path so
        // symlinks inside the allowed directory are never silently resolved before inspection.
        let rel = if target_path.is_absolute() {
            let norm = lexical_normalize(target_path)?;
            norm.strip_prefix(&self.root_abs)
                .or_else(|_| norm.strip_prefix(&self.root_canonical))
                .map(Path::to_path_buf)
                .map_err(|_| {
                    LocalAtsError::InvalidInput(
                        "The target file lies outside the allowed directory".into(),
                    )
                })?
        } else {
            let abs = lexical_normalize(&std::env::current_dir()?.join(target_path))?;
            if let Ok(r) = abs
                .strip_prefix(&self.root_abs)
                .or_else(|_| abs.strip_prefix(&self.root_canonical))
            {
                r.to_path_buf()
            } else {
                return Err(LocalAtsError::InvalidInput(
                    "The target file lies outside the allowed directory".into(),
                ));
            }
        };

        self.open_relative_regular_nofollow_inner(&rel, true)
    }

    /// Open a strictly relative path (`a/b/file.txt`) via kernel-atomic handle-relative
    /// `open_dir_nofollow` stepping, rejecting `..`, symlinks, reserved device names, ADS,
    /// and hard-linked files.
    pub fn open_relative_regular_nofollow(&self, rel: &Path) -> Result<(File, Metadata)> {
        self.open_relative_regular_nofollow_inner(rel, true)
    }

    fn open_relative_regular_nofollow_inner(
        &self,
        rel: &Path,
        reject_hardlinks: bool,
    ) -> Result<(File, Metadata)> {
        Self::validate_regular_file_path(rel)?;
        let mut segments: Vec<&std::ffi::OsStr> = Vec::new();
        for comp in rel.components() {
            match comp {
                Component::Normal(seg) => segments.push(seg),
                Component::CurDir => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(LocalAtsError::InvalidInput(
                        "Path escapes allowed directory".into(),
                    ));
                }
            }
        }
        if segments.is_empty() {
            return Err(LocalAtsError::InvalidInput(
                "Expected a regular file inside the allowed directory".into(),
            ));
        }

        // Step directory-by-directory atomically using `open_dir_nofollow` (zero check-then-open race).
        let (leaf, parent_dirs) = segments.split_last().unwrap();
        let mut current: Option<File> = None;
        for &seg in parent_dirs {
            let base = current.as_ref().unwrap_or(&self.dir_file);
            let next_dir = open_dir_nofollow(base, Path::new(seg))?;
            let dmeta = next_dir.metadata()?;
            if !dmeta.file_type().is_dir() || dmeta.file_type().is_symlink() {
                return Err(LocalAtsError::InvalidInput(
                    "Symlink or non-directory component inside contained path".into(),
                ));
            }
            current = Some(next_dir);
        }

        let parent = current.as_ref().unwrap_or(&self.dir_file);
        let mut opts = CapOpenOptions::new();
        opts.read(true);
        // Explicitly instruct `cap-primitives` NOT to manually dereference relative or absolute
        // leaf symlinks when the OS returns ELOOP / reparse error.
        opts._cap_fs_ext_follow(FollowSymlinks::No);
        #[cfg(unix)]
        {
            use cap_primitives::fs::OpenOptionsExt;
            opts.custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW);
        }
        #[cfg(windows)]
        {
            use cap_primitives::fs::OpenOptionsExt;
            // FILE_FLAG_OPEN_REPARSE_POINT (0x00200000) prevents following reparse points on open.
            opts.custom_flags(0x0020_0000);
        }
        let std_file = cap_open(parent, Path::new(leaf), &opts)?;
        let meta = std_file.metadata()?;
        if !meta.file_type().is_file() || meta.file_type().is_symlink() {
            return Err(LocalAtsError::InvalidInput(
                "Expected a non-symlink regular file".into(),
            ));
        }
        if reject_hardlinks {
            reject_hard_linked_file(&meta)?;
        }
        Ok((std_file, meta))
    }

    /// Open a direct single-segment regular child file inside this directory without following symlinks.
    pub fn open_child_nofollow(&self, filename: &str) -> Result<(File, Metadata)> {
        if filename.is_empty()
            || filename.contains(['/', '\\', '\0'])
            || filename == "."
            || filename == ".."
        {
            return Err(LocalAtsError::InvalidManifest(
                "Invalid pack filename".into(),
            ));
        }
        let child = Path::new(filename);
        validate_local_path(child)?;
        self.open_relative_regular_nofollow_inner(child, false)
    }

    /// Check `lstat` of a direct single-segment child relative to this directory handle without
    /// following symlinks.
    pub fn child_is_regular_file(&self, filename: &str) -> Result<Option<bool>> {
        if filename.is_empty()
            || filename.contains(['/', '\\', '\0'])
            || filename == "."
            || filename == ".."
        {
            return Err(LocalAtsError::InvalidManifest(
                "Invalid pack filename".into(),
            ));
        }
        let child = Path::new(filename);
        validate_local_path(child)?;
        match cap_stat(&self.dir_file, child, FollowSymlinks::No) {
            Ok(meta) => Ok(Some(
                meta.file_type().is_file() && !meta.file_type().is_symlink(),
            )),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(LocalAtsError::Io(e)),
        }
    }
}

/// Open `path` strictly as a regular file (`O_NONBLOCK` on Unix; optional `O_NOFOLLOW`).
#[cfg(feature = "native-fs")]
fn open_regular_file_inner(
    path: &Path,
    nofollow: bool,
    validate: bool,
) -> Result<(File, Metadata)> {
    if validate {
        validate_local_path(path)?;
    }
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let mut flags = libc::O_NONBLOCK;
        if nofollow {
            flags |= libc::O_NOFOLLOW;
        }
        opts.custom_flags(flags);
    }
    #[cfg(windows)]
    {
        if nofollow {
            use std::os::windows::fs::OpenOptionsExt;
            opts.custom_flags(0x0020_0000); // FILE_FLAG_OPEN_REPARSE_POINT
        }
    }
    let file = opts.open(path)?;
    let meta = file.metadata()?;
    if !meta.file_type().is_file() {
        return Err(LocalAtsError::InvalidInput(
            "Expected a regular file".into(),
        ));
    }
    Ok((file, meta))
}

/// Open `path` strictly as a regular file. On Unix, uses `O_NONBLOCK` so FIFOs cannot hang.
#[cfg(feature = "native-fs")]
pub fn open_regular_file(path: &Path) -> Result<(File, Metadata)> {
    open_regular_file_inner(path, false, true)
}

/// Open `path` strictly as a non-symlink regular file (`O_NONBLOCK | O_NOFOLLOW` on Unix,
/// `FILE_FLAG_OPEN_REPARSE_POINT` on Windows).
#[cfg(feature = "native-fs")]
pub fn open_regular_file_nofollow(path: &Path) -> Result<(File, Metadata)> {
    open_regular_file_inner(path, true, true)
}

/// Internal helper opening an already-validated OS-canonicalized path (which legitimately carries
/// `\\?\` on Windows) strictly as a non-symlink regular file without re-running caller-path checks.
#[cfg(feature = "onnx")]
pub(crate) fn open_canonical_file_nofollow(canonical_path: &Path) -> Result<(File, Metadata)> {
    open_regular_file_inner(canonical_path, true, false)
}

/// Convenience wrapper opening a single contained file inside `allowed_root` without following symlinks.
#[cfg(feature = "native-fs")]
pub fn open_contained_regular_file(
    allowed_root: &Path,
    target_path: &Path,
) -> Result<(File, Metadata)> {
    let dir = ContainedDir::open(allowed_root)?;
    dir.open_regular_file_nofollow(target_path)
}

fn is_strict_int(value: &Value) -> Option<u64> {
    if value.is_boolean() || (value.is_f64() && value.as_u64().is_none()) {
        return None;
    }
    value.as_u64()
}

fn is_finite_number(value: &Value) -> Option<f64> {
    if value.is_boolean() {
        return None;
    }
    let f = value.as_f64()?;
    f.is_finite().then_some(f)
}

/// Strictly validate a raw JSON value against `localats.model.v1` and parse into [`ModelManifest`].
pub fn validate_manifest_value(value: &Value) -> Result<ModelManifest> {
    let invalid = || LocalAtsError::InvalidManifest("Invalid LocalATS v1 model manifest".into());
    let obj = value.as_object().ok_or_else(invalid)?;
    if obj.keys().any(|k| !MANIFEST_KEYS.contains(k.as_str())) {
        return Err(invalid());
    }
    let cal_obj = obj
        .get("calibration")
        .and_then(Value::as_object)
        .ok_or_else(invalid)?;
    if cal_obj
        .keys()
        .any(|k| k != "temperature" && k != "classBias")
    {
        return Err(invalid());
    }
    let temperature = cal_obj
        .get("temperature")
        .and_then(is_finite_number)
        .filter(|&t| t > 0.0)
        .ok_or_else(invalid)?;
    let bias_arr = cal_obj
        .get("classBias")
        .and_then(Value::as_array)
        .filter(|a| a.len() == 4)
        .ok_or_else(invalid)?;
    let mut class_bias = [0.0_f64; 4];
    for (idx, item) in bias_arr.iter().enumerate() {
        let v = is_finite_number(item)
            .filter(|&x| (-0.75..=0.75).contains(&x))
            .ok_or_else(invalid)?;
        class_bias[idx] = v;
    }

    let schema_version = obj
        .get("schemaVersion")
        .and_then(Value::as_str)
        .filter(|&s| s == "localats.model.v1")
        .ok_or_else(invalid)?
        .to_string();
    let id = obj
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| MODEL_ID_RE.is_match(s))
        .ok_or_else(invalid)?
        .to_string();
    let version = obj
        .get("version")
        .and_then(Value::as_str)
        .filter(|s| VERSION_RE.is_match(s))
        .ok_or_else(invalid)?
        .to_string();
    let filename = obj
        .get("filename")
        .and_then(Value::as_str)
        .filter(|&s| s == format!("{id}.onnx") || s == format!("{id}.safetensors"))
        .ok_or_else(invalid)?
        .to_string();
    let sha256 = obj
        .get("sha256")
        .and_then(Value::as_str)
        .filter(|s| SHA256_RE.is_match(s))
        .ok_or_else(invalid)?
        .to_string();
    let bytes = obj
        .get("bytes")
        .and_then(is_strict_int)
        .filter(|&b| (1..=MAX_SAFE_INTEGER).contains(&b))
        .ok_or_else(invalid)?;
    let tokenizer_sha256 = match obj.get("tokenizerSha256") {
        None => None,
        Some(v) => Some(
            v.as_str()
                .filter(|s| SHA256_RE.is_match(s))
                .ok_or_else(invalid)?
                .to_string(),
        ),
    };
    let max_tokens = obj
        .get("maxTokens")
        .and_then(is_strict_int)
        .filter(|&n| (8..=7999).contains(&n))
        .ok_or_else(invalid)? as usize;

    let opt_range = |key: &str, low: u64, high: u64| -> Result<Option<usize>> {
        match obj.get(key) {
            None => Ok(None),
            Some(v) => Ok(Some(
                is_strict_int(v)
                    .filter(|&n| (low..=high).contains(&n))
                    .ok_or_else(invalid)? as usize,
            )),
        }
    };
    let window_max_tokens = opt_range("windowMaxTokens", 8, 7999)?;
    let window_overlap_tokens = opt_range("windowOverlapTokens", 0, 7999)?;

    let opt_bool = |key: &str| -> Result<Option<bool>> {
        match obj.get(key) {
            None => Ok(None),
            Some(v) => Ok(Some(v.as_bool().ok_or_else(invalid)?)),
        }
    };
    let reduce_range = opt_bool("reduce_range")?;
    let jd_only_bio = opt_bool("jdOnlyBio")?;
    let jd_only_bio_pass = opt_bool("jdOnlyBioPass")?;
    let include_null_slot = opt_bool("includeNullSlot")?;

    let support_head_type = match obj.get("supportHeadType") {
        None => None,
        Some(v) => {
            let s = v.as_str().ok_or_else(invalid)?;
            if s != "flat" && s != "factored" {
                return Err(invalid());
            }
            Some(s.to_string())
        }
    };

    Ok(ModelManifest {
        schema_version,
        id,
        version,
        filename,
        bytes,
        sha256,
        tokenizer_sha256,
        max_tokens,
        window_max_tokens,
        window_overlap_tokens,
        reduce_range,
        jd_only_bio,
        jd_only_bio_pass,
        include_null_slot,
        support_head_type,
        calibration: Calibration {
            temperature,
            class_bias,
        },
    })
}

/// Validate a typed [`ModelManifest`] by re-checking all semantic constraints.
pub fn validate_manifest(manifest: &ModelManifest) -> Result<ModelManifest> {
    let value = serde_json::to_value(manifest)?;
    validate_manifest_value(&value)
}

/// Read and strictly validate a small JSON object metadata record (`<= 64 KiB`) from an open file handle.
#[cfg(feature = "native-fs")]
pub fn read_pack_record_file(file: File, meta: &Metadata) -> Result<Value> {
    if meta.len() > MAX_PACK_RECORD_BYTES {
        return Err(LocalAtsError::LimitExceeded(
            "Model pack metadata exceeds its size limit".into(),
        ));
    }
    let cap = (MAX_PACK_RECORD_BYTES as usize) + 1;
    let mut data = Vec::new();
    data.try_reserve_exact(cap).map_err(|_| {
        LocalAtsError::LimitExceeded("Unable to allocate buffer for pack metadata".into())
    })?;
    let mut bounded = file.take(MAX_PACK_RECORD_BYTES + 1);
    bounded.read_to_end(&mut data)?;
    if data.len() as u64 > MAX_PACK_RECORD_BYTES {
        return Err(LocalAtsError::LimitExceeded(
            "Model pack metadata exceeds its size limit".into(),
        ));
    }
    let record: Value = serde_json::from_slice(&data)?;
    if !record.is_object() {
        return Err(LocalAtsError::InvalidManifest(
            "Invalid model pack metadata".into(),
        ));
    }
    Ok(record)
}

/// Read and strictly validate a small JSON object metadata record (`<= 64 KiB`, non-symlink).
#[cfg(feature = "native-fs")]
pub fn read_pack_record(path: &Path) -> Result<Value> {
    let (file, meta) = open_regular_file_nofollow(path)?;
    read_pack_record_file(file, &meta)
}

/// Compute lowercase hex SHA-256 of an in-memory byte slice.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    encode_hex_lower(&hasher.finalize())
}

/// Verify in-memory bytes against exact length and pinned SHA-256 digest.
pub fn verify_bytes(data: &[u8], spec: &FileIntegritySpec) -> Result<()> {
    if data.len() as u64 != spec.bytes || sha256_hex(data) != spec.sha256 {
        return Err(LocalAtsError::IntegrityFailed(
            "Model SHA-256 or size mismatch".into(),
        ));
    }
    Ok(())
}

/// Read an already-opened regular file handle bounded by `max_allowed_bytes` and verify its exact size and SHA-256.
#[cfg(feature = "native-fs")]
pub fn read_verified_file_bounded(
    file: File,
    meta: &Metadata,
    spec: &FileIntegritySpec,
    max_allowed_bytes: u64,
) -> Result<Vec<u8>> {
    if spec.bytes == 0 || spec.bytes > max_allowed_bytes {
        return Err(LocalAtsError::LimitExceeded(
            "Asset size exceeds configured allocation limit".into(),
        ));
    }
    if meta.len() != spec.bytes {
        return Err(LocalAtsError::IntegrityFailed(
            "Model SHA-256 or size mismatch".into(),
        ));
    }
    let cap = usize::try_from(spec.bytes.saturating_add(1)).map_err(|_| {
        LocalAtsError::LimitExceeded("Asset size exceeds platform memory limit".into())
    })?;
    let mut data = Vec::new();
    data.try_reserve_exact(cap).map_err(|_| {
        LocalAtsError::LimitExceeded("Unable to allocate buffer for verified asset".into())
    })?;
    let mut bounded = file.take(spec.bytes.saturating_add(1));
    bounded.read_to_end(&mut data)?;
    verify_bytes(&data, spec)?;
    Ok(data)
}

/// Read an entire non-symlink regular file bounded by `max_allowed_bytes` and verify its exact size and SHA-256.
#[cfg(feature = "native-fs")]
pub fn read_verified_bytes_bounded(
    path: &Path,
    spec: &FileIntegritySpec,
    max_allowed_bytes: u64,
) -> Result<Vec<u8>> {
    let (file, meta) = open_regular_file_nofollow(path)?;
    read_verified_file_bounded(file, &meta, spec, max_allowed_bytes)
}

/// Read an entire regular file bounded to [`MAX_ONNX_MODEL_BYTES`] and verify its exact size and SHA-256.
#[cfg(feature = "native-fs")]
pub fn read_verified_bytes(path: &Path, spec: &FileIntegritySpec) -> Result<Vec<u8>> {
    read_verified_bytes_bounded(path, spec, MAX_ONNX_MODEL_BYTES)
}

/// Stream-verify an already-opened regular file handle in 1 MiB chunks without buffering the entire file.
#[cfg(feature = "native-fs")]
pub fn verify_open_file(mut file: File, meta: &Metadata, spec: &FileIntegritySpec) -> Result<()> {
    if meta.len() != spec.bytes {
        return Err(LocalAtsError::IntegrityFailed(
            "Model SHA-256 or size mismatch".into(),
        ));
    }
    let mut hasher = Sha256::new();
    let mut total = 0u64;
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let remaining = spec.bytes.saturating_add(1).saturating_sub(total);
        if remaining == 0 {
            break;
        }
        let to_read = (buf.len() as u64).min(remaining) as usize;
        let n = file.read(&mut buf[..to_read])?;
        if n == 0 {
            break;
        }
        total += n as u64;
        if total > spec.bytes {
            return Err(LocalAtsError::IntegrityFailed(
                "Model SHA-256 or size mismatch".into(),
            ));
        }
        hasher.update(&buf[..n]);
    }
    if total != spec.bytes || encode_hex_lower(&hasher.finalize()) != spec.sha256 {
        return Err(LocalAtsError::IntegrityFailed(
            "Model SHA-256 or size mismatch".into(),
        ));
    }
    Ok(())
}

/// Stream-verify a non-symlink regular file on disk in 1 MiB chunks without buffering the entire file.
#[cfg(feature = "native-fs")]
pub fn verify_file(path: &Path, spec: &FileIntegritySpec) -> Result<()> {
    let (file, meta) = open_regular_file_nofollow(path)?;
    verify_open_file(file, &meta, spec)
}

/// Verify that `model_manifest.json` inside `dir` parses strictly as a valid `localats.model.v1`
/// manifest and matches `expected` with exact numeric equality.
#[cfg(feature = "native-fs")]
pub fn verify_pinned_manifest_in_dir(dir: &ContainedDir, expected: &ModelManifest) -> Result<()> {
    let (file, meta) = dir.open_child_nofollow("model_manifest.json")?;
    let on_disk_val = read_pack_record_file(file, &meta)?;
    let on_disk = validate_manifest_value(&on_disk_val)?;
    let expected_valid = validate_manifest(expected)?;
    if !on_disk.matches_pinned(&expected_valid) {
        return Err(LocalAtsError::IntegrityFailed(
            "Model manifest does not match the pinned release".into(),
        ));
    }
    Ok(())
}

/// Verify that `directory/model_manifest.json` parses strictly as a valid `localats.model.v1`
/// manifest and matches `expected` with exact numeric equality (interoperable with Node `JSON.stringify`).
#[cfg(feature = "native-fs")]
pub fn verify_pinned_manifest(directory: &Path, expected: &ModelManifest) -> Result<()> {
    let dir = ContainedDir::open(directory)?;
    verify_pinned_manifest_in_dir(&dir, expected)
}

/// Load a model manifest and verified ByteLevel BPE tokenizer using an already-opened [`ContainedDir`].
#[cfg(feature = "native-fs")]
pub fn read_pack_strict_in_dir(
    dir: &ContainedDir,
    trusted_manifest: &ModelManifest,
    tokenizer_path: Option<&Path>,
    tokenizer_bytes: Option<u64>,
    require_tokenizer_digest: bool,
) -> Result<(ModelManifest, ByteLevelBpeTokenizer)> {
    let manifest = validate_manifest(trusted_manifest)?;
    let tok_sha = manifest.tokenizer_sha256.clone();
    if require_tokenizer_digest && tok_sha.is_none() {
        return Err(LocalAtsError::IntegrityFailed(
            "Trusted model manifest must pin tokenizerSha256".into(),
        ));
    }

    let (file, meta) = if let Some(tp) = tokenizer_path {
        open_regular_file_nofollow(tp)?
    } else {
        dir.open_child_nofollow("tokenizer.json")?
    };

    let raw = if let Some(expected_bytes) = tokenizer_bytes {
        let sha = tok_sha.ok_or_else(|| {
            LocalAtsError::InvalidManifest("Manifest missing tokenizerSha256".into())
        })?;
        read_verified_file_bounded(
            file,
            &meta,
            &FileIntegritySpec {
                bytes: expected_bytes,
                sha256: sha,
            },
            MAX_DOCUMENT_FILE_BYTES,
        )?
    } else {
        if meta.len() > MAX_DOCUMENT_FILE_BYTES {
            return Err(LocalAtsError::LimitExceeded(
                "Tokenizer file exceeds 25 MiB limit".into(),
            ));
        }
        let cap = (MAX_DOCUMENT_FILE_BYTES as usize) + 1;
        let mut buf = Vec::new();
        buf.try_reserve_exact(cap).map_err(|_| {
            LocalAtsError::LimitExceeded("Unable to allocate buffer for tokenizer".into())
        })?;
        let mut bounded = file.take(MAX_DOCUMENT_FILE_BYTES + 1);
        bounded.read_to_end(&mut buf)?;
        if buf.len() as u64 > MAX_DOCUMENT_FILE_BYTES {
            return Err(LocalAtsError::LimitExceeded(
                "Tokenizer file exceeds 25 MiB limit".into(),
            ));
        }
        if let Some(ref expected_sha) = tok_sha {
            if sha256_hex(&buf) != *expected_sha {
                return Err(LocalAtsError::IntegrityFailed(
                    "Tokenizer SHA-256 mismatch".into(),
                ));
            }
        }
        buf
    };
    let tokenizer = ByteLevelBpeTokenizer::from_json_bytes(&raw)?;
    Ok((manifest, tokenizer))
}

/// Load a model manifest and verified ByteLevel BPE tokenizer from `directory`.
#[cfg(feature = "native-fs")]
pub fn read_pack_strict(
    directory: &Path,
    trusted_manifest: &ModelManifest,
    tokenizer_path: Option<&Path>,
    tokenizer_bytes: Option<u64>,
    require_tokenizer_digest: bool,
) -> Result<(ModelManifest, ByteLevelBpeTokenizer)> {
    let dir = ContainedDir::open(directory)?;
    read_pack_strict_in_dir(
        &dir,
        trusted_manifest,
        tokenizer_path,
        tokenizer_bytes,
        require_tokenizer_digest,
    )
}

/// Legacy helper that reads `model_manifest.json` from `directory` when no trusted manifest is provided.
///
/// Establishes a retained [`ContainedDir`] handle first so both `model_manifest.json` and
/// `tokenizer.json` are opened relative to the same verified directory handle without following symlinks.
#[cfg(feature = "native-fs")]
pub fn read_pack(
    directory: &Path,
    manifest_override: Option<&ModelManifest>,
    tokenizer_path: Option<&Path>,
    tokenizer_bytes: Option<u64>,
) -> Result<(ModelManifest, ByteLevelBpeTokenizer)> {
    let dir = ContainedDir::open(directory)?;
    let manifest = match manifest_override {
        Some(m) => validate_manifest(m)?,
        None => {
            let (mf, mm) = dir.open_child_nofollow("model_manifest.json")?;
            let record = read_pack_record_file(mf, &mm)?;
            validate_manifest_value(&record)?
        }
    };
    read_pack_strict_in_dir(&dir, &manifest, tokenizer_path, tokenizer_bytes, false)
}

/// Construct a [`ModelInfo`] identity record from a verified manifest.
#[must_use]
pub fn model_info(manifest: &ModelManifest, backend: &str, runtime: &str) -> ModelInfo {
    ModelInfo {
        id: manifest.id.clone(),
        version: manifest.version.clone(),
        backend: backend.to_string(),
        runtime: runtime.to_string(),
        sha256: manifest.sha256.clone(),
        fallback_reason: None,
    }
}
