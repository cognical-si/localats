//! Error types for the LocalATS Rust SDK.

use thiserror::Error;

/// Unified result alias for LocalATS operations.
pub type Result<T> = std::result::Result<T, LocalAtsError>;

/// Errors returned by LocalATS parsing, verification, routing, and inference APIs.
#[derive(Debug, Error)]
pub enum LocalAtsError {
    /// Input document, policy, date, or argument failed validation.
    #[error("{0}")]
    InvalidInput(String),

    /// Tokenizer configuration or vocabulary failed validation.
    #[error("{0}")]
    InvalidTokenizer(String),

    /// Model manifest or pack catalog failed schema/semantic validation.
    #[error("{0}")]
    InvalidManifest(String),

    /// SHA-256 digest, byte length, or pinned metadata check failed.
    #[error("{0}")]
    IntegrityFailed(String),

    /// Reader backend returned non-finite, malformed, or misaligned outputs.
    #[error("{0}")]
    InvalidReaderOutput(String),

    /// Reader backend or client was used before loading or after disposal.
    #[error("{0}")]
    State(String),

    /// Audit or ingestion was cancelled via the caller's cancellation callback.
    #[error("LocalATS audit cancelled")]
    Cancelled,

    /// Input or archive exceeded a hard security limit (size, entries, depth, ratio).
    #[error("{0}")]
    LimitExceeded(String),

    /// Document parsing or DOCX extraction failed.
    #[error("{0}")]
    ParseFailed(String),

    /// Filesystem I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization or deserialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// Underlying reader backend failure (for example, ONNX Runtime error).
    #[error("Backend error: {0}")]
    Backend(String),
}
