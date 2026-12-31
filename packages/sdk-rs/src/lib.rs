//! Offline, evidence-grounded resume-to-job-description auditing and ONNX inference for Rust.
//!
//! This crate implements the `localats.audit.v1` report contract with `#![forbid(unsafe_code)]`,
//! linear-time regular expressions, ByteLevel BPE tokenization, deterministic scoring guardrails,
//! language and segment routing, and verified local model pack loading.

#![forbid(unsafe_code)]

pub mod error;
pub mod guardrails;
pub mod inference;
pub mod normalize;
pub mod pack;
pub mod pipeline;
pub mod router;
pub mod structure;
pub mod text;
pub mod tokenizer;
pub mod types;

#[cfg(feature = "docx")]
pub mod docx;

#[cfg(feature = "onnx")]
pub mod onnx;

pub use error::{LocalAtsError, Result};
pub use guardrails::scorer::{necessity_weight, requirement_points, NECESSITY_WEIGHTS};
pub use normalize::{normalize_with_utf16_offsets, OffsetMap};
#[cfg(feature = "native-fs")]
pub use pack::ContainedDir;
pub use pipeline::{
    audit_preview, audit_resume, extract_job_requirements, plan_job_batches, AuditOptions,
    AuditSession, AuditSessionConfig, AuditStep, CancellationToken, DocumentMetadata,
    ExtractJobSession, ExtractJobStep, ExtractedJobRequirements, ExtractionDiagnostics, JobBatch,
    LocalAts, PreviewEvidenceSpan, PreviewFinding, PreviewReport, MAX_JOB_BATCHES,
    MAX_REQUIREMENTS_PER_AUDIT, MAX_RESUME_WINDOWS,
};
pub use router::{
    assess_language, assess_segment, default_desktop_pack, default_pack_catalog,
    localats_v1_execution_profile, localats_v2_execution_profile,
    localats_v2_server_execution_profile, resolve_desktop_pack, resolve_model_pack,
    resolve_model_pack_json, v1_pack_catalog, v2_pack_catalog, validate_pack_catalog,
    validate_pack_catalog_value, AvailablePack, ExecutionProfile, LanguageAssessment,
    PackDescriptor, PlannedPack, RouteRequest, RouteResolution, RoutingDecision, RoutingError,
    SegmentAssessment, V2_BROWSER_24M_PACK_ID, V2_PRO_68M_PACK_ID,
};
pub use tokenizer::{ByteLevelBpeTokenizer, EncodedToken, Token};
pub use types::{
    AuditReportV1, Calibration, Confidence, CopiedSpan, CopyAudit, CopyKind, DocumentDiagnostics,
    DurationInfo, EvidenceSource, EvidenceSpan, ExcludedInterval, ExclusionReason, Finding,
    FindingTrace, IntervalKind, Label, MandatoryGap, ModelInfo, Necessity, PdfLayout, Policy,
    Probabilities, ReaderBackend, ReaderInput, ReaderOutput, RequirementSpec, Score, SkillRef,
    Span, SubSkillStatus, Timeline, TimelineConfidence, TimelineInterval, Verdict,
    AUDIT_REPORT_SCHEMA_VERSION, LABELS,
};

#[cfg(feature = "docx")]
pub use docx::{extract_docx_resume, DocxExtraction};

#[cfg(feature = "onnx")]
pub use onnx::{init_onnx_runtime, ExecutionProvider, OnnxBackend, OnnxOptions};

#[cfg(test)]
mod unit_smoke_tests {
    use super::*;

    #[test]
    fn default_catalog_and_core_pipeline_smoke() {
        let catalog = default_pack_catalog();
        validate_pack_catalog(&catalog).unwrap();
        assert_eq!(default_desktop_pack().id, V2_PRO_68M_PACK_ID);

        let normalized = normalize::normalize_text("ﬁle\u{200b}\r\nline");
        assert_eq!(normalized, "file\nline");

        let skills = structure::tech_skills::match_tech_skills("Built Next.js and Kubernetes apps");
        assert!(skills.iter().any(|s| s.id == "frontend:nextjs"));
        assert!(skills.iter().any(|s| s.id == "devops:kubernetes"));
        let expanded = structure::tech_skills::expand_implied_skills(["frontend:nextjs"]);
        assert!(expanded.contains(&"frontend:react".to_string()));
        assert!(expanded.contains(&"lang:javascript".to_string()));
    }
}
