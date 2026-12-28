//! Public wire-format types and pluggable reader traits (`localats.audit.v1`).

use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::tokenizer::ByteLevelBpeTokenizer;

/// Schema version constant emitted in every `AuditReportV1`.
pub const AUDIT_REPORT_SCHEMA_VERSION: &str = "localats.audit.v1";

/// Four canonical support classification labels in fixed logit order.
pub const LABELS: [Label; 4] = [
    Label::Supported,
    Label::Partial,
    Label::NotEvidenced,
    Label::Contradicted,
];

/// Four-way requirement support label.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Label {
    Supported,
    Partial,
    NotEvidenced,
    Contradicted,
}

impl Label {
    /// Canonical lowercase wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Supported => "supported",
            Self::Partial => "partial",
            Self::NotEvidenced => "not_evidenced",
            Self::Contradicted => "contradicted",
        }
    }
}

impl std::fmt::Display for Label {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Requirement necessity classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Necessity {
    Required,
    Preferred,
}

impl Necessity {
    /// Canonical wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Required => "required",
            Self::Preferred => "preferred",
        }
    }
}

/// Scoring policy (`strict` requires zero mandatory gaps and >= 80%; `balanced` allows partial mandatory gaps and >= 75%).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Policy {
    #[default]
    Strict,
    Balanced,
}

impl Policy {
    /// Canonical wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::Balanced => "balanced",
        }
    }
}

/// Overall match verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Verdict {
    #[serde(rename = "Strong Match")]
    StrongMatch,
    #[serde(rename = "Not Strong Match")]
    NotStrongMatch,
}

impl Verdict {
    /// Canonical wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StrongMatch => "Strong Match",
            Self::NotStrongMatch => "Not Strong Match",
        }
    }
}

impl std::fmt::Display for Verdict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Entropy-based confidence tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    High,
    Medium,
    Low,
}

/// Timeline completeness confidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimelineConfidence {
    Complete,
    Partial,
    Ambiguous,
}

/// Kind of included timeline interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntervalKind {
    Work,
    Internship,
}

/// Reason a date interval was excluded from work tenure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExclusionReason {
    Education,
    Certification,
    NonWork,
}

/// Kind of detected JD-copy passage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CopyKind {
    Verbatim,
    Stuffing,
}

/// Source of an evidence citation span.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceSource {
    Neural,
    ExplicitDenial,
}

/// Canonical PDF layout classification (`audit-report-v1.schema.json`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PdfLayout {
    SingleColumn,
    TwoColumn,
    TableGrid,
    Scanned,
}

/// Temperature and class-bias calibration parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Calibration {
    pub temperature: f64,
    pub class_bias: [f64; 4],
}

impl Default for Calibration {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            class_bias: [0.0, 0.0, 0.0, 0.0],
        }
    }
}

/// Identity metadata for the active reader model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelInfo {
    pub id: String,
    pub version: String,
    pub backend: String,
    pub runtime: String,
    pub sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fallback_reason: Option<String>,
}

/// Input tensors passed to a [`ReaderBackend`].
#[derive(Debug, Clone, PartialEq)]
pub struct ReaderInput {
    pub input_ids: Vec<u32>,
    pub resume_start: usize,
    pub membership: Vec<Vec<f32>>,
}

/// Output logits returned by a [`ReaderBackend`].
#[derive(Debug, Clone, PartialEq)]
pub struct ReaderOutput {
    pub bio: Vec<[f64; 5]>,
    pub support: Vec<[f64; 4]>,
    pub evidence: Vec<Vec<f64>>,
    pub null_evidence_prob: Option<Vec<f64>>,
    pub evidence_null_logits: Option<Vec<f64>>,
}

/// Pluggable neural reader backend trait (ONNX Runtime, custom engines, or deterministic mocks).
pub trait ReaderBackend {
    /// Reference to the loaded ByteLevel BPE tokenizer (returns an error if unloaded).
    fn tokenizer(&self) -> Result<&ByteLevelBpeTokenizer>;

    /// Maximum supported input token budget.
    fn max_tokens(&self) -> usize;

    /// Optional per-window resume token cap.
    fn window_max_tokens(&self) -> Option<usize> {
        None
    }

    /// Optional resume window overlap in tokens.
    fn window_overlap_tokens(&self) -> Option<usize> {
        None
    }

    /// Whether the backend prefers a dedicated JD-only BIO extraction pass.
    fn jd_only_bio(&self) -> bool {
        false
    }

    /// Support head calibration parameters.
    fn calibration(&self) -> &Calibration;

    /// Load model resources (idempotent).
    fn load(&mut self) -> Result<()>;

    /// Run inference for one window or JD-only BIO batch.
    fn score(&mut self, request: &ReaderInput) -> Result<ReaderOutput>;

    /// Release model resources (idempotent).
    fn dispose(&mut self);

    /// Return verified model identity metadata.
    fn get_info(&self) -> Result<ModelInfo>;
}

/// A simple text span with half-open offsets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Span {
    pub quote: String,
    pub char_start: usize,
    pub char_end: usize,
}

/// Resolved requirement extracted from a job description.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RequirementSpec {
    pub req_id: String,
    pub quote: String,
    pub char_start: usize,
    pub char_end: usize,
    pub necessity: Necessity,
    pub sub_skills: Vec<SkillRef>,
}

/// Canonical tech skill identifier and display label.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SkillRef {
    pub id: String,
    pub label: String,
}

/// Per-class probability distribution.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Probabilities {
    pub supported: f64,
    pub partial: f64,
    pub not_evidenced: f64,
    pub contradicted: f64,
}

impl Probabilities {
    /// Fetch the probability for `label`.
    #[must_use]
    pub const fn get(&self, label: Label) -> f64 {
        match label {
            Label::Supported => self.supported,
            Label::Partial => self.partial,
            Label::NotEvidenced => self.not_evidenced,
            Label::Contradicted => self.contradicted,
        }
    }
}

/// Grounded evidence span in the resume.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvidenceSpan {
    pub quote: String,
    pub char_start: usize,
    pub char_end: usize,
    pub line_number: usize,
    pub attention_mass: f64,
    pub source: EvidenceSource,
}

/// Sub-skill presence summary in a finding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SubSkillStatus {
    pub id: String,
    pub label: String,
    pub present_in_work: bool,
    pub present_in_skills_only: bool,
}

/// Tenure duration check metadata attached to a finding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DurationInfo {
    pub years: f64,
    pub required: f64,
    pub timeline_confidence: TimelineConfidence,
}

/// Auditability trace showing neural label, guardrail rules applied, and final label.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FindingTrace {
    pub neural_label: Label,
    pub rules_applied: Vec<String>,
    pub final_label: Label,
}

/// Per-requirement audit finding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Finding {
    pub req_id: String,
    pub text: String,
    pub necessity: Necessity,
    pub label: Label,
    pub probabilities: Probabilities,
    pub confidence: Confidence,
    pub entropy: f64,
    pub evidence_spans: Vec<EvidenceSpan>,
    pub sub_skills: Vec<SubSkillStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration: Option<DurationInfo>,
    pub trace: FindingTrace,
}

/// Included dated work or internship interval.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TimelineInterval {
    pub quote: String,
    pub char_start: usize,
    pub char_end: usize,
    pub start_month: i32,
    pub end_month: i32,
    pub kind: IntervalKind,
}

/// Excluded dated interval (education, certification, or non-work).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExcludedInterval {
    pub quote: String,
    pub char_start: usize,
    pub char_end: usize,
    pub start_month: i32,
    pub end_month: i32,
    pub reason: ExclusionReason,
}

/// Parsed career timeline summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Timeline {
    pub career_years: f64,
    pub internship_years: f64,
    pub confidence: TimelineConfidence,
    pub intervals: Vec<TimelineInterval>,
    pub excluded_intervals: Vec<ExcludedInterval>,
    pub diagnostics: Vec<String>,
}

/// Detected verbatim or keyword-stuffed copy span.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CopiedSpan {
    pub quote: String,
    pub char_start: usize,
    pub char_end: usize,
    pub kind: CopyKind,
}

/// JD copy and stuffing audit result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CopyAudit {
    pub copied_ratio: f64,
    pub copied_spans: Vec<CopiedSpan>,
    pub flagged_requirement_ids: Vec<String>,
}

/// Unmet mandatory requirement entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MandatoryGap {
    pub req_id: String,
    pub label: Label,
    pub reason: String,
}

/// Overall coverage score and verdict.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Score {
    pub match_score: u32,
    pub verdict: Verdict,
    pub earned_points: f64,
    pub max_points: u32,
    pub required_supported: u32,
    pub required_total: u32,
    pub preferred_supported: u32,
    pub preferred_total: u32,
    pub mandatory_gaps: Vec<MandatoryGap>,
}

/// Document tokenization, windowing, and coverage diagnostics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DocumentDiagnostics {
    pub resume_words: usize,
    pub resume_tokens: usize,
    pub jd_tokens: usize,
    pub window_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub jd_trimmed_from_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scored_requirements: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub omitted_requirements: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub omitted_mandatory_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coverage_complete: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pdf_layout: Option<PdfLayout>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hidden_text_detected: Option<bool>,
    pub warnings: Vec<String>,
}

/// Canonical LocalATS v1 audit report (`localats.audit.v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AuditReportV1 {
    pub schema_version: String,
    pub model: ModelInfo,
    pub evaluation_date: String,
    pub document_diagnostics: DocumentDiagnostics,
    pub timeline: Timeline,
    pub copy_audit: CopyAudit,
    pub score: Score,
    pub findings: Vec<Finding>,
}
