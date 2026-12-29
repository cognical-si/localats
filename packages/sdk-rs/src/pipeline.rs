//! Core LocalATS audit pipeline, JD batch planner, prepared-job binding, and stateful [`LocalAts`] client.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock};

use regex::Regex;

use crate::error::{LocalAtsError, Result};
use crate::guardrails::copy_guard::{
    audit_copy_cancellable, flagged_copy_has_independent_evidence, word_count, CopyFindingInput,
};
use crate::guardrails::credential_guard::credential_guard;
use crate::guardrails::scorer::{score_coverage, CoverageStatus, ScoreFindingInput};
use crate::guardrails::skill_guard::{analyze_skill, skill_guard};
use crate::guardrails::tenure_guard::{minimum_years, tenure_guard, TenureContext};
use crate::inference::calibration::calibrate;
use crate::inference::evidence::{
    merge_predictions, project_evidence_details, WindowPrediction, EVIDENCE_MASS_THRESHOLD,
};
use crate::inference::windowing::{plan_windows_bounded, ResumeWindow};
use crate::normalize::{normalize_text, to_wire_offset, utf16_offsets};
use crate::pack::sha256_hex;
use crate::structure::jd_resolver::{
    decode_bio, heading_lines, membership_indexes, resolve_requirements, DecodedRequirement,
};
use crate::structure::tech_skills::{expand_implied_skills, match_tech_skills};
use crate::structure::timeline::parse_timeline;
use crate::text::TextIndex;
use crate::tokenizer::{ByteLevelBpeTokenizer, Token};
use crate::types::{
    AuditReportV1, Calibration, CopiedSpan, CopyAudit, DocumentDiagnostics, DurationInfo,
    EvidenceSource, EvidenceSpan, ExcludedInterval, Finding, FindingTrace, IntervalKind, Label,
    ModelInfo, Necessity, PdfLayout, Policy, ReaderBackend, ReaderInput, ReaderOutput,
    RequirementSpec, Score, SubSkillStatus, Timeline, TimelineConfidence, TimelineInterval,
    AUDIT_REPORT_SCHEMA_VERSION,
};

static LINE_WITH_NL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[^\r\n]*(?:\r?\n|$)").unwrap());

/// Maximum number of pre-extracted or resolved requirements scored in a single audit.
pub const MAX_REQUIREMENTS_PER_AUDIT: usize = 256;

/// Maximum number of JD batches generated for a single audit (guards against pathological amplification).
pub const MAX_JOB_BATCHES: usize = 64;

/// Maximum number of resume windows allowed per audit.
pub const MAX_RESUME_WINDOWS: usize = 64;

/// Thread-safe cooperative cancellation token (`Send + Sync`).
#[derive(Debug, Clone, Default)]
pub struct CancellationToken {
    cancelled: Arc<AtomicBool>,
}

impl CancellationToken {
    /// Create a new uncancelled token.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Signal cancellation across all clones of this token.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Returns `true` if [`Self::cancel`] has been called.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

/// Optional ingestion diagnostics (for example, from PDF or DOCX extractors) forwarded
/// into `AuditReportV1.document_diagnostics`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DocumentMetadata {
    pub pdf_layout: Option<PdfLayout>,
    pub hidden_text_detected: Option<bool>,
    pub warnings: Vec<String>,
}

#[cfg(feature = "docx")]
impl DocumentMetadata {
    /// Build ingestion diagnostics directly from a [`crate::docx::DocxExtraction`].
    #[must_use]
    pub fn from_docx(extraction: &crate::docx::DocxExtraction) -> Self {
        Self {
            pdf_layout: None,
            hidden_text_detected: Some(extraction.suspicious_hidden_items > 0),
            warnings: extraction.warnings.clone(),
        }
    }
}

/// A single batch of job-description tokens sized within the model's JD budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobBatch {
    pub tokens: Vec<Token>,
}

/// Canonical schema version for deterministic preview reports (distinct from neural `localats.audit.v1`).
pub const PREVIEW_REPORT_SCHEMA_VERSION: &str = "localats.preview.v1";

/// Diagnostics emitted by [`extract_job_requirements`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractionDiagnostics {
    pub jd_tokens: usize,
    pub resolved_requirements: usize,
    pub jd_trimmed_from_tokens: Option<usize>,
    pub warnings: Vec<String>,
}

/// Immutable, integrity-bound output of [`extract_job_requirements`].
///
/// Fields are private so callers cannot drop or alter extracted requirements after extraction;
/// inspect them via read-only accessors. Bound to the normalized JD SHA-256, model identity,
/// tokenizer fingerprint, effective extraction budget, and exact ordered requirements digest so
/// cached extractions cannot silently score a different job description, tokenizer, budget, or
/// partial subset with complete coverage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedJobRequirements {
    normalized_jd_sha256: String,
    model_id: String,
    model_sha256: String,
    tokenizer_sha256: String,
    extraction_max_tokens: usize,
    requirements: Vec<RequirementSpec>,
    requirements_sha256: String,
    diagnostics: ExtractionDiagnostics,
}

impl ExtractedJobRequirements {
    /// SHA-256 hex digest of the normalized job description this extraction is bound to.
    #[must_use]
    pub fn normalized_jd_sha256(&self) -> &str {
        &self.normalized_jd_sha256
    }

    /// Model identifier that produced this extraction.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Model weights SHA-256 hex digest that produced this extraction.
    #[must_use]
    pub fn model_sha256(&self) -> &str {
        &self.model_sha256
    }

    /// Canonical SHA-256 fingerprint of the tokenizer used during extraction.
    #[must_use]
    pub fn tokenizer_sha256(&self) -> &str {
        &self.tokenizer_sha256
    }

    /// Effective token budget (`max_tokens.min(7999)`) used during JD batching.
    #[must_use]
    pub const fn extraction_max_tokens(&self) -> usize {
        self.extraction_max_tokens
    }

    /// Immutable slice of extracted, ordered job requirements.
    #[must_use]
    pub fn requirements(&self) -> &[RequirementSpec] {
        &self.requirements
    }

    /// Extraction diagnostics recorded when this job description was processed.
    #[must_use]
    pub fn diagnostics(&self) -> &ExtractionDiagnostics {
        &self.diagnostics
    }
}

fn hash_requirement_specs(specs: &[RequirementSpec]) -> String {
    let mut buf = String::new();
    for spec in specs {
        let nec = match spec.necessity {
            Necessity::Required => "R",
            Necessity::Preferred => "P",
        };
        buf.push_str(&format!(
            "{}:{}:{}:{}:{}:{}|",
            spec.req_id,
            nec,
            spec.char_start,
            spec.char_end,
            spec.quote.len(),
            spec.quote
        ));
        for sub in &spec.sub_skills {
            buf.push_str(&format!("{}:{},", sub.id.len(), sub.id));
            buf.push_str(&format!("{}:{};", sub.label.len(), sub.label));
        }
        buf.push('\n');
    }
    sha256_hex(buf.as_bytes())
}

/// Per-audit options passed to [`LocalAts::audit`] or [`audit_resume`].
///
/// This struct is `Send + Sync` so it can be moved safely into Tauri or tokio blocking workers.
#[derive(Debug, Clone, Default)]
pub struct AuditOptions<'a> {
    /// Override the client's default scoring policy for this audit.
    pub policy: Option<Policy>,
    /// Override whether to run a dedicated JD-only BIO extraction pass.
    pub jd_only_bio_pass: Option<bool>,
    /// Bound, verified job extraction returned by [`extract_job_requirements`].
    pub prepared_job: Option<&'a ExtractedJobRequirements>,
    /// Externally supplied requirements (validated against the normalized JD before scoring).
    pub pre_extracted_requirements: Option<&'a [RequirementSpec]>,
    /// Optional cooperative cancellation token (`Send + Sync`).
    pub cancellation: Option<CancellationToken>,
    /// Optional document ingestion diagnostics (PDF layout, hidden DOCX text warnings).
    pub document_metadata: Option<DocumentMetadata>,
}

struct PlannedJob {
    all_job_tokens: Vec<Token>,
    budget: usize,
    job_batches: Vec<JobBatch>,
    max_job_tokens: usize,
    jd_tokens: usize,
    jd_trimmed_from: Option<usize>,
}

/// Partition job-description tokens into heading-aware batches bounded by `limit`.
/// Partition tokenized job description lines into token-bounded batches while preserving section
/// heading prefixes and enforcing an optional incremental `max_batches` cap BEFORE allocation.
///
/// Caps repeated heading prefixes to `min(64, limit / 4)` tokens so a long heading line
/// can never starve batch capacity or multiply model calls.
pub fn plan_job_batches_bounded(
    job: &str,
    tokens: &[Token],
    limit: usize,
    max_batches: Option<usize>,
) -> Result<Vec<JobBatch>> {
    let limit = limit.max(1);
    if tokens.is_empty() {
        return Ok(Vec::new());
    }
    if max_batches == Some(0) {
        return Err(LocalAtsError::LimitExceeded(
            "Job description exceeds maximum inference batch budget".into(),
        ));
    }
    if tokens.len() <= limit {
        return Ok(vec![JobBatch {
            tokens: tokens.to_vec(),
        }]);
    }

    let tindex = TextIndex::new(job);
    let job_chars = tindex.char_len();
    let mut heading_ranges = heading_lines(job);
    heading_ranges.sort_by_key(|r| (r.char_start, r.char_end));

    struct Block {
        start: usize,
        end: usize,
        text: String,
        heading: bool,
    }

    let mut blocks: Vec<Block> = Vec::new();
    let mut pending_blank = false;
    let mut heading_cursor = 0usize;

    for m in LINE_WITH_NL_RE.find_iter(job) {
        let raw = m.as_str();
        if raw.is_empty() || m.start() >= job.len() {
            continue;
        }
        let start = tindex.byte_to_char(m.start());
        let end = tindex.byte_to_char(m.end());
        let content = raw
            .strip_suffix("\r\n")
            .or_else(|| raw.strip_suffix('\n'))
            .unwrap_or(raw);
        let text = content.trim();
        if text.is_empty() {
            if let Some(prev) = blocks.last_mut() {
                prev.end = end;
            }
            pending_blank = true;
            continue;
        }
        while heading_cursor < heading_ranges.len()
            && heading_ranges[heading_cursor].char_end <= start
        {
            heading_cursor += 1;
        }
        let heading = heading_cursor < heading_ranges.len()
            && heading_ranges[heading_cursor].char_start < end;
        let lower_start = text.chars().next().is_some_and(char::is_lowercase);
        if let Some(prev) = blocks.last_mut() {
            if !pending_blank && lower_start && !heading && !prev.text.ends_with(['.', '!', '?']) {
                prev.end = end;
                prev.text.push(' ');
                prev.text.push_str(text);
                pending_blank = false;
                continue;
            }
        }
        let block_start = if blocks.is_empty() { 0 } else { start };
        blocks.push(Block {
            start: block_start,
            end,
            text: text.to_string(),
            heading,
        });
        pending_blank = false;
    }
    if let Some(prev) = blocks.last_mut() {
        prev.end = job_chars;
    }

    struct TokenBlock {
        heading: bool,
        tokens: Vec<Token>,
    }

    // Single forward-moving cursor across sorted tokens: O(blocks + tokens) instead of O(blocks * tokens).
    let mut with_tokens: Vec<TokenBlock> = Vec::new();
    let mut tok_cursor = 0usize;
    for block in blocks {
        while tok_cursor < tokens.len() && tokens[tok_cursor].start < block.start {
            tok_cursor += 1;
        }
        let b_start = tok_cursor;
        while tok_cursor < tokens.len() && tokens[tok_cursor].start < block.end {
            tok_cursor += 1;
        }
        if tok_cursor > b_start {
            with_tokens.push(TokenBlock {
                heading: block.heading,
                tokens: tokens[b_start..tok_cursor].to_vec(),
            });
        }
    }
    if with_tokens.is_empty() {
        let needed = tokens.len().div_ceil(limit);
        if let Some(max_b) = max_batches {
            if needed > max_b {
                return Err(LocalAtsError::LimitExceeded(
                    "Job description exceeds maximum inference batch budget".into(),
                ));
            }
        }
        return Ok(tokens
            .chunks(limit)
            .map(|c| JobBatch { tokens: c.to_vec() })
            .collect());
    }

    let push_batch = |batches: &mut Vec<JobBatch>, toks: Vec<Token>| -> Result<()> {
        if let Some(max_b) = max_batches {
            if batches.len() >= max_b {
                return Err(LocalAtsError::LimitExceeded(
                    "Job description exceeds maximum inference batch budget".into(),
                ));
            }
        }
        batches.push(JobBatch { tokens: toks });
        Ok(())
    };

    let max_heading_prefix = (limit / 4).clamp(1, 64);
    let mut batches: Vec<JobBatch> = Vec::new();
    let mut current: Option<Vec<Token>> = None;
    let mut active_heading: Vec<Token> = Vec::new();

    for block in with_tokens {
        if block.heading && block.tokens.len() <= max_heading_prefix {
            active_heading = block.tokens.clone();
        } else if block.heading {
            active_heading = block.tokens[..max_heading_prefix.min(block.tokens.len())].to_vec();
        }
        let prefix: &[Token] = if block.heading { &[] } else { &active_heading };
        if let Some(ref mut cur) = current {
            if cur.len() + block.tokens.len() <= limit {
                cur.extend(block.tokens);
                continue;
            }
        }
        if let Some(cur) = current.take() {
            if !cur.is_empty() {
                push_batch(&mut batches, cur)?;
            }
        }
        if block.tokens.len() <= limit {
            let mut next = Vec::new();
            if !prefix.is_empty() && prefix.len() + block.tokens.len() <= limit {
                next.extend_from_slice(prefix);
            }
            next.extend(block.tokens);
            current = Some(next);
            continue;
        }
        let use_prefix: &[Token] = if !prefix.is_empty() && prefix.len() < limit {
            prefix
        } else {
            &[]
        };
        let capacity = limit.saturating_sub(use_prefix.len()).max(1);
        for chunk in block.tokens.chunks(capacity) {
            let mut combined = Vec::with_capacity(use_prefix.len() + chunk.len());
            combined.extend_from_slice(use_prefix);
            combined.extend_from_slice(chunk);
            push_batch(&mut batches, combined)?;
        }
    }
    if let Some(cur) = current {
        if !cur.is_empty() {
            push_batch(&mut batches, cur)?;
        }
    }
    if batches.is_empty() {
        Ok(vec![JobBatch {
            tokens: tokens[..tokens.len().min(limit)].to_vec(),
        }])
    } else {
        Ok(batches)
    }
}

/// Partition tokenized job description lines into token-bounded batches while preserving section heading prefixes.
#[must_use]
pub fn plan_job_batches(job: &str, tokens: &[Token], limit: usize) -> Vec<JobBatch> {
    plan_job_batches_bounded(job, tokens, limit, None)
        .expect("unbounded plan_job_batches cannot exceed limit")
}

fn plan_job(job: &str, max_tokens: usize, tokenizer: &ByteLevelBpeTokenizer) -> Result<PlannedJob> {
    let all_job_tokens = tokenizer.tokenize(job);
    let budget = max_tokens.min(7999);
    let job_limit = ((budget * 35) / 100).min(2048);
    let job_batches =
        plan_job_batches_bounded(job, &all_job_tokens, job_limit, Some(MAX_JOB_BATCHES))?;
    let max_job_tokens = job_batches
        .iter()
        .map(|b| b.tokens.len())
        .max()
        .unwrap_or(0);
    let jd_tokens = if job_batches.len() == 1 {
        job_batches[0].tokens.len()
    } else {
        max_job_tokens
    };
    let trimmed = all_job_tokens.len() > job_limit || job_batches.len() > 1;
    let jd_trimmed_from = trimmed.then_some(all_job_tokens.len());
    Ok(PlannedJob {
        all_job_tokens,
        budget,
        job_batches,
        max_job_tokens,
        jd_tokens,
        jd_trimmed_from,
    })
}

fn validate_provided_requirements(job: &str, requirements: &[RequirementSpec]) -> Result<()> {
    if requirements.len() > MAX_REQUIREMENTS_PER_AUDIT {
        return Err(LocalAtsError::LimitExceeded(
            "Requirement count exceeds maximum audit limit".into(),
        ));
    }
    let tindex = TextIndex::new(job);
    let total_chars = tindex.char_len();
    let mut seen_ids = HashSet::with_capacity(requirements.len());
    for req in requirements {
        if req.req_id.is_empty() || !seen_ids.insert(req.req_id.as_str()) {
            return Err(LocalAtsError::InvalidInput(
                "Pre-extracted requirements must have unique non-empty reqId values".into(),
            ));
        }
        if req.char_start >= req.char_end || req.char_end > total_chars {
            return Err(LocalAtsError::InvalidInput(
                "Pre-extracted requirement span lies outside the normalized job description".into(),
            ));
        }
        if tindex.slice(job, req.char_start, req.char_end) != req.quote {
            return Err(LocalAtsError::InvalidInput(
                "Pre-extracted requirement quote does not match the normalized job description"
                    .into(),
            ));
        }
    }
    Ok(())
}

fn validate_reader_output(output: &ReaderOutput, request: &ReaderInput) -> Result<()> {
    let n = request.input_ids.len();
    let r = request.membership.len();

    let bio_ok = output.bio.len() == n
        && output
            .bio
            .iter()
            .all(|row| row.iter().all(|v| v.is_finite()));
    let support_count_ok = if r == 0 {
        output.support.len() <= 1
    } else {
        output.support.len() == r
    };
    let support_ok = support_count_ok
        && output
            .support
            .iter()
            .all(|row| row.iter().all(|v| v.is_finite()));
    let evidence_count_ok = if r == 0 {
        output.evidence.len() <= 1
    } else {
        output.evidence.len() == r
    };
    let evidence_ok = evidence_count_ok
        && output
            .evidence
            .iter()
            .all(|row| (row.len() == n || row.len() == n + 1) && row.iter().all(|v| v.is_finite()));
    let prob_ok = output.null_evidence_prob.as_ref().is_none_or(|probs| {
        probs.len() == r
            && probs
                .iter()
                .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v))
    });
    let logits_ok = output
        .evidence_null_logits
        .as_ref()
        .is_none_or(|logits| logits.len() == r && logits.iter().all(|v| v.is_finite()));

    if !(bio_ok && support_ok && evidence_ok && prob_ok && logits_ok) {
        return Err(LocalAtsError::InvalidReaderOutput(
            "Reader returned invalid BIO, support, or evidence logits".into(),
        ));
    }
    Ok(())
}

fn check_cancelled(cancel: Option<&CancellationToken>) -> Result<()> {
    if cancel.is_some_and(CancellationToken::is_cancelled) {
        return Err(LocalAtsError::Cancelled);
    }
    Ok(())
}

fn project_prediction_with_calibration(
    calibration: &Calibration,
    resume: &str,
    output: &ReaderOutput,
    row_index: usize,
    tokens: &[Token],
    resume_start: usize,
    input_length: usize,
) -> Result<WindowPrediction> {
    let row = &output.evidence[row_index];
    let mut null_logit = None;
    let mut null_probability = None;
    if row.len() == input_length + 1 {
        null_logit = Some(row[input_length]);
    } else if let Some(ref logits) = output.evidence_null_logits {
        null_logit = Some(logits[row_index]);
    } else if let Some(ref probs) = output.null_evidence_prob {
        null_probability = Some(probs[row_index]);
    }
    let slice_end = resume_start + tokens.len();
    if slice_end > row.len() {
        return Err(LocalAtsError::InvalidReaderOutput(
            "Evidence logits do not align with resume tokens".into(),
        ));
    }
    let projection = project_evidence_details(
        resume,
        tokens,
        &row[resume_start..slice_end],
        null_logit,
        null_probability,
    )?;
    let cal = calibrate(&output.support[row_index], calibration)?;
    Ok(WindowPrediction {
        label: cal.label,
        probabilities: cal.probabilities,
        entropy: cal.entropy,
        confidence: cal.confidence,
        evidence: projection.spans,
        null_evidence_probability: projection
            .has_null_slot
            .then_some(projection.null_probability),
    })
}

fn prepare_joint_request(
    cls_id: u32,
    sep_id: u32,
    resume_tokens: &[Token],
    win_start: usize,
    win_end: usize,
    batch_tokens: &[Token],
    specs: &[&RequirementSpec],
) -> ReaderInput {
    let res_slice = &resume_tokens[win_start..win_end];
    let mut ids = Vec::with_capacity(batch_tokens.len() + res_slice.len() + 3);
    ids.push(cls_id);
    ids.extend(batch_tokens.iter().map(|t| t.id));
    ids.push(sep_id);
    ids.extend(res_slice.iter().map(|t| t.id));
    ids.push(sep_id);

    let total_len = ids.len();
    let membership = if specs.is_empty() {
        let mut mask = vec![0.0_f32; total_len];
        mask[0] = 1.0;
        vec![mask]
    } else {
        specs
            .iter()
            .map(|row| {
                let idxs = membership_indexes(row, batch_tokens);
                let mut mask = vec![0.0_f32; total_len];
                if !idxs.is_empty() {
                    let weight = 1.0_f32 / (idxs.len() as f32);
                    for idx in idxs {
                        mask[idx + 1] = weight;
                    }
                }
                mask
            })
            .collect()
    };
    ReaderInput {
        input_ids: ids,
        resume_start: batch_tokens.len() + 2,
        membership,
    }
}

fn prepare_jd_only_ids(cls_id: u32, sep_id: u32, batch_tokens: &[Token]) -> ReaderInput {
    let mut ids = Vec::with_capacity(batch_tokens.len() + 2);
    ids.push(cls_id);
    ids.extend(batch_tokens.iter().map(|t| t.id));
    ids.push(sep_id);
    ReaderInput {
        input_ids: ids,
        resume_start: batch_tokens.len() + 2,
        membership: Vec::new(),
    }
}

fn wire_timeline(timeline: Timeline, offsets: &[usize]) -> Timeline {
    Timeline {
        career_years: timeline.career_years,
        internship_years: timeline.internship_years,
        confidence: timeline.confidence,
        intervals: timeline
            .intervals
            .into_iter()
            .map(|i| TimelineInterval {
                quote: i.quote,
                char_start: to_wire_offset(offsets, i.char_start),
                char_end: to_wire_offset(offsets, i.char_end),
                start_month: i.start_month,
                end_month: i.end_month,
                kind: i.kind,
            })
            .collect(),
        excluded_intervals: timeline
            .excluded_intervals
            .into_iter()
            .map(|e| ExcludedInterval {
                quote: e.quote,
                char_start: to_wire_offset(offsets, e.char_start),
                char_end: to_wire_offset(offsets, e.char_end),
                start_month: e.start_month,
                end_month: e.end_month,
                reason: e.reason,
            })
            .collect(),
        diagnostics: timeline.diagnostics,
    }
}

fn wire_copy(copy: CopyAudit, offsets: &[usize]) -> CopyAudit {
    CopyAudit {
        copied_ratio: copy.copied_ratio,
        copied_spans: copy
            .copied_spans
            .into_iter()
            .map(|s| CopiedSpan {
                quote: s.quote,
                char_start: to_wire_offset(offsets, s.char_start),
                char_end: to_wire_offset(offsets, s.char_end),
                kind: s.kind,
            })
            .collect(),
        flagged_requirement_ids: copy.flagged_requirement_ids,
    }
}

fn wire_finding(finding: Finding, offsets: &[usize]) -> Finding {
    Finding {
        evidence_spans: finding
            .evidence_spans
            .into_iter()
            .map(|e| EvidenceSpan {
                quote: e.quote,
                char_start: to_wire_offset(offsets, e.char_start),
                char_end: to_wire_offset(offsets, e.char_end),
                line_number: e.line_number,
                attention_mass: e.attention_mass,
                source: e.source,
            })
            .collect(),
        ..finding
    }
}

/// Next step emitted by [`ExtractJobSession::next_step`].
#[derive(Debug, Clone)]
pub enum ExtractJobStep {
    ReaderRequest { request_id: u32, input: ReaderInput },
    Complete(ExtractedJobRequirements),
}

/// Resumable, runtime-agnostic job-requirement extraction session.
///
/// Used directly by native Rust (`extract_job_requirements`), WebAssembly (`sdk-wasm`),
/// and Python (`sdk-py`) so every runtime shares the exact same JD planning, BIO decoding,
/// and requirement-binding logic.
pub struct ExtractJobSession {
    job: String,
    model_info: ModelInfo,
    tokenizer_sha256: String,
    extraction_max_tokens: usize,
    cls_id: u32,
    sep_id: u32,
    planned: PlannedJob,
    batch_cursor: usize,
    decoded: Vec<DecodedRequirement>,
    next_request_id: u32,
    in_flight: Option<(u32, usize, ReaderInput)>,
    done: bool,
    cancel: CancellationToken,
}

impl ExtractJobSession {
    /// Start a resumable JD-only requirement extraction session.
    pub fn start(
        tokenizer: &ByteLevelBpeTokenizer,
        max_tokens: usize,
        model_info: ModelInfo,
        job_raw: &str,
        cancellation: Option<CancellationToken>,
    ) -> Result<Self> {
        let cancel = cancellation.unwrap_or_default();
        check_cancelled(Some(&cancel))?;
        let job = normalize_text(job_raw);
        let planned = plan_job(&job, max_tokens, tokenizer)?;
        if job.trim().is_empty() || !planned.job_batches.iter().any(|b| !b.tokens.is_empty()) {
            return Err(LocalAtsError::InvalidInput(
                "Both documents must contain model tokens".into(),
            ));
        }
        Ok(Self {
            job,
            model_info,
            tokenizer_sha256: tokenizer.live_fingerprint_sha256(),
            extraction_max_tokens: planned.budget,
            cls_id: tokenizer.cls_id,
            sep_id: tokenizer.sep_id,
            planned,
            batch_cursor: 0,
            decoded: Vec::new(),
            next_request_id: 1,
            in_flight: None,
            done: false,
            cancel,
        })
    }

    /// Cooperatively cancel this session.
    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    /// Advance the extraction state machine to the next reader request or final result.
    pub fn next_step(&mut self) -> Result<ExtractJobStep> {
        check_cancelled(Some(&self.cancel))?;
        if self.done {
            return Err(LocalAtsError::State(
                "Job extraction session has already completed".into(),
            ));
        }
        if self.in_flight.is_some() {
            return Err(LocalAtsError::State(
                "Previous extraction reader request has not been submitted".into(),
            ));
        }
        while self.batch_cursor < self.planned.job_batches.len() {
            let idx = self.batch_cursor;
            if self.planned.job_batches[idx].tokens.is_empty() {
                self.batch_cursor += 1;
                continue;
            }
            let input = prepare_jd_only_ids(
                self.cls_id,
                self.sep_id,
                &self.planned.job_batches[idx].tokens,
            );
            let request_id = self.next_request_id;
            self.next_request_id = self.next_request_id.wrapping_add(1).max(1);
            self.in_flight = Some((request_id, idx, input.clone()));
            return Ok(ExtractJobStep::ReaderRequest { request_id, input });
        }

        let resolved = resolve_requirements(&self.job, &self.decoded);
        validate_provided_requirements(&self.job, &resolved)?;
        let mut warnings = Vec::new();
        if self.planned.jd_trimmed_from.is_some() {
            warnings.push("jd_trimmed".to_string());
        }
        let diagnostics = ExtractionDiagnostics {
            jd_tokens: self.planned.jd_tokens,
            resolved_requirements: resolved.len(),
            jd_trimmed_from_tokens: self.planned.jd_trimmed_from,
            warnings,
        };
        let requirements_sha256 = hash_requirement_specs(&resolved);
        self.done = true;
        Ok(ExtractJobStep::Complete(ExtractedJobRequirements {
            normalized_jd_sha256: sha256_hex(self.job.as_bytes()),
            model_id: self.model_info.id.clone(),
            model_sha256: self.model_info.sha256.clone(),
            tokenizer_sha256: self.tokenizer_sha256.clone(),
            extraction_max_tokens: self.extraction_max_tokens,
            requirements: resolved,
            requirements_sha256,
            diagnostics,
        }))
    }

    /// Submit the neural reader output for an in-flight `request_id`.
    pub fn submit(&mut self, request_id: u32, output: ReaderOutput) -> Result<()> {
        check_cancelled(Some(&self.cancel))?;
        let Some((expected_id, batch_idx, expected_input)) = self.in_flight.take() else {
            return Err(LocalAtsError::State(
                "No in-flight extraction reader request to submit".into(),
            ));
        };
        if request_id != expected_id {
            return Err(LocalAtsError::InvalidInput(format!(
                "Unexpected extraction request id {request_id}, expected {expected_id}"
            )));
        }
        validate_reader_output(&output, &expected_input)?;
        self.decoded.extend(decode_bio(
            &self.job,
            &self.planned.job_batches[batch_idx].tokens,
            &output.bio,
        ));
        self.batch_cursor = batch_idx + 1;
        Ok(())
    }
}

/// Configuration for a resumable [`AuditSession`].
#[derive(Debug, Clone)]
pub struct AuditSessionConfig {
    pub model_info: ModelInfo,
    pub max_tokens: usize,
    pub window_max_tokens: Option<usize>,
    pub window_overlap_tokens: Option<usize>,
    pub jd_only_bio: bool,
    /// When `true`, single-batch joint audits score rule-resolved spans on the first BIO pass
    /// and reuse the output when BIO resolution produces identical requirement spans.
    pub independent_bio: bool,
    pub calibration: Calibration,
    pub policy: Policy,
    pub document_metadata: Option<DocumentMetadata>,
    pub uncertain_layout_override: Option<bool>,
    pub cancellation: Option<CancellationToken>,
}

/// Next step emitted by [`AuditSession::next_step`].
#[derive(Debug, Clone)]
pub enum AuditStep {
    ReaderRequest { request_id: u32, input: ReaderInput },
    Complete(Box<AuditReportV1>),
}

struct ScoreTask {
    batch_idx: usize,
    window_idx: usize,
    /// Indices into `specs` scored in this batch call.
    spec_positions: Vec<usize>,
}

enum AuditPhase {
    ExtractJdOnly {
        batch_idx: usize,
        decoded: Vec<DecodedRequirement>,
    },
    ExtractSingleJoint {
        initial: Vec<RequirementSpec>,
    },
    ExtractMultiJoint {
        rule_resolved: Vec<RequirementSpec>,
        batch_idx: usize,
        decoded: Vec<DecodedRequirement>,
    },
    Score {
        specs: Vec<RequirementSpec>,
        tasks: Vec<ScoreTask>,
        task_idx: usize,
        predictions: Vec<Vec<WindowPrediction>>,
        omitted: usize,
        omitted_mandatory: usize,
    },
    Done,
}

enum InFlightKind {
    ExtractJdOnly { batch_idx: usize },
    ExtractSingleJoint,
    ExtractMultiJoint { batch_idx: usize },
    Score { task_idx: usize },
}

/// Resumable, runtime-agnostic LocalATS v2 audit state machine.
///
/// Drives planning, requirement extraction, multi-window scoring, deterministic guardrails,
/// copy audit, coverage scoring, and UTF-16 wire projection identically across native Rust,
/// WebAssembly (`sdk-wasm` / `@cognical/localats`), and Python (`sdk-py`).
pub struct AuditSession {
    resume: String,
    job: String,
    evaluation_date: String,
    model_info: ModelInfo,
    calibration: Calibration,
    policy: Policy,
    independent_bio: bool,
    cls_id: u32,
    sep_id: u32,
    planned: PlannedJob,
    resume_tokens: Vec<Token>,
    windows: Vec<ResumeWindow>,
    timeline: Timeline,
    pdf_layout: Option<PdfLayout>,
    hidden_text_detected: Option<bool>,
    warnings: Vec<String>,
    caller_supplied_partial: bool,
    phase: AuditPhase,
    next_request_id: u32,
    in_flight: Option<(u32, InFlightKind, ReaderInput)>,
    cancel: CancellationToken,
}

impl AuditSession {
    /// Start a resumable audit session from normalized or raw resume/JD text.
    pub fn start(
        tokenizer: &ByteLevelBpeTokenizer,
        config: AuditSessionConfig,
        resume_raw: &str,
        job_raw: &str,
        evaluation_date: &str,
        prepared_job: Option<&ExtractedJobRequirements>,
        pre_extracted_requirements: Option<&[RequirementSpec]>,
    ) -> Result<Self> {
        if prepared_job.is_some() && pre_extracted_requirements.is_some() {
            return Err(LocalAtsError::InvalidInput(
                "Provide only one requirements input".into(),
            ));
        }
        let cancel = config.cancellation.unwrap_or_default();
        check_cancelled(Some(&cancel))?;
        let resume = normalize_text(resume_raw);
        let job = normalize_text(job_raw);
        check_cancelled(Some(&cancel))?;
        let pdf_layout = config.document_metadata.as_ref().and_then(|m| m.pdf_layout);
        let uncertain_layout = config.uncertain_layout_override.unwrap_or(matches!(
            pdf_layout,
            Some(PdfLayout::Scanned | PdfLayout::TwoColumn | PdfLayout::TableGrid)
        ));
        let timeline = parse_timeline(&resume, evaluation_date, uncertain_layout)?;
        check_cancelled(Some(&cancel))?;
        if job.trim().is_empty() || resume.trim().is_empty() {
            return Err(LocalAtsError::InvalidInput(
                "Provide resume text and a job description".into(),
            ));
        }

        if let Some(prepared) = prepared_job {
            let jd_hash = sha256_hex(job.as_bytes());
            let effective_budget = config.max_tokens.min(7999);
            if prepared.normalized_jd_sha256 != jd_hash
                || prepared.model_id != config.model_info.id
                || prepared.model_sha256 != config.model_info.sha256
                || prepared.tokenizer_sha256 != tokenizer.live_fingerprint_sha256()
                || prepared.extraction_max_tokens != effective_budget
                || prepared.diagnostics.resolved_requirements != prepared.requirements.len()
                || prepared.requirements_sha256 != hash_requirement_specs(&prepared.requirements)
            {
                return Err(LocalAtsError::InvalidInput(
                    "Prepared job requirements do not match the current job description, tokenizer, budget, or model"
                        .into(),
                ));
            }
            validate_provided_requirements(&job, &prepared.requirements)?;
        } else if let Some(provided) = pre_extracted_requirements {
            validate_provided_requirements(&job, provided)?;
        }

        let planned = plan_job(&job, config.max_tokens, tokenizer)?;
        check_cancelled(Some(&cancel))?;
        let resume_tokens = tokenizer.tokenize(&resume);
        check_cancelled(Some(&cancel))?;
        let base_capacity = planned
            .budget
            .saturating_sub(planned.max_job_tokens)
            .saturating_sub(3);
        if base_capacity < 1 {
            return Err(LocalAtsError::InvalidInput(
                "Resume token capacity must be positive".into(),
            ));
        }
        let window_limit = match config.window_max_tokens {
            Some(wl) if wl > 0 => base_capacity.min(wl),
            _ => base_capacity,
        };
        let overlap = config.window_overlap_tokens.unwrap_or(256);
        let windows = plan_windows_bounded(
            &resume,
            &resume_tokens,
            window_limit,
            overlap,
            Some(MAX_RESUME_WINDOWS),
        )?;
        if windows.is_empty() || !planned.job_batches.iter().any(|b| !b.tokens.is_empty()) {
            return Err(LocalAtsError::InvalidInput(
                "Both documents must contain model tokens".into(),
            ));
        }

        let mut warnings = Vec::new();
        let mut hidden_text_detected = None;
        if let Some(meta) = config.document_metadata {
            hidden_text_detected = meta.hidden_text_detected;
            warnings.extend(meta.warnings);
        }
        if hidden_text_detected == Some(true)
            && !warnings.iter().any(|w| w == "hidden_text_detected")
        {
            warnings.push("hidden_text_detected".to_string());
        }
        if planned.jd_trimmed_from.is_some() {
            warnings.push("jd_trimmed".to_string());
        }
        let caller_supplied_partial = pre_extracted_requirements.is_some();
        if caller_supplied_partial {
            warnings.push("caller_supplied_requirements".to_string());
        }

        let mut session = Self {
            resume,
            job,
            evaluation_date: evaluation_date.to_string(),
            model_info: config.model_info,
            calibration: config.calibration,
            policy: config.policy,
            independent_bio: config.independent_bio,
            cls_id: tokenizer.cls_id,
            sep_id: tokenizer.sep_id,
            planned,
            resume_tokens,
            windows,
            timeline,
            pdf_layout,
            hidden_text_detected,
            warnings,
            caller_supplied_partial,
            phase: AuditPhase::Done,
            next_request_id: 1,
            in_flight: None,
            cancel,
        };

        if let Some(prepared) = prepared_job {
            session.enter_score_phase(prepared.requirements.clone(), None)?;
        } else if let Some(provided) = pre_extracted_requirements {
            session.enter_score_phase(provided.to_vec(), None)?;
        } else if config.jd_only_bio {
            session.phase = AuditPhase::ExtractJdOnly {
                batch_idx: 0,
                decoded: Vec::new(),
            };
        } else if session.planned.job_batches.len() == 1 {
            let initial = if session.independent_bio {
                let batch_tokens = &session.planned.job_batches[0].tokens;
                let rule_resolved = resolve_requirements(&session.job, &[]);
                if rule_resolved.len() > MAX_REQUIREMENTS_PER_AUDIT {
                    return Err(LocalAtsError::LimitExceeded(
                        "Requirement count exceeds maximum audit limit".into(),
                    ));
                }
                rule_resolved
                    .into_iter()
                    .filter(|req| !membership_indexes(req, batch_tokens).is_empty())
                    .collect()
            } else {
                Vec::new()
            };
            session.phase = AuditPhase::ExtractSingleJoint { initial };
        } else {
            let rule_resolved = resolve_requirements(&session.job, &[]);
            if rule_resolved.len() > MAX_REQUIREMENTS_PER_AUDIT {
                return Err(LocalAtsError::LimitExceeded(
                    "Requirement count exceeds maximum audit limit".into(),
                ));
            }
            session.phase = AuditPhase::ExtractMultiJoint {
                rule_resolved,
                batch_idx: 0,
                decoded: Vec::new(),
            };
        }
        Ok(session)
    }

    /// Cooperatively cancel this audit session.
    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    fn alloc_request_id(&mut self) -> u32 {
        let id = self.next_request_id;
        self.next_request_id = self.next_request_id.wrapping_add(1).max(1);
        id
    }

    fn enter_score_phase(
        &mut self,
        resolved: Vec<RequirementSpec>,
        single_reuse: Option<(Vec<RequirementSpec>, ReaderOutput)>,
    ) -> Result<()> {
        if resolved.len() > MAX_REQUIREMENTS_PER_AUDIT {
            return Err(LocalAtsError::LimitExceeded(
                "Requirement count exceeds maximum audit limit".into(),
            ));
        }
        let mut tasks = Vec::new();
        let (specs, mut predictions, omitted, omitted_mandatory) = if self.planned.job_batches.len()
            == 1
        {
            let batch_tokens = &self.planned.job_batches[0].tokens;
            let mut specs_idx = Vec::new();
            for (i, req) in resolved.iter().enumerate() {
                if !membership_indexes(req, batch_tokens).is_empty() {
                    specs_idx.push(i);
                }
            }
            let spec_set: HashSet<usize> = specs_idx.iter().copied().collect();
            let omitted = resolved.len() - specs_idx.len();
            let omitted_mandatory = resolved
                .iter()
                .enumerate()
                .filter(|(i, req)| !spec_set.contains(i) && req.necessity == Necessity::Required)
                .count();
            if specs_idx.len() != resolved.len() {
                self.warnings
                    .push("requirements_outside_model_context".to_string());
            }
            if specs_idx.is_empty() {
                self.warnings.push("no_requirements_resolved".to_string());
            }
            let specs: Vec<RequirementSpec> =
                specs_idx.iter().map(|&i| resolved[i].clone()).collect();
            let mut predictions: Vec<Vec<WindowPrediction>> = vec![Vec::new(); specs.len()];
            if !specs.is_empty() {
                let mut start_window_idx = 0usize;
                if let Some((initial, first_output)) = single_reuse {
                    let matches_initial = initial.len() == specs.len()
                        && initial
                            .iter()
                            .zip(specs.iter())
                            .all(|(a, b)| a.char_start == b.char_start && a.char_end == b.char_end);
                    if matches_initial {
                        let w0 = &self.windows[0];
                        let tokens = &self.resume_tokens[w0.token_start..w0.token_end];
                        let resume_start = batch_tokens.len() + 2;
                        let input_length = batch_tokens.len() + tokens.len() + 3;
                        for (r, preds) in predictions.iter_mut().enumerate() {
                            preds.push(project_prediction_with_calibration(
                                &self.calibration,
                                &self.resume,
                                &first_output,
                                r,
                                tokens,
                                resume_start,
                                input_length,
                            )?);
                        }
                        start_window_idx = 1;
                    }
                }
                let all_positions: Vec<usize> = (0..specs.len()).collect();
                for window_idx in start_window_idx..self.windows.len() {
                    tasks.push(ScoreTask {
                        batch_idx: 0,
                        window_idx,
                        spec_positions: all_positions.clone(),
                    });
                }
            }
            (specs, predictions, omitted, omitted_mandatory)
        } else {
            let mut scored_resolved_indexes: Vec<usize> = Vec::new();
            let mut batch_resolved_indexes: Vec<Vec<usize>> =
                vec![Vec::new(); self.planned.job_batches.len()];
            let mut split_requirements = 0usize;
            let mut split_mandatory = 0usize;

            for (index, req) in resolved.iter().enumerate() {
                let full_count = membership_indexes(req, &self.planned.all_job_tokens).len();
                let full_batch = if full_count > 0 {
                    self.planned
                        .job_batches
                        .iter()
                        .position(|b| membership_indexes(req, &b.tokens).len() >= full_count)
                } else {
                    None
                };
                if let Some(bi) = full_batch {
                    scored_resolved_indexes.push(index);
                    batch_resolved_indexes[bi].push(index);
                    continue;
                }
                let mut best_batch = None;
                let mut best_count = 0usize;
                for (bi, batch) in self.planned.job_batches.iter().enumerate() {
                    let c = membership_indexes(req, &batch.tokens).len();
                    if c > best_count {
                        best_count = c;
                        best_batch = Some(bi);
                    }
                }
                if let Some(bi) = best_batch {
                    scored_resolved_indexes.push(index);
                    batch_resolved_indexes[bi].push(index);
                    split_requirements += 1;
                    if req.necessity == Necessity::Required {
                        split_mandatory += 1;
                    }
                }
            }

            let specs: Vec<RequirementSpec> = scored_resolved_indexes
                .iter()
                .map(|&i| resolved[i].clone())
                .collect();
            let scored_set: HashSet<usize> = scored_resolved_indexes.iter().copied().collect();
            let omitted = (resolved.len() - specs.len()) + split_requirements;
            let omitted_mandatory = resolved
                .iter()
                .enumerate()
                .filter(|(i, req)| !scored_set.contains(i) && req.necessity == Necessity::Required)
                .count()
                + split_mandatory;
            if omitted > 0 {
                self.warnings
                    .push("requirements_outside_model_context".to_string());
            }
            if specs.is_empty() {
                self.warnings.push("no_requirements_resolved".to_string());
            }
            let mut score_positions =
                std::collections::HashMap::with_capacity(scored_resolved_indexes.len());
            for (pos, &res_idx) in scored_resolved_indexes.iter().enumerate() {
                score_positions.insert(res_idx, pos);
            }
            let predictions: Vec<Vec<WindowPrediction>> = vec![Vec::new(); specs.len()];
            for (batch_idx, res_indexes) in batch_resolved_indexes.iter().enumerate() {
                if res_indexes.is_empty() {
                    continue;
                }
                let positions: Vec<usize> =
                    res_indexes.iter().map(|i| score_positions[i]).collect();
                for window_idx in 0..self.windows.len() {
                    tasks.push(ScoreTask {
                        batch_idx,
                        window_idx,
                        spec_positions: positions.clone(),
                    });
                }
            }
            (specs, predictions, omitted, omitted_mandatory)
        };

        let _ = &mut predictions;
        self.phase = AuditPhase::Score {
            specs,
            tasks,
            task_idx: 0,
            predictions,
            omitted,
            omitted_mandatory,
        };
        Ok(())
    }

    /// Advance the audit state machine to the next reader request or completed [`AuditReportV1`].
    pub fn next_step(&mut self) -> Result<AuditStep> {
        check_cancelled(Some(&self.cancel))?;
        if self.in_flight.is_some() {
            return Err(LocalAtsError::State(
                "Previous reader request has not been submitted".into(),
            ));
        }

        loop {
            match &mut self.phase {
                AuditPhase::Done => {
                    return Err(LocalAtsError::State(
                        "Audit session has already completed".into(),
                    ));
                }
                AuditPhase::ExtractJdOnly { batch_idx, .. } => {
                    let mut idx = *batch_idx;
                    while idx < self.planned.job_batches.len()
                        && self.planned.job_batches[idx].tokens.is_empty()
                    {
                        idx += 1;
                    }
                    *batch_idx = idx;
                    if idx < self.planned.job_batches.len() {
                        let input = prepare_jd_only_ids(
                            self.cls_id,
                            self.sep_id,
                            &self.planned.job_batches[idx].tokens,
                        );
                        let request_id = self.alloc_request_id();
                        self.in_flight = Some((
                            request_id,
                            InFlightKind::ExtractJdOnly { batch_idx: idx },
                            input.clone(),
                        ));
                        return Ok(AuditStep::ReaderRequest { request_id, input });
                    }
                    let decoded = match std::mem::replace(&mut self.phase, AuditPhase::Done) {
                        AuditPhase::ExtractJdOnly { decoded, .. } => decoded,
                        _ => Vec::new(),
                    };
                    let resolved = resolve_requirements(&self.job, &decoded);
                    self.enter_score_phase(resolved, None)?;
                }
                AuditPhase::ExtractSingleJoint { initial } => {
                    let first_window = &self.windows[0];
                    let batch_tokens = &self.planned.job_batches[0].tokens;
                    let init_refs: Vec<&RequirementSpec> = initial.iter().collect();
                    let input = prepare_joint_request(
                        self.cls_id,
                        self.sep_id,
                        &self.resume_tokens,
                        first_window.token_start,
                        first_window.token_end,
                        batch_tokens,
                        &init_refs,
                    );
                    let request_id = self.alloc_request_id();
                    self.in_flight =
                        Some((request_id, InFlightKind::ExtractSingleJoint, input.clone()));
                    return Ok(AuditStep::ReaderRequest { request_id, input });
                }
                AuditPhase::ExtractMultiJoint {
                    rule_resolved,
                    batch_idx,
                    ..
                } => {
                    let idx = *batch_idx;
                    if idx < self.planned.job_batches.len() {
                        let first_window = &self.windows[0];
                        let batch_tokens = &self.planned.job_batches[idx].tokens;
                        let initial: Vec<&RequirementSpec> = rule_resolved
                            .iter()
                            .filter(|r| !membership_indexes(r, batch_tokens).is_empty())
                            .collect();
                        let input = prepare_joint_request(
                            self.cls_id,
                            self.sep_id,
                            &self.resume_tokens,
                            first_window.token_start,
                            first_window.token_end,
                            batch_tokens,
                            &initial,
                        );
                        let request_id = self.alloc_request_id();
                        self.in_flight = Some((
                            request_id,
                            InFlightKind::ExtractMultiJoint { batch_idx: idx },
                            input.clone(),
                        ));
                        return Ok(AuditStep::ReaderRequest { request_id, input });
                    }
                    let decoded = match std::mem::replace(&mut self.phase, AuditPhase::Done) {
                        AuditPhase::ExtractMultiJoint { decoded, .. } => decoded,
                        _ => Vec::new(),
                    };
                    let resolved = resolve_requirements(&self.job, &decoded);
                    self.enter_score_phase(resolved, None)?;
                }
                AuditPhase::Score {
                    specs,
                    tasks,
                    task_idx,
                    ..
                } => {
                    let idx = *task_idx;
                    if idx < tasks.len() {
                        let task = &tasks[idx];
                        let window = &self.windows[task.window_idx];
                        let batch_tokens = &self.planned.job_batches[task.batch_idx].tokens;
                        let batch_specs: Vec<&RequirementSpec> =
                            task.spec_positions.iter().map(|&p| &specs[p]).collect();
                        let input = prepare_joint_request(
                            self.cls_id,
                            self.sep_id,
                            &self.resume_tokens,
                            window.token_start,
                            window.token_end,
                            batch_tokens,
                            &batch_specs,
                        );
                        let request_id = self.alloc_request_id();
                        self.in_flight = Some((
                            request_id,
                            InFlightKind::Score { task_idx: idx },
                            input.clone(),
                        ));
                        return Ok(AuditStep::ReaderRequest { request_id, input });
                    }
                    let (specs, predictions, omitted, omitted_mandatory) =
                        match std::mem::replace(&mut self.phase, AuditPhase::Done) {
                            AuditPhase::Score {
                                specs,
                                predictions,
                                omitted,
                                omitted_mandatory,
                                ..
                            } => (specs, predictions, omitted, omitted_mandatory),
                            _ => unreachable!(),
                        };
                    let report =
                        self.finalize_report(specs, predictions, omitted, omitted_mandatory)?;
                    return Ok(AuditStep::Complete(Box::new(report)));
                }
            }
        }
    }

    /// Submit the neural reader output for an in-flight `request_id`.
    pub fn submit(&mut self, request_id: u32, output: ReaderOutput) -> Result<()> {
        check_cancelled(Some(&self.cancel))?;
        let Some((expected_id, kind, expected_input)) = self.in_flight.take() else {
            return Err(LocalAtsError::State(
                "No in-flight reader request to submit".into(),
            ));
        };
        if request_id != expected_id {
            return Err(LocalAtsError::InvalidInput(format!(
                "Unexpected reader request id {request_id}, expected {expected_id}"
            )));
        }
        validate_reader_output(&output, &expected_input)?;
        match kind {
            InFlightKind::ExtractJdOnly { batch_idx } => {
                if let AuditPhase::ExtractJdOnly {
                    batch_idx: cur,
                    decoded,
                } = &mut self.phase
                {
                    decoded.extend(decode_bio(
                        &self.job,
                        &self.planned.job_batches[batch_idx].tokens,
                        &output.bio,
                    ));
                    *cur = batch_idx + 1;
                }
            }
            InFlightKind::ExtractSingleJoint => {
                let initial = match std::mem::replace(&mut self.phase, AuditPhase::Done) {
                    AuditPhase::ExtractSingleJoint { initial } => initial,
                    _ => Vec::new(),
                };
                let batch_tokens = &self.planned.job_batches[0].tokens;
                let decoded = decode_bio(&self.job, batch_tokens, &output.bio);
                let resolved = resolve_requirements(&self.job, &decoded);
                let reuse = if self.independent_bio {
                    Some((initial, output))
                } else {
                    None
                };
                self.enter_score_phase(resolved, reuse)?;
            }
            InFlightKind::ExtractMultiJoint { batch_idx } => {
                if let AuditPhase::ExtractMultiJoint {
                    batch_idx: cur,
                    decoded,
                    ..
                } = &mut self.phase
                {
                    decoded.extend(decode_bio(
                        &self.job,
                        &self.planned.job_batches[batch_idx].tokens,
                        &output.bio,
                    ));
                    *cur = batch_idx + 1;
                }
            }
            InFlightKind::Score { task_idx } => {
                if let AuditPhase::Score {
                    tasks,
                    task_idx: cur,
                    predictions,
                    ..
                } = &mut self.phase
                {
                    let task = &tasks[task_idx];
                    let window = &self.windows[task.window_idx];
                    let batch_tokens = &self.planned.job_batches[task.batch_idx].tokens;
                    let tokens = &self.resume_tokens[window.token_start..window.token_end];
                    let resume_start = batch_tokens.len() + 2;
                    let input_length = batch_tokens.len() + tokens.len() + 3;
                    for (local_idx, &pos) in task.spec_positions.iter().enumerate() {
                        predictions[pos].push(project_prediction_with_calibration(
                            &self.calibration,
                            &self.resume,
                            &output,
                            local_idx,
                            tokens,
                            resume_start,
                            input_length,
                        )?);
                    }
                    *cur = task_idx + 1;
                }
            }
        }
        Ok(())
    }

    fn finalize_report(
        &mut self,
        specs: Vec<RequirementSpec>,
        predictions: Vec<Vec<WindowPrediction>>,
        omitted: usize,
        omitted_mandatory: usize,
    ) -> Result<AuditReportV1> {
        let cancel = Some(&self.cancel);
        let coverage_complete = !self.caller_supplied_partial && omitted == 0 && !specs.is_empty();
        let diagnostics = DocumentDiagnostics {
            resume_words: word_count(&self.resume),
            resume_tokens: self.resume_tokens.len(),
            jd_tokens: self.planned.jd_tokens,
            window_count: self.windows.len(),
            jd_trimmed_from_tokens: self.planned.jd_trimmed_from,
            scored_requirements: Some(specs.len()),
            omitted_requirements: Some(omitted),
            omitted_mandatory_count: Some(omitted_mandatory),
            coverage_complete: Some(coverage_complete),
            pdf_layout: self.pdf_layout,
            hidden_text_detected: self.hidden_text_detected,
            warnings: std::mem::take(&mut self.warnings),
        };

        let mut findings: Vec<Finding> = Vec::with_capacity(specs.len());
        let mut null_dominated_flags: Vec<bool> = Vec::with_capacity(specs.len());

        for (spec, prediction) in specs.iter().zip(predictions.iter()) {
            check_cancelled(cancel)?;
            let skill_req =
                crate::guardrails::credential_guard::strip_credential_obligations(&spec.quote);
            let skill = analyze_skill(&skill_req, &self.resume);
            let skill_ids: Vec<String> = skill.sub_skills.iter().map(|s| s.id.clone()).collect();
            let neural = merge_predictions(prediction, &skill_ids)?;

            let null_signal = prediction
                .iter()
                .any(|row| row.null_evidence_probability.is_some());
            let mut null_dominated = null_signal
                && prediction.iter().all(|row| {
                    row.null_evidence_probability
                        .is_some_and(|p| p > EVIDENCE_MASS_THRESHOLD)
                });
            if !neural.evidence_spans.is_empty() {
                null_dominated = false;
            }

            let tenure_req: &str = if skill_ids.is_empty() {
                spec.quote.as_str()
            } else {
                skill_req.as_ref()
            };
            let tenure = tenure_guard(
                neural.label,
                tenure_req,
                &self.timeline,
                &TenureContext {
                    resume: Some(&self.resume),
                    required_skill_ids: Some(&skill_ids),
                    denied: !skill.denials.is_empty(),
                },
            );
            let mut rules: Vec<String> = Vec::new();
            if let Some(r) = tenure.rule {
                rules.push(r);
            }
            rules.extend(skill.rules);
            let mut label = tenure.label;
            if label == Label::Supported
                && rules
                    .iter()
                    .any(|r| r == "non_production_scope_cap" || r == "non_work_only_scope_cap")
            {
                label = Label::Partial;
            }
            if label == Label::Supported
                && rules
                    .iter()
                    .any(|r| r.starts_with("major_version_mismatch:"))
            {
                label = Label::Partial;
            }
            if label == Label::Supported && skill.missing_mandatory_skill_group {
                label = Label::Partial;
                rules.push("missing_required_skill_group".to_string());
            }
            let mut evidence = neural.evidence_spans;
            let pure_credential_req =
                crate::guardrails::credential_guard::is_pure_credential_requirement(&spec.quote);
            let satisfied_by_cred_alt = !pure_credential_req
                && crate::guardrails::credential_guard::satisfied_by_credential_alternative(
                    &spec.quote,
                    &self.resume,
                );
            let active_skill_denials = if pure_credential_req || satisfied_by_cred_alt {
                Vec::new()
            } else {
                skill.denials
            };
            if satisfied_by_cred_alt {
                rules.retain(|r| {
                    r != "missing_required_skill_group"
                        && r != "non_production_scope_cap"
                        && r != "non_work_only_scope_cap"
                        && !r.starts_with("major_version_mismatch:")
                });
                if label != Label::Supported {
                    label = Label::Supported;
                    rules.push("credential_alternative_satisfied".to_string());
                }
            }
            if !active_skill_denials.is_empty() {
                label = Label::Contradicted;
                evidence = active_skill_denials.clone();
                rules.push("explicit_skill_denial".to_string());
            }
            let mut reconciled = false;
            if label == Label::Contradicted
                && active_skill_denials.is_empty()
                && !rules.iter().any(|r| r.starts_with("tenure_"))
                && skill.independent_affirmative_reconcile
            {
                label = Label::Partial;
                reconciled = true;
                rules.push("independent_affirmative_reconcile".to_string());
            }
            if !reconciled
                && label == Label::Partial
                && active_skill_denials.is_empty()
                && !rules.iter().any(|r| r.starts_with("tenure_"))
                && !rules
                    .iter()
                    .any(|r| r == "missing_required_skill_group" || r == "non_work_only_scope_cap")
                && skill.production_affirmative
            {
                label = Label::Supported;
                rules.push("production_scope_rescue".to_string());
            }
            if !reconciled
                && matches!(label, Label::NotEvidenced | Label::Partial)
                && active_skill_denials.is_empty()
                && !rules.iter().any(|r| r.starts_with("tenure_"))
                && !rules.iter().any(|r| {
                    r == "non_production_scope_cap"
                        || r == "non_work_only_scope_cap"
                        || r == "missing_required_skill_group"
                })
                && !skill.implied_work_rescue.is_empty()
            {
                label = Label::Supported;
                evidence = skill.implied_work_rescue;
                null_dominated = false;
                rules.push("implied_skill_work_rescue".to_string());
            }
            if matches!(label, Label::Supported | Label::Partial) {
                let cred = credential_guard(label, &spec.quote, &self.resume);
                if let Some(r) = cred.rule {
                    label = cred.label;
                    rules.push(r);
                }
            }
            if label == Label::NotEvidenced {
                evidence.clear();
            }
            null_dominated_flags.push(null_dominated);

            findings.push(Finding {
                req_id: spec.req_id.clone(),
                text: spec.quote.clone(),
                necessity: spec.necessity,
                label,
                probabilities: neural.probabilities,
                confidence: neural.confidence,
                entropy: neural.entropy,
                evidence_spans: evidence,
                sub_skills: skill.sub_skills,
                duration: tenure.duration,
                trace: FindingTrace {
                    neural_label: neural.label,
                    rules_applied: rules,
                    final_label: label,
                },
            });
        }

        check_cancelled(cancel)?;
        let copy_inputs: Vec<CopyFindingInput<'_>> = findings
            .iter()
            .map(|f| CopyFindingInput {
                req_id: &f.req_id,
                label: f.label,
                evidence_spans: &f.evidence_spans,
            })
            .collect();
        let copy = audit_copy_cancellable(&self.resume, &self.job, &specs, &copy_inputs, cancel)?;
        let flagged_ids: HashSet<&str> = copy
            .flagged_requirement_ids
            .iter()
            .map(String::as_str)
            .collect();

        for row in &mut findings {
            if !flagged_ids.contains(row.req_id.as_str()) {
                continue;
            }
            if flagged_copy_has_independent_evidence(&row.evidence_spans, &copy.copied_spans) {
                row.label = Label::Partial;
                row.trace.final_label = Label::Partial;
                row.trace.rules_applied.push("jd_copy_cap".to_string());
            } else {
                row.label = Label::NotEvidenced;
                row.trace.final_label = Label::NotEvidenced;
                row.evidence_spans.clear();
                row.trace
                    .rules_applied
                    .push("jd_copy_no_independent_evidence".to_string());
            }
        }

        for (row, &null_dominated) in findings.iter_mut().zip(null_dominated_flags.iter()) {
            if row.label == Label::NotEvidenced || null_dominated {
                row.evidence_spans.clear();
                if null_dominated && row.label == Label::Supported {
                    row.label = Label::NotEvidenced;
                    row.trace.final_label = Label::NotEvidenced;
                    row.trace
                        .rules_applied
                        .push("null_dominated_no_evidence_cap".to_string());
                }
            }
        }

        let score_inputs: Vec<ScoreFindingInput<'_>> = findings
            .iter()
            .map(|f| ScoreFindingInput {
                req_id: &f.req_id,
                text: &f.text,
                necessity: f.necessity,
                label: f.label,
                duration: f.duration.as_ref(),
            })
            .collect();
        let score = score_coverage(
            &score_inputs,
            self.policy,
            Some(CoverageStatus {
                coverage_complete,
                omitted_mandatory_count: omitted_mandatory,
            }),
        );

        check_cancelled(cancel)?;
        let offsets = utf16_offsets(&self.resume);
        let wire_tl = wire_timeline(self.timeline.clone(), &offsets);
        let wire_cp = wire_copy(copy, &offsets);
        let mut wire_findings = Vec::with_capacity(findings.len());
        for f in findings {
            check_cancelled(cancel)?;
            wire_findings.push(wire_finding(f, &offsets));
        }
        check_cancelled(cancel)?;
        Ok(AuditReportV1 {
            schema_version: AUDIT_REPORT_SCHEMA_VERSION.to_string(),
            model: self.model_info.clone(),
            evaluation_date: self.evaluation_date.clone(),
            document_diagnostics: diagnostics,
            timeline: wire_tl,
            copy_audit: wire_cp,
            score,
            findings: wire_findings,
        })
    }
}

/// Evidence span inside a [`PreviewFinding`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreviewEvidenceSpan {
    pub quote: String,
    pub char_start: usize,
    pub char_end: usize,
    pub line_number: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attention_mass: Option<f64>,
    pub source: String,
}

/// Deterministic preview finding (model-free preview mode used by UI preview workflows).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreviewFinding {
    pub req_id: String,
    pub text: String,
    pub necessity: Necessity,
    pub label: Label,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration: Option<DurationInfo>,
    pub evidence_spans: Vec<PreviewEvidenceSpan>,
    pub sub_skills: Vec<SubSkillStatus>,
}

/// Deterministic preview report (model-free preview mode; clearly marked `runtime: "preview"`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreviewReport {
    pub schema_version: String,
    pub model: ModelInfo,
    pub evaluation_date: String,
    pub document_diagnostics: DocumentDiagnostics,
    pub timeline: Timeline,
    pub copy_audit: CopyAudit,
    pub score: Score,
    pub findings: Vec<PreviewFinding>,
}

fn preview_stem(word: &str) -> &str {
    let mut s = word;
    if s.len() >= 4 && s.ends_with('s') && !s.ends_with("ss") {
        s = &s[..s.len() - 1];
    }
    if s.len() >= 7 && s.ends_with("ment") {
        s = &s[..s.len() - 4];
    } else if s.len() >= 6 && s.ends_with("ing") {
        s = &s[..s.len() - 3];
    } else if s.len() >= 5 && s.ends_with("ed") {
        s = &s[..s.len() - 2];
    }
    if s.len() >= 6 && s.ends_with("er") {
        s = &s[..s.len() - 2];
    }
    if s.len() >= 5 && s.ends_with('e') {
        s = &s[..s.len() - 1];
    }
    s
}

fn preview_duration_scope_terms(quote: &str) -> Vec<String> {
    static WORD_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"[a-z0-9]+(?:-[a-z0-9]+)*").unwrap());
    static GENERIC_WORDS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
        [
            "a",
            "an",
            "and",
            "as",
            "at",
            "be",
            "by",
            "career",
            "commercial",
            "demonstrated",
            "direct",
            "eight",
            "eighteen",
            "eighty",
            "eleven",
            "equivalent",
            "exp",
            "experience",
            "experienced",
            "fifteen",
            "fifty",
            "five",
            "for",
            "forty",
            "four",
            "fourteen",
            "from",
            "full",
            "full-time",
            "hands",
            "hands-on",
            "have",
            "having",
            "in",
            "industry",
            "least",
            "min",
            "minimum",
            "month",
            "months",
            "more",
            "must",
            "nine",
            "nineteen",
            "ninety",
            "of",
            "on",
            "one",
            "or",
            "overall",
            "paid",
            "plus",
            "practical",
            "prior",
            "production",
            "professional",
            "proven",
            "real-world",
            "recent",
            "related",
            "relevant",
            "required",
            "role",
            "roles",
            "seven",
            "seventeen",
            "seventy",
            "similar",
            "six",
            "sixteen",
            "sixty",
            "solid",
            "strong",
            "technical",
            "ten",
            "the",
            "thirteen",
            "thirty",
            "three",
            "time",
            "to",
            "total",
            "track",
            "twelve",
            "twenty",
            "two",
            "using",
            "verified",
            "with",
            "work",
            "working",
            "year",
            "years",
            "yr",
            "yrs",
        ]
        .into_iter()
        .collect()
    });
    let low = quote.to_ascii_lowercase();
    let mut terms = Vec::new();
    let mut seen = HashSet::new();
    for m in WORD_RE.find_iter(&low) {
        let w = m.as_str();
        if w.len() < 2 || w.bytes().all(|b| b.is_ascii_digit()) || GENERIC_WORDS.contains(w) {
            continue;
        }
        let stem = preview_stem(w).to_string();
        if seen.insert(stem.clone()) {
            terms.push(stem);
        }
    }
    terms
}

fn preview_non_skill_scope_terms(quote: &str) -> Vec<String> {
    let stripped_cred = crate::guardrails::credential_guard::strip_credential_obligations(quote);
    let hits = match_tech_skills(&stripped_cred);
    let tindex = TextIndex::new(&stripped_cred);
    let mut cleaned = String::with_capacity(stripped_cred.len());
    let mut cursor = 0usize;
    let mut sorted: Vec<(usize, usize)> = hits
        .into_iter()
        .map(|h| (tindex.char_to_byte(h.start), tindex.char_to_byte(h.end)))
        .collect();
    sorted.sort_unstable();
    for (s, e) in sorted {
        if s > cursor {
            cleaned.push_str(&stripped_cred[cursor..s]);
        }
        cleaned.push(' ');
        cursor = cursor.max(e);
    }
    if cursor < stripped_cred.len() {
        cleaned.push_str(&stripped_cred[cursor..]);
    }
    preview_duration_scope_terms(&cleaned)
}

fn preview_scoped_work_match(
    resume: &str,
    timeline: &Timeline,
    scope_terms: &[String],
) -> (f64, bool, Vec<usize>) {
    static WORD_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"[a-z0-9]+(?:-[a-z0-9]+)*").unwrap());
    static SECTION_STOP_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"(?im)^(?:education|academic|skills|technical\s+skills|core\s+skills|projects|certifications|awards|publications)\s*(?::|$)",
        )
        .unwrap()
    });
    let tindex = TextIndex::new(resume);
    let resume_low = resume.to_ascii_lowercase();
    let resume_stems: HashSet<&str> = WORD_RE
        .find_iter(&resume_low)
        .map(|m| preview_stem(m.as_str()))
        .collect();
    let any_scope_hit = scope_terms
        .iter()
        .any(|t| resume_stems.contains(t.as_str()));

    let mut all_starts_bytes: Vec<usize> = timeline
        .intervals
        .iter()
        .map(|iv| tindex.char_to_byte(iv.char_start))
        .chain(
            timeline
                .excluded_intervals
                .iter()
                .map(|ev| tindex.char_to_byte(ev.char_start)),
        )
        .collect();
    all_starts_bytes.sort_unstable();
    all_starts_bytes.dedup();

    let mut matched_ranges: Vec<(i32, i32)> = Vec::new();
    let mut matched_char_starts: Vec<usize> = Vec::new();
    for iv in timeline
        .intervals
        .iter()
        .filter(|iv| iv.kind == IntervalKind::Work)
    {
        let iv_start_byte = tindex.char_to_byte(iv.char_start);
        let iv_end_byte = tindex.char_to_byte(iv.char_end);
        let start_byte = resume
            .get(..iv_start_byte)
            .and_then(|prefix| prefix.rfind('\n'))
            .map_or(0, |nl| nl + 1);
        let next_interval_start = all_starts_bytes
            .iter()
            .copied()
            .find(|&pos| pos > iv_start_byte)
            .and_then(|pos| {
                resume
                    .get(..pos)
                    .and_then(|prefix| prefix.rfind('\n'))
                    .map(|nl| nl + 1)
            })
            .unwrap_or(resume.len());
        let search_end = next_interval_start.max(iv_end_byte);
        let mut block_end = search_end.min(resume.len());
        if let Some(after_line) = resume.get(iv_end_byte.min(block_end)..block_end) {
            if let Some(stop_m) = SECTION_STOP_RE.find(after_line) {
                block_end = iv_end_byte.min(block_end) + stop_m.start();
            }
        }
        let block_raw = resume.get(start_byte..block_end).unwrap_or("");
        let block_low = block_raw.to_ascii_lowercase();
        let block_stems: HashSet<&str> = WORD_RE
            .find_iter(&block_low)
            .map(|m| preview_stem(m.as_str()))
            .collect();
        let block_has_tech_skill =
            !crate::structure::tech_skills::match_tech_skills(block_raw).is_empty();
        if scope_terms.iter().all(|t| {
            block_stems.contains(t.as_str()) || (t == "softwar" && block_has_tech_skill)
        }) {
            matched_ranges.push((iv.start_month, iv.end_month));
            matched_char_starts.push(iv.char_start);
        }
    }

    if matched_ranges.is_empty() {
        return (0.0, any_scope_hit, matched_char_starts);
    }
    matched_ranges.sort_unstable();
    let mut merged: Vec<(i32, i32)> = Vec::with_capacity(matched_ranges.len());
    for (s, e) in matched_ranges {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    let total_months: i32 = merged.into_iter().map(|(s, e)| (e - s).max(0)).sum();
    (
        f64::from(total_months) / 12.0,
        any_scope_hit,
        matched_char_starts,
    )
}

/// Run the deterministic, model-free preview audit (UTF-16 wire offsets) used by browser UI preview.
pub fn audit_preview(
    resume_raw: &str,
    job_raw: &str,
    evaluation_date: &str,
    document_metadata: Option<DocumentMetadata>,
    uncertain_layout_override: Option<bool>,
    cancellation: Option<&CancellationToken>,
) -> Result<PreviewReport> {
    static PRACTICE_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(?:production|professional|commercial|enterprise|hands[- ]on)\b")
            .unwrap()
    });
    static WEAK_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(?:bootcamp|course(?:work)?|tutorial|class project|practice|familiar(?:ity)?|exposure|interested|eager to learn)\b").unwrap()
    });
    static ACTION_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(?:maintained|operated|deployed|built|managed|ran|shipped|migrated|led|administered|implemented)\b").unwrap()
    });
    static PROD_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"(?i)\b(?:production|customers?|platform|service|availability|on-call|incidents?)\b",
        )
        .unwrap()
    });

    check_cancelled(cancellation)?;
    let text = normalize_text(resume_raw);
    let job = normalize_text(job_raw);
    let pdf_layout = document_metadata.as_ref().and_then(|m| m.pdf_layout);
    let uncertain_layout = uncertain_layout_override.unwrap_or(matches!(
        pdf_layout,
        Some(PdfLayout::Scanned | PdfLayout::TwoColumn | PdfLayout::TableGrid)
    ));
    let timeline = parse_timeline(&text, evaluation_date, uncertain_layout)?;
    let requirements = resolve_requirements(&job, &[]);
    if requirements.len() > MAX_REQUIREMENTS_PER_AUDIT {
        return Err(LocalAtsError::LimitExceeded(
            "Requirement count exceeds maximum audit limit".into(),
        ));
    }

    struct LineMeta<'a> {
        quote: &'a str,
        char_start: usize,
        char_end: usize,
        line_number: usize,
        ids: HashSet<String>,
    }
    let mut lines: Vec<LineMeta<'_>> = Vec::new();
    let mut offset = 0usize;
    for (idx, quote) in text.split('\n').enumerate() {
        let len = quote.chars().count();
        let ids: HashSet<String> = expand_implied_skills(
            match_tech_skills(quote)
                .into_iter()
                .map(|m| m.id)
                .collect::<Vec<_>>(),
        )
        .into_iter()
        .collect();
        lines.push(LineMeta {
            quote,
            char_start: offset,
            char_end: offset + len,
            line_number: idx + 1,
            ids,
        });
        offset += len + 1;
    }

    let mut findings: Vec<PreviewFinding> = Vec::with_capacity(requirements.len());
    for req in &requirements {
        check_cancelled(cancellation)?;
        let min_yrs = minimum_years(&req.quote);
        let skills = skill_guard(&req.quote, &text);
        let skill_ids: Vec<String> = skills.sub_skills.iter().map(|s| s.id.clone()).collect();
        let relevant: Vec<&LineMeta<'_>> = lines
            .iter()
            .filter(|l| req.sub_skills.iter().any(|s| l.ids.contains(&s.id)))
            .collect();
        let req_practice = PRACTICE_RE.is_match(&req.quote);
        let direct: Vec<&LineMeta<'_>> = relevant
            .iter()
            .copied()
            .filter(|l| {
                !WEAK_RE.is_match(l.quote)
                    && (!req_practice || (ACTION_RE.is_match(l.quote) && PROD_RE.is_match(l.quote)))
            })
            .collect();
        let work_timeline_lines: Vec<&LineMeta<'_>> = if min_yrs.is_some() {
            lines
                .iter()
                .filter(|l| {
                    timeline.intervals.iter().any(|iv| {
                        iv.kind == IntervalKind::Work
                            && iv.char_start >= l.char_start
                            && iv.char_start < l.char_end
                    })
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut scoped_years_override: Option<f64> = None;
        let mut scoped_work_lines: Option<Vec<&LineMeta<'_>>> = None;
        let mut label = if !req.sub_skills.is_empty() {
            let cap = skills.rules.iter().any(|r| {
                r == "non_production_scope_cap" || r.starts_with("major_version_mismatch:")
            });
            let all_work = skills.sub_skills.iter().all(|s| s.present_in_work);
            let mut scope_ok = true;
            if let Some(required_years) = min_yrs {
                let extra_scope = preview_non_skill_scope_terms(&req.quote);
                if !extra_scope.is_empty() {
                    let (matched_years, _, matched_starts) =
                        preview_scoped_work_match(&text, &timeline, &extra_scope);
                    if matched_years + 1e-9 < required_years {
                        scope_ok = false;
                        scoped_years_override = Some((matched_years * 10.0).round() / 10.0);
                    }
                    scoped_work_lines = Some(
                        lines
                            .iter()
                            .filter(|l| {
                                matched_starts
                                    .iter()
                                    .any(|&cs| cs >= l.char_start && cs < l.char_end)
                            })
                            .collect(),
                    );
                }
            }
            if all_work
                && !cap
                && scope_ok
                && !direct.is_empty()
                && (min_yrs.is_none() || timeline.confidence == TimelineConfidence::Complete)
            {
                Label::Supported
            } else if !relevant.is_empty()
                || skills.sub_skills.iter().any(|s| s.present_in_skills_only)
            {
                Label::Partial
            } else {
                Label::NotEvidenced
            }
        } else if let Some(required_years) = min_yrs {
            let scope_terms = preview_duration_scope_terms(&req.quote);
            if scope_terms.is_empty() {
                if !work_timeline_lines.is_empty() {
                    let prod_lines_ok = !req_practice
                        || lines.iter().any(|l| {
                            !WEAK_RE.is_match(l.quote)
                                && ACTION_RE.is_match(l.quote)
                                && PROD_RE.is_match(l.quote)
                        });
                    if timeline.confidence == TimelineConfidence::Complete && prod_lines_ok {
                        Label::Supported
                    } else {
                        Label::Partial
                    }
                } else if !relevant.is_empty() {
                    Label::Partial
                } else {
                    Label::NotEvidenced
                }
            } else {
                let (matched_years, any_scope_hit, matched_starts) =
                    preview_scoped_work_match(&text, &timeline, &scope_terms);
                scoped_years_override = Some((matched_years * 10.0).round() / 10.0);
                scoped_work_lines = Some(
                    lines
                        .iter()
                        .filter(|l| {
                            matched_starts
                                .iter()
                                .any(|&cs| cs >= l.char_start && cs < l.char_end)
                        })
                        .collect(),
                );
                let prod_lines_ok = !req_practice
                    || lines.iter().any(|l| {
                        !WEAK_RE.is_match(l.quote)
                            && ACTION_RE.is_match(l.quote)
                            && PROD_RE.is_match(l.quote)
                    });
                if timeline.confidence == TimelineConfidence::Complete
                    && prod_lines_ok
                    && matched_years + 1e-9 >= required_years
                {
                    Label::Supported
                } else if any_scope_hit || !relevant.is_empty() {
                    Label::Partial
                } else {
                    Label::NotEvidenced
                }
            }
        } else if !relevant.is_empty() {
            Label::Partial
        } else {
            Label::NotEvidenced
        };
        let tenure = tenure_guard(
            label,
            &req.quote,
            &timeline,
            &TenureContext {
                resume: Some(&text),
                required_skill_ids: Some(&skill_ids),
                denied: !skills.denials.is_empty(),
            },
        );
        label = tenure.label;
        let mut duration = tenure.duration;
        if let (Some(scoped_yrs), Some(ref mut d)) = (scoped_years_override, &mut duration) {
            d.years = scoped_yrs;
        }
        let pure_cred =
            crate::guardrails::credential_guard::is_pure_credential_requirement(&req.quote);
        let satisfied_by_cred_alt = !pure_cred
            && crate::guardrails::credential_guard::satisfied_by_credential_alternative(
                &req.quote, &text,
            );
        if satisfied_by_cred_alt {
            label = Label::Supported;
        } else {
            let cred = credential_guard(label, &req.quote, &text);
            label = cred.label;
        }
        if !skills.denials.is_empty() && !pure_cred && !satisfied_by_cred_alt {
            label = Label::Contradicted;
        }
        let effective_timeline_lines = scoped_work_lines.unwrap_or(work_timeline_lines);
        let evidence_spans: Vec<PreviewEvidenceSpan> =
            if !skills.denials.is_empty() && !pure_cred && !satisfied_by_cred_alt {
                skills
                    .denials
                    .into_iter()
                    .map(|d| PreviewEvidenceSpan {
                        quote: d.quote,
                        char_start: d.char_start,
                        char_end: d.char_end,
                        line_number: d.line_number,
                        attention_mass: Some(d.attention_mass),
                        source: match d.source {
                            EvidenceSource::Neural => "neural".to_string(),
                            EvidenceSource::ExplicitDenial => "explicit_denial".to_string(),
                        },
                    })
                    .collect()
            } else {
                let mut seen_lines = HashSet::new();
                let mut spans = Vec::new();
                for l in direct
                    .into_iter()
                    .chain(relevant)
                    .chain(effective_timeline_lines)
                {
                if spans.len() >= 3 {
                    break;
                }
                if seen_lines.insert(l.line_number) {
                    spans.push(PreviewEvidenceSpan {
                        quote: l.quote.to_string(),
                        char_start: l.char_start,
                        char_end: l.char_end,
                        line_number: l.line_number,
                        attention_mass: None,
                        source: "rule".to_string(),
                    });
                }
            }
            spans
        };
        findings.push(PreviewFinding {
            req_id: req.req_id.clone(),
            text: req.quote.clone(),
            necessity: req.necessity,
            label,
            duration,
            evidence_spans,
            sub_skills: skills.sub_skills,
        });
    }

    let copy_spans_backing: Vec<Vec<EvidenceSpan>> = findings
        .iter()
        .map(|f| {
            f.evidence_spans
                .iter()
                .map(|s| EvidenceSpan {
                    quote: s.quote.clone(),
                    char_start: s.char_start,
                    char_end: s.char_end,
                    line_number: s.line_number,
                    attention_mass: s.attention_mass.unwrap_or(0.0),
                    source: if s.source == "explicit_denial" {
                        EvidenceSource::ExplicitDenial
                    } else {
                        EvidenceSource::Neural
                    },
                })
                .collect()
        })
        .collect();
    let copy_inputs: Vec<CopyFindingInput<'_>> = findings
        .iter()
        .zip(copy_spans_backing.iter())
        .map(|(f, spans)| CopyFindingInput {
            req_id: &f.req_id,
            label: f.label,
            evidence_spans: spans,
        })
        .collect();
    let copy_audit =
        audit_copy_cancellable(&text, &job, &requirements, &copy_inputs, cancellation)?;
    let flagged_ids: HashSet<&str> = copy_audit
        .flagged_requirement_ids
        .iter()
        .map(String::as_str)
        .collect();
    for f in &mut findings {
        if flagged_ids.contains(f.req_id.as_str()) {
            f.label = Label::Partial;
        }
    }

    let mut warnings = Vec::new();
    let mut hidden_text_detected = None;
    if let Some(meta) = document_metadata {
        hidden_text_detected = meta.hidden_text_detected;
        warnings.extend(meta.warnings);
    }
    if hidden_text_detected == Some(true) && !warnings.iter().any(|w| w == "hidden_text_detected") {
        warnings.push("hidden_text_detected".to_string());
    }

    let score_inputs: Vec<ScoreFindingInput<'_>> = findings
        .iter()
        .map(|f| ScoreFindingInput {
            req_id: &f.req_id,
            text: &f.text,
            necessity: f.necessity,
            label: f.label,
            duration: f.duration.as_ref(),
        })
        .collect();
    let score = score_coverage(
        &score_inputs,
        Policy::Strict,
        Some(CoverageStatus {
            coverage_complete: timeline.confidence == TimelineConfidence::Complete,
            omitted_mandatory_count: 0,
        }),
    );

    let offsets = utf16_offsets(&text);
    let wire_tl = wire_timeline(timeline, &offsets);
    let wire_cp = wire_copy(copy_audit, &offsets);
    let wire_findings = findings
        .into_iter()
        .map(|mut f| {
            f.evidence_spans = f
                .evidence_spans
                .into_iter()
                .map(|mut e| {
                    e.char_start = to_wire_offset(&offsets, e.char_start);
                    e.char_end = to_wire_offset(&offsets, e.char_end);
                    e
                })
                .collect();
            f
        })
        .collect();

    Ok(PreviewReport {
        schema_version: PREVIEW_REPORT_SCHEMA_VERSION.to_string(),
        model: ModelInfo {
            id: "localats-v1-preview".to_string(),
            version: "1.1.0".to_string(),
            backend: "preview".to_string(),
            runtime: "preview".to_string(),
            sha256: "0".repeat(64),
            fallback_reason: None,
        },
        evaluation_date: evaluation_date.to_string(),
        document_diagnostics: DocumentDiagnostics {
            resume_words: word_count(&text),
            resume_tokens: 0,
            jd_tokens: 0,
            window_count: 0,
            jd_trimmed_from_tokens: None,
            scored_requirements: Some(requirements.len()),
            omitted_requirements: Some(0),
            omitted_mandatory_count: Some(0),
            coverage_complete: Some(true),
            pdf_layout,
            hidden_text_detected,
            warnings,
        },
        timeline: wire_tl,
        copy_audit: wire_cp,
        score,
        findings: wire_findings,
    })
}

/// Extract normalized job requirements using a dedicated JD-only BIO pass,
/// binding the result to the normalized JD SHA-256 and active model identity.
pub fn extract_job_requirements<B: ReaderBackend>(
    job_raw: &str,
    backend: &mut B,
    cancellation: Option<&CancellationToken>,
) -> Result<ExtractedJobRequirements> {
    let info = backend.get_info()?;
    let max_tokens = backend.max_tokens();
    let mut session = ExtractJobSession::start(
        backend.tokenizer()?,
        max_tokens,
        info,
        job_raw,
        cancellation.cloned(),
    )?;
    loop {
        match session.next_step()? {
            ExtractJobStep::ReaderRequest { request_id, input } => {
                let output = backend.score(&input)?;
                session.submit(request_id, output)?;
            }
            ExtractJobStep::Complete(extracted) => return Ok(extracted),
        }
    }
}

/// Execute the full LocalATS v2 audit pipeline against a loaded [`ReaderBackend`].
pub fn audit_resume<B: ReaderBackend>(
    backend: &mut B,
    resume_raw: &str,
    job_raw: &str,
    evaluation_date: &str,
    policy: Policy,
    options: AuditOptions<'_>,
) -> Result<AuditReportV1> {
    let model_info = backend.get_info()?;
    let config = AuditSessionConfig {
        model_info,
        max_tokens: backend.max_tokens(),
        window_max_tokens: backend.window_max_tokens(),
        window_overlap_tokens: backend.window_overlap_tokens(),
        jd_only_bio: options
            .jd_only_bio_pass
            .unwrap_or_else(|| backend.jd_only_bio()),
        independent_bio: false,
        calibration: backend.calibration().clone(),
        policy: options.policy.unwrap_or(policy),
        document_metadata: options.document_metadata,
        uncertain_layout_override: None,
        cancellation: options.cancellation,
    };
    let mut session = AuditSession::start(
        backend.tokenizer()?,
        config,
        resume_raw,
        job_raw,
        evaluation_date,
        options.prepared_job,
        options.pre_extracted_requirements,
    )?;
    loop {
        match session.next_step()? {
            AuditStep::ReaderRequest { request_id, input } => {
                let output = backend.score(&input)?;
                session.submit(request_id, output)?;
            }
            AuditStep::Complete(report) => return Ok(*report),
        }
    }
}

/// Stateful LocalATS audit client managing backend lifecycle (`load` / `dispose`).
pub struct LocalAts<B: ReaderBackend> {
    backend: B,
    policy: Policy,
    jd_only_bio_pass: Option<bool>,
    closed: bool,
}

impl<B: ReaderBackend> LocalAts<B> {
    /// Load `backend` and create a ready client with default `policy`.
    pub fn new(mut backend: B, policy: Policy) -> Result<Self> {
        if let Err(err) = backend.load() {
            backend.dispose();
            return Err(err);
        }
        Ok(Self {
            backend,
            policy,
            jd_only_bio_pass: None,
            closed: false,
        })
    }

    /// Configure an explicit default `jd_only_bio_pass` override for this client.
    #[must_use]
    pub fn with_jd_only_bio_pass(mut self, enabled: bool) -> Self {
        self.jd_only_bio_pass = Some(enabled);
        self
    }

    /// Run a single resume-to-JD audit.
    pub fn audit(
        &mut self,
        resume: &str,
        job_description: &str,
        evaluation_date: &str,
        mut options: AuditOptions<'_>,
    ) -> Result<AuditReportV1> {
        if self.closed {
            return Err(LocalAtsError::State("LocalATS is disposed".into()));
        }
        check_cancelled(options.cancellation.as_ref())?;
        if options.jd_only_bio_pass.is_none() {
            options.jd_only_bio_pass = self.jd_only_bio_pass;
        }
        audit_resume(
            &mut self.backend,
            resume,
            job_description,
            evaluation_date,
            self.policy,
            options,
        )
    }

    /// Extract job requirements once for reuse across a batch of resumes.
    pub fn extract_job_requirements(
        &mut self,
        job_description: &str,
        cancellation: Option<&CancellationToken>,
    ) -> Result<ExtractedJobRequirements> {
        if self.closed {
            return Err(LocalAtsError::State("LocalATS is disposed".into()));
        }
        extract_job_requirements(job_description, &mut self.backend, cancellation)
    }

    /// Explicitly release backend resources (also called automatically on `Drop`).
    pub fn dispose(&mut self) {
        if !self.closed {
            self.closed = true;
            self.backend.dispose();
        }
    }
}

impl<B: ReaderBackend> Drop for LocalAts<B> {
    fn drop(&mut self) {
        self.dispose();
    }
}
