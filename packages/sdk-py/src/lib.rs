//! PyO3 (`abi3-py310`) native bindings exposing the canonical `localats` deterministic core to Python.
//!
//! Standalone rule, structure, and tokenization helpers use Python Unicode code-point (`char`) offsets.
//! Wire-format audit reports returned by [`PyAuditSession`] and [`audit_preview_json`] carry UTF-16
//! `charStart`/`charEnd` offsets projected inside `localats::pipeline`, matching the LocalATS v2
//! cross-SDK wire contract.

use localats::error::LocalAtsError;
use localats::guardrails::copy_guard::{
    audit_copy, flagged_copy_has_independent_evidence, word_count, CopyFindingInput,
};
use localats::guardrails::credential_guard::credential_guard;
use localats::guardrails::scorer::{
    requirement_points, score_coverage, CoverageStatus, ScoreFindingInput,
};
use localats::guardrails::skill_guard::{
    analyze_skill, implied_skill_work_rescue, production_scope_rescue, skill_guard,
};
use localats::guardrails::tenure_guard::{alternative, minimum_years, tenure_guard, TenureContext};
use localats::inference::calibration::{calibrate, softmax};
use localats::inference::evidence::{
    line_segments, merge_predictions, project_evidence_details, project_spans, select_evidence,
    RankedEvidenceSpan, WindowPrediction,
};
use localats::inference::windowing::plan_windows;
use localats::normalize::{normalize_text, normalize_with_offsets, utf16_offsets};
use localats::pipeline::{
    audit_preview, plan_job_batches, AuditSession, AuditSessionConfig, AuditStep,
    CancellationToken, DocumentMetadata, ExtractJobSession, ExtractJobStep,
    ExtractedJobRequirements,
};
use localats::structure::date_parser::{evaluation_month, parse_date_ranges};
use localats::structure::jd_resolver::{
    decode_bio, drop_contained_requirements, heading_lines, membership_indexes,
    resolve_requirements, trim_job, DecodedRequirement,
};
use localats::structure::tech_skills::{
    expand_implied_skills, match_tech_skills, validate_implication_graph, TechSkillDef,
};
use localats::structure::timeline::parse_timeline;
use localats::tokenizer::{ByteLevelBpeTokenizer, Token};
use localats::types::{
    Calibration, Confidence, CopiedSpan, DurationInfo, EvidenceSpan, Label, ModelInfo, Necessity,
    PdfLayout, Policy, Probabilities, ReaderInput, ReaderOutput, RequirementSpec, SkillRef,
    SubSkillStatus, Timeline,
};
use pyo3::create_exception;
use pyo3::exceptions::{PyInterruptedError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use serde::{Deserialize, Serialize};

create_exception!(_localats_core, LimitExceededError, PyRuntimeError);

fn map_err(err: LocalAtsError) -> PyErr {
    match err {
        LocalAtsError::Cancelled => PyInterruptedError::new_err(err.to_string()),
        LocalAtsError::LimitExceeded(msg) => LimitExceededError::new_err(msg),
        LocalAtsError::InvalidInput(_)
        | LocalAtsError::InvalidTokenizer(_)
        | LocalAtsError::InvalidManifest(_)
        | LocalAtsError::IntegrityFailed(_)
        | LocalAtsError::Json(_) => PyValueError::new_err(err.to_string()),
        _ => PyRuntimeError::new_err(err.to_string()),
    }
}

fn json_err(err: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn unpack_f64_le(bytes: &[u8], expected_len: usize, label: &str) -> PyResult<Vec<f64>> {
    let expected_bytes = expected_len.checked_mul(8).ok_or_else(|| {
        PyValueError::new_err(format!("Overflow computing expected byte length for {label}"))
    })?;
    if bytes.len() != expected_bytes {
        return Err(PyValueError::new_err(format!(
            "Invalid {label} byte length: expected {expected_bytes} bytes, got {}",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(expected_len);
    for chunk in bytes.chunks_exact(8) {
        let v = f64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        if !v.is_finite() {
            return Err(PyValueError::new_err(format!(
                "Non-finite floating-point value in {label}"
            )));
        }
        out.push(v);
    }
    Ok(out)
}

fn pack_u32_le(values: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn pack_f32_le(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct WireToken {
    id: u32,
    #[serde(alias = "charStart")]
    start: usize,
    #[serde(alias = "charEnd")]
    end: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    text: Option<String>,
}

fn tokens_from_wire(wire: Vec<WireToken>) -> PyResult<Vec<Token>> {
    let mut out = Vec::with_capacity(wire.len());
    for t in wire {
        if t.start > t.end {
            return Err(PyValueError::new_err(
                "Token span start must not exceed end",
            ));
        }
        out.push(Token {
            id: t.id,
            start: t.start,
            end: t.end,
            synthetic_text: t.text,
        });
    }
    Ok(out)
}

fn tokens_to_wire(tokens: Vec<Token>) -> Vec<WireToken> {
    tokens
        .into_iter()
        .map(|t| WireToken {
            id: t.id,
            start: t.start,
            end: t.end,
            text: t.synthetic_text,
        })
        .collect()
}

#[pyfunction]
fn normalize_text_py(text: &str) -> String {
    normalize_text(text)
}

#[pyfunction]
fn normalize_with_offsets_py(text: &str) -> (String, Vec<(usize, usize)>) {
    normalize_with_offsets(text)
}

#[pyfunction]
fn utf16_offsets_py(text: &str) -> Vec<usize> {
    utf16_offsets(text)
}

#[pyfunction]
fn evaluation_month_py(date: &str) -> PyResult<i32> {
    evaluation_month(date).map_err(map_err)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WireDateInterval {
    quote: String,
    char_start: usize,
    char_end: usize,
    start_month: i32,
    end_month: i32,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WireParsedDateRanges {
    intervals: Vec<WireDateInterval>,
    rejected: usize,
}

#[pyfunction]
fn parse_date_ranges_json(py: Python<'_>, text: &str, date: &str) -> PyResult<String> {
    let text_owned = text.to_string();
    let date_owned = date.to_string();
    let parsed = py
        .detach(move || parse_date_ranges(&text_owned, &date_owned))
        .map_err(map_err)?;
    let intervals = parsed
        .intervals
        .into_iter()
        .map(|i| WireDateInterval {
            quote: i.quote,
            char_start: i.char_start,
            char_end: i.char_end,
            start_month: i.start_month,
            end_month: i.end_month,
        })
        .collect();
    serde_json::to_string(&WireParsedDateRanges {
        intervals,
        rejected: parsed.rejected,
    })
    .map_err(json_err)
}

#[pyfunction]
fn parse_timeline_json(
    py: Python<'_>,
    text: &str,
    date: &str,
    uncertain_layout: bool,
) -> PyResult<String> {
    let text_owned = text.to_string();
    let date_owned = date.to_string();
    let tl = py
        .detach(move || parse_timeline(&text_owned, &date_owned, uncertain_layout))
        .map_err(map_err)?;
    serde_json::to_string(&tl).map_err(json_err)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WireSkillMatch {
    id: String,
    canonical: String,
    matched_text: String,
    start: usize,
    end: usize,
    version: Option<String>,
}

#[pyfunction]
fn match_tech_skills_json(py: Python<'_>, text: &str) -> PyResult<String> {
    let text_owned = text.to_string();
    let hits: Vec<WireSkillMatch> = py
        .detach(move || match_tech_skills(&text_owned))
        .into_iter()
        .map(|h| WireSkillMatch {
            id: h.id,
            canonical: h.canonical,
            matched_text: h.matched_text,
            start: h.start,
            end: h.end,
            version: h.version,
        })
        .collect();
    serde_json::to_string(&hits).map_err(json_err)
}

#[pyfunction]
fn expand_implied_skills_py(ids: Vec<String>) -> Vec<String> {
    expand_implied_skills(ids)
}

#[derive(Serialize)]
struct WireGraphStats {
    skills: usize,
    edges: usize,
}

#[pyfunction]
fn validate_implication_graph_json(defs_json: &str) -> PyResult<String> {
    let defs: Vec<TechSkillDef> = serde_json::from_str(defs_json).map_err(json_err)?;
    let stats = validate_implication_graph(&defs).map_err(map_err)?;
    serde_json::to_string(&WireGraphStats {
        skills: stats.skills,
        edges: stats.edges,
    })
    .map_err(json_err)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct WireDecodedReq {
    quote: String,
    char_start: usize,
    char_end: usize,
    necessity: Necessity,
}

#[pyfunction]
fn decode_bio_json(
    py: Python<'_>,
    job: &str,
    tokens_json: &str,
    bio_bytes: &[u8],
    seq_len: usize,
) -> PyResult<String> {
    let wire_toks: Vec<WireToken> = serde_json::from_str(tokens_json).map_err(json_err)?;
    let tokens = tokens_from_wire(wire_toks)?;
    let bio_len = seq_len
        .checked_mul(5)
        .ok_or_else(|| PyValueError::new_err("Overflow computing BIO buffer length"))?;
    let bio_flat = unpack_f64_le(bio_bytes, bio_len, "bio")?;
    let job_owned = job.to_string();
    let decoded: Vec<WireDecodedReq> = py
        .detach(move || {
            let logits: Vec<[f64; 5]> = bio_flat
                .chunks_exact(5)
                .map(|c| [c[0], c[1], c[2], c[3], c[4]])
                .collect();
            decode_bio(&job_owned, &tokens, &logits)
        })
        .into_iter()
        .map(|d| WireDecodedReq {
            quote: d.quote,
            char_start: d.char_start,
            char_end: d.char_end,
            necessity: d.necessity,
        })
        .collect();
    serde_json::to_string(&decoded).map_err(json_err)
}

#[pyfunction]
fn resolve_requirements_json(py: Python<'_>, job: &str, decoded_json: &str) -> PyResult<String> {
    let wire_dec: Vec<WireDecodedReq> = serde_json::from_str(decoded_json).map_err(json_err)?;
    let decoded: Vec<DecodedRequirement> = wire_dec
        .into_iter()
        .map(|d| DecodedRequirement {
            quote: d.quote,
            char_start: d.char_start,
            char_end: d.char_end,
            necessity: d.necessity,
        })
        .collect();
    let job_owned = job.to_string();
    let resolved = py.detach(move || resolve_requirements(&job_owned, &decoded));
    serde_json::to_string(&resolved).map_err(json_err)
}

#[pyfunction]
fn drop_contained_requirements_json(reqs_json: &str) -> PyResult<String> {
    let reqs: Vec<RequirementSpec> = serde_json::from_str(reqs_json).map_err(json_err)?;
    serde_json::to_string(&drop_contained_requirements(reqs)).map_err(json_err)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WireHeading {
    char_start: usize,
    char_end: usize,
}

#[pyfunction]
fn heading_lines_json(job: &str) -> PyResult<String> {
    let out: Vec<WireHeading> = heading_lines(job)
        .into_iter()
        .map(|h| WireHeading {
            char_start: h.char_start,
            char_end: h.char_end,
        })
        .collect();
    serde_json::to_string(&out).map_err(json_err)
}

#[pyfunction]
fn trim_job_json(job: &str, tokens_json: &str, limit: usize) -> PyResult<String> {
    let wire_toks: Vec<WireToken> = serde_json::from_str(tokens_json).map_err(json_err)?;
    let tokens = tokens_from_wire(wire_toks)?;
    let trimmed = trim_job(job, &tokens, limit);
    serde_json::to_string(&tokens_to_wire(trimmed)).map_err(json_err)
}

#[pyfunction]
fn membership_indexes_json(req_json: &str, tokens_json: &str) -> PyResult<Vec<usize>> {
    let req: WireCopyReq = serde_json::from_str(req_json).map_err(json_err)?;
    if req.char_start > req.char_end {
        return Err(PyValueError::new_err(
            "Requirement span start must not exceed end",
        ));
    }
    let spec = RequirementSpec {
        req_id: req.req_id,
        quote: req.quote,
        char_start: req.char_start,
        char_end: req.char_end,
        necessity: req.necessity,
        sub_skills: req.sub_skills,
    };
    let wire_toks: Vec<WireToken> = serde_json::from_str(tokens_json).map_err(json_err)?;
    let tokens = tokens_from_wire(wire_toks)?;
    Ok(membership_indexes(&spec, &tokens))
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WireSkillAnalysis {
    sub_skills: Vec<SubSkillStatus>,
    denials: Vec<EvidenceSpan>,
    rules: Vec<String>,
    production_affirmative: bool,
    implied_work_rescue: Vec<EvidenceSpan>,
}

#[pyfunction]
fn analyze_skill_json(py: Python<'_>, requirement: &str, resume: &str) -> PyResult<String> {
    let req_owned = requirement.to_string();
    let res_owned = resume.to_string();
    let res = py.detach(move || analyze_skill(&req_owned, &res_owned));
    serde_json::to_string(&WireSkillAnalysis {
        sub_skills: res.sub_skills,
        denials: res.denials,
        rules: res.rules,
        production_affirmative: res.production_affirmative,
        implied_work_rescue: res.implied_work_rescue,
    })
    .map_err(json_err)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WireSkillGuard {
    sub_skills: Vec<SubSkillStatus>,
    denials: Vec<EvidenceSpan>,
    rules: Vec<String>,
}

#[pyfunction]
fn skill_guard_json(py: Python<'_>, requirement: &str, resume: &str) -> PyResult<String> {
    let req_owned = requirement.to_string();
    let res_owned = resume.to_string();
    let res = py.detach(move || skill_guard(&req_owned, &res_owned));
    serde_json::to_string(&WireSkillGuard {
        sub_skills: res.sub_skills,
        denials: res.denials,
        rules: res.rules,
    })
    .map_err(json_err)
}

#[pyfunction]
fn production_scope_rescue_py(py: Python<'_>, requirement: &str, resume: &str) -> bool {
    let req_owned = requirement.to_string();
    let res_owned = resume.to_string();
    py.detach(move || production_scope_rescue(&req_owned, &res_owned))
}

#[pyfunction]
fn implied_skill_work_rescue_json(
    py: Python<'_>,
    requirement: &str,
    resume: &str,
) -> PyResult<String> {
    let req_owned = requirement.to_string();
    let res_owned = resume.to_string();
    let spans = py.detach(move || implied_skill_work_rescue(&req_owned, &res_owned));
    serde_json::to_string(&spans).map_err(json_err)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WireCredentialGuard {
    label: Label,
    #[serde(skip_serializing_if = "Option::is_none")]
    rule: Option<String>,
}

#[pyfunction]
fn credential_guard_json(label_json: &str, requirement: &str, resume: &str) -> PyResult<String> {
    let label: Label = serde_json::from_str(label_json).map_err(json_err)?;
    let res = credential_guard(label, requirement, resume);
    serde_json::to_string(&WireCredentialGuard {
        label: res.label,
        rule: res.rule,
    })
    .map_err(json_err)
}

#[pyfunction]
fn minimum_years_py(requirement: &str) -> Option<f64> {
    minimum_years(requirement)
}

#[pyfunction]
fn alternative_py(requirement: &str) -> bool {
    alternative(requirement)
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct WireTenureContext {
    #[serde(default)]
    resume: Option<String>,
    #[serde(default)]
    required_skill_ids: Option<Vec<String>>,
    #[serde(default)]
    denied: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WireTenureResult {
    label: Label,
    #[serde(skip_serializing_if = "Option::is_none")]
    duration: Option<DurationInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rule: Option<String>,
}

#[pyfunction]
fn tenure_guard_json(
    py: Python<'_>,
    label_json: &str,
    requirement: &str,
    timeline_json: &str,
    context_json: &str,
) -> PyResult<String> {
    let label: Label = serde_json::from_str(label_json).map_err(json_err)?;
    let tl: Timeline = serde_json::from_str(timeline_json).map_err(json_err)?;
    let ctx: WireTenureContext = if context_json.trim().is_empty() {
        WireTenureContext::default()
    } else {
        serde_json::from_str(context_json).map_err(json_err)?
    };
    let req_owned = requirement.to_string();
    let res = py.detach(move || {
        tenure_guard(
            label,
            &req_owned,
            &tl,
            &TenureContext {
                resume: ctx.resume.as_deref(),
                required_skill_ids: ctx.required_skill_ids.as_deref(),
                denied: ctx.denied,
            },
        )
    });
    serde_json::to_string(&WireTenureResult {
        label: res.label,
        duration: res.duration,
        rule: res.rule,
    })
    .map_err(json_err)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct WireCopyReq {
    #[serde(default)]
    req_id: String,
    #[serde(default)]
    quote: String,
    char_start: usize,
    char_end: usize,
    #[serde(default = "default_required")]
    necessity: Necessity,
    #[serde(default)]
    sub_skills: Vec<SkillRef>,
}

fn default_required() -> Necessity {
    Necessity::Required
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct WireCopySpanRef {
    quote: String,
    char_start: usize,
    char_end: usize,
    #[serde(default)]
    attention_mass: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct WireCopyFinding {
    req_id: String,
    label: Label,
    evidence_spans: Vec<WireCopySpanRef>,
}

#[pyfunction]
fn audit_copy_json(
    py: Python<'_>,
    resume: &str,
    job: &str,
    reqs_json: &str,
    findings_json: &str,
) -> PyResult<String> {
    let wire_reqs: Vec<WireCopyReq> = serde_json::from_str(reqs_json).map_err(json_err)?;
    let reqs: Vec<RequirementSpec> = wire_reqs
        .into_iter()
        .map(|r| RequirementSpec {
            req_id: r.req_id,
            quote: r.quote,
            char_start: r.char_start,
            char_end: r.char_end,
            necessity: r.necessity,
            sub_skills: r.sub_skills,
        })
        .collect();
    let wire_findings: Vec<WireCopyFinding> =
        serde_json::from_str(findings_json).map_err(json_err)?;
    let resume_owned = resume.to_string();
    let job_owned = job.to_string();
    let copy = py.detach(move || {
        let backing: Vec<Vec<EvidenceSpan>> = wire_findings
            .iter()
            .map(|f| {
                f.evidence_spans
                    .iter()
                    .map(|s| EvidenceSpan {
                        quote: s.quote.clone(),
                        char_start: s.char_start,
                        char_end: s.char_end,
                        line_number: 1,
                        attention_mass: s.attention_mass,
                        source: localats::types::EvidenceSource::Neural,
                    })
                    .collect()
            })
            .collect();
        let inputs: Vec<CopyFindingInput<'_>> = wire_findings
            .iter()
            .zip(backing.iter())
            .map(|(f, s)| CopyFindingInput {
                req_id: &f.req_id,
                label: f.label,
                evidence_spans: s,
            })
            .collect();
        audit_copy(&resume_owned, &job_owned, &reqs, &inputs)
    });
    serde_json::to_string(&copy).map_err(json_err)
}

fn default_copy_kind() -> localats::types::CopyKind {
    localats::types::CopyKind::Verbatim
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct WireCopiedSpanIn {
    quote: String,
    char_start: usize,
    char_end: usize,
    #[serde(default = "default_copy_kind")]
    kind: localats::types::CopyKind,
}

#[pyfunction]
fn flagged_copy_has_independent_evidence_json(
    spans_json: &str,
    copied_json: &str,
) -> PyResult<bool> {
    let raw_spans: Vec<WireCopySpanRef> = serde_json::from_str(spans_json).map_err(json_err)?;
    let mut spans: Vec<EvidenceSpan> = Vec::with_capacity(raw_spans.len());
    for s in raw_spans {
        if s.char_start > s.char_end {
            return Err(PyValueError::new_err(
                "Evidence span start must not exceed end",
            ));
        }
        spans.push(EvidenceSpan {
            quote: s.quote,
            char_start: s.char_start,
            char_end: s.char_end,
            line_number: 1,
            attention_mass: s.attention_mass,
            source: localats::types::EvidenceSource::Neural,
        });
    }
    let copied_in: Vec<WireCopiedSpanIn> = serde_json::from_str(copied_json).map_err(json_err)?;
    let mut copied: Vec<CopiedSpan> = Vec::with_capacity(copied_in.len());
    for c in copied_in {
        if c.char_start > c.char_end {
            return Err(PyValueError::new_err(
                "Copied span start must not exceed end",
            ));
        }
        copied.push(CopiedSpan {
            quote: c.quote,
            char_start: c.char_start,
            char_end: c.char_end,
            kind: c.kind,
        });
    }
    Ok(flagged_copy_has_independent_evidence(&spans, &copied))
}

#[pyfunction]
fn word_count_py(text: &str) -> usize {
    word_count(text)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct WireScoreFinding {
    req_id: String,
    text: String,
    necessity: Necessity,
    label: Label,
    #[serde(default)]
    duration: Option<serde_json::Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct WireCoverageCtx {
    #[serde(default = "default_true")]
    coverage_complete: bool,
    #[serde(default)]
    omitted_mandatory_count: usize,
}

fn default_true() -> bool {
    true
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WireReqPoints {
    weight: u32,
    earned: f64,
    credit: f64,
    is_duration_threshold: bool,
}

#[pyfunction]
fn requirement_points_json(
    necessity_json: &str,
    label_json: &str,
    text: &str,
    has_duration: bool,
    policy_json: &str,
) -> PyResult<String> {
    let necessity: Necessity = serde_json::from_str(necessity_json).map_err(json_err)?;
    let label: Label = serde_json::from_str(label_json).map_err(json_err)?;
    let policy: Policy = serde_json::from_str(policy_json).map_err(json_err)?;
    let (earned, weight) = requirement_points(necessity, label, text, has_duration, policy);
    let is_duration_threshold = has_duration && !alternative(text);
    let credit = if weight > 0 {
        earned / f64::from(weight)
    } else {
        0.0
    };
    serde_json::to_string(&WireReqPoints {
        weight,
        earned,
        credit,
        is_duration_threshold,
    })
    .map_err(json_err)
}

#[pyfunction]
#[pyo3(signature = (findings_json, policy_json, coverage_json=None))]
fn score_coverage_json(
    findings_json: &str,
    policy_json: &str,
    coverage_json: Option<&str>,
) -> PyResult<String> {
    let rows: Vec<WireScoreFinding> = serde_json::from_str(findings_json).map_err(json_err)?;
    let policy: Policy = serde_json::from_str(policy_json).map_err(json_err)?;
    let cov = match coverage_json {
        Some(s) if !s.trim().is_empty() => {
            let c: WireCoverageCtx = serde_json::from_str(s).map_err(json_err)?;
            Some(CoverageStatus {
                coverage_complete: c.coverage_complete,
                omitted_mandatory_count: c.omitted_mandatory_count,
            })
        }
        _ => None,
    };
    let dummy_duration = DurationInfo {
        years: 0.0,
        required: 0.0,
        timeline_confidence: localats::types::TimelineConfidence::Ambiguous,
    };
    let inputs: Vec<ScoreFindingInput<'_>> = rows
        .iter()
        .map(|r| ScoreFindingInput {
            req_id: &r.req_id,
            text: &r.text,
            necessity: r.necessity,
            label: r.label,
            duration: r
                .duration
                .as_ref()
                .filter(|v| !v.is_null())
                .map(|_| &dummy_duration),
        })
        .collect();
    serde_json::to_string(&score_coverage(&inputs, policy, cov)).map_err(json_err)
}

#[pyfunction]
fn plan_windows_json(
    text: &str,
    tokens_json: &str,
    capacity: usize,
    overlap: usize,
) -> PyResult<String> {
    let wire_toks: Vec<WireToken> = serde_json::from_str(tokens_json).map_err(json_err)?;
    let tokens = tokens_from_wire(wire_toks)?;
    let windows = plan_windows(text, &tokens, capacity, overlap).map_err(map_err)?;
    serde_json::to_string(&windows).map_err(json_err)
}

#[derive(Serialize)]
struct WireJobBatch {
    tokens: Vec<WireToken>,
}

#[pyfunction]
fn plan_job_batches_json(job: &str, tokens_json: &str, limit: usize) -> PyResult<String> {
    let wire_toks: Vec<WireToken> = serde_json::from_str(tokens_json).map_err(json_err)?;
    let tokens = tokens_from_wire(wire_toks)?;
    let batches: Vec<WireJobBatch> = plan_job_batches(job, &tokens, limit)
        .into_iter()
        .map(|b| WireJobBatch {
            tokens: tokens_to_wire(b.tokens),
        })
        .collect();
    serde_json::to_string(&batches).map_err(json_err)
}

#[pyfunction]
fn softmax_py(values: Vec<f64>) -> PyResult<Vec<f64>> {
    softmax(&values).map_err(map_err)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WireCalibrated {
    label: Label,
    probabilities: Probabilities,
    entropy: f64,
    confidence: Confidence,
}

#[pyfunction]
fn calibrate_json(logits: Vec<f64>, calibration_json: &str) -> PyResult<String> {
    let cal: Calibration = serde_json::from_str(calibration_json).map_err(json_err)?;
    let out = calibrate(&logits, &cal).map_err(map_err)?;
    serde_json::to_string(&WireCalibrated {
        label: out.label,
        probabilities: out.probabilities,
        entropy: out.entropy,
        confidence: out.confidence,
    })
    .map_err(json_err)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WireRankedSpan {
    quote: String,
    char_start: usize,
    char_end: usize,
    line_number: usize,
    attention_mass: f64,
    source: localats::types::EvidenceSource,
    neural_rank: f64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WireEvidenceProjection {
    spans: Vec<WireRankedSpan>,
    null_probability: f64,
    resume_mass: f64,
    has_null_slot: bool,
}

#[pyfunction]
fn line_segments_py(text: &str, content_start: usize, content_end: usize) -> Vec<(usize, usize)> {
    let tindex = localats::text::TextIndex::new(text);
    line_segments(text, &tindex, content_start, content_end)
}

#[pyfunction]
fn project_spans_json(text: &str, tokens_json: &str, weights: Vec<f64>) -> PyResult<String> {
    let wire_toks: Vec<WireToken> = serde_json::from_str(tokens_json).map_err(json_err)?;
    let tokens = tokens_from_wire(wire_toks)?;
    let spans: Vec<WireRankedSpan> = project_spans(text, &tokens, &weights)
        .into_iter()
        .map(|s| WireRankedSpan {
            quote: s.span.quote,
            char_start: s.span.char_start,
            char_end: s.span.char_end,
            line_number: s.span.line_number,
            attention_mass: s.span.attention_mass,
            source: s.span.source,
            neural_rank: s.neural_rank,
        })
        .collect();
    serde_json::to_string(&spans).map_err(json_err)
}

#[pyfunction]
#[pyo3(signature = (resume, tokens_json, scores, null_logit=None, null_prob=None))]
fn project_evidence_details_json(
    resume: &str,
    tokens_json: &str,
    scores: Vec<f64>,
    null_logit: Option<f64>,
    null_prob: Option<f64>,
) -> PyResult<String> {
    let wire_toks: Vec<WireToken> = serde_json::from_str(tokens_json).map_err(json_err)?;
    let tokens = tokens_from_wire(wire_toks)?;
    let out = project_evidence_details(resume, &tokens, &scores, null_logit, null_prob)
        .map_err(map_err)?;
    let spans = out
        .spans
        .into_iter()
        .map(|s| WireRankedSpan {
            quote: s.span.quote,
            char_start: s.span.char_start,
            char_end: s.span.char_end,
            line_number: s.span.line_number,
            attention_mass: s.span.attention_mass,
            source: s.span.source,
            neural_rank: s.neural_rank,
        })
        .collect();
    serde_json::to_string(&WireEvidenceProjection {
        spans,
        null_probability: out.null_probability,
        resume_mass: out.resume_mass,
        has_null_slot: out.has_null_slot,
    })
    .map_err(json_err)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct WireRankedSpanIn {
    quote: String,
    char_start: usize,
    char_end: usize,
    line_number: usize,
    attention_mass: f64,
    source: localats::types::EvidenceSource,
    #[serde(default, alias = "score")]
    neural_rank: Option<f64>,
}

fn default_confidence() -> Confidence {
    Confidence::Low
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct WireWindowPredIn {
    label: Label,
    probabilities: Probabilities,
    #[serde(default)]
    entropy: f64,
    #[serde(default = "default_confidence")]
    confidence: Confidence,
    evidence: Vec<WireRankedSpanIn>,
    #[serde(default)]
    null_evidence_probability: Option<f64>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WireMergedPred {
    label: Label,
    probabilities: Probabilities,
    entropy: f64,
    confidence: Confidence,
    evidence_spans: Vec<EvidenceSpan>,
}

#[pyfunction]
fn select_evidence_json(spans_json: &str, skill_ids: Vec<String>) -> PyResult<String> {
    let raw: Vec<WireRankedSpanIn> = serde_json::from_str(spans_json).map_err(json_err)?;
    let spans: Vec<RankedEvidenceSpan> = raw
        .into_iter()
        .map(|s| {
            let nr = s.neural_rank.unwrap_or(s.attention_mass);
            RankedEvidenceSpan {
                span: EvidenceSpan {
                    quote: s.quote,
                    char_start: s.char_start,
                    char_end: s.char_end,
                    line_number: s.line_number,
                    attention_mass: s.attention_mass,
                    source: s.source,
                },
                neural_rank: nr,
            }
        })
        .collect();
    serde_json::to_string(&select_evidence(&spans, &skill_ids)).map_err(json_err)
}

#[pyfunction]
fn merge_predictions_json(preds_json: &str, skill_ids: Vec<String>) -> PyResult<String> {
    let raw: Vec<WireWindowPredIn> = serde_json::from_str(preds_json).map_err(json_err)?;
    let preds: Vec<WindowPrediction> = raw
        .into_iter()
        .map(|p| WindowPrediction {
            label: p.label,
            probabilities: p.probabilities,
            entropy: p.entropy,
            confidence: p.confidence,
            evidence: p
                .evidence
                .into_iter()
                .map(|s| {
                    let nr = s.neural_rank.unwrap_or(s.attention_mass);
                    RankedEvidenceSpan {
                        span: EvidenceSpan {
                            quote: s.quote,
                            char_start: s.char_start,
                            char_end: s.char_end,
                            line_number: s.line_number,
                            attention_mass: s.attention_mass,
                            source: s.source,
                        },
                        neural_rank: nr,
                    }
                })
                .collect(),
            null_evidence_probability: p.null_evidence_probability,
        })
        .collect();
    let merged = merge_predictions(&preds, &skill_ids).map_err(map_err)?;
    serde_json::to_string(&WireMergedPred {
        label: merged.label,
        probabilities: merged.probabilities,
        entropy: merged.entropy,
        confidence: merged.confidence,
        evidence_spans: merged.evidence_spans,
    })
    .map_err(json_err)
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct WireDocMetadata {
    #[serde(default)]
    pdf_layout: Option<PdfLayout>,
    #[serde(default)]
    hidden_text_detected: Option<bool>,
    #[serde(default)]
    warnings: Vec<String>,
}

#[pyfunction]
#[pyo3(signature = (resume, job, evaluation_date, metadata_json=None, uncertain_layout_override=None))]
fn audit_preview_json(
    py: Python<'_>,
    resume: &str,
    job: &str,
    evaluation_date: &str,
    metadata_json: Option<&str>,
    uncertain_layout_override: Option<bool>,
) -> PyResult<String> {
    let meta = match metadata_json {
        Some(s) if !s.trim().is_empty() => {
            let m: WireDocMetadata = serde_json::from_str(s).map_err(json_err)?;
            Some(DocumentMetadata {
                pdf_layout: m.pdf_layout,
                hidden_text_detected: m.hidden_text_detected,
                warnings: m.warnings,
            })
        }
        _ => None,
    };
    let r = resume.to_string();
    let j = job.to_string();
    let d = evaluation_date.to_string();
    let report = py
        .detach(move || audit_preview(&r, &j, &d, meta, uncertain_layout_override, None))
        .map_err(map_err)?;
    serde_json::to_string(&report).map_err(json_err)
}

/// Resident Rust ByteLevel BPE tokenizer handle held across audits.
#[pyclass(name = "Tokenizer")]
pub struct PyTokenizer {
    inner: ByteLevelBpeTokenizer,
}

#[pymethods]
impl PyTokenizer {
    #[new]
    fn from_json(py: Python<'_>, json_str: &str) -> PyResult<Self> {
        let owned = json_str.to_string();
        let inner = py
            .detach(move || ByteLevelBpeTokenizer::from_json_str(&owned))
            .map_err(map_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn cls_id(&self) -> u32 {
        self.inner.cls_id
    }

    #[getter]
    fn sep_id(&self) -> u32 {
        self.inner.sep_id
    }

    #[getter]
    fn unk_id(&self) -> u32 {
        self.inner.unk_id
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    #[getter]
    fn add_prefix_space(&self) -> bool {
        self.inner.add_prefix_space()
    }

    fn encode(&self, py: Python<'_>, text: &str) -> Vec<u32> {
        let owned = text.to_string();
        py.detach(|| self.inner.encode(&owned))
    }

    /// Return `(id, start, end)` tuples using Python Unicode code-point indices.
    fn tokenize(&self, py: Python<'_>, text: &str) -> Vec<(u32, usize, usize)> {
        let owned = text.to_string();
        py.detach(|| {
            self.inner
                .tokenize(&owned)
                .into_iter()
                .map(|t| (t.id, t.start, t.end))
                .collect()
        })
    }

    /// Return wire-format JSON with UTF-16 `charStart`/`charEnd` and UTF-8 `byteStart`/`byteEnd`.
    fn encode_with_offsets_json(&self, py: Python<'_>, text: &str) -> PyResult<String> {
        let owned = text.to_string();
        let encoded = py.detach(|| self.inner.encode_with_offsets(&owned));
        serde_json::to_string(&encoded).map_err(json_err)
    }
}

/// Immutable, integrity-bound prepared job requirements handle.
#[pyclass(name = "PreparedJob")]
pub struct PyPreparedJob {
    inner: ExtractedJobRequirements,
}

#[pymethods]
impl PyPreparedJob {
    #[getter]
    fn normalized_jd_sha256(&self) -> &str {
        self.inner.normalized_jd_sha256()
    }

    #[getter]
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }

    #[getter]
    fn model_sha256(&self) -> &str {
        self.inner.model_sha256()
    }

    #[getter]
    fn tokenizer_sha256(&self) -> &str {
        self.inner.tokenizer_sha256()
    }

    #[getter]
    fn extraction_max_tokens(&self) -> usize {
        self.inner.extraction_max_tokens()
    }

    fn requirements_json(&self) -> PyResult<String> {
        serde_json::to_string(self.inner.requirements()).map_err(json_err)
    }

    fn diagnostics_json(&self) -> PyResult<String> {
        #[derive(Serialize)]
        #[serde(rename_all = "camelCase")]
        struct WireDiag<'a> {
            jd_tokens: usize,
            resolved_requirements: usize,
            #[serde(skip_serializing_if = "Option::is_none")]
            jd_trimmed_from_tokens: Option<usize>,
            warnings: &'a [String],
        }
        let d = self.inner.diagnostics();
        serde_json::to_string(&WireDiag {
            jd_tokens: d.jd_tokens,
            resolved_requirements: d.resolved_requirements,
            jd_trimmed_from_tokens: d.jd_trimmed_from_tokens,
            warnings: &d.warnings,
        })
        .map_err(json_err)
    }
}

fn pack_reader_request_meta(
    request_id: u32,
    input: ReaderInput,
    out_ids: &mut Vec<u32>,
    out_membership: &mut Vec<f32>,
) -> PyResult<String> {
    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct WireReqStep {
        kind: &'static str,
        request_id: u32,
        resume_start: usize,
        seq_len: usize,
        membership_rows: usize,
    }
    let seq_len = input.input_ids.len();
    let membership_rows = input.membership.len();
    *out_ids = input.input_ids;
    out_membership.clear();
    out_membership.reserve(membership_rows * seq_len);
    for row in input.membership {
        out_membership.extend_from_slice(&row);
    }
    serde_json::to_string(&WireReqStep {
        kind: "reader_request",
        request_id,
        resume_start: input.resume_start,
        seq_len,
        membership_rows,
    })
    .map_err(json_err)
}

/// Cooperative, thread-safe cancellation token observable by Rust sessions even while detached.
#[pyclass(name = "CancellationToken")]
#[derive(Clone)]
pub struct PyCancellationToken {
    inner: CancellationToken,
}

#[pymethods]
impl PyCancellationToken {
    #[new]
    fn new() -> Self {
        Self {
            inner: CancellationToken::new(),
        }
    }

    fn cancel(&self) {
        self.inner.cancel();
    }

    fn is_cancelled(&self) -> bool {
        self.inner.is_cancelled()
    }

    fn __call__(&self) -> bool {
        self.inner.is_cancelled()
    }
}

#[allow(clippy::too_many_arguments)]
fn unpack_reader_output(
    bio_bytes: &[u8],
    seq_len: usize,
    support_bytes: &[u8],
    n_reqs: usize,
    evidence_bytes: &[u8],
    evidence_cols: usize,
    null_prob_bytes: Option<&[u8]>,
    null_prob_len: usize,
    null_logit_bytes: Option<&[u8]>,
    null_logit_len: usize,
) -> PyResult<ReaderOutput> {
    if n_reqs > localats::pipeline::MAX_REQUIREMENTS_PER_AUDIT + 1 {
        return Err(LimitExceededError::new_err(
            "Requirement count exceeds maximum audit limit",
        ));
    }
    let bio_len = seq_len
        .checked_mul(5)
        .ok_or_else(|| PyValueError::new_err("Overflow computing BIO length"))?;
    let support_len = n_reqs
        .checked_mul(4)
        .ok_or_else(|| PyValueError::new_err("Overflow computing support length"))?;
    let evidence_len = n_reqs
        .checked_mul(evidence_cols)
        .ok_or_else(|| PyValueError::new_err("Overflow computing evidence length"))?;
    let bio_flat = unpack_f64_le(bio_bytes, bio_len, "bio")?;
    let support_flat = unpack_f64_le(support_bytes, support_len, "support")?;
    let evidence_flat = unpack_f64_le(evidence_bytes, evidence_len, "evidence")?;
    let null_evidence_prob = match null_prob_bytes {
        Some(b) => Some(unpack_f64_le(b, null_prob_len, "null_prob")?),
        None => None,
    };
    let evidence_null_logits = match null_logit_bytes {
        Some(b) => Some(unpack_f64_le(b, null_logit_len, "null_logit")?),
        None => None,
    };
    let bio: Vec<[f64; 5]> = bio_flat
        .chunks_exact(5)
        .map(|c| [c[0], c[1], c[2], c[3], c[4]])
        .collect();
    let support: Vec<[f64; 4]> = support_flat
        .chunks_exact(4)
        .map(|c| [c[0], c[1], c[2], c[3]])
        .collect();
    let evidence: Vec<Vec<f64>> = if evidence_cols == 0 {
        vec![Vec::new(); n_reqs]
    } else {
        evidence_flat
            .chunks_exact(evidence_cols)
            .map(<[f64]>::to_vec)
            .collect()
    };
    Ok(ReaderOutput {
        bio,
        support,
        evidence,
        null_evidence_prob,
        evidence_null_logits,
    })
}

/// Resumable JD-only requirement extraction session for Python backends.
#[pyclass(name = "ExtractJobSession")]
pub struct PyExtractJobSession {
    inner: ExtractJobSession,
    pending_ids: Vec<u32>,
    pending_membership: Vec<f32>,
    completed: Option<ExtractedJobRequirements>,
}

#[pymethods]
impl PyExtractJobSession {
    #[new]
    #[pyo3(signature = (tokenizer, max_tokens, model_info_json, job_raw, cancellation=None))]
    fn start(
        py: Python<'_>,
        tokenizer: &PyTokenizer,
        max_tokens: usize,
        model_info_json: &str,
        job_raw: &str,
        cancellation: Option<&PyCancellationToken>,
    ) -> PyResult<Self> {
        let info: ModelInfo = serde_json::from_str(model_info_json).map_err(json_err)?;
        let tok_ref = &tokenizer.inner;
        let job_owned = job_raw.to_string();
        let cancel_tok = cancellation
            .map(|c| c.inner.clone())
            .unwrap_or_default();
        let inner = py
            .detach(|| {
                ExtractJobSession::start(tok_ref, max_tokens, info, &job_owned, Some(cancel_tok))
            })
            .map_err(map_err)?;
        Ok(Self {
            inner,
            pending_ids: Vec::new(),
            pending_membership: Vec::new(),
            completed: None,
        })
    }

    fn cancel(&self) {
        self.inner.cancel();
    }

    fn next_step_json(&mut self, py: Python<'_>) -> PyResult<String> {
        let step = py.detach(|| self.inner.next_step()).map_err(map_err)?;
        match step {
            ExtractJobStep::ReaderRequest { request_id, input } => pack_reader_request_meta(
                request_id,
                input,
                &mut self.pending_ids,
                &mut self.pending_membership,
            ),
            ExtractJobStep::Complete(extracted) => {
                self.completed = Some(extracted);
                Ok(r#"{"kind":"complete"}"#.to_string())
            }
        }
    }

    fn take_input_ids_bytes<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let ids = std::mem::take(&mut self.pending_ids);
        PyBytes::new(py, &pack_u32_le(&ids))
    }

    fn take_membership_f32_bytes<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let mem = std::mem::take(&mut self.pending_membership);
        PyBytes::new(py, &pack_f32_le(&mem))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (request_id, bio_bytes, seq_len, support_bytes, n_reqs, evidence_bytes, evidence_cols, null_prob_bytes=None, null_prob_len=0, null_logit_bytes=None, null_logit_len=0))]
    fn submit(
        &mut self,
        py: Python<'_>,
        request_id: u32,
        bio_bytes: &[u8],
        seq_len: usize,
        support_bytes: &[u8],
        n_reqs: usize,
        evidence_bytes: &[u8],
        evidence_cols: usize,
        null_prob_bytes: Option<&[u8]>,
        null_prob_len: usize,
        null_logit_bytes: Option<&[u8]>,
        null_logit_len: usize,
    ) -> PyResult<()> {
        let output = unpack_reader_output(
            bio_bytes,
            seq_len,
            support_bytes,
            n_reqs,
            evidence_bytes,
            evidence_cols,
            null_prob_bytes,
            null_prob_len,
            null_logit_bytes,
            null_logit_len,
        )?;
        py.detach(|| self.inner.submit(request_id, output))
            .map_err(map_err)
    }

    fn take_prepared_job(&mut self) -> PyResult<PyPreparedJob> {
        let inner = self
            .completed
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("Extraction session has not completed"))?;
        Ok(PyPreparedJob { inner })
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct WireAuditConfig {
    model_info: ModelInfo,
    max_tokens: usize,
    #[serde(default)]
    window_max_tokens: Option<usize>,
    #[serde(default)]
    window_overlap_tokens: Option<usize>,
    #[serde(default)]
    jd_only_bio: bool,
    #[serde(default)]
    independent_bio: bool,
    calibration: Calibration,
    #[serde(default)]
    policy: Policy,
    #[serde(default)]
    document_metadata: Option<WireDocMetadata>,
    #[serde(default)]
    uncertain_layout_override: Option<bool>,
}

/// Resumable full LocalATS v2 audit session for Python backends.
#[pyclass(name = "AuditSession")]
pub struct PyAuditSession {
    inner: AuditSession,
    pending_ids: Vec<u32>,
    pending_membership: Vec<f32>,
}

#[pymethods]
impl PyAuditSession {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (tokenizer, config_json, resume_raw, job_raw, evaluation_date, prepared_job=None, pre_extracted_json=None, cancellation=None))]
    fn start(
        py: Python<'_>,
        tokenizer: &PyTokenizer,
        config_json: &str,
        resume_raw: &str,
        job_raw: &str,
        evaluation_date: &str,
        prepared_job: Option<&PyPreparedJob>,
        pre_extracted_json: Option<&str>,
        cancellation: Option<&PyCancellationToken>,
    ) -> PyResult<Self> {
        let cfg: WireAuditConfig = serde_json::from_str(config_json).map_err(json_err)?;
        let pre_extracted: Option<Vec<RequirementSpec>> = match pre_extracted_json {
            Some(s) if !s.trim().is_empty() => {
                let raw: Vec<WireCopyReq> = serde_json::from_str(s).map_err(json_err)?;
                Some(
                    raw.into_iter()
                        .map(|r| RequirementSpec {
                            req_id: r.req_id,
                            quote: r.quote,
                            char_start: r.char_start,
                            char_end: r.char_end,
                            necessity: r.necessity,
                            sub_skills: r.sub_skills,
                        })
                        .collect(),
                )
            }
            _ => None,
        };
        let cancel_tok = cancellation
            .map(|c| c.inner.clone())
            .unwrap_or_default();
        let session_cfg = AuditSessionConfig {
            model_info: cfg.model_info,
            max_tokens: cfg.max_tokens,
            window_max_tokens: cfg.window_max_tokens,
            window_overlap_tokens: cfg.window_overlap_tokens,
            jd_only_bio: cfg.jd_only_bio,
            independent_bio: cfg.independent_bio,
            calibration: cfg.calibration,
            policy: cfg.policy,
            document_metadata: cfg.document_metadata.map(|m| DocumentMetadata {
                pdf_layout: m.pdf_layout,
                hidden_text_detected: m.hidden_text_detected,
                warnings: m.warnings,
            }),
            uncertain_layout_override: cfg.uncertain_layout_override,
            cancellation: Some(cancel_tok),
        };
        let tok_ref = &tokenizer.inner;
        let prep_ref = prepared_job.map(|p| &p.inner);
        let resume_owned = resume_raw.to_string();
        let job_owned = job_raw.to_string();
        let date_owned = evaluation_date.to_string();
        let inner = py
            .detach(|| {
                AuditSession::start(
                    tok_ref,
                    session_cfg,
                    &resume_owned,
                    &job_owned,
                    &date_owned,
                    prep_ref,
                    pre_extracted.as_deref(),
                )
            })
            .map_err(map_err)?;
        Ok(Self {
            inner,
            pending_ids: Vec::new(),
            pending_membership: Vec::new(),
        })
    }

    fn cancel(&self) {
        self.inner.cancel();
    }

    fn next_step_json(&mut self, py: Python<'_>) -> PyResult<String> {
        let step = py.detach(|| self.inner.next_step()).map_err(map_err)?;
        match step {
            AuditStep::ReaderRequest { request_id, input } => pack_reader_request_meta(
                request_id,
                input,
                &mut self.pending_ids,
                &mut self.pending_membership,
            ),
            AuditStep::Complete(report) => {
                #[derive(Serialize)]
                struct WireComplete {
                    kind: &'static str,
                    report: localats::types::AuditReportV1,
                }
                serde_json::to_string(&WireComplete {
                    kind: "complete",
                    report: *report,
                })
                .map_err(json_err)
            }
        }
    }

    fn take_input_ids_bytes<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let ids = std::mem::take(&mut self.pending_ids);
        PyBytes::new(py, &pack_u32_le(&ids))
    }

    fn take_membership_f32_bytes<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let mem = std::mem::take(&mut self.pending_membership);
        PyBytes::new(py, &pack_f32_le(&mem))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (request_id, bio_bytes, seq_len, support_bytes, n_reqs, evidence_bytes, evidence_cols, null_prob_bytes=None, null_prob_len=0, null_logit_bytes=None, null_logit_len=0))]
    fn submit(
        &mut self,
        py: Python<'_>,
        request_id: u32,
        bio_bytes: &[u8],
        seq_len: usize,
        support_bytes: &[u8],
        n_reqs: usize,
        evidence_bytes: &[u8],
        evidence_cols: usize,
        null_prob_bytes: Option<&[u8]>,
        null_prob_len: usize,
        null_logit_bytes: Option<&[u8]>,
        null_logit_len: usize,
    ) -> PyResult<()> {
        let output = unpack_reader_output(
            bio_bytes,
            seq_len,
            support_bytes,
            n_reqs,
            evidence_bytes,
            evidence_cols,
            null_prob_bytes,
            null_prob_len,
            null_logit_bytes,
            null_logit_len,
        )?;
        py.detach(|| self.inner.submit(request_id, output))
            .map_err(map_err)
    }
}

#[pymodule]
fn _localats_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(normalize_text_py, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_with_offsets_py, m)?)?;
    m.add_function(wrap_pyfunction!(utf16_offsets_py, m)?)?;
    m.add_function(wrap_pyfunction!(evaluation_month_py, m)?)?;
    m.add_function(wrap_pyfunction!(parse_date_ranges_json, m)?)?;
    m.add_function(wrap_pyfunction!(parse_timeline_json, m)?)?;
    m.add_function(wrap_pyfunction!(match_tech_skills_json, m)?)?;
    m.add_function(wrap_pyfunction!(expand_implied_skills_py, m)?)?;
    m.add_function(wrap_pyfunction!(validate_implication_graph_json, m)?)?;
    m.add_function(wrap_pyfunction!(decode_bio_json, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_requirements_json, m)?)?;
    m.add_function(wrap_pyfunction!(drop_contained_requirements_json, m)?)?;
    m.add_function(wrap_pyfunction!(heading_lines_json, m)?)?;
    m.add_function(wrap_pyfunction!(trim_job_json, m)?)?;
    m.add_function(wrap_pyfunction!(membership_indexes_json, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_skill_json, m)?)?;
    m.add_function(wrap_pyfunction!(skill_guard_json, m)?)?;
    m.add_function(wrap_pyfunction!(production_scope_rescue_py, m)?)?;
    m.add_function(wrap_pyfunction!(implied_skill_work_rescue_json, m)?)?;
    m.add_function(wrap_pyfunction!(credential_guard_json, m)?)?;
    m.add_function(wrap_pyfunction!(minimum_years_py, m)?)?;
    m.add_function(wrap_pyfunction!(alternative_py, m)?)?;
    m.add_function(wrap_pyfunction!(tenure_guard_json, m)?)?;
    m.add_function(wrap_pyfunction!(audit_copy_json, m)?)?;
    m.add_function(wrap_pyfunction!(
        flagged_copy_has_independent_evidence_json,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(word_count_py, m)?)?;
    m.add_function(wrap_pyfunction!(requirement_points_json, m)?)?;
    m.add_function(wrap_pyfunction!(score_coverage_json, m)?)?;
    m.add_function(wrap_pyfunction!(plan_windows_json, m)?)?;
    m.add_function(wrap_pyfunction!(plan_job_batches_json, m)?)?;
    m.add_function(wrap_pyfunction!(softmax_py, m)?)?;
    m.add_function(wrap_pyfunction!(calibrate_json, m)?)?;
    m.add_function(wrap_pyfunction!(line_segments_py, m)?)?;
    m.add_function(wrap_pyfunction!(project_spans_json, m)?)?;
    m.add_function(wrap_pyfunction!(project_evidence_details_json, m)?)?;
    m.add_function(wrap_pyfunction!(select_evidence_json, m)?)?;
    m.add_function(wrap_pyfunction!(merge_predictions_json, m)?)?;
    m.add_function(wrap_pyfunction!(audit_preview_json, m)?)?;
    m.add("LimitExceededError", m.py().get_type::<LimitExceededError>())?;
    m.add_class::<PyCancellationToken>()?;
    m.add_class::<PyTokenizer>()?;
    m.add_class::<PyPreparedJob>()?;
    m.add_class::<PyExtractJobSession>()?;
    m.add_class::<PyAuditSession>()?;
    Ok(())
}
