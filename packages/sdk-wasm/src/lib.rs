//! WebAssembly bindings exposing the canonical `localats` deterministic engine to `@cognical/localats`.
//!
//! All external string offsets crossing the WASM boundary use UTF-16 code units via [`OffsetMap`].
//! Large neural input/output tensors (`input_ids`, `membership`, `bio`, `support`, `evidence`)
//! transfer directly as typed arrays rather than JSON.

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
    merge_predictions, project_evidence_details, select_evidence, RankedEvidenceSpan,
    WindowPrediction,
};
use localats::inference::windowing::plan_windows;
use localats::normalize::{normalize_text, normalize_with_utf16_offsets, OffsetMap};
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
    Calibration, Confidence, CopiedSpan, CopyAudit, DurationInfo, EvidenceSpan, ExcludedInterval,
    Label, ModelInfo, Necessity, PdfLayout, Policy, Probabilities, ReaderInput, ReaderOutput,
    RequirementSpec, SubSkillStatus, Timeline, TimelineInterval,
};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

fn js_err(msg: impl std::fmt::Display) -> JsValue {
    JsError::new(&msg.to_string()).into()
}

fn core_err(err: LocalAtsError) -> JsValue {
    match err {
        LocalAtsError::LimitExceeded(msg) => {
            JsError::new(&format!("[LOCALATS_LIMIT_EXCEEDED] {msg}")).into()
        }
        other => JsError::new(&other.to_string()).into(),
    }
}

fn map_evidence_to_utf16(spans: Vec<EvidenceSpan>, map: &OffsetMap) -> Vec<EvidenceSpan> {
    spans
        .into_iter()
        .map(|mut s| {
            s.char_start = map.to_utf16(s.char_start);
            s.char_end = map.to_utf16(s.char_end);
            s
        })
        .collect()
}

fn map_timeline_to_utf16(mut tl: Timeline, map: &OffsetMap) -> Timeline {
    tl.intervals = tl
        .intervals
        .into_iter()
        .map(|mut i: TimelineInterval| {
            i.char_start = map.to_utf16(i.char_start);
            i.char_end = map.to_utf16(i.char_end);
            i
        })
        .collect();
    tl.excluded_intervals = tl
        .excluded_intervals
        .into_iter()
        .map(|mut e: ExcludedInterval| {
            e.char_start = map.to_utf16(e.char_start);
            e.char_end = map.to_utf16(e.char_end);
            e
        })
        .collect();
    tl
}

fn map_timeline_from_utf16(mut tl: Timeline, map: &OffsetMap) -> Result<Timeline, JsValue> {
    tl.intervals = tl
        .intervals
        .into_iter()
        .map(|mut i| {
            i.char_start = map.to_char_checked(i.char_start).map_err(js_err)?;
            i.char_end = map.to_char_checked(i.char_end).map_err(js_err)?;
            Ok::<_, JsValue>(i)
        })
        .collect::<Result<Vec<_>, _>>()?;
    tl.excluded_intervals = tl
        .excluded_intervals
        .into_iter()
        .map(|mut e| {
            e.char_start = map.to_char_checked(e.char_start).map_err(js_err)?;
            e.char_end = map.to_char_checked(e.char_end).map_err(js_err)?;
            Ok::<_, JsValue>(e)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(tl)
}

fn map_req_to_utf16(mut r: RequirementSpec, map: &OffsetMap) -> RequirementSpec {
    r.char_start = map.to_utf16(r.char_start);
    r.char_end = map.to_utf16(r.char_end);
    r
}

fn map_req_from_utf16(mut r: RequirementSpec, map: &OffsetMap) -> Result<RequirementSpec, JsValue> {
    r.char_start = map.to_char_checked(r.char_start).map_err(js_err)?;
    r.char_end = map.to_char_checked(r.char_end).map_err(js_err)?;
    Ok(r)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct WireToken {
    id: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    text: Option<String>,
    #[serde(alias = "start")]
    char_start: usize,
    #[serde(alias = "end")]
    char_end: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    byte_start: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    byte_end: Option<usize>,
}

fn tokens_from_wire(wire: Vec<WireToken>, map: &OffsetMap) -> Result<Vec<Token>, JsValue> {
    wire.into_iter()
        .map(|t| {
            let s = map.to_char_checked(t.char_start).map_err(core_err)?;
            let e = map.to_char_checked(t.char_end).map_err(core_err)?;
            if s > e {
                return Err(js_err("Token span start must not exceed end"));
            }
            Ok(Token::new(t.id, s, e))
        })
        .collect()
}

fn tokens_to_wire(tokens: Vec<Token>, text: &str, map: &OffsetMap) -> Vec<WireToken> {
    let chars: Vec<char> = text.chars().collect();
    let mut utf8_at = Vec::with_capacity(chars.len() + 1);
    let mut b = 0usize;
    utf8_at.push(0);
    for ch in &chars {
        b += ch.len_utf8();
        utf8_at.push(b);
    }
    tokens
        .into_iter()
        .map(|t| {
            let cs = t.start.min(chars.len());
            let ce = t.end.min(chars.len()).max(cs);
            let tok_text = t
                .synthetic_text
                .unwrap_or_else(|| text[utf8_at[cs]..utf8_at[ce]].to_string());
            WireToken {
                id: t.id,
                text: Some(tok_text),
                char_start: map.to_utf16(cs),
                char_end: map.to_utf16(ce),
                byte_start: Some(utf8_at[cs]),
                byte_end: Some(utf8_at[ce]),
            }
        })
        .collect()
}

#[wasm_bindgen]
pub fn normalize_text_wasm(text: &str) -> String {
    normalize_text(text)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WireNormalizedOffsets {
    text: String,
    offsets: Vec<[usize; 2]>,
}

#[wasm_bindgen]
pub fn normalize_with_offsets_json(text: &str) -> Result<String, JsValue> {
    let (norm, pairs) = normalize_with_utf16_offsets(text);
    let offsets = pairs.into_iter().map(|(s, e)| [s, e]).collect();
    serde_json::to_string(&WireNormalizedOffsets {
        text: norm,
        offsets,
    })
    .map_err(js_err)
}

#[wasm_bindgen]
pub fn evaluation_month_wasm(date: &str) -> Result<i32, JsValue> {
    evaluation_month(date).map_err(js_err)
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

#[wasm_bindgen]
pub fn parse_date_ranges_json(text: &str, date: &str) -> Result<String, JsValue> {
    let parsed = parse_date_ranges(text, date).map_err(js_err)?;
    let map = OffsetMap::new(text);
    let intervals = parsed
        .intervals
        .into_iter()
        .map(|i| WireDateInterval {
            quote: i.quote,
            char_start: map.to_utf16(i.char_start),
            char_end: map.to_utf16(i.char_end),
            start_month: i.start_month,
            end_month: i.end_month,
        })
        .collect();
    serde_json::to_string(&WireParsedDateRanges {
        intervals,
        rejected: parsed.rejected,
    })
    .map_err(js_err)
}

#[wasm_bindgen]
pub fn parse_timeline_json(
    text: &str,
    date: &str,
    uncertain_layout: bool,
) -> Result<String, JsValue> {
    let tl = parse_timeline(text, date, uncertain_layout).map_err(js_err)?;
    let map = OffsetMap::new(text);
    serde_json::to_string(&map_timeline_to_utf16(tl, &map)).map_err(js_err)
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

#[wasm_bindgen]
pub fn match_tech_skills_json(text: &str) -> Result<String, JsValue> {
    let map = OffsetMap::new(text);
    let hits: Vec<WireSkillMatch> = match_tech_skills(text)
        .into_iter()
        .map(|h| WireSkillMatch {
            id: h.id,
            canonical: h.canonical,
            matched_text: h.matched_text,
            start: map.to_utf16(h.start),
            end: map.to_utf16(h.end),
            version: h.version,
        })
        .collect();
    serde_json::to_string(&hits).map_err(js_err)
}

#[wasm_bindgen]
pub fn expand_implied_skills_json(ids_json: &str) -> Result<String, JsValue> {
    let ids: Vec<String> = serde_json::from_str(ids_json).map_err(js_err)?;
    serde_json::to_string(&expand_implied_skills(ids)).map_err(js_err)
}

#[derive(Serialize)]
struct WireGraphStats {
    skills: usize,
    edges: usize,
}

#[wasm_bindgen]
pub fn validate_implication_graph_json(defs_json: &str) -> Result<String, JsValue> {
    let defs: Vec<TechSkillDef> = serde_json::from_str(defs_json).map_err(js_err)?;
    let stats = validate_implication_graph(&defs).map_err(js_err)?;
    serde_json::to_string(&WireGraphStats {
        skills: stats.skills,
        edges: stats.edges,
    })
    .map_err(js_err)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct WireDecodedReq {
    quote: String,
    char_start: usize,
    char_end: usize,
    necessity: Necessity,
}

#[wasm_bindgen]
pub fn decode_bio_json(
    job: &str,
    tokens_json: &str,
    bio_flat: &[f64],
    seq_len: usize,
) -> Result<String, JsValue> {
    if seq_len.checked_mul(5) != Some(bio_flat.len()) {
        return Err(js_err("BIO logits flat buffer length must equal seq_len * 5"));
    }
    if !bio_flat.iter().all(|v| v.is_finite()) {
        return Err(js_err("BIO logits must be finite"));
    }
    let map = OffsetMap::new(job);
    let wire_toks: Vec<WireToken> = serde_json::from_str(tokens_json).map_err(js_err)?;
    let tokens = tokens_from_wire(wire_toks, &map)?;
    let mut logits = Vec::with_capacity(seq_len);
    for chunk in bio_flat.chunks_exact(5) {
        logits.push([chunk[0], chunk[1], chunk[2], chunk[3], chunk[4]]);
    }
    let decoded: Vec<WireDecodedReq> = decode_bio(job, &tokens, &logits)
        .into_iter()
        .map(|d| WireDecodedReq {
            quote: d.quote,
            char_start: map.to_utf16(d.char_start),
            char_end: map.to_utf16(d.char_end),
            necessity: d.necessity,
        })
        .collect();
    serde_json::to_string(&decoded).map_err(js_err)
}

#[wasm_bindgen]
pub fn resolve_requirements_json(job: &str, decoded_json: &str) -> Result<String, JsValue> {
    let map = OffsetMap::new(job);
    let wire_dec: Vec<WireDecodedReq> = serde_json::from_str(decoded_json).map_err(js_err)?;
    let decoded: Vec<DecodedRequirement> = wire_dec
        .into_iter()
        .map(|d| {
            Ok::<_, JsValue>(DecodedRequirement {
                quote: d.quote,
                char_start: map.to_char_checked(d.char_start).map_err(js_err)?,
                char_end: map.to_char_checked(d.char_end).map_err(js_err)?,
                necessity: d.necessity,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let resolved: Vec<RequirementSpec> = resolve_requirements(job, &decoded)
        .into_iter()
        .map(|r| map_req_to_utf16(r, &map))
        .collect();
    serde_json::to_string(&resolved).map_err(js_err)
}

#[wasm_bindgen]
pub fn drop_contained_requirements_json(reqs_json: &str) -> Result<String, JsValue> {
    let reqs: Vec<RequirementSpec> = serde_json::from_str(reqs_json).map_err(js_err)?;
    serde_json::to_string(&drop_contained_requirements(reqs)).map_err(js_err)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WireHeading {
    char_start: usize,
    char_end: usize,
}

#[wasm_bindgen]
pub fn heading_lines_json(job: &str) -> Result<String, JsValue> {
    let map = OffsetMap::new(job);
    let out: Vec<WireHeading> = heading_lines(job)
        .into_iter()
        .map(|h| WireHeading {
            char_start: map.to_utf16(h.char_start),
            char_end: map.to_utf16(h.char_end),
        })
        .collect();
    serde_json::to_string(&out).map_err(js_err)
}

#[wasm_bindgen]
pub fn trim_job_json(job: &str, tokens_json: &str, limit: usize) -> Result<String, JsValue> {
    let map = OffsetMap::new(job);
    let wire_toks: Vec<WireToken> = serde_json::from_str(tokens_json).map_err(js_err)?;
    let tokens = tokens_from_wire(wire_toks, &map)?;
    let trimmed = trim_job(job, &tokens, limit);
    serde_json::to_string(&tokens_to_wire(trimmed, job, &map)).map_err(js_err)
}

#[wasm_bindgen]
pub fn membership_indexes_json(
    req_json: &str,
    tokens_json: &str,
    job: Option<String>,
) -> Result<String, JsValue> {
    let req: RequirementSpec = serde_json::from_str(req_json).map_err(js_err)?;
    let wire_toks: Vec<WireToken> = serde_json::from_str(tokens_json).map_err(js_err)?;
    if let Some(ref j) = job {
        let map = OffsetMap::new(j);
        let r = map_req_from_utf16(req, &map)?;
        let toks = tokens_from_wire(wire_toks, &map)?;
        serde_json::to_string(&membership_indexes(&r, &toks)).map_err(js_err)
    } else {
        // Pure span containment comparison works identically in UTF-16 coordinates directly.
        if req.char_start > req.char_end {
            return Err(js_err("Requirement span start must not exceed end"));
        }
        let mut toks = Vec::with_capacity(wire_toks.len());
        for t in wire_toks {
            if t.char_start > t.char_end {
                return Err(js_err("Token span start must not exceed end"));
            }
            toks.push(Token::new(t.id, t.char_start, t.char_end));
        }
        serde_json::to_string(&membership_indexes(&req, &toks)).map_err(js_err)
    }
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

#[wasm_bindgen]
pub fn analyze_skill_json(requirement: &str, resume: &str) -> Result<String, JsValue> {
    let map = OffsetMap::new(resume);
    let res = analyze_skill(requirement, resume);
    serde_json::to_string(&WireSkillAnalysis {
        sub_skills: res.sub_skills,
        denials: map_evidence_to_utf16(res.denials, &map),
        rules: res.rules,
        production_affirmative: res.production_affirmative,
        implied_work_rescue: map_evidence_to_utf16(res.implied_work_rescue, &map),
    })
    .map_err(js_err)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WireSkillGuard {
    sub_skills: Vec<SubSkillStatus>,
    denials: Vec<EvidenceSpan>,
    rules: Vec<String>,
}

#[wasm_bindgen]
pub fn skill_guard_json(requirement: &str, resume: &str) -> Result<String, JsValue> {
    let map = OffsetMap::new(resume);
    let res = skill_guard(requirement, resume);
    serde_json::to_string(&WireSkillGuard {
        sub_skills: res.sub_skills,
        denials: map_evidence_to_utf16(res.denials, &map),
        rules: res.rules,
    })
    .map_err(js_err)
}

#[wasm_bindgen]
pub fn production_scope_rescue_wasm(requirement: &str, resume: &str) -> bool {
    production_scope_rescue(requirement, resume)
}

#[wasm_bindgen]
pub fn implied_skill_work_rescue_json(requirement: &str, resume: &str) -> Result<String, JsValue> {
    let map = OffsetMap::new(resume);
    let spans = implied_skill_work_rescue(requirement, resume);
    serde_json::to_string(&map_evidence_to_utf16(spans, &map)).map_err(js_err)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WireCredentialGuard {
    label: Label,
    #[serde(skip_serializing_if = "Option::is_none")]
    rule: Option<String>,
}

#[wasm_bindgen]
pub fn credential_guard_json(
    label_json: &str,
    requirement: &str,
    resume: &str,
) -> Result<String, JsValue> {
    let label: Label = serde_json::from_str(label_json).map_err(js_err)?;
    let res = credential_guard(label, requirement, resume);
    serde_json::to_string(&WireCredentialGuard {
        label: res.label,
        rule: res.rule,
    })
    .map_err(js_err)
}

#[wasm_bindgen]
pub fn minimum_years_wasm(requirement: &str) -> Option<f64> {
    minimum_years(requirement)
}

#[wasm_bindgen]
pub fn alternative_wasm(requirement: &str) -> bool {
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

#[wasm_bindgen]
pub fn tenure_guard_json(
    label_json: &str,
    requirement: &str,
    timeline_json: &str,
    context_json: &str,
) -> Result<String, JsValue> {
    let label: Label = serde_json::from_str(label_json).map_err(js_err)?;
    let mut tl: Timeline = serde_json::from_str(timeline_json).map_err(js_err)?;
    let ctx: WireTenureContext = if context_json.trim().is_empty() {
        WireTenureContext::default()
    } else {
        serde_json::from_str(context_json).map_err(js_err)?
    };
    if let Some(ref res_text) = ctx.resume {
        let map = OffsetMap::new(res_text);
        tl = map_timeline_from_utf16(tl, &map)?;
    }
    let res = tenure_guard(
        label,
        requirement,
        &tl,
        &TenureContext {
            resume: ctx.resume.as_deref(),
            required_skill_ids: ctx.required_skill_ids.as_deref(),
            denied: ctx.denied,
        },
    );
    serde_json::to_string(&WireTenureResult {
        label: res.label,
        duration: res.duration,
        rule: res.rule,
    })
    .map_err(js_err)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct WireCopyReq {
    req_id: String,
    quote: String,
    char_start: usize,
    char_end: usize,
    necessity: Necessity,
    #[serde(default)]
    sub_skills: Vec<localats::types::SkillRef>,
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

#[wasm_bindgen]
pub fn audit_copy_json(
    resume: &str,
    job: &str,
    reqs_json: &str,
    findings_json: &str,
) -> Result<String, JsValue> {
    let rmap = OffsetMap::new(resume);
    let jmap = OffsetMap::new(job);
    let wire_reqs: Vec<WireCopyReq> = serde_json::from_str(reqs_json).map_err(js_err)?;
    let reqs: Vec<RequirementSpec> = wire_reqs
        .into_iter()
        .map(|r| {
            map_req_from_utf16(
                RequirementSpec {
                    req_id: r.req_id,
                    quote: r.quote,
                    char_start: r.char_start,
                    char_end: r.char_end,
                    necessity: r.necessity,
                    sub_skills: r.sub_skills,
                },
                &jmap,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let wire_findings: Vec<WireCopyFinding> = serde_json::from_str(findings_json).map_err(js_err)?;
    let mut backing: Vec<Vec<EvidenceSpan>> = Vec::with_capacity(wire_findings.len());
    for f in &wire_findings {
        let mut spans = Vec::with_capacity(f.evidence_spans.len());
        for s in &f.evidence_spans {
            spans.push(EvidenceSpan {
                quote: s.quote.clone(),
                char_start: rmap.to_char_checked(s.char_start).map_err(js_err)?,
                char_end: rmap.to_char_checked(s.char_end).map_err(js_err)?,
                line_number: 1,
                attention_mass: s.attention_mass,
                source: localats::types::EvidenceSource::Neural,
            });
        }
        backing.push(spans);
    }
    let inputs: Vec<CopyFindingInput<'_>> = wire_findings
        .iter()
        .zip(backing.iter())
        .map(|(f, s)| CopyFindingInput {
            req_id: &f.req_id,
            label: f.label,
            evidence_spans: s,
        })
        .collect();
    let mut copy: CopyAudit = audit_copy(resume, job, &reqs, &inputs);
    copy.copied_spans = copy
        .copied_spans
        .into_iter()
        .map(|mut s| {
            s.char_start = rmap.to_utf16(s.char_start);
            s.char_end = rmap.to_utf16(s.char_end);
            s
        })
        .collect();
    serde_json::to_string(&copy).map_err(js_err)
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

#[wasm_bindgen]
pub fn flagged_copy_has_independent_evidence_json(
    spans_json: &str,
    copied_json: &str,
) -> Result<bool, JsValue> {
    let raw_spans: Vec<WireCopySpanRef> = serde_json::from_str(spans_json).map_err(js_err)?;
    let copied_in: Vec<WireCopiedSpanIn> = serde_json::from_str(copied_json).map_err(js_err)?;
    let mut copied: Vec<CopiedSpan> = Vec::with_capacity(copied_in.len());
    for c in copied_in {
        if c.char_start > c.char_end {
            return Err(js_err("Copied span start must not exceed end"));
        }
        copied.push(CopiedSpan {
            quote: c.quote,
            char_start: c.char_start,
            char_end: c.char_end,
            kind: c.kind,
        });
    }
    for s in raw_spans {
        if s.char_start > s.char_end {
            return Err(js_err("Evidence span start must not exceed end"));
        }
        let qmap = OffsetMap::new(&s.quote);
        let q_chars = s.quote.chars().count();
        let q_utf16 = qmap.to_utf16(q_chars);
        let span_scalar = EvidenceSpan {
            quote: s.quote.clone(),
            char_start: 0,
            char_end: q_chars,
            line_number: 1,
            attention_mass: s.attention_mass,
            source: localats::types::EvidenceSource::Neural,
        };
        let mut rel_copied: Vec<CopiedSpan> = Vec::new();
        for c in &copied {
            if c.char_start >= c.char_end {
                continue;
            }
            let ov_s = c.char_start.max(s.char_start);
            let ov_e = c.char_end.min(s.char_end);
            if ov_s >= ov_e {
                continue;
            }
            let rel_u16_s = (ov_s - s.char_start).min(q_utf16);
            let rel_u16_e = (ov_e - s.char_start).min(q_utf16);
            let scalar_s = match qmap.to_char_checked(rel_u16_s) {
                Ok(v) => v,
                Err(_) => qmap
                    .to_char_checked(rel_u16_s.saturating_sub(1))
                    .unwrap_or(0),
            };
            let scalar_e = match qmap.to_char_checked(rel_u16_e) {
                Ok(v) => v,
                Err(_) => qmap
                    .to_char_checked((rel_u16_e + 1).min(q_utf16))
                    .unwrap_or(q_chars),
            };
            if scalar_s < scalar_e {
                rel_copied.push(CopiedSpan {
                    quote: c.quote.clone(),
                    char_start: scalar_s,
                    char_end: scalar_e,
                    kind: c.kind,
                });
            }
        }
        if flagged_copy_has_independent_evidence(&[span_scalar], &rel_copied) {
            return Ok(true);
        }
    }
    Ok(false)
}

#[wasm_bindgen]
pub fn word_count_wasm(text: &str) -> usize {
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

#[wasm_bindgen]
pub fn requirement_points_json(
    necessity_json: &str,
    label_json: &str,
    text: &str,
    has_duration: bool,
    policy_json: &str,
) -> Result<String, JsValue> {
    let necessity: Necessity = serde_json::from_str(necessity_json).map_err(js_err)?;
    let label: Label = serde_json::from_str(label_json).map_err(js_err)?;
    let policy: Policy = serde_json::from_str(policy_json).map_err(js_err)?;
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
    .map_err(js_err)
}

#[wasm_bindgen]
pub fn score_coverage_json(
    findings_json: &str,
    policy_json: &str,
    coverage_json: Option<String>,
) -> Result<String, JsValue> {
    let rows: Vec<WireScoreFinding> = serde_json::from_str(findings_json).map_err(js_err)?;
    let policy: Policy = serde_json::from_str(policy_json).map_err(js_err)?;
    let cov = match coverage_json {
        Some(ref s) if !s.trim().is_empty() => {
            let c: WireCoverageCtx = serde_json::from_str(s).map_err(js_err)?;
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
    serde_json::to_string(&score_coverage(&inputs, policy, cov)).map_err(js_err)
}

#[wasm_bindgen]
pub fn plan_windows_json(
    text: &str,
    tokens_json: &str,
    capacity: usize,
    overlap: usize,
) -> Result<String, JsValue> {
    let map = OffsetMap::new(text);
    let wire_toks: Vec<WireToken> = serde_json::from_str(tokens_json).map_err(js_err)?;
    let tokens = tokens_from_wire(wire_toks, &map)?;
    let mut windows = plan_windows(text, &tokens, capacity, overlap).map_err(js_err)?;
    for w in &mut windows {
        w.char_start = map.to_utf16(w.char_start);
        w.char_end = map.to_utf16(w.char_end);
    }
    serde_json::to_string(&windows).map_err(js_err)
}

#[derive(Serialize)]
struct WireJobBatch {
    tokens: Vec<WireToken>,
}

#[wasm_bindgen]
pub fn plan_job_batches_json(
    job: &str,
    tokens_json: &str,
    limit: usize,
) -> Result<String, JsValue> {
    let map = OffsetMap::new(job);
    let wire_toks: Vec<WireToken> = serde_json::from_str(tokens_json).map_err(js_err)?;
    let tokens = tokens_from_wire(wire_toks, &map)?;
    let batches: Vec<WireJobBatch> = plan_job_batches(job, &tokens, limit)
        .into_iter()
        .map(|b| WireJobBatch {
            tokens: tokens_to_wire(b.tokens, job, &map),
        })
        .collect();
    serde_json::to_string(&batches).map_err(js_err)
}

#[wasm_bindgen]
pub fn softmax_wasm(values: &[f64]) -> Result<Vec<f64>, JsValue> {
    softmax(values).map_err(js_err)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WireCalibrated {
    label: Label,
    probabilities: Probabilities,
    entropy: f64,
    confidence: Confidence,
}

#[wasm_bindgen]
pub fn calibrate_json(logits: &[f64], calibration_json: &str) -> Result<String, JsValue> {
    let cal: Calibration = serde_json::from_str(calibration_json).map_err(js_err)?;
    let out = calibrate(logits, &cal).map_err(js_err)?;
    serde_json::to_string(&WireCalibrated {
        label: out.label,
        probabilities: out.probabilities,
        entropy: out.entropy,
        confidence: out.confidence,
    })
    .map_err(js_err)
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

#[wasm_bindgen]
pub fn project_evidence_details_json(
    resume: &str,
    tokens_json: &str,
    scores: &[f64],
    null_logit: Option<f64>,
    null_prob: Option<f64>,
) -> Result<String, JsValue> {
    let map = OffsetMap::new(resume);
    let wire_toks: Vec<WireToken> = serde_json::from_str(tokens_json).map_err(js_err)?;
    let tokens = tokens_from_wire(wire_toks, &map)?;
    let out = project_evidence_details(resume, &tokens, scores, null_logit, null_prob)
        .map_err(js_err)?;
    let spans = out
        .spans
        .into_iter()
        .map(|s| WireRankedSpan {
            quote: s.span.quote,
            char_start: map.to_utf16(s.span.char_start),
            char_end: map.to_utf16(s.span.char_end),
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
    .map_err(js_err)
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
    #[serde(alias = "score")]
    neural_rank: f64,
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

#[wasm_bindgen]
pub fn select_evidence_json(spans_json: &str, skill_ids_json: &str) -> Result<String, JsValue> {
    let raw: Vec<WireRankedSpanIn> = serde_json::from_str(spans_json).map_err(js_err)?;
    let skill_ids: Vec<String> = serde_json::from_str(skill_ids_json).map_err(js_err)?;
    let spans: Vec<RankedEvidenceSpan> = raw
        .into_iter()
        .map(|s| RankedEvidenceSpan {
            span: EvidenceSpan {
                quote: s.quote,
                char_start: s.char_start,
                char_end: s.char_end,
                line_number: s.line_number,
                attention_mass: s.attention_mass,
                source: s.source,
            },
            neural_rank: s.neural_rank,
        })
        .collect();
    serde_json::to_string(&select_evidence(&spans, &skill_ids)).map_err(js_err)
}

#[wasm_bindgen]
pub fn merge_predictions_json(preds_json: &str, skill_ids_json: &str) -> Result<String, JsValue> {
    let raw: Vec<WireWindowPredIn> = serde_json::from_str(preds_json).map_err(js_err)?;
    let skill_ids: Vec<String> = serde_json::from_str(skill_ids_json).map_err(js_err)?;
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
                .map(|s| RankedEvidenceSpan {
                    span: EvidenceSpan {
                        quote: s.quote,
                        char_start: s.char_start,
                        char_end: s.char_end,
                        line_number: s.line_number,
                        attention_mass: s.attention_mass,
                        source: s.source,
                    },
                    neural_rank: s.neural_rank,
                })
                .collect(),
            null_evidence_probability: p.null_evidence_probability,
        })
        .collect();
    let merged = merge_predictions(&preds, &skill_ids).map_err(js_err)?;
    serde_json::to_string(&WireMergedPred {
        label: merged.label,
        probabilities: merged.probabilities,
        entropy: merged.entropy,
        confidence: merged.confidence,
        evidence_spans: merged.evidence_spans,
    })
    .map_err(js_err)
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

#[wasm_bindgen]
pub fn audit_preview_json(
    resume: &str,
    job: &str,
    evaluation_date: &str,
    metadata_json: Option<String>,
    uncertain_layout_override: Option<bool>,
) -> Result<String, JsValue> {
    let meta = match metadata_json {
        Some(ref s) if !s.trim().is_empty() => {
            let m: WireDocMetadata = serde_json::from_str(s).map_err(js_err)?;
            Some(DocumentMetadata {
                pdf_layout: m.pdf_layout,
                hidden_text_detected: m.hidden_text_detected,
                warnings: m.warnings,
            })
        }
        _ => None,
    };
    let report = audit_preview(
        resume,
        job,
        evaluation_date,
        meta,
        uncertain_layout_override,
        None,
    )
    .map_err(core_err)?;
    serde_json::to_string(&report).map_err(js_err)
}

/// Resident Rust ByteLevel BPE tokenizer handle held across audits in WASM memory.
#[wasm_bindgen]
pub struct WasmTokenizer {
    inner: ByteLevelBpeTokenizer,
}

#[wasm_bindgen]
impl WasmTokenizer {
    #[wasm_bindgen(constructor)]
    pub fn from_json(json: &str) -> Result<WasmTokenizer, JsValue> {
        let inner = ByteLevelBpeTokenizer::from_json_str(json).map_err(js_err)?;
        Ok(Self { inner })
    }

    pub fn cls_id(&self) -> u32 {
        self.inner.cls_id
    }

    pub fn sep_id(&self) -> u32 {
        self.inner.sep_id
    }

    pub fn unk_id(&self) -> u32 {
        self.inner.unk_id
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    pub fn add_prefix_space(&self) -> bool {
        self.inner.add_prefix_space()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.inner.encode(text)
    }

    pub fn tokenize_json(&self, text: &str) -> Result<String, JsValue> {
        let encoded = self.inner.encode_with_offsets(text);
        serde_json::to_string(&encoded).map_err(js_err)
    }
}

/// Immutable, integrity-bound prepared job requirements handle.
#[wasm_bindgen]
pub struct WasmPreparedJob {
    inner: ExtractedJobRequirements,
    job_text: String,
}

#[wasm_bindgen]
impl WasmPreparedJob {
    pub fn normalized_jd_sha256(&self) -> String {
        self.inner.normalized_jd_sha256().to_string()
    }

    pub fn model_id(&self) -> String {
        self.inner.model_id().to_string()
    }

    pub fn model_sha256(&self) -> String {
        self.inner.model_sha256().to_string()
    }

    pub fn tokenizer_sha256(&self) -> String {
        self.inner.tokenizer_sha256().to_string()
    }

    pub fn extraction_max_tokens(&self) -> usize {
        self.inner.extraction_max_tokens()
    }

    pub fn requirements_json(&self) -> Result<String, JsValue> {
        let map = OffsetMap::new(&self.job_text);
        let wire: Vec<RequirementSpec> = self
            .inner
            .requirements()
            .iter()
            .cloned()
            .map(|r| map_req_to_utf16(r, &map))
            .collect();
        serde_json::to_string(&wire).map_err(js_err)
    }

    pub fn diagnostics_json(&self) -> Result<String, JsValue> {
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
        .map_err(js_err)
    }
}

fn pack_reader_request_meta(
    request_id: u32,
    input: ReaderInput,
    out_ids: &mut Vec<u32>,
    out_membership: &mut Vec<f32>,
) -> Result<String, JsValue> {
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
    .map_err(js_err)
}

#[allow(clippy::too_many_arguments)]
fn unpack_reader_output(
    bio_flat: &[f64],
    seq_len: usize,
    support_flat: &[f64],
    n_reqs: usize,
    evidence_flat: &[f64],
    evidence_cols: usize,
    null_prob: Option<Vec<f64>>,
    null_logit: Option<Vec<f64>>,
) -> Result<ReaderOutput, JsValue> {
    if n_reqs > localats::pipeline::MAX_REQUIREMENTS_PER_AUDIT + 1 {
        return Err(core_err(LocalAtsError::LimitExceeded(
            "Requirement count exceeds maximum audit limit".into(),
        )));
    }
    if seq_len.checked_mul(5) != Some(bio_flat.len()) {
        return Err(js_err("Invalid BIO flat buffer length"));
    }
    if n_reqs.checked_mul(4) != Some(support_flat.len()) {
        return Err(js_err("Invalid support flat buffer length"));
    }
    if n_reqs.checked_mul(evidence_cols) != Some(evidence_flat.len()) {
        return Err(js_err("Invalid evidence flat buffer length"));
    }
    if !bio_flat.iter().all(|v| v.is_finite())
        || !support_flat.iter().all(|v| v.is_finite())
        || !evidence_flat.iter().all(|v| v.is_finite())
        || null_prob
            .as_ref()
            .is_some_and(|v| !v.iter().all(|x| x.is_finite()))
        || null_logit
            .as_ref()
            .is_some_and(|v| !v.iter().all(|x| x.is_finite()))
    {
        return Err(js_err("Reader returned non-finite logits"));
    }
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
        null_evidence_prob: null_prob,
        evidence_null_logits: null_logit,
    })
}

/// Resumable JD-only requirement extraction session for async JS/TS backends.
#[wasm_bindgen]
pub struct WasmExtractJobSession {
    inner: ExtractJobSession,
    job_normalized: String,
    pending_ids: Vec<u32>,
    pending_membership: Vec<f32>,
    completed: Option<ExtractedJobRequirements>,
}

#[wasm_bindgen]
impl WasmExtractJobSession {
    #[wasm_bindgen(constructor)]
    pub fn start(
        tokenizer: &WasmTokenizer,
        max_tokens: usize,
        model_info_json: &str,
        job_raw: &str,
    ) -> Result<WasmExtractJobSession, JsValue> {
        let info: ModelInfo = serde_json::from_str(model_info_json).map_err(js_err)?;
        let job_normalized = normalize_text(job_raw);
        let inner = ExtractJobSession::start(
            &tokenizer.inner,
            max_tokens,
            info,
            job_raw,
            Some(CancellationToken::new()),
        )
        .map_err(core_err)?;
        Ok(Self {
            inner,
            job_normalized,
            pending_ids: Vec::new(),
            pending_membership: Vec::new(),
            completed: None,
        })
    }

    pub fn cancel(&self) {
        self.inner.cancel();
    }

    pub fn next_step_json(&mut self) -> Result<String, JsValue> {
        match self.inner.next_step().map_err(core_err)? {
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

    pub fn take_input_ids(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.pending_ids)
    }

    pub fn take_membership_f32(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.pending_membership)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit(
        &mut self,
        request_id: u32,
        bio_flat: &[f64],
        seq_len: usize,
        support_flat: &[f64],
        n_reqs: usize,
        evidence_flat: &[f64],
        evidence_cols: usize,
        null_prob: Option<Vec<f64>>,
        null_logit: Option<Vec<f64>>,
    ) -> Result<(), JsValue> {
        let output = unpack_reader_output(
            bio_flat,
            seq_len,
            support_flat,
            n_reqs,
            evidence_flat,
            evidence_cols,
            null_prob,
            null_logit,
        )?;
        self.inner.submit(request_id, output).map_err(core_err)
    }

    pub fn take_prepared_job(&mut self) -> Result<WasmPreparedJob, JsValue> {
        let inner = self
            .completed
            .take()
            .ok_or_else(|| js_err("Extraction session has not completed"))?;
        Ok(WasmPreparedJob {
            inner,
            job_text: std::mem::take(&mut self.job_normalized),
        })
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

/// Resumable full LocalATS v2 audit session for async JS/TS backends.
#[wasm_bindgen]
pub struct WasmAuditSession {
    inner: AuditSession,
    pending_ids: Vec<u32>,
    pending_membership: Vec<f32>,
}

impl WasmAuditSession {
    fn start_inner(
        tokenizer: &WasmTokenizer,
        config_json: &str,
        resume_raw: &str,
        job_raw: &str,
        evaluation_date: &str,
        prepared_job: Option<&WasmPreparedJob>,
        pre_extracted_json: Option<String>,
    ) -> Result<WasmAuditSession, JsValue> {
        let cfg: WireAuditConfig = serde_json::from_str(config_json).map_err(js_err)?;
        let pre_extracted: Option<Vec<RequirementSpec>> = match pre_extracted_json {
            Some(ref s) if !s.trim().is_empty() => {
                let norm_job = normalize_text(job_raw);
                let jmap = OffsetMap::new(&norm_job);
                let wire: Vec<RequirementSpec> = serde_json::from_str(s).map_err(js_err)?;
                Some(
                    wire.into_iter()
                        .map(|r| map_req_from_utf16(r, &jmap))
                        .collect::<Result<Vec<_>, _>>()?,
                )
            }
            _ => None,
        };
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
            cancellation: Some(CancellationToken::new()),
        };
        let inner = AuditSession::start(
            &tokenizer.inner,
            session_cfg,
            resume_raw,
            job_raw,
            evaluation_date,
            prepared_job.map(|p| &p.inner),
            pre_extracted.as_deref(),
        )
        .map_err(core_err)?;
        Ok(Self {
            inner,
            pending_ids: Vec::new(),
            pending_membership: Vec::new(),
        })
    }
}

#[wasm_bindgen]
impl WasmAuditSession {
    #[wasm_bindgen(constructor)]
    pub fn start(
        tokenizer: &WasmTokenizer,
        config_json: &str,
        resume_raw: &str,
        job_raw: &str,
        evaluation_date: &str,
        pre_extracted_json: Option<String>,
    ) -> Result<WasmAuditSession, JsValue> {
        Self::start_inner(
            tokenizer,
            config_json,
            resume_raw,
            job_raw,
            evaluation_date,
            None,
            pre_extracted_json,
        )
    }

    pub fn start_with_prepared_job(
        tokenizer: &WasmTokenizer,
        config_json: &str,
        resume_raw: &str,
        job_raw: &str,
        evaluation_date: &str,
        prepared_job: &WasmPreparedJob,
    ) -> Result<WasmAuditSession, JsValue> {
        Self::start_inner(
            tokenizer,
            config_json,
            resume_raw,
            job_raw,
            evaluation_date,
            Some(prepared_job),
            None,
        )
    }

    pub fn cancel(&self) {
        self.inner.cancel();
    }

    pub fn next_step_json(&mut self) -> Result<String, JsValue> {
        match self.inner.next_step().map_err(core_err)? {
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
                .map_err(js_err)
            }
        }
    }

    pub fn take_input_ids(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.pending_ids)
    }

    pub fn take_membership_f32(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.pending_membership)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit(
        &mut self,
        request_id: u32,
        bio_flat: &[f64],
        seq_len: usize,
        support_flat: &[f64],
        n_reqs: usize,
        evidence_flat: &[f64],
        evidence_cols: usize,
        null_prob: Option<Vec<f64>>,
        null_logit: Option<Vec<f64>>,
    ) -> Result<(), JsValue> {
        let output = unpack_reader_output(
            bio_flat,
            seq_len,
            support_flat,
            n_reqs,
            evidence_flat,
            evidence_cols,
            null_prob,
            null_logit,
        )?;
        self.inner.submit(request_id, output).map_err(core_err)
    }
}
