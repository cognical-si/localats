//! Golden conformance test suite executing all 12 fixtures in `packages/spec/conformance/`.

use std::fs;
use std::path::PathBuf;

use serde_json::{json, Map, Number, Value};

use localats::guardrails::copy_guard::{
    audit_copy, flagged_copy_has_independent_evidence, CopyFindingInput,
};
use localats::guardrails::scorer::{score_coverage, CoverageStatus, ScoreFindingInput};
use localats::guardrails::skill_guard::{
    implied_skill_work_rescue, production_scope_rescue, skill_guard,
};
use localats::guardrails::tenure_guard::{tenure_guard, TenureContext};
use localats::inference::calibration::calibrate;
use localats::inference::evidence::{
    merge_predictions, project_evidence, select_evidence, RankedEvidenceSpan, WindowPrediction,
};
use localats::inference::windowing::plan_windows;
use localats::normalize::{normalize_with_offsets, to_wire_offset, utf16_offsets};
use localats::pack::sha256_hex;
use localats::pipeline::{plan_job_batches, AuditOptions, LocalAts};
use localats::router::{
    assess_language, assess_segment, default_pack_catalog, embedded_router_data_json,
    localats_v1_execution_profile, resolve_model_pack_json, RouteResolution,
};
use localats::structure::date_parser::parse_date_ranges;
use localats::structure::jd_resolver::{
    drop_contained_requirements, resolve_requirements, trim_job, DecodedRequirement,
};
use localats::structure::tech_skills::{
    embedded_tech_skills_json, expand_implied_skills, match_tech_skills,
};
use localats::structure::timeline::parse_timeline;
use localats::text::TextIndex;
use localats::tokenizer::ByteLevelBpeTokenizer;
use localats::types::{
    Calibration, EvidenceSource, EvidenceSpan, Label, ModelInfo, Necessity, Policy, ReaderBackend,
    ReaderInput, ReaderOutput, RequirementSpec,
};

const EVALUATION: &str = "2026-12-18";

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("spec")
        .join("conformance")
}

struct MockReader {
    tokenizer: ByteLevelBpeTokenizer,
    calibration: Calibration,
    max_tokens: usize,
    window_max_tokens: Option<usize>,
    window_overlap_tokens: Option<usize>,
    support_logits: [f64; 4],
    null_mode: Option<String>,
    null_logit: Option<f64>,
    null_probability: Option<f64>,
    calls: Vec<ReaderInput>,
}

impl MockReader {
    fn new(tokenizer: ByteLevelBpeTokenizer) -> Self {
        Self {
            tokenizer,
            calibration: Calibration::default(),
            max_tokens: 256,
            window_max_tokens: None,
            window_overlap_tokens: None,
            support_logits: [8.0, 0.0, 0.0, 0.0],
            null_mode: None,
            null_logit: None,
            null_probability: None,
            calls: Vec::new(),
        }
    }
}

impl ReaderBackend for MockReader {
    fn tokenizer(&self) -> localats::Result<&ByteLevelBpeTokenizer> {
        Ok(&self.tokenizer)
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

    fn calibration(&self) -> &Calibration {
        &self.calibration
    }

    fn load(&mut self) -> localats::Result<()> {
        Ok(())
    }

    fn score(&mut self, request: &ReaderInput) -> localats::Result<ReaderOutput> {
        self.calls.push(request.clone());
        let size = request.input_ids.len();
        let count = request.membership.len();
        let mut evidence = Vec::with_capacity(count);
        for _ in 0..count {
            let mut row = vec![0.0_f64; size];
            if self.null_mode.as_deref() == Some("n_plus_one") {
                row.push(self.null_logit.unwrap_or(0.0));
            }
            evidence.push(row);
        }
        let null_evidence_prob = if self.null_mode.as_deref() == Some("aux_probability") {
            Some(vec![self.null_probability.unwrap_or(0.99); count])
        } else {
            None
        };
        let evidence_null_logits = if self.null_mode.as_deref() == Some("aux_logit") {
            Some(vec![self.null_logit.unwrap_or(100.0); count])
        } else {
            None
        };
        Ok(ReaderOutput {
            bio: vec![[1.0, 0.0, 0.0, 0.0, 0.0]; size],
            support: vec![self.support_logits; count],
            evidence,
            null_evidence_prob,
            evidence_null_logits,
        })
    }

    fn dispose(&mut self) {}

    fn get_info(&self) -> localats::Result<ModelInfo> {
        Ok(ModelInfo {
            id: "localats-v1-fixture".into(),
            version: "1.0.0".into(),
            backend: "mock".into(),
            runtime: "test".into(),
            sha256: "0".repeat(64),
            fallback_reason: None,
        })
    }
}

fn wire_json_spans(value: Value, offsets: &[usize]) -> Value {
    match value {
        Value::Array(arr) => Value::Array(
            arr.into_iter()
                .map(|v| wire_json_spans(v, offsets))
                .collect(),
        ),
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, v) in map {
                if k == "charStart" || k == "charEnd" {
                    let idx = v.as_u64().unwrap_or(0) as usize;
                    out.insert(k, json!(to_wire_offset(offsets, idx)));
                } else {
                    out.insert(k, wire_json_spans(v, offsets));
                }
            }
            Value::Object(out)
        }
        other => other,
    }
}

fn canonicalize_value(value: Value) -> Value {
    match value {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Value::Number(Number::from(i))
            } else if let Some(u) = n.as_u64() {
                Value::Number(Number::from(u))
            } else if let Some(f) = n.as_f64() {
                let rounded = (f * 1e12).round() / 1e12;
                let normalized = if rounded == 0.0 { 0.0 } else { rounded };
                // Match JSON integer vs float normalization when exact integer in fixture
                if normalized.fract() == 0.0
                    && normalized >= (i64::MIN as f64)
                    && normalized <= (i64::MAX as f64)
                {
                    Value::Number(Number::from(normalized as i64))
                } else {
                    Number::from_f64(normalized)
                        .map(Value::Number)
                        .unwrap_or(Value::Null)
                }
            } else {
                Value::Number(n)
            }
        }
        Value::Array(arr) => Value::Array(arr.into_iter().map(canonicalize_value).collect()),
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, v) in map {
                out.insert(k, canonicalize_value(v));
            }
            Value::Object(out)
        }
        other => other,
    }
}

fn parse_label(s: &str) -> Label {
    match s {
        "supported" => Label::Supported,
        "partial" => Label::Partial,
        "not_evidenced" => Label::NotEvidenced,
        "contradicted" => Label::Contradicted,
        other => panic!("Unknown label: {other}"),
    }
}

fn parse_policy(s: &str) -> Policy {
    match s {
        "strict" => Policy::Strict,
        "balanced" => Policy::Balanced,
        other => panic!("Unknown policy: {other}"),
    }
}

fn run_case(case: &Value, fixture: &Value) -> Value {
    let op = case["op"].as_str().unwrap();
    let text = case.get("text").and_then(Value::as_str).unwrap_or("");
    let resume = case.get("resume").and_then(Value::as_str).unwrap_or("");
    let job = case.get("job").and_then(Value::as_str).unwrap_or("");
    let default_tok = json!({"model": {"type": "BPE", "vocab": {}}});
    let tok_cfg = fixture.get("tokenizer").unwrap_or(&default_tok);
    let tokenizer = ByteLevelBpeTokenizer::from_json_value(tok_cfg).unwrap();

    match op {
        "tokenize" => {
            let mut cfg = tok_cfg.clone();
            if let Some(overrides) = case.get("overrides").and_then(Value::as_object) {
                let obj = cfg.as_object_mut().unwrap();
                for (k, v) in overrides {
                    obj.insert(k.clone(), v.clone());
                }
            }
            let tok = ByteLevelBpeTokenizer::from_json_value(&cfg).unwrap();
            serde_json::to_value(tok.encode_with_offsets(text)).unwrap()
        }
        "dates" => {
            let res = parse_date_ranges(text, EVALUATION).unwrap();
            wire_json_spans(serde_json::to_value(res).unwrap(), &utf16_offsets(text))
        }
        "timeline" => {
            let uncertain = case
                .get("uncertain")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let res = parse_timeline(text, EVALUATION, uncertain).unwrap();
            wire_json_spans(serde_json::to_value(res).unwrap(), &utf16_offsets(text))
        }
        "requirements" => {
            let decoded: Vec<DecodedRequirement> = case
                .get("decoded")
                .map(|v| serde_json::from_value(v.clone()).unwrap())
                .unwrap_or_default();
            let res = resolve_requirements(job, &decoded);
            wire_json_spans(serde_json::to_value(res).unwrap(), &utf16_offsets(job))
        }
        "trim" => {
            let preamble = case["preamble"].as_str().unwrap();
            let repeat = case["repeat"].as_u64().unwrap() as usize;
            let limit = case["limit"].as_u64().unwrap() as usize;
            let full_job = format!("{}{job}", preamble.repeat(repeat));
            let tindex = TextIndex::new(&full_job);
            let tokens = tokenizer.tokenize(&full_job);
            let selected = trim_job(&full_job, &tokens, limit);
            let mut rendered = String::new();
            for tok in &selected {
                if let Some(ref synth) = tok.synthetic_text {
                    rendered.push_str(synth);
                } else {
                    rendered.push_str(tindex.slice(&full_job, tok.start, tok.end));
                }
            }
            json!({
                "total": tokens.len(),
                "selected": selected.len(),
                "text": rendered,
            })
        }
        "copy" => {
            let requirements: Vec<RequirementSpec> = case
                .get("requirements")
                .map(|v| serde_json::from_value(v.clone()).unwrap())
                .unwrap_or_else(|| resolve_requirements(job, &[]));
            let masses: Vec<f64> = case
                .get("attentionMasses")
                .and_then(Value::as_array)
                .map(|a| a.iter().map(|x| x.as_f64().unwrap_or(1.0)).collect())
                .unwrap_or_default();
            let rindex = TextIndex::new(resume);
            let evidence: Vec<EvidenceSpan> = case
                .get("evidence")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .enumerate()
                        .map(|(idx, qv)| {
                            let q = qv.as_str().unwrap();
                            let b_start = resume.find(q).unwrap();
                            let c_start = rindex.byte_to_char(b_start);
                            let c_end = c_start + q.chars().count();
                            EvidenceSpan {
                                quote: q.to_string(),
                                char_start: c_start,
                                char_end: c_end,
                                line_number: 1,
                                attention_mass: masses.get(idx).copied().unwrap_or(1.0),
                                source: EvidenceSource::Neural,
                            }
                        })
                        .collect()
                })
                .unwrap_or_default();
            let findings: Vec<CopyFindingInput<'_>> = requirements
                .iter()
                .map(|row| CopyFindingInput {
                    req_id: &row.req_id,
                    label: Label::Supported,
                    evidence_spans: &evidence,
                })
                .collect();
            let res = audit_copy(resume, job, &requirements, &findings);
            wire_json_spans(serde_json::to_value(res).unwrap(), &utf16_offsets(resume))
        }
        "tenure" => {
            let label = parse_label(case["label"].as_str().unwrap());
            let uncertain = case
                .get("uncertain")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let denied = case.get("denied").and_then(Value::as_bool).unwrap_or(false);
            let timeline = parse_timeline(resume, EVALUATION, uncertain).unwrap();
            let res = tenure_guard(
                label,
                text,
                &timeline,
                &TenureContext {
                    resume: Some(resume),
                    required_skill_ids: None,
                    denied,
                },
            );
            let mut obj = Map::new();
            obj.insert("label".into(), json!(res.label));
            if let Some(d) = res.duration {
                obj.insert("duration".into(), serde_json::to_value(d).unwrap());
            }
            if let Some(r) = res.rule {
                obj.insert("rule".into(), json!(r));
            }
            Value::Object(obj)
        }
        "skills" => {
            let res = skill_guard(text, resume);
            let val = json!({
                "subSkills": res.sub_skills,
                "denials": res.denials,
                "rules": res.rules,
            });
            wire_json_spans(val, &utf16_offsets(resume))
        }
        "tech_skills" => {
            let matched: Vec<String> = if text.is_empty() {
                Vec::new()
            } else {
                match_tech_skills(text).into_iter().map(|m| m.id).collect()
            };
            let seed_ids: Vec<String> = case
                .get("ids")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .map(|v| v.as_str().unwrap().to_string())
                        .collect()
                })
                .unwrap_or_else(|| matched.clone());
            json!({
                "matched": matched,
                "expanded": expand_implied_skills(&seed_ids),
            })
        }
        "copy_independence" => {
            let requirements: Vec<RequirementSpec> = case
                .get("requirements")
                .map(|v| serde_json::from_value(v.clone()).unwrap())
                .unwrap_or_else(|| resolve_requirements(job, &[]));
            let rindex = TextIndex::new(resume);
            let evidence: Vec<EvidenceSpan> = case
                .get("evidence")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .map(|qv| {
                            let q = qv.as_str().unwrap();
                            let b_start = resume.find(q).unwrap();
                            let c_start = rindex.byte_to_char(b_start);
                            let c_end = c_start + q.chars().count();
                            EvidenceSpan {
                                quote: q.to_string(),
                                char_start: c_start,
                                char_end: c_end,
                                line_number: 1,
                                attention_mass: 1.0,
                                source: EvidenceSource::Neural,
                            }
                        })
                        .collect()
                })
                .unwrap_or_default();
            let findings: Vec<CopyFindingInput<'_>> = requirements
                .iter()
                .map(|row| CopyFindingInput {
                    req_id: &row.req_id,
                    label: Label::Supported,
                    evidence_spans: &evidence,
                })
                .collect();
            let copy = audit_copy(resume, job, &requirements, &findings);
            let mut result = Vec::new();
            for row in &requirements {
                if !copy.flagged_requirement_ids.contains(&row.req_id) {
                    continue;
                }
                let independent =
                    flagged_copy_has_independent_evidence(&evidence, &copy.copied_spans);
                result.push(json!({
                    "reqId": row.req_id,
                    "label": if independent { "partial" } else { "not_evidenced" },
                    "rule": if independent { "jd_copy_cap" } else { "jd_copy_no_independent_evidence" },
                }));
            }
            Value::Array(result)
        }
        "implied_rescue" => {
            let spans = implied_skill_work_rescue(text, resume);
            wire_json_spans(serde_json::to_value(spans).unwrap(), &utf16_offsets(resume))
        }
        "drop_contained" => {
            let reqs: Vec<RequirementSpec> =
                serde_json::from_value(case["requirements"].clone()).unwrap();
            let kept: Vec<String> = drop_contained_requirements(reqs)
                .into_iter()
                .map(|r| r.req_id)
                .collect();
            json!(kept)
        }
        "production_rescue" => json!(production_scope_rescue(text, resume)),
        "normalize_offsets" => {
            let (normalized, offsets) = normalize_with_offsets(text);
            let pairs: Vec<[usize; 2]> = offsets.into_iter().map(|(s, e)| [s, e]).collect();
            json!({
                "text": normalized,
                "offsets": pairs,
            })
        }
        "windows" => {
            let tokens = tokenizer.tokenize(text);
            let capacity = case["capacity"].as_u64().unwrap() as usize;
            let overlap = case["overlap"].as_u64().unwrap() as usize;
            let res = plan_windows(text, &tokens, capacity, overlap).unwrap();
            wire_json_spans(serde_json::to_value(res).unwrap(), &utf16_offsets(text))
        }
        "evidence" => {
            let tokens = tokenizer.tokenize(text);
            let tindex = TextIndex::new(text);
            let line_logits: Vec<f64> = case["lineLogits"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            let logits: Vec<f64> = tokens
                .iter()
                .map(|tok| {
                    let prefix = tindex.slice(text, 0, tok.start);
                    let line_idx = prefix.matches('\n').count();
                    line_logits[line_idx]
                })
                .collect();
            let null_logit = case.get("nullLogit").and_then(Value::as_f64);
            let spans = project_evidence(text, &tokens, &logits, null_logit, None).unwrap();
            let skills: Vec<String> = case
                .get("skills")
                .and_then(Value::as_array)
                .map(|a| a.iter().map(|v| v.as_str().unwrap().to_string()).collect())
                .unwrap_or_default();
            let selected = select_evidence(&spans, &skills);
            wire_json_spans(
                serde_json::to_value(selected).unwrap(),
                &utf16_offsets(text),
            )
        }
        "merge" => {
            let cal: Calibration = case
                .get("calibration")
                .map(|v| serde_json::from_value(v.clone()).unwrap())
                .unwrap_or_default();
            let mut predictions = Vec::new();
            for row in case["predictions"].as_array().unwrap() {
                let logits: Vec<f64> = row["logits"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap())
                    .collect();
                let c = calibrate(&logits, &cal).unwrap();
                let ev_spans: Vec<RankedEvidenceSpan> = row["evidence"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|ev| {
                        let span: EvidenceSpan = serde_json::from_value(ev.clone()).unwrap();
                        let rank = ev
                            .get("neuralRank")
                            .and_then(Value::as_f64)
                            .unwrap_or(span.attention_mass);
                        RankedEvidenceSpan {
                            span,
                            neural_rank: rank,
                        }
                    })
                    .collect();
                predictions.push(WindowPrediction {
                    label: c.label,
                    probabilities: c.probabilities,
                    entropy: c.entropy,
                    confidence: c.confidence,
                    evidence: ev_spans,
                    null_evidence_probability: row
                        .get("nullEvidenceProbability")
                        .and_then(Value::as_f64),
                });
            }
            let skills: Vec<String> = case
                .get("skills")
                .and_then(Value::as_array)
                .map(|a| a.iter().map(|v| v.as_str().unwrap().to_string()).collect())
                .unwrap_or_default();
            let merged = merge_predictions(&predictions, &skills).unwrap();
            json!({
                "label": merged.label,
                "probabilities": merged.probabilities,
                "entropy": merged.entropy,
                "confidence": merged.confidence,
                "evidenceSpans": merged.evidence_spans,
            })
        }
        "scoring" => {
            let policy = case
                .get("policy")
                .and_then(Value::as_str)
                .map_or(Policy::Strict, parse_policy);
            let cov = case.get("coverage").map(|c| CoverageStatus {
                coverage_complete: c
                    .get("coverageComplete")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                omitted_mandatory_count: c
                    .get("omittedMandatoryCount")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize,
            });
            let raw_findings = case["findings"].as_array().unwrap();
            let durations: Vec<Option<localats::DurationInfo>> = raw_findings
                .iter()
                .map(|f| {
                    f.get("duration").and_then(|v| {
                        let truthy = match v {
                            Value::Null => false,
                            Value::Bool(b) => *b,
                            Value::Object(o) => !o.is_empty(),
                            _ => true,
                        };
                        truthy.then(|| localats::DurationInfo {
                            years: v.get("years").and_then(Value::as_f64).unwrap_or(0.0),
                            required: v.get("required").and_then(Value::as_f64).unwrap_or(0.0),
                            timeline_confidence: localats::TimelineConfidence::Complete,
                        })
                    })
                })
                .collect();
            let inputs: Vec<ScoreFindingInput<'_>> = raw_findings
                .iter()
                .enumerate()
                .map(|(i, f)| ScoreFindingInput {
                    req_id: f["reqId"].as_str().unwrap(),
                    text: f["text"].as_str().unwrap(),
                    necessity: if f["necessity"].as_str().unwrap() == "required" {
                        Necessity::Required
                    } else {
                        Necessity::Preferred
                    },
                    label: parse_label(f["label"].as_str().unwrap()),
                    duration: durations[i].as_ref(),
                })
                .collect();
            serde_json::to_value(score_coverage(&inputs, policy, cov)).unwrap()
        }
        "pack_catalog" => serde_json::to_value(default_pack_catalog()).unwrap(),
        "resolve_model_pack" => {
            let routing = &case["routing"];
            let jd_text = routing["jdText"].as_str().unwrap();
            let resume_text = routing.get("resumeText").and_then(Value::as_str);
            let res = resolve_model_pack_json(routing).unwrap();
            let result_val = match res {
                RouteResolution::Ok { pack, routing } => json!({
                    "ok": true,
                    "modelId": pack.id,
                    "routing": routing,
                }),
                RouteResolution::Err(error) => json!({
                    "ok": false,
                    "error": error,
                }),
            };
            let mut out = Map::new();
            out.insert(
                "jobLanguage".into(),
                serde_json::to_value(assess_language(jd_text)).unwrap(),
            );
            out.insert(
                "jobSegment".into(),
                serde_json::to_value(assess_segment(jd_text)).unwrap(),
            );
            if let Some(rt) = resume_text {
                out.insert(
                    "resumeLanguage".into(),
                    serde_json::to_value(assess_language(rt)).unwrap(),
                );
            }
            out.insert("result".into(), result_val);
            Value::Object(out)
        }
        "multi_window" => {
            let profile = localats_v1_execution_profile();
            let job_limit = (profile.max_tokens * 35) / 100;
            let mut job_s = job.to_string();
            if let Some(target) = case.get("jdTokenTarget").and_then(Value::as_u64) {
                let target = target as usize;
                let cur = tokenizer.encode(&job_s).len();
                if target > cur {
                    job_s.push_str(&"x".repeat(target - cur));
                }
            }
            let job_tokens = tokenizer.tokenize(&job_s);
            let batches: Vec<usize> = plan_job_batches(&job_s, &job_tokens, job_limit)
                .into_iter()
                .map(|b| b.tokens.len())
                .collect();
            let max_batch = *batches.iter().max().unwrap_or(&0);
            let capacity = profile.max_tokens - max_batch - 3;
            let mut resume_s = resume.to_string();
            let resume_delta = case["resumeDelta"].as_i64().unwrap();
            let desired = (capacity as i64 + resume_delta) as usize;
            let cur_res = tokenizer.encode(&resume_s).len();
            if desired > cur_res {
                resume_s.push_str(&"x".repeat(desired - cur_res));
            }
            let resume_tokens = tokenizer.tokenize(&resume_s);
            let windows = plan_windows(
                &resume_s,
                &resume_tokens,
                capacity,
                profile.window_overlap_tokens,
            )
            .unwrap();

            let mut reader = MockReader::new(tokenizer);
            reader.max_tokens = profile.max_tokens;
            reader.window_max_tokens = Some(profile.window_max_tokens);
            reader.window_overlap_tokens = Some(profile.window_overlap_tokens);

            let max_observed;
            let mut reports = Vec::new();
            {
                let mut ats = LocalAts::new(reader, Policy::Strict).unwrap();
                for pol_v in case["policies"].as_array().unwrap() {
                    let pol_str = pol_v.as_str().unwrap();
                    let pol = parse_policy(pol_str);
                    let report = ats
                        .audit(
                            &resume_s,
                            &job_s,
                            EVALUATION,
                            AuditOptions {
                                policy: Some(pol),
                                ..AuditOptions::default()
                            },
                        )
                        .unwrap();
                    assert_eq!(report.document_diagnostics.window_count, windows.len());
                    assert_eq!(report.document_diagnostics.jd_tokens, max_batch);
                    let findings: Vec<Value> = report
                        .findings
                        .iter()
                        .map(|f| {
                            let ev: Vec<[usize; 2]> = f
                                .evidence_spans
                                .iter()
                                .map(|e| [e.char_start, e.char_end])
                                .collect();
                            json!({
                                "reqId": f.req_id,
                                "textSha256": sha256_hex(f.text.as_bytes()),
                                "necessity": f.necessity,
                                "label": f.label,
                                "probabilities": f.probabilities,
                                "evidence": ev,
                                "trace": f.trace,
                            })
                        })
                        .collect();
                    reports.push(json!({
                        "policy": pol_str,
                        "score": report.score,
                        "coverageComplete": report.document_diagnostics.coverage_complete,
                        "findings": findings,
                    }));
                }
                // Check max observed input via running a fresh mock or expose? Let's verify exact max input:
                // Actually let's reconstruct from batches & windows or use interior tracking!
                let _ = &mut ats;
            }
            // Also verify maxObservedInput directly with a tiny tracking reader wrapper
            {
                let mut tracker =
                    MockReader::new(ByteLevelBpeTokenizer::from_json_value(tok_cfg).unwrap());
                tracker.max_tokens = profile.max_tokens;
                tracker.window_max_tokens = Some(profile.window_max_tokens);
                tracker.window_overlap_tokens = Some(profile.window_overlap_tokens);
                let _ = localats::audit_resume(
                    &mut tracker,
                    &resume_s,
                    &job_s,
                    EVALUATION,
                    Policy::Strict,
                    AuditOptions::default(),
                )
                .unwrap();
                max_observed = tracker
                    .calls
                    .iter()
                    .map(|c| c.input_ids.len())
                    .max()
                    .unwrap_or(0);
            }
            json!({
                "jobTokens": job_tokens.len(),
                "jobLimit": job_limit,
                "batches": batches,
                "capacity": capacity,
                "resumeTokens": resume_tokens.len(),
                "windows": wire_json_spans(serde_json::to_value(&windows).unwrap(), &utf16_offsets(&resume_s)),
                "maxObservedInput": max_observed,
                "reports": reports,
            })
        }
        "audit" => {
            let mut reader = MockReader::new(tokenizer);
            if let Some(opts) = case.get("reader").and_then(Value::as_object) {
                if let Some(arr) = opts.get("supportLogits").and_then(Value::as_array) {
                    reader.support_logits = [
                        arr[0].as_f64().unwrap(),
                        arr[1].as_f64().unwrap(),
                        arr[2].as_f64().unwrap(),
                        arr[3].as_f64().unwrap(),
                    ];
                }
                reader.null_mode = opts
                    .get("evidenceNullMode")
                    .and_then(Value::as_str)
                    .map(String::from);
                reader.null_logit = opts.get("nullLogit").and_then(Value::as_f64);
                reader.null_probability = opts.get("nullProbability").and_then(Value::as_f64);
            }
            let mut ats = LocalAts::new(reader, Policy::Strict).unwrap();
            let report = ats
                .audit(resume, job, EVALUATION, AuditOptions::default())
                .unwrap();
            serde_json::to_value(report).unwrap()
        }
        other => panic!("Unknown fixture operation {other}"),
    }
}

#[test]
fn embedded_data_matches_frozen_spec_and_single_source_of_truth() {
    let fixture_path = fixtures_dir().join("multi_window_parity.golden.json");
    let fixture: Value = serde_json::from_str(&fs::read_to_string(&fixture_path).unwrap()).unwrap();
    let runtime_router: Value = serde_json::from_str(embedded_router_data_json()).unwrap();
    assert_eq!(runtime_router, fixture["routerData"]);

    let packages_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf();
    let py_router: Value = serde_json::from_str(
        &fs::read_to_string(packages_dir.join("sdk-py/localats/router-data.json")).unwrap(),
    )
    .unwrap();
    let ts_router: Value = serde_json::from_str(
        &fs::read_to_string(packages_dir.join("sdk-ts/src/catalog/router-data.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(runtime_router, py_router);
    assert_eq!(runtime_router, ts_router);

    // Ensure duplicate tech-skills.json copies stay deleted; sdk-rs is the single canonical source.
    assert!(
        !packages_dir.join("sdk-py/localats/tech-skills.json").exists(),
        "duplicate sdk-py tech-skills.json must not exist"
    );
    assert!(
        !packages_dir.join("sdk-ts/src/structure/tech-skills.json").exists(),
        "duplicate sdk-ts tech-skills.json must not exist"
    );
    let defs: Vec<localats::structure::tech_skills::TechSkillDef> =
        serde_json::from_str(embedded_tech_skills_json()).unwrap();
    let stats = localats::structure::tech_skills::validate_implication_graph(&defs).unwrap();
    assert!(stats.skills > 100);
}

#[test]
fn all_twelve_golden_conformance_fixtures_pass() {
    let dir = fixtures_dir();
    let mut paths: Vec<PathBuf> = fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".golden.json"))
        })
        .collect();
    paths.sort();
    assert_eq!(
        paths.len(),
        12,
        "Expected exactly 12 golden conformance fixtures"
    );
    const EXPECTED_FIXTURE_SHA256: [(&str, &str); 12] = [
        (
            "bpe_tokenizer.golden.json",
            "ad0f93a6eeb70a66298e453e1d866b088c81d46e1eea0a8979abbbc817769bc5",
        ),
        (
            "date_timeline.golden.json",
            "4877e6f7ec32aa8007e07d527bde4d8be5c5ba124a96511880d47fa4f5dc1696",
        ),
        (
            "guardrails_fusion.golden.json",
            "63a3097e9380e97a5340e5f1c655e67d5c94e15834aa4e1e02d06a3f3d49fac5",
        ),
        (
            "implied_skill_rescue.golden.json",
            "bf8659954145008bd6cdabec31e94e137ca5bd7ac088242c172b2c8b70b475ea",
        ),
        (
            "jd_copy_guard.golden.json",
            "196df69128648eb390f7013c185d92212260fd0bf1888e262d9873d11c37576b",
        ),
        (
            "jd_requirements.golden.json",
            "c55641d22384eaeae675ea90a117fbf53bc6fb983e4eb7f2994cb70ca76ebe4d",
        ),
        (
            "multi_window_parity.golden.json",
            "f8ad9f8eca3a6e49b675137103e00d1c770a0bb55b8e58e29c3254a625d6632c",
        ),
        (
            "normalization.golden.json",
            "e8a7d467453b859c6b1c9d62cd0923954e5c050c9c0514a80d83d2e0b1fa9b91",
        ),
        (
            "null_evidence_pipeline.golden.json",
            "d766035a6ae39c482a2092da2ac82d84bba26a60d7d5688955408f9b03208b1b",
        ),
        (
            "requirement_dedup.golden.json",
            "0ad8d61e80f7af0a30630ea8faff16d2d61970600fe150bf38fb9360bbd890b6",
        ),
        (
            "scoring_windowing.golden.json",
            "db1acd379cc38822cd6c6f52f82cd32278a63d4466c52b70ced74b8a803acb27",
        ),
        (
            "tech_implications.golden.json",
            "fa3422367c2fd6ecef130d1acb6fef3732502e94e755ab2626dc23b7d52f4100",
        ),
    ];

    let mut total_cases = 0usize;
    for (idx, path) in paths.iter().enumerate() {
        let filename = path.file_name().unwrap().to_string_lossy().to_string();
        let (exp_name, exp_hash) = EXPECTED_FIXTURE_SHA256[idx];
        assert_eq!(filename, exp_name, "Unexpected fixture ordering");
        let raw_bytes = fs::read(path).unwrap();
        let actual_hash = localats::pack::sha256_hex(&raw_bytes);
        assert_eq!(
            actual_hash, exp_hash,
            "Golden fixture SHA-256 mismatch for {filename}"
        );
        let data: Value = serde_json::from_slice(&raw_bytes).unwrap();
        assert_eq!(
            data["schemaVersion"].as_str(),
            Some("localats.conformance.v1"),
            "Unexpected fixture schema in {filename}"
        );
        for case in data["cases"].as_array().unwrap() {
            let case_id = case["id"].as_str().unwrap();
            let actual = canonicalize_value(run_case(case, &data));
            let expected = canonicalize_value(case["expected"].clone());
            assert_eq!(
                actual, expected,
                "Conformance mismatch in {filename} :: {case_id}"
            );
            total_cases += 1;
        }
    }
    assert_eq!(
        total_cases, 344,
        "Expected exact 344 conformance cases across 12 fixtures, ran {total_cases}"
    );
}

#[test]
fn colonless_heading_regression() {
    let job = "Designing: Build reliable services. Your experience will be leveraged \
               to design systems. You will contribute to architecture.";
    assert!(resolve_requirements(job, &[]).is_empty());
}
