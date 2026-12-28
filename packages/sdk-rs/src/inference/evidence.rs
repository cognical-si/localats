//! Evidence span projection, long-line segmentation, null-evidence gating, and multi-window merging.

use std::collections::HashSet;
use std::sync::LazyLock;

use regex::Regex;

use crate::error::{LocalAtsError, Result};
use crate::inference::calibration::softmax;
use crate::structure::tech_skills::match_tech_skills;
use crate::text::TextIndex;
use crate::tokenizer::Token;
use crate::types::{Confidence, EvidenceSource, EvidenceSpan, Label, Probabilities};

/// Minimum non-null resume evidence mass required to project citations under null-slot models.
pub const EVIDENCE_MASS_THRESHOLD: f64 = 0.5;

const LONG_LINE_THRESHOLD: usize = 320;

static LONG_LINE_SPLIT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[.!?](?P<ws>\s+)|(?P<bul>\s+[•●▪]\s+)").unwrap());

/// Projected evidence span carrying its internal `neural_rank` (`mass + peak`) for selection.
#[derive(Debug, Clone, PartialEq)]
pub struct RankedEvidenceSpan {
    pub span: EvidenceSpan,
    pub neural_rank: f64,
}

/// Detailed result of [`project_evidence_details`].
#[derive(Debug, Clone, PartialEq)]
pub struct EvidenceProjection {
    pub spans: Vec<RankedEvidenceSpan>,
    pub null_probability: f64,
    pub resume_mass: f64,
    pub has_null_slot: bool,
}

/// Per-window prediction input to [`merge_predictions`].
#[derive(Debug, Clone, PartialEq)]
pub struct WindowPrediction {
    pub label: Label,
    pub probabilities: Probabilities,
    pub entropy: f64,
    pub confidence: Confidence,
    pub evidence: Vec<RankedEvidenceSpan>,
    pub null_evidence_probability: Option<f64>,
}

/// Merged cross-window prediction.
#[derive(Debug, Clone, PartialEq)]
pub struct MergedPrediction {
    pub label: Label,
    pub probabilities: Probabilities,
    pub entropy: f64,
    pub confidence: Confidence,
    pub evidence_spans: Vec<EvidenceSpan>,
}

/// Compute absolute `(char_start, char_end)` segments for a single line.
///
/// Normal lines (`<= 320` chars) return a single whole-line span; unwrapped long lines
/// split on sentence terminators and inline bullet separators.
#[must_use]
pub fn line_segments(
    text: &str,
    tindex: &TextIndex,
    content_start: usize,
    content_end: usize,
) -> Vec<(usize, usize)> {
    if content_end.saturating_sub(content_start) <= LONG_LINE_THRESHOLD {
        return vec![(content_start, content_end)];
    }
    let content = tindex.slice(text, content_start, content_end);
    let cindex = TextIndex::new(content);
    let mut segments = Vec::new();
    let mut prev_byte = 0usize;

    for cap in LONG_LINE_SPLIT_RE.captures_iter(content) {
        let (sep_start, sep_end) = if let Some(ws) = cap.name("ws") {
            // Preserve the sentence punctuation on the left segment (exact `(?<=[.!?])\s+` parity)
            (ws.start(), ws.end())
        } else {
            let bul = cap.name("bul").unwrap();
            (bul.start(), bul.end())
        };
        let seg = &content[prev_byte..sep_start];
        if !seg.trim().is_empty() {
            let lead_bytes = seg.len() - seg.trim_start().len();
            let rtrimmed_len = seg.trim_end().len();
            let s = content_start + cindex.byte_to_char(prev_byte + lead_bytes);
            let e = content_start + cindex.byte_to_char(prev_byte + rtrimmed_len);
            segments.push((s, e));
        }
        prev_byte = sep_end;
    }
    let tail = &content[prev_byte..];
    if !tail.trim().is_empty() {
        let lead_bytes = tail.len() - tail.trim_start().len();
        let rtrimmed_len = tail.trim_end().len();
        let s = content_start + cindex.byte_to_char(prev_byte + lead_bytes);
        let e = content_start + cindex.byte_to_char(prev_byte + rtrimmed_len);
        segments.push((s, e));
    }
    if segments.is_empty() {
        vec![(content_start, content_end)]
    } else {
        segments
    }
}

/// Project token weights onto line/sentence spans sorted by descending `neural_rank`.
#[must_use]
pub fn project_spans(text: &str, tokens: &[Token], weights: &[f64]) -> Vec<RankedEvidenceSpan> {
    if tokens.is_empty() || weights.len() < tokens.len() {
        return Vec::new();
    }
    let tindex = TextIndex::new(text);
    let first_tok_start = tokens[0].start;
    let last_tok_end = tokens[tokens.len() - 1].end;
    let mut evidence: Vec<RankedEvidenceSpan> = Vec::new();
    let mut cursor = 0usize;
    let mut char_offset = 0usize;

    for (line_idx, raw) in text.split('\n').enumerate() {
        let line_no = line_idx + 1;
        let lead_bytes = raw.len() - raw.trim_start().len();
        let lead_chars = raw[..lead_bytes].chars().count();
        let rtrim_chars = raw.trim_end().chars().count();
        let content_start = char_offset + lead_chars;
        let content_end = char_offset + rtrim_chars;
        char_offset += raw.chars().count() + 1;

        for (seg_start, seg_end) in line_segments(text, &tindex, content_start, content_end) {
            let start = first_tok_start.max(seg_start);
            let end = last_tok_end.min(seg_end);
            if end <= start {
                continue;
            }
            while cursor < tokens.len() && tokens[cursor].end <= start {
                cursor += 1;
            }
            let mut mass = 0.0_f64;
            let mut peak = 0.0_f64;
            let mut i = cursor;
            while i < tokens.len() && tokens[i].start < end {
                if tokens[i].end > tokens[i].start {
                    mass += weights[i];
                    if weights[i] > peak {
                        peak = weights[i];
                    }
                }
                i += 1;
            }
            if mass > 0.0 {
                evidence.push(RankedEvidenceSpan {
                    span: EvidenceSpan {
                        quote: tindex.slice(text, start, end).to_string(),
                        char_start: start,
                        char_end: end,
                        line_number: line_no,
                        attention_mass: mass.min(1.0),
                        source: EvidenceSource::Neural,
                    },
                    neural_rank: mass + peak,
                });
            }
        }
    }

    evidence.sort_by(|a, b| b.neural_rank.total_cmp(&a.neural_rank));
    evidence
}

fn validate_null_probability(probability: f64) -> Result<f64> {
    if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
        return Err(LocalAtsError::InvalidReaderOutput(
            "Reader returned invalid null evidence probability".into(),
        ));
    }
    Ok(probability)
}

/// Project token evidence logits with optional explicit null-evidence logit or probability.
pub fn project_evidence_details(
    text: &str,
    tokens: &[Token],
    logits: &[f64],
    mut null_logit: Option<f64>,
    null_probability: Option<f64>,
) -> Result<EvidenceProjection> {
    let mut resume_logits = logits;
    if null_logit.is_none() && null_probability.is_none() && logits.len() == tokens.len() + 1 {
        resume_logits = &logits[..tokens.len()];
        null_logit = Some(logits[tokens.len()]);
    }
    if tokens.len() != resume_logits.len() {
        return Err(LocalAtsError::InvalidReaderOutput(
            "Evidence logits do not align with resume tokens".into(),
        ));
    }
    let has_null_slot = null_logit.is_some() || null_probability.is_some();
    if tokens.is_empty() {
        let null_prob = if let Some(nl) = null_logit {
            if !nl.is_finite() {
                return Err(LocalAtsError::InvalidReaderOutput(
                    "Reader returned non-finite logits".into(),
                ));
            }
            1.0
        } else if let Some(np) = null_probability {
            validate_null_probability(np)?
        } else {
            0.0
        };
        return Ok(EvidenceProjection {
            spans: Vec::new(),
            null_probability: null_prob,
            resume_mass: if has_null_slot { 1.0 - null_prob } else { 1.0 },
            has_null_slot,
        });
    }

    if let Some(nl) = null_logit {
        if !nl.is_finite() || !resume_logits.iter().all(|v| v.is_finite()) {
            return Err(LocalAtsError::InvalidReaderOutput(
                "Reader returned non-finite logits".into(),
            ));
        }
        let mut values = Vec::with_capacity(resume_logits.len() + 1);
        values.extend_from_slice(resume_logits);
        values.push(nl);
        let peak = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut exps = Vec::with_capacity(values.len());
        let mut total = 0.0_f64;
        for v in values {
            let e = (v - peak).exp();
            exps.push(e);
            total += e;
        }
        let null_prob = exps[exps.len() - 1] / total;
        let weights: Vec<f64> = exps[..exps.len() - 1].iter().map(|e| e / total).collect();
        let resume_mass: f64 = weights.iter().sum();
        let spans = if resume_mass < EVIDENCE_MASS_THRESHOLD {
            Vec::new()
        } else {
            project_spans(text, tokens, &weights)
        };
        return Ok(EvidenceProjection {
            spans,
            null_probability: null_prob,
            resume_mass,
            has_null_slot: true,
        });
    }

    if let Some(np) = null_probability {
        let null_prob = validate_null_probability(np)?;
        let resume_mass = 1.0 - null_prob;
        let weights: Vec<f64> = softmax(resume_logits)?
            .into_iter()
            .map(|w| w * resume_mass)
            .collect();
        let spans = if resume_mass < EVIDENCE_MASS_THRESHOLD {
            Vec::new()
        } else {
            project_spans(text, tokens, &weights)
        };
        return Ok(EvidenceProjection {
            spans,
            null_probability: null_prob,
            resume_mass,
            has_null_slot: true,
        });
    }

    let weights = softmax(resume_logits)?;
    Ok(EvidenceProjection {
        spans: project_spans(text, tokens, &weights),
        null_probability: 0.0,
        resume_mass: 1.0,
        has_null_slot: false,
    })
}

/// Convenience wrapper returning projected [`RankedEvidenceSpan`]s directly.
pub fn project_evidence(
    text: &str,
    tokens: &[Token],
    logits: &[f64],
    null_logit: Option<f64>,
    null_probability: Option<f64>,
) -> Result<Vec<RankedEvidenceSpan>> {
    if tokens.len() != logits.len()
        && !(logits.len() == tokens.len() + 1 && null_logit.is_none() && null_probability.is_none())
    {
        return Err(LocalAtsError::InvalidReaderOutput(
            "Evidence logits do not align with resume tokens".into(),
        ));
    }
    if tokens.is_empty() {
        return Ok(Vec::new());
    }
    Ok(project_evidence_details(text, tokens, logits, null_logit, null_probability)?.spans)
}

/// Select up to 3 non-overlapping evidence spans prioritizing rank and uncovered required skills.
#[must_use]
pub fn select_evidence(spans: &[RankedEvidenceSpan], skill_ids: &[String]) -> Vec<EvidenceSpan> {
    if spans.is_empty() {
        return Vec::new();
    }
    let mut ordered: Vec<&RankedEvidenceSpan> = spans.iter().collect();
    ordered.sort_by(|a, b| b.neural_rank.total_cmp(&a.neural_rank));
    let top_mass = ordered[0].span.attention_mass;
    let skill_set: HashSet<&str> = skill_ids.iter().map(String::as_str).collect();
    let mut selected: Vec<EvidenceSpan> = Vec::new();
    let mut covered: HashSet<String> = HashSet::new();

    for entry in ordered {
        let span = &entry.span;
        if selected
            .iter()
            .any(|row| row.char_start < span.char_end && span.char_start < row.char_end)
        {
            continue;
        }
        let ids: HashSet<String> = match_tech_skills(&span.quote)
            .into_iter()
            .filter(|m| skill_set.contains(m.id.as_str()))
            .map(|m| m.id)
            .collect();
        let adds_new_skill = ids.iter().any(|id| !covered.contains(id));
        if span.attention_mass < top_mass * 0.25 && !adds_new_skill {
            continue;
        }
        selected.push(span.clone());
        covered.extend(ids);
        if selected.len() == 3 {
            break;
        }
    }
    selected
}

/// Merge multi-window predictions with precedence, grounding checks, and null-dominance suppression.
pub fn merge_predictions(
    predictions: &[WindowPrediction],
    skill_ids: &[String],
) -> Result<MergedPrediction> {
    if predictions.is_empty() {
        return Err(LocalAtsError::InvalidInput(
            "No window predictions to merge".into(),
        ));
    }

    let is_grounded = |row: &WindowPrediction| -> bool {
        !row.evidence.is_empty()
            || row
                .null_evidence_probability
                .is_none_or(|p| p <= EVIDENCE_MASS_THRESHOLD)
    };

    fn best_of<'a>(rows: &[&'a WindowPrediction], label: Label) -> Option<&'a WindowPrediction> {
        let mut best: Option<&'a WindowPrediction> = None;
        for &row in rows {
            if best.is_none_or(|b| row.probabilities.get(label) > b.probabilities.get(label)) {
                best = Some(row);
            }
        }
        best
    }

    let contradicted_rows: Vec<&WindowPrediction> = predictions
        .iter()
        .filter(|r| r.label == Label::Contradicted)
        .collect();
    let supported_rows: Vec<&WindowPrediction> = predictions
        .iter()
        .filter(|r| r.label == Label::Supported)
        .collect();
    let partial_rows: Vec<&WindowPrediction> = predictions
        .iter()
        .filter(|r| r.label == Label::Partial)
        .collect();
    let not_evidenced_rows: Vec<&WindowPrediction> = predictions
        .iter()
        .filter(|r| r.label == Label::NotEvidenced)
        .collect();

    let grounded_supported: Vec<&WindowPrediction> = supported_rows
        .iter()
        .copied()
        .filter(|r| is_grounded(r))
        .collect();
    let grounded_partial: Vec<&WindowPrediction> = partial_rows
        .iter()
        .copied()
        .filter(|r| is_grounded(r))
        .collect();

    let contradicted = best_of(&contradicted_rows, Label::Contradicted);
    let effective_supported = best_of(&grounded_supported, Label::Supported);
    let effective_partial = best_of(&grounded_partial, Label::Partial);
    let not_evidenced = best_of(&not_evidenced_rows, Label::NotEvidenced);
    let supported = best_of(&supported_rows, Label::Supported);
    let partial = best_of(&partial_rows, Label::Partial);

    let mut chosen_label_override: Option<Label> = None;
    let mut winner: Option<&WindowPrediction> = None;

    if let Some(c) = contradicted {
        let p_contra = c.probabilities.contradicted;
        let overridden_by_supported = p_contra < 0.5
            && effective_supported.is_some_and(|es| es.probabilities.supported > p_contra);
        if !overridden_by_supported {
            winner = Some(c);
        }
    }
    if winner.is_none() {
        if let Some(es) = effective_supported {
            if let Some(ep) = effective_partial {
                let p_sup = es.probabilities.supported;
                let p_part = es.probabilities.partial;
                winner = Some(if p_sup >= 0.50 || p_sup - p_part >= 0.05 {
                    es
                } else {
                    ep
                });
            } else {
                winner = Some(es);
            }
        } else if let Some(ep) = effective_partial {
            winner = Some(ep);
        } else if supported.is_some() || partial.is_some() {
            if let Some(ne) = not_evidenced {
                winner = Some(ne);
            } else {
                winner = supported.or(partial);
                chosen_label_override = Some(Label::NotEvidenced);
            }
        } else {
            winner = Some(not_evidenced.unwrap_or(&predictions[0]));
        }
    }

    let win = winner.unwrap();
    let mut label = chosen_label_override.unwrap_or(win.label);

    let all_refs: Vec<&WindowPrediction> = predictions.iter().collect();
    let mut evidence_spans: Vec<EvidenceSpan>;
    let check_rows: Vec<&WindowPrediction>;

    if label == Label::NotEvidenced {
        evidence_spans = Vec::new();
        check_rows = all_refs;
    } else if label == Label::Supported {
        let sup_spans: Vec<RankedEvidenceSpan> = grounded_supported
            .iter()
            .flat_map(|row| row.evidence.iter().cloned())
            .collect();
        let primary_spans = select_evidence(&sup_spans, skill_ids);
        if !primary_spans.is_empty() {
            evidence_spans = primary_spans;
            if evidence_spans.len() < 3 && !grounded_partial.is_empty() {
                let part_spans: Vec<RankedEvidenceSpan> = grounded_partial
                    .iter()
                    .flat_map(|row| row.evidence.iter().cloned())
                    .collect();
                for span in select_evidence(&part_spans, skill_ids) {
                    if evidence_spans.len() == 3 {
                        break;
                    }
                    if evidence_spans
                        .iter()
                        .any(|row| row.char_start < span.char_end && span.char_start < row.char_end)
                    {
                        continue;
                    }
                    evidence_spans.push(span);
                }
            }
            check_rows = grounded_supported;
        } else if grounded_supported
            .iter()
            .any(|row| row.null_evidence_probability.is_some())
        {
            evidence_spans = Vec::new();
            check_rows = grounded_supported;
        } else {
            let mut combined = grounded_supported;
            combined.extend(grounded_partial);
            let comb_spans: Vec<RankedEvidenceSpan> = combined
                .iter()
                .flat_map(|row| row.evidence.iter().cloned())
                .collect();
            evidence_spans = select_evidence(&comb_spans, skill_ids);
            check_rows = combined;
        }
    } else {
        let claim_rows: Vec<&WindowPrediction> = predictions
            .iter()
            .filter(|row| row.label == label && is_grounded(row))
            .collect();
        let claim_spans: Vec<RankedEvidenceSpan> = claim_rows
            .iter()
            .flat_map(|row| row.evidence.iter().cloned())
            .collect();
        evidence_spans = select_evidence(&claim_spans, skill_ids);
        check_rows = if claim_rows.is_empty() {
            all_refs
        } else {
            claim_rows
        };
    }

    let has_null_signal = check_rows
        .iter()
        .any(|row| row.null_evidence_probability.is_some());
    if has_null_signal {
        let grounded = check_rows.iter().any(|row| {
            !row.evidence.is_empty()
                || row
                    .null_evidence_probability
                    .is_some_and(|p| p <= EVIDENCE_MASS_THRESHOLD)
        });
        let null_dominant = check_rows.iter().all(|row| {
            row.null_evidence_probability
                .is_some_and(|p| p > EVIDENCE_MASS_THRESHOLD)
        });
        if matches!(label, Label::Supported | Label::Partial) && !grounded && null_dominant {
            label = Label::NotEvidenced;
            evidence_spans.clear();
        }
    }

    Ok(MergedPrediction {
        label,
        probabilities: win.probabilities,
        entropy: win.entropy,
        confidence: win.confidence,
        evidence_spans,
    })
}
