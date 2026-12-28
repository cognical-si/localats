//! Coverage scoring and Strong Match / Not Strong Match verdict computation.

use crate::guardrails::tenure_guard::alternative;
use crate::types::{DurationInfo, Label, MandatoryGap, Necessity, Policy, Score, Verdict};

/// Canonical necessity weights used by [`score_coverage`] and [`requirement_points`].
pub const NECESSITY_WEIGHTS: [(Necessity, u32); 2] =
    [(Necessity::Required, 2), (Necessity::Preferred, 1)];

/// Return the canonical point weight for a requirement [`Necessity`].
#[must_use]
pub const fn necessity_weight(necessity: Necessity) -> u32 {
    match necessity {
        Necessity::Required => 2,
        Necessity::Preferred => 1,
    }
}

/// Return `(earned, max)` points for a single finding under `policy`.
#[must_use]
pub fn requirement_points(
    necessity: Necessity,
    label: Label,
    text: &str,
    has_duration: bool,
    policy: Policy,
) -> (f64, u32) {
    let weight = necessity_weight(necessity);
    let threshold = has_duration && !alternative(text);
    let earned = if label == Label::Supported {
        f64::from(weight)
    } else if label == Label::Partial && (!threshold || policy == Policy::Balanced) {
        f64::from(weight) * 0.5
    } else {
        0.0
    };
    (earned, weight)
}

/// Minimal per-finding projection required by [`score_coverage`].
#[derive(Debug, Clone)]
pub struct ScoreFindingInput<'a> {
    pub req_id: &'a str,
    pub text: &'a str,
    pub necessity: Necessity,
    pub label: Label,
    pub duration: Option<&'a DurationInfo>,
}

/// Coverage completeness flags fed into [`score_coverage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoverageStatus {
    pub coverage_complete: bool,
    pub omitted_mandatory_count: usize,
}

impl Default for CoverageStatus {
    fn default() -> Self {
        Self {
            coverage_complete: true,
            omitted_mandatory_count: 0,
        }
    }
}

/// Compute weighted match score (`0..=100`), mandatory gaps, and verdict under `policy`.
#[must_use]
pub fn score_coverage(
    findings: &[ScoreFindingInput<'_>],
    policy: Policy,
    coverage: Option<CoverageStatus>,
) -> Score {
    let mut earned = 0.0_f64;
    let mut possible = 0u32;
    let mut required_supported = 0u32;
    let mut required_total = 0u32;
    let mut preferred_supported = 0u32;
    let mut preferred_total = 0u32;
    let mut gaps = Vec::new();

    for row in findings {
        let required = row.necessity == Necessity::Required;
        let weight = if required { 2u32 } else { 1u32 };
        let supported = row.label == Label::Supported;
        let threshold = row.duration.is_some() && !alternative(row.text);
        possible += weight;
        if supported {
            earned += f64::from(weight);
        } else if row.label == Label::Partial && (!threshold || policy == Policy::Balanced) {
            earned += f64::from(weight) * 0.5;
        }
        if required {
            required_total += 1;
            if supported {
                required_supported += 1;
            } else {
                gaps.push(MandatoryGap {
                    req_id: row.req_id.to_string(),
                    label: row.label,
                    reason: if threshold {
                        "duration_threshold".to_string()
                    } else {
                        "required_gap".to_string()
                    },
                });
            }
        } else {
            preferred_total += 1;
            if supported {
                preferred_supported += 1;
            }
        }
    }

    let match_score = if possible > 0 {
        ((100.0 * earned / f64::from(possible) + 0.5).floor() as i64).clamp(0, 100) as u32
    } else {
        0
    };
    let cov = coverage.unwrap_or_default();
    let coverage_complete = cov.coverage_complete && cov.omitted_mandatory_count == 0;
    let threshold_score = match policy {
        Policy::Strict => 80,
        Policy::Balanced => 75,
    };
    let gaps_ok = match policy {
        Policy::Strict => gaps.is_empty(),
        Policy::Balanced => gaps.iter().all(|g| g.label == Label::Partial),
    };
    let strong = coverage_complete && match_score >= threshold_score && gaps_ok;

    Score {
        match_score,
        verdict: if strong {
            Verdict::StrongMatch
        } else {
            Verdict::NotStrongMatch
        },
        earned_points: earned,
        max_points: possible,
        required_supported,
        required_total,
        preferred_supported,
        preferred_total,
        mandatory_gaps: gaps,
    }
}
