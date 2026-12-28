//! Temperature scaling, class-bias calibration, softmax, and entropy-based confidence.

use crate::error::{LocalAtsError, Result};
use crate::types::{Calibration, Confidence, Label, Probabilities, LABELS};

/// Calibrated single-window support classification output.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibratedPrediction {
    pub label: Label,
    pub probabilities: Probabilities,
    pub entropy: f64,
    pub confidence: Confidence,
}

/// Numerically stable softmax over finite logits.
pub fn softmax(values: &[f64]) -> Result<Vec<f64>> {
    if values.is_empty() {
        return Ok(Vec::new());
    }
    if !values.iter().all(|v| v.is_finite()) {
        return Err(LocalAtsError::InvalidReaderOutput(
            "Reader returned non-finite logits".into(),
        ));
    }
    let peak = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut exps = Vec::with_capacity(values.len());
    let mut total = 0.0_f64;
    for &v in values {
        let e = (v - peak).exp();
        exps.push(e);
        total += e;
    }
    if !total.is_finite() || total <= 0.0 {
        return Err(LocalAtsError::InvalidReaderOutput(
            "Reader returned non-finite logits".into(),
        ));
    }
    Ok(exps.into_iter().map(|e| e / total).collect())
}

/// Calibrate four support logits using temperature scaling and per-class bias.
pub fn calibrate(logits: &[f64], calibration: &Calibration) -> Result<CalibratedPrediction> {
    if logits.len() != LABELS.len() {
        return Err(LocalAtsError::InvalidReaderOutput(
            "Reader must return four support logits per requirement".into(),
        ));
    }
    if !calibration.temperature.is_finite() || calibration.temperature <= 0.0 {
        return Err(LocalAtsError::InvalidManifest(
            "Calibration temperature must be positive and finite".into(),
        ));
    }
    if !calibration.class_bias.iter().all(|v| v.is_finite()) {
        return Err(LocalAtsError::InvalidManifest(
            "Calibration classBias values must be finite".into(),
        ));
    }
    let adjusted: Vec<f64> = logits
        .iter()
        .zip(calibration.class_bias.iter())
        .map(|(&value, &bias)| value / calibration.temperature + bias)
        .collect();
    let probs = softmax(&adjusted)?;
    let mut entropy = 0.0_f64;
    for &prob in &probs {
        if prob > 0.0 {
            entropy -= prob * prob.ln();
        }
    }
    entropy /= (probs.len() as f64).ln();
    let entropy = entropy.clamp(0.0, 1.0);
    let confidence = if entropy <= 0.35 {
        Confidence::High
    } else if entropy <= 0.7 {
        Confidence::Medium
    } else {
        Confidence::Low
    };
    let mut best_idx = 0usize;
    let mut best_p = probs[0];
    for (idx, &p) in probs.iter().enumerate().skip(1) {
        if p > best_p {
            best_p = p;
            best_idx = idx;
        }
    }
    Ok(CalibratedPrediction {
        label: LABELS[best_idx],
        probabilities: Probabilities {
            supported: probs[0],
            partial: probs[1],
            not_evidenced: probs[2],
            contradicted: probs[3],
        },
        entropy,
        confidence,
    })
}
