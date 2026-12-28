//! Sentence- and line-aware sliding window planner for long resumes.

use std::collections::HashSet;
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::error::{LocalAtsError, Result};
use crate::text::TextIndex;
use crate::tokenizer::Token;

static BOUNDARY_TOKEN_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\n+|[.!?]").unwrap());

/// Planned resume token window with internal char offsets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResumeWindow {
    pub token_start: usize,
    pub token_end: usize,
    pub char_start: usize,
    pub char_end: usize,
}

/// Partition `tokens` into overlapping windows bounded by `capacity`, sentence/line boundaries,
/// and an optional incremental `max_windows` cap enforced BEFORE allocating excess windows.
pub fn plan_windows_bounded(
    text: &str,
    tokens: &[Token],
    capacity: usize,
    overlap: usize,
    max_windows: Option<usize>,
) -> Result<Vec<ResumeWindow>> {
    if capacity < 1 {
        return Err(LocalAtsError::InvalidInput(
            "Resume token capacity must be positive".into(),
        ));
    }
    let tindex = TextIndex::new(text);
    let mut ends: HashSet<usize> = HashSet::new();
    let mut cursor = 0usize;

    for m in BOUNDARY_TOKEN_RE.find_iter(text) {
        let s = m.as_str();
        if s.len() == 1 && matches!(s.as_bytes()[0], b'.' | b'!' | b'?') {
            let after = &text[m.end()..];
            if !after.is_empty() && !after.chars().next().is_some_and(char::is_whitespace) {
                continue;
            }
        }
        let match_end_char = tindex.byte_to_char(m.end());
        while cursor < tokens.len() && tokens[cursor].end <= match_end_char {
            cursor += 1;
        }
        if cursor > 0 {
            ends.insert(cursor);
        }
    }

    let mut windows = Vec::new();
    let mut start = 0usize;
    let mut prev_end = 0usize;
    while start < tokens.len() {
        if let Some(max_w) = max_windows {
            if windows.len() >= max_w {
                return Err(LocalAtsError::LimitExceeded(
                    "Resume exceeds maximum inference window budget".into(),
                ));
            }
        }
        let limit = tokens.len().min(start + capacity);
        let mut end = limit;
        if limit < tokens.len() {
            while end > prev_end && end > start && !ends.contains(&end) {
                end -= 1;
            }
            if end <= prev_end || end == start {
                end = limit;
            }
        }
        windows.push(ResumeWindow {
            token_start: start,
            token_end: end,
            char_start: tokens[start].start,
            char_end: tokens[end - 1].end,
        });
        prev_end = end;
        if end == tokens.len() {
            break;
        }
        let step_overlap = overlap.min(capacity / 2);
        let earliest = (start + 1).max(end.saturating_sub(step_overlap));
        let mut next_start = earliest;
        while next_start < end && !ends.contains(&next_start) {
            next_start += 1;
        }
        start = if next_start < end {
            next_start
        } else {
            earliest
        };
        if start >= end {
            start = end;
        }
    }
    Ok(windows)
}

/// Partition `tokens` into overlapping windows bounded by `capacity` and sentence/line boundaries.
pub fn plan_windows(
    text: &str,
    tokens: &[Token],
    capacity: usize,
    overlap: usize,
) -> Result<Vec<ResumeWindow>> {
    plan_windows_bounded(text, tokens, capacity, overlap, None)
}
