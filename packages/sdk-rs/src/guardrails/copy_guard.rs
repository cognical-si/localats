//! Deterministic JD verbatim-copy and keyword-stuffing guardrail.
//!
//! Uses phrase deduplication before scanning, strictly incremental O(sum_hit_tokens + H log H)
//! sliding-window coverage maintenance, O(tokens + copied) interval coverage accounting,
//! and fine-grained cooperative cancellation checks.

use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashMap, HashSet};

use unicode_normalization::UnicodeNormalization;

use crate::error::{LocalAtsError, Result};
use crate::normalize::utf16_offsets;
use crate::pipeline::CancellationToken;
use crate::text::{is_unicode_lnm, TextIndex};
use crate::types::{CopiedSpan, CopyAudit, CopyKind, EvidenceSpan, Label, RequirementSpec};

const MAX_STUFFING_HITS: usize = 500_000;
const SORT_CHUNK_SIZE: usize = 4_096;

#[derive(Debug, Clone, Copy)]
struct StuffHit {
    char_start: usize,
    char_end: usize,
    phrase_id: usize,
    tok_start: usize,
    tok_end: usize,
}

fn hit_key(h: &StuffHit) -> (usize, usize, usize) {
    (h.char_start, h.char_end, h.phrase_id)
}

/// Chunked bottom-up merge sort with fine-grained cooperative cancellation checks.
/// Falls back to in-place `sort_unstable_by_key` when `cancel.is_none()` (zero fallible allocation).
fn cancellable_sort_hits(
    hits: &mut Vec<StuffHit>,
    cancel: Option<&CancellationToken>,
) -> Result<()> {
    let n = hits.len();
    if n <= 1 {
        return Ok(());
    }
    if cancel.is_none() {
        hits.sort_unstable_by_key(hit_key);
        return Ok(());
    }
    for chunk in hits.chunks_mut(SORT_CHUNK_SIZE) {
        check_cancel(cancel)?;
        chunk.sort_unstable_by_key(hit_key);
    }
    if n <= SORT_CHUNK_SIZE {
        return Ok(());
    }
    let mut scratch = Vec::new();
    scratch.try_reserve_exact(n).map_err(|_| {
        LocalAtsError::LimitExceeded("Unable to allocate copy-guard sort buffer".into())
    })?;
    let mut width = SORT_CHUNK_SIZE;
    while width < n {
        scratch.clear();
        let mut start = 0usize;
        while start < n {
            check_cancel(cancel)?;
            let mid = (start + width).min(n);
            let end = (start + width * 2).min(n);
            let mut l = start;
            let mut r = mid;
            let mut steps = 0usize;
            while l < mid && r < end {
                if steps & 0x3ff == 0 {
                    check_cancel(cancel)?;
                }
                steps += 1;
                if hit_key(&hits[l]) <= hit_key(&hits[r]) {
                    scratch.push(hits[l]);
                    l += 1;
                } else {
                    scratch.push(hits[r]);
                    r += 1;
                }
            }
            scratch.extend_from_slice(&hits[l..mid]);
            scratch.extend_from_slice(&hits[r..end]);
            start = end;
        }
        std::mem::swap(hits, &mut scratch);
        width *= 2;
    }
    Ok(())
}

/// Lightweight finding view accepted by [`audit_copy`].
#[derive(Debug, Clone)]
pub struct CopyFindingInput<'a> {
    pub req_id: &'a str,
    pub label: Label,
    pub evidence_spans: &'a [EvidenceSpan],
}

#[derive(Debug, Clone)]
struct WordToken {
    normalized: String,
    char_start: usize,
    char_end: usize,
}

fn words(text: &str) -> Vec<WordToken> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut tokens = Vec::new();
    let mut i = 0usize;
    while i < n {
        if !is_unicode_lnm(chars[i]) {
            i += 1;
            continue;
        }
        let start = i;
        i += 1;
        while i < n
            && (is_unicode_lnm(chars[i])
                || (chars[i] == '.' && i + 1 < n && is_unicode_lnm(chars[i + 1])))
        {
            i += 1;
        }
        if i + 1 < n && chars[i] == '+' && chars[i + 1] == '+' {
            i += 2;
        } else if i < n && matches!(chars[i], '+' | '#') {
            i += 1;
        }
        let raw: String = chars[start..i].iter().collect();
        let norm: String = raw.nfc().collect::<String>().to_lowercase();
        tokens.push(WordToken {
            normalized: norm,
            char_start: start,
            char_end: i,
        });
    }
    tokens
}

fn key_of(slice: &[WordToken]) -> String {
    let mut out = String::new();
    for (idx, tok) in slice.iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        out.push_str(&tok.normalized);
    }
    out
}

fn merge_overlap_intervals(
    span_start: usize,
    span_end: usize,
    copied_spans: &[&CopiedSpan],
) -> Vec<(usize, usize)> {
    let mut clipped: Vec<(usize, usize)> = Vec::new();
    for copied in copied_spans {
        let low = span_start.max(copied.char_start);
        let high = span_end.min(copied.char_end);
        if low < high {
            clipped.push((low, high));
        }
    }
    clipped.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (low, high) in clipped {
        if let Some(last) = merged.last_mut() {
            if low <= last.1 {
                last.1 = last.1.max(high);
                continue;
            }
        }
        merged.push((low, high));
    }
    merged
}

fn copied_overlap_chars(span_start: usize, span_end: usize, copied_spans: &[&CopiedSpan]) -> usize {
    merge_overlap_intervals(span_start, span_end, copied_spans)
        .into_iter()
        .map(|(l, h)| h - l)
        .sum()
}

fn non_copied_word_count(span: &EvidenceSpan, copied_spans: &[&CopiedSpan]) -> usize {
    let qindex = TextIndex::new(&span.quote);
    let qlen = qindex.char_len();
    let start = span.char_start;
    let end = span.char_end;
    let mut count = 0usize;
    let mut cursor = start;
    for (low, high) in merge_overlap_intervals(start, end, copied_spans) {
        if low > cursor {
            let s = (cursor - start).min(qlen);
            let e = (low - start).min(qlen);
            count += words(qindex.slice(&span.quote, s, e)).len();
        }
        cursor = cursor.max(high);
    }
    if cursor < end {
        let s = (cursor - start).min(qlen);
        let e = (end - start).min(qlen);
        count += words(qindex.slice(&span.quote, s, e)).len();
    }
    count
}

fn check_cancel(cancel: Option<&CancellationToken>) -> Result<()> {
    if cancel.is_some_and(CancellationToken::is_cancelled) {
        return Err(LocalAtsError::Cancelled);
    }
    Ok(())
}

/// Detect verbatim 8-gram JD echoes and dense keyword-stuffing windows across `resume`,
/// checking `cancel` cooperatively throughout scanning and failing closed with `LimitExceeded`
/// if candidate phrase matches exceed the bounded budget.
pub fn audit_copy_cancellable(
    resume: &str,
    job: &str,
    requirements: &[RequirementSpec],
    findings: &[CopyFindingInput<'_>],
    cancel: Option<&CancellationToken>,
) -> Result<CopyAudit> {
    audit_copy_inner(
        resume,
        job,
        requirements,
        findings,
        cancel,
        Some(MAX_STUFFING_HITS),
    )
}

fn audit_copy_inner(
    resume: &str,
    job: &str,
    requirements: &[RequirementSpec],
    findings: &[CopyFindingInput<'_>],
    cancel: Option<&CancellationToken>,
    max_hits: Option<usize>,
) -> Result<CopyAudit> {
    check_cancel(cancel)?;
    let mut jd_grams: HashSet<String> = HashSet::new();
    let norm_job = job.replace("\r\n", "\n");
    for (idx, line) in norm_job
        .split('\n')
        .chain(requirements.iter().map(|r| r.quote.as_str()))
        .enumerate()
    {
        if idx & 0x3f == 0 {
            check_cancel(cancel)?;
        }
        let w = words(line);
        if w.len() >= 8 {
            for win in w.windows(8) {
                jd_grams.insert(key_of(win));
            }
        }
    }
    check_cancel(cancel)?;

    let rindex = TextIndex::new(resume);
    let tokens = words(resume);
    let mut copied: Vec<CopiedSpan> = Vec::new();

    let make_span = |first: usize, last: usize| -> (usize, usize, String) {
        let s = tokens[first].char_start;
        let e = tokens[last - 1].char_end;
        (s, e, rindex.slice(resume, s, e).to_string())
    };

    if tokens.len() >= 8 {
        let mut last_end = 0usize;
        let mut first = 0usize;
        for i in 0..=tokens.len() - 8 {
            if i & 0x3ff == 0 {
                check_cancel(cancel)?;
            }
            if !jd_grams.contains(&key_of(&tokens[i..i + 8])) {
                continue;
            }
            if last_end > 0 && i >= last_end {
                let (cs, ce, q) = make_span(first, last_end);
                copied.push(CopiedSpan {
                    quote: q,
                    char_start: cs,
                    char_end: ce,
                    kind: CopyKind::Verbatim,
                });
                last_end = 0;
            }
            if last_end == 0 {
                first = i;
            }
            last_end = i + 8;
        }
        if last_end > 0 {
            let (cs, ce, q) = make_span(first, last_end);
            copied.push(CopiedSpan {
                quote: q,
                char_start: cs,
                char_end: ce,
                kind: CopyKind::Verbatim,
            });
        }
    }

    // Deduplicate normalized requirement phrases BEFORE matching against resume tokens,
    // mapping each req_id to its phrase_id in O(1) so stuffing hits are NEVER multiplied
    // across duplicate requirement IDs.
    struct DistinctPhrase {
        words: Vec<String>,
    }
    let mut phrase_map: HashMap<String, usize> = HashMap::new();
    let mut distinct_phrases: Vec<DistinctPhrase> = Vec::new();
    let mut req_to_phrase: HashMap<&str, usize> = HashMap::with_capacity(requirements.len());
    for (req_idx, req) in requirements.iter().enumerate() {
        if req_idx & 0x3f == 0 {
            check_cancel(cancel)?;
        }
        let phrase = words(&req.quote);
        if phrase.len() < 2 {
            continue;
        }
        let norm_phrase = key_of(&phrase);
        let pid = if let Some(&existing) = phrase_map.get(&norm_phrase) {
            existing
        } else {
            let pid = distinct_phrases.len();
            phrase_map.insert(norm_phrase, pid);
            distinct_phrases.push(DistinctPhrase {
                words: phrase.into_iter().map(|w| w.normalized).collect(),
            });
            pid
        };
        req_to_phrase.insert(req.req_id.as_str(), pid);
    }

    // Index resume token positions by first word to avoid O(phrases * tokens) scans.
    let mut token_positions: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, tok) in tokens.iter().enumerate() {
        if i & 0x3ff == 0 {
            check_cancel(cancel)?;
        }
        token_positions
            .entry(tok.normalized.as_str())
            .or_default()
            .push(i);
    }

    let mut hits: Vec<StuffHit> = Vec::new();
    for (pid, dp) in distinct_phrases.iter().enumerate() {
        check_cancel(cancel)?;
        let plen = dp.words.len();
        if tokens.len() < plen {
            continue;
        }
        let Some(positions) = token_positions.get(dp.words[0].as_str()) else {
            continue;
        };
        for (pos_idx, &i) in positions.iter().enumerate() {
            if pos_idx & 0xff == 0 {
                check_cancel(cancel)?;
            }
            if i + plen <= tokens.len()
                && dp
                    .words
                    .iter()
                    .enumerate()
                    .all(|(k, w)| tokens[i + k].normalized == *w)
            {
                if let Some(cap) = max_hits {
                    if hits.len() >= cap {
                        return Err(LocalAtsError::LimitExceeded(
                            "Resume phrase-match density exceeds copy-guard budget".into(),
                        ));
                    }
                }
                let cs = tokens[i].char_start;
                let ce = tokens[i + plen - 1].char_end;
                hits.push(StuffHit {
                    char_start: cs,
                    char_end: ce,
                    phrase_id: pid,
                    tok_start: i,
                    tok_end: i + plen,
                });
            }
        }
    }
    cancellable_sort_hits(&mut hits, cancel)?;
    check_cancel(cancel)?;

    // Strictly incremental sliding window over deduplicated hits:
    // Because `limit = u16[hits[left].char_start] + 500` is monotonically non-decreasing with
    // `left`, every hit enters the active covered-token set AT MOST ONCE and leaves AT MOST ONCE.
    let u16 = utf16_offsets(resume);
    let mut stuff: Option<(usize, usize)> = None;
    let mut stuffing_hit_indices: HashSet<usize> = HashSet::new();

    let mut active_flag: Vec<bool> = vec![false; hits.len()];
    let mut tok_cover: Vec<u32> = vec![0; tokens.len()];
    let mut covered_tokens = 0usize;
    let mut active_phrase_counts: HashMap<usize, usize> = HashMap::new();
    let mut pending_by_end: BinaryHeap<Reverse<(usize, usize)>> = BinaryHeap::new();
    let mut max_tok_end_heap: BinaryHeap<(usize, usize)> = BinaryHeap::new();
    let mut max_char_end_heap: BinaryHeap<(usize, usize)> = BinaryHeap::new();
    let mut unmarked_active: BTreeSet<usize> = BTreeSet::new();
    let mut right = 0usize;

    for left in 0..hits.len() {
        if left & 0x3f == 0 {
            check_cancel(cancel)?;
        }
        if left > 0 {
            let prev = left - 1;
            if active_flag[prev] {
                active_flag[prev] = false;
                let h = &hits[prev];
                if let Some(c) = active_phrase_counts.get_mut(&h.phrase_id) {
                    *c -= 1;
                    if *c == 0 {
                        active_phrase_counts.remove(&h.phrase_id);
                    }
                }
                for tc in &mut tok_cover[h.tok_start..h.tok_end] {
                    *tc -= 1;
                    if *tc == 0 {
                        covered_tokens -= 1;
                    }
                }
                unmarked_active.remove(&prev);
            }
        }

        let start = hits[left].char_start;
        let limit = u16[start] + 500;
        while right < hits.len() && u16[hits[right].char_start] < limit {
            pending_by_end.push(Reverse((u16[hits[right].char_end], right)));
            right += 1;
        }
        while let Some(&Reverse((end_u16, hi))) = pending_by_end.peek() {
            if hi < left {
                pending_by_end.pop();
                continue;
            }
            if end_u16 > limit {
                break;
            }
            pending_by_end.pop();
            active_flag[hi] = true;
            let h = &hits[hi];
            *active_phrase_counts.entry(h.phrase_id).or_insert(0) += 1;
            for tc in &mut tok_cover[h.tok_start..h.tok_end] {
                if *tc == 0 {
                    covered_tokens += 1;
                }
                *tc += 1;
            }
            max_tok_end_heap.push((h.tok_end, hi));
            max_char_end_heap.push((h.char_end, hi));
            unmarked_active.insert(hi);
        }

        if active_phrase_counts.len() < 6 {
            continue;
        }

        while max_tok_end_heap.peek().is_some_and(|&(_, hi)| hi < left) {
            max_tok_end_heap.pop();
        }
        while max_char_end_heap.peek().is_some_and(|&(_, hi)| hi < left) {
            max_char_end_heap.pop();
        }
        // Only genuinely admitted hits (`u16[h.char_end] <= limit`) contribute to the window
        // endpoint; an oversized inadmissible `hits[left]` must never extend the span.
        let (Some(&(max_tok_end, _)), Some(&(max_char_end, _))) =
            (max_tok_end_heap.peek(), max_char_end_heap.peek())
        else {
            continue;
        };

        let span_toks = max_tok_end.saturating_sub(hits[left].tok_start);
        if span_toks == 0 || (covered_tokens as f64) / (span_toks as f64) < 0.6 {
            continue;
        }
        match stuff {
            None => stuff = Some((start, max_char_end)),
            Some((ss, se)) if start >= se => {
                copied.push(CopiedSpan {
                    quote: rindex.slice(resume, ss, se).to_string(),
                    char_start: ss,
                    char_end: se,
                    kind: CopyKind::Stuffing,
                });
                stuff = Some((start, max_char_end));
            }
            Some((ss, se)) => {
                stuff = Some((ss, se.max(max_char_end)));
            }
        }
        for hi in std::mem::take(&mut unmarked_active) {
            stuffing_hit_indices.insert(hi);
        }
    }
    if let Some((ss, se)) = stuff {
        copied.push(CopiedSpan {
            quote: rindex.slice(resume, ss, se).to_string(),
            char_start: ss,
            char_end: se,
            kind: CopyKind::Stuffing,
        });
    }

    check_cancel(cancel)?;
    // Group stuffing hit spans by phrase_id ONCE (O(hits) memory regardless of duplicate req_ids),
    // then sort and merge intervals per phrase so per-finding overlap lookup is O(log H).
    let mut stuffing_by_phrase: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    for (idx, hi) in stuffing_hit_indices.into_iter().enumerate() {
        if idx & 0xff == 0 {
            check_cancel(cancel)?;
        }
        let hit = &hits[hi];
        stuffing_by_phrase
            .entry(hit.phrase_id)
            .or_default()
            .push((hit.char_start, hit.char_end));
    }
    for intervals in stuffing_by_phrase.values_mut() {
        check_cancel(cancel)?;
        intervals.sort_unstable_by_key(|&(s, e)| (s, e));
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(intervals.len());
        for &(s, e) in intervals.iter() {
            if let Some(last) = merged.last_mut() {
                if s <= last.1 {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            merged.push((s, e));
        }
        *intervals = merged;
    }

    let verbatim_refs: Vec<&CopiedSpan> = copied
        .iter()
        .filter(|c| c.kind == CopyKind::Verbatim)
        .collect();
    let stuffing_refs: Vec<&CopiedSpan> = copied
        .iter()
        .filter(|c| c.kind == CopyKind::Stuffing)
        .collect();
    let all_copied_refs: Vec<&CopiedSpan> = copied.iter().collect();

    let mut flagged = Vec::new();
    for finding in findings {
        check_cancel(cancel)?;
        if !matches!(finding.label, Label::Supported | Label::Partial)
            || finding.evidence_spans.is_empty()
        {
            continue;
        }
        let req_stuff_hits = req_to_phrase
            .get(finding.req_id)
            .and_then(|pid| stuffing_by_phrase.get(pid));
        let is_copy_overlap = |item: &EvidenceSpan| -> bool {
            let span_len = item.char_end.saturating_sub(item.char_start).max(1) as f64;
            if (copied_overlap_chars(item.char_start, item.char_end, &verbatim_refs) as f64)
                / span_len
                >= 0.5
            {
                return true;
            }
            let has_stuff_hit = req_stuff_hits.is_some_and(|merged| {
                if merged.is_empty() || item.char_start >= item.char_end {
                    return false;
                }
                let idx = merged.partition_point(|&(_, e)| e <= item.char_start);
                merged.get(idx).is_some_and(|&(s, _)| s < item.char_end)
            });
            if has_stuff_hit
                && ((copied_overlap_chars(item.char_start, item.char_end, &stuffing_refs) as f64)
                    / span_len
                    >= 0.5
                    || non_copied_word_count(item, &all_copied_refs) < 6)
            {
                return true;
            }
            false
        };

        if is_copy_overlap(&finding.evidence_spans[0]) {
            flagged.push(finding.req_id.to_string());
            continue;
        }
        let total: f64 = finding
            .evidence_spans
            .iter()
            .map(|e| {
                if e.attention_mass.is_finite() {
                    e.attention_mass
                } else {
                    0.0
                }
            })
            .sum();
        if total <= 0.0 {
            continue;
        }
        let overlapping: f64 = finding
            .evidence_spans
            .iter()
            .filter(|e| is_copy_overlap(e))
            .map(|e| {
                if e.attention_mass.is_finite() {
                    e.attention_mass
                } else {
                    0.0
                }
            })
            .sum();
        if overlapping / total >= 0.6 {
            flagged.push(finding.req_id.to_string());
        }
    }

    copied.sort_by_key(|c| (c.char_start, c.char_end));
    let mut merged_copied: Vec<(usize, usize)> = Vec::with_capacity(copied.len());
    for c in &copied {
        if let Some(last) = merged_copied.last_mut() {
            if c.char_start <= last.1 {
                last.1 = last.1.max(c.char_end);
                continue;
            }
        }
        merged_copied.push((c.char_start, c.char_end));
    }

    // O(tokens + copied) forward cursor for copied-token coverage ratio.
    let mut copied_tokens = 0usize;
    let mut ci = 0usize;
    for (ti, tok) in tokens.iter().enumerate() {
        if ti & 0x3ff == 0 {
            check_cancel(cancel)?;
        }
        while ci < merged_copied.len() && merged_copied[ci].1 <= tok.char_start {
            ci += 1;
        }
        if ci < merged_copied.len() && merged_copied[ci].0 < tok.char_end {
            copied_tokens += 1;
        }
    }
    let copied_ratio = if tokens.is_empty() {
        0.0
    } else {
        (copied_tokens as f64) / (tokens.len() as f64)
    };

    check_cancel(cancel)?;
    Ok(CopyAudit {
        copied_ratio,
        copied_spans: copied,
        flagged_requirement_ids: flagged,
    })
}

/// Detect verbatim 8-gram JD echoes and dense keyword-stuffing windows across `resume`.
#[must_use]
pub fn audit_copy(
    resume: &str,
    job: &str,
    requirements: &[RequirementSpec],
    findings: &[CopyFindingInput<'_>],
) -> CopyAudit {
    audit_copy_inner(resume, job, requirements, findings, None, None)
        .expect("uncancellable unbounded audit_copy is infallible")
}

/// Returns `true` when a copy-flagged finding still cites at least one independent work span.
#[must_use]
pub fn flagged_copy_has_independent_evidence(
    evidence_spans: &[EvidenceSpan],
    copied_spans: &[CopiedSpan],
) -> bool {
    let refs: Vec<&CopiedSpan> = copied_spans.iter().collect();
    for span in evidence_spans {
        let ov = copied_overlap_chars(span.char_start, span.char_end, &refs);
        if ov == 0 {
            return true;
        }
        let span_len = span.char_end.saturating_sub(span.char_start).max(1) as f64;
        if (ov as f64) / span_len < 0.5 && non_copied_word_count(span, &refs) >= 4 {
            return true;
        }
    }
    false
}

/// Count normalized words in `text` (used for `documentDiagnostics.resumeWords`).
#[must_use]
pub fn word_count(text: &str) -> usize {
    words(text).len()
}
