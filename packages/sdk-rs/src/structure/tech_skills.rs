//! Deterministic tech-skill trie matching and one-way hierarchy DAG (zero neural parameters).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::error::{LocalAtsError, Result};
use crate::text::{is_ascii_word, TextIndex};

const TECH_SKILLS_JSON: &str = include_str!("../../data/tech-skills.json");

/// Raw tech-skill entry loaded from `tech-skills.json`.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TechSkillDef {
    pub id: String,
    pub canonical: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub case_sensitive_aliases: Vec<String>,
    #[serde(default)]
    pub implies: Vec<String>,
    #[serde(default)]
    pub block_parent_false_matches: Vec<String>,
    #[serde(default)]
    pub version_pattern: Option<String>,
}

/// Matched tech skill with exact Unicode scalar (`char`) half-open span.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TechSkillMatch {
    pub id: String,
    pub canonical: String,
    pub matched_text: String,
    pub start: usize,
    pub end: usize,
    pub version: Option<String>,
}

/// Summary statistics returned by [`validate_implication_graph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphStats {
    pub skills: usize,
    pub edges: usize,
}

#[derive(Default)]
struct TrieNode {
    children: HashMap<char, TrieNode>,
    outputs: Vec<(usize, bool)>, // (skill_index, case_sensitive)
}

struct CompiledSkill {
    def: TechSkillDef,
    version_regex: Option<Regex>,
    blockers_lower: Vec<(String, bool)>, // (lowercased blocker, raw_len > 1 && last_is_alnum)
}

struct SkillIndex {
    ci: TrieNode,
    cs: TrieNode,
    skills: Vec<CompiledSkill>,
    by_id: HashMap<String, usize>,
}

static SKILL_INDEX: LazyLock<SkillIndex> = LazyLock::new(|| {
    let defs: Vec<TechSkillDef> = serde_json::from_str(TECH_SKILLS_JSON)
        .expect("embedded tech-skills.json must be valid JSON");
    validate_implication_graph(&defs).expect("embedded tech-skills.json must be a valid DAG");
    build_index(defs)
});

fn normalize_for_match(chars: &[char]) -> Vec<char> {
    chars
        .iter()
        .map(|&ch| {
            if ch.is_whitespace() {
                ' '
            } else {
                let mut lower = ch.to_lowercase();
                match (lower.next(), lower.next()) {
                    (Some(single), None) => single,
                    _ => ch,
                }
            }
        })
        .collect()
}

fn normalize_case_sensitive(chars: &[char]) -> Vec<char> {
    chars
        .iter()
        .map(|&ch| if ch.is_whitespace() { ' ' } else { ch })
        .collect()
}

fn insert_alias(root: &mut TrieNode, skill_idx: usize, alias: &str, case_sensitive: bool) {
    let raw: Vec<char> = alias.chars().collect();
    let key = if case_sensitive {
        normalize_case_sensitive(&raw)
    } else {
        normalize_for_match(&raw)
    };
    if key.is_empty() {
        return;
    }
    let mut node = root;
    for ch in key {
        node = node.children.entry(ch).or_default();
    }
    node.outputs.push((skill_idx, case_sensitive));
}

fn compile_version_regex(pattern: Option<&str>) -> Option<Regex> {
    let pat = pattern?.trim();
    if pat.is_empty() {
        return None;
    }
    Regex::new(&format!("^(?:{pat})")).ok()
}

fn build_index(defs: Vec<TechSkillDef>) -> SkillIndex {
    let mut ci = TrieNode::default();
    let mut cs = TrieNode::default();
    let mut by_id = HashMap::with_capacity(defs.len());
    let mut skills = Vec::with_capacity(defs.len());

    for (idx, def) in defs.into_iter().enumerate() {
        by_id.insert(def.id.clone(), idx);
        let cs_set: HashSet<&str> = def
            .case_sensitive_aliases
            .iter()
            .map(String::as_str)
            .collect();
        if !def.canonical.is_empty() && !cs_set.contains(def.canonical.as_str()) {
            insert_alias(&mut ci, idx, &def.canonical, false);
        }
        for alias in &def.aliases {
            if !alias.is_empty() && !cs_set.contains(alias.as_str()) {
                insert_alias(&mut ci, idx, alias, false);
            }
        }
        for alias in &def.case_sensitive_aliases {
            if !alias.is_empty() {
                insert_alias(&mut cs, idx, alias, true);
            }
        }
        let version_regex = compile_version_regex(def.version_pattern.as_deref());
        let blockers_lower = def
            .block_parent_false_matches
            .iter()
            .filter(|raw| !raw.is_empty())
            .map(|raw| {
                let raw_chars: Vec<char> = raw.chars().collect();
                let trailing_alnum =
                    raw_chars.len() > 1 && raw_chars.last().is_some_and(|c| c.is_alphanumeric());
                (raw.to_lowercase(), trailing_alnum)
            })
            .collect();
        skills.push(CompiledSkill {
            def,
            version_regex,
            blockers_lower,
        });
    }

    SkillIndex {
        ci,
        cs,
        skills,
        by_id,
    }
}

/// Validate that skill `implies` edges form a strict one-way DAG.
pub fn validate_implication_graph(skills: &[TechSkillDef]) -> Result<GraphStats> {
    let mut by_id: BTreeMap<&str, &TechSkillDef> = BTreeMap::new();
    for skill in skills {
        if skill.id.is_empty() {
            return Err(LocalAtsError::InvalidInput(
                "Tech skill is missing a non-empty id".into(),
            ));
        }
        if by_id.insert(skill.id.as_str(), skill).is_some() {
            return Err(LocalAtsError::InvalidInput(format!(
                "Duplicate tech skill id: {}",
                skill.id
            )));
        }
    }

    let mut edges = 0usize;
    for (&skill_id, skill) in &by_id {
        let mut seen = HashSet::new();
        for target in &skill.implies {
            if target.is_empty() {
                return Err(LocalAtsError::InvalidInput(format!(
                    "{skill_id}: implication target must be a non-empty string"
                )));
            }
            if target == skill_id {
                return Err(LocalAtsError::InvalidInput(format!(
                    "{skill_id}: self implication is not allowed"
                )));
            }
            if !by_id.contains_key(target.as_str()) {
                return Err(LocalAtsError::InvalidInput(format!(
                    "{skill_id}: implies unknown skill {target:?}"
                )));
            }
            if !seen.insert(target.as_str()) {
                return Err(LocalAtsError::InvalidInput(format!(
                    "{skill_id}: duplicate implication edge to {target:?}"
                )));
            }
            edges += 1;
        }
    }

    // Iterative DFS cycle detection (zero recursion -> zero stack overflow on deep graphs).
    let mut state: HashMap<&str, u8> = HashMap::with_capacity(by_id.len());
    let mut path_stack: Vec<&str> = Vec::new();

    for &start_node in by_id.keys() {
        if state.get(start_node).copied().unwrap_or(0) != 0 {
            continue;
        }
        let mut frames: Vec<(&str, Vec<&str>, usize)> = Vec::new();
        let mut targets: Vec<&str> = by_id[start_node]
            .implies
            .iter()
            .map(String::as_str)
            .collect();
        targets.sort_unstable();
        state.insert(start_node, 1);
        path_stack.push(start_node);
        frames.push((start_node, targets, 0));

        while let Some((node, targets, idx)) = frames.last_mut() {
            let _ = *node;
            if *idx >= targets.len() {
                let (done_node, _, _) = frames.pop().unwrap();
                path_stack.pop();
                state.insert(done_node, 2);
                continue;
            }
            let target = targets[*idx];
            *idx += 1;
            match state.get(target).copied().unwrap_or(0) {
                1 => {
                    let pos = path_stack.iter().position(|&n| n == target).unwrap_or(0);
                    let mut cycle: Vec<&str> = path_stack[pos..].to_vec();
                    cycle.push(target);
                    return Err(LocalAtsError::InvalidInput(format!(
                        "Tech implication graph must be one-way; cycle: {}",
                        cycle.join(" -> ")
                    )));
                }
                0 => {
                    let mut next_targets: Vec<&str> =
                        by_id[target].implies.iter().map(String::as_str).collect();
                    next_targets.sort_unstable();
                    state.insert(target, 1);
                    path_stack.push(target);
                    frames.push((target, next_targets, 0));
                }
                _ => {}
            }
        }
    }

    Ok(GraphStats {
        skills: by_id.len(),
        edges,
    })
}

fn is_start_boundary(chars: &[char], pos: usize) -> bool {
    pos == 0 || !is_ascii_word(chars[pos - 1])
}

fn is_end_boundary(chars: &[char], end: usize) -> bool {
    if end >= chars.len() {
        return true;
    }
    let c = chars[end];
    !(is_ascii_word(c) || c == '+' || c == '#')
}

fn has_blocked_continuation(rest: &str, blockers: &[(String, bool)]) -> bool {
    if blockers.is_empty() {
        return false;
    }
    let trimmed =
        rest.trim_start_matches(|c: char| c.is_whitespace() || matches!(c, '-' | '_' | '/'));
    let max_blocker_chars = blockers
        .iter()
        .map(|(b, _)| b.chars().count())
        .max()
        .unwrap_or(0);
    // Only inspect a bounded prefix of the continuation (O(1) instead of O(N)).
    let prefix: String = trimmed.chars().take(max_blocker_chars + 2).collect();
    let remaining = prefix.to_lowercase();
    for (blocker, trailing_alnum) in blockers {
        if let Some(after) = remaining.strip_prefix(blocker.as_str()) {
            match after.chars().next() {
                None => return true,
                Some(ch) if !is_ascii_word(ch) => return true,
                Some(_) if *trailing_alnum => return true,
                Some(_) => {}
            }
        }
    }
    false
}

fn match_at(
    root: &TrieNode,
    chars: &[char],
    start: usize,
    out: &mut Vec<(usize, bool, usize, bool)>,
    is_cs: bool,
) {
    let mut node = root;
    for (offset, &ch) in chars[start..].iter().enumerate() {
        let Some(child) = node.children.get(&ch) else {
            break;
        };
        node = child;
        let end = start + offset + 1;
        for &(skill_idx, entry_cs) in &node.outputs {
            out.push((skill_idx, entry_cs, end, is_cs));
        }
    }
}

/// Return `true` when a short `"TS"` match occurs inside a security-clearance expression
/// (such as `TS/SCI`, `TS clearance`, `Top Secret (TS)`, or `Active TS` with clearance context)
/// rather than TypeScript programming usage.
fn is_clearance_ts_context(text: &str, byte_start: usize, byte_end: usize) -> bool {
    // Clamp inspection window to the current line (at most 48 bytes each side).
    let mut win_start = byte_start.saturating_sub(48);
    while win_start < byte_start && !text.is_char_boundary(win_start) {
        win_start += 1;
    }
    if let Some(nl) = text[win_start..byte_start].rfind('\n') {
        win_start += nl + 1;
    }
    let mut win_end = (byte_end + 48).min(text.len());
    while win_end > byte_end && !text.is_char_boundary(win_end) {
        win_end -= 1;
    }
    if let Some(nl) = text[byte_end..win_end].find('\n') {
        win_end = byte_end + nl;
    }
    let before = &text[win_start..byte_start];
    let after = &text[byte_end..win_end];
    let window = &text[win_start..win_end];

    static AFTER_TS_CLEARANCE_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)^\s*(?:/\s*sci\b|clearance\b|\(\s*top\s+secret\s*\)|with\s+(?:sci\b|(?:full[\s-]*scope|ci|counterintelligence|lifestyle)\s+poly|fsp\b))").unwrap()
    });
    static BEFORE_TS_CLEARANCE_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(?:dod|top\s+secret|security\s+clearance|clearance)\s*(?:[(:\-/]\s*)?$")
            .unwrap()
    });
    static LINE_CLEARANCE_CTX_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(?:clearance|sci|top\s+secret|polygraph|fsp|dod|classified|secret)\b")
            .unwrap()
    });
    static QUAL_BEFORE_TS_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(?:active|current|interim|expired|pending|lapsed|revoked|denied|no|without|hold(?:s|ing)?|security)\s*(?:[(:\-/]\s*)?$").unwrap()
    });

    AFTER_TS_CLEARANCE_RE.is_match(after)
        || BEFORE_TS_CLEARANCE_RE.is_match(before)
        || (LINE_CLEARANCE_CTX_RE.is_match(window) && QUAL_BEFORE_TS_RE.is_match(before))
}

/// Return `true` when `"Spring"` appears as a season-year date expression (e.g.
/// `Spring 2020 - Fall 2025`, `Spring '20`, `2020 Spring`) rather than Spring Framework (H-R11-6).
fn is_season_date_spring_context(text: &str, byte_start: usize, byte_end: usize) -> bool {
    let mut win_start = byte_start.saturating_sub(24);
    while win_start < byte_start && !text.is_char_boundary(win_start) {
        win_start += 1;
    }
    let mut win_end = (byte_end + 24).min(text.len());
    while win_end > byte_end && !text.is_char_boundary(win_end) {
        win_end -= 1;
    }
    let before = &text[win_start..byte_start];
    let after = &text[byte_end..win_end];
    static AFTER_SPRING_YEAR_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)^\s*(?:(?:,\s*|of\s+)?(?:[’'][0-9]{2}|(?:19|20)[0-9]{2})|[-–—/]\s*(?:summer|fall|autumn|winter|spring)\b)").unwrap()
    });
    static BEFORE_SPRING_YEAR_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\b(?:19|20)[0-9]{2}\s+$").unwrap());
    AFTER_SPRING_YEAR_RE.is_match(after) || BEFORE_SPRING_YEAR_RE.is_match(before)
}

/// Return `true` when bare `"R"` is part of the conventional `R&D` / `R & D` / `R/D` abbreviation
/// rather than the R programming language (H-R11-7).
fn is_randd_r_context(text: &str, byte_end: usize) -> bool {
    let mut win_end = (byte_end + 12).min(text.len());
    while win_end > byte_end && !text.is_char_boundary(win_end) {
        win_end -= 1;
    }
    let after = &text[byte_end..win_end];
    static AFTER_R_AND_D_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)^\s*(?:&|/)\s*d\b").unwrap());
    AFTER_R_AND_D_RE.is_match(after)
}

/// Return `true` when bare `"C"` is part of a business/English hyphenated compound (`C-level`,
/// `C-suite`, `C-corp`) rather than the C programming language (H-R12-11).
fn is_c_compound_idiom(text: &str, byte_end: usize) -> bool {
    let mut win_end = (byte_end + 16).min(text.len());
    while win_end > byte_end && !text.is_char_boundary(win_end) {
        win_end -= 1;
    }
    let after = &text[byte_end..win_end];
    static AFTER_C_IDIOM_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)^[-\u{2010}-\u{2014}](?:level|suite|corp|section|band|clamp)\b").unwrap()
    });
    AFTER_C_IDIOM_RE.is_match(after)
}

/// Return `true` when `"Go"` is part of a business compound phrase (`Go-to-market`, `Go to Market`,
/// `Go-live`, `Go Live`, `Go/No-Go`, `Go / No Go`, `No-Go`) rather than the Go programming language
/// (H-R12-11, H-R13-10, R15 `go0..2`). Preserves `"no Go experience"` denials cleanly.
fn is_go_compound_idiom(text: &str, byte_start: usize, byte_end: usize) -> bool {
    let mut win_start = byte_start.saturating_sub(24);
    while win_start < byte_start && !text.is_char_boundary(win_start) {
        win_start += 1;
    }
    let mut win_end = (byte_end + 48).min(text.len());
    while win_end > byte_end && !text.is_char_boundary(win_end) {
        win_end -= 1;
    }
    let before = &text[win_start..byte_start];
    let after = &text[byte_end..win_end];
    static BEFORE_GO_IDIOM_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)(?:\bno\s*[-\u{2010}-\u{2014}/]\s*|\bgo\s*[-\u{2010}-\u{2014}/]\s*no\s+)$")
            .unwrap()
    });
    static AFTER_GO_IDIOM_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)^(?:\s*(?:[-\u{2010}-\u{2014}]\s*|\s+)to\s*(?:[-\u{2010}-\u{2014}]\s*|\s+)(?:market|green|production|live)\b|\s*[-\u{2010}-\u{2014}]\s*live\b|\s+live(?:\s+(?:plan(?:ning)?|launch|date|readiness|cutover|rollout|event|milestone|checklist|phase|review|window|decision|prep(?:aration)?|activities|coordination|execution)s?|\s*[,.;:)]|$)|\s*[-\u{2010}-\u{2014}/]\s*no(?:\s*[-\u{2010}-\u{2014}]\s*|\s+)go\b)").unwrap()
    });
    BEFORE_GO_IDIOM_RE.is_match(before) || AFTER_GO_IDIOM_RE.is_match(after)
}

/// Return canonical tech-skill matches for guardrails, excluding false hits from:
/// - short `"TS"` tokens inside security-clearance expressions (`TS/SCI`, `TS clearance`),
/// - `"Spring"` inside season-year date ranges (`Spring 2020 - Fall 2025`), and
/// - `"R"` inside `R&D` abbreviations.
///
/// Preserves minimum-version `+` suffixes (`Java 17+`, `Python 3.10+`) and embedded
/// version digits in compact aliases (`Python3`, `PHP 8`).
#[must_use]
pub(crate) fn match_tech_skills_for_guardrails(text: &str) -> Vec<TechSkillMatch> {
    let raw = match_tech_skills_inner(text, true);
    if raw.is_empty() {
        return raw;
    }
    let tindex = TextIndex::new(text);
    raw.into_iter()
        .filter(|m| {
            if m.id == "lang:typescript" && m.matched_text.eq_ignore_ascii_case("ts") {
                let bs = tindex.char_to_byte(m.start);
                let be = tindex.char_to_byte(m.end);
                return !is_clearance_ts_context(text, bs, be);
            }
            if m.id == "framework:spring" {
                let lower_mt = m.matched_text.to_ascii_lowercase();
                if lower_mt == "spring" {
                    let bs = tindex.char_to_byte(m.start);
                    let be = tindex.char_to_byte(m.end);
                    return !is_season_date_spring_context(text, bs, be);
                }
                if lower_mt.starts_with("spring")
                    && lower_mt["spring".len()..]
                        .chars()
                        .next()
                        .is_some_and(char::is_whitespace)
                    && m.version.as_deref().is_some_and(|v| {
                        let v = v.trim_end_matches('+');
                        v.len() == 4
                            && v.bytes().all(|b| b.is_ascii_digit())
                            && (v.starts_with("19") || v.starts_with("20"))
                    })
                {
                    return false;
                }
            }
            if m.id == "lang:r" && m.matched_text.eq_ignore_ascii_case("r") {
                let be = tindex.char_to_byte(m.end);
                return !is_randd_r_context(text, be);
            }
            if m.id == "lang:c" && m.matched_text == "C" {
                let be = tindex.char_to_byte(m.end);
                return !is_c_compound_idiom(text, be);
            }
            if m.id == "lang:go" && m.matched_text.eq_ignore_ascii_case("go") {
                let bs = tindex.char_to_byte(m.start);
                let be = tindex.char_to_byte(m.end);
                return !is_go_compound_idiom(text, bs, be);
            }
            true
        })
        .collect()
}

/// Return canonical tech-skill matches with exact Unicode scalar (`char`) spans.
#[must_use]
pub fn match_tech_skills(text: &str) -> Vec<TechSkillMatch> {
    match_tech_skills_inner(text, false)
}

fn match_tech_skills_inner(text: &str, allow_version_plus: bool) -> Vec<TechSkillMatch> {
    static DURATION_AFTER_PLUS_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)^\s*(?:years?|yrs?|months?|mos?)\b").unwrap());
    static DURATION_AFTER_VER_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"(?i)^(?:\s*(?:[-–—]|to)\s*[0-9]+(?:\.[0-9]+)?\+?)?\s*(?:years?|yrs?|months?|mos?)\b",
        )
        .unwrap()
    });
    static TRAILING_ALIAS_VER_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"[A-Za-z]\s*([0-9]+(?:\.[0-9]+){0,3})$").unwrap());
    static COMPACT_DOT_VER_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^(?:\.[0-9]+){1,3}").unwrap());
    if text.is_empty() {
        return Vec::new();
    }
    let idx = &*SKILL_INDEX;
    let tindex = TextIndex::new(text);
    let chars: Vec<char> = text.chars().collect();
    let lower_chars = normalize_for_match(&chars);
    let cs_chars = normalize_case_sensitive(&chars);
    let mut matches = Vec::new();
    let mut candidates: Vec<(usize, bool, usize, bool)> = Vec::new();
    let mut pos = 0usize;

    while pos < chars.len() {
        if !is_start_boundary(&chars, pos) {
            pos += 1;
            continue;
        }
        candidates.clear();
        match_at(&idx.ci, &lower_chars, pos, &mut candidates, false);
        match_at(&idx.cs, &cs_chars, pos, &mut candidates, true);

        let mut best: Option<(usize, bool, usize, Option<String>)> = None;
        for &(skill_idx, entry_cs, alias_end, is_cs) in &candidates {
            let compiled = &idx.skills[skill_idx];
            let mut end = alias_end;
            let mut raw_version: Option<String> = None;
            if let Some(ref rx) = compiled.version_regex {
                let tail = &text[tindex.char_to_byte(end)..];
                if let Some(m) = rx.find(tail) {
                    let matched_str = m.as_str();
                    if !matched_str.is_empty() {
                        let trimmed = matched_str.trim();
                        let stripped = trimmed
                            .strip_prefix('v')
                            .or_else(|| trimmed.strip_prefix('V'))
                            .unwrap_or(trimmed);
                        if !stripped.is_empty() {
                            let ver_end = end + matched_str.chars().count();
                            if allow_version_plus {
                                if chars.get(ver_end) == Some(&'+') {
                                    let after_plus = &text[tindex.char_to_byte(ver_end + 1)..];
                                    if !DURATION_AFTER_PLUS_RE.is_match(after_plus) {
                                        let mut ver_str = stripped.to_string();
                                        ver_str.push('+');
                                        raw_version = Some(ver_str);
                                        end = ver_end + 1;
                                    }
                                    // Otherwise `Java 3+ years` is a duration phrase, not a version:
                                    // keep `end = alias_end` and `raw_version = None`.
                                } else {
                                    let after_ver = &text[tindex.char_to_byte(ver_end)..];
                                    if !DURATION_AFTER_VER_RE.is_match(after_ver) {
                                        raw_version = Some(stripped.to_string());
                                        end = ver_end;
                                    }
                                    // Otherwise `Python 5 years` is a duration phrase, not a version.
                                }
                            } else {
                                raw_version = Some(stripped.to_string());
                                end = ver_end;
                            }
                        }
                    }
                }
                // H-R11-11, H-R12-15, R15 `focus/year0_2`: Preserve embedded version numerals in
                // compact/spaced aliases (`Python3`, `Python3.10+`, `Python 3`, `PHP 8`) when the
                // canonical name has no trailing digit — EXCEPT when the trailing digit is followed
                // by a duration unit (`Python 3 years of experience`, `Python 3+ years`), in which
                // case skip this alias candidate so the unversioned `Python` alias wins.
                if allow_version_plus
                    && raw_version.is_none()
                    && !compiled
                        .def
                        .canonical
                        .ends_with(|c: char| c.is_ascii_digit())
                {
                    let alias_slice = tindex.slice(text, pos, end);
                    if let Some(cap) = TRAILING_ALIAS_VER_RE.captures(alias_slice) {
                        let after_alias = &text[tindex.char_to_byte(end)..];
                        let is_plus_duration = chars.get(end) == Some(&'+')
                            && DURATION_AFTER_PLUS_RE
                                .is_match(&text[tindex.char_to_byte(end + 1)..]);
                        let is_plain_duration = DURATION_AFTER_VER_RE.is_match(after_alias);
                        if is_plus_duration || is_plain_duration {
                            continue;
                        }
                        let mut ver_str = cap[1].to_string();
                        if let Some(dm) = COMPACT_DOT_VER_RE.find(after_alias) {
                            ver_str.push_str(dm.as_str());
                            end += dm.as_str().chars().count();
                        }
                        if chars.get(end) == Some(&'+') {
                            let after_plus = &text[tindex.char_to_byte(end + 1)..];
                            if !DURATION_AFTER_PLUS_RE.is_match(after_plus) {
                                ver_str.push('+');
                                end += 1;
                            }
                        }
                        raw_version = Some(ver_str);
                    }
                }
            }
            if !is_end_boundary(&chars, end) {
                continue;
            }
            let tail = &text[tindex.char_to_byte(end)..];
            if has_blocked_continuation(tail, &compiled.blockers_lower) {
                continue;
            }
            let replace = match &best {
                None => true,
                Some((_, best_cs, best_end, _)) => {
                    end > *best_end || (end == *best_end && is_cs && !*best_cs)
                }
            };
            if replace {
                best = Some((skill_idx, entry_cs, end, raw_version));
            }
        }

        if let Some((skill_idx, _, end, version)) = best {
            let def = &idx.skills[skill_idx].def;
            matches.push(TechSkillMatch {
                id: def.id.clone(),
                canonical: def.canonical.clone(),
                matched_text: tindex.slice(text, pos, end).to_string(),
                start: pos,
                end,
                version,
            });
            pos = end;
        } else {
            pos += 1;
        }
    }

    matches
}

/// Expand skill IDs along one-way `implies` edges and return the sorted transitive closure.
#[must_use]
pub fn expand_implied_skills<I, S>(ids: I) -> Vec<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    expand_implied_skills_filtered(ids, |_, _| true)
}

/// Expand skill IDs along one-way `implies` edges while filtering prohibited `(child, parent)`
/// edges during traversal so blocked edges cannot leak either directly or transitively.
#[must_use]
pub fn expand_implied_skills_filtered<I, S, F>(ids: I, mut allow_edge: F) -> Vec<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
    F: FnMut(&str, &str) -> bool,
{
    let idx = &*SKILL_INDEX;
    let mut closure: BTreeSet<String> = BTreeSet::new();
    let mut queue: Vec<String> = ids.into_iter().map(|s| s.as_ref().to_string()).collect();
    while let Some(current) = queue.pop() {
        if !closure.insert(current.clone()) {
            continue;
        }
        if let Some(&skill_idx) = idx.by_id.get(&current) {
            for implied in &idx.skills[skill_idx].def.implies {
                if allow_edge(&current, implied)
                    && !closure.contains(implied)
                    && idx.by_id.contains_key(implied)
                {
                    queue.push(implied.clone());
                }
            }
        }
    }
    closure.into_iter().collect()
}

/// Return the embedded canonical `tech-skills.json` bytes for integrity/parity tests.
#[must_use]
pub const fn embedded_tech_skills_json() -> &'static str {
    TECH_SKILLS_JSON
}
