//! Deterministic tenure-duration guardrail and verified work-years rescue.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use regex::Regex;

use crate::guardrails::skill_guard::{
    affirmative_work_and_denied_items, affirmative_work_skill_ids, dedup_skill_groups,
    expand_verified_skills, extract_affirmative_units_for_tenure, has_third_party_actor,
    is_negated_yet, parse_version_parts, peel_outer_parens, required_skill_groups_versioned,
    split_independent_verb_predicates, split_top_level_parenthesized_or_branches,
    unrepaired_denied_skill_items, version_satisfies, VersionedSkillItem,
};
use crate::structure::tech_skills::match_tech_skills_for_guardrails;
use crate::structure::timeline::{
    classify_inline_section_prefix, classify_section_heading, SectionCategory, ROLE_LINE_DELIMITERS,
};
use crate::text::TextIndex;
use crate::types::{
    DurationInfo, IntervalKind, Label, Timeline, TimelineConfidence, TimelineInterval,
};

const ONES: [&str; 9] = [
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
];
const TEENS: [&str; 10] = [
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];
const TENS: [&str; 8] = [
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];

static YEARS_RE: LazyLock<Regex> = LazyLock::new(|| {
    let ones = ONES.join("|");
    let teens = TEENS.join("|");
    let tens = TENS.join("|");
    let amount =
        format!(r"(?:[0-9]+(?:\.[0-9]+)?|(?:{tens})(?:[ \t-]+(?:{ones}))?|(?:{ones}|{teens}))");
    let quantity = format!(r"(?:\b{amount}(?:\s*\({amount}\))?|\({amount}\))");
    let pattern = format!(
        r"(?i)({quantity})(?:\s*(?:[-–—−]|\bto\b)\s*{quantity}|\s*\+|\s+or\s+more)?\s*(years?|yrs?|months?|mos?)\b"
    );
    Regex::new(&pattern).expect("years regex must compile")
});
static LEADING_YEARS_RE: LazyLock<Regex> = LazyLock::new(|| {
    let ones = ONES.join("|");
    let teens = TEENS.join("|");
    let tens = TENS.join("|");
    let amount =
        format!(r"(?:[0-9]+(?:\.[0-9]+)?|(?:{tens})(?:[ \t-]+(?:{ones}))?|(?:{ones}|{teens}))");
    let quantity = format!(r"(?:{amount}(?:\s*\({amount}\))?|\({amount}\))");
    let pattern = format!(
        r"(?i)^(?:{quantity})(?:\s*(?:[-–—−]|\bto\b)\s*{quantity}|\s*\+|\s+or\s+more)?\s*(?:years?|yrs?|months?|mos?)\b"
    );
    Regex::new(&pattern).expect("leading years regex must compile")
});
static LEADING_EXPOSURE_YEARS_RE: LazyLock<Regex> = LazyLock::new(|| {
    let ones = ONES.join("|");
    let teens = TEENS.join("|");
    let tens = TENS.join("|");
    let base_amount = format!(
        r"(?:half[\s-]+(?:a|an)|a[\s-]+half|half|1/2|½|[0-9]+(?:\.[0-9]+)?|(?:{tens})(?:[ \t-]+(?:{ones}))?|(?:{ones}|{teens})|a|an)"
    );
    let amount =
        format!(r"(?:{base_amount}(?:[\s-]+and[\s-]+(?:(?:a|one)[\s-]+)?half|[\s-]+(?:1/2|½)|½)?)");
    let quantity = format!(r"(?:{amount}(?:\s*\({base_amount}\))?|\({base_amount}\))");
    let pattern = format!(
        r"(?i)^(?:{quantity})(?:\s*(?:[-–—−]|\bto\b)\s*{quantity}|\s*\+|\s+or\s+more)?[\s-]*(?:years?|yrs?|months?|mos?|mths?|weeks?|wks?|days?)\b"
    );
    Regex::new(&pattern).expect("leading exposure years regex must compile")
});
static EXPOSURE_YEARS_RE: LazyLock<Regex> = LazyLock::new(|| {
    let ones = ONES.join("|");
    let teens = TEENS.join("|");
    let tens = TENS.join("|");
    let base_amount = format!(
        r"(?:half[\s-]+(?:a|an)|a[\s-]+half|half|1/2|½|[0-9]+(?:\.[0-9]+)?|(?:{tens})(?:[ \t-]+(?:{ones}))?|(?:{ones}|{teens})|a|an)"
    );
    let amount =
        format!(r"(?:{base_amount}(?:[\s-]+and[\s-]+(?:(?:a|one)[\s-]+)?half|[\s-]+(?:1/2|½)|½)?)");
    let quantity = format!(r"(?:\b{amount}(?:\s*\({base_amount}\))?|\({base_amount}\))");
    let pattern = format!(
        r"(?i)({quantity})(?:\s*(?:[-–—−]|\bto\b)\s*{quantity}|\s*\+|\s+or\s+more)?[\s-]*(years?|yrs?|months?|mos?|mths?|weeks?|wks?|days?)\b([\s-]+and[\s-]+(?:(?:a|one)[\s-]+)?half\b)?"
    );
    Regex::new(&pattern).expect("exposure years regex must compile")
});
static COMPOUND_DUR_JOIN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^\s*(?:,\s*(?:and\s+)?|and\s+|\s+)$").unwrap());
static EXPOSURE_FOLLOWED_BY_PREP_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^\s+(?:of|with|in|using)\s+").unwrap());
static AND_CONJUNCT_SEP_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:and|plus)\b|[;,&+]").unwrap());
static EXPOSURE_SUBUNIT_SPLIT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)[,;]+|[+&/–—|-]|\b(?:and|while|whereas|but|plus|then|followed\s+by|after\s+which|before|after|versus|vs\.?|as\s+well\s+as|along\s+with)\b").unwrap()
});
static THIRD_PARTY_SUBJECT_PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:my|our|a|an|the|one|his|her|their|another|other)\s+(?:(?:external|third[\s-]?party|outside)\s+)?(?:colleagues?|coworkers?|co[\s-]?workers?|teammates?|peers?|managers?|supervisors?|boss(?:es)?|directors?|vendors?|contractors?|consultants?|partners?|clients?|team|department|group)\b").unwrap()
});

static NEGATIVE_TAIL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:\bup\s+to|\bwithin(?:\s+(?:the|last|past))*|\bover\s+the\s+(?:last|past)|\bduring\s+the\s+(?:last|past)|\bin\s+the\s+(?:last|past)|\bfor\s+the\s+(?:last|past)|\b(?:for\s+a\s+)?duration\s+of|\bcelebrat(?:e|es|ed|ing)|\banniversary|\bafter|\bbefore|\bnext|\bevery|\bper)$").unwrap()
});
static NEGATIVE_HEAD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*[-]?\s*(?:old\b|of\s+age\b|ago\b|degree\b|diploma\b|bachelor|master|ph\.?d|warranty\b|contract\b|program\b|course\b|curriculum\b|anniversary\b)").unwrap()
});
static VERIFIED_TENURE_CLAUSE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(?:(?:at\s+least|minimum(?:\s+of)?|over|more\s+than)\s+)?(?:[0-9]+(?:\.[0-9]+)?|(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[ \t-]+(?:one|two|three|four|five|six|seven|eight|nine))?|(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen))\s*(?:\+|\s+or\s+more)?\s*(?:years?|yrs?)\s+(?:(?:of\s+)?(?:(?:hands[\s-]?on|professional|production|commercial|industry|working|relevant|engineering|software|technical)\s+){0,4}experience\s+(?:with|in|of|using)|of)\s+[^\n.;!?]+[.!]?\s*$").unwrap()
});
static VERIFIED_TENURE_PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(?:(?:at\s+least|minimum(?:\s+of)?|over|more\s+than)\s+)?(?:[0-9]+(?:\.[0-9]+)?|(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[ \t-]+(?:one|two|three|four|five|six|seven|eight|nine))?|(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen))\s*(?:\+|\s+or\s+more)?\s*(?:years?|yrs?)\s+(?:(?:of\s+)?(?:(?:hands[\s-]?on|professional|production|commercial|industry|working|relevant|engineering|software|technical)\s+){0,4}experience\s+(?:with|in|of|using)|of)\s+").unwrap()
});
static CLEAN_TENURE_WORD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[a-z0-9]+(?:-[a-z0-9]+)*").unwrap());
static CLEAN_TENURE_ALLOWED_WORDS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    // H-R13-9: Keep ONLY pure connector/duration/scope filler words — NEVER domain qualifiers
    // (`backend`, `frontend`, `mobile`, `cloud`, `security`, etc.) so denials like "never worked
    // on backend development" block rescue against "5 years of JavaScript in backend development".
    [
        "a",
        "across",
        "an",
        "and",
        "at",
        "by",
        "commercial",
        "development",
        "either",
        "engineering",
        "environment",
        "environments",
        "experience",
        "for",
        "framework",
        "frameworks",
        "from",
        "hands-on",
        "in",
        "industry",
        "into",
        "language",
        "languages",
        "least",
        "mandatory",
        "minimum",
        "more",
        "of",
        "on",
        "or",
        "platform",
        "platforms",
        "production",
        "professional",
        "programming",
        "relevant",
        "required",
        "service",
        "services",
        "software",
        "stack",
        "system",
        "systems",
        "technical",
        "technologies",
        "technology",
        "the",
        "to",
        "tool",
        "tools",
        "using",
        "via",
        "with",
        "work",
        "working",
        "year",
        "years",
        "yrs",
    ]
    .into_iter()
    .collect()
});
static UNVERIFIED_TENURE_EXTRA_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:including|includes|plus|preferred|preferably|ideally|desirable|degree|bachelor|master|phd|doctorate|equivalent|such\s+as|e\.g\.|i\.e\.|as\s+well\s+as|as\s+(?:a|an)\s+|and\s+(?:experience|knowledge|ability|familiarity|proficiency)|building|developing|designing|leading|leadership|managing|management|supporting|operating|team\s+lead|tech\s+lead|lead\b|principal|staff\b|senior|manager|director|architect|head\s+of|supervisor|certified|certification|clearance|secret|ts/sci|ownership|independently)\b").unwrap()
});
static PROD_REQ_IN_TENURE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:production|commercial)\b").unwrap());
static CLAUSE_SPLIT_TOKEN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)[\n;]|[.!?]|\b(?:but|however|yet|although|though)\b").unwrap()
});
static ROLE_TERM_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:engineer(?:ing)?|developer|manager|management|designer|analyst|consultant|lead|leadership|tester|specialist|instructor|professor|researcher|founder|director|officer|cto|staff|intern(?:ship)?|associate|technician|architect|software|backend|frontend|full[- ]stack|data|devops|platform|security|support|sales|cashier|operations|finance|design|product)\b").unwrap()
});
static DEGREE_ALT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:degree|bachelor|master|doctorate|phd|diploma)\b").unwrap()
});
static ALT_EQUIV_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:equivalent|in lieu)\b").unwrap());
static OR_WORD_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\bor\b|\s*/\s*").unwrap());
static MORE_AFTER_WS_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)^\s+more\b").unwrap());
static WORD_SEP_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[ \t-]+").unwrap());
static PREV_BULLET_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*(?:[-*•▪◦‣]|[0-9]+[.)])\s+").unwrap());
static ENDS_SENT_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[.!?]\s*$").unwrap());

/// Optional context supplied to [`tenure_guard`].
#[derive(Debug, Clone, Default)]
pub struct TenureContext<'a> {
    pub resume: Option<&'a str>,
    pub required_skill_ids: Option<&'a [String]>,
    pub denied: bool,
}

/// Output of [`tenure_guard`].
#[derive(Debug, Clone, PartialEq)]
pub struct TenureGuardResult {
    pub label: Label,
    pub duration: Option<DurationInfo>,
    pub rule: Option<String>,
}

fn split_block_clauses(block: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    for m in CLAUSE_SPLIT_TOKEN_RE.find_iter(block) {
        let tok = m.as_str();
        if tok.len() == 1 && matches!(tok.as_bytes()[0], b'.' | b'!' | b'?') {
            let after = &block[m.end()..];
            if !after.is_empty() && !after.chars().next().is_some_and(char::is_whitespace) {
                continue;
            }
        }
        if tok.eq_ignore_ascii_case("yet") && is_negated_yet(block, m.start()) {
            continue;
        }
        parts.push(&block[start..m.start()]);
        start = m.end();
    }
    parts.push(&block[start..]);
    parts
}

fn affirmative_block_text(block: &str, require_production: bool) -> String {
    let mut kept = Vec::new();
    for raw in split_block_clauses(block) {
        let clause = raw.trim();
        if clause.is_empty() {
            continue;
        }
        kept.extend(extract_affirmative_units_for_tenure(
            clause,
            require_production,
        ));
    }
    kept.join(" ")
}

/// Extract unrecognized content words in the tail of a tenure requirement (e.g. `cobol`,
/// `fortran`, `backend`, `leadership`) after stripping duration prefix, recognized tech skills,
/// and pure connector/scope filler words (H-R12-10, H-R13-9).
fn unverified_tenure_words(text: &str) -> Vec<String> {
    let tail = if let Some(pm) = VERIFIED_TENURE_PREFIX_RE.find(text) {
        &text[pm.end()..]
    } else if let Some(ym) = YEARS_RE.find(text) {
        &text[ym.end()..]
    } else {
        return Vec::new();
    };
    let hits = match_tech_skills_for_guardrails(tail);
    let mut chars: Vec<char> = tail.chars().collect();
    for h in hits {
        let s = h.start.min(chars.len());
        let e = h.end.min(chars.len());
        for ch in &mut chars[s..e] {
            *ch = ' ';
        }
    }
    let remainder: String = chars.into_iter().collect::<String>().to_lowercase();
    CLEAN_TENURE_WORD_RE
        .find_iter(&remainder)
        .map(|m| m.as_str().to_string())
        .filter(|w| !CLEAN_TENURE_ALLOWED_WORDS.contains(w.as_str()))
        .collect()
}

/// Returns `true` when any unverified requirement token (`cobol`, `fortran`, `backend`, etc.)
/// appears inside a negated/denied predicate in `resume` that applies to the requirement's skill
/// or to the domain in general (NOT an unrelated skill denial like `"I have never used Ruby for
/// backend development"` against `"5 years of Python for backend development"`, R15 `domain1_1`).
fn resume_denies_unverified_words(resume: &str, requirement: &str, words: &[String]) -> bool {
    if words.is_empty() {
        return false;
    }
    let req_skill_ids: HashSet<String> = match_tech_skills_for_guardrails(requirement)
        .into_iter()
        .map(|h| h.id)
        .collect();
    static CONTRAST_NOT_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)(?:,\s*|\bbut\s+)not\s+(?:in\s+|for\s+|on\s+|with\s+)?").unwrap()
    });
    for line in resume.lines() {
        for raw_clause in split_block_clauses(line) {
            for pred in split_independent_verb_predicates(raw_clause) {
                let clause = pred.trim();
                if clause.is_empty()
                    || has_third_party_actor(clause)
                    || THIRD_PARTY_SUBJECT_PREFIX_RE.is_match(clause)
                {
                    continue;
                }
                if let Some((_, cue_end)) = crate::guardrails::skill_guard::denial_cue_bytes(clause)
                {
                    let raw_tail = &clause[cue_end..];
                    if !req_skill_ids.is_empty() {
                        let tail_skills = match_tech_skills_for_guardrails(raw_tail);
                        if !tail_skills.is_empty()
                            && !tail_skills.iter().any(|h| req_skill_ids.contains(&h.id))
                        {
                            continue;
                        }
                    }
                    let denied_tail = raw_tail.to_lowercase();
                    if CLEAN_TENURE_WORD_RE
                        .find_iter(&denied_tail)
                        .any(|m| words.iter().any(|w| w == m.as_str()))
                    {
                        return true;
                    }
                } else if let Some(m) = CONTRAST_NOT_RE.find(clause) {
                    let raw_tail = &clause[m.end()..];
                    if !req_skill_ids.is_empty() {
                        let tail_skills = match_tech_skills_for_guardrails(raw_tail);
                        if !tail_skills.is_empty()
                            && !tail_skills.iter().any(|h| req_skill_ids.contains(&h.id))
                        {
                            continue;
                        }
                    }
                    let denied_tail = raw_tail.to_lowercase();
                    let first_three: Vec<&str> = CLEAN_TENURE_WORD_RE
                        .find_iter(&denied_tail)
                        .take(3)
                        .map(|tok| tok.as_str())
                        .collect();
                    if !first_three
                        .first()
                        .is_some_and(|&w| matches!(w, "only" | "just" | "yet" | "ever"))
                        && first_three
                            .iter()
                            .any(|&tok| words.iter().any(|w| w == tok))
                    {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// H-R11-9 & H-R12-10: Verify that a tenure clause contains ONLY duration + recognized tech skills
/// + pure connector/scope filler words so extra obligations (`in a leadership role`, `as a team
/// lead`, `and COBOL`, `and Fortran`) NEVER get overwritten by a partial skill tenure rescue.
fn clean_verified_tenure_clause(text: &str) -> bool {
    if !VERIFIED_TENURE_CLAUSE_RE.is_match(text) || UNVERIFIED_TENURE_EXTRA_RE.is_match(text) {
        return false;
    }
    let Some(pm) = VERIFIED_TENURE_PREFIX_RE.find(text) else {
        return false;
    };
    let tail = &text[pm.end()..];
    if match_tech_skills_for_guardrails(tail).is_empty() {
        return false;
    }
    unverified_tenure_words(text).is_empty()
}

fn match_value(text: &str, cap: &regex::Captures<'_>) -> Option<f64> {
    let whole = cap.get(0)?;
    // Reject malformed numeric or fractional fragments such as `.5 years`, `1,005 years`,
    // `1/2 years`, `1 / 2 years`, and Unicode `1⁄2 years`.
    if whole.start() > 0 {
        let prev = text.as_bytes()[whole.start() - 1];
        if prev == b'.' || prev == b',' || prev == b'/' {
            return None;
        }
    }
    let before = text[..whole.start()].trim_end();
    if before.ends_with('/') || before.ends_with('\u{2044}') || before.ends_with('\u{2215}') {
        return None;
    }
    let quantity = cap.get(1)?.as_str();
    let unit = cap.get(2).map_or("years", |m| m.as_str()).to_lowercase();
    let after = &text[whole.end()..];
    if NEGATIVE_TAIL_RE.is_match(before) || NEGATIVE_HEAD_RE.is_match(after) {
        return None;
    }
    let lowered = quantity.to_lowercase();
    let value = if lowered.starts_with('(') && lowered.ends_with(')') && lowered.len() >= 2 {
        &lowered[1..lowered.len() - 1]
    } else {
        lowered.split('(').next().unwrap_or("").trim()
    };
    let mut number = if value.as_bytes().first().is_some_and(u8::is_ascii_digit) {
        value.parse::<f64>().ok()?
    } else {
        let mut parts = WORD_SEP_RE.split(value);
        let first = parts.next()?;
        let rest = parts.next();
        if let Some(tens_idx) = TENS.iter().position(|&w| w == first) {
            let base = ((tens_idx + 2) * 10) as f64;
            let add = rest
                .and_then(|r| ONES.iter().position(|&w| w == r))
                .map_or(0.0, |i| (i + 1) as f64);
            base + add
        } else if let Some(ones_idx) = ONES.iter().position(|&w| w == first) {
            (ones_idx + 1) as f64
        } else if let Some(teens_idx) = TEENS.iter().position(|&w| w == first) {
            (teens_idx + 10) as f64
        } else {
            return None;
        }
    };
    if unit.starts_with("mo") {
        number /= 12.0;
    }
    if !number.is_finite() || !(0.0..=100.0).contains(&number) {
        return None;
    }
    Some(number)
}

fn year_match_spans(text: &str) -> Vec<(usize, usize, f64)> {
    let mut values = Vec::new();
    for cap in YEARS_RE.captures_iter(text) {
        if let (Some(whole), Some(v)) = (cap.get(0), match_value(text, &cap)) {
            values.push((whole.start(), whole.end(), v));
        }
    }
    values
}

fn year_matches(text: &str) -> Vec<f64> {
    year_match_spans(text)
        .into_iter()
        .map(|(_, _, v)| v)
        .collect()
}

/// Extract the first minimum required years threshold from `text`, if any.
#[must_use]
pub fn minimum_years(text: &str) -> Option<f64> {
    year_matches(text).into_iter().next()
}

static DEGREE_CONJUNCT_SPLIT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i);|\band\b").unwrap());
static IN_LIEU_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\bin\s+lieu\b").unwrap());

/// Returns `true` when `text` permits a degree or equivalent in lieu of duration.
///
/// Requires `in lieu`, educational equivalence directly substituting for the duration/experience
/// threshold itself (NOT `"Bachelor's degree or equivalent education and 5 years of Python"`), OR
/// an `or` connective linking a degree term on one side to duration/experience on the other.
#[must_use]
pub fn alternative(text: &str) -> bool {
    if !DEGREE_ALT_RE.is_match(text) {
        return false;
    }
    if IN_LIEU_RE.is_match(text) {
        return true;
    }
    // If an explicit conjunction separates a degree-only clause from a separate duration-only
    // clause (e.g. "Bachelor's degree or equivalent education and 5 years of Python" or
    // "Bachelor's degree and 5 years of experience with Python or Rust"), the duration is mandatory.
    let conjuncts: Vec<&str> = DEGREE_CONJUNCT_SPLIT_RE
        .split(text)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if conjuncts.len() >= 2 {
        let has_deg_only = conjuncts
            .iter()
            .any(|c| DEGREE_ALT_RE.is_match(c) && !YEARS_RE.is_match(c));
        let has_dur_only = conjuncts.iter().any(|c| {
            YEARS_RE.is_match(c) && !DEGREE_ALT_RE.is_match(c) && !ALT_EQUIV_RE.is_match(c)
        });
        if has_deg_only && has_dur_only {
            return false;
        }
    }
    if ALT_EQUIV_RE.is_match(text) {
        return true;
    }
    let has_dur_or_exp =
        |s: &str| YEARS_RE.is_match(s) || s.to_ascii_lowercase().contains("experience");
    for m in OR_WORD_RE.find_iter(text) {
        if MORE_AFTER_WS_RE.is_match(&text[m.end()..]) {
            continue;
        }
        let left = &text[..m.start()];
        let right = &text[m.end()..];
        let left_deg = DEGREE_ALT_RE.is_match(left);
        let right_deg = DEGREE_ALT_RE.is_match(right);
        let left_dur = has_dur_or_exp(left);
        let right_dur = has_dur_or_exp(right);
        if (left_deg && !left_dur && right_dur && !right_deg)
            || (left_dur && !left_deg && right_deg && !right_dur)
        {
            return true;
        }
    }
    false
}

fn union_months(intervals: &[&TimelineInterval]) -> i32 {
    let mut sorted: Vec<(i32, i32)> = intervals
        .iter()
        .map(|row| (row.start_month, row.end_month))
        .collect();
    sorted.sort_by_key(|&(start, _)| start);
    let mut end = 0i32;
    let mut months = 0i32;
    for (s, e) in sorted {
        let overlap_start = end.max(s);
        if e > overlap_start {
            months += e - overlap_start;
        }
        if e > end {
            end = e;
        }
    }
    months
}

fn preceding_role_title_start(
    resume: &str,
    tindex: &TextIndex,
    line_starts: &[usize],
    all_spans: &[(usize, usize)],
    line_start: usize,
) -> Option<usize> {
    if line_start == 0 {
        return None;
    }
    let previous_end = line_start - 1;
    let (previous_start, _) = line_bounds_for(
        line_starts,
        tindex.char_len(),
        previous_end.saturating_sub(1),
    );
    let previous = tindex.slice(resume, previous_start, previous_end);
    let span_idx = all_spans.partition_point(|&(cs, _)| cs < previous_start);
    let has_date_in_prev = all_spans
        .get(span_idx)
        .is_some_and(|&(cs, _)| cs < line_start);
    if !previous.is_empty()
        && !PREV_BULLET_RE.is_match(previous)
        && !ENDS_SENT_RE.is_match(previous)
        && !has_date_in_prev
        && ROLE_TERM_RE.is_match(previous)
    {
        Some(previous_start)
    } else {
        None
    }
}

fn find_sentence_period(s: &str, from_end: bool) -> Option<usize> {
    let bytes = s.as_bytes();
    if from_end {
        for i in (0..bytes.len()).rev() {
            if bytes[i] == b'.' && (i + 1 == bytes.len() || bytes[i + 1].is_ascii_whitespace()) {
                return Some(i);
            }
        }
        None
    } else {
        for i in 0..bytes.len() {
            if bytes[i] == b'.' && (i + 1 == bytes.len() || bytes[i + 1].is_ascii_whitespace()) {
                return Some(i);
            }
        }
        None
    }
}

fn same_line_role_boundary(between: &str) -> Option<usize> {
    // Cut before explicit same-line role delimiters shared with `timeline` (`;`, `|`, `•`, `▪`,
    // `◦`, `‣`), sentence-ending periods, or a new role title preceding the next role's date range.
    let delim = between.find(ROLE_LINE_DELIMITERS);
    let period = find_sentence_period(between, false);
    match (delim, period) {
        (Some(a), Some(b)) => return Some(a.min(b)),
        (Some(a), None) => return Some(a),
        (None, Some(b)) => return Some(b),
        (None, None) => {}
    }
    let mut cut: Option<usize> = None;
    for m in ROLE_TERM_RE.find_iter(between) {
        if m.start() > 0 {
            let before = between[..m.start()].trim_end();
            if before.ends_with(['.', ',', '-', ')', ']']) || !before.is_empty() {
                let candidate = before.rfind(['.', ',', ')']).map_or(m.start(), |p| p + 1);
                cut = Some(candidate);
                break;
            }
        }
    }
    cut
}

fn line_bounds_for(line_starts: &[usize], total_chars: usize, pos: usize) -> (usize, usize) {
    let idx = line_starts.partition_point(|&s| s <= pos);
    let start = if idx > 0 { line_starts[idx - 1] } else { 0 };
    let end = if idx < line_starts.len() {
        line_starts[idx].saturating_sub(1)
    } else {
        total_chars
    };
    (start, end)
}

fn same_line_prev_boundary(between: &str) -> Option<usize> {
    // Advance past the last explicit role separator shared with `timeline` or sentence-ending period
    // between the previous role's date and this role's date so earlier titles/skills never bleed forward.
    let delim = between
        .rfind(ROLE_LINE_DELIMITERS)
        .map(|pos| pos + between[pos..].chars().next().map_or(1, char::len_utf8));
    let period = find_sentence_period(between, true).map(|pos| pos + 1);
    match (delim, period) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

/// Find the byte offset of the first non-work section heading line (standalone OR inline
/// `Heading: body...` prefix) inside `tail` using the same normalized section classifier as
/// `timeline.rs` (handles markdown `## Volunteering`, `Volunteer Service`, `Volunteering: ...`,
/// `Extracurriculars: ...`, `Skills:`, `Education`, etc.).
fn find_tail_section_cutoff(tail: &str) -> Option<usize> {
    let mut offset = 0usize;
    for raw_line in tail.split('\n') {
        let trimmed = raw_line.trim();
        let is_non_work_heading = classify_section_heading(trimmed)
            .is_some_and(|cat| cat != SectionCategory::Work)
            || classify_inline_section_prefix(trimmed)
                .is_some_and(|(cat, _)| cat != SectionCategory::Work);
        if is_non_work_heading {
            return Some(offset);
        }
        offset += raw_line.len() + 1;
    }
    None
}

fn role_block<'a>(
    resume: &'a str,
    tindex: &TextIndex,
    line_starts: &[usize],
    all_spans: &[(usize, usize)],
    prefix_max_end: &[usize],
    row: &TimelineInterval,
) -> &'a str {
    let total_chars = tindex.char_len();
    let (line_start, line_end) = line_bounds_for(line_starts, total_chars, row.char_start);

    // O(log K) binary search + O(1) prefix-max lookup (zero linear prefix or newline scans).
    let before_end = all_spans.partition_point(|&(cs, _)| cs < row.char_start);
    let same_line_before = (before_end > 0 && prefix_max_end[before_end - 1] > line_start)
        .then(|| prefix_max_end[before_end - 1]);
    let after_start = all_spans.partition_point(|&(cs, _)| cs <= row.char_start);
    let next_row = all_spans.get(after_start).copied();

    let mut start = match same_line_before {
        Some(ce) => {
            let base = line_start.max(ce);
            if base < row.char_start {
                let between = tindex.slice(resume, base, row.char_start);
                if let Some(advance_b) = same_line_prev_boundary(between) {
                    let base_b = tindex.char_to_byte(base);
                    tindex.byte_to_char(base_b + advance_b)
                } else {
                    base
                }
            } else {
                base
            }
        }
        None => line_start,
    };
    let mut end = match next_row {
        Some((ns, _)) => {
            if ns < line_end {
                if ns > row.char_end {
                    let between = tindex.slice(resume, row.char_end, ns);
                    if let Some(cut_b) = same_line_role_boundary(between) {
                        let base_b = tindex.char_to_byte(row.char_end);
                        tindex.byte_to_char(base_b + cut_b)
                    } else {
                        ns
                    }
                } else {
                    ns
                }
            } else {
                let (next_line_start, _) = line_bounds_for(line_starts, total_chars, ns);
                // If `next_row` owns a preceding role-title line, end this role block BEFORE that title
                // so a role title is never attributed to both adjacent roles.
                let next_before_end = all_spans.partition_point(|&(cs, _)| cs < ns);
                let next_has_same_line_before =
                    next_before_end > 0 && prefix_max_end[next_before_end - 1] > next_line_start;
                let cut_at = if !next_has_same_line_before {
                    preceding_role_title_start(
                        resume,
                        tindex,
                        line_starts,
                        all_spans,
                        next_line_start,
                    )
                    .filter(|&title_start| title_start >= row.char_end)
                    .unwrap_or(next_line_start)
                } else {
                    next_line_start
                };
                row.char_end.max(cut_at)
            }
        }
        None => total_chars,
    };

    let tail = tindex.slice(resume, row.char_end, end);
    if let Some(sec_offset_b) = find_tail_section_cutoff(tail) {
        let tail_start_b = tindex.char_to_byte(row.char_end);
        end = tindex.byte_to_char(tail_start_b + sec_offset_b);
    }

    if same_line_before.is_none() {
        if let Some(title_start) =
            preceding_role_title_start(resume, tindex, line_starts, all_spans, start)
        {
            start = title_start;
        }
    }

    tindex.slice(resume, start, row.char_end.max(end))
}

/// Zero-clone DNF skill requirement representation keeping shared outer mandatory groups
/// (`prefix` + `suffix`) separate from per-branch groups (strictly O(P + B) memory & CPU).
struct SharedSkillDnf {
    shared: Vec<Vec<VersionedSkillItem>>,
    branches: Vec<Vec<Vec<VersionedSkillItem>>>,
}

impl SharedSkillDnf {
    fn is_empty(&self) -> bool {
        self.shared.is_empty() && self.branches.is_empty()
    }
}

/// H-R13-12 & R16 O(N) memory/CPU: Preserve top-level parenthesized skill OR grouping
/// (`"5 years of Python or (Java and Rust)"` / `"5 years of (Python or (Java and Rust))"`) as DNF
/// branches while keeping shared prefix/suffix groups separate (NEVER cloned per branch).
fn collect_required_skill_dnf_branches(
    requirement: &str,
    context: &TenureContext<'_>,
) -> SharedSkillDnf {
    if let Some(split) = split_top_level_parenthesized_or_branches(requirement) {
        let mut combined_shared = Vec::new();
        if !split.prefix.is_empty() {
            combined_shared.extend(required_skill_groups_versioned(split.prefix));
        }
        if !split.suffix.is_empty() {
            combined_shared.extend(required_skill_groups_versioned(split.suffix));
        }
        let shared = dedup_skill_groups(combined_shared);
        let parsed_branches: Vec<Vec<Vec<VersionedSkillItem>>> = split
            .branches
            .iter()
            .map(|b| required_skill_groups_versioned(b))
            .collect();
        if parsed_branches.len() >= 2 && parsed_branches.iter().any(|b| !b.is_empty()) {
            if let Some(explicit_ids) = context.required_skill_ids {
                let parsed_flat: HashSet<&str> = shared
                    .iter()
                    .flat_map(|g| g.iter().map(|it| it.id.as_str()))
                    .chain(
                        parsed_branches
                            .iter()
                            .flat_map(|b| b.iter().flat_map(|g| g.iter().map(|it| it.id.as_str()))),
                    )
                    .collect();
                let explicit_flat: HashSet<&str> =
                    explicit_ids.iter().map(String::as_str).collect();
                if parsed_flat == explicit_flat {
                    return SharedSkillDnf {
                        shared,
                        branches: parsed_branches,
                    };
                }
            } else {
                return SharedSkillDnf {
                    shared,
                    branches: parsed_branches,
                };
            }
        }
    }
    let single = collect_required_skill_groups_versioned(requirement, context);
    if single.is_empty() {
        SharedSkillDnf {
            shared: Vec::new(),
            branches: Vec::new(),
        }
    } else {
        SharedSkillDnf {
            shared: Vec::new(),
            branches: vec![single],
        }
    }
}

fn exposure_unit_rank(unit_str: &str) -> u8 {
    if unit_str.starts_with('y') {
        4
    } else if unit_str.starts_with("mo") || unit_str.starts_with("mth") {
        3
    } else if unit_str.starts_with("wk") || unit_str.starts_with("week") {
        2
    } else if unit_str.starts_with('d') {
        1
    } else {
        0
    }
}

/// Precompute sorted byte-start offsets of recognized tech skills in `text` ONCE (O(N)) so
/// `is_compound_duration_pair` checks `of/with/in/using <skill>` in O(log S) without ever
/// rescanning the remaining suffix (`R19 compound19` linear scaling fix).
fn precompute_skill_byte_starts(text: &str) -> Vec<usize> {
    let hits = match_tech_skills_for_guardrails(text);
    if hits.is_empty() {
        return Vec::new();
    }
    let idx = TextIndex::new(text);
    let mut starts: Vec<usize> = hits
        .into_iter()
        .map(|h| idx.char_to_byte(h.start))
        .collect();
    starts.sort_unstable();
    starts.dedup();
    starts
}

fn is_compound_duration_pair(
    text: &str,
    prev_end: usize,
    prev_unit_rank: u8,
    cur_start: usize,
    cur_end: usize,
    cur_unit_rank: u8,
    skill_starts: &[usize],
) -> bool {
    if prev_unit_rank <= cur_unit_rank {
        return false;
    }
    if !COMPOUND_DUR_JOIN_RE.is_match(&text[prev_end..cur_start]) {
        return false;
    }
    let after = &text[cur_end..];
    if let Some(m) = EXPOSURE_FOLLOWED_BY_PREP_RE.find(after) {
        let obj_start = cur_end + m.end();
        let pos = skill_starts.partition_point(|&s| s < obj_start);
        if let Some(&next_skill) = skill_starts.get(pos) {
            if next_skill < text.len()
                && next_skill.saturating_sub(obj_start) <= 32
                && !EXPOSURE_SUBUNIT_SPLIT_RE.is_match(&text[obj_start..next_skill])
            {
                return false;
            }
        }
    }
    true
}

/// Extract an explicit skill-exposure duration (in fractional months) stated directly inside an
/// affirmative skill clause (`"I used Python in production for only three months"`,
/// `"only two days"`, `"only a week"`, `"half a year"`, `"four-and-a-half years"`, `"five years
/// and six months"`, `"less than five years"`, `"under five years"`, `"less than 60 months"`,
/// R15 `focus/dnf0_0`, R16 `scope6..15`, R17 `extras/time15,19`, R18 `time6,11,14,23`, `half0,2`),
/// subtracting 0.5 months for strict upper bounds and summing descending compound durations.
fn explicit_exposure_cap_months(unit: &str) -> Option<f64> {
    static EXPOSURE_BEFORE_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(?:for(?:\s+(?:only|just|about|roughly|approximately|around|nearly|almost|under|less\s+than|fewer\s+than|below|short\s+of|(?:just\s+)?shy\s+of|not\s+quite|close\s+to|the\s+(?:last|past)|a\s+total\s+of))?|only|just|under|less\s+than|fewer\s+than|below|nearly|almost|short\s+of|(?:just\s+)?shy\s+of|not\s+quite|close\s+to)\s+$").unwrap()
    });
    static STRICT_UPPER_BOUND_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(?:less\s+than|fewer\s+than|under|below|short\s+of|(?:just\s+)?shy\s+of|not\s+quite|close\s+to|nearly|almost|just\s+under|barely)\s+$").unwrap()
    });
    static EXPOSURE_AFTER_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)^\s+(?:of|with|using|in|experience)\b|^\s*[.,;!?)]*\s*$").unwrap()
    });
    static AND_HALF_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)(?:[\s-]+and[\s-]+(?:(?:a|one)[\s-]+)?half|[\s-]+(?:1/2|½)|½)$").unwrap()
    });

    struct ParsedExposure {
        end: usize,
        unit_rank: u8,
        months: f64,
        strict_upper: bool,
    }
    let mut lazy_skill_starts: Option<Vec<usize>> = None;
    let mut parsed: Vec<ParsedExposure> = Vec::new();
    for cap in EXPOSURE_YEARS_RE.captures_iter(unit) {
        let whole = cap.get(0)?;
        let before = &unit[..whole.start()];
        let after = &unit[whole.end()..];
        if NEGATIVE_HEAD_RE.is_match(after) {
            continue;
        }
        let unit_str = cap.get(2).map_or("years", |m| m.as_str()).to_lowercase();
        let u_rank = exposure_unit_rank(&unit_str);
        let prev_compound = parsed.last().is_some_and(|p| {
            let starts =
                lazy_skill_starts.get_or_insert_with(|| precompute_skill_byte_starts(unit));
            is_compound_duration_pair(
                unit,
                p.end,
                p.unit_rank,
                whole.start(),
                whole.end(),
                u_rank,
                starts,
            )
        });
        let is_exposure = prev_compound
            || EXPOSURE_BEFORE_RE.is_match(before)
            || (EXPOSURE_AFTER_RE.is_match(after) && !before.trim_end().ends_with('-'));
        if !is_exposure {
            continue;
        }
        let is_strict_upper = STRICT_UPPER_BOUND_RE.is_match(before);
        let quantity = cap.get(1)?.as_str();
        let trailing_half = cap.get(3).is_some();
        let lowered = quantity.to_lowercase();
        let has_inline_half = AND_HALF_RE.is_match(&lowered);
        let base_lowered = if has_inline_half {
            AND_HALF_RE.replace(&lowered, "").into_owned()
        } else {
            lowered
        };
        let val_str = if base_lowered.starts_with('(')
            && base_lowered.ends_with(')')
            && base_lowered.len() >= 2
        {
            &base_lowered[1..base_lowered.len() - 1]
        } else {
            base_lowered.split('(').next().unwrap_or("").trim()
        };
        let mut num = if val_str.starts_with("half ")
            || val_str.starts_with("half\t")
            || val_str.starts_with("half-")
            || val_str == "half"
            || val_str == "a half"
            || val_str == "a-half"
            || val_str == "1/2"
            || val_str == "½"
        {
            0.5
        } else if val_str == "a" || val_str == "an" {
            1.0
        } else if val_str.as_bytes().first().is_some_and(u8::is_ascii_digit) {
            val_str.parse::<f64>().ok()?
        } else {
            let mut parts = WORD_SEP_RE.split(val_str);
            let first = parts.next()?;
            let rest = parts.next();
            if let Some(tens_idx) = TENS.iter().position(|&w| w == first) {
                let base = ((tens_idx + 2) * 10) as f64;
                let add = rest
                    .and_then(|r| ONES.iter().position(|&w| w == r))
                    .map_or(0.0, |i| (i + 1) as f64);
                base + add
            } else if let Some(ones_idx) = ONES.iter().position(|&w| w == first) {
                (ones_idx + 1) as f64
            } else if let Some(teens_idx) = TEENS.iter().position(|&w| w == first) {
                (teens_idx + 10) as f64
            } else {
                continue;
            }
        };
        if has_inline_half || trailing_half {
            num += 0.5;
        }
        if unit_str.starts_with('d') {
            num = num * 12.0 / 365.0;
        } else if unit_str.starts_with("wk") || unit_str.starts_with("week") {
            num = num * 12.0 / 52.0;
        } else if !unit_str.starts_with("mo") && !unit_str.starts_with("mth") {
            num *= 12.0;
        }
        if !num.is_finite() || num <= 0.0 || num > 1200.0 {
            continue;
        }
        if prev_compound {
            if let Some(prev) = parsed.last_mut() {
                prev.months = (prev.months + num).min(1200.0);
                prev.end = whole.end();
                prev.unit_rank = u_rank;
                continue;
            }
        }
        parsed.push(ParsedExposure {
            end: whole.end(),
            unit_rank: u_rank,
            months: num,
            strict_upper: is_strict_upper,
        });
    }
    let mut best_months: Option<f64> = None;
    for entry in parsed {
        let eff = if entry.strict_upper {
            (entry.months - 0.5).max(0.1)
        } else {
            entry.months
        };
        best_months = Some(best_months.map_or(eff, |prev| prev.max(eff)));
    }
    best_months
}

fn union_month_spans_f64(spans: &[(f64, f64)]) -> f64 {
    let mut sorted = spans.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut end = 0.0_f64;
    let mut months = 0.0_f64;
    for (s, e) in sorted {
        let overlap_start = end.max(s);
        if e > overlap_start {
            months += e - overlap_start;
        }
        if e > end {
            end = e;
        }
    }
    months
}

/// Precomputed per-subunit skill/version/exposure summary for a single work interval so DNF
/// evaluation across hundreds of branches runs in O(intervals + branches) time instead of
/// rescanning the resume per branch (R16 DNF CPU scaling & per-skill/per-version exposure caps).
struct PrecomputedSubunit {
    present: HashSet<String>,
    versions: HashMap<String, Vec<Vec<u32>>>,
    exposure_cap: Option<f64>,
}

struct PrecomputedWorkInterval {
    start_month: f64,
    role_months: f64,
    present: HashSet<String>,
    versions: HashMap<String, Vec<Vec<u32>>>,
    subunits: Vec<PrecomputedSubunit>,
}

fn precompute_work_intervals(
    requirement: &str,
    timeline: &Timeline,
    resume: &str,
) -> Vec<PrecomputedWorkInterval> {
    let work: Vec<&TimelineInterval> = timeline
        .intervals
        .iter()
        .filter(|row| row.kind == IntervalKind::Work)
        .collect();
    if work.is_empty() {
        return Vec::new();
    }
    let tindex = TextIndex::new(resume);
    let mut line_starts: Vec<usize> = vec![0];
    for (byte_idx, &b) in resume.as_bytes().iter().enumerate() {
        if b == b'\n' {
            line_starts.push(tindex.byte_to_char(byte_idx + 1));
        }
    }
    let mut all_spans: Vec<(usize, usize)> = timeline
        .intervals
        .iter()
        .map(|r| (r.char_start, r.char_end))
        .chain(
            timeline
                .excluded_intervals
                .iter()
                .map(|r| (r.char_start, r.char_end)),
        )
        .collect();
    all_spans.sort_by_key(|&(cs, _)| cs);
    let mut prefix_max_end: Vec<usize> = Vec::with_capacity(all_spans.len());
    let mut running_max = 0usize;
    for &(_, ce) in &all_spans {
        running_max = running_max.max(ce);
        prefix_max_end.push(running_max);
    }

    let require_prod = PROD_REQ_IN_TENURE_RE.is_match(requirement);
    let mut out = Vec::with_capacity(work.len());
    for &row in &work {
        let raw_block = role_block(
            resume,
            &tindex,
            &line_starts,
            &all_spans,
            &prefix_max_end,
            row,
        );
        let mut affirmative_units: Vec<String> = Vec::new();
        for raw_clause in split_block_clauses(raw_block) {
            let clause = raw_clause.trim();
            if clause.is_empty() {
                continue;
            }
            for unit in extract_affirmative_units_for_tenure(clause, require_prod) {
                affirmative_units.push(unit.into_owned());
            }
        }
        if affirmative_units.is_empty() {
            continue;
        }
        let mut block_ids: Vec<String> = Vec::new();
        let mut block_versions: HashMap<String, Vec<Vec<u32>>> = HashMap::new();
        let mut subunits: Vec<PrecomputedSubunit> = Vec::new();
        for unit in &affirmative_units {
            // R16 `time0,8`, `scope12,13`, R17 `extras/time0..2`, `months0`, R18 `time10,11,14`:
            // Count SEPARATE (non-compound) duration mentions in `unit` (checking descending time
            // unit rank and excluding `<dur> of <skill>`). Only split when >= 2 separate durations
            // exist, preserving intact quantity spans (`"four and a half years"`) and grouping
            // leading durationless skill lists with the duration they share.
            let dur_matches: Vec<(usize, usize, u8)> = EXPOSURE_YEARS_RE
                .captures_iter(unit)
                .filter_map(|cap| {
                    let whole = cap.get(0)?;
                    let unit_str = cap.get(2).map_or("years", |m| m.as_str()).to_lowercase();
                    Some((whole.start(), whole.end(), exposure_unit_rank(&unit_str)))
                })
                .collect();
            // R19 `compound19` O(N) fix: Precompute skill byte starts ONCE for `unit` and use a
            // single forward cursor over sorted `dur_matches` (zero suffix rescans).
            let unit_skill_starts = if dur_matches.len() >= 2 {
                precompute_skill_byte_starts(unit)
            } else {
                Vec::new()
            };
            let mut separate_dur_count = 0usize;
            for (idx, &(s, e, u_rank)) in dur_matches.iter().enumerate() {
                let is_compound_cont = idx > 0
                    && is_compound_duration_pair(
                        unit,
                        dur_matches[idx - 1].1,
                        dur_matches[idx - 1].2,
                        s,
                        e,
                        u_rank,
                        &unit_skill_starts,
                    );
                if !is_compound_cont {
                    separate_dur_count += 1;
                }
            }
            let pieces: Vec<String> = if separate_dur_count >= 2 {
                // Precompute intact skill byte spans ONCE (O(N)) so tight `/` never splits
                // slash-bearing skills (`CI/CD`, `PL/SQL`, `TCP/IP`, `UI/UX`, `TS/SCI`).
                let skill_byte_spans: Vec<(usize, usize)> = {
                    let hits = match_tech_skills_for_guardrails(unit);
                    if hits.is_empty() {
                        Vec::new()
                    } else {
                        let idx = TextIndex::new(unit);
                        let mut spans: Vec<(usize, usize)> = hits
                            .into_iter()
                            .map(|h| (idx.char_to_byte(h.start), idx.char_to_byte(h.end)))
                            .collect();
                        spans.sort_unstable();
                        spans
                    }
                };
                // Split on `EXPOSURE_SUBUNIT_SPLIT_RE` ONLY outside every intact duration span
                // and intact skill span using O(N) forward cursors.
                let mut raw_parts: Vec<&str> = Vec::new();
                let mut start = 0usize;
                let mut dur_cursor = 0usize;
                let mut skill_cursor = 0usize;
                let unit_bytes = unit.as_bytes();
                for m in EXPOSURE_SUBUNIT_SPLIT_RE.find_iter(unit) {
                    let tok = m.as_str();
                    while skill_cursor < skill_byte_spans.len()
                        && skill_byte_spans[skill_cursor].1 <= m.start()
                    {
                        skill_cursor += 1;
                    }
                    let inside_skill = skill_cursor < skill_byte_spans.len()
                        && m.start() >= skill_byte_spans[skill_cursor].0
                        && m.end() <= skill_byte_spans[skill_cursor].1;
                    if inside_skill {
                        continue;
                    }
                    while dur_cursor < dur_matches.len() && dur_matches[dur_cursor].1 <= m.start() {
                        dur_cursor += 1;
                    }
                    let inside_dur = dur_cursor < dur_matches.len()
                        && m.start() >= dur_matches[dur_cursor].0
                        && m.end() <= dur_matches[dur_cursor].1;
                    if inside_dur {
                        continue;
                    }
                    let prev_dur_ended_here =
                        dur_cursor > 0 && dur_matches[dur_cursor - 1].1 == m.start();
                    let next_starts_dur = LEADING_EXPOSURE_YEARS_RE.is_match(&unit[m.end()..]);
                    if tok == "+" {
                        let prev_b = m.start().checked_sub(1).map(|i| unit_bytes[i]);
                        let next_b = unit_bytes.get(m.end()).copied();
                        if next_b == Some(b'+')
                            || (prev_b.is_some_and(|b| b.is_ascii_digit() || b == b'+')
                                && !next_starts_dur)
                        {
                            continue;
                        }
                    } else if tok == "/" || tok == "-" {
                        let prev_b = m.start().checked_sub(1).map(|i| unit_bytes[i]);
                        let next_b = unit_bytes.get(m.end()).copied();
                        // R21 `r21/b6,b8,b9`, `r21/time5,6`: Protect tight compound tokens
                        // (`PL/SQL`, `UI/UX`, `TS/SCI`, `CI/CD`, `hands-on`, `1/2`) while still
                        // splitting when bounded by whitespace or directly adjacent to a duration
                        // (`3 months/Rust`, `3 months-Rust`, `3 months - Rust`).
                        let tight_word_pair = prev_b.is_some_and(|b| b.is_ascii_alphanumeric())
                            && next_b.is_some_and(|b| b.is_ascii_alphanumeric());
                        if tight_word_pair && !prev_dur_ended_here && !next_starts_dur {
                            continue;
                        }
                    }
                    let seg = unit[start..m.start()].trim();
                    if !seg.is_empty() {
                        raw_parts.push(seg);
                    }
                    start = m.end();
                }
                let tail = unit[start..].trim();
                if !tail.is_empty() {
                    raw_parts.push(tail);
                }
                let mut grouped: Vec<String> = Vec::with_capacity(raw_parts.len());
                let mut pending = String::new();
                for part in raw_parts {
                    let has_dur = EXPOSURE_YEARS_RE.is_match(part);
                    let has_skill = !match_tech_skills_for_guardrails(part).is_empty();
                    if has_dur && !has_skill && pending.is_empty() && !grouped.is_empty() {
                        if let Some(prev) = grouped.last_mut() {
                            prev.push_str(" and ");
                            prev.push_str(part);
                        }
                        continue;
                    }
                    if !pending.is_empty() {
                        pending.push_str(" and ");
                    }
                    pending.push_str(part);
                    if has_dur {
                        grouped.push(std::mem::take(&mut pending));
                    }
                }
                if !pending.is_empty() {
                    grouped.push(pending);
                }
                grouped
            } else {
                vec![unit.clone()]
            };
            for piece in &pieces {
                let hits = match_tech_skills_for_guardrails(piece);
                let mut u_ids = Vec::with_capacity(hits.len());
                let mut u_versions: HashMap<String, Vec<Vec<u32>>> = HashMap::new();
                for h in hits {
                    if let Some(ref ver) = h.version {
                        if let Some(vparts) = parse_version_parts(ver) {
                            u_versions
                                .entry(h.id.clone())
                                .or_default()
                                .push(vparts.clone());
                            block_versions.entry(h.id.clone()).or_default().push(vparts);
                        }
                    }
                    block_ids.push(h.id.clone());
                    u_ids.push(h.id);
                }
                if u_ids.is_empty() {
                    continue;
                }
                let u_present: HashSet<String> =
                    expand_verified_skills(&u_ids).into_iter().collect();
                let exposure_cap = explicit_exposure_cap_months(piece);
                subunits.push(PrecomputedSubunit {
                    present: u_present,
                    versions: u_versions,
                    exposure_cap,
                });
            }
        }
        let present: HashSet<String> = expand_verified_skills(&block_ids).into_iter().collect();
        out.push(PrecomputedWorkInterval {
            start_month: f64::from(row.start_month),
            role_months: f64::from((row.end_month - row.start_month).max(0)),
            present,
            versions: block_versions,
            subunits,
        });
    }
    out
}

fn interval_group_matched_and_cap(
    interval: &PrecomputedWorkInterval,
    group: &[VersionedSkillItem],
    denied_items: &HashSet<(String, Option<Vec<u32>>, bool)>,
    require_explicit_version_match: bool,
) -> Option<f64> {
    let matched = group.iter().any(|item| {
        if denied_items.contains(&(item.id.clone(), item.version_parts.clone(), item.at_least)) {
            return false;
        }
        if !interval.present.contains(&item.id) {
            return false;
        }
        if let Some(ref req_ver) = item.version_parts {
            match interval.versions.get(&item.id) {
                Some(seen) if !seen.is_empty() => seen.iter().any(|v| {
                    version_satisfies(v, req_ver, item.at_least, require_explicit_version_match)
                }),
                _ => !require_explicit_version_match,
            }
        } else {
            true
        }
    });
    if !matched {
        return None;
    }
    // R16 `vers0,1,2,5`: Only count a subunit toward an item's exposure cap when it matches BOTH
    // the skill ID AND any required version constraint (`Java 8` or unversioned `Java` must NOT
    // count as unbounded `Java 17`).
    let mut saw_unbounded = false;
    let mut max_bounded: Option<f64> = None;
    for sub in &interval.subunits {
        let sub_matches_group = group.iter().any(|it| {
            if !sub.present.contains(&it.id) {
                return false;
            }
            if let Some(ref req_ver) = it.version_parts {
                match sub.versions.get(&it.id) {
                    Some(seen) if !seen.is_empty() => seen.iter().any(|v| {
                        version_satisfies(v, req_ver, it.at_least, require_explicit_version_match)
                    }),
                    _ => !require_explicit_version_match,
                }
            } else {
                true
            }
        });
        if sub_matches_group {
            if let Some(m) = sub.exposure_cap {
                max_bounded = Some(max_bounded.map_or(m, |p| p.max(m)));
            } else {
                saw_unbounded = true;
            }
        }
    }
    let cap = if saw_unbounded {
        interval.role_months
    } else if let Some(bm) = max_bounded {
        interval.role_months.min(bm)
    } else {
        interval.role_months
    };
    Some(cap)
}

fn precompute_shared_caps(
    intervals: &[PrecomputedWorkInterval],
    shared: &[Vec<VersionedSkillItem>],
    denied_items: &HashSet<(String, Option<Vec<u32>>, bool)>,
    require_explicit_version_match: bool,
) -> Vec<Option<f64>> {
    intervals
        .iter()
        .map(|iv| {
            let mut cap = iv.role_months;
            for group in shared {
                let gcap = interval_group_matched_and_cap(
                    iv,
                    group,
                    denied_items,
                    require_explicit_version_match,
                )?;
                cap = cap.min(gcap);
            }
            Some(cap)
        })
        .collect()
}

fn verified_work_years_with_precomputed(
    intervals: &[PrecomputedWorkInterval],
    outer_shared_caps: Option<&[Option<f64>]>,
    denied_items: &HashSet<(String, Option<Vec<u32>>, bool)>,
    dnf: &SharedSkillDnf,
    require_explicit_version_match: bool,
) -> f64 {
    if intervals.is_empty() {
        return 0.0;
    }
    let shared_caps: Vec<Option<f64>> = intervals
        .iter()
        .enumerate()
        .map(|(idx, iv)| {
            let mut cap = match outer_shared_caps {
                Some(outer) => outer[idx]?,
                None => iv.role_months,
            };
            for group in &dnf.shared {
                let gcap = interval_group_matched_and_cap(
                    iv,
                    group,
                    denied_items,
                    require_explicit_version_match,
                )?;
                cap = cap.min(gcap);
            }
            Some(cap)
        })
        .collect();

    if dnf.branches.is_empty() {
        let spans: Vec<(f64, f64)> = intervals
            .iter()
            .zip(shared_caps.iter())
            .filter_map(|(iv, cap)| cap.map(|c| (iv.start_month, iv.start_month + c)))
            .collect();
        return union_month_spans_f64(&spans) / 12.0;
    }

    let mut best_years = 0.0_f64;
    for branch_groups in &dnf.branches {
        if branch_groups.is_empty() {
            continue;
        }
        let mut matching_spans: Vec<(f64, f64)> = Vec::new();
        for (iv, &shared_cap_opt) in intervals.iter().zip(shared_caps.iter()) {
            let Some(mut capped_months) = shared_cap_opt else {
                continue;
            };
            let mut all_ok = true;
            for group in branch_groups {
                if let Some(gcap) = interval_group_matched_and_cap(
                    iv,
                    group,
                    denied_items,
                    require_explicit_version_match,
                ) {
                    capped_months = capped_months.min(gcap);
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                matching_spans.push((iv.start_month, iv.start_month + capped_months));
            }
        }
        let y = union_month_spans_f64(&matching_spans) / 12.0;
        if y > best_years {
            best_years = y;
        }
    }
    best_years
}

fn verified_work_years_dnf(
    requirement: &str,
    timeline: &Timeline,
    resume: &str,
    dnf: &SharedSkillDnf,
    require_explicit_version_match: bool,
) -> f64 {
    if dnf.is_empty() {
        return verified_role_term_work_years(requirement, timeline, resume);
    }
    let intervals = precompute_work_intervals(requirement, timeline, resume);
    if intervals.is_empty() {
        return 0.0;
    }
    let denied_items = unrepaired_denied_skill_items(requirement, resume);
    verified_work_years_with_precomputed(
        &intervals,
        None,
        &denied_items,
        dnf,
        require_explicit_version_match,
    )
}

fn collect_required_skill_groups_versioned(
    requirement: &str,
    context: &TenureContext<'_>,
) -> Vec<Vec<VersionedSkillItem>> {
    let parsed = required_skill_groups_versioned(requirement);
    if let Some(explicit_ids) = context.required_skill_ids {
        let mut seen = HashSet::new();
        let mut fallback_groups = Vec::new();
        for id in explicit_ids {
            if seen.insert(id.clone()) {
                fallback_groups.push(vec![VersionedSkillItem {
                    id: id.clone(),
                    version_parts: None,
                    at_least: false,
                }]);
            }
        }
        let parsed_flat: HashSet<&str> = parsed
            .iter()
            .flat_map(|g| g.iter().map(|it| it.id.as_str()))
            .collect();
        let explicit_flat: HashSet<&str> = seen.iter().map(String::as_str).collect();
        if !parsed.is_empty() && parsed_flat == explicit_flat {
            return parsed;
        }
        return fallback_groups;
    }
    parsed
}

fn verified_role_term_work_years(requirement: &str, timeline: &Timeline, resume: &str) -> f64 {
    let work: Vec<&TimelineInterval> = timeline
        .intervals
        .iter()
        .filter(|row| row.kind == IntervalKind::Work)
        .collect();
    if work.is_empty() {
        return 0.0;
    }
    let tindex = TextIndex::new(resume);
    let mut line_starts: Vec<usize> = vec![0];
    for (byte_idx, &b) in resume.as_bytes().iter().enumerate() {
        if b == b'\n' {
            line_starts.push(tindex.byte_to_char(byte_idx + 1));
        }
    }
    let mut all_spans: Vec<(usize, usize)> = timeline
        .intervals
        .iter()
        .map(|r| (r.char_start, r.char_end))
        .chain(
            timeline
                .excluded_intervals
                .iter()
                .map(|r| (r.char_start, r.char_end)),
        )
        .collect();
    all_spans.sort_by_key(|&(cs, _)| cs);
    let mut prefix_max_end: Vec<usize> = Vec::with_capacity(all_spans.len());
    let mut running_max = 0usize;
    for &(_, ce) in &all_spans {
        running_max = running_max.max(ce);
        prefix_max_end.push(running_max);
    }

    let require_prod = PROD_REQ_IN_TENURE_RE.is_match(requirement);
    let mut terms = Vec::new();
    let req_lower = requirement.to_lowercase();
    for m in ROLE_TERM_RE.find_iter(&req_lower) {
        let norm = m
            .as_str()
            .replace("engineering", "engineer")
            .replace("management", "manager")
            .replace("leadership", "lead");
        if !terms.contains(&norm) {
            terms.push(norm);
        }
    }
    if terms.is_empty() {
        return 0.0;
    }
    let mut matching = Vec::new();
    for &row in &work {
        let block = affirmative_block_text(
            role_block(
                resume,
                &tindex,
                &line_starts,
                &all_spans,
                &prefix_max_end,
                row,
            ),
            require_prod,
        )
        .to_lowercase();
        if !block.is_empty() && terms.iter().any(|t| block.contains(t.as_str())) {
            matching.push(row);
        }
    }
    f64::from(union_months(&matching)) / 12.0
}

/// Check whether `dnf` skills appear ONLY in excluded/non-work intervals when zero paid
/// `Work` intervals matched them (`skill_years == 0.0`).
fn required_skill_dnf_only_in_excluded_intervals(
    timeline: &Timeline,
    resume: &str,
    dnf: &SharedSkillDnf,
) -> bool {
    if timeline.excluded_intervals.is_empty() || dnf.is_empty() {
        return false;
    }
    let tindex = TextIndex::new(resume);
    let mut line_starts: Vec<usize> = vec![0];
    for (byte_idx, &b) in resume.as_bytes().iter().enumerate() {
        if b == b'\n' {
            line_starts.push(tindex.byte_to_char(byte_idx + 1));
        }
    }
    let mut all_spans: Vec<(usize, usize)> = timeline
        .intervals
        .iter()
        .map(|r| (r.char_start, r.char_end))
        .chain(
            timeline
                .excluded_intervals
                .iter()
                .map(|r| (r.char_start, r.char_end)),
        )
        .collect();
    all_spans.sort_by_key(|&(cs, _)| cs);
    let mut prefix_max_end: Vec<usize> = Vec::with_capacity(all_spans.len());
    let mut running_max = 0usize;
    for &(_, ce) in &all_spans {
        running_max = running_max.max(ce);
        prefix_max_end.push(running_max);
    }

    let mut excluded_skills: HashSet<String> = HashSet::new();
    for ex in &timeline.excluded_intervals {
        let proxy = TimelineInterval {
            quote: ex.quote.clone(),
            char_start: ex.char_start,
            char_end: ex.char_end,
            start_month: ex.start_month,
            end_month: ex.end_month,
            kind: IntervalKind::Work,
        };
        let block = role_block(
            resume,
            &tindex,
            &line_starts,
            &all_spans,
            &prefix_max_end,
            &proxy,
        );
        let ids: Vec<String> = match_tech_skills_for_guardrails(block)
            .into_iter()
            .map(|h| h.id)
            .collect();
        for id in expand_verified_skills(&ids) {
            excluded_skills.insert(id);
        }
    }
    let shared_in_ex = dnf
        .shared
        .iter()
        .any(|g| g.iter().any(|item| excluded_skills.contains(&item.id)));
    if dnf.branches.is_empty() {
        return shared_in_ex;
    }
    dnf.branches.iter().all(|groups| {
        shared_in_ex
            || groups
                .iter()
                .any(|g| g.iter().any(|item| excluded_skills.contains(&item.id)))
    })
}

/// Zero-copy split of a duration-introducing `or` expression preserving shared outer prefix/suffix
/// obligations (`"(3 years of Java or 5 years of Rust) and Python"`, R16 `logic0_3..2_3`).
pub(crate) struct DurationOrSplit<'a> {
    pub prefix: &'a str,
    pub branches: Vec<&'a str>,
    pub suffix: &'a str,
}

/// Split top-level duration-introducing `or` alternatives in strictly O(N) time (retaining running
/// paren depth in one pass, reusing duration byte offsets in O(1) per paren pair, and
/// short-circuiting immediately when `< 2` durations exist), while preserving any mandatory outer
/// `prefix`/`suffix` outside a parenthesized duration choice.
pub(crate) fn split_or_duration_branches(requirement: &str) -> Option<DurationOrSplit<'_>> {
    let trimmed = requirement.trim().trim_end_matches(['.', '!', ';']).trim();
    let peeled = peel_outer_parens(trimmed);
    let dur_spans = year_match_spans(peeled);
    if dur_spans.len() < 2 {
        return None;
    }
    fn split_at_depth_zero(text: &str) -> Vec<&str> {
        let bytes = text.as_bytes();
        let mut depth = 0i32;
        let mut cursor = 0usize;
        let mut top_level_cuts = Vec::new();
        for m in OR_WORD_RE.find_iter(text) {
            for &b in &bytes[cursor..m.start()] {
                match b {
                    b'(' => depth += 1,
                    b')' => depth = (depth - 1).max(0),
                    _ => {}
                }
            }
            cursor = m.start();
            if depth == 0 && !MORE_AFTER_WS_RE.is_match(&text[m.end()..]) {
                top_level_cuts.push((m.start(), m.end()));
            }
        }
        if top_level_cuts.is_empty() {
            return Vec::new();
        }
        let mut branches = Vec::new();
        let mut branch_start = 0usize;
        for idx in 0..top_level_cuts.len() {
            let (cut_s, cut_e) = top_level_cuts[idx];
            let next_cut_s = top_level_cuts.get(idx + 1).map_or(text.len(), |&(s, _)| s);
            let right_seg = &text[cut_e..next_cut_s];
            if !year_matches(right_seg).is_empty() {
                let left = text[branch_start..cut_s]
                    .trim()
                    .trim_end_matches([',', ';'])
                    .trim();
                if !left.is_empty() {
                    branches.push(left);
                }
                branch_start = cut_e;
            }
        }
        let tail = text[branch_start..]
            .trim()
            .trim_end_matches([',', ';'])
            .trim();
        if !tail.is_empty() {
            branches.push(tail);
        }
        // R18 `r18/logic10_1`: Allow compound conjunctive duration arms inside OR disjunctions
        // (`"(3 years of Java and 8 years of Rust) or 9 years of Java"`) by requiring >= 1
        // duration per branch instead of strictly 1.
        if branches.len() >= 2 && branches.iter().all(|b| !year_matches(b).is_empty()) {
            branches
        } else {
            Vec::new()
        }
    }

    let direct = split_at_depth_zero(peeled);
    if direct.len() >= 2 {
        return Some(DurationOrSplit {
            prefix: "",
            branches: direct,
            suffix: "",
        });
    }
    // R17 `r17_parens`: O(1) check per top-level paren pair using precomputed duration span bounds.
    let first_dur_start = dur_spans[0].0;
    let last_dur_end = dur_spans[dur_spans.len() - 1].1;
    let bytes = peeled.as_bytes();
    let mut depth = 0i32;
    let mut open_pos: Option<usize> = None;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => {
                if depth == 0 {
                    open_pos = Some(i);
                }
                depth += 1;
            }
            b')' if depth > 0 => {
                depth -= 1;
                if depth == 0 {
                    if let Some(start) = open_pos.take() {
                        if start < first_dur_start && last_dur_end <= i {
                            let prefix = &peeled[..start];
                            let suffix = &peeled[i + 1..];
                            let inner = peel_outer_parens(&peeled[start + 1..i]);
                            let inner_branches = split_at_depth_zero(inner);
                            if inner_branches.len() >= 2 {
                                return Some(DurationOrSplit {
                                    prefix,
                                    branches: inner_branches,
                                    suffix,
                                });
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    None
}

/// Split top-level conjunctive multi-duration requirements (including parenthesized, punctuated,
/// and wrapper-prefixed forms such as `"(3 years of Python and 8 years of Rust)."`, `"Must have
/// (3 years of Java and 8 years of Rust)"`, and `"(3+ years of Java and 8+ years of Rust)"`,
/// R15 `duration5` & R17 `extras/logic0,1,7,9`) into individual duration-bearing conjuncts in
/// strictly O(N) time so EVERY conjunct is enforced.
fn split_and_duration_clauses(requirement: &str) -> (bool, Vec<&str>) {
    let trimmed = requirement.trim().trim_end_matches(['.', '!', ';']).trim();
    let peeled = peel_outer_parens(trimmed);
    let dur_spans = year_match_spans(peeled);
    if dur_spans.len() < 2 {
        return (false, Vec::new());
    }
    fn split_at_depth_zero(text: &str) -> Vec<&str> {
        let bytes = text.as_bytes();
        let mut depth = 0i32;
        let mut cursor = 0usize;
        let mut cuts = Vec::new();
        for m in AND_CONJUNCT_SEP_RE.find_iter(text) {
            for &b in &bytes[cursor..m.start()] {
                match b {
                    b'(' => depth += 1,
                    b')' => depth = (depth - 1).max(0),
                    _ => {}
                }
            }
            cursor = m.start();
            if depth == 0 {
                // R18/R19/R20/R21 `r18/logic5_1`, `r20/logic3_0`, `r21/logic9_0` & O(1) version-plus
                // scaling: Allow tight `+` separators right after a version (`Java 17+8 years`) or
                // `C++` (`C+++8 years`) using start-anchored `LEADING_YEARS_RE` (strictly O(1),
                // zero suffix rescan on repeated `Java 17+ Java 17+ ...`) while preserving `3+ years`
                // and `C++`.
                if m.as_str() == "+" {
                    let prev_b = m.start().checked_sub(1).map(|i| bytes[i]);
                    let next_b = bytes.get(m.end()).copied();
                    if next_b == Some(b'+') {
                        continue;
                    }
                    if prev_b.is_some_and(|b| b.is_ascii_digit() || b == b'+') {
                        let after_plus = text[m.end()..].trim_start();
                        if !LEADING_YEARS_RE.is_match(after_plus) {
                            continue;
                        }
                    }
                }
                cuts.push((m.start(), m.end()));
            }
        }
        if cuts.is_empty() {
            return Vec::new();
        }
        let mut clauses = Vec::new();
        let mut clause_start = 0usize;
        for idx in 0..cuts.len() {
            let (cut_s, cut_e) = cuts[idx];
            let next_cut_s = cuts.get(idx + 1).map_or(text.len(), |&(s, _)| s);
            let right_seg = &text[cut_e..next_cut_s];
            if !year_matches(right_seg).is_empty() {
                let left = text[clause_start..cut_s]
                    .trim()
                    .trim_end_matches([',', ';'])
                    .trim();
                if !left.is_empty() {
                    clauses.push(left);
                }
                clause_start = cut_e;
            }
        }
        let tail = text[clause_start..]
            .trim()
            .trim_end_matches([',', ';'])
            .trim();
        if !tail.is_empty() {
            clauses.push(tail);
        }
        if clauses.len() >= 2 && clauses.iter().all(|c| !year_matches(c).is_empty()) {
            clauses
        } else {
            Vec::new()
        }
    }

    let direct = split_at_depth_zero(peeled);
    if direct.len() >= 2 {
        return (false, direct);
    }
    let first_dur_start = dur_spans[0].0;
    let last_dur_end = dur_spans[dur_spans.len() - 1].1;
    let bytes = peeled.as_bytes();
    let mut depth = 0i32;
    let mut open_pos: Option<usize> = None;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => {
                if depth == 0 {
                    open_pos = Some(i);
                }
                depth += 1;
            }
            b')' if depth > 0 => {
                depth -= 1;
                if depth == 0 {
                    if let Some(start) = open_pos.take() {
                        if start < first_dur_start && last_dur_end <= i {
                            let prefix = &peeled[..start];
                            let suffix = &peeled[i + 1..];
                            let inner = peel_outer_parens(&peeled[start + 1..i]);
                            let inner_clauses = split_at_depth_zero(inner);
                            if inner_clauses.len() >= 2 {
                                let outer_prod = PROD_REQ_IN_TENURE_RE.is_match(prefix)
                                    || PROD_REQ_IN_TENURE_RE.is_match(suffix);
                                return (outer_prod, inner_clauses);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    (false, Vec::new())
}

fn label_rank(label: Label) -> u8 {
    match label {
        Label::Supported => 3,
        Label::Partial => 2,
        Label::NotEvidenced => 1,
        Label::Contradicted => 0,
    }
}

/// Apply the deterministic tenure-duration guardrail to a neural requirement label.
#[must_use]
pub fn tenure_guard(
    label: Label,
    requirement: &str,
    timeline: &Timeline,
    context: &TenureContext<'_>,
) -> TenureGuardResult {
    let matches = year_matches(requirement);
    let Some(&minimum) = matches.first() else {
        return TenureGuardResult {
            label,
            duration: None,
            rule: None,
        };
    };

    // Multi-duration requirements: first check disjunctive duration alternatives (`3 years of
    // Python or 5 years of Rust`, `(3 years of Java or 5 years of Rust) and Python`,
    // `5 years of (Python or (Java and Rust)) or 8 years of Go`), then conjunctive multi-duration
    // clauses (`(3 years of Python and 8 years of Rust)`).
    if matches.len() >= 2 {
        if let Some(or_split) = split_or_duration_branches(requirement) {
            let branch_ctx = TenureContext {
                resume: context.resume,
                required_skill_ids: None,
                denied: context.denied,
            };
            let mut outer_shared = Vec::new();
            if !or_split.prefix.is_empty() {
                outer_shared.extend(required_skill_groups_versioned(or_split.prefix));
            }
            if !or_split.suffix.is_empty() {
                outer_shared.extend(required_skill_groups_versioned(or_split.suffix));
            }
            let outer_shared = dedup_skill_groups(outer_shared);
            let outer_prod = PROD_REQ_IN_TENURE_RE.is_match(or_split.prefix)
                || PROD_REQ_IN_TENURE_RE.is_match(or_split.suffix);

            // R17 Outer O(P + B) memory & CPU: Compute `work_ids`, `denied_items`, work intervals,
            // and `outer_shared` caps ONCE before the branch loop — NEVER clone `outer_shared` per
            // branch and NEVER re-run `analyze_skill_inner` per branch.
            let (work_ids, denied_items) = context
                .resume
                .map(|res| affirmative_work_and_denied_items(requirement, res))
                .unwrap_or_default();
            let outer_shared_unversioned_in_work = outer_shared.iter().all(|g| {
                g.iter()
                    .any(|it| it.version_parts.is_none() && work_ids.contains(&it.id))
            });
            let mut cached_intervals_non_prod: Option<(
                Vec<PrecomputedWorkInterval>,
                Vec<Option<f64>>,
            )> = None;
            let mut cached_intervals_prod: Option<(
                Vec<PrecomputedWorkInterval>,
                Vec<Option<f64>>,
            )> = None;

            let branch_infos: Vec<(&str, f64, SharedSkillDnf, f64)> = or_split
                .branches
                .into_iter()
                .map(|branch| {
                    let b_min = minimum_years(branch).unwrap_or(0.0);
                    let b_dnf = collect_required_skill_dnf_branches(branch, &branch_ctx);
                    let b_prod = outer_prod || PROD_REQ_IN_TENURE_RE.is_match(branch);
                    let b_years = if let Some(resume) = context.resume {
                        if b_dnf.is_empty() && outer_shared.is_empty() {
                            let effective_req = if b_prod && !PROD_REQ_IN_TENURE_RE.is_match(branch)
                            {
                                std::borrow::Cow::Owned(format!("production {branch}"))
                            } else {
                                std::borrow::Cow::Borrowed(branch)
                            };
                            verified_role_term_work_years(&effective_req, timeline, resume)
                        } else {
                            let cache = if b_prod {
                                cached_intervals_prod.get_or_insert_with(|| {
                                    let ivs =
                                        precompute_work_intervals("production", timeline, resume);
                                    let ocaps = precompute_shared_caps(
                                        &ivs,
                                        &outer_shared,
                                        &denied_items,
                                        true,
                                    );
                                    (ivs, ocaps)
                                })
                            } else {
                                cached_intervals_non_prod.get_or_insert_with(|| {
                                    let ivs = precompute_work_intervals("", timeline, resume);
                                    let ocaps = precompute_shared_caps(
                                        &ivs,
                                        &outer_shared,
                                        &denied_items,
                                        true,
                                    );
                                    (ivs, ocaps)
                                })
                            };
                            verified_work_years_with_precomputed(
                                &cache.0,
                                Some(&cache.1),
                                &denied_items,
                                &b_dnf,
                                true,
                            )
                        }
                    } else {
                        0.0
                    };
                    (branch, b_min, b_dnf, b_years)
                })
                .collect();
            let any_branch_has_evidence = branch_infos.iter().any(|(_, _, _, y)| *y > 0.0);
            let any_positive_shortfall = timeline.confidence == TimelineConfidence::Complete
                && branch_infos.iter().any(|(b, b_min, _, _)| {
                    *b_min > 0.0 && !alternative(b) && timeline.career_years < *b_min
                });

            let mut best: Option<(TenureGuardResult, f64)> = None;
            for (branch, b_min, b_dnf, b_years) in branch_infos {
                // R18 `r18/logic10_1`, `extras/logic5,13`: When a disjunctive branch itself holds
                // multiple conjunctive durations (`"(3 years of Java and 8 years of Rust)"`),
                // evaluate every conjunct recursively before comparing OR branches.
                let branch_dur_count = year_matches(branch).len();
                let has_any_skills = !b_dnf.is_empty() || !outer_shared.is_empty();
                let b_has_work_mention = context.resume.is_some() && {
                    let shared_ok = outer_shared_unversioned_in_work
                        && b_dnf.shared.iter().all(|g| {
                            g.iter()
                                .any(|it| it.version_parts.is_none() && work_ids.contains(&it.id))
                        });
                    shared_ok
                        && (b_dnf.branches.is_empty()
                            || b_dnf.branches.iter().any(|groups| {
                                !groups.is_empty()
                                    && groups.iter().all(|g| {
                                        g.iter().any(|it| {
                                            it.version_parts.is_none() && work_ids.contains(&it.id)
                                        })
                                    })
                            }))
                };
                let res = if branch_dur_count >= 2 {
                    let effective_branch = if outer_prod && !PROD_REQ_IN_TENURE_RE.is_match(branch)
                    {
                        std::borrow::Cow::Owned(format!("production {branch}"))
                    } else {
                        std::borrow::Cow::Borrowed(branch)
                    };
                    let mut inner = tenure_guard(label, &effective_branch, timeline, &branch_ctx);
                    if !outer_shared.is_empty()
                        && inner.label == Label::Supported
                        && timeline.confidence == TimelineConfidence::Complete
                        && !alternative(branch)
                        && b_years <= 0.0
                        && !b_has_work_mention
                    {
                        inner.label = Label::Partial;
                        inner.rule = Some("skill_tenure_shortfall".to_string());
                        if let Some(ref mut d) = inner.duration {
                            d.years = 0.0;
                        }
                    }
                    inner
                } else if b_min <= 0.0 {
                    // Non-positive branch (e.g. "0 years of Python"): treat as a non-duration
                    // skill alternative that still requires actual work evidence (`b_years > 0.0`),
                    // NEVER emits `DurationInfo { required: 0.0 }`, and NEVER preserves Supported
                    // when absent from qualifying work (M-R11-8, M-R13-6).
                    if matches!(label, Label::Partial | Label::Contradicted)
                        && !context.denied
                        && timeline.confidence == TimelineConfidence::Complete
                        && !alternative(branch)
                        && has_any_skills
                        && clean_verified_tenure_clause(branch)
                        && b_years > 0.0
                    {
                        TenureGuardResult {
                            label: Label::Supported,
                            duration: None,
                            rule: Some("tenure_verified_work_rescue".to_string()),
                        }
                    } else if label == Label::Supported
                        && timeline.confidence == TimelineConfidence::Complete
                        && !alternative(branch)
                        && has_any_skills
                        && b_years <= 0.0
                        && (any_branch_has_evidence
                            || any_positive_shortfall
                            || !b_has_work_mention)
                    {
                        TenureGuardResult {
                            label: Label::Partial,
                            duration: None,
                            rule: Some("skill_tenure_shortfall".to_string()),
                        }
                    } else {
                        TenureGuardResult {
                            label,
                            duration: None,
                            rule: None,
                        }
                    }
                } else if matches!(label, Label::Partial | Label::Contradicted)
                    && !context.denied
                    && timeline.confidence == TimelineConfidence::Complete
                    && !alternative(branch)
                    && has_any_skills
                    && clean_verified_tenure_clause(branch)
                    && b_years >= b_min
                {
                    TenureGuardResult {
                        label: Label::Supported,
                        duration: Some(DurationInfo {
                            years: timeline.career_years,
                            required: b_min,
                            timeline_confidence: timeline.confidence,
                        }),
                        rule: Some("tenure_verified_work_rescue".to_string()),
                    }
                } else if label == Label::Supported
                    && timeline.confidence == TimelineConfidence::Complete
                    && !alternative(branch)
                    && has_any_skills
                    && b_years > 0.0
                    && b_years < b_min
                {
                    TenureGuardResult {
                        label: Label::Partial,
                        duration: Some(DurationInfo {
                            years: (b_years * 10.0).round() / 10.0,
                            required: b_min,
                            timeline_confidence: timeline.confidence,
                        }),
                        rule: Some("skill_tenure_shortfall".to_string()),
                    }
                } else if label == Label::Supported
                    && timeline.confidence == TimelineConfidence::Complete
                    && !alternative(branch)
                    && has_any_skills
                    && b_years <= 0.0
                    && (any_branch_has_evidence || !b_has_work_mention)
                {
                    // Prevent an absent 0-year alternative (or a missing outer mandatory shared
                    // skill like `Python` in `(3 years of Java or 5 years of Rust) and Python`)
                    // from inheriting the outer Supported label.
                    TenureGuardResult {
                        label: Label::Partial,
                        duration: Some(DurationInfo {
                            years: 0.0,
                            required: b_min,
                            timeline_confidence: timeline.confidence,
                        }),
                        rule: Some("skill_tenure_shortfall".to_string()),
                    }
                } else {
                    tenure_guard(label, branch, timeline, &branch_ctx)
                };
                let replace = match &best {
                    None => true,
                    Some((prev, prev_years)) => {
                        let r_new = label_rank(res.label);
                        let r_old = label_rank(prev.label);
                        if r_new != r_old {
                            r_new > r_old
                        } else if (b_years - *prev_years).abs() > 1e-9 {
                            b_years > *prev_years
                        } else {
                            // M-R12-8: Break equal-rank, equal-evidence ties deterministically
                            // regardless of branch order by preferring an explicit positive
                            // duration (`duration.is_some()`, smallest positive threshold) over
                            // an unevidenced zero-year arm (`duration: None`).
                            match (&prev.duration, &res.duration) {
                                (None, Some(_)) => true,
                                (Some(_), None) => false,
                                (Some(pd), Some(nd)) => nd.required < pd.required,
                                (None, None) => false,
                            }
                        }
                    }
                };
                if replace {
                    best = Some((res, b_years));
                }
            }
            if let Some((winner, _)) = best {
                return winner;
            }
        } else {
            // R15 `duration5`, R16 `logic4_0..4_3` & R17 `extras/logic0,1,7,9`: Evaluate every
            // duration-bearing conjunct (`"(3 years of Python and 8 years of Rust)."`, `"Must have
            // (3 years of Java and 8 years of Rust)"`, `"(3+ years of Java and 8+ years of Rust)"`)
            // and return the most restrictive result.
            let (outer_prod, and_clauses) = split_and_duration_clauses(requirement);
            if and_clauses.len() >= 2 {
                let clause_ctx = TenureContext {
                    resume: context.resume,
                    required_skill_ids: None,
                    denied: context.denied,
                };
                let mut worst: Option<TenureGuardResult> = None;
                for clause in and_clauses {
                    let effective_clause = if outer_prod && !PROD_REQ_IN_TENURE_RE.is_match(clause)
                    {
                        std::borrow::Cow::Owned(format!("production {clause}"))
                    } else {
                        std::borrow::Cow::Borrowed(clause)
                    };
                    let res = tenure_guard(label, &effective_clause, timeline, &clause_ctx);
                    let replace = match &worst {
                        None => true,
                        Some(prev) => {
                            let r_new = label_rank(res.label);
                            let r_old = label_rank(prev.label);
                            if r_new != r_old {
                                r_new < r_old
                            } else {
                                match (&prev.duration, &res.duration) {
                                    (None, Some(_)) => true,
                                    (Some(_), None) => false,
                                    (Some(pd), Some(nd)) => nd.required > pd.required,
                                    (None, None) => false,
                                }
                            }
                        }
                    };
                    if replace {
                        worst = Some(res);
                    }
                }
                if let Some(res) = worst {
                    // Preserve the frozen cross-SDK contract (`rule_s_multiple_minimums_blocked`)
                    // when no conjunctive clause changes `label` or emits a rule: keep the first
                    // minimum (`minimum`) rather than switching `duration.required` to a later
                    // conjunct. Whenever a conjunct caps `Supported` or fires a rule, return it.
                    if res.label != label || res.rule.is_some() {
                        return res;
                    }
                }
            }
        }
    }

    if minimum <= 0.0 {
        return TenureGuardResult {
            label,
            duration: None,
            rule: None,
        };
    }

    let years = timeline.career_years;
    let confidence = timeline.confidence;
    let duration = DurationInfo {
        years,
        required: minimum,
        timeline_confidence: confidence,
    };
    let all_refs: Vec<&TimelineInterval> = timeline.intervals.iter().collect();
    let total_years = f64::from(union_months(&all_refs)) / 12.0;

    if matches!(label, Label::Supported | Label::Partial) {
        // R14 domain-denial guard (round13/backend0, followup/domain0_0..domain4_1): when a
        // tenure requirement specifies a domain/scope word (`backend`, `frontend`, `mobile`,
        // `cloud`, `embedded`, etc.) and the resume explicitly denies that domain, contradict
        // regardless of whether the neural reader predicted Supported or Partial.
        if matches.len() == 1 && !alternative(requirement) {
            if let Some(resume) = context.resume {
                let extra_words = unverified_tenure_words(requirement);
                let has_or_between_extra =
                    extra_words.len() >= 2 && OR_WORD_RE.is_match(requirement);
                if !has_or_between_extra
                    && resume_denies_unverified_words(resume, requirement, &extra_words)
                {
                    return TenureGuardResult {
                        label: Label::Contradicted,
                        duration: Some(duration),
                        rule: Some("unverified_scope_denial".to_string()),
                    };
                }
            }
        }
        if label == Label::Supported
            && !alternative(requirement)
            && confidence == TimelineConfidence::Partial
            && years <= 0.0
            && !timeline.excluded_intervals.is_empty()
            && !timeline
                .diagnostics
                .iter()
                .any(|d| d == "undated_role" || d == "uncertain_document_layout")
        {
            return TenureGuardResult {
                label: Label::Partial,
                duration: Some(duration),
                rule: Some("tenure_non_work_only".to_string()),
            };
        }
        if confidence == TimelineConfidence::Complete && !alternative(requirement) {
            if total_years < minimum * 0.85 && (years <= 0.0 || context.denied) {
                return TenureGuardResult {
                    label: Label::Contradicted,
                    duration: Some(duration),
                    rule: Some("tenure_contradiction".to_string()),
                };
            }
            if label == Label::Supported && years < minimum {
                return TenureGuardResult {
                    label: Label::Partial,
                    duration: Some(duration),
                    rule: Some("tenure_shortfall".to_string()),
                };
            }
            if label == Label::Partial && !context.denied && matches.len() == 1 {
                if let Some(resume) = context.resume {
                    let dnf = collect_required_skill_dnf_branches(requirement, context);
                    if dnf.branches.len() >= 2 && clean_verified_tenure_clause(requirement) {
                        let extra_words = unverified_tenure_words(requirement);
                        if !resume_denies_unverified_words(resume, requirement, &extra_words)
                            && verified_work_years_dnf(requirement, timeline, resume, &dnf, true)
                                >= minimum
                        {
                            return TenureGuardResult {
                                label: Label::Supported,
                                duration: Some(duration),
                                rule: Some("tenure_verified_work_rescue".to_string()),
                            };
                        }
                    }
                }
            }
            if label == Label::Supported && matches.len() == 1 {
                if let Some(resume) = context.resume {
                    let dnf = collect_required_skill_dnf_branches(requirement, context);
                    if !dnf.is_empty() {
                        let skill_years =
                            verified_work_years_dnf(requirement, timeline, resume, &dnf, true);
                        if skill_years > 0.0 && skill_years < minimum {
                            let skill_duration = DurationInfo {
                                years: (skill_years * 10.0).round() / 10.0,
                                required: minimum,
                                timeline_confidence: confidence,
                            };
                            return TenureGuardResult {
                                label: Label::Partial,
                                duration: Some(skill_duration),
                                rule: Some("skill_tenure_shortfall".to_string()),
                            };
                        }
                        if skill_years <= 0.0
                            && required_skill_dnf_only_in_excluded_intervals(timeline, resume, &dnf)
                        {
                            let zero_duration = DurationInfo {
                                years: 0.0,
                                required: minimum,
                                timeline_confidence: confidence,
                            };
                            return TenureGuardResult {
                                label: Label::Partial,
                                duration: Some(zero_duration),
                                rule: Some("skill_tenure_non_work_only".to_string()),
                            };
                        }
                        // H-R12-2, H-R13-7, R15 `focus/version0_1`, `version0_4`: When a
                        // skill-specific duration requirement has ZERO verified qualifying work
                        // years, do NOT fall back to unversioned `work_ids` for branches that
                        // mandate an explicit version (`Python 3.10+`), and reject absent or
                        // inventory-only skills.
                        if skill_years <= 0.0 {
                            let work_ids = affirmative_work_skill_ids(requirement, resume);
                            let shared_unversioned_ok = dnf.shared.iter().all(|g| {
                                g.iter().any(|it| {
                                    it.version_parts.is_none() && work_ids.contains(&it.id)
                                })
                            });
                            let any_unversioned_branch_present_in_work = shared_unversioned_ok
                                && (dnf.branches.is_empty()
                                    || dnf.branches.iter().any(|groups| {
                                        !groups.is_empty()
                                            && groups.iter().all(|g| {
                                                g.iter().any(|it| {
                                                    it.version_parts.is_none()
                                                        && work_ids.contains(&it.id)
                                                })
                                            })
                                    }));
                            if !any_unversioned_branch_present_in_work {
                                return TenureGuardResult {
                                    label: Label::Partial,
                                    duration: Some(DurationInfo {
                                        years: 0.0,
                                        required: minimum,
                                        timeline_confidence: confidence,
                                    }),
                                    rule: Some("skill_tenure_shortfall".to_string()),
                                };
                            }
                        }
                    } else {
                        // R21 `r21/b38`, `r21/b40`: For requirements whose domain/skill/credential
                        // is not in the tech-skills catalog (e.g. `UI/UX`, `TS/SCI clearance`),
                        // enforce explicitly stated short exposure caps (`"I worked on UI/UX for 3
                        // months"`, `"I held TS/SCI clearance for 3 months"`) when every matching
                        // affirmative work clause states a capped duration below `minimum`.
                        let req_lower = requirement.to_lowercase();
                        let req_terms: Vec<&str> = CLEAN_TENURE_WORD_RE
                            .find_iter(&req_lower)
                            .map(|m| m.as_str())
                            .filter(|w| {
                                !CLEAN_TENURE_ALLOWED_WORDS.contains(*w)
                                    && !w.bytes().all(|b| b.is_ascii_digit())
                                    && !ONES.contains(w)
                                    && !TEENS.contains(w)
                                    && !TENS.contains(w)
                            })
                            .collect();
                        if !req_terms.is_empty() {
                            let require_prod = PROD_REQ_IN_TENURE_RE.is_match(requirement);
                            let mut matched_any = false;
                            let mut all_capped = true;
                            let mut total_capped_months = 0.0f64;
                            for raw_clause in split_block_clauses(resume) {
                                let clause = raw_clause.trim();
                                if clause.is_empty() {
                                    continue;
                                }
                                for unit in
                                    extract_affirmative_units_for_tenure(clause, require_prod)
                                {
                                    let ul = unit.to_lowercase();
                                    let unit_words: HashSet<&str> = CLEAN_TENURE_WORD_RE
                                        .find_iter(&ul)
                                        .map(|m| m.as_str())
                                        .collect();
                                    if !req_terms.iter().all(|t| unit_words.contains(*t)) {
                                        continue;
                                    }
                                    matched_any = true;
                                    if let Some(cap_m) = explicit_exposure_cap_months(&unit) {
                                        total_capped_months += cap_m;
                                    } else {
                                        all_capped = false;
                                        break;
                                    }
                                }
                                if !all_capped {
                                    break;
                                }
                            }
                            if matched_any && all_capped && (total_capped_months / 12.0) < minimum {
                                return TenureGuardResult {
                                    label: Label::Partial,
                                    duration: Some(DurationInfo {
                                        years: ((total_capped_months / 12.0) * 10.0).round() / 10.0,
                                        required: minimum,
                                        timeline_confidence: confidence,
                                    }),
                                    rule: Some("skill_tenure_shortfall".to_string()),
                                };
                            }
                        }
                    }
                }
            }
        }
    } else if label == Label::Contradicted
        && !context.denied
        && confidence == TimelineConfidence::Complete
        && !alternative(requirement)
        && matches.len() == 1
    {
        if let Some(resume) = context.resume {
            let dnf = collect_required_skill_dnf_branches(requirement, context);
            let extra_words = unverified_tenure_words(requirement);
            let extra_denied = resume_denies_unverified_words(resume, requirement, &extra_words);
            if !extra_denied
                && verified_work_years_dnf(requirement, timeline, resume, &dnf, true) >= minimum
            {
                let rescued_label = if !dnf.is_empty() && clean_verified_tenure_clause(requirement)
                {
                    Label::Supported
                } else {
                    Label::Partial
                };
                return TenureGuardResult {
                    label: rescued_label,
                    duration: Some(duration),
                    rule: Some("tenure_verified_work_rescue".to_string()),
                };
            }
        }
    }

    TenureGuardResult {
        label,
        duration: Some(duration),
        rule: None,
    }
}
