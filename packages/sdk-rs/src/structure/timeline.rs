//! Career timeline parser: separates work, internships, education, certifications, and non-work intervals.

use std::collections::{BTreeSet, HashSet};
use std::sync::LazyLock;

use regex::Regex;

use crate::error::Result;
use crate::structure::date_parser::{parse_date_ranges, DateInterval};
use crate::text::{is_unicode_number, TextIndex};
use crate::types::{
    ExcludedInterval, ExclusionReason, IntervalKind, Timeline, TimelineConfidence, TimelineInterval,
};

static US_STATE_ABBREV_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r",\s*(?:MA|MS|BA|BS)\b(?:\s+\d{5}(?:-\d{4})?)?(?:\s*[,|•;–—\-(]|\s|$)").unwrap()
});
static ROLE_EMPLOYER_SEP_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\s+\bat\b\s+|\s*[|,@]\s*|\s+[–—-]\s+").unwrap());
static STRONG_ROLE_EMPLOYER_SEP_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\s+\bat\b\s+|\s*[|@]\s*|\s+[–—-]\s+").unwrap());
static PURE_ANALYTICAL_BULLET_START_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(?:[-*•▪◦‣]|[0-9]+[.)])?\s*(?:analyz(?:ed|ing)|evaluat(?:ed|ing)|review(?:ed|ing)|audit(?:ed|ing)|track(?:ed|ing)|monitor(?:ed|ing)|process(?:ed|ing)|model(?:ed|ing)|forecast(?:ed|ing)|compil(?:ed|ing)|report(?:ed|ing)|aggregat(?:ed|ing)|migrat(?:ed|ing)|clean(?:ed|ing)|quer(?:ied|ying)|measur(?:ed|ing)|stud(?:ied|ying)|examin(?:ed|ing)|investigat(?:ed|ing)|benchmark(?:ed|ing)|visualiz(?:ed|ing)|summariz(?:ed|ing)|archiv(?:ed|ing)|pars(?:ed|ing)|ingest(?:ed|ing)|extract(?:ed|ing)|research(?:ed|ing)|collect(?:ed|ing)|classif(?:ied|ying)|predict(?:ed|ing)|assess(?:ed|ing)|quantif(?:ied|ying)|backfill(?:ed|ing)|reconcil(?:ed|ing)|catalog(?:ed|ing)|scrap(?:ed|ing)|inspect(?:ed|ing)|explor(?:ed|ing)|profil(?:ed|ing)|diagnos(?:ed|ing)|reduc(?:ed|ing)|improv(?:ed|ing)|increas(?:ed|ing)|decreas(?:ed|ing)|lower(?:ed|ing)|boost(?:ed|ing)|mitigat(?:ed|ing)|optimiz(?:ed|ing)|streamlin(?:ed|ing)|accelerat(?:ed|ing))\b").unwrap()
});
static PURE_ANALYTICAL_VERB_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:analyz(?:e|ed|ing)|evaluat(?:e|ed|ing)|review(?:ed|ing)|audit(?:ed|ing)|track(?:ed|ing)|monitor(?:ed|ing)|model(?:ed|ing)|forecast(?:ed|ing)|compil(?:ed|ing)|aggregat(?:ed|ing)|quer(?:y|ied|ying)|measur(?:e|ed|ing)|stud(?:y|ied|ying)|examin(?:e|ed|ing)|investigat(?:e|ed|ing)|benchmark(?:ed|ing)|visualiz(?:e|ed|ing)|summariz(?:e|ed|ing)|archiv(?:e|ed|ing)|pars(?:e|ed|ing)|ingest(?:ed|ing)|extract(?:ed|ing)|research(?:ed|ing)|backfill(?:ed|ing)|reconcil(?:e|ed|ing))\b").unwrap()
});
static ANALYTICAL_BULLET_START_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(?:[-*•▪◦‣]|[0-9]+[.)])?\s*(?:analyz(?:ed|ing)|evaluat(?:ed|ing)|review(?:ed|ing)|audit(?:ed|ing)|track(?:ed|ing)|monitor(?:ed|ing)|process(?:ed|ing)|model(?:ed|ing)|forecast(?:ed|ing)|compil(?:ed|ing)|report(?:ed|ing)|aggregat(?:ed|ing)|migrat(?:ed|ing)|clean(?:ed|ing)|quer(?:ied|ying)|measur(?:ed|ing)|stud(?:ied|ying)|examin(?:ed|ing)|investigat(?:ed|ing)|benchmark(?:ed|ing)|visualiz(?:ed|ing)|summariz(?:ed|ing)|archiv(?:ed|ing)|pars(?:ed|ing)|ingest(?:ed|ing)|extract(?:ed|ing)|research(?:ed|ing)|collect(?:ed|ing)|classif(?:ied|ying)|predict(?:ed|ing)|assess(?:ed|ing)|quantif(?:ied|ying)|backfill(?:ed|ing)|reconcil(?:ed|ing)|built|developed|created|designed|maintained|used|wrote|led|managed)\b").unwrap()
});
static PREP_BEFORE_DATE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:from|between|covering|spanning|across|over|during|through|since)\s+(?:the\s+(?:period|years?|months?)\s+(?:of\s+)?)?$").unwrap()
});
static DATA_RANGE_PROSE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:records?|data(?:sets?|bases?)?|logs?|reports?|archives?|transactions?|metrics?|events?|filings?|invoices?|claims?|sales(?:\s+figures?)?|revenue|budgets?|surveys?|studies|articles?|publications?|samples?|historical(?:\s+trends?)?|churn|turnover|productivity|trends?|figures?)\s+(?:covering|spanning|from|between|across|over|for)\b|\b(?:covering|spanning)\s+(?:the\s+)?(?:period\s+(?:of\s+)?)?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|q[1-4]|spring|summer|fall|winter|\d{4})").unwrap()
});
static METADATA_LINE_PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(?:(?:resume|cv|document|profile|file)\s+)?(?:(?:last\s+)?(?:updates?|updated|modified|modification|edited|revised|revision|saved|created|generated|exported|printed|published|compiled|prepared|submitted|reviewed|verified|effective)(?:\s+(?:on|in|date|at|as\s+of))?|as\s+of|date(?:\s+of\s+(?:issue|revision|update))?|version\s+date|copyright|©|rev\.?)\b").unwrap()
});

/// Check whether `text` carries genuine education/degree/enrollment evidence without misclassifying
/// US city-state abbreviations (`Boston, MA`, `Jackson, MS`, H-R12-7).
fn has_education_evidence(text: &str) -> bool {
    let scrubbed = US_STATE_ABBREV_RE.replace_all(text, " ");
    EDUCATION_RE.is_match(&scrubbed)
}

static EDUCATION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:bachelor|master(?:'s)? degree|associate(?:'s)? degree|doctoral|doctorate|degree|b\.?\s?s\.?|m\.?\s?s\.?|b\.?\s?a\.?|m\.?\s?a\.?|b\.?\s?(?:tech|sc|eng|a)\b|m\.?\s?(?:tech|sc|eng|ba)\b|ph\.?\s?d|mba|diploma|gpa|graduated|class of|coursework|high school|student|undergraduate|doctoral\s+candidate|phd\s+candidate)\b").unwrap()
});
static INSTITUTION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:university|college|institute(?: of technology)?|school|academy|polytechnic|stanford|harvard|berkeley|oxford|cambridge|massachusetts institute|california institute|carnegie mellon|georgia institute|université|universität)\b").unwrap()
});
static CERTIFICATION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(?:certified|certifications?|licenses?|credentials?|expires|valid through)\b",
    )
    .unwrap()
});
static NON_WORK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:volunteer(?:ing)?|unpaid|community\s+service|extracurricular(?:s)?|career break|sabbatical)\b").unwrap()
});
static ROLE_HEAD_ENDS_WITH_TITLE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:engineer|developer|manager|designer|analyst|consultant|trainee|lead|tester|specialist|instructor|professor|researcher|founder|director|officer|cto|intern|associate|technician|architect)(?:\s+(?:i{1,3}|iv|v|[1-5]|jr\.?|sr\.?|lead|principal|staff|associate|intern))?$").unwrap()
});
static PAST_ANALYTICAL_START_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(?:analyzed|evaluated|reviewed|audited|tracked|monitored|processed|modeled|forecasted|compiled|reported|aggregated|migrated|cleaned|queried|measured|studied|examined|investigated|benchmarked|visualized|summarized|archived|parsed|ingested|extracted|researched|collected|classified|predicted|assessed|quantified|backfilled|reconciled|cataloged|scraped|inspected|explored|profiled|diagnosed|reduced|improved|increased|decreased|lowered|boosted|mitigated|optimized|streamlined|accelerated)\b").unwrap()
});
static ROLE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:engineer|developer|manager|designer|analyst|consultant|trainee|lead|tester|specialist|instructor|professor|researcher|founder|director|officer|cto|staff|intern|associate|technician|architect)\b").unwrap()
});
static TOOL_WITH_ROLE_NOUN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:(?:oracle|pl/?)?sql\s+developer|(?:android|chrome|apple|web|google|aws|azure|power\s+bi)\s+developer\s+tools?|developer\s+tools?|google\s+tag\s+manager|aws\s+(?:secrets?|systems?|certificate|license|session|fleet|workloads?)\s+manager|(?:package|secret(?:s)?|tag|task|certificate|session|device|window|configuration|deployment|release|event|license|policy|identity|key|version|credential|content|queue|cluster|node|container|traffic|endpoint|network|storage|memory|file|asset|resource|volume|schema|incident|alert|log|queue)\s+manager)\b").unwrap()
});

/// Returns `true` when `text` contains a genuine job-role noun after removing known software tools
/// whose product names happen to contain role nouns (`SQL Developer`, `AWS Secrets Manager`,
/// `Google Tag Manager`, `Package Manager`).
pub(crate) fn has_genuine_role_title(text: &str) -> bool {
    let scrubbed = TOOL_WITH_ROLE_NOUN_RE.replace_all(text, " ");
    ROLE_RE.is_match(&scrubbed)
}

static AT_NON_EMPLOYER_AFTER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:a\s+|an\s+|the\s+)?(?:(?:advanced|intermediate|beginner|basic|expert|proficient|senior|junior|entry|native|fluent|conversational|working|professional|production|enterprise|high|low|all|various|multiple|different|same)\s+)?(?:level|proficiency|scale|capacity|stage|time|times|home|work|school|university|college|bootcamp)\b").unwrap()
});

/// Returns `true` when `before_date` contains an `at <Employer>` phrase where the text after `at`
/// is an employer name (`SQL Developer at Acme`) rather than a proficiency modifier (`Python at
/// advanced level`, R21 `r21/inv25`), and `role_head` is the text directly before `at`.
fn has_explicit_employer_at(before_date: &str, sep_start: usize, sep_end: usize) -> bool {
    let sep_text = &before_date[sep_start..sep_end];
    if !AT_RE.is_match(sep_text) {
        return false;
    }
    let after_at = before_date[sep_end..].trim_start();
    !after_at.is_empty() && !AT_NON_EMPLOYER_AFTER_RE.is_match(after_at)
}

/// Returns `true` when a dated line inside a `Skills` / `Languages` inventory section actually
/// represents a genuine employment row (`QA Tester | 2016 - 2020`, `SQL Developer at Acme | 2016 - 2020`)
/// rather than a dated skill/tool list (`SQL Developer, Python (Jan 2020 - Dec 2025)`,
/// `SQL Developer, Python at advanced level (Jan 2020 - Dec 2025)`, `AWS Secrets Manager | Jan 2020 - Dec 2025`).
pub(crate) fn is_skills_section_role_override(line: &str, date_start_byte: usize) -> bool {
    let before_date = line.get(..date_start_byte).unwrap_or(line);
    if let Some(sep) = STRONG_ROLE_EMPLOYER_SEP_RE.find(before_date) {
        let head = &before_date[..sep.start()];
        if has_explicit_employer_at(before_date, sep.start(), sep.end()) && !head.contains(',') {
            ROLE_RE.is_match(head)
        } else {
            has_genuine_role_title(head)
        }
    } else {
        false
    }
}

static BULLET_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*(?:[-*•▪◦‣]|[0-9]+[.)])\s+").unwrap());
static HEADING_RE: LazyLock<Regex> = LazyLock::new(|| {
    let inv_unit = r"(?:(?:technical|core|professional|key|additional|relevant|other|hard|software|programming|scripting|coding|computer|spoken|foreign|natural|it|developer|engineering|cloud|devops)\s+)?(?:skills|competencies|technologies|tools|tooling|tech(?:nology)?\s+stack|stack|languages|frameworks|libraries|databases|platforms|proficiencies|expertise|areas\s+of\s+expertise|environment)";
    Regex::new(&format!(
        r"(?i)^(?:(volunteer(?:ing)?(?:\s+(?:experience|work|history|activities|service))?|community(?:\s+(?:service|involvement|work))?|extracurricular(?:s|\s+activities)?|(?:personal\s+)?(?:hobbies|interests)(?:\s*(?:&|and)\s*(?:hobbies|interests))?|recreation(?:al(?:\s+activities)?)?|leisure(?:\s+activities)?|club\s+activities|student\s+organizations?)|(?:(?:professional|work|career|employment|relevant|technical|personal|academic|side)\s+)?(experience|employment|work history|career history|education|academic background|certifications?|licenses?|{inv_unit}(?:\s*(?:,\s*(?:and|&)|&|and|/|,)\s*{inv_unit}){{0,3}}|projects?|awards|summary|profile|objective|about(?:\s+me)?|(?:security\s+)?clearance))\s*:?$"
    ))
    .unwrap()
});

/// Canonical section categories shared between timeline parsing, skill scope, and tenure blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SectionCategory {
    Work,
    NonWork,
    Education,
    Certification,
    Projects,
    Skills,
    Summary,
    Other,
}

/// Same-line role boundary delimiters shared between `timeline` and `tenure_guard`.
pub(crate) const ROLE_LINE_DELIMITERS: [char; 6] = [';', '|', '•', '▪', '◦', '‣'];

/// Classify a standalone resume section heading line into a canonical [`SectionCategory`].
pub(crate) fn classify_section_heading(line: &str) -> Option<SectionCategory> {
    let htext = heading_text(line);
    let cap = HEADING_RE.captures(&htext)?;
    if cap.get(1).is_some() {
        return Some(SectionCategory::NonWork);
    }
    let label = cap.get(2)?.as_str().to_lowercase();
    if label == "experience"
        || label == "employment"
        || label == "work history"
        || label == "career history"
    {
        Some(SectionCategory::Work)
    } else if label == "education" || label == "academic background" {
        Some(SectionCategory::Education)
    } else if label.starts_with("certif") || label.starts_with("licens") {
        Some(SectionCategory::Certification)
    } else if label == "project" || label == "projects" {
        Some(SectionCategory::Projects)
    } else if label.contains("skill")
        || label.contains("competenc")
        || label.contains("technolog")
        || label.contains("tool")
        || label.contains("stack")
        || label.contains("language")
        || label.contains("framework")
        || label == "libraries"
        || label == "databases"
        || label.contains("platform")
        || label.contains("proficien")
        || label.contains("expertise")
        || label == "environment"
    {
        Some(SectionCategory::Skills)
    } else if label == "summary"
        || label == "profile"
        || label == "objective"
        || label.starts_with("about")
    {
        Some(SectionCategory::Summary)
    } else {
        Some(SectionCategory::Other)
    }
}

/// Classify an inline `Heading: body...` prefix into `(SectionCategory, body_after_colon)`.
/// Shared across `timeline`, `skill_guard`, and `tenure_guard` so inline headers such as
/// `Volunteering: Built Python services` or `Extracurriculars: ...` behave identically everywhere.
pub(crate) fn classify_inline_section_prefix(line: &str) -> Option<(SectionCategory, &str)> {
    let colon_idx = line.find(':')?;
    let prefix = line[..colon_idx].trim();
    if prefix.is_empty() || prefix.len() > 48 {
        return None;
    }
    let cat = classify_section_heading(prefix)?;
    let body = line[colon_idx + 1..].trim();
    Some((cat, body))
}
static SECTION_MARKER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:(?:professional|work|career|employment|relevant|technical)\s+)?(?:experience|employment|work history|career history|education|academic background|certifications?|licenses?|skills|projects|volunteer(?:ing)?(?:\s+(?:experience|work|service|activities))?|community\s+service|extracurricular(?:s)?|(?:personal\s+)?(?:hobbies|interests)|awards|summary|languages)\s*:").unwrap()
});
static SENTENCE_END_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"[.!?]["')\]]*"#).unwrap());
static ABBREVIATION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:\b(?:(?:e\.g|i\.e|vs)\.|(?:[a-z]\.){2,}|(?:jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.)|(?:[a-z]\.){2,}[a-z]?\.?)$").unwrap()
});
static HEADING_HASH_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^#{1,6}\s*").unwrap());
static HEADING_OPEN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:\*\*|\*|__|_)\s*").unwrap());
static HEADING_CLOSE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\s*(?:\*\*|\*|__|_)$").unwrap());
static HEADING_COLON_BEFORE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\s*(?:\*\*|\*|__|_)\s*:").unwrap());
static HEADING_COLON_AFTER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r":\s*(?:\*\*|\*|__|_)\s*").unwrap());
static PREFIX_PUNCT_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[(|:–—-]+$").unwrap());
static ADJACENT_DEGREE_PIPE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Z][A-Z0-9&. ]{1,23}\s*\|").unwrap());
static EMPLOYED_BY_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bemployed by\b").unwrap());
static AT_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\bat\b").unwrap());
static CAREER_BREAK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:career break|unpaid leave|sabbatical)\b").unwrap());
static PIPE_AT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b[^|]+\s+at\s+[^|]+").unwrap());
static INTERN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bintern(?:ship)?\b").unwrap());
static PIPE_OR_AT_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\||\bat\b").unwrap());
static LEADING_WS_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\s+").unwrap());

struct LineInfo {
    start: usize, // char index
    end: usize,   // char index
    text: String,
}

fn heading_text(line: &str) -> String {
    let v = line.trim();
    let v = HEADING_HASH_RE.replace(v, "");
    let v = HEADING_OPEN_RE.replace(&v, "");
    let v = HEADING_COLON_BEFORE_RE.replace_all(&v, ":");
    let v = HEADING_COLON_AFTER_RE.replace_all(&v, ": ");
    let v = HEADING_CLOSE_RE.replace(&v, "");
    let v = HEADING_OPEN_RE.replace(&v, "");
    let v = HEADING_CLOSE_RE.replace(&v, "");
    v.trim().to_string()
}

fn union_years(intervals: &[&TimelineInterval]) -> f64 {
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
    f64::from(months) / 12.0
}

fn is_inside_sorted(intervals: &[&DateInterval], cursor: &mut usize, pos: usize) -> bool {
    while *cursor < intervals.len() && intervals[*cursor].char_end <= pos {
        *cursor += 1;
    }
    let mut i = *cursor;
    while i < intervals.len() && intervals[i].char_start <= pos {
        if pos < intervals[i].char_end {
            return true;
        }
        i += 1;
    }
    false
}

fn clause_chunks(
    text: &str,
    tindex: &TextIndex,
    line: &LineInfo,
    line_intervals: &[&DateInterval],
) -> Vec<(usize, usize)> {
    let raw = tindex.slice(text, line.start, line.end);
    let raw_index = TextIndex::new(raw);
    let base = line.start;

    let mut cuts: BTreeSet<usize> = BTreeSet::new();
    cuts.insert(0);
    cuts.insert(raw_index.char_len());

    let mut cursor = 0usize;
    for marker in SECTION_MARKER_RE.find_iter(raw) {
        let c_start = raw_index.byte_to_char(marker.start());
        if c_start > 0 && !is_inside_sorted(line_intervals, &mut cursor, base + c_start) {
            cuts.insert(c_start);
        }
    }

    let mut cursor = 0usize;
    for m in SENTENCE_END_RE.find_iter(raw) {
        let m_c_start = raw_index.byte_to_char(m.start());
        let m_c_end = raw_index.byte_to_char(m.end());
        let punctuation = base + m_c_start;
        if is_inside_sorted(line_intervals, &mut cursor, punctuation) {
            continue;
        }
        let rest = &raw[m.end()..];
        let Some(ws) = LEADING_WS_RE.find(rest) else {
            continue;
        };
        let after_ws = &rest[ws.end()..];
        let Some(next_char) = after_ws.chars().next() else {
            continue;
        };
        if !(next_char.is_uppercase()
            || is_unicode_number(next_char)
            || matches!(next_char, '"' | '\'' | '“' | '”' | '‘' | '’' | '('))
        {
            continue;
        }
        let abbrev_start = m_c_start.saturating_sub(12);
        let abbrev_slice = raw_index.slice(raw, abbrev_start, m_c_start + 1);
        if ABBREVIATION_RE.is_match(abbrev_slice) {
            continue;
        }
        cuts.insert(m_c_end);
    }

    let mut cursor = 0usize;
    for (idx, ch) in raw.chars().enumerate() {
        if !matches!(ch, ';' | '•' | '▪' | '◦' | '‣') {
            continue;
        }
        if is_inside_sorted(line_intervals, &mut cursor, base + idx) {
            continue;
        }
        if ch == ';' {
            cuts.insert(idx + 1);
        } else {
            cuts.insert(idx);
        }
    }

    let ordered: Vec<usize> = cuts.into_iter().collect();
    let mut chunks = Vec::new();
    for pair in ordered.windows(2) {
        if pair[1] > pair[0] {
            chunks.push((base + pair[0], base + pair[1]));
        }
    }
    chunks
}

fn local_clause_from_cached(
    text: &str,
    tindex: &TextIndex,
    line: &LineInfo,
    row: &DateInterval,
    chunks: &[(usize, usize)],
    line_intervals: &[&DateInterval],
) -> String {
    // Binary search cached sorted chunks in O(log C).
    let cidx = chunks.partition_point(|&(_, e)| e <= row.char_start);
    let chunk = chunks
        .get(cidx)
        .copied()
        .filter(|&(s, e)| s <= row.char_start && row.char_start < e)
        .unwrap_or((line.start, line.end));
    // Binary search sorted line_intervals overlapping chunk in O(log K).
    let start_i = line_intervals.partition_point(|entry| entry.char_end <= chunk.0);
    let end_i = line_intervals.partition_point(|entry| entry.char_start < chunk.1);
    let in_chunk = &line_intervals[start_i.min(end_i)..end_i];
    if in_chunk.len() <= 1 {
        return tindex.slice(text, chunk.0, chunk.1).trim().to_string();
    }
    // Binary search sorted `in_chunk` in O(log K) instead of linear position scans.
    let cand = in_chunk.partition_point(|e| e.char_start < row.char_start);
    let mut pos: Option<usize> = None;
    let mut scan = cand;
    while scan < in_chunk.len() && in_chunk[scan].char_start == row.char_start {
        if in_chunk[scan].char_end == row.char_end {
            pos = Some(scan);
            break;
        }
        scan += 1;
    }
    if pos.is_none() {
        if cand < in_chunk.len()
            && in_chunk[cand].char_start <= row.char_start
            && row.char_start < in_chunk[cand].char_end
        {
            pos = Some(cand);
        } else if cand > 0
            && in_chunk[cand - 1].char_start <= row.char_start
            && row.char_start < in_chunk[cand - 1].char_end
        {
            pos = Some(cand - 1);
        }
    }
    let previous_end = pos
        .and_then(|p| {
            if p > 0 {
                Some(in_chunk[p - 1].char_end)
            } else {
                None
            }
        })
        .unwrap_or(chunk.0);
    let next_start = pos
        .and_then(|p| {
            if p + 1 < in_chunk.len() {
                Some(in_chunk[p + 1].char_start)
            } else {
                None
            }
        })
        .unwrap_or(chunk.1);
    tindex
        .slice(text, chunk.0.max(previous_end), chunk.1.min(next_start))
        .trim()
        .to_string()
}

/// Parse career work/internship timeline and excluded intervals from normalized resume text.
pub fn parse_timeline(
    text: &str,
    evaluation_date: &str,
    uncertain_layout: bool,
) -> Result<Timeline> {
    let parsed = parse_date_ranges(text, evaluation_date)?;
    let tindex = TextIndex::new(text);

    let mut lines: Vec<LineInfo> = Vec::new();
    let mut cur_byte = 0usize;
    while cur_byte < text.len() {
        if text.as_bytes()[cur_byte] == b'\n' {
            cur_byte += 1;
            continue;
        }
        let end_byte = text[cur_byte..]
            .find('\n')
            .map_or(text.len(), |rel| cur_byte + rel);
        let raw = &text[cur_byte..end_byte];
        lines.push(LineInfo {
            start: tindex.byte_to_char(cur_byte),
            end: tindex.byte_to_char(end_byte),
            text: raw.trim().to_string(),
        });
        cur_byte = end_byte;
    }

    let mut intervals: Vec<TimelineInterval> = Vec::new();
    let mut excluded: Vec<ExcludedInterval> = Vec::new();
    let mut diagnostics: Vec<String> = Vec::new();
    let mut used: HashSet<usize> = HashSet::new();
    let mut scope_cat: Option<SectionCategory> = None;
    let mut row_index = 0usize;

    struct CachedLineChunks<'a> {
        line_index: usize,
        chunks: Vec<(usize, usize)>,
        intervals: Vec<&'a DateInterval>,
    }

    let mut cached_line_chunks: Option<CachedLineChunks<'_>> = None;
    let mut line_iv_cursor = 0usize;
    for (index, line) in lines.iter().enumerate() {
        if let Some(cat) = classify_section_heading(&line.text) {
            scope_cat = Some(cat);
        } else if let Some((cat, _)) = classify_inline_section_prefix(&line.text) {
            scope_cat = Some(cat);
        }
        while line_iv_cursor < parsed.intervals.len()
            && parsed.intervals[line_iv_cursor].char_end <= line.start
        {
            line_iv_cursor += 1;
        }
        // Cache previous-line classification ONCE per line so dense same-line date ranges
        // never rescan a long preceding line O(dates_on_line) times.
        let mut prev_meta_computed = false;
        let mut prev_is_adjacent_role = false;
        let mut prev_is_edu_text = false;
        let mut prev_is_short_attachable = false;
        while row_index < parsed.intervals.len()
            && parsed.intervals[row_index].char_start < line.end
        {
            let row = &parsed.intervals[row_index];
            row_index += 1;
            if cached_line_chunks
                .as_ref()
                .is_none_or(|c| c.line_index != index)
            {
                let mut line_ivs: Vec<&DateInterval> = Vec::new();
                let mut k = line_iv_cursor;
                while k < parsed.intervals.len() && parsed.intervals[k].char_start < line.end {
                    if parsed.intervals[k].char_end > line.start {
                        line_ivs.push(&parsed.intervals[k]);
                    }
                    k += 1;
                }
                let chunks = clause_chunks(text, &tindex, line, &line_ivs);
                cached_line_chunks = Some(CachedLineChunks {
                    line_index: index,
                    chunks,
                    intervals: line_ivs,
                });
            }
            let cached = cached_line_chunks.as_ref().unwrap();
            let mut local = local_clause_from_cached(
                text,
                &tindex,
                line,
                row,
                &cached.chunks,
                &cached.intervals,
            );
            let local_inline_cat = classify_inline_section_prefix(&local).map(|(c, _)| c);
            let effective_scope = local_inline_cat.or(scope_cat);
            used.insert(index);
            if index > 0 && !used.contains(&(index - 1)) {
                if !prev_meta_computed {
                    let previous = &lines[index - 1];
                    let close_enough = line.start.saturating_sub(previous.end) <= 2;
                    if close_enough {
                        let prev_is_bullet = BULLET_RE.is_match(&previous.text);
                        prev_is_short_attachable =
                            !prev_is_bullet && classify_section_heading(&previous.text).is_none();
                        prev_is_adjacent_role = !prev_is_bullet
                            && ROLE_RE.is_match(&previous.text)
                            && !CERTIFICATION_RE.is_match(&previous.text);
                        prev_is_edu_text = EDUCATION_RE.is_match(&previous.text);
                    }
                    prev_meta_computed = true;
                }
                let prefix_len = row.char_start.saturating_sub(line.start);
                let is_short_prefix = prev_is_short_attachable && prefix_len <= 16 && {
                    let prefix = if row.char_start >= line.start {
                        tindex.slice(text, line.start, row.char_start).trim()
                    } else {
                        ""
                    };
                    prefix.is_empty() || PREFIX_PUNCT_RE.is_match(prefix)
                };
                if is_short_prefix {
                    local = format!("{} {local}", lines[index - 1].text);
                    used.insert(index - 1);
                } else {
                    let adjacent_degree = effective_scope == Some(SectionCategory::Education)
                        && prev_is_edu_text
                        && ADJACENT_DEGREE_PIPE_RE.is_match(&local);
                    if (prev_is_adjacent_role && INSTITUTION_RE.is_match(&local)) || adjacent_degree
                    {
                        local = format!("{} {local}", lines[index - 1].text);
                        used.insert(index - 1);
                    }
                }
            }

            // H-R12-7 & H-R13-5: Disambiguate US city-state abbreviations (`Boston, MA`) and
            // employer names containing "Student" separated by `at`, `|`, `,`, or ` - `
            // (`Software Engineer | Student Finance Inc.`, `Software Engineer, Student Finance Inc.`)
            // from actual degree/enrollment entries (`Student at Example University`).
            let skills_scope = effective_scope == Some(SectionCategory::Skills);
            let before_date = local
                .find(&row.quote)
                .map_or(local.as_str(), |pos| &local[..pos]);
            let sep_match = if skills_scope {
                // R19/R20 `r19/inv15`, `r20/inv12`: Under `Skills` / `Languages` headings, commas
                // separate listed tools (`SQL Developer, Python`), NOT a job title from an employer;
                // require a strong role/employer separator (`at`, `|`, `@`, ` - `) strictly BEFORE
                // the date span while retaining titles backed by an explicit employer (`SQL Developer
                // at Acme | 2016 - 2020`).
                STRONG_ROLE_EMPLOYER_SEP_RE.find(before_date)
            } else {
                ROLE_EMPLOYER_SEP_RE.find(&local)
            };
            let (role_head, has_employer_sep) = if let Some(sep_m) = sep_match {
                (&local[..sep_m.start()], true)
            } else {
                (local.as_str(), false)
            };
            let has_edu_full = has_education_evidence(&local);
            let has_edu_role = has_education_evidence(role_head);
            let non_work_scope = effective_scope == Some(SectionCategory::NonWork);
            let proj_scope = effective_scope == Some(SectionCategory::Projects);
            let edu_scope = effective_scope == Some(SectionCategory::Education);
            let has_non_work = non_work_scope || NON_WORK_RE.is_match(&local);
            let explicit_emp_at = sep_match.is_some_and(|sm| {
                !role_head.contains(',')
                    && has_explicit_employer_at(
                        if skills_scope {
                            before_date
                        } else {
                            local.as_str()
                        },
                        sm.start(),
                        sm.end(),
                    )
            });
            let has_role_title = if explicit_emp_at {
                ROLE_RE.is_match(&local)
            } else {
                has_genuine_role_title(&local)
            };
            let cert_scope = effective_scope == Some(SectionCategory::Certification);
            let is_cert_line = cert_scope || CERTIFICATION_RE.is_match(&local);
            let role_before_employer = has_employer_sep
                && if explicit_emp_at {
                    ROLE_RE.is_match(role_head)
                } else {
                    has_genuine_role_title(role_head)
                }
                && !has_edu_role
                && !is_cert_line;
            // H-R11-5, H-R12-7, H-R13-5: Require affirmative employment evidence (`EMPLOYED_BY_RE`
            // or a genuine role title before employer separator) before overriding `Education` or
            // `Projects`, while never letting an employer name like `Student Finance Inc.` erase
            // an Experience job regardless of `at` / `|` / `,` separator.
            let hired = EMPLOYED_BY_RE.is_match(&local)
                || (role_before_employer
                    && !has_non_work
                    && !proj_scope
                    && (!edu_scope || AT_RE.is_match(&local)))
                || (AT_RE.is_match(&local)
                    && !has_edu_full
                    && !has_non_work
                    && !edu_scope
                    && !proj_scope
                    && !skills_scope
                    && !is_cert_line);
            let has_edu = if role_before_employer && !edu_scope {
                false
            } else {
                has_edu_full
            };
            let occupation = has_role_title
                || hired
                || (PIPE_AT_RE.is_match(&local) && !has_edu && !has_non_work && !proj_scope);

            // H-R12-8, H-R13-6, H-R14, M-R12-9, M-R13-7: Ignore historical dataset/analytics date
            // spans inside bullets (including when the analyzed object contains role-like nouns
            // such as `staff turnover` / `developer productivity` or an incidental `at <Org>`
            // such as `Analyzed customer churn at Acme from Jan 2010 - Dec 2024`) and document
            // metadata timestamps (`Resume updated in 2008-12`, `Last update: 2008-12`) lacking
            // role association.
            let prefix_before_row = if row.char_start >= line.start {
                tindex.slice(text, line.start, row.char_start)
            } else {
                ""
            };
            // R15 `job0..3` & R16 `job0,1,2,5`: Preserve genuine non-bullet role headers whose
            // title begins with an analytical gerund (`Reporting Analyst at Acme from Jan 2020 -
            // Dec 2024`, `Monitoring Engineer at Acme from ...`) while still excluding past-tense
            // metric/dataset bullets (`Analyzed staff turnover at Acme from Jan 2010 - Dec 2024`).
            let is_non_bullet_role_header = !BULLET_RE.is_match(&local)
                && !DATA_RANGE_PROSE_RE.is_match(role_head)
                && role_before_employer
                && ROLE_HEAD_ENDS_WITH_TITLE_RE.is_match(role_head.trim())
                && !PAST_ANALYTICAL_START_RE.is_match(role_head.trim());
            let is_pure_analytical_bullet = PURE_ANALYTICAL_BULLET_START_RE.is_match(&local)
                && !is_non_bullet_role_header
                && !EMPLOYED_BY_RE.is_match(&local)
                && !prev_is_adjacent_role;
            let is_embedded_analytical_date = !is_non_bullet_role_header
                && (BULLET_RE.is_match(&local) || ANALYTICAL_BULLET_START_RE.is_match(&local))
                && !EMPLOYED_BY_RE.is_match(&local)
                && !prev_is_adjacent_role
                && (DATA_RANGE_PROSE_RE.is_match(&local)
                    || (PURE_ANALYTICAL_VERB_RE.is_match(prefix_before_row)
                        && PREP_BEFORE_DATE_RE.is_match(prefix_before_row)));
            let is_analytical_date_bullet = ANALYTICAL_BULLET_START_RE.is_match(&local)
                && PREP_BEFORE_DATE_RE.is_match(prefix_before_row)
                && !AT_RE.is_match(prefix_before_row);
            if is_pure_analytical_bullet
                || is_embedded_analytical_date
                || (!hired
                    && !has_role_title
                    && !prev_is_adjacent_role
                    && (DATA_RANGE_PROSE_RE.is_match(&local)
                        || is_analytical_date_bullet
                        || METADATA_LINE_PREFIX_RE.is_match(&local)))
            {
                let mut next_index = index + 1;
                while next_index < lines.len() && lines[next_index].start < row.char_end {
                    used.insert(next_index);
                    next_index += 1;
                }
                continue;
            }

            if (cert_scope || CERTIFICATION_RE.is_match(&local)) && !hired {
                excluded.push(ExcludedInterval {
                    quote: row.quote.clone(),
                    char_start: row.char_start,
                    char_end: row.char_end,
                    start_month: row.start_month,
                    end_month: row.end_month,
                    reason: ExclusionReason::Certification,
                });
            } else if (has_non_work || proj_scope || skills_scope) && !hired {
                excluded.push(ExcludedInterval {
                    quote: row.quote.clone(),
                    char_start: row.char_start,
                    char_end: row.char_end,
                    start_month: row.start_month,
                    end_month: row.end_month,
                    reason: ExclusionReason::NonWork,
                });
            } else if !hired
                && (edu_scope || has_edu || (!occupation && INSTITUTION_RE.is_match(&local)))
            {
                excluded.push(ExcludedInterval {
                    quote: row.quote.clone(),
                    char_start: row.char_start,
                    char_end: row.char_end,
                    start_month: row.start_month,
                    end_month: row.end_month,
                    reason: ExclusionReason::Education,
                });
            } else {
                let kind = if INTERN_RE.is_match(&local) {
                    IntervalKind::Internship
                } else {
                    IntervalKind::Work
                };
                intervals.push(TimelineInterval {
                    quote: row.quote.clone(),
                    char_start: row.char_start,
                    char_end: row.char_end,
                    start_month: row.start_month,
                    end_month: row.end_month,
                    kind,
                });
                scope_cat = Some(SectionCategory::Work);
            }

            let mut next_index = index + 1;
            while next_index < lines.len() && lines[next_index].start < row.char_end {
                used.insert(next_index);
                next_index += 1;
            }
        }
    }

    scope_cat = None;
    let mut iv_cursor = 0usize;
    for (index, line) in lines.iter().enumerate() {
        let header = classify_section_heading(&line.text);
        if let Some(cat) = header {
            scope_cat = Some(cat);
        } else if let Some((cat, _)) = classify_inline_section_prefix(&line.text) {
            scope_cat = Some(cat);
        }
        while iv_cursor < intervals.len() && intervals[iv_cursor].char_start < line.start {
            iv_cursor += 1;
        }
        if iv_cursor < intervals.len() && intervals[iv_cursor].char_start < line.end {
            scope_cat = Some(SectionCategory::Work);
        }
        if header.is_some()
            || used.contains(&index)
            || BULLET_RE.is_match(&line.text)
            || line.text.is_empty()
            || matches!(
                scope_cat,
                Some(
                    SectionCategory::NonWork
                        | SectionCategory::Education
                        | SectionCategory::Certification
                )
            )
        {
            continue;
        }
        let bullets = index + 1 < lines.len() && BULLET_RE.is_match(&lines[index + 1].text);
        if line.text.chars().count() <= 110
            && !line.text.ends_with(['.', '!', '?'])
            && !CERTIFICATION_RE.is_match(&line.text)
            && !EDUCATION_RE.is_match(&line.text)
        {
            let in_work = scope_cat == Some(SectionCategory::Work)
                && (bullets || ROLE_RE.is_match(&line.text) || line.text.contains('|'));
            let role_with_org = ROLE_RE.is_match(&line.text) && PIPE_OR_AT_RE.is_match(&line.text);
            if in_work || role_with_org {
                diagnostics.push("undated_role".to_string());
                break;
            }
        }
    }

    if parsed.rejected > 0 {
        diagnostics.push("invalid_date_range".to_string());
    }
    if uncertain_layout {
        diagnostics.push("uncertain_document_layout".to_string());
    }
    let mut ex_cursor = 0usize;
    for line in &lines {
        if !CAREER_BREAK_RE.is_match(&line.text) {
            continue;
        }
        while ex_cursor < excluded.len() && excluded[ex_cursor].char_start < line.start {
            ex_cursor += 1;
        }
        let mut scan = ex_cursor;
        let mut dated_break = false;
        while scan < excluded.len() && excluded[scan].char_start < line.end {
            if excluded[scan].reason == ExclusionReason::NonWork {
                dated_break = true;
                break;
            }
            scan += 1;
        }
        if !dated_break {
            diagnostics.push("career_break".to_string());
            break;
        }
    }

    let work: Vec<&TimelineInterval> = intervals
        .iter()
        .filter(|row| row.kind == IntervalKind::Work)
        .collect();
    let internships: Vec<&TimelineInterval> = intervals
        .iter()
        .filter(|row| row.kind == IntervalKind::Internship)
        .collect();
    let confidence = if diagnostics.iter().any(|code| code != "invalid_date_range") {
        TimelineConfidence::Ambiguous
    } else if parsed.rejected > 0 || work.is_empty() {
        TimelineConfidence::Partial
    } else {
        TimelineConfidence::Complete
    };

    Ok(Timeline {
        career_years: union_years(&work),
        internship_years: union_years(&internships),
        confidence,
        intervals,
        excluded_intervals: excluded,
        diagnostics,
    })
}
