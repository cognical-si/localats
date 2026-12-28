//! Deterministic resume date-range parser with linear-time regex matching.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::error::{LocalAtsError, Result};
use crate::text::{is_unicode_word, parse_iso_date, TextIndex};

/// Parsed date interval with Unicode scalar (`char`) half-open offsets and integer month indices.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DateInterval {
    pub quote: String,
    pub char_start: usize,
    pub char_end: usize,
    pub start_month: i32,
    pub end_month: i32,
}

/// Output of [`parse_date_ranges`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedDateRanges {
    pub intervals: Vec<DateInterval>,
    pub rejected: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Precision {
    Year,
    Quarter,
    Season,
    Month,
}

#[derive(Debug, Clone, Copy)]
struct PointInfo {
    value: i32,
    precision: Precision,
    year: i32,
}

static MONTHS: LazyLock<HashMap<&'static str, i32>> = LazyLock::new(|| {
    let rows = [
        "jan january januar janvier",
        "feb february februar février févr",
        "mar march märz mars",
        "apr april avril avr",
        "may mai",
        "jun june juni juin",
        "jul july juli juillet",
        "aug august août",
        "sep sept september septembre",
        "oct october okt oktober octobre",
        "nov november novembre",
        "dec december dez dezember déc décembre",
    ];
    let mut map = HashMap::new();
    for (idx, row) in rows.iter().enumerate() {
        for name in row.split_whitespace() {
            map.insert(name, idx as i32);
        }
    }
    map
});

const PRESENT_PAT: &str = r"present|current(?:ly)?|ongoing|now|today|till date|to date|heute|aktuell|présent|aujourd[’']hui";

static RANGE_RE: LazyLock<Regex> = LazyLock::new(|| {
    let mut month_names: Vec<&str> = MONTHS.keys().copied().collect();
    month_names.sort_by(|a, b| {
        b.chars()
            .count()
            .cmp(&a.chars().count())
            .then_with(|| a.cmp(b))
    });
    let month = month_names.join("|");
    let year = r"[0-9]{4}";
    let point = format!(
        r"(?:(?:{month})[.,]?[ \t/]+(?:[’'][0-9]{{2}}|{year})|[Qq][1-4][ \t]*[’']?(?:19|20)[0-9]{{2}}|(?:spring|summer|autumn|fall|winter)[ \t]+[’']?(?:19|20)[0-9]{{2}}|{year}[./-][0-9]{{1,2}}[./-][0-9]{{1,2}}|[0-9]{{1,2}}[./-]{year}|{year}[./-][0-9]{{1,2}}|[0-9]{{1,2}}/[0-9]{{2}}|{year})"
    );
    let space = r"[ \t]*(?:\r?\n[ \t]*)?";
    // Mirror Python's _RANGE priority without lookarounds:
    // - `shortStart`/`shortEnd` requires trailing boundary `[^\w./]|$` (stripped from match end)
    //   so "2020-2023" does NOT match as shortStart=2020, shortEnd=20.
    // - Leading `(?<![\w./])` and trailing `(?![\w/]|[.-][0-9])` are checked in Rust.
    let pattern = format!(
        r"(?i)(?:(?P<shortStart>(?:19|20)[0-9]{{2}})[-–—](?P<shortEnd>1[3-9]|[2-9][0-9])(?P<shortTrail>[^\w./]|$)|since[ \t]+(?P<since>{point})|(?P<start>{point}){space}(?:[-–—−~]|\b(?:to|until|through|thru|bis|à)\b){space}(?P<end>{point}|{PRESENT_PAT}|(?P<endShort>[0-9]{{2}})))"
    );
    Regex::new(&pattern).expect("date range regex must compile")
});

static YEAR_ONLY_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[0-9]{4}$").unwrap());
static QUARTER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^q([1-4])[ \t]*[’']?((?:19|20)[0-9]{2})$").unwrap());
static SEASON_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(spring|summer|autumn|fall|winter)[ \t]+[’']?((?:19|20)[0-9]{2})$").unwrap()
});
static NUMERIC_MY_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^([0-9]{1,2})[./-]([0-9]{2}|[0-9]{4})$").unwrap());
static ISO_YMD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^([0-9]{4})[./-]([0-9]{1,2})[./-]([0-9]{1,2})$").unwrap());
static NUMERIC_YM_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^([0-9]{4})[./-]([0-9]{1,2})$").unwrap());
static NUMERIC_SHORT_MY_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^([0-9]{1,2})/([0-9]{2})$").unwrap());
static JOINED_MONTH_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^([a-zà-ÿ]+)\.?([’'][0-9]{2})$").unwrap());
static PRESENT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"(?i)^(?:{PRESENT_PAT})$")).unwrap());
static SPLIT_DELIMS_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[\s.,/-]+").unwrap());

/// Convert an ISO `YYYY-MM-DD` evaluation date into its integer month index (`year * 12 + month - 1`).
pub fn evaluation_month(value: &str) -> Result<i32> {
    let Some((year, month, _day)) = parse_iso_date(value) else {
        return Err(LocalAtsError::InvalidInput(
            "Expected evaluationDate as YYYY-MM-DD".into(),
        ));
    };
    Ok(year * 12 + (month as i32) - 1)
}

fn expand_year(raw: &str, evaluation: i32) -> Option<i32> {
    if let Some(rest) = raw.strip_prefix('\'').or_else(|| raw.strip_prefix('’')) {
        let yy: i32 = rest.parse().ok()?;
        let base = if yy > (evaluation / 12) % 100 {
            1900
        } else {
            2000
        };
        Some(base + yy)
    } else {
        raw.parse().ok()
    }
}

fn point_info(text: &str, evaluation: i32) -> Option<PointInfo> {
    let value = text.trim().to_lowercase();
    let value = value.trim_end_matches(',');
    if YEAR_ONLY_RE.is_match(value) {
        let y: i32 = value.parse().ok()?;
        return Some(PointInfo {
            value: y * 12,
            precision: Precision::Year,
            year: y,
        });
    }
    if let Some(cap) = QUARTER_RE.captures(value) {
        let q: i32 = cap[1].parse().ok()?;
        let y: i32 = cap[2].parse().ok()?;
        return Some(PointInfo {
            value: y * 12 + (q - 1) * 3,
            precision: Precision::Quarter,
            year: y,
        });
    }
    if let Some(cap) = SEASON_RE.captures(value) {
        let m = match &cap[1] {
            "spring" => 2,
            "summer" => 5,
            "autumn" | "fall" => 8,
            "winter" => 11,
            _ => return None,
        };
        let y: i32 = cap[2].parse().ok()?;
        return Some(PointInfo {
            value: y * 12 + m,
            precision: Precision::Season,
            year: y,
        });
    }
    if let Some(cap) = ISO_YMD_RE.captures(value) {
        let y: i32 = cap[1].parse().ok()?;
        let m: u32 = cap[2].parse().ok()?;
        let d: u32 = cap[3].parse().ok()?;
        let normalized = format!("{y:04}-{m:02}-{d:02}");
        parse_iso_date(&normalized)?;
        return Some(PointInfo {
            value: y * 12 + (m as i32) - 1,
            precision: Precision::Month,
            year: y,
        });
    }
    if let Some(cap) = NUMERIC_MY_RE.captures(value) {
        let m: i32 = cap[1].parse().ok()?;
        if !(1..=12).contains(&m) {
            return None;
        }
        let raw_year = &cap[2];
        let y = if raw_year.len() == 4 {
            raw_year.parse().ok()?
        } else {
            expand_year(&format!("'{raw_year}"), evaluation)?
        };
        return Some(PointInfo {
            value: y * 12 + m - 1,
            precision: Precision::Month,
            year: y,
        });
    }
    if let Some(cap) = NUMERIC_YM_RE.captures(value) {
        let m: i32 = cap[2].parse().ok()?;
        if !(1..=12).contains(&m) {
            return None;
        }
        let y: i32 = cap[1].parse().ok()?;
        return Some(PointInfo {
            value: y * 12 + m - 1,
            precision: Precision::Month,
            year: y,
        });
    }
    if let Some(cap) = NUMERIC_SHORT_MY_RE.captures(value) {
        let m: i32 = cap[1].parse().ok()?;
        if !(1..=12).contains(&m) {
            return None;
        }
        let y = expand_year(&format!("'{}", &cap[2]), evaluation)?;
        return Some(PointInfo {
            value: y * 12 + m - 1,
            precision: Precision::Month,
            year: y,
        });
    }
    let parts: Vec<&str> = SPLIT_DELIMS_RE
        .split(value)
        .filter(|part| !part.is_empty())
        .collect();
    if parts.len() == 2 {
        let first_ok = parts[0]
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_lowercase() || ('à'..='ÿ').contains(&c));
        if first_ok {
            if let Some(&m) = MONTHS.get(parts[0]) {
                let y = expand_year(parts[1], evaluation)?;
                return Some(PointInfo {
                    value: y * 12 + m,
                    precision: Precision::Month,
                    year: y,
                });
            }
        }
    }
    let compact: String = value.chars().filter(|c| !c.is_whitespace()).collect();
    if let Some(cap) = JOINED_MONTH_RE.captures(&compact) {
        if let Some(&m) = MONTHS.get(&cap[1]) {
            let y = expand_year(&cap[2], evaluation)?;
            return Some(PointInfo {
                value: y * 12 + m,
                precision: Precision::Month,
                year: y,
            });
        }
    }
    None
}

fn valid_leading_boundary(text: &str, byte_start: usize) -> bool {
    if byte_start == 0 {
        return true;
    }
    let Some(prev) = text[..byte_start].chars().next_back() else {
        return true;
    };
    !(is_unicode_word(prev) || prev == '.' || prev == '/')
}

fn valid_trailing_boundary(text: &str, byte_end: usize) -> bool {
    let tail = &text[byte_end..];
    let mut chars = tail.chars();
    let Some(first) = chars.next() else {
        return true;
    };
    if is_unicode_word(first) || first == '/' {
        return false;
    }
    if (first == '.' || first == '-') && chars.next().is_some_and(|c| c.is_ascii_digit()) {
        return false;
    }
    true
}

/// Extract all valid date intervals and count rejected candidates from `text`.
pub fn parse_date_ranges(text: &str, evaluation_date: &str) -> Result<ParsedDateRanges> {
    let evaluation = evaluation_month(evaluation_date)?;
    let tindex = TextIndex::new(text);
    let mut intervals = Vec::new();
    let mut rejected = 0usize;
    let mut seen: HashSet<(usize, usize)> = HashSet::new();

    let mut search_byte = 0usize;
    while search_byte < text.len() {
        let Some(cap) = RANGE_RE.captures_at(text, search_byte) else {
            break;
        };
        let whole = cap.get(0).unwrap();
        let m_start = whole.start();
        let mut m_end = whole.end();
        if let Some(trail) = cap.name("shortTrail") {
            m_end -= trail.as_str().len();
        }
        let next_char_after_start = text[m_start..]
            .chars()
            .next()
            .map_or(text.len(), |c| m_start + c.len_utf8());

        if !valid_leading_boundary(text, m_start) || !valid_trailing_boundary(text, m_end) {
            search_byte = next_char_after_start;
            continue;
        }

        // Advance past this accepted match (matching Python's non-overlapping finditer).
        search_byte = m_end.max(next_char_after_start);

        let char_start = tindex.byte_to_char(m_start);
        let char_end = tindex.byte_to_char(m_end);
        if !seen.insert((char_start, char_end)) {
            continue;
        }

        let (
            start_info,
            end_exclusive,
            start_precision,
            end_precision,
            start_year_cmp,
            end_year_cmp,
        ) = if let Some(short_start_m) = cap.name("shortStart") {
            let start_year: i32 = short_start_m.as_str().parse().unwrap_or(0);
            let short_end: i32 = cap
                .name("shortEnd")
                .and_then(|m| m.as_str().parse().ok())
                .unwrap_or(0);
            let end_year = (start_year / 100) * 100 + short_end;
            (
                Some(PointInfo {
                    value: start_year * 12,
                    precision: Precision::Year,
                    year: start_year,
                }),
                (end_year + 1) * 12,
                Precision::Year,
                Some(Precision::Year),
                start_year,
                end_year,
            )
        } else {
            let since_str = cap.name("since").map(|m| m.as_str());
            let start_str = since_str.or_else(|| cap.name("start").map(|m| m.as_str()));
            let start_info = start_str.and_then(|s| point_info(s, evaluation));
            let short_end = cap.name("endShort").map(|m| m.as_str());
            let end_str = cap.name("end").map(|m| m.as_str());
            let ongoing = since_str.is_some()
                || (short_end.is_none() && end_str.is_none_or(|s| PRESENT_RE.is_match(s)));
            let start_precision = start_info.map_or(Precision::Month, |s| s.precision);
            let start_year_cmp = start_info.map_or(-1, |s| s.year);

            if ongoing {
                (
                    start_info,
                    evaluation + 1,
                    start_precision,
                    None,
                    start_year_cmp,
                    -1,
                )
            } else {
                let resolved_end_str: String;
                let end_target = if let Some(se) = short_end {
                    // Distinguish valid standalone ISO calendar dates (`2025-12-21`, `2020-01-25`)
                    // from genuine invalid ranges (`2020-02-30`): valid standalone ISO dates are
                    // NOT date ranges and must NOT increment `rejected` (which would downgrade
                    // timeline confidence and bypass tenure enforcement).
                    if start_precision != Precision::Year
                        && start_str.is_some_and(|s| NUMERIC_YM_RE.is_match(s.trim()))
                    {
                        let raw_span = text[m_start..m_end].trim();
                        if let Some(iso_cap) = ISO_YMD_RE.captures(raw_span) {
                            let y: i32 = iso_cap[1].parse().unwrap_or(0);
                            let mo: u32 = iso_cap[2].parse().unwrap_or(0);
                            let d: u32 = iso_cap[3].parse().unwrap_or(0);
                            let normalized = format!("{y:04}-{mo:02}-{d:02}");
                            if parse_iso_date(&normalized).is_some() {
                                continue;
                            }
                        }
                        rejected += 1;
                        continue;
                    }
                    // M-R11-2, M-R12-9, M-R13-7: Exclude valid standalone ISO `YYYY-MM` calendar
                    // months preceded by document-timestamp metadata (`Last updated 2025-12`,
                    // `Last modified: 2008-12`, `Revised 2008-12`, etc.) from the two-digit
                    // end-year fallback so they neither increment `rejected` nor fabricate a
                    // multi-year work range. True forward ranges in role headings (`2008-12`) and
                    // invalid months (`2025-00`) stay governed by range/rejection rules.
                    static METADATA_DATE_PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
                        Regex::new(r"(?i)\b(?:(?:last\s+)?(?:updates?|updated|modified|modification|edited|revised|revision|saved|created|generated|exported|printed|published|compiled|prepared|submitted|reviewed|verified|effective)(?:\s+(?:on|in|date|at|as\s+of))?|as\s+of|date(?:\s+of\s+(?:issue|revision|update))?|version\s+date|copyright|©|rev\.?)\s*:?\s*$").unwrap()
                    });
                    let yy: i32 = se.parse().unwrap_or(0);
                    let y = if yy > (evaluation / 12) % 100 {
                        1900 + yy
                    } else {
                        2000 + yy
                    };
                    if start_precision == Precision::Year
                        && (1..=12).contains(&yy)
                        && NUMERIC_YM_RE.is_match(text[m_start..m_end].trim())
                    {
                        let line_start = text[..m_start].rfind('\n').map_or(0, |p| p + 1);
                        let prefix_before = &text[line_start..m_start];
                        if y <= start_year_cmp || METADATA_DATE_PREFIX_RE.is_match(prefix_before) {
                            continue;
                        }
                    }
                    resolved_end_str = y.to_string();
                    resolved_end_str.as_str()
                } else {
                    end_str.unwrap_or("")
                };
                let Some(end_info) = point_info(end_target, evaluation) else {
                    rejected += 1;
                    continue;
                };
                let end_excl = match end_info.precision {
                    Precision::Year => (end_info.year + 1) * 12,
                    Precision::Quarter | Precision::Season => end_info.value + 3,
                    Precision::Month => end_info.value + 1,
                };
                (
                    start_info,
                    end_excl,
                    start_precision,
                    Some(end_info.precision),
                    start_year_cmp,
                    end_info.year,
                )
            }
        };

        let Some(start_info) = start_info else {
            rejected += 1;
            continue;
        };
        if end_precision == Some(Precision::Year)
            && start_precision != Precision::Year
            && start_year_cmp == end_year_cmp
        {
            rejected += 1;
            continue;
        }
        let start_month = start_info.value;
        let end_month = end_exclusive.min(evaluation + 1);
        if start_month < 1970 * 12
            || start_month > evaluation
            || end_month <= start_month
            || end_month - start_month > 600
        {
            rejected += 1;
            continue;
        }
        intervals.push(DateInterval {
            quote: text[m_start..m_end].to_string(),
            char_start,
            char_end,
            start_month,
            end_month,
        });
    }

    Ok(ParsedDateRanges {
        intervals,
        rejected,
    })
}
