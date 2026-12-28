//! Unicode indexing, general-category, and hex helpers shared across modules.
//!
//! Internal span positions in LocalATS use Unicode scalar (`char`) indices so
//! offsets match the Python and TypeScript implementations identically across
//! multi-byte scripts. At the wire boundary (`AuditReportV1`), char indices are
//! converted to UTF-16 code-unit offsets.

use unicode_general_category::{get_general_category, GeneralCategory};

/// Maps between Unicode scalar (`char`) indices and UTF-8 byte offsets for a `&str`.
#[derive(Debug, Clone)]
pub struct TextIndex {
    char_to_byte: Vec<usize>,
}

impl TextIndex {
    /// Build a char-to-byte index for `text` in O(n) time.
    #[must_use]
    pub fn new(text: &str) -> Self {
        let mut char_to_byte = Vec::with_capacity(text.chars().count() + 1);
        for (byte_idx, _) in text.char_indices() {
            char_to_byte.push(byte_idx);
        }
        char_to_byte.push(text.len());
        Self { char_to_byte }
    }

    /// Number of Unicode scalar values (`char`s) in the indexed string.
    #[inline]
    #[must_use]
    pub fn char_len(&self) -> usize {
        self.char_to_byte.len().saturating_sub(1)
    }

    /// Convert a char index in `0..=char_len()` to its UTF-8 byte offset.
    #[inline]
    #[must_use]
    pub fn char_to_byte(&self, char_idx: usize) -> usize {
        self.char_to_byte[char_idx.min(self.char_len())]
    }

    /// Convert a valid UTF-8 char-boundary byte offset to its char index.
    #[inline]
    #[must_use]
    pub fn byte_to_char(&self, byte_idx: usize) -> usize {
        match self.char_to_byte.binary_search(&byte_idx) {
            Ok(idx) => idx,
            Err(idx) => idx.saturating_sub(1),
        }
    }

    /// Slice `text` by half-open char range `[start, end)`.
    ///
    /// Returns an empty slice if `text` is shorter than the indexed bounds or if the
    /// computed byte offsets do not fall on valid UTF-8 boundaries of `text`.
    #[inline]
    #[must_use]
    pub fn slice<'a>(&self, text: &'a str, start: usize, end: usize) -> &'a str {
        let s = self.char_to_byte(start);
        let e = self.char_to_byte(end.max(start));
        text.get(s..e).unwrap_or("")
    }

    /// Return the underlying char-to-byte table (`len == char_len + 1`).
    #[inline]
    #[must_use]
    pub fn offsets(&self) -> &[usize] {
        &self.char_to_byte
    }
}

/// Returns `true` when `c` has Unicode general category starting with `L`, `N`, or `M`.
#[inline]
#[must_use]
pub fn is_unicode_lnm(c: char) -> bool {
    matches!(
        get_general_category(c),
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
            | GeneralCategory::DecimalNumber
            | GeneralCategory::LetterNumber
            | GeneralCategory::OtherNumber
            | GeneralCategory::NonspacingMark
            | GeneralCategory::SpacingMark
            | GeneralCategory::EnclosingMark
    )
}

/// Returns `true` when `c` has Unicode general category starting with `M` (combining mark).
#[inline]
#[must_use]
pub fn is_unicode_mark(c: char) -> bool {
    matches!(
        get_general_category(c),
        GeneralCategory::NonspacingMark
            | GeneralCategory::SpacingMark
            | GeneralCategory::EnclosingMark
    )
}

/// Returns `true` when `c` has Unicode general category starting with `L`.
#[inline]
#[must_use]
pub fn is_unicode_letter(c: char) -> bool {
    matches!(
        get_general_category(c),
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
    )
}

/// Returns `true` when `c` has Unicode general category starting with `N`.
#[inline]
#[must_use]
pub fn is_unicode_number(c: char) -> bool {
    matches!(
        get_general_category(c),
        GeneralCategory::DecimalNumber
            | GeneralCategory::LetterNumber
            | GeneralCategory::OtherNumber
    )
}

/// Returns `true` when `c` matches Python's `\w` (Unicode L, N, M, or Pc connector punctuation).
#[inline]
#[must_use]
pub fn is_unicode_word(c: char) -> bool {
    c == '_'
        || is_unicode_lnm(c)
        || get_general_category(c) == GeneralCategory::ConnectorPunctuation
}

/// Returns `true` when `c` is a regex-word character `[A-Za-z0-9_]` (ASCII).
#[inline]
#[must_use]
pub fn is_ascii_word(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Lowercase hex encoding of arbitrary bytes (64 chars for SHA-256).
#[must_use]
pub fn encode_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Validate a calendar date string in `YYYY-MM-DD` form and return `(year, month, day)`.
pub fn parse_iso_date(value: &str) -> Option<(i32, u32, u32)> {
    let bytes = value.as_bytes();
    if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return None;
    }
    if !bytes[0..4].iter().all(u8::is_ascii_digit)
        || !bytes[5..7].iter().all(u8::is_ascii_digit)
        || !bytes[8..10].iter().all(u8::is_ascii_digit)
    {
        return None;
    }
    let year: i32 = value[0..4].parse().ok()?;
    let month: u32 = value[5..7].parse().ok()?;
    let day: u32 = value[8..10].parse().ok()?;
    if !(1..=9999).contains(&year) || !(1..=12).contains(&month) || day == 0 {
        return None;
    }
    let is_leap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap => 29,
        2 => 28,
        _ => return None,
    };
    if day > max_day {
        return None;
    }
    Some((year, month, day))
}

/// Return today's UTC calendar date formatted as `YYYY-MM-DD`.
#[must_use]
pub fn today_utc_iso_date() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86_400);
    // Howard Hinnant's civil_from_days algorithm (Gregorian calendar).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    format!("{year:04}-{m:02}-{d:02}")
}
