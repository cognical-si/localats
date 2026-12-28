//! Unicode NFC normalization, ligature expansion, offset mapping, and UTF-16 span projection.

use unicode_normalization::UnicodeNormalization;

use crate::text::is_unicode_mark;

fn expand_ligature(c: char) -> Option<&'static str> {
    match c {
        '\u{fb00}' => Some("ff"),
        '\u{fb01}' => Some("fi"),
        '\u{fb02}' => Some("fl"),
        '\u{fb03}' => Some("ffi"),
        '\u{fb04}' => Some("ffl"),
        '\u{fb05}' => Some("st"),
        '\u{fb06}' => Some("st"),
        _ => None,
    }
}

fn is_zero_width(c: char) -> bool {
    matches!(
        c,
        '\u{00ad}' | '\u{200b}' | '\u{200c}' | '\u{200d}' | '\u{2060}' | '\u{feff}'
    )
}

/// Normalize line endings, ligatures, NBSP, zero-width characters, and apply Unicode NFC.
#[must_use]
pub fn normalize_text(text: &str) -> String {
    let mut pre = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\r' {
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            pre.push('\n');
        } else if is_zero_width(c) {
            continue;
        } else if let Some(rep) = expand_ligature(c) {
            pre.push_str(rep);
        } else if c == '\u{00a0}' {
            pre.push(' ');
        } else {
            pre.push(c);
        }
    }
    pre.nfc().collect()
}

/// Return NFC-normalized text and, per normalized code point, its raw `[start, end)` char span.
#[must_use]
pub fn normalize_with_offsets(text: &str) -> (String, Vec<(usize, usize)>) {
    let raw_chars: Vec<char> = text.chars().collect();
    let mut entries: Vec<(char, usize, usize)> = Vec::with_capacity(raw_chars.len());
    let mut index = 0usize;
    while index < raw_chars.len() {
        let ch = raw_chars[index];
        if ch == '\r' {
            if index + 1 < raw_chars.len() && raw_chars[index + 1] == '\n' {
                entries.push(('\n', index, index + 2));
                index += 2;
            } else {
                entries.push(('\n', index, index + 1));
                index += 1;
            }
        } else if is_zero_width(ch) {
            index += 1;
        } else if let Some(rep) = expand_ligature(ch) {
            for out in rep.chars() {
                entries.push((out, index, index + 1));
            }
            index += 1;
        } else if ch == '\u{00a0}' {
            entries.push((' ', index, index + 1));
            index += 1;
        } else {
            entries.push((ch, index, index + 1));
            index += 1;
        }
    }

    let raw: String = entries.iter().map(|e| e.0).collect();
    let nfc_all: String = raw.nfc().collect();
    if nfc_all == raw {
        let offsets = entries.into_iter().map(|(_, s, e)| (s, e)).collect();
        return (raw, offsets);
    }

    let raw_vec: Vec<char> = entries.iter().map(|e| e.0).collect();
    let mut out_chars = String::with_capacity(nfc_all.len());
    let mut offsets: Vec<(usize, usize)> = Vec::with_capacity(entries.len());
    let mut start = 0usize;
    while start < raw_vec.len() {
        let mut end = start + 1;
        while end < raw_vec.len() {
            let right = raw_vec[end];
            if !is_unicode_mark(right) {
                let left: String = raw_vec[start..end].iter().collect();
                let mut combined = left.clone();
                combined.push(right);
                let combined_nfc: String = combined.nfc().collect();
                let mut sep_nfc: String = left.nfc().collect();
                for rc in std::iter::once(right).nfc() {
                    sep_nfc.push(rc);
                }
                if combined_nfc == sep_nfc {
                    break;
                }
            }
            end += 1;
        }
        let slice_str: String = raw_vec[start..end].iter().collect();
        let value: String = slice_str.nfc().collect();
        let raw_start = entries[start..end].iter().map(|e| e.1).min().unwrap_or(0);
        let raw_end = entries[start..end]
            .iter()
            .map(|e| e.2)
            .max()
            .unwrap_or(raw_start);
        for output in value.chars() {
            out_chars.push(output);
            offsets.push((raw_start, raw_end));
        }
        start = end;
    }
    (out_chars, offsets)
}

/// Build a mapping from Unicode scalar (`char`) index `0..=char_len` to UTF-16 code-unit offset.
#[must_use]
pub fn utf16_offsets(text: &str) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(text.chars().count() + 1);
    offsets.push(0);
    let mut acc = 0usize;
    for ch in text.chars() {
        acc += ch.len_utf16();
        offsets.push(acc);
    }
    offsets
}

/// Build a mapping from Unicode scalar (`char`) index `0..=char_len` to UTF-8 byte offset.
#[must_use]
pub fn utf8_offsets(text: &str) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(text.chars().count() + 1);
    for (byte_idx, _) in text.char_indices() {
        offsets.push(byte_idx);
    }
    offsets.push(text.len());
    offsets
}

/// Project a single internal char index to its UTF-16 wire offset safely.
#[inline]
#[must_use]
pub fn to_wire_offset(offsets: &[usize], char_idx: usize) -> usize {
    if offsets.is_empty() {
        return 0;
    }
    offsets[char_idx.min(offsets.len() - 1)]
}

/// Checked bidirectional mapping between internal Unicode scalar (`char`) indices and external
/// UTF-16 code-unit offsets (used at WASM/TypeScript boundaries).
#[derive(Debug, Clone)]
pub struct OffsetMap {
    char_to_utf16: Vec<usize>,
}

impl OffsetMap {
    /// Construct an [`OffsetMap`] for `text` in O(N) time.
    #[must_use]
    pub fn new(text: &str) -> Self {
        Self {
            char_to_utf16: utf16_offsets(text),
        }
    }

    /// Return the total number of Unicode scalar values (`char`s).
    #[must_use]
    pub fn char_len(&self) -> usize {
        self.char_to_utf16.len().saturating_sub(1)
    }

    /// Return the total number of UTF-16 code units.
    #[must_use]
    pub fn utf16_len(&self) -> usize {
        self.char_to_utf16.last().copied().unwrap_or(0)
    }

    /// Convert a Unicode scalar index to its UTF-16 code-unit offset.
    #[inline]
    #[must_use]
    pub fn to_utf16(&self, char_idx: usize) -> usize {
        to_wire_offset(&self.char_to_utf16, char_idx)
    }

    /// Convert a UTF-16 code-unit offset to its Unicode scalar index, returning an error if
    /// `utf16_idx` exceeds the string length or falls inside a UTF-16 surrogate pair.
    pub fn to_char_checked(&self, utf16_idx: usize) -> crate::error::Result<usize> {
        self.char_to_utf16.binary_search(&utf16_idx).map_err(|_| {
            crate::error::LocalAtsError::InvalidInput(format!(
                "UTF-16 offset {utf16_idx} does not fall on a valid Unicode scalar boundary"
            ))
        })
    }
}

/// Return NFC-normalized text and, per UTF-16 code unit of the normalized string, its raw
/// `[start, end)` UTF-16 span (matching TypeScript's `normalizeWithOffsets` contract).
#[must_use]
pub fn normalize_with_utf16_offsets(text: &str) -> (String, Vec<(usize, usize)>) {
    let raw_map = OffsetMap::new(text);
    let (normalized, scalar_offsets) = normalize_with_offsets(text);
    let mut out = Vec::with_capacity(normalized.encode_utf16().count());
    for (ch, (raw_s, raw_e)) in normalized.chars().zip(scalar_offsets.into_iter()) {
        let span = (raw_map.to_utf16(raw_s), raw_map.to_utf16(raw_e));
        for _ in 0..ch.len_utf16() {
            out.push(span);
        }
    }
    (normalized, out)
}
