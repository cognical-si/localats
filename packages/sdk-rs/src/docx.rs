//! Hardened DOCX resume extractor (`docx` feature) with pre-parse ZIP central directory checks,
//! Info-ZIP Unicode path validation, interned namespace-ID streaming XML parsing, docDefaults and
//! memoized style-inherited hidden-text resolution, active section-referenced header/footer gating,
//! shared document-wide budgets, and O(N) table rendering.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{Cursor, Read};
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};
use zip::ZipArchive;

use crate::error::{LocalAtsError, Result};

const MAX_ARCHIVE_BYTES: usize = 25 * 1024 * 1024;
const MAX_TEXT_BYTES: usize = 16 * 1024 * 1024;
const MAX_ENTRIES: usize = 512;
const MAX_COMPRESSION_RATIO: u64 = 200;
const MAX_XML_DEPTH: usize = 128;
const MAX_XML_TOKENS: usize = 500_000;
const MAX_XML_ATTRIBUTES: usize = 500_000;
const MAX_ATTRS_PER_TAG: usize = 256;
const MAX_NS_DECLS: usize = 65_536;
const MAX_NS_URI_BYTES: usize = 262_144;
const MAX_EXTRACTED_CHARS: usize = 2_000_000;

const WORD_NS_TRANSITIONAL: &str = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
const WORD_NS_STRICT: &str = "http://purl.oclc.org/ooxml/wordprocessingml/main";
const MC_NS: &str = "http://schemas.openxmlformats.org/markup-compatibility/2006";
const RELS_NS: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
const OFFICE_REL_NS_TRANSITIONAL: &str =
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
const OFFICE_REL_NS_STRICT: &str = "http://purl.oclc.org/ooxml/officeDocument/relationships";
const HEADER_REL_TYPE_TRANSITIONAL: &str =
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/header";
const HEADER_REL_TYPE_STRICT: &str =
    "http://purl.oclc.org/ooxml/officeDocument/relationships/header";
const FOOTER_REL_TYPE_TRANSITIONAL: &str =
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer";
const FOOTER_REL_TYPE_STRICT: &str =
    "http://purl.oclc.org/ooxml/officeDocument/relationships/footer";
const XML_NS: &str = "http://www.w3.org/XML/1998/namespace";
const W14_NS: &str = "http://schemas.microsoft.com/office/word/2010/wordml";
const W15_NS: &str = "http://schemas.microsoft.com/office/word/2012/wordml";
const WPS_NS: &str = "http://schemas.microsoft.com/office/word/2010/wordprocessingShape";
const WPG_NS: &str = "http://schemas.microsoft.com/office/word/2010/wordprocessingGroup";
const WP_NS: &str = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing";
const A_NS: &str = "http://schemas.openxmlformats.org/drawingml/2006/main";
const PIC_NS: &str = "http://schemas.openxmlformats.org/drawingml/2006/picture";
const VML_NS: &str = "urn:schemas-microsoft-com:vml";

const NS_NONE: u32 = 0;
const NS_XML: u32 = 1;
const NS_WORD_TRANSITIONAL: u32 = 2;
const NS_WORD_STRICT: u32 = 3;
const NS_MC: u32 = 4;
const NS_RELS: u32 = 5;
const NS_OFFICE_REL_TRANSITIONAL: u32 = 6;
const NS_OFFICE_REL_STRICT: u32 = 7;
const NS_W14: u32 = 8;
const NS_W15: u32 = 9;
const NS_WPS: u32 = 10;
const NS_WPG: u32 = 11;
const NS_WP: u32 = 12;
const NS_A: u32 = 13;
const NS_PIC: u32 = 14;
const NS_VML: u32 = 15;

static TEXT_PART_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^word/(?:document|header[0-9]*|footer[0-9]*)\.xml$").unwrap());
static SUPPORT_PART_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^word/(?:styles\.xml|settings\.xml|_rels/document\.xml\.rels)$").unwrap()
});
static HEADER_PART_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^word/header[0-9]*\.xml$").unwrap());
static FOOTER_PART_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^word/footer[0-9]*\.xml$").unwrap());
static ENTITY_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"&(#x[0-9a-fA-F]+|#[0-9]+|amp|lt|gt|quot|apos);").unwrap());
static HEX_COLOR_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^#?([0-9a-f]{3}|[0-9a-f]{6})$").unwrap());
static FALSE_VAL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^\s*(?:0|false|off)\s*$").unwrap());
static LIST_STYLE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)list|bullet").unwrap());
static SPACES_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[ \t]+").unwrap());

/// Extracted visible text and hidden-text diagnostics from a DOCX resume.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DocxExtraction {
    pub source_format: String,
    pub text: String,
    pub lines: Vec<String>,
    pub line_count: usize,
    pub extracted_chars: usize,
    pub warnings: Vec<String>,
    pub suspicious_hidden_items: usize,
    pub suspicious_hidden_text_chars: usize,
    pub suspicious_hidden_text: String,
}

fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    let end = off.checked_add(2)?;
    let slice: [u8; 2] = bytes.get(off..end)?.try_into().ok()?;
    Some(u16::from_le_bytes(slice))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let end = off.checked_add(4)?;
    let slice: [u8; 4] = bytes.get(off..end)?.try_into().ok()?;
    Some(u32::from_le_bytes(slice))
}

fn read_u64_le(bytes: &[u8], off: usize) -> Option<u64> {
    let end = off.checked_add(8)?;
    let slice: [u8; 8] = bytes.get(off..end)?.try_into().ok()?;
    Some(u64::from_le_bytes(slice))
}

fn canonicalize_opc_name(raw_name: &str) -> String {
    raw_name
        .replace('\\', "/")
        .trim_start_matches("./")
        .to_lowercase()
}

fn is_critical_opc_part(canonical: &str) -> bool {
    TEXT_PART_RE.is_match(canonical) || SUPPORT_PART_RE.is_match(canonical)
}

/// Validate central-directory extra fields: extract Info-ZIP Unicode Path (`0x7075`) if present,
/// rejecting duplicate `0x7075` or duplicate ZIP64 Extended Information (`0x0001`) extra fields.
fn parse_unicode_path_extra(extra: &[u8]) -> Result<Option<String>> {
    let mut pos = 0usize;
    let mut found: Option<String> = None;
    let mut seen_zip64_extra = false;
    while pos < extra.len() {
        let Some(header_id) = read_u16_le(extra, pos) else {
            return Err(LocalAtsError::ParseFailed(
                "Truncated ZIP extra field header".into(),
            ));
        };
        let Some(data_len) = read_u16_le(extra, pos + 2).map(usize::from) else {
            return Err(LocalAtsError::ParseFailed(
                "Truncated ZIP extra field length".into(),
            ));
        };
        let data_start = pos
            .checked_add(4)
            .ok_or_else(|| LocalAtsError::ParseFailed("ZIP extra field offset overflow".into()))?;
        let data_end = data_start
            .checked_add(data_len)
            .filter(|&e| e <= extra.len())
            .ok_or_else(|| LocalAtsError::ParseFailed("Truncated ZIP extra field body".into()))?;
        if header_id == 0x0001 {
            if seen_zip64_extra {
                return Err(LocalAtsError::ParseFailed(
                    "Duplicate ZIP64 extended information extra field".into(),
                ));
            }
            seen_zip64_extra = true;
        } else if header_id == 0x7075 {
            if found.is_some() {
                return Err(LocalAtsError::ParseFailed(
                    "Duplicate Info-ZIP Unicode Path extra field".into(),
                ));
            }
            if data_len < 5 {
                return Err(LocalAtsError::ParseFailed(
                    "Malformed Info-ZIP Unicode Path extra field".into(),
                ));
            }
            if extra[data_start] != 1 {
                return Err(LocalAtsError::ParseFailed(
                    "Unsupported Info-ZIP Unicode Path version".into(),
                ));
            }
            let name = std::str::from_utf8(&extra[data_start + 5..data_end]).map_err(|_| {
                LocalAtsError::ParseFailed("Non-UTF-8 Info-ZIP Unicode Path in DOCX".into())
            })?;
            found = Some(name.to_string());
        }
        pos = data_end;
    }
    Ok(found)
}

/// Bounded pre-parse validation of the physical ZIP Central Directory (including ZIP64).
///
/// Enforces an unambiguous single-disk EOCD/ZIP64 directory matching `zip` 2.6.1, reconciles
/// entries-on-disk and total entries, validates ZIP64 locator/record lengths and consistency with
/// ordinary EOCD values, enforces contiguous boundaries, rejects duplicate `0x7075`/`0x0001` extra
/// fields, enforces [`MAX_ENTRIES`], and rejects duplicate or non-canonical critical OPC part names
/// BEFORE `ZipArchive::new()`. Returns the verified entry count for post-open cross-checking.
fn validate_zip_central_directory(bytes: &[u8]) -> Result<(u64, u64, u64)> {
    if bytes.len() < 22 {
        return Err(LocalAtsError::ParseFailed("Invalid DOCX archive".into()));
    }
    let search_start = bytes.len().saturating_sub(65_557);
    let mut eocd_pos: Option<usize> = None;
    let mut pos = bytes.len() - 22;
    loop {
        if read_u32_le(bytes, pos) == Some(0x0605_4b50) {
            let comment_len = read_u16_le(bytes, pos.checked_add(20).unwrap_or(bytes.len()))
                .unwrap_or(0) as usize;
            if pos.checked_add(22).and_then(|v| v.checked_add(comment_len)) == Some(bytes.len()) {
                eocd_pos = Some(pos);
                break;
            }
        }
        if pos == search_start {
            break;
        }
        pos -= 1;
    }
    let Some(eocd) = eocd_pos else {
        return Err(LocalAtsError::ParseFailed(
            "Invalid DOCX archive: missing EOCD".into(),
        ));
    };
    // Reject embedded EOCD signatures inside the trailing comment so `zip` cannot pick a different EOCD.
    if bytes[eocd + 4..]
        .windows(4)
        .any(|w| w == [0x50, 0x4b, 0x05, 0x06])
    {
        return Err(LocalAtsError::ParseFailed(
            "Ambiguous EOCD signature inside DOCX archive comment".into(),
        ));
    }

    let disk_num = read_u16_le(bytes, eocd + 4)
        .ok_or_else(|| LocalAtsError::ParseFailed("Truncated EOCD".into()))?;
    let cd_disk = read_u16_le(bytes, eocd + 6)
        .ok_or_else(|| LocalAtsError::ParseFailed("Truncated EOCD".into()))?;
    let raw_disk_entries_16 = read_u16_le(bytes, eocd + 8)
        .ok_or_else(|| LocalAtsError::ParseFailed("Truncated EOCD".into()))?;
    let raw_entries_16 = read_u16_le(bytes, eocd + 10)
        .ok_or_else(|| LocalAtsError::ParseFailed("Truncated EOCD".into()))?;
    let raw_cd_size_32 = read_u32_le(bytes, eocd + 12)
        .ok_or_else(|| LocalAtsError::ParseFailed("Truncated EOCD".into()))?;
    let raw_cd_offset_32 = read_u32_le(bytes, eocd + 16)
        .ok_or_else(|| LocalAtsError::ParseFailed("Truncated EOCD".into()))?;

    let mut total_entries = u64::from(raw_entries_16);
    let mut cd_size = u64::from(raw_cd_size_32);
    let mut cd_offset = u64::from(raw_cd_offset_32);
    let mut expected_cd_end = eocd;

    if eocd >= 20 && read_u32_le(bytes, eocd - 20) == Some(0x0706_4b50) {
        let loc_cd_disk = read_u32_le(bytes, eocd - 16)
            .ok_or_else(|| LocalAtsError::ParseFailed("Malformed ZIP64 locator".into()))?;
        let z64_off = read_u64_le(bytes, eocd - 12)
            .ok_or_else(|| LocalAtsError::ParseFailed("Malformed ZIP64 locator in DOCX".into()))?;
        let loc_total_disks = read_u32_le(bytes, eocd - 4)
            .ok_or_else(|| LocalAtsError::ParseFailed("Malformed ZIP64 locator".into()))?;
        if loc_cd_disk != 0 || loc_total_disks != 1 {
            return Err(LocalAtsError::ParseFailed(
                "Unsupported multi-disk or zero-disk ZIP64 locator".into(),
            ));
        }
        let z64 = usize::try_from(z64_off)
            .map_err(|_| LocalAtsError::ParseFailed("Invalid ZIP64 offset".into()))?;
        if z64 >= eocd - 20 {
            return Err(LocalAtsError::ParseFailed(
                "Invalid ZIP64 EOCD offset".into(),
            ));
        }
        if read_u32_le(bytes, z64) != Some(0x0606_4b50) {
            return Err(LocalAtsError::ParseFailed("Invalid ZIP64 EOCD".into()));
        }
        let z64_rec_size = z64
            .checked_add(4)
            .and_then(|o| read_u64_le(bytes, o))
            .ok_or_else(|| LocalAtsError::ParseFailed("Truncated ZIP64 EOCD".into()))?;
        if z64_rec_size < 44
            || usize::try_from(z64_rec_size)
                .ok()
                .and_then(|sz| z64.checked_add(12)?.checked_add(sz))
                != Some(eocd - 20)
        {
            return Err(LocalAtsError::ParseFailed(
                "Invalid ZIP64 EOCD record length".into(),
            ));
        }
        let z64_disk = z64
            .checked_add(16)
            .and_then(|o| read_u32_le(bytes, o))
            .ok_or_else(|| LocalAtsError::ParseFailed("Truncated ZIP64 EOCD".into()))?;
        let z64_cd_disk = z64
            .checked_add(20)
            .and_then(|o| read_u32_le(bytes, o))
            .ok_or_else(|| LocalAtsError::ParseFailed("Truncated ZIP64 EOCD".into()))?;
        let z64_disk_entries = z64
            .checked_add(24)
            .and_then(|o| read_u64_le(bytes, o))
            .ok_or_else(|| LocalAtsError::ParseFailed("Truncated ZIP64 EOCD".into()))?;
        let z64_entries = z64
            .checked_add(32)
            .and_then(|o| read_u64_le(bytes, o))
            .ok_or_else(|| LocalAtsError::ParseFailed("Truncated ZIP64 EOCD".into()))?;
        let z64_cd_size = z64
            .checked_add(40)
            .and_then(|o| read_u64_le(bytes, o))
            .ok_or_else(|| LocalAtsError::ParseFailed("Truncated ZIP64 EOCD".into()))?;
        let z64_cd_offset = z64
            .checked_add(48)
            .and_then(|o| read_u64_le(bytes, o))
            .ok_or_else(|| LocalAtsError::ParseFailed("Truncated ZIP64 EOCD".into()))?;
        if z64_disk != 0 || z64_cd_disk != 0 || z64_disk_entries != z64_entries {
            return Err(LocalAtsError::ParseFailed(
                "Unsupported multi-disk or inconsistent ZIP64 directory".into(),
            ));
        }
        // Reconcile non-sentinel ordinary EOCD fields with ZIP64 EOCD so `zip` and preflight agree.
        if (disk_num != u16::MAX && disk_num != 0)
            || (cd_disk != u16::MAX && cd_disk != 0)
            || (raw_disk_entries_16 != u16::MAX
                && u64::from(raw_disk_entries_16) != z64_disk_entries)
            || (raw_entries_16 != u16::MAX && u64::from(raw_entries_16) != z64_entries)
            || (raw_cd_size_32 != u32::MAX && u64::from(raw_cd_size_32) != z64_cd_size)
            || (raw_cd_offset_32 != u32::MAX && u64::from(raw_cd_offset_32) != z64_cd_offset)
        {
            return Err(LocalAtsError::ParseFailed(
                "Inconsistent EOCD and ZIP64 EOCD directory metadata".into(),
            ));
        }
        total_entries = z64_entries;
        cd_size = z64_cd_size;
        cd_offset = z64_cd_offset;
        expected_cd_end = z64;
    } else {
        if disk_num != 0 || cd_disk != 0 || raw_disk_entries_16 != raw_entries_16 {
            return Err(LocalAtsError::ParseFailed(
                "Unsupported multi-disk or inconsistent ZIP directory".into(),
            ));
        }
        if raw_entries_16 == u16::MAX || raw_cd_size_32 == u32::MAX || raw_cd_offset_32 == u32::MAX
        {
            return Err(LocalAtsError::ParseFailed(
                "ZIP64 sentinel in EOCD without valid ZIP64 locator".into(),
            ));
        }
    }

    if total_entries > MAX_ENTRIES as u64 {
        return Err(LocalAtsError::LimitExceeded(
            "DOCX archive contains too many entries".into(),
        ));
    }

    let cd_start = usize::try_from(cd_offset)
        .map_err(|_| LocalAtsError::ParseFailed("Invalid central directory offset".into()))?;
    let cd_len = usize::try_from(cd_size)
        .map_err(|_| LocalAtsError::ParseFailed("Invalid central directory size".into()))?;
    let cd_end = cd_start
        .checked_add(cd_len)
        .filter(|&end| end == expected_cd_end)
        .ok_or_else(|| {
            LocalAtsError::ParseFailed("DOCX central directory boundary mismatch".into())
        })?;

    let mut seen_critical: HashSet<String> = HashSet::new();
    let mut cursor = cd_start;
    let mut count = 0u64;
    while cursor < cd_end {
        if read_u32_le(bytes, cursor) != Some(0x0201_4b50) {
            return Err(LocalAtsError::ParseFailed(
                "Malformed central directory header in DOCX".into(),
            ));
        }
        count += 1;
        if count > MAX_ENTRIES as u64 {
            return Err(LocalAtsError::LimitExceeded(
                "DOCX archive contains too many entries".into(),
            ));
        }
        let name_len = cursor
            .checked_add(28)
            .and_then(|o| read_u16_le(bytes, o))
            .ok_or_else(|| {
                LocalAtsError::ParseFailed("Truncated central directory header".into())
            })? as usize;
        let extra_len = cursor
            .checked_add(30)
            .and_then(|o| read_u16_le(bytes, o))
            .ok_or_else(|| {
                LocalAtsError::ParseFailed("Truncated central directory header".into())
            })? as usize;
        let comment_len = cursor
            .checked_add(32)
            .and_then(|o| read_u16_le(bytes, o))
            .ok_or_else(|| {
                LocalAtsError::ParseFailed("Truncated central directory header".into())
            })? as usize;
        let name_start = cursor.checked_add(46).ok_or_else(|| {
            LocalAtsError::ParseFailed("Central directory offset overflow".into())
        })?;
        let name_end = name_start
            .checked_add(name_len)
            .filter(|&e| e <= cd_end)
            .ok_or_else(|| {
                LocalAtsError::ParseFailed("Truncated central directory filename".into())
            })?;
        let extra_end = name_end
            .checked_add(extra_len)
            .filter(|&e| e <= cd_end)
            .ok_or_else(|| {
                LocalAtsError::ParseFailed("Truncated central directory extra field".into())
            })?;
        let next_cursor = extra_end
            .checked_add(comment_len)
            .filter(|&e| e <= cd_end)
            .ok_or_else(|| {
                LocalAtsError::ParseFailed("Truncated central directory entry".into())
            })?;

        let raw_name = std::str::from_utf8(&bytes[name_start..name_end]).map_err(|_| {
            LocalAtsError::ParseFailed("Non-UTF-8 entry name in DOCX archive".into())
        })?;
        let canonical_raw = canonicalize_opc_name(raw_name);
        let unicode_name = parse_unicode_path_extra(&bytes[name_end..extra_end])?;
        let canonical_unicode = unicode_name.as_deref().map(canonicalize_opc_name);

        let raw_critical = is_critical_opc_part(&canonical_raw);
        let uni_critical = canonical_unicode
            .as_deref()
            .is_some_and(is_critical_opc_part);

        if raw_critical || uni_critical {
            if let Some(ref uni) = unicode_name {
                if uni != raw_name {
                    return Err(LocalAtsError::ParseFailed(
                        "Conflicting Unicode path for critical DOCX XML part".into(),
                    ));
                }
            }
            let effective = if raw_critical {
                &canonical_raw
            } else {
                canonical_unicode.as_deref().unwrap()
            };
            if raw_name != effective {
                return Err(LocalAtsError::ParseFailed(
                    "Invalid critical DOCX XML part name".into(),
                ));
            }
            if !seen_critical.insert(effective.to_string()) {
                return Err(LocalAtsError::ParseFailed(
                    "Duplicate critical DOCX XML part".into(),
                ));
            }
        }
        cursor = next_cursor;
    }

    if cursor != cd_end || count != total_entries {
        return Err(LocalAtsError::ParseFailed(
            "DOCX central directory entry count mismatch".into(),
        ));
    }
    Ok((total_entries, cd_start as u64, cd_end as u64))
}

fn decode_xml_entities(text: &str) -> String {
    ENTITY_RE
        .replace_all(text, |caps: &regex::Captures<'_>| {
            let entity = &caps[1];
            match entity {
                "amp" => "&".to_string(),
                "lt" => "<".to_string(),
                "gt" => ">".to_string(),
                "quot" => "\"".to_string(),
                "apos" => "'".to_string(),
                _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                    u32::from_str_radix(&entity[2..], 16)
                        .ok()
                        .and_then(char::from_u32)
                        .map_or_else(|| caps[0].to_string(), |c| c.to_string())
                }
                _ if entity.starts_with('#') => entity[1..]
                    .parse::<u32>()
                    .ok()
                    .and_then(char::from_u32)
                    .map_or_else(|| caps[0].to_string(), |c| c.to_string()),
                _ => caps[0].to_string(),
            }
        })
        .into_owned()
}

fn read_xml_parts(bytes: &[u8]) -> Result<BTreeMap<String, String>> {
    let (expected_entries, expected_cd_start, expected_cd_end) =
        validate_zip_central_directory(bytes)?;
    let archive_len = bytes.len() as u64;
    let cursor = Cursor::new(bytes);
    let mut archive = ZipArchive::new(cursor)
        .map_err(|e| LocalAtsError::ParseFailed(format!("Invalid DOCX archive: {e}")))?;
    // Bind the decoded directory start, archive offset, and entry count to our preflight result so
    // `zip` can never silently fall back to an earlier unvalidated EOCD or ZIP32 directory.
    if archive.offset() != 0
        || archive.central_directory_start() != expected_cd_start
        || archive.len() as u64 != expected_entries
    {
        return Err(LocalAtsError::ParseFailed(
            "DOCX ZIP decoder disagreed with pre-validated central directory".into(),
        ));
    }
    if archive.len() > MAX_ENTRIES {
        return Err(LocalAtsError::LimitExceeded(
            "DOCX archive contains too many entries".into(),
        ));
    }
    let mut parts: BTreeMap<String, String> = BTreeMap::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut total_bytes = 0usize;

    for i in 0..archive.len() {
        let file = archive
            .by_index(i)
            .map_err(|e| LocalAtsError::ParseFailed(format!("Invalid DOCX entry: {e}")))?;
        let hdr_pos = file.central_header_start();
        if hdr_pos < expected_cd_start || hdr_pos >= expected_cd_end {
            return Err(LocalAtsError::ParseFailed(
                "DOCX ZIP entry central header lies outside validated directory".into(),
            ));
        }
        let raw_name = file.name().to_string();
        let canonical = canonicalize_opc_name(&raw_name);
        if !is_critical_opc_part(&canonical) {
            continue;
        }
        if !seen.insert(canonical.clone()) {
            return Err(LocalAtsError::ParseFailed(
                "Duplicate critical DOCX XML part".into(),
            ));
        }
        if raw_name != canonical {
            return Err(LocalAtsError::ParseFailed(
                "Invalid critical DOCX XML part name".into(),
            ));
        }

        let compressed_size = file.compressed_size();
        if compressed_size > archive_len {
            return Err(LocalAtsError::ParseFailed(
                "DOCX entry compressed size exceeds archive length".into(),
            ));
        }
        let declared_size = file.size();
        if declared_size as usize > MAX_TEXT_BYTES.saturating_sub(total_bytes) {
            return Err(LocalAtsError::LimitExceeded(
                "DOCX text parts exceed 16 MiB".into(),
            ));
        }
        let max_by_ratio = compressed_size.max(1).saturating_mul(MAX_COMPRESSION_RATIO);
        let remaining_cap = MAX_TEXT_BYTES.saturating_sub(total_bytes);
        let read_limit = (remaining_cap as u64).min(max_by_ratio);

        let mut buf = Vec::new();
        let mut bounded = file.take(read_limit.saturating_add(1));
        bounded
            .read_to_end(&mut buf)
            .map_err(|e| LocalAtsError::ParseFailed(format!("Failed reading DOCX entry: {e}")))?;

        let actual = buf.len() as u64;
        if actual > max_by_ratio {
            return Err(LocalAtsError::LimitExceeded(
                "DOCX compression ratio exceeds the limit".into(),
            ));
        }
        if total_bytes.saturating_add(buf.len()) > MAX_TEXT_BYTES {
            return Err(LocalAtsError::LimitExceeded(
                "DOCX text parts exceed 16 MiB".into(),
            ));
        }
        if actual != declared_size {
            return Err(LocalAtsError::ParseFailed(
                "Invalid DOCX XML part size".into(),
            ));
        }
        total_bytes += buf.len();
        let xml = String::from_utf8(buf)
            .map_err(|_| LocalAtsError::ParseFailed("DOCX XML part is not valid UTF-8".into()))?;
        parts.insert(canonical, xml);
    }

    Ok(parts)
}

/// Document-wide XML token, attribute, namespace, and Unicode character budgets shared across all parts.
#[derive(Default)]
struct DocxBudgets {
    tokens_used: usize,
    attrs_used: usize,
    ns_decls_used: usize,
    ns_uri_bytes_used: usize,
    chars_used: usize,
}

impl DocxBudgets {
    fn charge_token(&mut self) -> Result<()> {
        self.tokens_used = self.tokens_used.saturating_add(1);
        if self.tokens_used > MAX_XML_TOKENS {
            return Err(LocalAtsError::LimitExceeded(
                "DOCX XML exceeds document-wide token budget".into(),
            ));
        }
        Ok(())
    }

    fn charge_attrs(&mut self, count: usize) -> Result<()> {
        if count > MAX_ATTRS_PER_TAG {
            return Err(LocalAtsError::LimitExceeded(
                "DOCX XML tag exceeds attribute count limit".into(),
            ));
        }
        self.attrs_used = self.attrs_used.saturating_add(count);
        if self.attrs_used > MAX_XML_ATTRIBUTES {
            return Err(LocalAtsError::LimitExceeded(
                "DOCX XML exceeds document-wide attribute budget".into(),
            ));
        }
        Ok(())
    }

    fn charge_ns_decl(&mut self) -> Result<()> {
        self.ns_decls_used = self.ns_decls_used.saturating_add(1);
        if self.ns_decls_used > MAX_NS_DECLS {
            return Err(LocalAtsError::LimitExceeded(
                "DOCX XML exceeds namespace declaration budget".into(),
            ));
        }
        Ok(())
    }

    fn charge_ns_uri_bytes(&mut self, bytes: usize) -> Result<()> {
        self.ns_uri_bytes_used = self.ns_uri_bytes_used.saturating_add(bytes);
        if self.ns_uri_bytes_used > MAX_NS_URI_BYTES {
            return Err(LocalAtsError::LimitExceeded(
                "DOCX XML exceeds namespace URI storage budget".into(),
            ));
        }
        Ok(())
    }

    fn charge_char_count(&mut self, count: usize) -> Result<()> {
        self.chars_used = self.chars_used.saturating_add(count);
        if self.chars_used > MAX_EXTRACTED_CHARS {
            return Err(LocalAtsError::LimitExceeded(
                "DOCX extracted text exceeds document-wide character limit".into(),
            ));
        }
        Ok(())
    }

    fn charge_chars(&mut self, text: &str) -> Result<()> {
        self.charge_char_count(text.chars().count())
    }
}

/// Compact `u32` namespace URI interner so closing tags and attribute uniqueness checks never
/// clone or hash full namespace URI strings.
struct NsInterner {
    map: HashMap<String, u32>,
    next_id: u32,
}

impl Default for NsInterner {
    fn default() -> Self {
        let mut map = HashMap::new();
        map.insert(XML_NS.to_string(), NS_XML);
        map.insert(WORD_NS_TRANSITIONAL.to_string(), NS_WORD_TRANSITIONAL);
        map.insert(WORD_NS_STRICT.to_string(), NS_WORD_STRICT);
        map.insert(MC_NS.to_string(), NS_MC);
        map.insert(RELS_NS.to_string(), NS_RELS);
        map.insert(
            OFFICE_REL_NS_TRANSITIONAL.to_string(),
            NS_OFFICE_REL_TRANSITIONAL,
        );
        map.insert(OFFICE_REL_NS_STRICT.to_string(), NS_OFFICE_REL_STRICT);
        map.insert(W14_NS.to_string(), NS_W14);
        map.insert(W15_NS.to_string(), NS_W15);
        map.insert(WPS_NS.to_string(), NS_WPS);
        map.insert(WPG_NS.to_string(), NS_WPG);
        map.insert(WP_NS.to_string(), NS_WP);
        map.insert(A_NS.to_string(), NS_A);
        map.insert(PIC_NS.to_string(), NS_PIC);
        map.insert(VML_NS.to_string(), NS_VML);
        Self { map, next_id: 16 }
    }
}

impl NsInterner {
    fn intern(&mut self, uri: &str, budgets: &mut DocxBudgets) -> Result<u32> {
        if uri.is_empty() {
            return Ok(NS_NONE);
        }
        if let Some(&id) = self.map.get(uri) {
            return Ok(id);
        }
        budgets.charge_ns_uri_bytes(uri.len())?;
        let id = self.next_id;
        self.next_id = self.next_id.checked_add(1).ok_or_else(|| {
            LocalAtsError::LimitExceeded("DOCX XML exceeds namespace count budget".into())
        })?;
        self.map.insert(uri.to_string(), id);
        Ok(id)
    }
}

/// Streaming XML tokenizer yielding raw tags or text slices without materializing the full token list.
struct XmlStream<'a> {
    xml: &'a str,
    index: usize,
}

impl<'a> XmlStream<'a> {
    fn new(xml: &'a str) -> Self {
        Self {
            xml: xml.strip_prefix('\u{feff}').unwrap_or(xml),
            index: 0,
        }
    }

    fn next_token(&mut self, budgets: &mut DocxBudgets) -> Result<Option<&'a str>> {
        let bytes = self.xml.as_bytes();
        while self.index < bytes.len() {
            budgets.charge_token()?;
            if bytes[self.index] == b'<' {
                if self.xml[self.index..].starts_with("<!--") {
                    let Some(rel) = self.xml[self.index + 4..].find("-->") else {
                        return Err(LocalAtsError::ParseFailed(
                            "Unterminated DOCX XML markup".into(),
                        ));
                    };
                    self.index = self.index + 4 + rel + 3;
                    continue;
                }
                if self.xml[self.index..].starts_with("<?") {
                    let Some(rel) = self.xml[self.index + 2..].find("?>") else {
                        return Err(LocalAtsError::ParseFailed(
                            "Unterminated DOCX XML markup".into(),
                        ));
                    };
                    self.index = self.index + 2 + rel + 2;
                    continue;
                }
                if self.xml[self.index..].starts_with("<!") {
                    return Err(LocalAtsError::ParseFailed(
                        "Unsupported declaration in DOCX XML".into(),
                    ));
                }
                let mut cursor = self.index + 1;
                let mut quote: Option<u8> = None;
                let mut closed = false;
                while cursor < bytes.len() {
                    let b = bytes[cursor];
                    if let Some(q) = quote {
                        if b == q {
                            quote = None;
                        }
                    } else if b == b'"' || b == b'\'' {
                        quote = Some(b);
                    } else if b == b'>' {
                        cursor += 1;
                        closed = true;
                        break;
                    }
                    cursor += 1;
                }
                if !closed || quote.is_some() {
                    return Err(LocalAtsError::ParseFailed(
                        "Unterminated DOCX XML tag".into(),
                    ));
                }
                let tok = &self.xml[self.index..cursor];
                self.index = cursor;
                return Ok(Some(tok));
            }
            let next = self.xml[self.index..]
                .find('<')
                .map_or(self.xml.len(), |rel| self.index + rel);
            let tok = &self.xml[self.index..next];
            self.index = next;
            return Ok(Some(tok));
        }
        Ok(None)
    }
}

struct ParsedTag {
    name: String,
    prefix: Option<String>,
    local_name: String,
    closing: bool,
    self_closing: bool,
    attrs: Vec<(String, String)>,
}

fn parse_xml_tag(raw: &str, budgets: &mut DocxBudgets) -> Result<ParsedTag> {
    let invalid = || LocalAtsError::ParseFailed("Invalid DOCX XML tag".into());
    if !raw.starts_with('<')
        || !raw.ends_with('>')
        || raw.starts_with("<?")
        || raw.starts_with("<!")
    {
        return Err(invalid());
    }
    let mut inner = raw[1..raw.len() - 1].trim();
    if inner.is_empty() {
        return Err(invalid());
    }
    let closing = inner.starts_with('/');
    if closing {
        inner = inner[1..].trim();
    }
    let self_closing = !closing && inner.ends_with('/');
    if self_closing {
        inner = inner[..inner.len() - 1].trim();
    }
    let name_end = inner
        .find(|c: char| c.is_whitespace() || c == '/' || c == '>')
        .unwrap_or(inner.len());
    let name = &inner[..name_end];
    if name.is_empty() {
        return Err(invalid());
    }
    let (prefix, local_name) = match name.split_once(':') {
        Some((p, l)) if !p.is_empty() && !l.is_empty() && !l.contains(':') => {
            (Some(p.to_string()), l.to_string())
        }
        Some(_) => return Err(invalid()),
        None => (None, name.to_string()),
    };

    let attr_str = inner[name_end..].trim();
    if closing && !attr_str.is_empty() {
        return Err(invalid());
    }

    let mut attrs = Vec::new();
    let mut seen_attr_names = HashSet::new();
    let bytes = attr_str.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let key_start = pos;
        while pos < bytes.len()
            && !bytes[pos].is_ascii_whitespace()
            && bytes[pos] != b'='
            && bytes[pos] != b'/'
            && bytes[pos] != b'>'
        {
            pos += 1;
        }
        let key = &attr_str[key_start..pos];
        if key.is_empty() {
            return Err(invalid());
        }
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= bytes.len() || bytes[pos] != b'=' {
            return Err(invalid());
        }
        pos += 1;
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= bytes.len() || (bytes[pos] != b'"' && bytes[pos] != b'\'') {
            return Err(invalid());
        }
        let q = bytes[pos];
        pos += 1;
        let val_start = pos;
        while pos < bytes.len() && bytes[pos] != q {
            pos += 1;
        }
        if pos >= bytes.len() {
            return Err(invalid());
        }
        let val = decode_xml_entities(&attr_str[val_start..pos]);
        pos += 1;
        if !seen_attr_names.insert(key.to_string()) {
            return Err(LocalAtsError::ParseFailed(
                "Duplicate attribute in DOCX XML tag".into(),
            ));
        }
        attrs.push((key.to_string(), val));
        if attrs.len() > MAX_ATTRS_PER_TAG {
            return Err(LocalAtsError::LimitExceeded(
                "DOCX XML tag exceeds attribute count limit".into(),
            ));
        }
    }
    budgets.charge_attrs(attrs.len())?;

    Ok(ParsedTag {
        name: name.to_string(),
        prefix,
        local_name,
        closing,
        self_closing,
        attrs,
    })
}

/// O(declarations-per-tag) interned-ID XML namespace tracker (zero inherited map cloning,
/// zero URI string copying on element pop, compact `u32` IDs for attribute uniqueness checks).
#[derive(Default)]
struct NsTracker {
    default_ns: u32,
    prefixes: HashMap<String, u32>,
    deltas: Vec<Vec<(Option<String>, Option<u32>)>>,
}

impl NsTracker {
    fn push(
        &mut self,
        attrs: &[(String, String)],
        interner: &mut NsInterner,
        budgets: &mut DocxBudgets,
    ) -> Result<()> {
        let mut undo = Vec::new();
        for (k, v) in attrs {
            if k == "xmlns" {
                budgets.charge_ns_decl()?;
                if v == XML_NS || v == "http://www.w3.org/2000/xmlns/" {
                    return Err(LocalAtsError::ParseFailed(
                        "Invalid default XML namespace binding".into(),
                    ));
                }
                let prev = self.default_ns;
                self.default_ns = interner.intern(v, budgets)?;
                undo.push((None, Some(prev)));
            } else if let Some(pfx) = k.strip_prefix("xmlns:") {
                budgets.charge_ns_decl()?;
                // XML Namespaces 1.0 §3 (R16 `badns`, `badxml`): `xmlns` may never be declared;
                // `xml` may only bind to the canonical XML namespace; no other prefix may bind to
                // the `xml` or `xmlns` namespaces.
                if pfx.is_empty() || pfx == "xmlns" {
                    return Err(LocalAtsError::ParseFailed(
                        "Reserved XML namespace prefix declaration".into(),
                    ));
                }
                if pfx == "xml" {
                    if v != XML_NS {
                        return Err(LocalAtsError::ParseFailed(
                            "Invalid binding for reserved xml prefix".into(),
                        ));
                    }
                    continue;
                }
                if v == XML_NS || v == "http://www.w3.org/2000/xmlns/" {
                    return Err(LocalAtsError::ParseFailed(
                        "Reserved XML namespace URI bound to non-reserved prefix".into(),
                    ));
                }
                let new_id = interner.intern(v, budgets)?;
                let prev = if new_id == NS_NONE {
                    self.prefixes.remove(pfx)
                } else {
                    self.prefixes.insert(pfx.to_string(), new_id)
                };
                undo.push((Some(pfx.to_string()), prev));
            }
        }
        self.deltas.push(undo);
        Ok(())
    }

    fn pop(&mut self) {
        if let Some(undo) = self.deltas.pop() {
            for (key, prev) in undo.into_iter().rev() {
                match key {
                    None => self.default_ns = prev.unwrap_or(NS_NONE),
                    Some(pfx) => match prev {
                        Some(id) => {
                            self.prefixes.insert(pfx, id);
                        }
                        None => {
                            self.prefixes.remove(&pfx);
                        }
                    },
                }
            }
        }
    }

    fn resolve_element(&self, prefix: Option<&str>) -> Result<u32> {
        match prefix {
            None => Ok(self.default_ns),
            Some("xml") => Ok(NS_XML),
            Some(p) => self.prefixes.get(p).copied().ok_or_else(|| {
                LocalAtsError::ParseFailed("Undeclared XML element namespace prefix".into())
            }),
        }
    }

    fn resolve_attr_prefix(&self, prefix: &str) -> Option<u32> {
        if prefix == "xml" {
            Some(NS_XML)
        } else {
            self.prefixes.get(prefix).copied()
        }
    }
}

/// Enforce XML Namespaces 1.0 expanded attribute uniqueness using compact `(u32, &str)` keys
/// and reject unbound attribute prefixes.
fn validate_expanded_attributes(ns: &NsTracker, attrs: &[(String, String)]) -> Result<()> {
    if attrs.len() <= 1
        && attrs
            .iter()
            .all(|(k, _)| !k.contains(':') || k.starts_with("xmlns:"))
    {
        return Ok(());
    }
    let mut expanded: HashSet<(u32, &str)> = HashSet::with_capacity(attrs.len());
    for (k, _) in attrs {
        if k == "xmlns" || k.starts_with("xmlns:") {
            continue;
        }
        let key = if let Some((pfx, loc)) = k.split_once(':') {
            if pfx.is_empty() || loc.is_empty() || loc.contains(':') {
                return Err(LocalAtsError::ParseFailed(
                    "Malformed qualified XML attribute name".into(),
                ));
            }
            let Some(ns_id) = ns.resolve_attr_prefix(pfx) else {
                return Err(LocalAtsError::ParseFailed(
                    "Unbound XML attribute namespace prefix".into(),
                ));
            };
            (ns_id, loc)
        } else {
            (NS_NONE, k.as_str())
        };
        if !expanded.insert(key) {
            return Err(LocalAtsError::ParseFailed(
                "Duplicate expanded XML attribute name".into(),
            ));
        }
    }
    Ok(())
}

fn is_word_ns(ns: u32) -> bool {
    matches!(ns, NS_WORD_TRANSITIONAL | NS_WORD_STRICT)
}

fn is_office_rel_ns(ns: Option<u32>) -> bool {
    matches!(ns, Some(NS_OFFICE_REL_TRANSITIONAL | NS_OFFICE_REL_STRICT))
}

fn is_understood_mc_ns(ns: u32) -> bool {
    matches!(
        ns,
        NS_WORD_TRANSITIONAL
            | NS_WORD_STRICT
            | NS_MC
            | NS_OFFICE_REL_TRANSITIONAL
            | NS_OFFICE_REL_STRICT
            | NS_W14
            | NS_W15
            | NS_WPS
            | NS_WPG
            | NS_WP
            | NS_A
            | NS_PIC
            | NS_VML
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum McBranchState {
    Searching,
    InSelectedChoice,
    InFallback,
    Done,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum McOpenAction {
    Keep,
    Skip,
    UnwrapProcessContent,
}

/// Indexed `mc:ProcessContent` rule for one namespace ID (O(1) lookup, R15 `var` scaling fix).
enum ProcessContentRule {
    Wildcard,
    Names(HashSet<String>),
}

/// Shared ECMA-376 Part 3 Markup Compatibility (`mc:AlternateContent`, inherited `mc:Ignorable`,
/// `mc:MustUnderstand`, and `mc:ProcessContent` with ECMA-376 §10.1.3 ignorable reset semantics)
/// processor reused across `document.xml`, `styles.xml`, and `settings.xml`.
type McScopeEntry = (usize, HashSet<u32>, HashMap<u32, ProcessContentRule>);

#[derive(Default)]
struct McTracker {
    /// Active `<mc:AlternateContent>` stack storing `(effective_depth, branch_state)`.
    stack: Vec<(usize, McBranchState)>,
    /// Unified depth-ordered scopes `(raw_depth, ignorable_ns_ids, process_content_map)` so
    /// redeclaring `mc:Ignorable` on a descendant resets ancestor `mc:ProcessContent` unless
    /// renewed in the same or deeper scope (ECMA-376 Part 3 §10.1.3, H-R13-18) with O(1) lookup.
    mc_scopes: Vec<McScopeEntry>,
    /// Raw depths of open `mc:ProcessContent`-unwrapped wrapper elements so `<mc:Choice>` /
    /// `<mc:Fallback>` children inside processed wrappers resolve against their effective parent
    /// `<mc:AlternateContent>` per ECMA-376 Part 3 (R14 `mcwrapped`, `mcbefore`).
    unwrapped_depths: Vec<usize>,
    skip_until_depth: Option<usize>,
}

impl McTracker {
    fn is_skipping(&self) -> bool {
        self.skip_until_depth.is_some()
    }

    fn effective_depth(&self, raw_depth: usize) -> usize {
        raw_depth.saturating_sub(self.unwrapped_depths.len())
    }

    fn get_mc_attr<'a>(
        ns: &NsTracker,
        attrs: &'a [(String, String)],
        local: &str,
    ) -> Option<&'a str> {
        for (raw_name, val) in attrs {
            if let Some((pfx, loc)) = raw_name.split_once(':') {
                if loc == local && ns.resolve_attr_prefix(pfx) == Some(NS_MC) {
                    return Some(val.as_str());
                }
            }
        }
        None
    }

    fn is_ns_ignorable(&self, el_ns: u32, extra: &HashSet<u32>) -> bool {
        extra.contains(&el_ns)
            || self
                .mc_scopes
                .iter()
                .any(|(_, ign, _)| ign.contains(&el_ns))
    }

    /// Resolve `mc:ProcessContent` in O(1) per scope from innermost scope outward per ECMA-376
    /// Part 3 §10.1.3: a descendant redeclaring `mc:Ignorable` for `el_ns` without renewing
    /// `mc:ProcessContent` cancels ancestor `mc:ProcessContent` for `el_ns` (H-R13-18, R15).
    fn is_process_content(
        &self,
        el_ns: u32,
        local_name: &str,
        local_ignorable: &HashSet<u32>,
        local_pc: &HashMap<u32, ProcessContentRule>,
    ) -> bool {
        let matches = |map: &HashMap<u32, ProcessContentRule>| {
            map.get(&el_ns).is_some_and(|rule| match rule {
                ProcessContentRule::Wildcard => true,
                ProcessContentRule::Names(names) => names.contains(local_name),
            })
        };
        if matches(local_pc) {
            return true;
        }
        if local_ignorable.contains(&el_ns) {
            return false;
        }
        for (_, ign, pc) in self.mc_scopes.iter().rev() {
            if matches(pc) {
                return true;
            }
            if ign.contains(&el_ns) {
                return false;
            }
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn on_open(
        &mut self,
        el_ns: u32,
        local_name: &str,
        self_closing: bool,
        attrs: &[(String, String)],
        ns: &NsTracker,
        depth_before_open: usize,
        budgets: &mut DocxBudgets,
    ) -> Result<McOpenAction> {
        if self.skip_until_depth.is_some() {
            return Ok(McOpenAction::Skip);
        }
        // ECMA-376 Part 3 §10.2.5 (`mc:MustUnderstand`): fail closed if any required prefix is
        // undeclared or resolves to a namespace not understood by this extractor (R14 `mustx`).
        if let Some(must) = Self::get_mc_attr(ns, attrs, "MustUnderstand") {
            for pfx in must.split_ascii_whitespace() {
                budgets.charge_token()?;
                let Some(id) = ns.resolve_attr_prefix(pfx) else {
                    return Err(LocalAtsError::ParseFailed(
                        "Undeclared mc:MustUnderstand namespace prefix in DOCX XML".into(),
                    ));
                };
                if !is_understood_mc_ns(id) {
                    return Err(LocalAtsError::ParseFailed(
                        "Unsupported mc:MustUnderstand namespace in DOCX XML".into(),
                    ));
                }
            }
        }
        let mut local_ignorable: HashSet<u32> = HashSet::new();
        if let Some(ign) = Self::get_mc_attr(ns, attrs, "Ignorable") {
            for pfx in ign.split_ascii_whitespace() {
                budgets.charge_token()?;
                if let Some(id) = ns.resolve_attr_prefix(pfx) {
                    local_ignorable.insert(id);
                }
            }
        }
        let mut local_pc: HashMap<u32, ProcessContentRule> = HashMap::new();
        if let Some(pc) = Self::get_mc_attr(ns, attrs, "ProcessContent") {
            for item in pc.split_ascii_whitespace() {
                budgets.charge_token()?;
                if let Some((pfx, loc)) = item.split_once(':') {
                    if let Some(id) = ns.resolve_attr_prefix(pfx) {
                        if loc == "*" {
                            local_pc.insert(id, ProcessContentRule::Wildcard);
                        } else {
                            match local_pc.entry(id) {
                                std::collections::hash_map::Entry::Vacant(v) => {
                                    let mut set = HashSet::new();
                                    set.insert(loc.to_string());
                                    v.insert(ProcessContentRule::Names(set));
                                }
                                std::collections::hash_map::Entry::Occupied(mut o) => {
                                    if let ProcessContentRule::Names(set) = o.get_mut() {
                                        set.insert(loc.to_string());
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // H-R11-18, H-R12-21, H-R13-18: Skip elements belonging to an inherited or local
        // `mc:Ignorable` namespace that is not understood, unless explicitly marked for child
        // processing via active (non-reset) `mc:ProcessContent`.
        if el_ns != NS_NONE
            && el_ns != NS_MC
            && !is_understood_mc_ns(el_ns)
            && self.is_ns_ignorable(el_ns, &local_ignorable)
        {
            if self.is_process_content(el_ns, local_name, &local_ignorable, &local_pc) {
                if !self_closing {
                    if !local_ignorable.is_empty() || !local_pc.is_empty() {
                        self.mc_scopes
                            .push((depth_before_open, local_ignorable, local_pc));
                    }
                    self.unwrapped_depths.push(depth_before_open);
                }
                return Ok(McOpenAction::UnwrapProcessContent);
            }
            if !self_closing {
                self.skip_until_depth = Some(depth_before_open);
            }
            return Ok(McOpenAction::Skip);
        }

        if !self_closing && (!local_ignorable.is_empty() || !local_pc.is_empty()) {
            self.mc_scopes
                .push((depth_before_open, local_ignorable, local_pc));
        }

        let eff_depth = self.effective_depth(depth_before_open);
        if el_ns != NS_MC {
            // Direct non-MC elements inside `<mc:AlternateContent>` outside a selected Choice or
            // Fallback branch must never emit content.
            if self.stack.last().is_some_and(|&(alt_d, state)| {
                alt_d + 1 == eff_depth
                    && matches!(state, McBranchState::Searching | McBranchState::Done)
            }) {
                if !self_closing {
                    self.skip_until_depth = Some(depth_before_open);
                }
                return Ok(McOpenAction::Skip);
            }
            return Ok(McOpenAction::Keep);
        }
        match local_name {
            "AlternateContent" => {
                if !self_closing {
                    self.stack.push((eff_depth, McBranchState::Searching));
                }
                Ok(McOpenAction::Keep)
            }
            "Choice" => {
                let Some((alt_depth, state)) = self.stack.last_mut() else {
                    if !self_closing {
                        self.skip_until_depth = Some(depth_before_open);
                    }
                    return Ok(McOpenAction::Skip);
                };
                if *alt_depth + 1 != eff_depth {
                    return Ok(McOpenAction::Keep);
                }
                if *state != McBranchState::Searching {
                    if !self_closing {
                        self.skip_until_depth = Some(depth_before_open);
                    }
                    return Ok(McOpenAction::Skip);
                }
                let mut understood = false;
                if let Some(req) = get_plain_attr(attrs, "Requires") {
                    let mut any = false;
                    let mut all_ok = true;
                    for pfx in req.split_ascii_whitespace() {
                        budgets.charge_token()?;
                        any = true;
                        let Some(id) = ns.resolve_attr_prefix(pfx) else {
                            all_ok = false;
                            break;
                        };
                        if !is_understood_mc_ns(id) {
                            all_ok = false;
                            break;
                        }
                    }
                    understood = any && all_ok;
                }
                if understood {
                    *state = if self_closing {
                        McBranchState::Done
                    } else {
                        McBranchState::InSelectedChoice
                    };
                    Ok(McOpenAction::Keep)
                } else {
                    if !self_closing {
                        self.skip_until_depth = Some(depth_before_open);
                    }
                    Ok(McOpenAction::Skip)
                }
            }
            "Fallback" => {
                let Some((alt_depth, state)) = self.stack.last_mut() else {
                    if !self_closing {
                        self.skip_until_depth = Some(depth_before_open);
                    }
                    return Ok(McOpenAction::Skip);
                };
                if *alt_depth + 1 != eff_depth {
                    return Ok(McOpenAction::Keep);
                }
                if *state == McBranchState::Searching {
                    *state = if self_closing {
                        McBranchState::Done
                    } else {
                        McBranchState::InFallback
                    };
                    Ok(McOpenAction::Keep)
                } else {
                    if !self_closing {
                        self.skip_until_depth = Some(depth_before_open);
                    }
                    Ok(McOpenAction::Skip)
                }
            }
            _ => Ok(McOpenAction::Keep),
        }
    }

    fn on_close(&mut self, el_ns: u32, local_name: &str, depth_after_pop: usize) -> bool {
        while self
            .mc_scopes
            .last()
            .is_some_and(|&(d, _, _)| d >= depth_after_pop)
        {
            self.mc_scopes.pop();
        }
        if let Some(d) = self.skip_until_depth {
            if depth_after_pop == d {
                self.skip_until_depth = None;
            }
            return true;
        }
        if self.unwrapped_depths.last() == Some(&depth_after_pop) {
            self.unwrapped_depths.pop();
            return false;
        }
        let eff_depth = self.effective_depth(depth_after_pop);
        if el_ns == NS_MC {
            match local_name {
                "Choice" => {
                    if let Some((alt_depth, state)) = self.stack.last_mut() {
                        if *alt_depth + 1 == eff_depth && *state == McBranchState::InSelectedChoice
                        {
                            *state = McBranchState::Done;
                        }
                    }
                }
                "Fallback" => {
                    if let Some((alt_depth, state)) = self.stack.last_mut() {
                        if *alt_depth + 1 == eff_depth && *state == McBranchState::InFallback {
                            *state = McBranchState::Done;
                        }
                    }
                }
                "AlternateContent" => {
                    if self
                        .stack
                        .last()
                        .is_some_and(|&(alt_depth, _)| alt_depth == eff_depth)
                    {
                        self.stack.pop();
                    }
                }
                _ => {}
            }
        }
        false
    }
}

/// Strictly look up an attribute in the WordprocessingML namespace (rejecting unprefixed lookalikes).
fn get_word_attr<'a>(
    ns: &NsTracker,
    attrs: &'a [(String, String)],
    local_name: &str,
) -> Option<&'a str> {
    for (k, v) in attrs {
        if let Some((pfx, loc)) = k.split_once(':') {
            if loc == local_name && ns.resolve_attr_prefix(pfx).is_some_and(is_word_ns) {
                return Some(v.as_str());
            }
        }
    }
    None
}

/// Strictly look up an attribute in the Office Document Relationships namespace (`r:id`).
fn get_office_rel_attr<'a>(
    ns: &NsTracker,
    attrs: &'a [(String, String)],
    local_name: &str,
) -> Option<&'a str> {
    for (k, v) in attrs {
        if let Some((pfx, loc)) = k.split_once(':') {
            if loc == local_name && is_office_rel_ns(ns.resolve_attr_prefix(pfx)) {
                return Some(v.as_str());
            }
        }
    }
    None
}

fn get_plain_attr<'a>(attrs: &'a [(String, String)], name: &str) -> Option<&'a str> {
    attrs
        .iter()
        .find(|(k, _)| k == name)
        .map(|(_, v)| v.as_str())
}

fn color_is_near_white(value: Option<&str>) -> bool {
    let Some(val) = value else {
        return false;
    };
    let Some(cap) = HEX_COLOR_RE.captures(val.trim()) else {
        return false;
    };
    let digits = &cap[1];
    let parts: [u8; 3] = if digits.len() == 3 {
        let mut out = [0u8; 3];
        for (i, ch) in digits.chars().enumerate() {
            let hex = format!("{ch}{ch}");
            out[i] = u8::from_str_radix(&hex, 16).unwrap_or(0);
        }
        out
    } else {
        [
            u8::from_str_radix(&digits[0..2], 16).unwrap_or(0),
            u8::from_str_radix(&digits[2..4], 16).unwrap_or(0),
            u8::from_str_radix(&digits[4..6], 16).unwrap_or(0),
        ]
    };
    parts.iter().all(|&p| p >= 245)
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
struct StyleVisibility {
    hidden: Option<bool>,
    white: Option<bool>,
    tiny_sz: Option<bool>,
    tiny_sz_cs: Option<bool>,
}

impl StyleVisibility {
    /// Compose style-level inheritance (ECMA-376 §17.7.3 toggle semantics for `<w:vanish>`):
    /// `hidden == Some(true)` toggles (XORs) the inherited hidden flag while `Some(false)` or
    /// `None` retains the inherited state. Non-toggle properties (`color`, `sz`, `szCs`) use
    /// last-value-wins override semantics.
    fn compose_style(self, higher: Self) -> Self {
        let base_hidden = self.hidden.unwrap_or(false);
        let toggled_hidden = if higher.hidden == Some(true) {
            !base_hidden
        } else {
            base_hidden
        };
        Self {
            hidden: Some(toggled_hidden),
            white: higher.white.or(self.white),
            tiny_sz: higher.tiny_sz.or(self.tiny_sz),
            tiny_sz_cs: higher.tiny_sz_cs.or(self.tiny_sz_cs),
        }
    }

    /// Apply direct run-level formatting overrides (`<w:rPr>` directly on `<w:r>`):
    /// both `Some(true)` and `Some(false)` (`w:val="0"`) override inherited style state absolutely.
    fn apply_direct(self, direct: Self) -> Self {
        Self {
            hidden: direct.hidden.or(self.hidden),
            white: direct.white.or(self.white),
            tiny_sz: direct.tiny_sz.or(self.tiny_sz),
            tiny_sz_cs: direct.tiny_sz_cs.or(self.tiny_sz_cs),
        }
    }

    fn is_suspicious(self) -> bool {
        self.hidden == Some(true)
            || self.white == Some(true)
            || self.tiny_sz == Some(true)
            || self.tiny_sz_cs == Some(true)
    }
}

/// Shared strict single-root XML validator used across document, header, footer, styles,
/// settings, and OPC relationship parts (M-R10-8).
struct RootValidator {
    expected_ns: Option<u32>,
    expected_local: &'static str,
    root_count: usize,
}

impl RootValidator {
    fn word(expected_local: &'static str) -> Self {
        Self {
            expected_ns: None,
            expected_local,
            root_count: 0,
        }
    }

    fn exact(ns: u32, expected_local: &'static str) -> Self {
        Self {
            expected_ns: Some(ns),
            expected_local,
            root_count: 0,
        }
    }

    fn check_text_at_root(&self, token: &str) -> Result<()> {
        if !token.chars().all(char::is_whitespace) {
            return Err(LocalAtsError::ParseFailed(
                "Unexpected text outside DOCX XML root element".into(),
            ));
        }
        Ok(())
    }

    fn on_root_open(&mut self, el_ns: u32, local_name: &str) -> Result<()> {
        self.root_count += 1;
        if self.root_count > 1 {
            return Err(LocalAtsError::ParseFailed(
                "Multiple root elements in DOCX XML part".into(),
            ));
        }
        let ns_ok = match self.expected_ns {
            None => is_word_ns(el_ns),
            Some(expected) => el_ns == expected,
        };
        if !ns_ok || local_name != self.expected_local {
            return Err(LocalAtsError::ParseFailed(
                "Invalid root element in DOCX XML part".into(),
            ));
        }
        Ok(())
    }

    fn finish(&self) -> Result<()> {
        if self.root_count != 1 {
            return Err(LocalAtsError::ParseFailed(
                "Missing root element in DOCX XML part".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
struct TableConditionalVis {
    band1_horz: StyleVisibility,
    band2_horz: StyleVisibility,
    band1_vert: StyleVisibility,
    band2_vert: StyleVisibility,
    first_row: StyleVisibility,
    last_row: StyleVisibility,
    first_col: StyleVisibility,
    last_col: StyleVisibility,
    nw_cell: StyleVisibility,
    ne_cell: StyleVisibility,
    sw_cell: StyleVisibility,
    se_cell: StyleVisibility,
    /// Inherited `<w:tblStyleRowBandSize w:val="N"/>` (H-R12-20; `None` defaults to `1`).
    row_band_size: Option<usize>,
    /// Inherited `<w:tblStyleColBandSize w:val="N"/>` (H-R12-20; `None` defaults to `1`).
    col_band_size: Option<usize>,
}

impl TableConditionalVis {
    fn compose(self, higher: Self) -> Self {
        Self {
            band1_horz: self.band1_horz.compose_style(higher.band1_horz),
            band2_horz: self.band2_horz.compose_style(higher.band2_horz),
            band1_vert: self.band1_vert.compose_style(higher.band1_vert),
            band2_vert: self.band2_vert.compose_style(higher.band2_vert),
            first_row: self.first_row.compose_style(higher.first_row),
            last_row: self.last_row.compose_style(higher.last_row),
            first_col: self.first_col.compose_style(higher.first_col),
            last_col: self.last_col.compose_style(higher.last_col),
            nw_cell: self.nw_cell.compose_style(higher.nw_cell),
            ne_cell: self.ne_cell.compose_style(higher.ne_cell),
            sw_cell: self.sw_cell.compose_style(higher.sw_cell),
            se_cell: self.se_cell.compose_style(higher.se_cell),
            row_band_size: higher.row_band_size.or(self.row_band_size),
            col_band_size: higher.col_band_size.or(self.col_band_size),
        }
    }

    fn slot_mut(&mut self, kind: &str) -> Option<&mut StyleVisibility> {
        match kind {
            "band1Horz" => Some(&mut self.band1_horz),
            "band2Horz" => Some(&mut self.band2_horz),
            "band1Vert" => Some(&mut self.band1_vert),
            "band2Vert" => Some(&mut self.band2_vert),
            "firstRow" => Some(&mut self.first_row),
            "lastRow" => Some(&mut self.last_row),
            "firstCol" => Some(&mut self.first_col),
            "lastCol" => Some(&mut self.last_col),
            "nwCell" => Some(&mut self.nw_cell),
            "neCell" => Some(&mut self.ne_cell),
            "swCell" => Some(&mut self.sw_cell),
            "seCell" => Some(&mut self.se_cell),
            _ => None,
        }
    }

    fn needs_last_row_lookahead(&self) -> bool {
        let d = StyleVisibility::default();
        self.last_row != d
            || self.sw_cell != d
            || self.se_cell != d
            || self.band1_horz != d
            || self.band2_horz != d
    }
}

#[derive(Default)]
struct ResolvedStyleSheet {
    doc_defaults: StyleVisibility,
    default_table_vis: StyleVisibility,
    default_table_cond: TableConditionalVis,
    default_paragraph_vis: StyleVisibility,
    default_character_vis: StyleVisibility,
    styles: HashMap<String, StyleVisibility>,
    table_cond_styles: HashMap<String, TableConditionalVis>,
}

/// Resolve `w:docDefaults`, the declared default table/paragraph/character styles (`w:default="1"`),
/// conditional table formatting (`<w:tblStylePr w:type="firstRow|lastRow|firstCol|lastCol">`), and
/// memoized `basedOn` style visibility chains from `word/styles.xml`.
///
/// Enforces strict single `<w:styles>` root validation, rejects cyclic style inheritance
/// deterministically, skips historical formatting revisions (`rPrChange`, `pPrChange`), handles
/// self-closing `<w:style/>` elements, and tracks `vanish`, `color`, `sz`, and `szCs` independently.
fn parse_style_sheet(
    styles_xml: &str,
    interner: &mut NsInterner,
    budgets: &mut DocxBudgets,
) -> Result<ResolvedStyleSheet> {
    struct RawStyleEntry {
        based_on: Option<String>,
        vis: StyleVisibility,
        cond: TableConditionalVis,
    }
    let mut raw_styles: HashMap<String, RawStyleEntry> = HashMap::new();
    let mut doc_defaults = StyleVisibility::default();
    let mut default_table_style_id: Option<String> = None;
    let mut default_para_style_id: Option<String> = None;
    let mut default_char_style_id: Option<String> = None;
    let mut stream = XmlStream::new(styles_xml);
    let mut ns = NsTracker::default();
    let mut element_stack: Vec<String> = Vec::new();
    let mut skip_stack: Vec<String> = Vec::new();
    let mut mc = McTracker::default();
    let mut root_val = RootValidator::word("styles");
    let mut current_id: Option<String> = None;
    let mut current_based_on: Option<String> = None;
    let mut current_vis = StyleVisibility::default();
    let mut current_cond = TableConditionalVis::default();
    let mut in_rpr = false;
    let mut in_tbl_style_pr = 0usize;
    let mut active_tbl_style_pr_kind: Option<&'static str> = None;
    let mut in_tbl_style_pr_rpr = false;
    let mut in_doc_defaults = false;
    let mut in_doc_default_rpr = false;

    while let Some(token) = stream.next_token(budgets)? {
        if !token.starts_with('<') {
            if element_stack.is_empty() {
                root_val.check_text_at_root(token)?;
            }
            continue;
        }
        let tag = parse_xml_tag(token, budgets)?;
        if tag.closing {
            if element_stack.pop().as_deref() != Some(tag.name.as_str()) {
                return Err(LocalAtsError::ParseFailed("Unbalanced DOCX XML tag".into()));
            }
            let el_ns = ns.resolve_element(tag.prefix.as_deref())?;
            ns.pop();
            if mc.on_close(el_ns, &tag.local_name, element_stack.len()) {
                continue;
            }
            if !skip_stack.is_empty() {
                if skip_stack.last().map(String::as_str) == Some(tag.local_name.as_str())
                    && matches!(
                        tag.local_name.as_str(),
                        "del"
                            | "rPrChange"
                            | "pPrChange"
                            | "sectPrChange"
                            | "tblPrChange"
                            | "tblGridChange"
                            | "trPrChange"
                            | "tcPrChange"
                    )
                    && is_word_ns(el_ns)
                {
                    skip_stack.pop();
                }
                continue;
            }
            if is_word_ns(el_ns) {
                match tag.local_name.as_str() {
                    "docDefaults" => {
                        in_doc_defaults = false;
                        in_doc_default_rpr = false;
                    }
                    "rPrDefault" => in_doc_default_rpr = false,
                    "rPr" => {
                        in_rpr = false;
                        in_tbl_style_pr_rpr = false;
                        if in_doc_defaults {
                            in_doc_default_rpr = false;
                        }
                    }
                    "tblStylePr" => {
                        in_tbl_style_pr = in_tbl_style_pr.saturating_sub(1);
                        if in_tbl_style_pr == 0 {
                            active_tbl_style_pr_kind = None;
                            in_tbl_style_pr_rpr = false;
                        }
                    }
                    "style" => {
                        if let Some(id) = current_id.take() {
                            raw_styles.insert(
                                id,
                                RawStyleEntry {
                                    based_on: current_based_on.take(),
                                    vis: current_vis,
                                    cond: current_cond,
                                },
                            );
                        }
                        current_vis = StyleVisibility::default();
                        current_cond = TableConditionalVis::default();
                        in_rpr = false;
                        in_tbl_style_pr = 0;
                        active_tbl_style_pr_kind = None;
                        in_tbl_style_pr_rpr = false;
                    }
                    _ => {}
                }
            }
            continue;
        }

        ns.push(&tag.attrs, interner, budgets)?;
        validate_expanded_attributes(&ns, &tag.attrs)?;
        let el_ns = ns.resolve_element(tag.prefix.as_deref())?;
        let depth_before_open = element_stack.len();
        if depth_before_open + 1 > MAX_XML_DEPTH {
            return Err(LocalAtsError::LimitExceeded(
                "DOCX XML exceeds its depth limit".into(),
            ));
        }
        if depth_before_open == 0 {
            root_val.on_root_open(el_ns, &tag.local_name)?;
        }
        if !tag.self_closing {
            element_stack.push(tag.name);
        }
        if mc.on_open(
            el_ns,
            &tag.local_name,
            tag.self_closing,
            &tag.attrs,
            &ns,
            depth_before_open,
            budgets,
        )? == McOpenAction::Skip
        {
            if tag.self_closing {
                ns.pop();
            }
            continue;
        }
        let is_skip_tag = matches!(
            tag.local_name.as_str(),
            "del"
                | "rPrChange"
                | "pPrChange"
                | "sectPrChange"
                | "tblPrChange"
                | "tblPrExChange"
                | "tblGridChange"
                | "trPrChange"
                | "tcPrChange"
        ) && is_word_ns(el_ns);
        if !skip_stack.is_empty() {
            if !tag.self_closing && is_skip_tag {
                skip_stack.push(tag.local_name);
            }
            if tag.self_closing {
                ns.pop();
            }
            continue;
        }
        if !tag.self_closing && is_skip_tag {
            skip_stack.push(tag.local_name);
            continue;
        }

        let word_el = is_word_ns(el_ns);
        if word_el {
            match tag.local_name.as_str() {
                "docDefaults" if !tag.self_closing => {
                    in_doc_defaults = true;
                }
                "rPr" if in_doc_defaults && !tag.self_closing => {
                    in_doc_default_rpr = true;
                }
                "style" => {
                    let style_id = get_word_attr(&ns, &tag.attrs, "styleId").map(String::from);
                    let style_type = get_word_attr(&ns, &tag.attrs, "type");
                    let is_default = get_word_attr(&ns, &tag.attrs, "default")
                        .is_some_and(|v| !FALSE_VAL_RE.is_match(v));
                    if is_default {
                        if style_type == Some("table") {
                            if let Some(ref sid) = style_id {
                                default_table_style_id = Some(sid.clone());
                            }
                        } else if style_type == Some("paragraph") {
                            if let Some(ref sid) = style_id {
                                default_para_style_id = Some(sid.clone());
                            }
                        } else if style_type == Some("character") {
                            if let Some(ref sid) = style_id {
                                default_char_style_id = Some(sid.clone());
                            }
                        }
                    }
                    if tag.self_closing {
                        if let Some(sid) = style_id {
                            raw_styles.insert(
                                sid,
                                RawStyleEntry {
                                    based_on: None,
                                    vis: StyleVisibility::default(),
                                    cond: TableConditionalVis::default(),
                                },
                            );
                        }
                        current_id = None;
                    } else {
                        current_id = style_id;
                    }
                    current_based_on = None;
                    current_vis = StyleVisibility::default();
                    current_cond = TableConditionalVis::default();
                    in_rpr = false;
                    in_tbl_style_pr = 0;
                    active_tbl_style_pr_kind = None;
                    in_tbl_style_pr_rpr = false;
                }
                "tblStylePr" if current_id.is_some() && !tag.self_closing => {
                    in_tbl_style_pr += 1;
                    if in_tbl_style_pr == 1 {
                        active_tbl_style_pr_kind = match get_word_attr(&ns, &tag.attrs, "type") {
                            Some("band1Horz") => Some("band1Horz"),
                            Some("band2Horz") => Some("band2Horz"),
                            Some("band1Vert") => Some("band1Vert"),
                            Some("band2Vert") => Some("band2Vert"),
                            Some("firstRow") => Some("firstRow"),
                            Some("lastRow") => Some("lastRow"),
                            Some("firstCol") => Some("firstCol"),
                            Some("lastCol") => Some("lastCol"),
                            Some("nwCell") => Some("nwCell"),
                            Some("neCell") => Some("neCell"),
                            Some("swCell") => Some("swCell"),
                            Some("seCell") => Some("seCell"),
                            _ => None,
                        };
                        in_tbl_style_pr_rpr = false;
                    }
                }
                "basedOn" if current_id.is_some() => {
                    current_based_on = get_word_attr(&ns, &tag.attrs, "val").map(String::from);
                }
                "tblStyleRowBandSize" if current_id.is_some() && in_tbl_style_pr == 0 => {
                    if let Some(v) = get_word_attr(&ns, &tag.attrs, "val")
                        .and_then(|s| s.trim().parse::<usize>().ok())
                    {
                        current_cond.row_band_size = Some(v.max(1));
                    }
                }
                "tblStyleColBandSize" if current_id.is_some() && in_tbl_style_pr == 0 => {
                    if let Some(v) = get_word_attr(&ns, &tag.attrs, "val")
                        .and_then(|s| s.trim().parse::<usize>().ok())
                    {
                        current_cond.col_band_size = Some(v.max(1));
                    }
                }
                "rPr" if current_id.is_some() && !tag.self_closing => {
                    if in_tbl_style_pr == 0 {
                        in_rpr = true;
                    } else if in_tbl_style_pr == 1 && active_tbl_style_pr_kind.is_some() {
                        in_tbl_style_pr_rpr = true;
                    }
                }
                "vanish" if in_rpr || in_doc_default_rpr || in_tbl_style_pr_rpr => {
                    let val = get_word_attr(&ns, &tag.attrs, "val");
                    let flag = Some(val.is_none_or(|v| !FALSE_VAL_RE.is_match(v)));
                    if in_doc_default_rpr {
                        doc_defaults.hidden = flag;
                    } else if in_tbl_style_pr_rpr {
                        if let Some(slot) =
                            active_tbl_style_pr_kind.and_then(|k| current_cond.slot_mut(k))
                        {
                            slot.hidden = flag;
                        }
                    } else {
                        current_vis.hidden = flag;
                    }
                }
                "color" if in_rpr || in_doc_default_rpr || in_tbl_style_pr_rpr => {
                    let flag = Some(color_is_near_white(get_word_attr(&ns, &tag.attrs, "val")));
                    if in_doc_default_rpr {
                        doc_defaults.white = flag;
                    } else if in_tbl_style_pr_rpr {
                        if let Some(slot) =
                            active_tbl_style_pr_kind.and_then(|k| current_cond.slot_mut(k))
                        {
                            slot.white = flag;
                        }
                    } else {
                        current_vis.white = flag;
                    }
                }
                "sz" if in_rpr || in_doc_default_rpr || in_tbl_style_pr_rpr => {
                    if let Some(v) = get_word_attr(&ns, &tag.attrs, "val")
                        .and_then(|s| s.trim().parse::<f64>().ok())
                    {
                        if v.is_finite() && v > 0.0 {
                            let flag = Some(v <= 4.0);
                            if in_doc_default_rpr {
                                doc_defaults.tiny_sz = flag;
                            } else if in_tbl_style_pr_rpr {
                                if let Some(slot) =
                                    active_tbl_style_pr_kind.and_then(|k| current_cond.slot_mut(k))
                                {
                                    slot.tiny_sz = flag;
                                }
                            } else {
                                current_vis.tiny_sz = flag;
                            }
                        }
                    }
                }
                "szCs" if in_rpr || in_doc_default_rpr || in_tbl_style_pr_rpr => {
                    if let Some(v) = get_word_attr(&ns, &tag.attrs, "val")
                        .and_then(|s| s.trim().parse::<f64>().ok())
                    {
                        if v.is_finite() && v > 0.0 {
                            let flag = Some(v <= 4.0);
                            if in_doc_default_rpr {
                                doc_defaults.tiny_sz_cs = flag;
                            } else if in_tbl_style_pr_rpr {
                                if let Some(slot) =
                                    active_tbl_style_pr_kind.and_then(|k| current_cond.slot_mut(k))
                                {
                                    slot.tiny_sz_cs = flag;
                                }
                            } else {
                                current_vis.tiny_sz_cs = flag;
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        if tag.self_closing {
            ns.pop();
        }
    }
    if !element_stack.is_empty() {
        return Err(LocalAtsError::ParseFailed("Unbalanced DOCX XML tag".into()));
    }
    root_val.finish()?;

    // Memoized iterative `basedOn` resolution (O(S)) with deterministic cycle rejection and
    // ECMA-376 toggle-property composition for `<w:vanish>`, covering base styles and
    // conditional `firstRow` / `lastRow` / `firstCol` / `lastCol` table styles.
    let mut resolved: HashMap<String, StyleVisibility> = HashMap::with_capacity(raw_styles.len());
    let mut resolved_cond: HashMap<String, TableConditionalVis> = HashMap::new();
    for id in raw_styles.keys() {
        if resolved.contains_key(id.as_str()) {
            continue;
        }
        let mut chain: Vec<&str> = Vec::new();
        let mut on_path: HashSet<&str> = HashSet::new();
        let mut cur: Option<&str> = Some(id.as_str());
        let mut base_vis = StyleVisibility::default();
        let mut base_cond = TableConditionalVis::default();
        while let Some(sid) = cur {
            if let Some(&cached) = resolved.get(sid) {
                base_vis = cached;
                base_cond = resolved_cond.get(sid).copied().unwrap_or_default();
                break;
            }
            if !on_path.insert(sid) {
                return Err(LocalAtsError::ParseFailed(
                    "Cyclic style inheritance in DOCX".into(),
                ));
            }
            let Some(entry) = raw_styles.get(sid) else {
                break;
            };
            chain.push(sid);
            cur = entry.based_on.as_deref();
        }
        let mut acc = base_vis;
        let mut acc_cond = base_cond;
        for sid in chain.into_iter().rev() {
            let entry = &raw_styles[sid];
            acc = acc.compose_style(entry.vis);
            acc_cond = acc_cond.compose(entry.cond);
            resolved.insert(sid.to_string(), acc);
            if acc_cond != TableConditionalVis::default() {
                resolved_cond.insert(sid.to_string(), acc_cond);
            }
        }
    }

    let default_table_vis = default_table_style_id
        .as_deref()
        .and_then(|sid| resolved.get(sid).copied())
        .unwrap_or_default();
    let default_table_cond = default_table_style_id
        .as_deref()
        .and_then(|sid| resolved_cond.get(sid).copied())
        .unwrap_or_default();
    let default_paragraph_vis = default_para_style_id
        .as_deref()
        .and_then(|sid| resolved.get(sid).copied())
        .unwrap_or_default();
    let default_character_vis = default_char_style_id
        .as_deref()
        .and_then(|sid| resolved.get(sid).copied())
        .unwrap_or_default();

    Ok(ResolvedStyleSheet {
        doc_defaults,
        default_table_vis,
        default_table_cond,
        default_paragraph_vis,
        default_character_vis,
        styles: resolved,
        table_cond_styles: resolved_cond,
    })
}

/// Check `word/settings.xml` for active `<w:evenAndOddHeaders>` with strict single `<w:settings>`
/// root validation and full OOXML MCE branch selection.
fn parse_even_and_odd_headers(
    settings_xml: &str,
    interner: &mut NsInterner,
    budgets: &mut DocxBudgets,
) -> Result<bool> {
    let mut enabled = false;
    let mut stream = XmlStream::new(settings_xml);
    let mut ns = NsTracker::default();
    let mut element_stack: Vec<String> = Vec::new();
    let mut skip_stack: Vec<String> = Vec::new();
    let mut mc = McTracker::default();
    let mut root_val = RootValidator::word("settings");
    while let Some(token) = stream.next_token(budgets)? {
        if !token.starts_with('<') {
            if element_stack.is_empty() {
                root_val.check_text_at_root(token)?;
            }
            continue;
        }
        let tag = parse_xml_tag(token, budgets)?;
        if tag.closing {
            if element_stack.pop().as_deref() != Some(tag.name.as_str()) {
                return Err(LocalAtsError::ParseFailed("Unbalanced DOCX XML tag".into()));
            }
            let el_ns = ns.resolve_element(tag.prefix.as_deref())?;
            ns.pop();
            if mc.on_close(el_ns, &tag.local_name, element_stack.len()) {
                continue;
            }
            if !skip_stack.is_empty()
                && skip_stack.last().map(String::as_str) == Some(tag.local_name.as_str())
                && tag.local_name == "del"
                && is_word_ns(el_ns)
            {
                skip_stack.pop();
            }
            continue;
        }
        ns.push(&tag.attrs, interner, budgets)?;
        validate_expanded_attributes(&ns, &tag.attrs)?;
        let el_ns = ns.resolve_element(tag.prefix.as_deref())?;
        let depth_before_open = element_stack.len();
        if depth_before_open + 1 > MAX_XML_DEPTH {
            return Err(LocalAtsError::LimitExceeded(
                "DOCX XML exceeds its depth limit".into(),
            ));
        }
        if depth_before_open == 0 {
            root_val.on_root_open(el_ns, &tag.local_name)?;
        }
        if !tag.self_closing {
            element_stack.push(tag.name);
        }
        if mc.on_open(
            el_ns,
            &tag.local_name,
            tag.self_closing,
            &tag.attrs,
            &ns,
            depth_before_open,
            budgets,
        )? == McOpenAction::Skip
        {
            if tag.self_closing {
                ns.pop();
            }
            continue;
        }
        let is_skip = tag.local_name == "del" && is_word_ns(el_ns);
        if !skip_stack.is_empty() {
            if !tag.self_closing && is_skip {
                skip_stack.push(tag.local_name);
            }
            if tag.self_closing {
                ns.pop();
            }
            continue;
        }
        if !tag.self_closing && is_skip {
            skip_stack.push(tag.local_name);
            continue;
        }
        if is_word_ns(el_ns) && tag.local_name == "evenAndOddHeaders" {
            let val = get_word_attr(&ns, &tag.attrs, "val");
            enabled = val.is_none_or(|v| !FALSE_VAL_RE.is_match(v));
        }
        if tag.self_closing {
            ns.pop();
        }
    }
    if !element_stack.is_empty() {
        return Err(LocalAtsError::ParseFailed("Unbalanced DOCX XML tag".into()));
    }
    root_val.finish()?;
    Ok(enabled)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RelKind {
    Header,
    Footer,
}

/// Resolve an OPC relationship `Target` relative to `word/document.xml` per ECMA-376 Part 2:
/// leading `/` targets resolve from package root (`/word/header1.xml` -> `word/header1.xml`,
/// `/header1.xml` -> `header1.xml`); relative targets resolve under `word/`.
fn resolve_document_rel_target(target: &str) -> Option<String> {
    if target.is_empty() || target.contains('\\') || target.contains("..") {
        return None;
    }
    let lowered = target.to_lowercase();
    let resolved = if let Some(root_rel) = lowered.strip_prefix('/') {
        root_rel.to_string()
    } else {
        format!("word/{}", lowered.trim_start_matches("./"))
    };
    Some(resolved)
}

/// Parse `word/_rels/document.xml.rels` into an `Id -> (Header|Footer, canonical_part_name)` map
/// with strict `<Relationships>` root validation and exact official OOXML transitional/strict
/// header and footer relationship URIs.
fn parse_header_footer_rels(
    rels_xml: &str,
    interner: &mut NsInterner,
    budgets: &mut DocxBudgets,
) -> Result<HashMap<String, (RelKind, String)>> {
    let mut rels: HashMap<String, (RelKind, String)> = HashMap::new();
    let mut stream = XmlStream::new(rels_xml);
    let mut ns = NsTracker::default();
    let mut element_stack: Vec<String> = Vec::new();
    let mut root_val = RootValidator::exact(NS_RELS, "Relationships");

    while let Some(token) = stream.next_token(budgets)? {
        if !token.starts_with('<') {
            if element_stack.is_empty() {
                root_val.check_text_at_root(token)?;
            }
            continue;
        }
        let tag = parse_xml_tag(token, budgets)?;
        if tag.closing {
            if element_stack.pop().as_deref() != Some(tag.name.as_str()) {
                return Err(LocalAtsError::ParseFailed("Unbalanced DOCX XML tag".into()));
            }
            ns.pop();
            continue;
        }
        ns.push(&tag.attrs, interner, budgets)?;
        validate_expanded_attributes(&ns, &tag.attrs)?;
        let el_ns = ns.resolve_element(tag.prefix.as_deref())?;
        let depth_before_open = element_stack.len();
        if depth_before_open + 1 > MAX_XML_DEPTH {
            return Err(LocalAtsError::LimitExceeded(
                "DOCX XML exceeds its depth limit".into(),
            ));
        }
        if depth_before_open == 0 {
            root_val.on_root_open(el_ns, &tag.local_name)?;
        }
        let in_rels_ns = el_ns == NS_RELS;
        if in_rels_ns && tag.local_name == "Relationship" {
            let rel_id = get_plain_attr(&tag.attrs, "Id").unwrap_or("");
            let rel_type = get_plain_attr(&tag.attrs, "Type").unwrap_or("");
            let target = get_plain_attr(&tag.attrs, "Target").unwrap_or("");
            let mode = get_plain_attr(&tag.attrs, "TargetMode").unwrap_or("");
            if !rel_id.is_empty() && !mode.eq_ignore_ascii_case("External") {
                if let Some(part_name) = resolve_document_rel_target(target) {
                    if matches!(
                        rel_type,
                        HEADER_REL_TYPE_TRANSITIONAL | HEADER_REL_TYPE_STRICT
                    ) && HEADER_PART_RE.is_match(&part_name)
                    {
                        rels.entry(rel_id.to_string())
                            .or_insert((RelKind::Header, part_name));
                    } else if matches!(
                        rel_type,
                        FOOTER_REL_TYPE_TRANSITIONAL | FOOTER_REL_TYPE_STRICT
                    ) && FOOTER_PART_RE.is_match(&part_name)
                    {
                        rels.entry(rel_id.to_string())
                            .or_insert((RelKind::Footer, part_name));
                    }
                }
            }
        }
        if tag.self_closing {
            ns.pop();
        } else {
            element_stack.push(tag.name);
            if element_stack.len() > MAX_XML_DEPTH {
                return Err(LocalAtsError::LimitExceeded(
                    "DOCX XML exceeds its depth limit".into(),
                ));
            }
        }
    }
    if !element_stack.is_empty() {
        return Err(LocalAtsError::ParseFailed("Unbalanced DOCX XML tag".into()));
    }
    root_val.finish()?;
    Ok(rels)
}

fn normalize_paragraph_text(text: &str) -> String {
    text.replace('\u{00a0}', " ")
        .replace('\u{2011}', "-")
        .split('\n')
        .map(|line| SPACES_RE.replace_all(line, " ").trim().to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

struct WordXmlExtraction {
    lines: Vec<String>,
    hidden_texts: Vec<String>,
    hidden_items: usize,
    header_ref_ids: Vec<String>,
    footer_ref_ids: Vec<String>,
}

struct RunFrame {
    style_vis: StyleVisibility,
    direct_vis: StyleVisibility,
    /// Enclosing run chain `(style_vis, direct_vis)` for nested `<w:ruby>` runs inside table cells
    /// so each run resolves its own default/explicit style independently while inheriting ancestor
    /// hiding identically to standalone `effective_vis` (M-R12-11, M-R13-9, R14, R15 `outerCell`).
    outer_run_chain: Vec<(StyleVisibility, StyleVisibility)>,
    inherited_outer_hidden: bool,
    hidden_run_text: String,
    in_text: bool,
    run_seq: usize,
}

impl RunFrame {
    fn new(
        default_character_vis: StyleVisibility,
        inherited_outer_hidden: bool,
        run_seq: usize,
    ) -> Self {
        Self {
            style_vis: default_character_vis,
            direct_vis: StyleVisibility::default(),
            outer_run_chain: Vec::new(),
            inherited_outer_hidden,
            hidden_run_text: String::new(),
            in_text: false,
            run_seq,
        }
    }

    /// Create a nested run frame inside a table cell (e.g. `<w:ruby>`). Initializes `style_vis`
    /// to `default_character_vis` (identically to standalone `RunFrame::new`) and stores the
    /// enclosing run chain so `render_row` evaluates each ancestor and the nested run cleanly
    /// without double-XORing styles or dropping the default character style (R15 `outerCell`,
    /// `explicitCell`, `innerCell`, `rubyDefaultCell`, `rubyTog`).
    fn new_nested_in_cell(
        default_character_vis: StyleVisibility,
        outer_run_chain: Vec<(StyleVisibility, StyleVisibility)>,
        run_seq: usize,
    ) -> Self {
        Self {
            style_vis: default_character_vis,
            direct_vis: StyleVisibility::default(),
            outer_run_chain,
            inherited_outer_hidden: false,
            hidden_run_text: String::new(),
            in_text: false,
            run_seq,
        }
    }

    fn finish_hidden(&mut self, hidden_texts: &mut Vec<String>) {
        let trimmed = self.hidden_run_text.trim();
        if !trimmed.is_empty() {
            hidden_texts.push(trimmed.to_string());
        }
        self.hidden_run_text.clear();
    }
}

/// An item inside a buffered table cell paragraph: either a styled text fragment or an inline
/// hidden-text diagnostic emitted by a nested story (`txbxContent`) in exact source order (M-R12-10).
enum CellChunk {
    Run(CellRunChunk),
    HiddenNote(String),
}

struct CellRunChunk {
    text: String,
    base_vis: StyleVisibility,
    para_vis: StyleVisibility,
    outer_run_chain: Vec<(StyleVisibility, StyleVisibility)>,
    run_style_vis: StyleVisibility,
    run_direct_vis: StyleVisibility,
    run_seq: usize,
}

struct CellParagraph {
    is_bullet: bool,
    chunks: Vec<CellChunk>,
}

enum CellItem {
    Paragraph(CellParagraph),
    PreRenderedLines(Vec<String>),
    HiddenItems(Vec<String>),
}

struct CellFrame {
    items: Vec<CellItem>,
    deleted: bool,
}

/// Per ECMA-376 §17.4.56 / MS-OI29500 `tblLook`, omitting `<w:tblLook>` defaults `noHBand` and
/// `noVBand` to `0` (horizontal and vertical banding enabled) while special row/column flags
/// default to `false` (H-R13-17).
#[derive(Clone, Copy)]
struct TableLookFlags {
    first_row: bool,
    last_row: bool,
    first_col: bool,
    last_col: bool,
    hband: bool,
    vband: bool,
}

impl Default for TableLookFlags {
    fn default() -> Self {
        Self {
            first_row: false,
            last_row: false,
            first_col: false,
            last_col: false,
            hband: true,
            vband: true,
        }
    }
}

type PendingLastRow = (usize, TableLookFlags, usize, usize, Vec<CellFrame>);

struct TableFrame {
    /// Surviving (non-deleted) cells collected for the currently open `<w:tr>`.
    row_cells: Vec<CellFrame>,
    /// Single-row buffer holding `(visible_row_index, eff_look, row_band_size, col_band_size, cells)`
    /// for the most recent surviving row when `lastRow` lookahead is needed, flushed with
    /// `is_last_row = false` on the next surviving row and with `is_last_row = true` on `</w:tbl>`.
    pending_last_row: Option<PendingLastRow>,
    style_vis: StyleVisibility,
    /// Pre-resolved conditional table styles looked up ONCE on `<w:tbl>` / `<w:tblStyle>` so
    /// per-token visibility is O(1) (M-R10-9).
    cond: TableConditionalVis,
    /// Direct `<w:tblPr>` overrides for `<w:tblStyleRowBandSize>` / `<w:tblStyleColBandSize>` (H-R12-20).
    direct_row_band_size: Option<usize>,
    direct_col_band_size: Option<usize>,
    look: TableLookFlags,
    /// Row-level `<w:tblPrEx>` overrides active for the currently open `<w:tr>` (R14 `bandOverride`).
    row_look_override: Option<TableLookFlags>,
    row_band_size_override: Option<usize>,
    col_band_size_override: Option<usize>,
    visible_row_index: usize,
    visible_col_index: usize,
    current_row_deleted: bool,
}

fn apply_tbl_look_attrs(
    ns: &NsTracker,
    attrs: &[(String, String)],
    mut look: TableLookFlags,
) -> TableLookFlags {
    let bitmask =
        get_word_attr(ns, attrs, "val").and_then(|v| u32::from_str_radix(v.trim(), 16).ok());
    if let Some(fr_attr) = get_word_attr(ns, attrs, "firstRow") {
        look.first_row = !FALSE_VAL_RE.is_match(fr_attr);
    } else if let Some(mask) = bitmask {
        look.first_row = (mask & 0x0020) != 0;
    }
    if let Some(lr_attr) = get_word_attr(ns, attrs, "lastRow") {
        look.last_row = !FALSE_VAL_RE.is_match(lr_attr);
    } else if let Some(mask) = bitmask {
        look.last_row = (mask & 0x0040) != 0;
    }
    if let Some(fc_attr) = get_word_attr(ns, attrs, "firstColumn") {
        look.first_col = !FALSE_VAL_RE.is_match(fc_attr);
    } else if let Some(mask) = bitmask {
        look.first_col = (mask & 0x0080) != 0;
    }
    if let Some(lc_attr) = get_word_attr(ns, attrs, "lastColumn") {
        look.last_col = !FALSE_VAL_RE.is_match(lc_attr);
    } else if let Some(mask) = bitmask {
        look.last_col = (mask & 0x0100) != 0;
    }
    if let Some(no_hb) = get_word_attr(ns, attrs, "noHBand") {
        look.hband = FALSE_VAL_RE.is_match(no_hb);
    } else if let Some(mask) = bitmask {
        look.hband = (mask & 0x0200) == 0;
    }
    if let Some(no_vb) = get_word_attr(ns, attrs, "noVBand") {
        look.vband = FALSE_VAL_RE.is_match(no_vb);
    } else if let Some(mask) = bitmask {
        look.vband = (mask & 0x0400) == 0;
    }
    look
}

impl TableFrame {
    /// Compose ECMA-376 §17.7.6 table conditional formatting in exact specification precedence:
    /// `wholeTable` (already in `base_vis`) -> vertical band (`band1Vert`/`band2Vert`)
    /// -> horizontal band (`band1Horz`/`band2Horz`, H-R12-20) -> row overrides (`firstRow`,
    /// `lastRow`) -> column overrides (`firstCol`, `lastCol`, H-R11-17) -> corner cells (`nwCell`,
    /// `neCell`, `swCell`, `seCell`, H-R11-16), respecting `<w:tblStyleRowBandSize>` and
    /// `<w:tblStyleColBandSize>`.
    #[allow(clippy::too_many_arguments)]
    fn compose_cell_cond(
        base: StyleVisibility,
        cond: &TableConditionalVis,
        look: &TableLookFlags,
        row_band_size: usize,
        col_band_size: usize,
        row_idx: usize,
        is_last_row: bool,
        col_idx: usize,
        is_last_col: bool,
    ) -> StyleVisibility {
        let d = StyleVisibility::default();
        let mut vis = base;
        let is_first_row = look.first_row && row_idx == 0;
        let is_eff_last_row = look.last_row && is_last_row;
        let is_first_col = look.first_col && col_idx == 0;
        let is_eff_last_col = look.last_col && is_last_col;

        // ECMA-376 §17.7.6: Vertical bands apply BEFORE horizontal bands (horizontal bands win).
        if look.vband && !is_first_col && !is_eff_last_col {
            let body_c = if look.first_col {
                col_idx.saturating_sub(1)
            } else {
                col_idx
            };
            let band_idx = body_c / col_band_size.max(1);
            let b = if (band_idx & 1) == 0 {
                cond.band1_vert
            } else {
                cond.band2_vert
            };
            if b != d {
                vis = vis.compose_style(b);
            }
        }
        if look.hband && !is_first_row && !is_eff_last_row {
            let body_r = if look.first_row {
                row_idx.saturating_sub(1)
            } else {
                row_idx
            };
            let band_idx = body_r / row_band_size.max(1);
            let b = if (band_idx & 1) == 0 {
                cond.band1_horz
            } else {
                cond.band2_horz
            };
            if b != d {
                vis = vis.compose_style(b);
            }
        }
        if is_first_row && cond.first_row != d {
            vis = vis.compose_style(cond.first_row);
        }
        if is_eff_last_row && cond.last_row != d {
            vis = vis.compose_style(cond.last_row);
        }
        if is_first_col && cond.first_col != d {
            vis = vis.compose_style(cond.first_col);
        }
        if is_eff_last_col && cond.last_col != d {
            vis = vis.compose_style(cond.last_col);
        }
        if is_first_row && is_first_col && cond.nw_cell != d {
            vis = vis.compose_style(cond.nw_cell);
        }
        if is_first_row && is_eff_last_col && cond.ne_cell != d {
            vis = vis.compose_style(cond.ne_cell);
        }
        if is_eff_last_row && is_first_col && cond.sw_cell != d {
            vis = vis.compose_style(cond.sw_cell);
        }
        if is_eff_last_row && is_eff_last_col && cond.se_cell != d {
            vis = vis.compose_style(cond.se_cell);
        }
        vis
    }

    fn effective_row_band_size(&self) -> usize {
        self.direct_row_band_size
            .or(self.cond.row_band_size)
            .unwrap_or(1)
            .max(1)
    }

    fn effective_col_band_size(&self) -> usize {
        self.direct_col_band_size
            .or(self.cond.col_band_size)
            .unwrap_or(1)
            .max(1)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_row(
        row_cells: Vec<CellFrame>,
        cond: &TableConditionalVis,
        look: &TableLookFlags,
        row_band_size: usize,
        col_band_size: usize,
        row_idx: usize,
        is_last_row: bool,
        budgets: &mut DocxBudgets,
    ) -> Result<(Vec<String>, Vec<String>)> {
        let cell_count = row_cells.len();
        let mut rendered_cells: Vec<String> = Vec::with_capacity(cell_count);
        let mut row_hidden: Vec<String> = Vec::new();

        for (c_idx, cell) in row_cells.into_iter().enumerate() {
            let is_last_col = c_idx + 1 == cell_count;
            let mut cell_lines: Vec<String> = Vec::new();
            for item in cell.items {
                match item {
                    CellItem::PreRenderedLines(lines) => cell_lines.extend(lines),
                    CellItem::HiddenItems(hidden) => row_hidden.extend(hidden),
                    CellItem::Paragraph(para) => {
                        let mut visible_para = String::new();
                        let mut active_hidden = String::new();
                        let mut active_hidden_seq: Option<usize> = None;
                        for entry in para.chunks {
                            match entry {
                                CellChunk::HiddenNote(note) => {
                                    let trimmed = active_hidden.trim();
                                    if !trimmed.is_empty() {
                                        row_hidden.push(trimmed.to_string());
                                    }
                                    active_hidden.clear();
                                    active_hidden_seq = None;
                                    let note_t = note.trim();
                                    if !note_t.is_empty() {
                                        row_hidden.push(note_t.to_string());
                                    }
                                }
                                CellChunk::Run(chunk) => {
                                    let cell_para_vis = Self::compose_cell_cond(
                                        chunk.base_vis,
                                        cond,
                                        look,
                                        row_band_size,
                                        col_band_size,
                                        row_idx,
                                        is_last_row,
                                        c_idx,
                                        is_last_col,
                                    )
                                    .compose_style(chunk.para_vis);
                                    let mut outer_hidden = false;
                                    for &(anc_style, anc_direct) in &chunk.outer_run_chain {
                                        let mut anc_vis = cell_para_vis
                                            .compose_style(anc_style)
                                            .apply_direct(anc_direct);
                                        if outer_hidden && anc_direct.hidden.is_none() {
                                            anc_vis.hidden = Some(true);
                                        }
                                        outer_hidden = anc_vis.is_suspicious();
                                    }
                                    let mut vis = cell_para_vis
                                        .compose_style(chunk.run_style_vis)
                                        .apply_direct(chunk.run_direct_vis);
                                    if outer_hidden && chunk.run_direct_vis.hidden.is_none() {
                                        vis.hidden = Some(true);
                                    }
                                    if vis.is_suspicious() {
                                        if active_hidden_seq != Some(chunk.run_seq) {
                                            let trimmed = active_hidden.trim();
                                            if !trimmed.is_empty() {
                                                row_hidden.push(trimmed.to_string());
                                            }
                                            active_hidden.clear();
                                            active_hidden_seq = Some(chunk.run_seq);
                                        }
                                        active_hidden.push_str(&chunk.text);
                                    } else {
                                        let trimmed = active_hidden.trim();
                                        if !trimmed.is_empty() {
                                            row_hidden.push(trimmed.to_string());
                                        }
                                        active_hidden.clear();
                                        active_hidden_seq = None;
                                        visible_para.push_str(&chunk.text);
                                    }
                                }
                            }
                        }
                        let trimmed = active_hidden.trim();
                        if !trimmed.is_empty() {
                            row_hidden.push(trimmed.to_string());
                        }
                        let normalized = normalize_paragraph_text(&visible_para);
                        let para_lines: Vec<String> = normalized
                            .split('\n')
                            .map(|l| SPACES_RE.replace_all(l, " ").trim().to_string())
                            .filter(|l| !l.is_empty())
                            .collect();
                        for (idx, line) in para_lines.into_iter().enumerate() {
                            if para.is_bullet && idx == 0 {
                                budgets.charge_char_count(2)?;
                                cell_lines.push(format!("• {line}"));
                            } else {
                                cell_lines.push(line);
                            }
                        }
                    }
                }
            }
            let cell_text = normalize_paragraph_text(&cell_lines.join("\n"))
                .trim()
                .to_string();
            if !cell_text.is_empty() {
                rendered_cells.push(cell_text);
            }
        }

        let mut buckets: Vec<Vec<String>> = Vec::new();
        for cell in rendered_cells {
            let mut row_line_idx = 0usize;
            for line in cell.split('\n') {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if row_line_idx == buckets.len() {
                    buckets.push(Vec::new());
                }
                buckets[row_line_idx].push(trimmed.to_string());
                row_line_idx += 1;
            }
        }
        let mut row_lines = Vec::with_capacity(buckets.len());
        for parts in buckets {
            if !parts.is_empty() {
                if parts.len() > 1 {
                    budgets.charge_char_count((parts.len() - 1) * 3)?;
                }
                let joined = parts.join(" | ");
                row_lines.push(SPACES_RE.replace_all(&joined, " ").trim().to_string());
            }
        }
        Ok((row_lines, row_hidden))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FieldState {
    InInstr,
    InResult,
}

struct StoryFrame {
    lines: Vec<String>,
    staged_hidden: Vec<String>,
    cell_stack: Vec<CellFrame>,
    table_stack: Vec<TableFrame>,
    /// Active complex-field nesting stack (`<w:fldChar w:fldCharType="begin|separate|end"/>`) per
    /// ECMA-376 §17.16.18 so cached result text inside nested fields within an enclosing field's
    /// instruction phase (`IF` + `MERGEFIELD`) is excluded (R15 `nestedField.docx`).
    field_stack: Vec<FieldState>,
    /// O(1) running count of active `FieldState::InInstr` entries in `field_stack` (R16 nested
    /// result-field scaling fix: avoids scanning `field_stack` per text token).
    field_instr_count: usize,
    current_paragraph: String,
    current_cell_chunks: Vec<CellChunk>,
    paragraph_is_bullet: bool,
    paragraph_style_vis: StyleVisibility,
    in_paragraph: bool,
    next_run_seq: usize,
    /// Stacked run frames protect enclosing run visibility, character style, text state, and
    /// hidden buffers across nested runs (such as `<w:ruby>` phonetic annotations).
    run_stack: Vec<RunFrame>,
    /// Fallback direct formatting when a run property appears outside an explicit `<w:r>`.
    fallback_run: RunFrame,
    open_depth: Option<usize>,
    opened_by_paragraph: bool,
}

impl StoryFrame {
    fn new(
        sheet: &ResolvedStyleSheet,
        open_depth: Option<usize>,
        opened_by_paragraph: bool,
    ) -> Self {
        Self {
            lines: Vec::new(),
            staged_hidden: Vec::new(),
            cell_stack: Vec::new(),
            table_stack: Vec::new(),
            field_stack: Vec::new(),
            field_instr_count: 0,
            current_paragraph: String::new(),
            current_cell_chunks: Vec::new(),
            paragraph_is_bullet: false,
            paragraph_style_vis: sheet.default_paragraph_vis,
            in_paragraph: opened_by_paragraph,
            next_run_seq: 1,
            run_stack: Vec::new(),
            fallback_run: RunFrame::new(sheet.default_character_vis, false, 0),
            open_depth,
            opened_by_paragraph,
        }
    }

    fn in_field_instruction(&self) -> bool {
        self.field_instr_count > 0
    }

    /// Returns `true` when any enclosing table cell or table row on this story frame is marked
    /// deleted (`<w:tcPr><w:cellDel/>` or `<w:trPr><w:del/>`), including nested tables inside a
    /// deleted outer cell/row (R17 `doc17/deletedBeforeNested`, `sepNested`, `endNested`).
    fn in_deleted_table_part(&self) -> bool {
        self.cell_stack.iter().any(|c| c.deleted)
            || self.table_stack.iter().any(|t| t.current_row_deleted)
    }

    fn alloc_run_seq(&mut self) -> usize {
        let seq = self.next_run_seq;
        self.next_run_seq = self.next_run_seq.wrapping_add(1);
        seq
    }

    fn active_run(&self) -> &RunFrame {
        self.run_stack.last().unwrap_or(&self.fallback_run)
    }

    fn active_run_mut(&mut self) -> &mut RunFrame {
        self.run_stack.last_mut().unwrap_or(&mut self.fallback_run)
    }

    /// Base visibility (`docDefaults -> whole-table style`) in O(1) without pre-applying row or
    /// column conditional regions, so `TableFrame::compose_cell_cond` applies all regions in exact
    /// ECMA-376 §17.7.6 precedence (bands -> rows -> columns -> corners, H-R11-16 & H-R11-17).
    fn base_table_vis(&self, sheet: &ResolvedStyleSheet) -> StyleVisibility {
        let mut vis = sheet.doc_defaults;
        if let Some(tbl) = self.table_stack.last() {
            vis = vis.compose_style(tbl.style_vis);
        }
        vis
    }

    fn effective_vis(&self, sheet: &ResolvedStyleSheet) -> StyleVisibility {
        let mut vis = self.base_table_vis(sheet);
        if let Some(tbl) = self.table_stack.last() {
            let eff_look = tbl.row_look_override.as_ref().unwrap_or(&tbl.look);
            let eff_row_bs = tbl
                .row_band_size_override
                .unwrap_or_else(|| tbl.effective_row_band_size());
            let eff_col_bs = tbl
                .col_band_size_override
                .unwrap_or_else(|| tbl.effective_col_band_size());
            vis = TableFrame::compose_cell_cond(
                vis,
                &tbl.cond,
                eff_look,
                eff_row_bs,
                eff_col_bs,
                tbl.visible_row_index,
                false,
                tbl.visible_col_index,
                false,
            );
        }
        let run = self.active_run();
        vis = vis
            .compose_style(self.paragraph_style_vis)
            .compose_style(run.style_vis)
            .apply_direct(run.direct_vis);
        if run.inherited_outer_hidden && run.direct_vis.hidden.is_none() {
            vis.hidden = Some(true);
        }
        vis
    }

    /// Record text emitted by `<w:t>`, `<w:tab/>`, `<w:noBreakHyphen/>`, or `<w:br/>`/`<w:cr/>`.
    /// When inside a table cell (`!cell_stack.is_empty()`), stage styled chunks so cell/row
    /// deletion (`cellDel`, `trPr/del`), `lastCol`, and `lastRow` are resolved before committing
    /// visible text or hidden-text diagnostics.
    fn push_text(&mut self, text: &str, sheet: &ResolvedStyleSheet) {
        if self.in_field_instruction() {
            return;
        }
        if !self.cell_stack.is_empty() {
            let base_vis = self.base_table_vis(sheet);
            let para_vis = self.paragraph_style_vis;
            let run = self.run_stack.last().unwrap_or(&self.fallback_run);
            let outer_run_chain = &run.outer_run_chain;
            let run_style_vis = run.style_vis;
            let run_direct_vis = run.direct_vis;
            let run_seq = run.run_seq;
            if let Some(CellChunk::Run(last)) = self.current_cell_chunks.last_mut() {
                if last.base_vis == base_vis
                    && last.para_vis == para_vis
                    && last.outer_run_chain == *outer_run_chain
                    && last.run_style_vis == run_style_vis
                    && last.run_direct_vis == run_direct_vis
                    && last.run_seq == run_seq
                {
                    last.text.push_str(text);
                    return;
                }
            }
            let cloned_chain = outer_run_chain.clone();
            self.current_cell_chunks.push(CellChunk::Run(CellRunChunk {
                text: text.to_string(),
                base_vis,
                para_vis,
                outer_run_chain: cloned_chain,
                run_style_vis,
                run_direct_vis,
                run_seq,
            }));
            return;
        }
        if self.effective_vis(sheet).is_suspicious() {
            self.active_run_mut().hidden_run_text.push_str(text);
        } else {
            self.current_paragraph.push_str(text);
        }
    }

    fn append_lines_and_hidden(&mut self, emitted: Vec<String>, hidden: Vec<String>) {
        if !self.cell_stack.is_empty() {
            // M-R12-10: When a hidden-only nested story closes inside an open cell paragraph,
            // splice its hidden notes directly into `current_cell_chunks` in exact source order
            // without splitting the visible paragraph buffer.
            if emitted.is_empty() && self.in_paragraph {
                for note in hidden {
                    self.current_cell_chunks.push(CellChunk::HiddenNote(note));
                }
                let next_seq = self.alloc_run_seq();
                self.active_run_mut().run_seq = next_seq;
                return;
            }
            if let Some(cell) = self.cell_stack.last_mut() {
                if !emitted.is_empty() {
                    cell.items.push(CellItem::PreRenderedLines(emitted));
                }
                if !hidden.is_empty() {
                    cell.items.push(CellItem::HiddenItems(hidden));
                }
            }
        } else {
            self.lines.extend(emitted);
            self.staged_hidden.extend(hidden);
        }
    }

    fn flush_paragraph_buffer(&mut self, budgets: &mut DocxBudgets) -> Result<()> {
        if !self.cell_stack.is_empty() {
            if !self.current_cell_chunks.is_empty() {
                let chunks = std::mem::take(&mut self.current_cell_chunks);
                let is_bullet = self.paragraph_is_bullet;
                self.paragraph_is_bullet = false;
                if let Some(cell) = self.cell_stack.last_mut() {
                    cell.items
                        .push(CellItem::Paragraph(CellParagraph { is_bullet, chunks }));
                }
            }
            self.current_paragraph.clear();
            return Ok(());
        }
        let normalized = normalize_paragraph_text(&self.current_paragraph);
        let paragraph_lines: Vec<String> = normalized
            .split('\n')
            .map(|l| SPACES_RE.replace_all(l, " ").trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();
        if !paragraph_lines.is_empty() {
            let mut emitted = Vec::with_capacity(paragraph_lines.len());
            for (idx, line) in paragraph_lines.into_iter().enumerate() {
                if self.paragraph_is_bullet && idx == 0 {
                    budgets.charge_char_count(2)?;
                    emitted.push(format!("• {line}"));
                } else {
                    emitted.push(line);
                }
            }
            self.lines.extend(emitted);
            self.paragraph_is_bullet = false;
        }
        self.current_paragraph.clear();
        Ok(())
    }

    fn finish_active_hidden_run(&mut self) {
        if self.cell_stack.is_empty() {
            let hidden = &mut self.staged_hidden;
            if let Some(run) = self.run_stack.last_mut() {
                run.finish_hidden(hidden);
            } else {
                self.fallback_run.finish_hidden(hidden);
            }
        }
    }

    fn finish_all_hidden_runs(&mut self) {
        if self.cell_stack.is_empty() {
            let hidden = &mut self.staged_hidden;
            for run in self.run_stack.iter_mut().rev() {
                run.finish_hidden(hidden);
            }
            self.fallback_run.finish_hidden(hidden);
        }
    }
}

type XmlElemEntry = (String, u32, String, bool);

/// Return the nearest two non-transparent Word ancestry frames (`(parent, grandparent)`), treating
/// `<mc:AlternateContent>`, `<mc:Choice>`, `<mc:Fallback>`, AND `mc:ProcessContent`-unwrapped
/// extension wrappers as logically transparent per ECMA-376 Part 3 (H-R12-21).
fn effective_word_ancestors(
    element_stack: &[XmlElemEntry],
) -> (Option<&XmlElemEntry>, Option<&XmlElemEntry>) {
    let mut it = element_stack
        .iter()
        .rev()
        .filter(|(_, _, _, transparent)| !*transparent);
    (it.next(), it.next())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WordPartKind {
    Document,
    Header,
    Footer,
}

fn extract_word_xml_lines(
    xml: &str,
    part_kind: WordPartKind,
    sheet: &ResolvedStyleSheet,
    even_and_odd_headers: bool,
    interner: &mut NsInterner,
    budgets: &mut DocxBudgets,
) -> Result<WordXmlExtraction> {
    let mut header_ref_ids: Vec<String> = Vec::new();
    let mut footer_ref_ids: Vec<String> = Vec::new();
    // Nested story stack protects enclosing paragraph, run, visibility, hidden buffer, and table
    // state across `<w:txbxContent>` text boxes and any nested `<w:p>` containers.
    let mut story_stack: Vec<StoryFrame> = vec![StoryFrame::new(sheet, None, false)];
    let mut skip_stack: Vec<String> = Vec::new();
    let mut mc = McTracker::default();
    let expected_root = match part_kind {
        WordPartKind::Document => "document",
        WordPartKind::Header => "hdr",
        WordPartKind::Footer => "ftr",
    };
    let mut root_val = RootValidator::word(expected_root);
    // M-R10-7: Track active `<w:body>` strictly AFTER MCE & revision filtering so missing,
    // unselected, or duplicate bodies and out-of-body story content are deterministically rejected.
    let mut active_body_count = 0usize;
    let mut active_body_depth: Option<usize> = None;
    let mut in_active_body = part_kind != WordPartKind::Document;
    // Track section-inherited header/footer slots (`[Default=0, First=1, Even=2]`) per ECMA-376,
    // recording `(rel_id, emitted)` per slot so repeated sections never clone or rehash already-
    // emitted inherited relationship IDs (O(1) per inherited section).
    let mut active_sect_depth: Option<usize> = None;
    let mut sect_title_pg = false;
    let mut inherited_headers: [Option<(String, bool)>; 3] = [None, None, None];
    let mut inherited_footers: [Option<(String, bool)>; 3] = [None, None, None];
    let mut seen_header_rids: HashSet<String> = HashSet::new();
    let mut seen_footer_rids: HashSet<String> = HashSet::new();
    // Track (raw_name, ns_id, local_name, transparent) for exact balanced-tag and ancestry checks.
    let mut element_stack: Vec<XmlElemEntry> = Vec::new();
    let mut ns = NsTracker::default();

    let mut stream = XmlStream::new(xml);
    while let Some(token) = stream.next_token(budgets)? {
        if !token.starts_with('<') {
            if element_stack.is_empty() {
                root_val.check_text_at_root(token)?;
                continue;
            }
            if mc.is_skipping() || !skip_stack.is_empty() {
                continue;
            }
            let frame = story_stack.last_mut().expect("root story frame must exist");
            if frame.active_run().in_text && !frame.in_field_instruction() {
                let decoded = decode_xml_entities(token);
                budgets.charge_chars(&decoded)?;
                frame.push_text(&decoded, sheet);
            }
            continue;
        }

        let tag = parse_xml_tag(token, budgets)?;
        if tag.closing {
            let Some((open_name, _, _, _)) = element_stack.pop() else {
                return Err(LocalAtsError::ParseFailed("Unbalanced DOCX XML tag".into()));
            };
            if open_name != tag.name {
                return Err(LocalAtsError::ParseFailed("Unbalanced DOCX XML tag".into()));
            }
            let el_ns = ns.resolve_element(tag.prefix.as_deref())?;
            ns.pop();

            if mc.on_close(el_ns, &tag.local_name, element_stack.len()) {
                continue;
            }

            if !skip_stack.is_empty() {
                if skip_stack.last().map(String::as_str) == Some(tag.local_name.as_str())
                    && matches!(
                        tag.local_name.as_str(),
                        "del"
                            | "moveFrom"
                            | "sectPrChange"
                            | "rPrChange"
                            | "pPrChange"
                            | "tblPrChange"
                            | "tblPrExChange"
                            | "tblGridChange"
                            | "trPrChange"
                            | "tcPrChange"
                    )
                    && is_word_ns(el_ns)
                {
                    skip_stack.pop();
                }
                continue;
            }

            if !is_word_ns(el_ns) {
                continue;
            }

            if part_kind == WordPartKind::Document
                && tag.local_name == "body"
                && active_body_depth == Some(element_stack.len())
            {
                active_body_depth = None;
                in_active_body = false;
                continue;
            }

            // Close a nested story frame (`<w:txbxContent>` or nested `<w:p>`) and merge its
            // visible lines and staged hidden diagnostics into the enclosing frame in exact source
            // order without disturbing the enclosing run/visibility/hidden state.
            if story_stack.len() > 1
                && story_stack
                    .last()
                    .is_some_and(|f| f.open_depth == Some(element_stack.len()))
                && ((tag.local_name == "txbxContent"
                    && !story_stack.last().unwrap().opened_by_paragraph)
                    || (tag.local_name == "p" && story_stack.last().unwrap().opened_by_paragraph))
            {
                let mut child = story_stack.pop().unwrap();
                child.flush_paragraph_buffer(budgets)?;
                child.finish_all_hidden_runs();
                if !child.lines.is_empty() || !child.staged_hidden.is_empty() {
                    let parent = story_stack
                        .last_mut()
                        .expect("parent story frame must exist");
                    // R16 `doc16/boxInstr.docx` & R17 nested deleted ancestors: Suppress child
                    // text-box output (visible and hidden diagnostics) when the enclosing story is
                    // inside a field instruction or deleted table cell/row.
                    if !parent.in_field_instruction() && !parent.in_deleted_table_part() {
                        // M-R11-10: Flush the parent's visible paragraph buffer ONLY when the
                        // nested story contributes visible lines so a hidden-only text box never
                        // splits a surrounding visible word (`Ru` + hidden box + `st` -> `Rust`).
                        if !child.lines.is_empty() {
                            parent.flush_paragraph_buffer(budgets)?;
                        }
                        parent.append_lines_and_hidden(child.lines, child.staged_hidden);
                    }
                }
                continue;
            }

            let frame = story_stack.last_mut().expect("root story frame must exist");
            match tag.local_name.as_str() {
                "sectPr" if active_sect_depth == Some(element_stack.len()) => {
                    let slot_enabled = [true, sect_title_pg, even_and_odd_headers];
                    for (slot_idx, &eligible) in slot_enabled.iter().enumerate() {
                        if eligible {
                            if let Some((ref rid, ref mut emitted)) = inherited_headers[slot_idx] {
                                if !*emitted {
                                    *emitted = true;
                                    if seen_header_rids.insert(rid.clone()) {
                                        header_ref_ids.push(rid.clone());
                                    }
                                }
                            }
                            if let Some((ref rid, ref mut emitted)) = inherited_footers[slot_idx] {
                                if !*emitted {
                                    *emitted = true;
                                    if seen_footer_rids.insert(rid.clone()) {
                                        footer_ref_ids.push(rid.clone());
                                    }
                                }
                            }
                        }
                    }
                    active_sect_depth = None;
                    sect_title_pg = false;
                }
                "r" => {
                    if let Some(mut finished) = frame.run_stack.pop() {
                        finished.in_text = false;
                        if frame.cell_stack.is_empty() {
                            finished.finish_hidden(&mut frame.staged_hidden);
                        }
                    } else {
                        frame.fallback_run.in_text = false;
                        if frame.cell_stack.is_empty() {
                            frame.fallback_run.finish_hidden(&mut frame.staged_hidden);
                        }
                        frame.fallback_run = RunFrame::new(sheet.default_character_vis, false, 0);
                    }
                }
                "t" => frame.active_run_mut().in_text = false,
                "p" => {
                    frame.flush_paragraph_buffer(budgets)?;
                    frame.finish_all_hidden_runs();
                    frame.run_stack.clear();
                    frame.fallback_run = RunFrame::new(sheet.default_character_vis, false, 0);
                    frame.paragraph_is_bullet = false;
                    frame.paragraph_style_vis = sheet.default_paragraph_vis;
                    frame.in_paragraph = false;
                }
                "tc" => {
                    frame.flush_paragraph_buffer(budgets)?;
                    if let (Some(tbl_frame), Some(cell)) =
                        (frame.table_stack.last_mut(), frame.cell_stack.pop())
                    {
                        // H-R10-15: Discard deleted cells (`<w:tcPr><w:cellDel .../></w:tcPr>`)
                        // completely (both visible text and hidden diagnostics) without advancing
                        // the surviving column index.
                        if !cell.deleted {
                            tbl_frame.visible_col_index =
                                tbl_frame.visible_col_index.saturating_add(1);
                            tbl_frame.row_cells.push(cell);
                        }
                    }
                }
                "tr" => {
                    let mut flush_lines: Vec<String> = Vec::new();
                    let mut flush_hidden: Vec<String> = Vec::new();
                    if let Some(tbl_frame) = frame.table_stack.last_mut() {
                        let row_deleted = tbl_frame.current_row_deleted;
                        tbl_frame.current_row_deleted = false;
                        let eff_look = tbl_frame.row_look_override.take().unwrap_or(tbl_frame.look);
                        let eff_row_band_size = tbl_frame
                            .row_band_size_override
                            .take()
                            .unwrap_or_else(|| tbl_frame.effective_row_band_size());
                        let eff_col_band_size = tbl_frame
                            .col_band_size_override
                            .take()
                            .unwrap_or_else(|| tbl_frame.effective_col_band_size());
                        let current_cells = std::mem::take(&mut tbl_frame.row_cells);
                        if !row_deleted {
                            let this_row_idx = tbl_frame.visible_row_index;
                            // M-R10-5: Advance visible row index ONLY for surviving rows so a
                            // deleted first row does not consume `firstRow` conditional styling.
                            tbl_frame.visible_row_index =
                                tbl_frame.visible_row_index.saturating_add(1);
                            let needs_last_row_buffer = eff_look.last_row
                                && (tbl_frame.cond.needs_last_row_lookahead() || eff_look.hband);
                            if let Some((prev_idx, prev_look, prev_rbs, prev_cbs, prev_row)) =
                                tbl_frame.pending_last_row.take()
                            {
                                let (rl, rh) = TableFrame::render_row(
                                    prev_row,
                                    &tbl_frame.cond,
                                    &prev_look,
                                    prev_rbs,
                                    prev_cbs,
                                    prev_idx,
                                    false,
                                    budgets,
                                )?;
                                flush_lines.extend(rl);
                                flush_hidden.extend(rh);
                            }
                            if needs_last_row_buffer {
                                tbl_frame.pending_last_row = Some((
                                    this_row_idx,
                                    eff_look,
                                    eff_row_band_size,
                                    eff_col_band_size,
                                    current_cells,
                                ));
                            } else {
                                let (rl, rh) = TableFrame::render_row(
                                    current_cells,
                                    &tbl_frame.cond,
                                    &eff_look,
                                    eff_row_band_size,
                                    eff_col_band_size,
                                    this_row_idx,
                                    false,
                                    budgets,
                                )?;
                                flush_lines.extend(rl);
                                flush_hidden.extend(rh);
                            }
                        }
                    }
                    if !flush_lines.is_empty() || !flush_hidden.is_empty() {
                        frame.append_lines_and_hidden(flush_lines, flush_hidden);
                    }
                }
                "tbl" => {
                    if let Some(mut tbl_frame) = frame.table_stack.pop() {
                        if let Some((final_idx, final_look, final_rbs, final_cbs, final_row)) =
                            tbl_frame.pending_last_row.take()
                        {
                            let (rl, rh) = TableFrame::render_row(
                                final_row,
                                &tbl_frame.cond,
                                &final_look,
                                final_rbs,
                                final_cbs,
                                final_idx,
                                true,
                                budgets,
                            )?;
                            frame.append_lines_and_hidden(rl, rh);
                        }
                    }
                }
                _ => {}
            }
            continue;
        }

        // Opening or self-closing tag
        ns.push(&tag.attrs, interner, budgets)?;
        validate_expanded_attributes(&ns, &tag.attrs)?;
        let el_ns = ns.resolve_element(tag.prefix.as_deref())?;
        let depth_before_open = element_stack.len();
        if depth_before_open + 1 > MAX_XML_DEPTH {
            return Err(LocalAtsError::LimitExceeded(
                "DOCX XML exceeds its depth limit".into(),
            ));
        }

        // Enforce strict single-root WordprocessingML part structure (reject empty parts,
        // foreign roots like `<x/>`, and concatenated multi-root XML).
        if depth_before_open == 0 {
            root_val.on_root_open(el_ns, &tag.local_name)?;
        }

        // Check active `<w:sectPr>` / `<w:tblPr>` / `<w:trPr>` / `<w:tcPr>` ancestry BEFORE
        // pushing this tag onto `element_stack`, treating `<mc:AlternateContent>` / `<mc:Choice>`
        // / `<mc:Fallback>` and `mc:ProcessContent` wrappers as transparent (H-R12-21).
        let (eff_parent, eff_grandparent) = effective_word_ancestors(&element_stack);
        let is_direct_document_child = matches!(
            eff_parent,
            Some((_, pns, ploc, _)) if is_word_ns(*pns) && ploc == "document"
        );
        let in_active_sect_pr = matches!(
            (eff_parent, eff_grandparent),
            (Some((_, pns, ploc, _)), Some((_, gns, gloc, _)))
                if is_word_ns(*pns)
                    && ploc == "sectPr"
                    && is_word_ns(*gns)
                    && matches!(gloc.as_str(), "body" | "pPr")
        );
        let is_active_tbl_pr = matches!(
            (eff_parent, eff_grandparent),
            (Some((_, pns, ploc, _)), Some((_, gns, gloc, _)))
                if is_word_ns(*pns)
                    && ploc == "tblPr"
                    && is_word_ns(*gns)
                    && gloc == "tbl"
        );
        let in_active_tbl_pr_ex = matches!(
            (eff_parent, eff_grandparent),
            (Some((_, pns, ploc, _)), Some((_, gns, gloc, _)))
                if is_word_ns(*pns)
                    && ploc == "tblPrEx"
                    && is_word_ns(*gns)
                    && gloc == "tr"
        );
        let in_active_tr_pr = matches!(
            (eff_parent, eff_grandparent),
            (Some((_, pns, ploc, _)), Some((_, gns, gloc, _)))
                if is_word_ns(*pns)
                    && ploc == "trPr"
                    && is_word_ns(*gns)
                    && gloc == "tr"
        );
        let in_active_tc_pr = matches!(
            (eff_parent, eff_grandparent),
            (Some((_, pns, ploc, _)), Some((_, gns, gloc, _)))
                if is_word_ns(*pns)
                    && ploc == "tcPr"
                    && is_word_ns(*gns)
                    && gloc == "tc"
        );
        let is_active_sect_parent = eff_parent.is_some_and(|(_, pns, ploc, _)| {
            is_word_ns(*pns) && matches!(ploc.as_str(), "body" | "pPr")
        });

        let mc_action = mc.on_open(
            el_ns,
            &tag.local_name,
            tag.self_closing,
            &tag.attrs,
            &ns,
            depth_before_open,
            budgets,
        )?;
        let is_transparent = mc_action == McOpenAction::UnwrapProcessContent
            || (el_ns == NS_MC
                && matches!(
                    tag.local_name.as_str(),
                    "AlternateContent" | "Choice" | "Fallback"
                ));

        if !tag.self_closing {
            element_stack.push((
                tag.name.clone(),
                el_ns,
                tag.local_name.clone(),
                is_transparent,
            ));
        }

        if mc_action == McOpenAction::Skip {
            if tag.self_closing {
                ns.pop();
            }
            continue;
        }

        let is_skip_tag = matches!(
            tag.local_name.as_str(),
            "del"
                | "moveFrom"
                | "sectPrChange"
                | "rPrChange"
                | "pPrChange"
                | "tblPrChange"
                | "tblPrExChange"
                | "tblGridChange"
                | "trPrChange"
                | "tcPrChange"
        ) && is_word_ns(el_ns);

        if !skip_stack.is_empty() {
            if !tag.self_closing && is_skip_tag {
                skip_stack.push(tag.local_name);
            }
            if tag.self_closing {
                ns.pop();
            }
            continue;
        }

        // M-R10-7: Track active `<w:body>` strictly after MCE & revision filtering, rejecting
        // duplicate bodies and any story content outside the single active body.
        if part_kind == WordPartKind::Document && is_word_ns(el_ns) {
            if tag.local_name == "body" {
                if !is_direct_document_child {
                    return Err(LocalAtsError::ParseFailed(
                        "Invalid w:body placement in DOCX document.xml".into(),
                    ));
                }
                active_body_count += 1;
                if active_body_count > 1 {
                    return Err(LocalAtsError::ParseFailed(
                        "Duplicate w:body element in DOCX document.xml".into(),
                    ));
                }
                if !tag.self_closing {
                    active_body_depth = Some(depth_before_open);
                    in_active_body = true;
                }
                if tag.self_closing {
                    ns.pop();
                }
                continue;
            }
            if !in_active_body
                && matches!(
                    tag.local_name.as_str(),
                    "p" | "tbl"
                        | "tr"
                        | "tc"
                        | "r"
                        | "t"
                        | "txbxContent"
                        | "sectPr"
                        | "tab"
                        | "ptab"
                        | "noBreakHyphen"
                        | "br"
                        | "cr"
                        | "fldChar"
                        | "instrText"
                )
            {
                return Err(LocalAtsError::ParseFailed(
                    "DOCX story content outside active w:body".into(),
                ));
            }
        }

        // Per ECMA-376 (`CT_TrPr`), `<w:trPr><w:del .../></w:trPr>` marks the entire current table
        // row as deleted even when `<w:del/>` is self-closing. Historical `<w:trPrChange>` blocks
        // are already filtered out by `skip_stack` above.
        if is_word_ns(el_ns) && tag.local_name == "del" && in_active_tr_pr {
            if let Some(tbl) = story_stack
                .last_mut()
                .expect("root story frame must exist")
                .table_stack
                .last_mut()
            {
                tbl.current_row_deleted = true;
            }
        }

        // H-R10-15: Per ECMA-376 (`CT_TcPr`), `<w:tcPr><w:cellDel .../></w:tcPr>` marks the
        // current table cell as deleted. Historical `<w:tcPrChange>` is filtered by `skip_stack`.
        if is_word_ns(el_ns) && tag.local_name == "cellDel" && in_active_tc_pr {
            if let Some(cell) = story_stack
                .last_mut()
                .expect("root story frame must exist")
                .cell_stack
                .last_mut()
            {
                cell.deleted = true;
            }
        }

        if !tag.self_closing && is_skip_tag {
            skip_stack.push(tag.local_name);
            story_stack
                .last_mut()
                .expect("root story frame must exist")
                .active_run_mut()
                .in_text = false;
            continue;
        }

        if is_word_ns(el_ns) {
            if tag.local_name == "txbxContent" {
                let parent = story_stack.last_mut().expect("root story frame must exist");
                parent.finish_active_hidden_run();
                // M-R13-8: Always split the enclosing cell run sequence when a nested text box
                // opens (including self-closing `<w:txbxContent/>` or empty `<w:txbxContent></w:txbxContent>`)
                // so it preserves distinct `Before` / `After` hidden diagnostics matching standalone.
                if !parent.cell_stack.is_empty() {
                    let next_seq = parent.alloc_run_seq();
                    parent.active_run_mut().run_seq = next_seq;
                }
                if !tag.self_closing {
                    story_stack.push(StoryFrame::new(sheet, Some(depth_before_open), false));
                } else {
                    ns.pop();
                }
                continue;
            }
            if tag.local_name == "p"
                && !tag.self_closing
                && story_stack
                    .last()
                    .expect("root story frame must exist")
                    .in_paragraph
            {
                story_stack
                    .last_mut()
                    .expect("root story frame must exist")
                    .finish_active_hidden_run();
                story_stack.push(StoryFrame::new(sheet, Some(depth_before_open), true));
                continue;
            }

            let frame = story_stack.last_mut().expect("root story frame must exist");
            match tag.local_name.as_str() {
                "sectPr" if !tag.self_closing => {
                    if is_active_sect_parent {
                        active_sect_depth = Some(depth_before_open);
                        sect_title_pg = false;
                    }
                }
                "titlePg" if in_active_sect_pr => {
                    let val = get_word_attr(&ns, &tag.attrs, "val");
                    sect_title_pg = val.is_none_or(|v| !FALSE_VAL_RE.is_match(v));
                }
                "headerReference" if in_active_sect_pr => {
                    if let Some(rid) = get_office_rel_attr(&ns, &tag.attrs, "id") {
                        let slot_idx = match get_word_attr(&ns, &tag.attrs, "type") {
                            Some("first") => 1,
                            Some("even") => 2,
                            _ => 0,
                        };
                        inherited_headers[slot_idx] = Some((rid.to_string(), false));
                    }
                }
                "footerReference" if in_active_sect_pr => {
                    if let Some(rid) = get_office_rel_attr(&ns, &tag.attrs, "id") {
                        let slot_idx = match get_word_attr(&ns, &tag.attrs, "type") {
                            Some("first") => 1,
                            Some("even") => 2,
                            _ => 0,
                        };
                        inherited_footers[slot_idx] = Some((rid.to_string(), false));
                    }
                }
                "tblStyle" if is_active_tbl_pr => {
                    if let Some(style) = get_word_attr(&ns, &tag.attrs, "val") {
                        if let Some(tbl) = frame.table_stack.last_mut() {
                            tbl.style_vis = sheet.styles.get(style).copied().unwrap_or_default();
                            tbl.cond = sheet
                                .table_cond_styles
                                .get(style)
                                .copied()
                                .unwrap_or_default();
                        }
                    }
                }
                "tblStyleRowBandSize" if is_active_tbl_pr || in_active_tbl_pr_ex => {
                    if let Some(v) = get_word_attr(&ns, &tag.attrs, "val")
                        .and_then(|s| s.trim().parse::<usize>().ok())
                    {
                        if let Some(tbl) = frame.table_stack.last_mut() {
                            if in_active_tbl_pr_ex {
                                tbl.row_band_size_override = Some(v.max(1));
                            } else {
                                tbl.direct_row_band_size = Some(v.max(1));
                            }
                        }
                    }
                }
                "tblStyleColBandSize" if is_active_tbl_pr || in_active_tbl_pr_ex => {
                    if let Some(v) = get_word_attr(&ns, &tag.attrs, "val")
                        .and_then(|s| s.trim().parse::<usize>().ok())
                    {
                        if let Some(tbl) = frame.table_stack.last_mut() {
                            if in_active_tbl_pr_ex {
                                tbl.col_band_size_override = Some(v.max(1));
                            } else {
                                tbl.direct_col_band_size = Some(v.max(1));
                            }
                        }
                    }
                }
                "tblLook" if is_active_tbl_pr || in_active_tbl_pr_ex => {
                    if let Some(tbl) = frame.table_stack.last_mut() {
                        if in_active_tbl_pr_ex {
                            let base = tbl.row_look_override.unwrap_or(tbl.look);
                            tbl.row_look_override =
                                Some(apply_tbl_look_attrs(&ns, &tag.attrs, base));
                        } else {
                            tbl.look = apply_tbl_look_attrs(&ns, &tag.attrs, tbl.look);
                        }
                    }
                }
                "vanish" => {
                    let val = get_word_attr(&ns, &tag.attrs, "val");
                    frame.active_run_mut().direct_vis.hidden =
                        Some(val.is_none_or(|v| !FALSE_VAL_RE.is_match(v)));
                }
                "color" => {
                    frame.active_run_mut().direct_vis.white =
                        Some(color_is_near_white(get_word_attr(&ns, &tag.attrs, "val")));
                }
                "sz" => {
                    if let Some(val) = get_word_attr(&ns, &tag.attrs, "val")
                        .and_then(|v| v.trim().parse::<f64>().ok())
                    {
                        if val.is_finite() && val > 0.0 {
                            frame.active_run_mut().direct_vis.tiny_sz = Some(val <= 4.0);
                        }
                    }
                }
                "szCs" => {
                    if let Some(val) = get_word_attr(&ns, &tag.attrs, "val")
                        .and_then(|v| v.trim().parse::<f64>().ok())
                    {
                        if val.is_finite() && val > 0.0 {
                            frame.active_run_mut().direct_vis.tiny_sz_cs = Some(val <= 4.0);
                        }
                    }
                }
                "pStyle" => {
                    if let Some(style) = get_word_attr(&ns, &tag.attrs, "val") {
                        if LIST_STYLE_RE.is_match(style) {
                            frame.paragraph_is_bullet = true;
                        }
                        if let Some(&sv) = sheet.styles.get(style) {
                            frame.paragraph_style_vis = sv;
                        }
                    }
                }
                "rStyle" => {
                    if let Some(style) = get_word_attr(&ns, &tag.attrs, "val") {
                        if let Some(&sv) = sheet.styles.get(style) {
                            frame.active_run_mut().style_vis = sv;
                        }
                    }
                }
                "numPr" => frame.paragraph_is_bullet = true,
                "tab" | "ptab" => {
                    budgets.charge_char_count(1)?;
                    frame.push_text(" ", sheet);
                }
                "noBreakHyphen" => {
                    budgets.charge_char_count(1)?;
                    frame.push_text("-", sheet);
                }
                "br" | "cr" => {
                    budgets.charge_char_count(1)?;
                    frame.push_text("\n", sheet);
                }
                "fldChar" => {
                    // R16 `doc16/deletedBefore.docx` & R17 `doc17/sepNested`/`deletedBeforeNested`:
                    // Isolate field delimiters inside any deleted table cell or deleted row
                    // (including nested tables within a deleted ancestor) so deleted delimiters
                    // never swallow surviving text or prematurely exit field instructions.
                    if !frame.in_deleted_table_part() {
                        if let Some(kind) = get_word_attr(&ns, &tag.attrs, "fldCharType") {
                            match kind.trim() {
                                "begin" => {
                                    frame.field_stack.push(FieldState::InInstr);
                                    frame.field_instr_count += 1;
                                }
                                "separate" => {
                                    if let Some(top) = frame.field_stack.last_mut() {
                                        if *top == FieldState::InInstr {
                                            *top = FieldState::InResult;
                                            frame.field_instr_count =
                                                frame.field_instr_count.saturating_sub(1);
                                        }
                                    }
                                }
                                "end" => {
                                    if frame.field_stack.pop() == Some(FieldState::InInstr) {
                                        frame.field_instr_count =
                                            frame.field_instr_count.saturating_sub(1);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                "r" => {
                    if !frame.run_stack.is_empty() && !frame.cell_stack.is_empty() {
                        // R14 `emptyRubyCell.docx`: Always split the enclosing cell run's sequence
                        // when a nested `<w:r>` (even empty or self-closing) opens inside it so
                        // `Before` and `After` remain distinct hidden items matching standalone.
                        let next_parent_seq = frame.alloc_run_seq();
                        frame.run_stack.last_mut().unwrap().run_seq = next_parent_seq;
                        if !tag.self_closing {
                            let seq = frame.alloc_run_seq();
                            // M-R12-11, M-R13-9, R14 `rubyDefaultCell`, R15 `outerCell`/`explicitCell`:
                            // Record the enclosing run chain independently and initialize the
                            // nested run with `sheet.default_character_vis` just like standalone.
                            let outer = frame.run_stack.last().unwrap();
                            let mut chain = outer.outer_run_chain.clone();
                            chain.push((outer.style_vis, outer.direct_vis));
                            frame.run_stack.push(RunFrame::new_nested_in_cell(
                                sheet.default_character_vis,
                                chain,
                                seq,
                            ));
                        }
                    } else if !tag.self_closing {
                        let seq = frame.alloc_run_seq();
                        let outer_hidden = if !frame.run_stack.is_empty() {
                            frame.finish_active_hidden_run();
                            frame.effective_vis(sheet).is_suspicious()
                        } else {
                            false
                        };
                        frame.run_stack.push(RunFrame::new(
                            sheet.default_character_vis,
                            outer_hidden,
                            seq,
                        ));
                    } else if !frame.run_stack.is_empty() {
                        frame.finish_active_hidden_run();
                    }
                }
                "t" if !tag.self_closing => frame.active_run_mut().in_text = true,
                "tbl" if !tag.self_closing => frame.table_stack.push(TableFrame {
                    row_cells: Vec::new(),
                    pending_last_row: None,
                    style_vis: sheet.default_table_vis,
                    cond: sheet.default_table_cond,
                    direct_row_band_size: None,
                    direct_col_band_size: None,
                    look: TableLookFlags::default(),
                    row_look_override: None,
                    row_band_size_override: None,
                    col_band_size_override: None,
                    visible_row_index: 0,
                    visible_col_index: 0,
                    current_row_deleted: false,
                }),
                "tr" if !tag.self_closing => {
                    if let Some(row) = frame.table_stack.last_mut() {
                        row.row_cells.clear();
                        row.visible_col_index = 0;
                        row.current_row_deleted = false;
                        row.row_look_override = None;
                        row.row_band_size_override = None;
                        row.col_band_size_override = None;
                    }
                }
                "tc" if !tag.self_closing => {
                    if !frame.table_stack.is_empty() {
                        frame.cell_stack.push(CellFrame {
                            items: Vec::new(),
                            deleted: false,
                        });
                    }
                }
                "p" if !tag.self_closing => {
                    frame.current_paragraph.clear();
                    frame.current_cell_chunks.clear();
                    frame.paragraph_is_bullet = false;
                    frame.paragraph_style_vis = sheet.default_paragraph_vis;
                    frame.in_paragraph = true;
                    frame.run_stack.clear();
                    frame.fallback_run = RunFrame::new(sheet.default_character_vis, false, 0);
                }
                _ => {}
            }
        }

        if tag.self_closing {
            ns.pop();
        }
    }

    if !element_stack.is_empty() {
        return Err(LocalAtsError::ParseFailed("Unbalanced DOCX XML tag".into()));
    }
    root_val.finish()?;
    if part_kind == WordPartKind::Document && active_body_count != 1 {
        return Err(LocalAtsError::ParseFailed(
            "DOCX document.xml must contain exactly one active w:body element".into(),
        ));
    }
    let mut root = story_stack.pop().expect("root story frame must exist");
    root.flush_paragraph_buffer(budgets)?;
    root.finish_all_hidden_runs();
    let hidden_items = root.staged_hidden.len();

    Ok(WordXmlExtraction {
        lines: root.lines,
        hidden_texts: root.staged_hidden,
        hidden_items,
        header_ref_ids,
        footer_ref_ids,
    })
}

/// Extract visible text and hidden-text diagnostics from raw DOCX archive bytes.
pub fn extract_docx_resume(bytes: &[u8]) -> Result<DocxExtraction> {
    if bytes.len() > MAX_ARCHIVE_BYTES {
        return Err(LocalAtsError::LimitExceeded(
            "DOCX exceeds the 25 MiB input limit".into(),
        ));
    }
    let files = read_xml_parts(bytes)?;
    let body_xml = files.get("word/document.xml").ok_or_else(|| {
        LocalAtsError::ParseFailed("Invalid DOCX: missing word/document.xml".into())
    })?;

    // Single shared document-wide budget + namespace interner across all XML parts.
    let mut budgets = DocxBudgets::default();
    let mut interner = NsInterner::default();

    let style_sheet = match files.get("word/styles.xml") {
        Some(styles_xml) => parse_style_sheet(styles_xml, &mut interner, &mut budgets)?,
        None => ResolvedStyleSheet::default(),
    };

    let even_and_odd_headers = match files.get("word/settings.xml") {
        Some(settings_xml) => {
            parse_even_and_odd_headers(settings_xml, &mut interner, &mut budgets)?
        }
        None => false,
    };

    let rel_map = match files.get("word/_rels/document.xml.rels") {
        Some(rels_xml) => parse_header_footer_rels(rels_xml, &mut interner, &mut budgets)?,
        None => HashMap::new(),
    };

    let body = extract_word_xml_lines(
        body_xml,
        WordPartKind::Document,
        &style_sheet,
        even_and_odd_headers,
        &mut interner,
        &mut budgets,
    )?;

    let mut header_names = Vec::new();
    let mut seen_headers: HashSet<&str> = HashSet::new();
    for rid in &body.header_ref_ids {
        if let Some((RelKind::Header, part_name)) = rel_map.get(rid) {
            if seen_headers.insert(part_name.as_str()) {
                header_names.push(part_name.as_str());
            }
        }
    }

    let mut footer_names = Vec::new();
    let mut seen_footers: HashSet<&str> = HashSet::new();
    for rid in &body.footer_ref_ids {
        if let Some((RelKind::Footer, part_name)) = rel_map.get(rid) {
            if seen_footers.insert(part_name.as_str()) {
                footer_names.push(part_name.as_str());
            }
        }
    }

    let mut header_lines = Vec::new();
    let mut header_hidden = Vec::new();
    let mut hidden_items = 0usize;

    for name in header_names {
        if let Some(xml) = files.get(name) {
            let ex = extract_word_xml_lines(
                xml,
                WordPartKind::Header,
                &style_sheet,
                even_and_odd_headers,
                &mut interner,
                &mut budgets,
            )?;
            header_lines.extend(ex.lines);
            header_hidden.extend(ex.hidden_texts);
            hidden_items += ex.hidden_items;
        }
    }

    hidden_items += body.hidden_items;

    let mut footer_lines = Vec::new();
    let mut footer_hidden = Vec::new();
    for name in footer_names {
        if let Some(xml) = files.get(name) {
            let ex = extract_word_xml_lines(
                xml,
                WordPartKind::Footer,
                &style_sheet,
                even_and_odd_headers,
                &mut interner,
                &mut budgets,
            )?;
            footer_lines.extend(ex.lines);
            footer_hidden.extend(ex.hidden_texts);
            hidden_items += ex.hidden_items;
        }
    }

    let lines: Vec<String> = header_lines
        .into_iter()
        .chain(body.lines)
        .chain(footer_lines)
        .map(|l| {
            let replaced = l.replace('\u{2011}', "-");
            SPACES_RE.replace_all(&replaced, " ").trim().to_string()
        })
        .filter(|l| !l.is_empty())
        .collect();
    let text = lines.join("\n");
    let hidden_text = header_hidden
        .into_iter()
        .chain(body.hidden_texts)
        .chain(footer_hidden)
        .collect::<Vec<_>>()
        .join(" ");

    // Final hard invariant: total rendered visible + hidden characters never exceed MAX_EXTRACTED_CHARS.
    if text
        .chars()
        .count()
        .saturating_add(hidden_text.chars().count())
        > MAX_EXTRACTED_CHARS
    {
        return Err(LocalAtsError::LimitExceeded(
            "DOCX rendered output exceeds document-wide character limit".into(),
        ));
    }

    let char_count = text.chars().filter(|c| !c.is_whitespace()).count();
    let hidden_chars = hidden_text.chars().filter(|c| !c.is_whitespace()).count();
    let warnings = if hidden_items > 0 {
        vec![format!(
            "Suspicious hidden/tiny text excluded from DOCX ({hidden_items} item(s), {hidden_chars} chars; invisible run, white color, or tiny font); excluded from resume evidence and recorded in document diagnostics."
        )]
    } else {
        Vec::new()
    };

    Ok(DocxExtraction {
        source_format: "docx".to_string(),
        text,
        line_count: lines.len(),
        lines,
        extracted_chars: char_count,
        warnings,
        suspicious_hidden_items: hidden_items,
        suspicious_hidden_text_chars: hidden_chars,
        suspicious_hidden_text: hidden_text,
    })
}
