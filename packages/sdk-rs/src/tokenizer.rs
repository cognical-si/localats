//! ByteLevel BPE tokenizer with exact offset parity to the LocalATS TS/Python SDKs.
//!
//! Internal [`Token`] spans use Unicode scalar (`char`) indices; [`ByteLevelBpeTokenizer::encode_with_offsets`]
//! emits UTF-16 `charStart`/`charEnd` and UTF-8 `byteStart`/`byteEnd` wire offsets.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::LazyLock;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use unicode_normalization::UnicodeNormalization;

use crate::error::{LocalAtsError, Result};
use crate::normalize::{utf16_offsets, utf8_offsets};
use crate::text::{is_unicode_letter, is_unicode_lnm, is_unicode_mark, is_unicode_number};

static BYTE_MAP: LazyLock<[char; 256]> = LazyLock::new(|| {
    let mut map = ['\0'; 256];
    let mut is_visible = [false; 256];
    for b in (33usize..127).chain(161..173).chain(174..256) {
        is_visible[b] = true;
        map[b] = char::from(b as u8);
    }
    let mut extra = 0u32;
    for b in 0usize..256 {
        if !is_visible[b] {
            map[b] = char::from_u32(256 + extra).unwrap_or('\u{fffd}');
            extra += 1;
        }
    }
    map
});

const CONTRACTIONS: [&str; 7] = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];

fn is_bpe_whitespace(c: char) -> bool {
    matches!(
        c,
        '\x09'..='\x0d'
            | '\x20'
            | '\u{0085}'
            | '\u{00a0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202f}'
            | '\u{205f}'
            | '\u{3000}'
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PretokCategory {
    Space,
    Letter,
    Number,
    Other,
}

fn pretok_category(c: char) -> PretokCategory {
    if is_bpe_whitespace(c) {
        PretokCategory::Space
    } else if is_unicode_letter(c) {
        PretokCategory::Letter
    } else if is_unicode_number(c) {
        PretokCategory::Number
    } else {
        PretokCategory::Other
    }
}

fn is_added_word_char(c: char) -> bool {
    c == '_' || is_unicode_lnm(c)
}

fn pretokenize(chars: &[char]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let n = chars.len();
    while start < n {
        let contraction_len = CONTRACTIONS.iter().find_map(|part| {
            let plen = part.len(); // ASCII contractions
            if start + plen <= n
                && part
                    .chars()
                    .enumerate()
                    .all(|(i, pc)| chars[start + i] == pc)
            {
                Some(plen)
            } else {
                None
            }
        });
        let end = if let Some(clen) = contraction_len {
            start + clen
        } else {
            let mut end = start + 1;
            let mut cat = pretok_category(chars[start]);
            if chars[start] == ' '
                && end < n
                && pretok_category(chars[end]) != PretokCategory::Space
            {
                cat = pretok_category(chars[end]);
                end += 1;
            }
            while end < n && pretok_category(chars[end]) == cat {
                end += 1;
            }
            if cat == PretokCategory::Space && end < n && end > start + 1 {
                end -= 1;
            }
            end
        };
        out.push((start, end));
        start = end;
    }
    out
}

fn nfc_offsets(chars: &[char]) -> (Vec<char>, Option<Vec<(usize, usize)>>) {
    let text: String = chars.iter().collect();
    let normalized: String = text.nfc().collect();
    if normalized == text {
        return (chars.to_vec(), None);
    }
    let mut offsets: Vec<(usize, usize)> = Vec::with_capacity(chars.len());
    let mut start = 0usize;
    while start < chars.len() {
        let mut end = start + 1;
        while end < chars.len() {
            let right = chars[end];
            if !is_unicode_mark(right) {
                let left: String = chars[start..end].iter().collect();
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
        let original: String = chars[start..end].iter().collect();
        let value: String = original.nfc().collect();
        let vlen = value.chars().count();
        if value == original {
            for i in 0..vlen {
                offsets.push((start + i, start + i + 1));
            }
        } else {
            for _ in 0..vlen {
                offsets.push((start, end));
            }
        }
        start = end;
    }
    (normalized.chars().collect(), Some(offsets))
}

/// Token with internal Unicode scalar (`char`) half-open offsets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub id: u32,
    pub start: usize,
    pub end: usize,
    /// Optional synthetic text used by `trim_job` when inserting a synthetic newline token.
    pub synthetic_text: Option<String>,
}

impl Token {
    /// Construct a regular token anchored to `source[start..end]`.
    #[must_use]
    pub const fn new(id: u32, start: usize, end: usize) -> Self {
        Self {
            id,
            start,
            end,
            synthetic_text: None,
        }
    }
}

/// Wire-format encoded token with UTF-16 `charStart`/`charEnd` and UTF-8 `byteStart`/`byteEnd`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EncodedToken {
    pub id: u32,
    pub text: String,
    pub char_start: usize,
    pub char_end: usize,
    pub byte_start: usize,
    pub byte_end: usize,
}

#[derive(Debug, Clone)]
struct AddedTokenSpec {
    content: Vec<char>,
    id: u32,
    single_word: bool,
    lstrip: bool,
    rstrip: bool,
}

/// Hugging Face `tokenizer.json`-compatible ByteLevel BPE tokenizer.
#[derive(Debug, Clone)]
pub struct ByteLevelBpeTokenizer {
    byte_syms: [u32; 256],
    sym_to_vocab_id: Vec<u32>,
    merge_rules: HashMap<(u32, u32), (usize, u32)>,
    prefix: bool,
    use_regex: bool,
    nfc: bool,
    added_raw: Vec<AddedTokenSpec>,
    added_norm: Vec<AddedTokenSpec>,
    vocab_size: usize,
    fingerprint_sha256: String,
    pub cls_id: u32,
    pub sep_id: u32,
    pub unk_id: u32,
}

impl ByteLevelBpeTokenizer {
    /// Parse a ByteLevel BPE tokenizer from a JSON value (`tokenizer.json`).
    pub fn from_json_value(raw: &Value) -> Result<Self> {
        let model = raw.get("model").and_then(Value::as_object).ok_or_else(|| {
            LocalAtsError::InvalidTokenizer("Expected a ByteLevel BPE tokenizer".into())
        })?;
        let model_type = model.get("type").and_then(Value::as_str).unwrap_or("BPE");
        if model_type != "BPE" {
            return Err(LocalAtsError::InvalidTokenizer(
                "Expected a ByteLevel BPE tokenizer".into(),
            ));
        }
        for key in [
            "dropout",
            "continuing_subword_prefix",
            "end_of_word_suffix",
            "fuse_unk",
            "byte_fallback",
            "ignore_merges",
        ] {
            if let Some(val) = model.get(key) {
                let truthy = match val {
                    Value::Null => false,
                    Value::Bool(b) => *b,
                    Value::Number(n) => n.as_f64().is_some_and(|v| v != 0.0),
                    Value::String(s) => !s.is_empty(),
                    Value::Array(a) => !a.is_empty(),
                    Value::Object(o) => !o.is_empty(),
                };
                if truthy {
                    return Err(LocalAtsError::InvalidTokenizer(
                        "Unsupported ByteLevel BPE model options".into(),
                    ));
                }
            }
        }
        let nfc = match raw.get("normalizer") {
            None | Some(Value::Null) => false,
            Some(Value::Object(norm)) => {
                if norm.get("type").and_then(Value::as_str) != Some("NFC") {
                    return Err(LocalAtsError::InvalidTokenizer(
                        "Expected NFC or no ByteLevel normalizer".into(),
                    ));
                }
                true
            }
            Some(_) => {
                return Err(LocalAtsError::InvalidTokenizer(
                    "Expected NFC or no ByteLevel normalizer".into(),
                ));
            }
        };

        let vocab_obj = model
            .get("vocab")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                LocalAtsError::InvalidTokenizer("Invalid tokenizer vocabulary".into())
            })?;
        let mut vocab = HashMap::with_capacity(vocab_obj.len());
        for (k, v) in vocab_obj {
            if v.is_boolean() {
                return Err(LocalAtsError::InvalidTokenizer(
                    "Invalid tokenizer vocabulary".into(),
                ));
            }
            let Some(id_u64) = v.as_u64() else {
                return Err(LocalAtsError::InvalidTokenizer(
                    "Invalid tokenizer vocabulary".into(),
                ));
            };
            let id = u32::try_from(id_u64).map_err(|_| {
                LocalAtsError::InvalidTokenizer("Invalid tokenizer vocabulary".into())
            })?;
            vocab.insert(k.clone(), id);
        }

        let mut merges = HashMap::new();
        if let Some(merge_arr) = model.get("merges").and_then(Value::as_array) {
            for (index, entry) in merge_arr.iter().enumerate() {
                let pair = if let Some(s) = entry.as_str() {
                    s.split_once(' ')
                        .map(|(a, b)| (a.to_string(), b.to_string()))
                } else if let Some(arr) = entry.as_array() {
                    if arr.len() == 2 {
                        match (arr[0].as_str(), arr[1].as_str()) {
                            (Some(a), Some(b)) => Some((a.to_string(), b.to_string())),
                            _ => None,
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some((a, b)) = pair {
                    if !a.is_empty() && !b.is_empty() {
                        merges.entry((a, b)).or_insert(index);
                    }
                }
            }
        }

        let mut pre = raw.get("pre_tokenizer").and_then(Value::as_object);
        if pre.and_then(|o| o.get("type")).and_then(Value::as_str) == Some("Sequence") {
            let list = pre
                .and_then(|o| o.get("pretokenizers").or_else(|| o.get("pre_tokenizers")))
                .and_then(Value::as_array);
            pre = list.and_then(|arr| {
                arr.iter()
                    .filter_map(Value::as_object)
                    .find(|entry| entry.get("type").and_then(Value::as_str) == Some("ByteLevel"))
            });
        }
        let prefix = pre
            .and_then(|o| o.get("add_prefix_space"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let use_regex = pre
            .and_then(|o| o.get("use_regex"))
            .and_then(Value::as_bool)
            .unwrap_or(true);

        let mut lookup = vocab.clone();
        let mut raw_map: HashMap<String, AddedTokenSpec> = HashMap::new();
        let mut norm_map: HashMap<String, AddedTokenSpec> = HashMap::new();

        if let Some(added_arr) = raw.get("added_tokens").and_then(Value::as_array) {
            for entry in added_arr {
                let Some(obj) = entry.as_object() else {
                    continue;
                };
                let Some(content) = obj.get("content").and_then(Value::as_str) else {
                    continue;
                };
                if content.is_empty() {
                    continue;
                }
                let Some(id_val) = obj.get("id") else {
                    continue;
                };
                if id_val.is_boolean() {
                    continue;
                }
                let Some(id_u64) = id_val.as_u64() else {
                    continue;
                };
                let Ok(token_id) = u32::try_from(id_u64) else {
                    continue;
                };
                lookup.insert(content.to_string(), token_id);
                let normalized = obj
                    .get("normalized")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                let key = if normalized && nfc {
                    content.nfc().collect::<String>()
                } else {
                    content.to_string()
                };
                let spec = AddedTokenSpec {
                    content: key.chars().collect(),
                    id: token_id,
                    single_word: obj
                        .get("single_word")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    lstrip: obj.get("lstrip").and_then(Value::as_bool).unwrap_or(false),
                    rstrip: obj.get("rstrip").and_then(Value::as_bool).unwrap_or(false),
                };
                if normalized {
                    norm_map.insert(key, spec);
                } else {
                    raw_map.insert(key, spec);
                }
            }
        }

        let sort_added = |map: HashMap<String, AddedTokenSpec>| -> Vec<AddedTokenSpec> {
            let mut items: Vec<AddedTokenSpec> = map.into_values().collect();
            items.sort_by(|a, b| {
                b.content
                    .len()
                    .cmp(&a.content.len())
                    .then_with(|| a.content.cmp(&b.content))
            });
            items
        };

        let find_special = |keys: &[Option<&str>], default: u32| -> u32 {
            keys.iter()
                .flatten()
                .find_map(|k| lookup.get(*k).copied())
                .unwrap_or(default)
        };
        let unk_token = model.get("unk_token").and_then(Value::as_str);
        let cls_id = find_special(
            &[Some("[CLS]"), Some("<s>"), Some("<|startoftext|>")],
            50281,
        );
        let sep_id = find_special(&[Some("[SEP]"), Some("</s>"), Some("<|endoftext|>")], 50282);
        let unk_id = find_special(
            &[
                unk_token,
                Some("[UNK]"),
                Some("<unk>"),
                Some("<|endoftext|>"),
            ],
            0,
        );

        // Intern all single-byte symbols and merge strings into compact u32 symbol IDs
        // for O(N log N) BPE merging with zero per-step String allocations.
        let mut sym_intern: HashMap<String, u32> = HashMap::with_capacity(vocab.len() + 256);
        let mut sym_to_vocab_id: Vec<u32> = Vec::with_capacity(vocab.len() + 256);
        let intern = |sym: &str,
                      sym_intern: &mut HashMap<String, u32>,
                      sym_to_vocab_id: &mut Vec<u32>,
                      vocab: &HashMap<String, u32>,
                      unk_id: u32|
         -> u32 {
            if let Some(&sid) = sym_intern.get(sym) {
                return sid;
            }
            let sid = sym_to_vocab_id.len() as u32;
            sym_intern.insert(sym.to_string(), sid);
            sym_to_vocab_id.push(vocab.get(sym).copied().unwrap_or(unk_id));
            sid
        };

        let byte_map = &*BYTE_MAP;
        let mut byte_syms = [0u32; 256];
        for (b, slot) in byte_syms.iter_mut().enumerate() {
            let s = byte_map[b].to_string();
            *slot = intern(&s, &mut sym_intern, &mut sym_to_vocab_id, &vocab, unk_id);
        }

        let mut merge_rules: HashMap<(u32, u32), (usize, u32)> =
            HashMap::with_capacity(merges.len());
        let mut ordered_merges: Vec<((String, String), usize)> = merges.into_iter().collect();
        ordered_merges.sort_by_key(|&(_, rank)| rank);
        for ((left, right), rank) in ordered_merges {
            let l_id = intern(&left, &mut sym_intern, &mut sym_to_vocab_id, &vocab, unk_id);
            let r_id = intern(
                &right,
                &mut sym_intern,
                &mut sym_to_vocab_id,
                &vocab,
                unk_id,
            );
            let mut combined = String::with_capacity(left.len() + right.len());
            combined.push_str(&left);
            combined.push_str(&right);
            let m_id = intern(
                &combined,
                &mut sym_intern,
                &mut sym_to_vocab_id,
                &vocab,
                unk_id,
            );
            merge_rules.entry((l_id, r_id)).or_insert((rank, m_id));
        }

        let vocab_size = lookup
            .values()
            .copied()
            .max()
            .map_or(0, |m| (m as usize).saturating_add(1));

        let added_raw_sorted = sort_added(raw_map);
        let added_norm_sorted = sort_added(norm_map);

        // Compute a canonical SHA-256 fingerprint over the parsed tokenizer state
        // (vocab, merge order, special token IDs, pretokenizer/normalizer flags, added tokens).
        let mut fp = String::new();
        fp.push_str(&format!(
            "cls:{cls_id}|sep:{sep_id}|unk:{unk_id}|pre:{prefix}|re:{use_regex}|nfc:{nfc}\n"
        ));
        let mut vocab_sorted: Vec<(&String, &u32)> = vocab.iter().collect();
        vocab_sorted.sort_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(b.1)));
        for (tok, id) in vocab_sorted {
            fp.push_str(&format!("v:{}:{tok}={id}\n", tok.len()));
        }
        let mut merges_sorted: Vec<_> = merge_rules.iter().collect();
        merges_sorted.sort_by_key(|&(_, &(rank, _))| rank);
        for (&(l, r), &(rank, m)) in merges_sorted {
            fp.push_str(&format!("m:{rank}:{l},{r}->{m}\n"));
        }
        for (tag, list) in [("ar", &added_raw_sorted), ("an", &added_norm_sorted)] {
            for spec in list {
                let s: String = spec.content.iter().collect();
                fp.push_str(&format!(
                    "{tag}:{}:{s}={}:{}:{}:{}\n",
                    s.len(),
                    spec.id,
                    spec.single_word,
                    spec.lstrip,
                    spec.rstrip
                ));
            }
        }
        let fingerprint_sha256 = crate::pack::sha256_hex(fp.as_bytes());

        Ok(Self {
            byte_syms,
            sym_to_vocab_id,
            merge_rules,
            prefix,
            use_regex,
            nfc,
            added_raw: added_raw_sorted,
            added_norm: added_norm_sorted,
            vocab_size,
            fingerprint_sha256,
            cls_id,
            sep_id,
            unk_id,
        })
    }

    /// Canonical SHA-256 fingerprint of this parsed tokenizer configuration.
    #[must_use]
    pub fn fingerprint_sha256(&self) -> &str {
        &self.fingerprint_sha256
    }

    /// SHA-256 fingerprint bound to both the immutable vocab/merges digest and the current
    /// special token IDs (`cls_id`, `sep_id`, `unk_id`), preventing stale prepared-job bindings
    /// if a Rust caller mutates those public fields after construction.
    #[must_use]
    pub fn live_fingerprint_sha256(&self) -> String {
        let mut payload = String::with_capacity(self.fingerprint_sha256.len() + 48);
        payload.push_str(&self.fingerprint_sha256);
        payload.push_str(&format!(
            "\ncls={}\nsep={}\nunk={}\n",
            self.cls_id, self.sep_id, self.unk_id
        ));
        crate::pack::sha256_hex(payload.as_bytes())
    }

    /// Vocabulary size (`max_id + 1`, or `0` if empty).
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Whether the ByteLevel pre-tokenizer enables `add_prefix_space`.
    #[must_use]
    pub const fn add_prefix_space(&self) -> bool {
        self.prefix
    }

    /// Parse a ByteLevel BPE tokenizer from JSON bytes.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let value: Value = serde_json::from_slice(bytes)?;
        Self::from_json_value(&value)
    }

    /// Parse a ByteLevel BPE tokenizer from a JSON string.
    pub fn from_json_str(raw: &str) -> Result<Self> {
        let value: Value = serde_json::from_str(raw)?;
        Self::from_json_value(&value)
    }

    fn split_added(&self, chars: &[char], normalized: bool) -> Vec<(usize, usize, Option<u32>)> {
        let specs = if normalized {
            &self.added_norm
        } else {
            &self.added_raw
        };
        if specs.is_empty() {
            return vec![(0, chars.len(), None)];
        }
        let mut out = Vec::new();
        let mut cursor = 0usize;
        let mut search = 0usize;
        let n = chars.len();
        while search < n {
            let mut matched = None;
            for spec in specs {
                let len = spec.content.len();
                if search + len > n {
                    continue;
                }
                if chars[search..search + len] != spec.content[..] {
                    continue;
                }
                let mut start = search;
                let mut end = search + len;
                if spec.single_word {
                    let left_word = start > 0 && is_added_word_char(chars[start - 1]);
                    let right_word = end < n && is_added_word_char(chars[end]);
                    if left_word || right_word {
                        continue;
                    }
                }
                if spec.lstrip {
                    while start > cursor && is_bpe_whitespace(chars[start - 1]) {
                        start -= 1;
                    }
                }
                if spec.rstrip {
                    while end < n && is_bpe_whitespace(chars[end]) {
                        end += 1;
                    }
                }
                matched = Some((start, end, spec.id));
                break;
            }
            if let Some((start, end, id)) = matched {
                out.push((cursor, start, None));
                out.push((start, end, Some(id)));
                cursor = end;
                search = end;
            } else {
                search += 1;
            }
        }
        out.push((cursor, n, None));
        out
    }

    fn pieces(&self, chars: &[char]) -> Vec<(u32, usize, usize)> {
        struct Node {
            sym: u32,
            start: usize,
            end: usize,
            prev: Option<usize>,
            next: Option<usize>,
            alive: bool,
        }

        let mut nodes: Vec<Node> = Vec::with_capacity(chars.len());
        let mut utf8_buf = [0u8; 4];
        for (i, &ch) in chars.iter().enumerate() {
            let encoded = ch.encode_utf8(&mut utf8_buf);
            for &b in encoded.as_bytes() {
                let idx = nodes.len();
                nodes.push(Node {
                    sym: self.byte_syms[b as usize],
                    start: i,
                    end: i + 1,
                    prev: idx.checked_sub(1),
                    next: None,
                    alive: true,
                });
                if idx > 0 {
                    nodes[idx - 1].next = Some(idx);
                }
            }
        }

        if nodes.len() > 1 && !self.merge_rules.is_empty() {
            #[derive(Eq, PartialEq, Ord, PartialOrd)]
            struct MergeCandidate {
                rank: usize,
                left: usize,
                right: usize,
                expected_l: u32,
                expected_r: u32,
            }

            // Min-heap ordered by (rank, left_position) to match exact left-to-right
            // greedy merge priority in O(N log N) time.
            let mut heap: BinaryHeap<Reverse<MergeCandidate>> =
                BinaryHeap::with_capacity(nodes.len());
            for idx in 0..nodes.len() - 1 {
                let l_sym = nodes[idx].sym;
                let r_sym = nodes[idx + 1].sym;
                if let Some(&(rank, _)) = self.merge_rules.get(&(l_sym, r_sym)) {
                    heap.push(Reverse(MergeCandidate {
                        rank,
                        left: idx,
                        right: idx + 1,
                        expected_l: l_sym,
                        expected_r: r_sym,
                    }));
                }
            }

            while let Some(Reverse(MergeCandidate {
                left,
                right,
                expected_l,
                expected_r,
                ..
            })) = heap.pop()
            {
                if !nodes[left].alive
                    || !nodes[right].alive
                    || nodes[left].next != Some(right)
                    || nodes[left].sym != expected_l
                    || nodes[right].sym != expected_r
                {
                    continue;
                }
                let Some(&(_, merged_sym)) = self.merge_rules.get(&(expected_l, expected_r)) else {
                    continue;
                };
                let new_next = nodes[right].next;
                nodes[left].sym = merged_sym;
                nodes[left].end = nodes[right].end;
                nodes[left].next = new_next;
                nodes[right].alive = false;
                if let Some(nn) = new_next {
                    nodes[nn].prev = Some(left);
                    if let Some(&(rank, _)) = self.merge_rules.get(&(merged_sym, nodes[nn].sym)) {
                        heap.push(Reverse(MergeCandidate {
                            rank,
                            left,
                            right: nn,
                            expected_l: merged_sym,
                            expected_r: nodes[nn].sym,
                        }));
                    }
                }
                if let Some(pp) = nodes[left].prev {
                    if nodes[pp].alive {
                        if let Some(&(rank, _)) = self.merge_rules.get(&(nodes[pp].sym, merged_sym))
                        {
                            heap.push(Reverse(MergeCandidate {
                                rank,
                                left: pp,
                                right: left,
                                expected_l: nodes[pp].sym,
                                expected_r: merged_sym,
                            }));
                        }
                    }
                }
            }
        }

        let mut out = Vec::with_capacity(nodes.len());
        let mut cur = if nodes.is_empty() { None } else { Some(0) };
        while let Some(idx) = cur {
            let node = &nodes[idx];
            if node.alive {
                let vocab_id = self
                    .sym_to_vocab_id
                    .get(node.sym as usize)
                    .copied()
                    .unwrap_or(self.unk_id);
                out.push((vocab_id, node.start, node.end));
            }
            cur = node.next;
        }
        out
    }

    /// Tokenize `source` returning tokens with Unicode scalar (`char`) offsets.
    #[must_use]
    pub fn tokenize(&self, source: &str) -> Vec<Token> {
        let chars: Vec<char> = source.chars().collect();
        let mut tokens = Vec::new();
        for (first, last, raw_token) in self.split_added(&chars, false) {
            if let Some(id) = raw_token {
                tokens.push(Token::new(id, first, last));
                continue;
            }
            if first == last {
                continue;
            }
            let fragment = &chars[first..last];
            let (value, offsets) = if self.nfc {
                nfc_offsets(fragment)
            } else {
                (fragment.to_vec(), None)
            };

            let emit = |tokens: &mut Vec<Token>, token_id: u32, a: usize, b: usize| {
                let start = offsets.as_ref().map_or(a, |o| o[a].0);
                let end = if a == b {
                    start
                } else {
                    offsets.as_ref().map_or(b, |o| o[b - 1].1)
                };
                tokens.push(Token::new(token_id, first + start, first + end));
            };

            for (a, b, added) in self.split_added(&value, true) {
                if let Some(id) = added {
                    emit(&mut tokens, id, a, b);
                } else if b > a {
                    let slice = &value[a..b];
                    let add_space = self.prefix && slice.first() != Some(&' ');
                    let prefix_len = usize::from(add_space);
                    let mut part = Vec::with_capacity(slice.len() + prefix_len);
                    if add_space {
                        part.push(' ');
                    }
                    part.extend_from_slice(slice);
                    let ranges = if self.use_regex {
                        pretokenize(&part)
                    } else {
                        vec![(0, part.len())]
                    };
                    for (start, end) in ranges {
                        for (token_id, left, right) in self.pieces(&part[start..end]) {
                            let s = a + (start + left).saturating_sub(prefix_len);
                            let e = a + (start + right).saturating_sub(prefix_len);
                            emit(&mut tokens, token_id, s, e);
                        }
                    }
                }
            }
        }
        tokens
    }

    /// Encode `source` into token IDs only.
    #[must_use]
    pub fn encode(&self, source: &str) -> Vec<u32> {
        self.tokenize(source).into_iter().map(|t| t.id).collect()
    }

    /// Encode `source` with wire-format UTF-16 `charStart`/`charEnd` and UTF-8 `byteStart`/`byteEnd`.
    #[must_use]
    pub fn encode_with_offsets(&self, source: &str) -> Vec<EncodedToken> {
        let chars_u16 = utf16_offsets(source);
        let bytes_u8 = utf8_offsets(source);
        self.tokenize(source)
            .into_iter()
            .map(|t| {
                let b_start = bytes_u8[t.start];
                let b_end = bytes_u8[t.end];
                EncodedToken {
                    id: t.id,
                    text: source[b_start..b_end].to_string(),
                    char_start: chars_u16[t.start],
                    char_end: chars_u16[t.end],
                    byte_start: b_start,
                    byte_end: b_end,
                }
            })
            .collect()
    }
}
