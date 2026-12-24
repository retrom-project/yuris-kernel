//! Engine-agnostic zero-latency `RTXTTHK1` external text hook dictionary.
//!
//! Binary layout:
//! - Header (16 bytes):
//!   - `magic`: `b"RTXTTHK1"` (8 bytes)
//!   - `version`: `u32` LE (`== 1`)
//!   - `flags`: `u32` LE (`bit 0 = font_priority`)
//! - 3 sections in order: `speakers`, `by_id`, `by_text`.
//!   Each section starts with `count: u32` LE (`<= 2_000_000`), followed by
//!   `count` pairs of `(key_len: u32 LE, key_utf8, val_len: u32 LE, val_utf8)`
//!   where each string is `<= 1_048_576` bytes. Total payload `<= 64 MiB` with
//!   zero trailing bytes.

use std::collections::{BTreeSet, HashMap, HashSet};

use yu_format::text::{DisplayConfig, TextCodec, TunnelTable};
use yu_format::Codec;

pub const TEXT_HOOK_MAGIC: &[u8; 8] = b"RTXTTHK1";
pub const TEXT_HOOK_VERSION: u32 = 1;
pub const TEXT_HOOK_FLAG_FONT_PRIORITY: u32 = 1 << 0;

const MAX_TEXT_HOOK_BYTES: usize = 64 * 1024 * 1024;
const MAX_SECTION_ENTRIES: usize = 2_000_000;
const MAX_STRING_BYTES: usize = 1_048_576;

/// Number of low-trail tunnel slots produced by `yu_format::text::idx_to_code_point`:
/// 60 CP932 lead bytes (`0x81..=0x9F`, `0xE0..=0xFC`) x 58 low-trail bytes
/// (`0x01..=0x3F \ {0x09, 0x0A, 0x0D, 0x20, 0x2C}`).
const LOW_TRAIL_TUNNEL_CAPACITY: usize = 60 * 58;

const SPEAKER_OPEN: char = '\u{3010}'; // 【
const SPEAKER_CLOSE: char = '\u{3011}'; // 】
const QUOTE_CORNER_OPEN: char = '\u{300C}'; // 「
const QUOTE_CORNER_CLOSE: char = '\u{300D}'; // 」
const QUOTE_WHITE_OPEN: char = '\u{300E}'; // 『
const QUOTE_WHITE_CLOSE: char = '\u{300F}'; // 』

/// Parsed `RTXTTHK1` dictionary for zero-latency runtime text translation.
#[derive(Clone, Debug, Default)]
pub struct TextHook {
    font_priority: bool,
    speakers: HashMap<String, String>,
    by_id: HashMap<String, String>,
    by_text: HashMap<String, String>,
    /// Set of non-empty translated output values used to guard against
    /// double-translating strings that pass through multiple hook points.
    translated_values: HashSet<String>,
}

impl TextHook {
    /// Strictly parses and validates an `RTXTTHK1` binary table.
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 28 || bytes.len() > MAX_TEXT_HOOK_BYTES {
            return Err(format!(
                "RTXTTHK1 payload size {} is out of bounds",
                bytes.len()
            ));
        }
        if &bytes[..8] != TEXT_HOOK_MAGIC {
            return Err("RTXTTHK1 has invalid magic".to_owned());
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().expect("4-byte version"));
        if version != TEXT_HOOK_VERSION {
            return Err(format!("RTXTTHK1 unsupported version {version}"));
        }
        let flags = u32::from_le_bytes(bytes[12..16].try_into().expect("4-byte flags"));
        let font_priority = (flags & TEXT_HOOK_FLAG_FONT_PRIORITY) != 0;

        let mut pos = 16usize;
        let speakers = read_section(bytes, &mut pos, "speakers")?;
        let by_id = read_section(bytes, &mut pos, "by_id")?;
        let by_text = read_section(bytes, &mut pos, "by_text")?;
        if pos != bytes.len() {
            return Err(format!(
                "RTXTTHK1 has {} trailing bytes",
                bytes.len() - pos
            ));
        }

        let mut translated_values =
            HashSet::with_capacity(speakers.len() + by_id.len() + by_text.len());
        for val in speakers
            .values()
            .chain(by_id.values())
            .chain(by_text.values())
        {
            if val.is_empty() {
                continue;
            }
            translated_values.insert(val.clone());
            if val.contains("\r\n") {
                translated_values.insert(val.replace("\r\n", "\n"));
            }
        }

        Ok(Self {
            font_priority,
            speakers,
            by_id,
            by_text,
            translated_values,
        })
    }

    /// Encodes a valid `RTXTTHK1` binary payload (used in tests and tooling).
    #[must_use]
    pub fn encode(
        font_priority: bool,
        speakers: &[(&str, &str)],
        by_id: &[(&str, &str)],
        by_text: &[(&str, &str)],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(TEXT_HOOK_MAGIC);
        out.extend_from_slice(&TEXT_HOOK_VERSION.to_le_bytes());
        let flags = if font_priority {
            TEXT_HOOK_FLAG_FONT_PRIORITY
        } else {
            0
        };
        out.extend_from_slice(&flags.to_le_bytes());
        for section in [speakers, by_id, by_text] {
            out.extend_from_slice(&(section.len() as u32).to_le_bytes());
            for &(key, val) in section {
                out.extend_from_slice(&(key.len() as u32).to_le_bytes());
                out.extend_from_slice(key.as_bytes());
                out.extend_from_slice(&(val.len() as u32).to_le_bytes());
                out.extend_from_slice(val.as_bytes());
            }
        }
        out
    }

    /// Whether the hook requests CJK host font priority (`flags & 1 != 0`).
    #[must_use]
    pub fn font_priority(&self) -> bool {
        self.font_priority
    }

    /// Whether any translation rule (`speakers`, `by_id`, or `by_text`) is present.
    #[must_use]
    pub fn has_text_rules(&self) -> bool {
        !self.speakers.is_empty() || !self.by_id.is_empty() || !self.by_text.is_empty()
    }

    /// Iterates over all translated target strings across `speakers`, `by_id`, and `by_text`.
    /// Used at boot to collect unique characters for `TunnelTable` extension.
    pub fn all_values(&self) -> impl Iterator<Item = &str> {
        self.speakers
            .values()
            .chain(self.by_id.values())
            .chain(self.by_text.values())
            .map(String::as_str)
    }

    /// Resolves a speaker name (`es.CHAR.NAME` display/bare args or `【speaker】` prefixes).
    #[must_use]
    pub fn resolve_speaker(&self, name: &str) -> Option<String> {
        if !self.has_text_rules() || name.is_empty() || self.is_already_translated(name) {
            return None;
        }
        if let Some(mapped) = self.speakers.get(name) {
            return (!mapped.is_empty() && mapped != name).then(|| mapped.clone());
        }
        if let Some(mapped) = self.by_text.get(name) {
            return (!mapped.is_empty() && mapped != name).then(|| mapped.clone());
        }
        let (leading, trimmed, trailing) = split_outer_whitespace(name);
        if trimmed.is_empty() {
            return None;
        }
        if trimmed != name && self.is_already_translated(trimmed) {
            return None;
        }
        if let Some(inner) = strip_exact_speaker_brackets(trimmed) {
            if !inner.is_empty() && !self.is_already_translated(inner) {
                if let Some(mapped) = self
                    .speakers
                    .get(inner)
                    .or_else(|| self.by_text.get(inner))
                {
                    if !mapped.is_empty() && mapped != inner {
                        return Some(format!(
                            "{leading}{SPEAKER_OPEN}{mapped}{SPEAKER_CLOSE}{trailing}"
                        ));
                    }
                }
            }
        }
        if trimmed != name {
            if let Some(mapped) = self
                .speakers
                .get(trimmed)
                .or_else(|| self.by_text.get(trimmed))
            {
                if !mapped.is_empty() && mapped != trimmed {
                    return Some(format!("{leading}{mapped}{trailing}"));
                }
            }
        }
        None
    }

    /// Resolves display/dialogue/choice/UI text in strict priority order:
    /// 1. Optional coordinate `id` (`word:s{sid}:pc{pc}`, etc.) in `by_id`
    /// 2. Exact `by_text`
    /// 3. `\r\n`-normalized `by_text`
    /// 4. Leading/trailing whitespace (including `\u{3000}`) preservation
    /// 5. Pure `【speaker】` or leading `【speaker】` + dialogue body (combining `speakers` + `by_text`)
    /// 6. Stripping/preserving balanced outer `「...」` / `『...』` fallback
    /// 7. Multi-line `\n` per-line fallback
    ///
    /// Includes a double-translation guard so already-translated strings are never mangled.
    #[must_use]
    pub fn resolve_text(&self, text: &str, id: Option<&str>) -> Option<String> {
        if !self.has_text_rules() || text.is_empty() {
            return None;
        }
        if let Some(id) = id {
            if let Some(mapped) = self.by_id.get(id) {
                if !mapped.is_empty() && mapped != text {
                    return Some(mapped.clone());
                }
                return None;
            }
        }
        if self.is_already_translated(text) {
            return None;
        }
        if let Some(mapped) = self.resolve_block(text, true) {
            return (mapped != text).then_some(mapped);
        }
        self.resolve_multiline(text)
    }

    fn is_already_translated(&self, text: &str) -> bool {
        if self.translated_values.contains(text) {
            return true;
        }
        if text.contains("\r\n") && self.translated_values.contains(&text.replace("\r\n", "\n")) {
            return true;
        }
        false
    }

    fn lookup_by_text_exact_or_crlf(&self, text: &str) -> Option<String> {
        if let Some(mapped) = self.by_text.get(text) {
            if !mapped.is_empty() && mapped != text {
                return Some(mapped.clone());
            }
            return None;
        }
        if text.contains("\r\n") {
            let normalized = text.replace("\r\n", "\n");
            if self.is_already_translated(&normalized) {
                return None;
            }
            if let Some(mapped) = self.by_text.get(&normalized) {
                if !mapped.is_empty() && mapped != text && mapped != &normalized {
                    return Some(mapped.clone());
                }
            }
        }
        None
    }

    fn resolve_block(&self, text: &str, allow_speaker_split: bool) -> Option<String> {
        if text.is_empty() || self.is_already_translated(text) {
            return None;
        }
        if let Some(mapped) = self.lookup_by_text_exact_or_crlf(text) {
            return Some(mapped);
        }

        let (leading, trimmed, trailing) = split_outer_whitespace(text);
        if trimmed.is_empty() {
            return None;
        }
        if trimmed != text {
            if self.is_already_translated(trimmed) {
                return None;
            }
            if let Some(mapped) = self.lookup_by_text_exact_or_crlf(trimmed) {
                return Some(format!("{leading}{mapped}{trailing}"));
            }
        }

        // Pure `【speaker】` wrapper.
        if let Some(inner) = strip_exact_speaker_brackets(trimmed) {
            if !inner.is_empty() && !self.is_already_translated(inner) {
                if let Some(mapped) = self
                    .speakers
                    .get(inner)
                    .or_else(|| self.by_text.get(inner))
                {
                    if !mapped.is_empty() && mapped != inner {
                        return Some(format!(
                            "{leading}{SPEAKER_OPEN}{mapped}{SPEAKER_CLOSE}{trailing}"
                        ));
                    }
                }
            }
        }

        // Leading `【speaker】` + dialogue body (combining `speakers` + `by_text`).
        if allow_speaker_split {
            if let Some((speaker_raw, body_raw)) = split_leading_speaker_prefix(trimmed) {
                let speaker_mapped = self.resolve_speaker(speaker_raw);
                let body_mapped = self
                    .resolve_block(body_raw, false)
                    .or_else(|| self.resolve_multiline(body_raw));
                if speaker_mapped.is_some() || body_mapped.is_some() {
                    let speaker = speaker_mapped.as_deref().unwrap_or(speaker_raw);
                    let body = body_mapped.as_deref().unwrap_or(body_raw);
                    let combined = format!("{SPEAKER_OPEN}{speaker}{SPEAKER_CLOSE}{body}");
                    if combined != trimmed {
                        return Some(format!("{leading}{combined}{trailing}"));
                    }
                }
            }
        }

        // Balanced outer `「...」` / `『...』` fallback.
        if let Some((open, inner, close)) = peel_balanced_outer_quotes(trimmed) {
            if !inner.is_empty() && !self.is_already_translated(inner) {
                let inner_mapped = self
                    .resolve_quote_inner(inner)
                    .or_else(|| self.resolve_multiline(inner));
                if let Some(mapped) = inner_mapped {
                    if mapped != inner {
                        let wrapped = if mapped.starts_with(open) && mapped.ends_with(close) {
                            mapped
                        } else {
                            format!("{open}{mapped}{close}")
                        };
                        if wrapped != trimmed {
                            return Some(format!("{leading}{wrapped}{trailing}"));
                        }
                    }
                }
            }
        }

        None
    }

    fn resolve_quote_inner(&self, inner: &str) -> Option<String> {
        if inner.is_empty() || self.is_already_translated(inner) {
            return None;
        }
        if let Some(mapped) = self.lookup_by_text_exact_or_crlf(inner) {
            return Some(mapped);
        }
        let (leading, trimmed, trailing) = split_outer_whitespace(inner);
        if trimmed.is_empty() || trimmed == inner || self.is_already_translated(trimmed) {
            return None;
        }
        self.lookup_by_text_exact_or_crlf(trimmed)
            .map(|mapped| format!("{leading}{mapped}{trailing}"))
    }

    fn resolve_multiline(&self, text: &str) -> Option<String> {
        if !text.contains('\n') {
            return None;
        }
        let non_empty_lines = text.split('\n').filter(|line| !line.trim().is_empty()).count();
        if non_empty_lines < 2 {
            return None;
        }
        let mut changed = false;
        let mut lines = Vec::new();
        for raw_line in text.split('\n') {
            let (line, has_cr) = match raw_line.strip_suffix('\r') {
                Some(stripped) => (stripped, true),
                None => (raw_line, false),
            };
            if let Some(mapped) = self.resolve_block(line, true) {
                if mapped != line {
                    changed = true;
                    if has_cr {
                        lines.push(format!("{mapped}\r"));
                    } else {
                        lines.push(mapped);
                    }
                    continue;
                }
            }
            lines.push(raw_line.to_owned());
        }
        if !changed {
            return None;
        }
        let joined = lines.join("\n");
        (joined != text).then_some(joined)
    }
}

/// Decodes raw game display bytes to UTF-8 using `display` (`codec` + optional `tunnel`).
#[must_use]
pub fn decode_display_text(bytes: &[u8], display: &DisplayConfig) -> String {
    let tc = match display.tunnel.as_ref() {
        Some(tunnel) => TextCodec::with_tunnel(display.codec(), tunnel),
        None => TextCodec::new(display.codec()),
    };
    let (chars, _) = tc.decode_lossy(bytes);
    chars.into_iter().collect()
}

/// Encodes UTF-8 translated text into `display` (`codec` + optional `tunnel`).
#[must_use]
pub fn encode_display_text(text: &str, display: &DisplayConfig) -> Vec<u8> {
    encode_text_with(text, display.codec(), display.tunnel.as_ref())
}

/// Encodes UTF-8 text into the specified `codec` + optional `tunnel`.
///
/// - `Codec::Utf8`: writes UTF-8 bytes directly.
/// - `Codec::Cp932`/`Gbk`/`Big5`/`Cp949`/`Cp1252`: prefers direct `codec.encode_char(ch)`,
///   falls back to `tunnel.encode_char(ch)` when present, and degrades safely to `?`
///   for any remaining unencodable scalar.
#[must_use]
pub fn encode_text_with(text: &str, codec: Codec, tunnel: Option<&TunnelTable>) -> Vec<u8> {
    if codec == Codec::Utf8 {
        return text.as_bytes().to_vec();
    }
    let mut out = Vec::with_capacity(text.len());
    for ch in text.chars() {
        if let Some(unit) = codec.encode_char(ch) {
            if unit < 0x100 {
                out.push(unit as u8);
            } else {
                out.push((unit & 0xFF) as u8);
                out.push((unit >> 8) as u8);
            }
            continue;
        }
        if let Some(pair) = tunnel.and_then(|table| table.encode_char(ch)) {
            out.extend_from_slice(&pair);
            continue;
        }
        out.push(b'?');
    }
    out
}

/// Extends `display.tunnel` with 2-byte tunnel pairs for characters in `hook.all_values()`
/// that cannot be directly encoded in `display.default`.
///
/// - `Codec::Utf8`: no tunnel needed (returns `Ok(0)`).
/// - `Codec::Cp1252`: single-byte codec; does not use 2-byte tunnel pairs (returns `Ok(0)`).
/// - `Codec::Cp932` (and double-byte codecs `Gbk`/`Big5`/`Cp949` when hook contains chars
///   outside the code page): allocates low-trail tunnel pairs via
///   `yu_format::text::idx_to_code_point(idx)` (`0x01..=0x3F \ {09,0A,0D,20,2C}`), which
///   never collide with standard double-byte pairs (`trail >= 0x40`), skipping only pairs
///   already present in any base `sjis_ext` tunnel table (zero archive scan required).
///   If all 3,480 low-trail slots are exhausted, overflows into unassigned double-byte
///   code points where `codec.next_char(&pair, 0).is_none()`.
pub fn extend_display_tunnel(display: &mut DisplayConfig, hook: &TextHook) -> Result<usize, String> {
    let codec = display.default;
    if matches!(codec, Codec::Utf8 | Codec::Cp1252) || !hook.has_text_rules() {
        return Ok(0);
    }

    let mut missing: BTreeSet<char> = BTreeSet::new();
    for value in hook.all_values() {
        for ch in value.chars() {
            if codec.encode_char(ch).is_some() {
                continue;
            }
            if display
                .tunnel
                .as_ref()
                .and_then(|table| table.encode_char(ch))
                .is_some()
            {
                continue;
            }
            missing.insert(ch);
        }
    }
    if missing.is_empty() {
        return Ok(0);
    }

    let mut used: BTreeSet<[u8; 2]> = BTreeSet::new();
    let mut all_pairs: Vec<([u8; 2], char)> = Vec::new();
    if let Some(base) = display.tunnel.as_ref() {
        for (pair, ch) in base.pairs() {
            used.insert(pair);
            all_pairs.push((pair, ch));
        }
    }

    let mut low_idx = 0usize;
    let mut overflow_pairs: Option<std::vec::IntoIter<[u8; 2]>> = None;
    let mut added = 0usize;

    for ch in missing {
        let mut chosen = None;
        while low_idx < LOW_TRAIL_TUNNEL_CAPACITY {
            let pair = yu_format::text::idx_to_code_point(low_idx);
            low_idx += 1;
            if used.insert(pair) {
                chosen = Some(pair);
                break;
            }
        }
        if chosen.is_none() {
            let iter = overflow_pairs.get_or_insert_with(|| {
                let mut pool = Vec::new();
                for lead in (0x81u8..=0x9Fu8).chain(0xE0u8..=0xFCu8) {
                    for trail in (0x40u8..=0x7Eu8).chain(0x80u8..=0xFCu8) {
                        let pair = [lead, trail];
                        if codec.next_char(&pair, 0).is_none() {
                            pool.push(pair);
                        }
                    }
                }
                pool.into_iter()
            });
            for pair in iter.by_ref() {
                if used.insert(pair) {
                    chosen = Some(pair);
                    break;
                }
            }
        }
        let Some(pair) = chosen else {
            return Err(format!(
                "RTXTTHK1 tunnel capacity exhausted at U+{:04X}",
                u32::from(ch)
            ));
        };
        all_pairs.push((pair, ch));
        added += 1;
    }

    let table = TunnelTable::from_pairs(all_pairs)
        .map_err(|diag| format!("RTXTTHK1 tunnel build failed: {diag}"))?;
    display.tunnel = Some(table);
    Ok(added)
}

fn split_outer_whitespace(text: &str) -> (&str, &str, &str) {
    let trimmed_start = text.trim_start_matches(|c: char| c.is_whitespace() || c == '\u{3000}');
    let lead_len = text.len() - trimmed_start.len();
    let trimmed = trimmed_start.trim_end_matches(|c: char| c.is_whitespace() || c == '\u{3000}');
    let trail_start = lead_len + trimmed.len();
    (&text[..lead_len], trimmed, &text[trail_start..])
}

fn strip_exact_speaker_brackets(text: &str) -> Option<&str> {
    let inner = text
        .strip_prefix(SPEAKER_OPEN)?
        .strip_suffix(SPEAKER_CLOSE)?;
    // Reject `【A】text【B】` where another closing bracket occurs before the end.
    (!inner.contains(SPEAKER_CLOSE)).then_some(inner)
}

fn split_leading_speaker_prefix(text: &str) -> Option<(&str, &str)> {
    let after_open = text.strip_prefix(SPEAKER_OPEN)?;
    let close_pos = after_open.find(SPEAKER_CLOSE)?;
    let speaker = &after_open[..close_pos];
    let body = &after_open[close_pos + SPEAKER_CLOSE.len_utf8()..];
    (!speaker.is_empty() && !body.is_empty()).then_some((speaker, body))
}

fn peel_balanced_outer_quotes(text: &str) -> Option<(char, &str, char)> {
    for (open, close) in [
        (QUOTE_CORNER_OPEN, QUOTE_CORNER_CLOSE),
        (QUOTE_WHITE_OPEN, QUOTE_WHITE_CLOSE),
    ] {
        let Some(rest) = text.strip_prefix(open) else {
            continue;
        };
        let Some(inner) = rest.strip_suffix(close) else {
            continue;
        };
        // Verify nesting so `「A」と「B」` is never mis-peeled as a single quote.
        let mut depth = 1usize;
        let mut balanced = true;
        for ch in inner.chars() {
            if ch == open {
                depth += 1;
            } else if ch == close {
                depth -= 1;
                if depth == 0 {
                    balanced = false;
                    break;
                }
            }
        }
        if balanced && depth == 1 {
            return Some((open, inner, close));
        }
    }
    None
}

fn read_section(
    bytes: &[u8],
    pos: &mut usize,
    label: &str,
) -> Result<HashMap<String, String>, String> {
    if *pos + 4 > bytes.len() {
        return Err(format!("RTXTTHK1 truncated reading {label} count"));
    }
    let count =
        u32::from_le_bytes(bytes[*pos..*pos + 4].try_into().expect("4-byte count")) as usize;
    *pos += 4;
    if count > MAX_SECTION_ENTRIES {
        return Err(format!(
            "RTXTTHK1 {label} entry count {count} exceeds limit"
        ));
    }
    let remaining_pairs = (bytes.len() - *pos) / 8;
    if count > remaining_pairs {
        return Err(format!("RTXTTHK1 truncated reading {label} entries"));
    }
    let mut map = HashMap::with_capacity(count);
    for index in 0..count {
        let key = read_utf8_string(bytes, pos, label, index)?;
        let value = read_utf8_string(bytes, pos, label, index)?;
        map.insert(key, value);
    }
    Ok(map)
}

fn read_utf8_string(
    bytes: &[u8],
    pos: &mut usize,
    label: &str,
    index: usize,
) -> Result<String, String> {
    if *pos + 4 > bytes.len() {
        return Err(format!(
            "RTXTTHK1 truncated reading {label}[{index}] length"
        ));
    }
    let len = u32::from_le_bytes(bytes[*pos..*pos + 4].try_into().expect("4-byte len")) as usize;
    *pos += 4;
    if len > MAX_STRING_BYTES {
        return Err(format!(
            "RTXTTHK1 {label}[{index}] exceeds string byte limit"
        ));
    }
    let end = pos
        .checked_add(len)
        .ok_or_else(|| format!("RTXTTHK1 offset overflow in {label}[{index}]"))?;
    if end > bytes.len() {
        return Err(format!(
            "RTXTTHK1 {label}[{index}] extends past payload end"
        ));
    }
    let text = std::str::from_utf8(&bytes[*pos..end])
        .map_err(|err| format!("RTXTTHK1 {label}[{index}] is invalid UTF-8: {err}"))?;
    *pos = end;
    Ok(text.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_rtxtthk1_and_rejects_malformed_payloads() {
        let payload = TextHook::encode(
            true,
            &[("優理", "优理")],
            &[("word:s0:pc1", "按坐标译文")],
            &[("おはよう", "早上好")],
        );
        let hook = TextHook::parse(&payload).expect("valid payload");
        assert!(hook.font_priority());
        assert!(hook.has_text_rules());
        assert_eq!(hook.all_values().count(), 3);

        // Empty table with font_priority=true is valid, has no text rules, keeps flag.
        let font_only = TextHook::encode(true, &[], &[], &[]);
        let parsed = TextHook::parse(&font_only).expect("valid empty font-priority table");
        assert!(parsed.font_priority());
        assert!(!parsed.has_text_rules());

        // Short / bad magic / wrong version / trailing bytes / forged count / invalid UTF-8.
        assert!(TextHook::parse(b"SHORT").is_err());
        let mut bad_magic = payload.clone();
        bad_magic[0] = b'X';
        assert!(TextHook::parse(&bad_magic).is_err());

        let mut bad_version = payload.clone();
        bad_version[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert!(TextHook::parse(&bad_version).is_err());

        let mut trailing = payload.clone();
        trailing.push(0);
        assert!(TextHook::parse(&trailing).is_err());

        let mut forged = TextHook::encode(false, &[], &[], &[]);
        forged[16..20].copy_from_slice(&2_000_000u32.to_le_bytes());
        assert!(TextHook::parse(&forged).is_err());

        let mut bad_utf8 = TextHook::encode(false, &[("a", "b")], &[], &[]);
        let last = bad_utf8.len() - 1;
        bad_utf8[last] = 0xFF;
        assert!(TextHook::parse(&bad_utf8).is_err());
    }

    #[test]
    fn resolution_order_handles_id_text_crlf_whitespace_speaker_quotes_and_multiline() {
        let payload = TextHook::encode(
            true,
            &[("優理", "优理"), ("鈴", "铃")],
            &[("word:s2:pc10", "按ID优先译文")],
            &[
                ("おはよう", "早上好"),
                ("「特別」", "「特别台词」"),
                ("一行目\n二行目", "第一行\n第二行"),
                ("【鈴】「専用」", "【铃】「专用整句」"),
                ("行A", "翻译A"),
                ("行B", "翻译B"),
            ],
        );
        let hook = TextHook::parse(&payload).expect("valid payload");

        // 1. Optional ID takes priority over by_text.
        assert_eq!(
            hook.resolve_text("おはよう", Some("word:s2:pc10"))
                .as_deref(),
            Some("按ID优先译文")
        );
        // 2. Exact by_text.
        assert_eq!(hook.resolve_text("おはよう", None).as_deref(), Some("早上好"));
        // 3. CRLF normalization.
        assert_eq!(
            hook.resolve_text("一行目\r\n二行目", None).as_deref(),
            Some("第一行\n第二行")
        );
        // 4. Leading/trailing ASCII & fullwidth ideographic space (\u{3000}) preservation.
        assert_eq!(
            hook.resolve_text("\u{3000} おはよう \u{3000}", None)
                .as_deref(),
            Some("\u{3000} 早上好 \u{3000}")
        );
        // 5. Pure 【speaker】 and leading 【speaker】 + body splitting.
        assert_eq!(hook.resolve_text("【優理】", None).as_deref(), Some("【优理】"));
        assert_eq!(
            hook.resolve_text("【鈴】「専用」", None).as_deref(),
            Some("【铃】「专用整句」")
        );
        assert_eq!(
            hook.resolve_text("【優理】「おはよう」", None).as_deref(),
            Some("【优理】「早上好」")
        );
        assert_eq!(
            hook.resolve_text("　【優理】「特別」　", None).as_deref(),
            Some("　【优理】「特别台词」　")
        );
        // Speaker translated even when body is untranslated.
        assert_eq!(
            hook.resolve_text("【優理】「未訳」", None).as_deref(),
            Some("【优理】「未訳」")
        );
        // 6. Balanced outer 「...」 / 『...』 fallback; adjacent quotes not mis-peeled.
        assert_eq!(
            hook.resolve_text("「おはよう」", None).as_deref(),
            Some("「早上好」")
        );
        assert_eq!(
            hook.resolve_text("『おはよう』", None).as_deref(),
            Some("『早上好』")
        );
        assert_eq!(hook.resolve_text("「おはよう」と「別」", None), None);
        // 7. Multi-line per-line fallback.
        assert_eq!(
            hook.resolve_text("行A\n行B", None).as_deref(),
            Some("翻译A\n翻译B")
        );
        assert_eq!(
            hook.resolve_text("【優理】\n「おはよう」", None).as_deref(),
            Some("【优理】\n「早上好」")
        );
        assert_eq!(
            hook.resolve_text("行A\r\n行B", None).as_deref(),
            Some("翻译A\r\n翻译B")
        );

        // Speaker resolution.
        assert_eq!(hook.resolve_speaker("優理").as_deref(), Some("优理"));
        assert_eq!(
            hook.resolve_speaker("\u{3000}【優理】 ").as_deref(),
            Some("\u{3000}【优理】 ")
        );
    }

    #[test]
    fn double_translation_guard_prevents_retranslation_and_chaining() {
        let payload = TextHook::encode(
            false,
            &[("優理", "优理"), ("优理", "错误重译")],
            &[],
            &[
                ("名前", "名字"),
                ("名字", "姓氏"),
                ("おはよう", "早上好"),
                ("早上好", "错误二次翻译"),
            ],
        );
        let hook = TextHook::parse(&payload).expect("valid payload");

        let once = hook.resolve_text("名前", None).expect("first pass");
        assert_eq!(once, "名字");
        // Already-translated string must NOT be translated a second time into "姓氏".
        assert_eq!(hook.resolve_text(&once, None), None);

        let combined = hook
            .resolve_text("【優理】「おはよう」", None)
            .expect("first pass combined");
        assert_eq!(combined, "【优理】「早上好」");
        // Re-running on synthesized 【speaker】「body」 must be a strict no-op.
        assert_eq!(hook.resolve_text(&combined, None), None);

        // Already-translated speaker + untranslated body still translates only the body.
        assert_eq!(
            hook.resolve_text("【优理】「おはよう」", None).as_deref(),
            Some("【优理】「早上好」")
        );
    }

    #[test]
    fn cp932_tunnel_roundtrips_simplified_chinese_and_preserves_base_sjis_ext() {
        let base_pair = yu_format::text::idx_to_code_point(0);
        let base_tunnel = TunnelTable::from_pairs([(base_pair, '龍')]).expect("base tunnel");
        let mut display = DisplayConfig {
            default: Codec::Cp932,
            tunnel: Some(base_tunnel),
        };
        let payload = TextHook::encode(
            true,
            &[("優理", "优理")],
            &[],
            &[(
                "こんにちは、世界！",
                "【优理】「你好，这是简体中文测试：我们一起去吧！龍」",
            )],
        );
        let hook = TextHook::parse(&payload).expect("valid payload");
        let added = extend_display_tunnel(&mut display, &hook).expect("extend tunnel");
        assert!(added > 0, "Simplified Chinese chars outside CP932 need tunnel pairs");

        // Base sjis_ext mapping must remain untouched.
        let tunnel = display.tunnel.as_ref().expect("tunnel present");
        assert_eq!(tunnel.char_for(base_pair), Some('龍'));
        // Newly allocated pairs use low-trail bytes (< 0x40), never colliding with CP932 (>= 0x40).
        for (pair, ch) in tunnel.pairs() {
            if ch != '龍' {
                assert!(
                    pair[1] < 0x40,
                    "new tunnel pair {pair:02X?} for {ch:?} should use low-trail slot"
                );
            }
        }

        let target = "【优理】「你好，这是简体中文测试：我们一起去吧！龍」";
        let encoded = encode_display_text(target, &display);
        let decoded = decode_display_text(&encoded, &display);
        assert_eq!(decoded, target);

        // Standard CP932 text still decodes identically under the extended tunnel.
        let jp_bytes = Codec::Cp932.encode("こんにちは、世界！", b"test").unwrap();
        assert_eq!(decode_display_text(&jp_bytes, &display), "こんにちは、世界！");
    }

    #[test]
    fn utf8_and_gbk_codecs_encode_translated_chinese_directly() {
        let payload = TextHook::encode(false, &[], &[], &[("おはよう", "早上好，我们走吧")]);
        let hook = TextHook::parse(&payload).expect("valid payload");

        let mut utf8_display = DisplayConfig {
            default: Codec::Utf8,
            tunnel: None,
        };
        assert_eq!(extend_display_tunnel(&mut utf8_display, &hook).unwrap(), 0);
        assert!(utf8_display.tunnel.is_none());
        let encoded_utf8 = encode_display_text("早上好，我们走吧", &utf8_display);
        assert_eq!(encoded_utf8, "早上好，我们走吧".as_bytes());
        assert_eq!(decode_display_text(&encoded_utf8, &utf8_display), "早上好，我们走吧");

        let mut gbk_display = DisplayConfig {
            default: Codec::Gbk,
            tunnel: None,
        };
        assert_eq!(extend_display_tunnel(&mut gbk_display, &hook).unwrap(), 0);
        let encoded_gbk = encode_display_text("早上好，我们走吧", &gbk_display);
        assert_eq!(decode_display_text(&encoded_gbk, &gbk_display), "早上好，我们走吧");
    }
}
