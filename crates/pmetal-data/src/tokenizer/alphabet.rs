//! Recover raw token bytes for log probabilities and source offsets.
//!
//! Uses `tokenizers-legacy` (isolated to `pmetal-data`) because `tokenizers 1.0.1`
//! omits byte-offset mappings for non-ByteLevel normalizers and decoders.
use super::TokenizerEngine;
use tokenizers_legacy::DecoderWrapper;

/// How a tokenizer represents individual bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ByteAlphabet {
    /// GPT-2 printable byte alphabet.
    ByteLevel,
    /// SentencePiece whitespace and hexadecimal fallback.
    ByteFallback {
        /// Character representing an ASCII space.
        space: char,
    },
}

fn is_self_mapped(c: char) -> bool {
    matches!(c, '!'..='~' | '\u{00A1}'..='\u{00AC}' | '\u{00AE}'..='\u{00FF}')
}

/// GPT-2's table from a stand-in character to the byte it stands for.
pub fn byte_level_chars() -> &'static std::collections::HashMap<char, u8> {
    static CHARS: std::sync::OnceLock<std::collections::HashMap<char, u8>> =
        std::sync::OnceLock::new();
    CHARS.get_or_init(|| {
        let mut map = std::collections::HashMap::new();
        let mut next = 0x100u32;
        for byte in 0..=255u8 {
            let c = byte as char;
            if is_self_mapped(c) {
                map.insert(c, byte);
            } else {
                map.insert(char::from_u32(next).expect("a scalar value"), byte);
                next += 1;
            }
        }
        map
    })
}

fn alphabet_of(decoder: Option<&DecoderWrapper>) -> Option<ByteAlphabet> {
    fn scan(decoder: &DecoderWrapper, found: &mut Option<ByteAlphabet>, space: &mut char) {
        match decoder {
            DecoderWrapper::ByteLevel(_) => *found = Some(ByteAlphabet::ByteLevel),
            DecoderWrapper::ByteFallback(_) => {
                *found = Some(ByteAlphabet::ByteFallback { space: '\u{2581}' });
            }
            DecoderWrapper::Replace(replace) if replace.content == " " => {
                // The pattern has no accessor; its serialization names it.
                if let Ok(value) = serde_json::to_value(replace) {
                    if let Some(pattern) = value["pattern"]["String"].as_str() {
                        let mut chars = pattern.chars();
                        if let (Some(c), None) = (chars.next(), chars.next()) {
                            *space = c;
                        }
                    }
                }
            }
            DecoderWrapper::Sequence(sequence) => {
                for inner in sequence.get_decoders() {
                    scan(inner, found, space);
                }
            }
            _ => {}
        }
    }
    let mut found = None;
    let mut space = '\u{2581}';
    scan(decoder?, &mut found, &mut space);
    match found {
        Some(ByteAlphabet::ByteFallback { .. }) => Some(ByteAlphabet::ByteFallback { space }),
        other => other,
    }
}

impl TokenizerEngine {
    /// Whether decoding concatenates token bytes directly, so a streaming
    /// caller can forget previous tokens at a complete UTF-8 boundary.
    /// A byte alphabet inside a composite decoder is insufficient: other
    /// stages can depend on position or surrounding text.
    pub fn decodes_raw_bytes(&self) -> bool {
        if let Some(t) = self.legacy() {
            return matches!(t.get_decoder(), Some(DecoderWrapper::ByteLevel(_)));
        }
        self.canonical().is_some_and(|t| {
            matches!(t.get_model(), tokenizers::pipeline::Model::BPE(model) if model.is_byte_level())
        })
    }

    /// Identify the byte encoding without inferring it from a model name.
    pub fn byte_alphabet(&self) -> Option<ByteAlphabet> {
        if let Some(t) = self.legacy() {
            return alphabet_of(t.get_decoder());
        }
        let t = self.canonical()?;
        if matches!(t.get_model(),tokenizers::pipeline::Model::BPE(model) if model.is_byte_level())
        {
            return Some(ByteAlphabet::ByteLevel);
        }
        use tokenizers::{decoders::Decoder, normalizers::ReplacePattern};
        fn scan(d: &Decoder, found: &mut Option<ByteAlphabet>, space: &mut char) {
            match d {
                Decoder::ByteLevel(_) => *found = Some(ByteAlphabet::ByteLevel),
                Decoder::ByteFallback(_) => {
                    *found = Some(ByteAlphabet::ByteFallback { space: *space })
                }
                Decoder::Sequence(seq) => {
                    for member in seq {
                        scan(member, found, space)
                    }
                }
                Decoder::Replace(r) if r.content() == " " => {
                    if let ReplacePattern::String(pattern) = r.pattern()
                        && let Ok(c) = pattern.parse::<char>()
                    {
                        *space = c
                    }
                }
                _ => {}
            }
        }
        let mut found = None;
        let mut space = '▁';
        scan(t.get_decoder()?, &mut found, &mut space);
        match found {
            Some(ByteAlphabet::ByteFallback { .. }) => Some(ByteAlphabet::ByteFallback { space }),
            other => other,
        }
    }
}

/// Alignment mapping from NFC-normalized byte positions back to original UTF-8
/// byte positions in `text`.
struct NfcOffsetMap {
    /// NFC-normalized text.
    normalized: String,
    /// For each normalized byte index `0..=normalized.len()`, the corresponding
    /// original byte offset (start-of-segment for `start`, end-of-segment for `end`).
    orig_start: Vec<usize>,
    orig_end: Vec<usize>,
}

impl NfcOffsetMap {
    fn build(text: &str, normalizer: &tokenizers::normalizers::NFC) -> Option<Self> {
        use tokenizers::pipeline::Normalize;
        let normalized_full = normalizer.normalize(text).ok()?;
        if normalized_full.as_ref() == text {
            return None;
        }
        let bytes = text.as_bytes();
        let mut normalized = String::with_capacity(normalized_full.len());
        let mut orig_start = Vec::with_capacity(normalized_full.len() + 1);
        let mut orig_end = Vec::with_capacity(normalized_full.len() + 1);

        // Partition `text` into independent ASCII singletons and maximal
        // non-ASCII/combining spans (each preceded by one char starter if any).
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i].is_ascii() && bytes.get(i + 1).is_none_or(u8::is_ascii) {
                normalized.push(bytes[i] as char);
                orig_start.push(i);
                orig_end.push(i + 1);
                i += 1;
                continue;
            }
            let seg_start = i;
            // Include the ASCII starter before a non-ASCII combining sequence.
            let first_ch = text[i..].chars().next()?;
            i += first_ch.len_utf8();
            while i < bytes.len() {
                if bytes[i].is_ascii() && bytes.get(i + 1).is_none_or(u8::is_ascii) {
                    break;
                }
                let ch = text[i..].chars().next()?;
                i += ch.len_utf8();
            }
            let seg = &text[seg_start..i];
            let norm_seg = normalizer.normalize(seg).ok()?;
            if norm_seg.as_ref() == seg {
                normalized.push_str(seg);
                for offset in 0..seg.len() {
                    orig_start.push(seg_start + offset);
                    orig_end.push(seg_start + offset + 1);
                }
            } else {
                normalized.push_str(&norm_seg);
                for _ in 0..norm_seg.len() {
                    orig_start.push(seg_start);
                    orig_end.push(i);
                }
            }
        }
        orig_start.push(text.len());
        orig_end.push(text.len());
        // Verify segment-wise normalization matches whole-string NFC exactly.
        if normalized != normalized_full.as_ref() {
            return None;
        }
        Some(Self {
            normalized,
            orig_start,
            orig_end,
        })
    }

    fn map_span(&self, orig_text: &str, start: usize, end: usize) -> (usize, usize) {
        let s = self
            .orig_start
            .get(start)
            .copied()
            .unwrap_or(orig_text.len());
        if end <= start {
            let s = orig_text.floor_char_boundary(s);
            return (s, s);
        }
        let e = self.orig_end.get(end - 1).copied().unwrap_or(s);
        (
            orig_text.floor_char_boundary(s),
            orig_text.ceil_char_boundary(e.max(s)),
        )
    }
}

impl TokenizerEngine {
    /// For a lossless byte-level tokenizer (optionally with an NFC-only
    /// normalizer) the original text itself is an alignment witness. Reject
    /// transformed or incomplete byte streams.
    pub(super) fn byte_offsets(
        &self,
        texts: Vec<&str>,
        add: bool,
        prepend: Option<u32>,
    ) -> Result<Vec<super::TokenizedText>, super::PMetalError> {
        let unavailable = || {
            super::PMetalError::Tokenizer("cannot verify original source spans for this tokenizer. Provide a matching tokenizer-compat/tokenizer.json in the 1.0 file format for offset-based training".into())
        };
        let t = self.canonical().ok_or_else(unavailable)?;
        if self.byte_alphabet() != Some(ByteAlphabet::ByteLevel)
            || t.get_padding().is_some()
            || t.get_truncation().is_some()
        {
            return Err(unavailable());
        }
        let nfc_normalizer = match t.get_normalizers() {
            [] => None,
            [tokenizers::pipeline::Normalizer::NFC(nfc)] => Some(nfc),
            _ => None,
        };
        let template = t.get_post_processor().single();
        let prefix = if add {
            template.prefix.len() + usize::from(prepend.is_some())
        } else {
            0
        };
        let suffix = if add { template.suffix.len() } else { 0 };
        let added = self.get_added_tokens_decoder();
        let alphabet = byte_level_chars();
        let encoded = self.batch(texts.clone(), add)?;
        texts
            .into_iter()
            .zip(encoded)
            .map(|(text, ids)| {
                let nfc_map = nfc_normalizer.and_then(|n| NfcOffsetMap::build(text, n));
                let target = nfc_map.as_ref().map_or(text, |m| m.normalized.as_str());
                let mut pos = 0;
                let mut offsets = Vec::with_capacity(ids.len());
                let mut tokens = Vec::with_capacity(ids.len());
                let mut special_tokens_mask = Vec::with_capacity(ids.len());
                for (index, &id) in ids.iter().enumerate() {
                    let token = self.id_to_token(id).ok_or_else(unavailable)?;
                    let framed = index < prefix || index >= ids.len().saturating_sub(suffix);
                    let literal = added.get(&id);
                    special_tokens_mask.push(framed || literal.is_some_and(|t| t.special));
                    if framed {
                        offsets.push((0, 0));
                    } else {
                        let start = pos;
                        if literal.is_some() {
                            if !target.as_bytes()[pos..].starts_with(token.as_bytes()) {
                                return Err(unavailable());
                            }
                            pos += token.len();
                        } else {
                            for ch in token.chars() {
                                let byte = alphabet.get(&ch).ok_or_else(unavailable)?;
                                if target.as_bytes().get(pos) != Some(byte) {
                                    return Err(unavailable());
                                }
                                pos += 1;
                            }
                        }
                        let span = match &nfc_map {
                            Some(map) => map.map_span(text, start, pos),
                            None => (
                                text.floor_char_boundary(start),
                                text.ceil_char_boundary(pos),
                            ),
                        };
                        offsets.push(span);
                    }
                    tokens.push(token);
                }
                if pos != target.len() {
                    return Err(unavailable());
                }
                Ok(super::TokenizedText {
                    ids,
                    tokens,
                    offsets,
                    special_tokens_mask,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nfc_offset_map_aligns_decomposed_sequences_to_original_bytes() {
        let nfc = tokenizers::normalizers::NFC;
        // Already NFC returns None (fast path).
        assert!(NfcOffsetMap::build("café", &nfc).is_none());

        // "cafe\u{0301}" (6 bytes) normalizes to "café" (5 bytes).
        let text = "cafe\u{0301}!";
        let map = NfcOffsetMap::build(text, &nfc).expect("decomposed text builds map");
        assert_eq!(map.normalized, "café!");
        assert_eq!(map.map_span(text, 0, 1), (0, 1)); // "c"
        assert_eq!(map.map_span(text, 3, 5), (3, 6)); // "é" -> "e\u{0301}"
        assert_eq!(&text[3..6], "e\u{0301}");
        assert_eq!(map.map_span(text, 5, 6), (6, 7)); // "!"
    }
}
