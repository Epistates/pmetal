//! UTF-8-safe incremental streaming token decoder.
//!
//! BPE tokenizers can split a multi-byte UTF-8 codepoint across two or more
//! tokens — emitting each `Tokenizer::decode(&[token])` independently would
//! produce invalid replacement characters. [`IncrementalDecoder`] decodes a
//! sliding window of unconfirmed tokens as a unit and emits only the text
//! confirmed complete.

use std::sync::Arc;

use super::Tokenizer;

/// Start looking for a confirmed prefix after this many tokens ending in U+FFFD.
const MAX_FFFD_HOLD_TOKENS: usize = 8;

/// Stateful decoder that turns a per-token stream into UTF-8-safe text deltas.
///
/// Typical use:
///
/// ```text
/// use std::sync::Arc;
/// use pmetal_data::tokenizer::IncrementalDecoder;
///
/// let mut dec: IncrementalDecoder = IncrementalDecoder::new(tokenizer);
/// for &token_id in tokens {
///     let delta = dec.push(token_id);
///     if !delta.is_empty() {
///         emit_content_delta(delta);
///     }
/// }
/// let tail = dec.flush();
/// if !tail.is_empty() {
///     emit_content_delta(tail);
/// }
/// ```
///
/// Byte decoders only need bytes since the last complete emission. For
/// contextual tokenizers the window starts at the last emission (the
/// context that makes their text decode as it does in the full sequence) and
/// ends at the newest token, so a step costs the same at the thirty-thousandth
/// token as at the first. Text is held back while the window ends in a
/// partial UTF-8 sequence (U+FFFD); [`flush`](Self::flush) releases it.
///
/// Streaming logprobs use [`push_with_aux`](Self::push_with_aux) /
/// [`flush_aux`](Self::flush_aux) to keep an arbitrary per-token payload
/// aligned with the text deltas: tokens that don't yet emit text
/// (mid-codepoint) park their payload in the pending queue; when a later token
/// confirms the codepoint, the drained queue is returned alongside the new
/// text.
pub struct IncrementalDecoder<Aux = ()> {
    tokenizer: Arc<Tokenizer>,
    /// Keep special tokens in the text (tool-call protocols are written in
    /// them) instead of skipping them.
    keep_special: bool,
    /// Only the previous emission (for decoder context) and unconfirmed tokens.
    buffer: Vec<u32>,
    /// Number of context tokens at the front of the window.
    context_len: usize,
    raw_bytes: bool,
    /// Per-token aux payloads waiting for their emission boundary.
    pending_aux: Vec<(usize, Aux)>,
}

impl<Aux> IncrementalDecoder<Aux> {
    /// Create a new decoder that decodes tokens against `tokenizer`.
    pub fn new(tokenizer: Arc<Tokenizer>) -> Self {
        Self {
            raw_bytes: tokenizer.inner().decodes_raw_bytes(),
            tokenizer,
            keep_special: false,
            buffer: Vec::new(),
            context_len: 0,
            pending_aux: Vec::new(),
        }
    }

    /// Decode special tokens into the text rather than dropping them.
    #[must_use]
    pub fn keeping_special_tokens(mut self, keep: bool) -> Self {
        self.keep_special = keep;
        self
    }

    /// Push a token and return the newly confirmed text prefix. Returns an
    /// empty string when the decoder is still mid-codepoint — callers should
    /// skip emitting a delta in that case.
    pub fn push(&mut self, token_id: u32) -> String {
        self.buffer.push(token_id);
        self.consume_newly_decoded(false)
    }

    /// Push a token with an optional aux payload. Returns the newly confirmed
    /// text prefix and the per-token aux payloads aligned with the tokens
    /// that contributed to that text. When the decoder is still mid-codepoint,
    /// returns an empty string + empty Vec — the aux is queued and will drain
    /// on a later boundary.
    pub fn push_with_aux(&mut self, token_id: u32, aux: Option<Aux>) -> (String, Vec<Aux>) {
        let index = self.buffer.len() - self.context_len;
        self.buffer.push(token_id);
        if let Some(value) = aux {
            self.pending_aux.push((index, value));
        }
        let text = self.consume_newly_decoded(false);
        if text.is_empty() {
            (text, Vec::new())
        } else {
            let emitted = index + 1 - (self.buffer.len() - self.context_len);
            let split = self.pending_aux.partition_point(|(i, _)| *i < emitted);
            let ready = self
                .pending_aux
                .drain(..split)
                .map(|(_, value)| value)
                .collect();
            for (i, _) in &mut self.pending_aux {
                *i -= emitted;
            }
            (text, ready)
        }
    }

    /// Flush any remaining buffered tokens at end-of-stream. Returns an empty
    /// string when every decoded byte has already been emitted.
    pub fn flush(&mut self) -> String {
        self.consume_newly_decoded(true)
    }

    /// Same as [`flush`](Self::flush) but also returns any pending aux
    /// payloads that never got drained because their tokens never produced a
    /// complete codepoint. Callers using
    /// [`push_with_aux`](Self::push_with_aux) should prefer this on stream end
    /// so no payload is silently dropped.
    pub fn flush_aux(&mut self) -> (String, Vec<Aux>) {
        let text = self.consume_newly_decoded(true);
        let aux = self.pending_aux.drain(..).map(|(_, value)| value).collect();
        (text, aux)
    }

    fn decode(&self, ids: &[u32]) -> String {
        let decoded = if self.keep_special {
            self.tokenizer.decode_with_special_tokens(ids)
        } else {
            self.tokenizer.decode(ids)
        };
        decoded.unwrap_or_default()
    }

    /// The text the window adds to what was emitted, advancing the window
    /// past it. Hold any potentially incomplete trailing codepoint until confirmed.
    fn consume_newly_decoded(&mut self, flush: bool) -> String {
        if self.context_len == self.buffer.len() {
            return String::new();
        }
        let emitted_len = if self.context_len == 0 {
            0
        } else {
            self.decode(&self.buffer[..self.context_len]).len()
        };
        let mut window = self.decode(&self.buffer);
        let pending_tokens = self.buffer.len() - self.context_len;
        if window.len() <= emitted_len || !window.is_char_boundary(emitted_len) {
            return String::new();
        }
        let mut end = self.buffer.len();
        if !flush && window.ends_with('\u{fffd}') {
            if pending_tokens < MAX_FFFD_HOLD_TOKENS {
                return String::new();
            }
            // The last replacement may still be the start of a multibyte
            // character. Keep at least four tokens of lookahead. Only emit
            // at a token boundary whose decoded prefix is already confirmed.
            let mut confirmed = false;
            for tail in 4..=7 {
                let split = self.buffer.len() - tail;
                let prefix = self.decode(&self.buffer[..split]);
                if prefix.len() > emitted_len
                    && prefix.len() < window.len()
                    && window.starts_with(&prefix)
                    && (!self.raw_bytes
                        || self.decode(&self.buffer[split..]) == window[prefix.len()..])
                {
                    end = split;
                    window.truncate(prefix.len());
                    confirmed = true;
                    break;
                }
            }
            if !confirmed {
                return String::new();
            }
        }
        if self.raw_bytes {
            self.buffer.drain(..end);
            return window;
        }
        // Keep the emitted tokens as decoder context, followed by any tail.
        self.buffer.drain(..self.context_len);
        self.context_len = end - self.context_len;
        window.drain(..emitted_len);
        window
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::testing::{byte_level_bpe, word_level};

    fn byte_token(tok: &Tokenizer, byte: u8) -> u32 {
        let ids = tok.inner().get_vocab(true);
        let printable = |b: u8| matches!(b, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff);
        let c = if printable(byte) {
            byte as char
        } else {
            let rank = (0..=255u8)
                .filter(|b| !printable(*b))
                .position(|b| b == byte)
                .unwrap();
            char::from_u32(256 + rank as u32).unwrap()
        };
        ids[&c.to_string()]
    }

    #[test]
    fn deltas_concatenate_to_full_decode_across_multibyte_utf8() {
        let tok = Arc::new(byte_level_bpe(&["h i", "\u{120} t"], &["<s>"], None));
        let text = "hi there, caf\u{e9} \u{4e16}\u{754c} \u{1f980} t\u{e9}";
        let ids = tok.encode(text).unwrap();
        let per_byte: Vec<u32> = text.bytes().map(|b| byte_token(&tok, b)).collect();
        for tokens in [ids, per_byte] {
            let mut decoder: IncrementalDecoder = IncrementalDecoder::new(Arc::clone(&tok));
            let mut streamed = String::new();
            for &token in &tokens {
                let delta = decoder.push(token);
                assert!(
                    !delta.contains('\u{fffd}'),
                    "a partial character leaked: {delta:?}"
                );
                streamed.push_str(&delta);
            }
            streamed.push_str(&decoder.flush());
            assert_eq!(streamed, tok.decode(&tokens).unwrap());
            assert_eq!(streamed, text);
        }
    }

    #[test]
    fn flush_releases_truncated_multibyte_sequence() {
        let tok = Arc::new(byte_level_bpe(&[], &[], None));
        let mut decoder: IncrementalDecoder = IncrementalDecoder::new(Arc::clone(&tok));
        // First 2 bytes of a 3-byte UTF-8 sequence (e.g. '€' = E2 82 AC).
        assert_eq!(decoder.push(byte_token(&tok, 0xe2)), "");
        assert_eq!(decoder.push(byte_token(&tok, 0x82)), "");
        let tail = decoder.flush();
        assert_eq!(tail, "\u{fffd}");
        assert_eq!(decoder.flush(), "");
    }

    #[test]
    fn byte_fallback_and_repeated_replacement_do_not_stall() {
        let tok = Arc::new(byte_level_bpe(&[], &[], None));
        let bad = byte_token(&tok, 0xff);

        // Raw-bytes path and contextual path must both make progress and match.
        let mut raw: IncrementalDecoder = IncrementalDecoder::new(Arc::clone(&tok));
        let mut contextual: IncrementalDecoder = IncrementalDecoder::new(Arc::clone(&tok));
        contextual.raw_bytes = false;

        let mut raw_out = String::new();
        let mut ctx_out = String::new();
        for _ in 0..32 {
            raw_out.push_str(&raw.push(bad));
            ctx_out.push_str(&contextual.push(bad));
            assert!(raw.buffer.len() - raw.context_len < MAX_FFFD_HOLD_TOKENS);
            assert!(contextual.buffer.len() - contextual.context_len < MAX_FFFD_HOLD_TOKENS);
        }
        assert!(!raw_out.is_empty());
        assert!(!ctx_out.is_empty());
        raw_out.push_str(&raw.flush());
        ctx_out.push_str(&contextual.flush());
        assert_eq!(raw_out.chars().count(), 32);
        assert_eq!(ctx_out.chars().count(), 32);
        assert_eq!(raw_out, ctx_out);
    }

    #[test]
    fn byte_stream_matches_contextual_replay_at_every_boundary() {
        let tok = Arc::new(byte_level_bpe(&["h i"], &["<tool_call>"], None));
        let mut ids = tok.encode("hi 🦀<tool_call>café 世界\n").unwrap();
        ids.extend([0xff, b'x', 0xef, 0xbf, 0xbd, b'y', 0xe2, 0x82].map(|b| byte_token(&tok, b)));
        for keep in [false, true] {
            let mut raw = IncrementalDecoder::new(Arc::clone(&tok)).keeping_special_tokens(keep);
            let mut contextual =
                IncrementalDecoder::new(Arc::clone(&tok)).keeping_special_tokens(keep);
            contextual.raw_bytes = false;
            let mut text = String::new();
            for (i, &id) in ids.iter().enumerate() {
                let delta = raw.push_with_aux(id, Some(i));
                assert_eq!(delta, contextual.push_with_aux(id, Some(i)));
                text.push_str(&delta.0);
            }
            let tail = raw.flush_aux();
            assert_eq!(tail, contextual.flush_aux());
            text.push_str(&tail.0);
            assert_eq!(text, raw.decode(&ids));
        }
    }

    #[test]
    fn aux_payloads_drain_on_codepoint_boundary_and_flush() {
        let tok = Arc::new(byte_level_bpe(&[], &[], None));
        let mut decoder = IncrementalDecoder::new(Arc::clone(&tok));
        let ascii = byte_token(&tok, b'a');
        let (text, aux) = decoder.push_with_aux(ascii, None);
        assert_eq!(text, "a");
        assert_eq!(aux.capacity(), 0);
        for (i, b) in "🦀".bytes().enumerate() {
            let (text, aux) = decoder.push_with_aux(byte_token(&tok, b), (i % 2 == 0).then_some(i));
            if i == 3 {
                assert_eq!(text, "🦀");
                assert_eq!(aux, [0, 2]);
            } else {
                assert!(text.is_empty() && aux.is_empty());
            }
        }
        // Truncated final sequence keeps aux until flush_aux.
        let (t, a) = decoder.push_with_aux(byte_token(&tok, 0xe2), Some(99));
        assert!(t.is_empty() && a.is_empty());
        assert_eq!(decoder.flush_aux(), ("\u{fffd}".into(), vec![99]));
    }

    #[test]
    fn special_tokens_are_kept_on_request_and_contextual_window_stays_small() {
        let tok = Arc::new(byte_level_bpe(&[], &["<tool_call>"], None));
        let special = tok.inner().token_to_id("<tool_call>").unwrap();
        let mut plain: IncrementalDecoder = IncrementalDecoder::new(Arc::clone(&tok));
        assert_eq!(plain.push(special), "");
        let mut keeping: IncrementalDecoder =
            IncrementalDecoder::new(Arc::clone(&tok)).keeping_special_tokens(true);
        assert_eq!(keeping.push(special), "<tool_call>");

        let wl = Arc::new(word_level(&["[UNK]", "one", "two", "three"], &[]));
        let mut decoder: IncrementalDecoder = IncrementalDecoder::new(Arc::clone(&wl));
        let ids = wl.encode("one two three").unwrap();
        let mut text = String::new();
        for &id in &ids {
            text.push_str(&decoder.push(id));
            assert_eq!(decoder.buffer.as_slice(), &[id]);
        }
        assert_eq!(text, "one two three");
    }
}
