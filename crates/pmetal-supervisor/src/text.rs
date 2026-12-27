//! What a job's output is made of before anything shows it: secrets hidden,
//! terminal control sequences gone.

use std::borrow::Cow;

pub use crate::redact::{Redactor, redact_argv, redact_secrets};

/// Make one line of output safe to show in a terminal and to store.
///
/// Escape sequences (colours, cursor moves, window titles) are removed, a
/// carriage return keeps only what was written after it (a progress bar
/// redrawing itself leaves its last state, not every frame), tabs become
/// spaces, and any other control character is dropped. What the line says is
/// otherwise untouched.
pub fn sanitize_line(line: &str) -> Cow<'_, str> {
    let clean = line
        .chars()
        .all(|c| !c.is_control() && c != '\u{7f}' && !is_bidi_override(c));
    if clean {
        return Cow::Borrowed(line);
    }
    // Only what follows the last carriage return was visible at the end.
    let visible = line.rsplit('\r').find(|s| !s.is_empty()).unwrap_or("");
    let mut out = String::with_capacity(visible.len());
    for piece in anstream::adapter::strip_str(visible) {
        for c in piece.chars() {
            match c {
                '\t' => out.push_str("    "),
                c if c.is_control() || is_bidi_override(c) => {}
                c => out.push(c),
            }
        }
    }
    Cow::Owned(out)
}

/// Keep both ANSI and redaction state across arbitrary pipe read boundaries.
#[derive(Default)]
pub(crate) struct DeltaFilter {
    ansi: anstream::adapter::StripBytes,
    secrets: Redactor,
}

impl DeltaFilter {
    pub(crate) fn push(&mut self, delta: &str) -> String {
        let mut clean = String::with_capacity(delta.len());
        for piece in self.ansi.strip_next(delta.as_bytes()) {
            let piece = String::from_utf8_lossy(piece);
            clean.extend(piece.chars().filter(|&c| {
                matches!(c, '\n' | '\r' | '\t') || (!c.is_control() && !is_bidi_override(c))
            }));
        }
        let mut out = String::with_capacity(clean.len());
        self.secrets.push(&clean, &mut out);
        out
    }

    pub(crate) fn finish(self) -> String {
        self.secrets.finish()
    }
}

/// Characters that reorder text on screen: a line of output that uses them can
/// show a different string than the one it holds.
fn is_bidi_override(c: char) -> bool {
    matches!(c, '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redaction_survives_split_prefixes_tokens_and_escape_sequences() {
        let text = "é hf_abc\x1b[31mdefghijkl\x1b[0m! Bearer xyz.123456\nhf_short";
        let expected = "é hf_[REDACTED]! Bearer [REDACTED]\nhf_short";
        for (i, _) in text.char_indices() {
            let mut filter = DeltaFilter::default();
            let mut out = filter.push(&text[..i]);
            out += &filter.push(&text[i..]);
            out += &filter.finish();
            assert_eq!(out, expected, "split at {i}");
        }
        let mut filter = DeltaFilter::default();
        let mut out = String::new();
        for c in text.chars() {
            out += &filter.push(&c.to_string());
        }
        out += &filter.finish();
        assert_eq!(out, expected);
    }

    #[test]
    fn hugging_face_tokens_and_bearer_tokens_are_hidden() {
        let token = "hf_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789";
        let text = format!("401 for {token}: header Authorization: Bearer abc.def-ghi_jkl123 done");
        let out = redact_secrets(&text);
        assert!(!out.contains(token), "{out}");
        assert!(!out.contains("abc.def-ghi_jkl123"), "{out}");
        assert!(out.contains("hf_[REDACTED]"), "{out}");
        assert!(out.contains("Bearer [REDACTED]"), "{out}");
        assert!(out.contains("done"), "{out}");
    }

    #[test]
    fn ordinary_text_is_left_alone() {
        for text in [
            "loss 2.5 at step 10",
            "shelf_life_days = 30",
            "hf_ alone",
            "the Bearer was here",
            "path /models/hf_cache/x",
        ] {
            assert_eq!(redact_secrets(text), text);
        }
    }

    #[test]
    fn a_credential_flags_value_is_hidden_in_either_spelling() {
        let argv: Vec<String> = [
            "serve",
            "--model",
            "m",
            "--api-key",
            "sk-secret",
            "--hf-token=hf_AbCdEfGhIjKlMnOpQrSt",
            "--max-tokens",
            "64",
            "--note",
            "uses hf_AbCdEfGhIjKlMnOpQrSt inline",
        ]
        .map(String::from)
        .to_vec();
        let shown = redact_argv(&argv).join(" ");
        assert!(!shown.contains("sk-secret"), "{shown}");
        assert!(!shown.contains("AbCdEfGh"), "{shown}");
        assert!(shown.contains("--api-key [REDACTED]"), "{shown}");
        assert!(shown.contains("--hf-token=[REDACTED]"), "{shown}");
        // `--max-tokens` counts tokens; the word is `tokens`, not `token`.
        assert!(shown.contains("--max-tokens 64"), "{shown}");
        assert!(shown.contains("--model m"), "{shown}");
    }

    #[test]
    fn escape_sequences_and_control_characters_do_not_survive() {
        assert_eq!(sanitize_line("plain text"), "plain text");
        assert_eq!(
            sanitize_line("\u{1b}[31mred\u{1b}[0m and \u{1b}[1;32mgreen\u{1b}[0m"),
            "red and green"
        );
        // A window-title sequence, which could retitle the user's terminal.
        assert_eq!(sanitize_line("a\u{1b}]0;owned\u{7}b"), "ab");
        assert_eq!(sanitize_line("a\tb"), "a    b");
        assert_eq!(sanitize_line("bell\u{7}\u{8}x"), "bellx");
    }

    #[test]
    fn a_progress_bar_leaves_its_last_frame() {
        assert_eq!(sanitize_line("10%\r50%\r100% done"), "100% done");
        // A trailing carriage return does not erase the line.
        assert_eq!(sanitize_line("done\r"), "done");
    }

    #[test]
    fn text_that_reorders_on_screen_is_dropped() {
        assert_eq!(sanitize_line("a\u{202e}b"), "ab");
    }

    #[test]
    fn sanitize_delta_strips_ansi_and_bidi_while_preserving_newlines() {
        assert_eq!(DeltaFilter::default().push("plain\nnext"), "plain\nnext");
        assert_eq!(
            DeltaFilter::default()
                .push("\u{1b}[31mred\u{1b}[0m\u{1b}]0;title\u{7}\u{202e}\tline\r\n"),
            "red\tline\r\n"
        );
        assert_eq!(DeltaFilter::default().push("bel\u{7}\u{8}ok"), "belok");
    }

    #[test]
    fn extended_secret_prefixes_redact_across_splits_and_leave_decoys() {
        let cases = [
            ("sk-1234567890abcdef", "sk-[REDACTED]"),
            ("sk-ant-1234567890", "sk-ant-[REDACTED]"),
            ("ghp_abcdefghijklmno", "ghp_[REDACTED]"),
            ("github_pat_11ABCDEFGH22", "github_pat_[REDACTED]"),
            ("AKIAIOSFODNN7EXAMPLE", "AKIA[REDACTED]"),
            ("xoxb-1234567890-abc", "xoxb-[REDACTED]"),
            (
                "Authorization: Basic dXNlcjpw+YX/z==",
                "Authorization: Basic [REDACTED]",
            ),
        ];
        for (input, expected) in cases {
            assert_eq!(redact_secrets(input), expected, "whole: {input}");
            for (i, _) in input.char_indices() {
                let mut filter = DeltaFilter::default();
                let mut out = filter.push(&input[..i]);
                out += &filter.push(&input[i..]);
                out += &filter.finish();
                assert_eq!(out, expected, "split {i} on {input}");
            }
        }

        // Benign decoys and short tails stay untouched via Borrowed fast path where possible.
        for benign in [
            "task-1234567890",
            "disk-usage-report",
            "ask-anything-now",
            "myghp_abcdefghijklmno",
            "BACKIAIOSFODNN7EXAMPLE",
            "sk-short",
            "Basic ok",
            "loss=0.123 epoch=4",
        ] {
            let got = redact_secrets(benign);
            assert_eq!(got, benign, "decoy mutated: {benign}");
        }
        assert!(matches!(
            redact_secrets("plain clean log"),
            Cow::Borrowed(_)
        ));
    }

    #[test]
    fn secret_flag_redaction_is_case_insensitive_and_covers_variants() {
        let argv: Vec<String> = [
            "serve",
            "--API-KEY",
            "super-secret-1",
            "--HF-TOKEN=hf_AbCdEfGhIjKlMnOpQrSt",
            "--api-keys",
            "k1,k2",
            "--auth",
            "bearer-val",
            "--credential=cred-val",
            "--credentials",
            "creds-val",
            "--max-tokens",
            "128",
            "--note",
            "ghp_abcdefghijklmno",
        ]
        .map(String::from)
        .to_vec();
        let shown = redact_argv(&argv).join(" ");
        for secret in [
            "super-secret-1",
            "AbCdEfGh",
            "k1,k2",
            "bearer-val",
            "cred-val",
            "creds-val",
            "abcdefghijklmno",
        ] {
            assert!(!shown.contains(secret), "leaked {secret}: {shown}");
        }
        assert!(shown.contains("--API-KEY [REDACTED]"), "{shown}");
        assert!(shown.contains("--HF-TOKEN=[REDACTED]"), "{shown}");
        assert!(shown.contains("--api-keys [REDACTED]"), "{shown}");
        assert!(shown.contains("--auth [REDACTED]"), "{shown}");
        assert!(shown.contains("--credential=[REDACTED]"), "{shown}");
        assert!(shown.contains("--credentials [REDACTED]"), "{shown}");
        assert!(shown.contains("--max-tokens 128"), "{shown}");
    }
}
