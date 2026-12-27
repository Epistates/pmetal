//! Pure-`std` credential redaction for log streams and command-line arguments.

use std::borrow::Cow;

struct SecretPrefix {
    text: &'static str,
    word_start: bool,
    http_auth: bool,
}

const PREFIX_SK: usize = 1;
const PREFIX_SK_ANT: usize = 2;

const SECRET_PREFIXES: &[SecretPrefix] = &[
    SecretPrefix {
        text: "hf_",
        word_start: true,
        http_auth: false,
    },
    SecretPrefix {
        text: "sk-",
        word_start: true,
        http_auth: false,
    },
    SecretPrefix {
        text: "sk-ant-",
        word_start: true,
        http_auth: false,
    },
    SecretPrefix {
        text: "ghp_",
        word_start: true,
        http_auth: false,
    },
    SecretPrefix {
        text: "github_pat_",
        word_start: true,
        http_auth: false,
    },
    SecretPrefix {
        text: "AKIA",
        word_start: true,
        http_auth: false,
    },
    SecretPrefix {
        text: "xoxb-",
        word_start: true,
        http_auth: false,
    },
    SecretPrefix {
        text: "Bearer ",
        word_start: false,
        http_auth: true,
    },
    SecretPrefix {
        text: "Basic ",
        word_start: true,
        http_auth: true,
    },
];

const MAX_PREFIX_LEN: usize = 11; // "github_pat_".len()

impl SecretPrefix {
    fn starts_with(&self, candidate: &[u8], at_word_start: bool) -> bool {
        if self.word_start && !at_word_start {
            return false;
        }
        let bytes = self.text.as_bytes();
        if self.http_auth {
            bytes
                .get(..candidate.len())
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case(candidate))
        } else {
            bytes.starts_with(candidate)
        }
    }

    fn occurs_in(&self, text: &str) -> bool {
        if self.http_auth {
            text.match_indices(['B', 'b']).any(|(i, _)| {
                text.as_bytes()[i..]
                    .get(..self.text.len())
                    .is_some_and(|prefix| prefix.eq_ignore_ascii_case(self.text.as_bytes()))
            })
        } else {
            text.contains(self.text)
        }
    }
}

/// Hide anything in `text` that looks like a credential: Hugging Face tokens
/// (`hf_…`), OpenAI/Anthropic keys (`sk-…`, `sk-ant-…`), GitHub tokens
/// (`ghp_…`, `github_pat_…`), AWS access keys (`AKIA…`), Slack tokens
/// (`xoxb-…`), bearer tokens, and HTTP basic credentials. A job's output is
/// shown to people and models, and a token must not reach either.
pub fn redact_secrets(text: &str) -> Cow<'_, str> {
    if !SECRET_PREFIXES.iter().any(|p| p.occurs_in(text)) {
        return Cow::Borrowed(text);
    }
    let mut probe = Redactor::default();
    let mut out_len = 0usize;
    let mut changed = false;
    probe.push_with(text, |s| out_len += s.len(), &mut changed);
    probe.finish_with(|s| out_len += s.len());
    if !changed {
        return Cow::Borrowed(text);
    }
    let mut filter = Redactor::default();
    let mut out = String::with_capacity(out_len);
    let mut ignored = false;
    filter.push_with(text, |s| out.push_str(s), &mut ignored);
    filter.finish_with(|s| out.push_str(s));
    Cow::Owned(out)
}

/// Streaming credential redactor that preserves state across arbitrary chunk boundaries.
///
/// Prefixes can be shown immediately. Only the first seven characters
/// following a prefix have to wait for the credential length decision.
#[derive(Default)]
pub struct Redactor {
    matched: Option<usize>,
    partial: [u8; MAX_PREFIX_LEN],
    partial_len: usize,
    partial_word_start: bool,
    word: bool,
    pending: [u8; 8],
    pending_len: usize,
    hiding: bool,
}

impl Redactor {
    fn pending(&self) -> &str {
        std::str::from_utf8(&self.pending[..self.pending_len]).expect("token characters are ASCII")
    }

    fn is_token_char(prefix_idx: usize, c: char) -> bool {
        let extra = SECRET_PREFIXES[prefix_idx].http_auth && matches!(c, '+' | '/' | '~');
        c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '=') || extra
    }

    fn advance_partial(&mut self, c: char) {
        if self.partial_len > 0 {
            if self.partial_len < MAX_PREFIX_LEN && c.is_ascii() {
                let mut candidate = self.partial;
                let len = self.partial_len + 1;
                candidate[self.partial_len] = c as u8;
                let slice = &candidate[..len];
                for (idx, prefix) in SECRET_PREFIXES.iter().enumerate() {
                    if prefix.starts_with(slice, self.partial_word_start) {
                        if prefix.text.len() == len {
                            self.matched = Some(idx);
                            self.partial_len = 0;
                        } else {
                            self.partial = candidate;
                            self.partial_len = len;
                        }
                        return;
                    }
                }
            }
            self.partial_len = 0;
        }
        if c.is_ascii() {
            let at_word_start = !self.word;
            let b = [c as u8];
            if SECRET_PREFIXES
                .iter()
                .any(|p| p.starts_with(&b, at_word_start))
            {
                self.partial[0] = b[0];
                self.partial_len = 1;
                self.partial_word_start = at_word_start;
            }
        }
    }

    /// Push a chunk of sanitized text, appending redacted output to `out`.
    pub fn push(&mut self, text: &str, out: &mut String) {
        let mut changed = false;
        self.push_with(text, |s| out.push_str(s), &mut changed);
    }

    fn push_with(&mut self, text: &str, mut emit: impl FnMut(&str), changed: &mut bool) {
        let mut flush_start = 0usize;
        for (idx, c) in text.char_indices() {
            if let Some(prefix_idx) = self.matched {
                if flush_start < idx {
                    emit(&text[flush_start..idx]);
                }
                flush_start = idx + c.len_utf8();
                // An HTTP auth scheme may be separated from its token by multiple spaces.
                if SECRET_PREFIXES[prefix_idx].http_auth
                    && !self.hiding
                    && self.pending_len == 0
                    && matches!(c, ' ' | '\t')
                {
                    emit(&text[idx..flush_start]);
                    continue;
                }
                if Self::is_token_char(prefix_idx, c) {
                    if !self.hiding {
                        self.pending[self.pending_len] = c as u8;
                        self.pending_len += 1;
                        if prefix_idx == PREFIX_SK && self.pending() == "ant-" {
                            emit(self.pending());
                            self.pending_len = 0;
                            self.matched = Some(PREFIX_SK_ANT);
                        } else if self.pending_len == self.pending.len() {
                            emit("[REDACTED]");
                            *changed = true;
                            self.hiding = true;
                            self.pending_len = 0;
                        }
                    }
                    continue;
                }
                if self.pending_len > 0 {
                    emit(self.pending());
                    self.pending_len = 0;
                }
                self.hiding = false;
                self.matched = None;
                flush_start = idx;
            }

            self.advance_partial(c);
            self.word = c.is_ascii_alphanumeric();
        }
        if flush_start < text.len() {
            emit(&text[flush_start..]);
        }
    }

    fn finish_with(&mut self, mut emit: impl FnMut(&str)) {
        if self.pending_len > 0 {
            emit(self.pending());
            self.pending_len = 0;
        }
    }

    /// Flush any buffered tail once the input stream ends.
    pub fn finish(self) -> String {
        if self.pending_len == 0 {
            String::new()
        } else {
            self.pending().to_owned()
        }
    }
}

/// Words in a flag's name that say its value is a credential.
const SECRET_FLAG_WORDS: &[&str] = &[
    "key",
    "keys",
    "token",
    "secret",
    "secrets",
    "password",
    "passwords",
    "passwd",
    "auth",
    "authorization",
    "credential",
    "credentials",
];

/// `argv` as it may be shown: the value of a credential flag (`--api-key k`,
/// `--hf-token=t`) hidden, and any token inside another argument redacted.
pub fn redact_argv(argv: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(argv.len());
    let mut hide_next = false;
    for arg in argv {
        if hide_next {
            hide_next = false;
            out.push("[REDACTED]".to_string());
            continue;
        }
        if let Some(flag) = arg.strip_prefix("--") {
            let (name, value) = match flag.split_once('=') {
                Some((name, value)) => (name, Some(value)),
                None => (flag, None),
            };
            if is_secret_flag(name) {
                match value {
                    Some(_) => {
                        const SUFFIX: &str = "=[REDACTED]";
                        let mut redacted = String::with_capacity(2 + name.len() + SUFFIX.len());
                        redacted.push_str("--");
                        redacted.push_str(name);
                        redacted.push_str(SUFFIX);
                        out.push(redacted);
                    }
                    None => {
                        out.push(arg.clone());
                        hide_next = true;
                    }
                }
                continue;
            }
        }
        out.push(redact_secrets(arg).into_owned());
    }
    out
}

/// Whether a CLI flag name (without leading `--` or `=value`) refers to a credential.
pub fn is_secret_flag(name: &str) -> bool {
    name.split(['-', '_']).any(|word| {
        SECRET_FLAG_WORDS
            .iter()
            .any(|&w| word.eq_ignore_ascii_case(w))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn http_credentials_keep_the_scheme_and_hide_token_punctuation() {
        for scheme in ["BEARER", "bEaReR", "baSiC"] {
            let input = format!("Authorization: {scheme}   ab+c/def~ghij==, done");
            let expected = format!("Authorization: {scheme}   [REDACTED], done");
            assert_eq!(redact_secrets(&input), expected);
            for split in 0..=input.len() {
                let mut filter = Redactor::default();
                let mut output = String::new();
                filter.push(&input[..split], &mut output);
                filter.push(&input[split..], &mut output);
                output.push_str(&filter.finish());
                assert_eq!(output, expected, "split at {split}");
            }
        }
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
        assert!(matches!(
            redact_secrets("plain clean log"),
            Cow::Borrowed(_)
        ));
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
                let mut r = Redactor::default();
                let mut out = String::new();
                r.push(&input[..i], &mut out);
                r.push(&input[i..], &mut out);
                out.push_str(&r.finish());
                assert_eq!(out, expected, "split {i} on {input}");
            }
        }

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
            assert_eq!(redact_secrets(benign), benign, "decoy mutated: {benign}");
        }
    }

    #[test]
    fn secret_flag_redaction_is_case_insensitive_and_covers_variants() {
        assert!(is_secret_flag("API-KEY"));
        assert!(is_secret_flag("api_keys"));
        assert!(is_secret_flag("HF-TOKEN"));
        assert!(is_secret_flag("credentials"));
        assert!(!is_secret_flag("max-tokens"));

        let argv: Vec<String> = [
            "serve",
            "--model",
            "m",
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
        assert!(shown.contains("--model m"), "{shown}");
    }
}
