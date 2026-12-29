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
        text: "gho_",
        word_start: true,
        http_auth: false,
    },
    SecretPrefix {
        text: "ghs_",
        word_start: true,
        http_auth: false,
    },
    SecretPrefix {
        text: "ghu_",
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
        text: "ASIA",
        word_start: true,
        http_auth: false,
    },
    SecretPrefix {
        text: "AIza",
        word_start: true,
        http_auth: false,
    },
    SecretPrefix {
        text: "xoxb-",
        word_start: true,
        http_auth: false,
    },
    SecretPrefix {
        text: "xoxp-",
        word_start: true,
        http_auth: false,
    },
    SecretPrefix {
        text: "eyJ",
        word_start: true,
        http_auth: false,
    },
    SecretPrefix {
        text: "Bearer",
        word_start: false,
        http_auth: true,
    },
    SecretPrefix {
        text: "Basic",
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
            if candidate.len() <= bytes.len() {
                bytes
                    .get(..candidate.len())
                    .is_some_and(|prefix| prefix.eq_ignore_ascii_case(candidate))
            } else {
                // Match `Bearer ` / `Bearer\t` / `Basic ` / `Basic\t`.
                candidate.len() == bytes.len() + 1
                    && candidate[..bytes.len()].eq_ignore_ascii_case(bytes)
                    && matches!(candidate[bytes.len()], b' ' | b'\t')
            }
        } else {
            bytes.starts_with(candidate)
        }
    }

    fn full_len(&self) -> usize {
        if self.http_auth {
            self.text.len() + 1 // includes trailing ' ' or '\t'
        } else {
            self.text.len()
        }
    }

    fn occurs_in(&self, text: &str) -> bool {
        if self.http_auth {
            let need = self.text.as_bytes();
            text.match_indices(['B', 'b']).any(|(i, _)| {
                let bytes = text.as_bytes();
                bytes.len() > i + need.len()
                    && bytes[i..i + need.len()].eq_ignore_ascii_case(need)
                    && matches!(bytes[i + need.len()], b' ' | b'\t')
            })
        } else {
            text.contains(self.text)
        }
    }
}

/// Hide anything in `text` that looks like a credential: Hugging Face tokens
/// (`hf_…`), OpenAI/Anthropic keys (`sk-…`, `sk-ant-…`), GitHub tokens
/// (`ghp_…`, `gho_…`, `ghs_…`, `ghu_…`, `github_pat_…`), AWS access keys
/// (`AKIA…`, `ASIA…`), Google API keys (`AIza…`), Slack tokens (`xoxb-…`,
/// `xoxp-…`), JWTs (`eyJ…`), bearer/basic credentials (including tab-separated
/// and short credentials), URL basic-auth (`scheme://user:pass@host`), and PEM
/// private key blocks.
pub fn redact_secrets(text: &str) -> Cow<'_, str> {
    let has_url_auth = text.contains("://") && text.contains('@');
    let has_pem = text.contains("-----BEGIN ") && text.contains("PRIVATE KEY-----");
    let has_prefix = SECRET_PREFIXES.iter().any(|p| p.occurs_in(text));
    if !has_prefix && !has_url_auth && !has_pem {
        return Cow::Borrowed(text);
    }

    let mut stage: Cow<'_, str> = if has_pem {
        redact_pem_blocks(text)
    } else {
        Cow::Borrowed(text)
    };
    if stage.contains("://") && stage.contains('@') {
        stage = redact_url_userinfo(stage);
    }

    if !SECRET_PREFIXES.iter().any(|p| p.occurs_in(&stage)) {
        return stage;
    }

    let mut probe = Redactor::default();
    let mut out_len = 0usize;
    let mut changed = false;
    probe.push_with(&stage, |s| out_len += s.len(), &mut changed);
    probe.finish_with(|s| out_len += s.len(), &mut changed);
    if !changed {
        return stage;
    }
    let mut filter = Redactor::default();
    let mut out = String::with_capacity(out_len);
    let mut ignored = false;
    filter.push_with(&stage, |s| out.push_str(s), &mut ignored);
    filter.finish_with(|s| out.push_str(s), &mut ignored);
    Cow::Owned(out)
}

fn redact_pem_blocks(text: &str) -> Cow<'_, str> {
    const BEGIN: &str = "-----BEGIN ";
    const KEY_MARK: &str = "PRIVATE KEY-----";
    const END_PREFIX: &str = "-----END ";

    let mut out: Option<String> = None;
    let mut pos = 0usize;
    while let Some(rel_start) = text[pos..].find(BEGIN) {
        let start = pos + rel_start;
        let header_end = match text[start..].find(KEY_MARK) {
            Some(h) if !text[start..start + h].contains('\n') => start + h + KEY_MARK.len(),
            _ => {
                pos = start + BEGIN.len();
                continue;
            }
        };
        let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
        buf.push_str(&text[pos..start]);
        buf.push_str("[REDACTED PEM PRIVATE KEY]");
        if let Some(rel_end) = text[header_end..].find(END_PREFIX) {
            let end_start = header_end + rel_end;
            if let Some(rel_close) = text[end_start..].find("-----") {
                // Skip past "-----END ...-----"
                let after_prefix = end_start + END_PREFIX.len();
                if let Some(tail_close) = text[after_prefix..].find("-----") {
                    pos = after_prefix + tail_close + 5;
                    continue;
                }
                let _ = rel_close;
            }
        }
        pos = text.len();
        break;
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&text[pos..]);
            Cow::Owned(buf)
        }
        None => Cow::Borrowed(text),
    }
}

fn redact_url_userinfo(input: Cow<'_, str>) -> Cow<'_, str> {
    let text = input.as_ref();
    let mut out: Option<String> = None;
    let mut pos = 0usize;
    while let Some(rel) = text[pos..].find("://") {
        let scheme_end = pos + rel + 3;
        let rest = &text[scheme_end..];
        let auth_end = rest
            .find(|c: char| c.is_whitespace() || matches!(c, '/' | '?' | '#' | '"' | '\'' | ')'))
            .unwrap_or(rest.len());
        let authority = &rest[..auth_end];
        if let Some(at_pos) = authority.rfind('@') {
            let userinfo = &authority[..at_pos];
            if !userinfo.is_empty() && userinfo.contains(':') {
                let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
                buf.push_str(&text[pos..scheme_end]);
                buf.push_str("[REDACTED]@");
                pos = scheme_end + at_pos + 1;
                continue;
            }
        }
        pos = scheme_end;
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&text[pos..]);
            Cow::Owned(buf)
        }
        None => input,
    }
}

/// Streaming credential redactor that preserves state across arbitrary chunk boundaries.
///
/// Prefixes can be shown immediately. Only the first seven characters
/// following a prefix have to wait for the credential length decision.
pub struct Redactor {
    matched: Option<usize>,
    matched_tab: bool,
    matched_auth_header: bool,
    partial: [u8; MAX_PREFIX_LEN],
    partial_len: usize,
    partial_word_start: bool,
    word: bool,
    pending: [u8; 8],
    pending_len: usize,
    hiding: bool,
    /// Rolling lowercase tail used to recognize `authorization:` right before
    /// a `Bearer` / `Basic` scheme so short all-lowercase creds are redacted
    /// without touching prose like `"the Bearer was here"`.
    tail: [u8; 16],
    tail_len: usize,
    /// Stateful tracking for multi-line PEM private key blocks streamed across
    /// arbitrary chunk or line boundaries.
    in_pem_block: bool,
    pem_hdr: [u8; 64],
    pem_hdr_len: usize,
    pem_end_pos: u8,
    pem_key_pos: u8,
}

impl Default for Redactor {
    fn default() -> Self {
        Self {
            matched: None,
            matched_tab: false,
            matched_auth_header: false,
            partial: [0u8; MAX_PREFIX_LEN],
            partial_len: 0,
            partial_word_start: false,
            word: false,
            pending: [0u8; 8],
            pending_len: 0,
            hiding: false,
            tail: [0u8; 16],
            tail_len: 0,
            in_pem_block: false,
            pem_hdr: [0u8; 64],
            pem_hdr_len: 0,
            pem_end_pos: 0,
            pem_key_pos: 0,
        }
    }
}

impl Redactor {
    fn pending(&self) -> &str {
        std::str::from_utf8(&self.pending[..self.pending_len]).expect("token characters are ASCII")
    }

    fn is_token_char(prefix_idx: usize, c: char) -> bool {
        let extra = SECRET_PREFIXES[prefix_idx].http_auth && matches!(c, '+' | '/' | '~' | ':');
        c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '=') || extra
    }

    fn push_tail(&mut self, c: char) {
        if c.is_ascii() {
            let b = (c as u8).to_ascii_lowercase();
            if self.tail_len == self.tail.len() {
                self.tail.copy_within(1.., 0);
                self.tail[self.tail.len() - 1] = b;
            } else {
                self.tail[self.tail_len] = b;
                self.tail_len += 1;
            }
        } else {
            self.tail_len = 0;
        }
    }

    fn tail_is_auth_header(&self) -> bool {
        let s = &self.tail[..self.tail_len];
        // Trim trailing whitespace from the rolling tail.
        let end = s
            .iter()
            .rposition(|b| !matches!(b, b' ' | b'\t'))
            .map_or(0, |i| i + 1);
        let trimmed = &s[..end];
        trimmed.ends_with(b"authorization:")
    }

    fn should_redact_short_http_auth(&self) -> bool {
        let bytes = &self.pending[..self.pending_len];
        if bytes.is_empty() {
            return false;
        }
        if self.matched_tab || self.matched_auth_header {
            return true;
        }
        // Keep ordinary short lowercase words like `"the Bearer was here"` or
        // `"Basic ok"` untouched, while redacting anything carrying digits,
        // uppercase, or token punctuation (`:`, `=`, `.`, `+`, `/`, `-`, `_`).
        bytes.iter().any(|b| !b.is_ascii_lowercase())
    }

    fn flush_pending(&mut self, emit: &mut impl FnMut(&str), changed: &mut bool) {
        if self.pending_len == 0 {
            return;
        }
        let is_http_auth = self
            .matched
            .is_some_and(|idx| SECRET_PREFIXES[idx].http_auth);
        if is_http_auth && self.should_redact_short_http_auth() {
            emit("[REDACTED]");
            *changed = true;
        } else {
            emit(self.pending());
        }
        self.pending_len = 0;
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
                        if prefix.full_len() == len {
                            self.matched = Some(idx);
                            self.matched_tab = prefix.http_auth && c == '\t';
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
                self.matched_auth_header = self.tail_is_auth_header();
            }
        }
    }

    /// Push a chunk of sanitized text, appending redacted output to `out`.
    pub fn push(&mut self, text: &str, out: &mut String) {
        let mut changed = false;
        self.push_with(text, |s| out.push_str(s), &mut changed);
    }

    fn push_with(&mut self, text: &str, mut emit: impl FnMut(&str), changed: &mut bool) {
        const PEM_BEGIN: &[u8] = b"-----BEGIN ";
        const PEM_KEY_MARK: &[u8] = b"PRIVATE KEY-----";
        const PEM_END_PREFIX: &[u8] = b"-----END ";

        let mut flush_start = 0usize;
        for (idx, c) in text.char_indices() {
            if self.in_pem_block {
                if flush_start < idx {
                    emit(&text[flush_start..idx]);
                }
                flush_start = idx + c.len_utf8();
                if c.is_ascii() {
                    let b = c as u8;
                    if self.pem_end_pos < PEM_END_PREFIX.len() as u8 {
                        let expected = PEM_END_PREFIX[self.pem_end_pos as usize];
                        if b == expected {
                            self.pem_end_pos += 1;
                        } else if self.pem_end_pos >= 5 && b == b'-' {
                            self.pem_end_pos = 5;
                        } else if b == b'-' {
                            self.pem_end_pos = 1;
                        } else {
                            self.pem_end_pos = 0;
                        }
                    } else if b == b'\n' {
                        self.pem_end_pos = 0;
                        self.pem_key_pos = 0;
                    } else {
                        let expected = PEM_KEY_MARK[self.pem_key_pos as usize];
                        if b == expected {
                            self.pem_key_pos += 1;
                            if self.pem_key_pos as usize == PEM_KEY_MARK.len() {
                                self.in_pem_block = false;
                                self.pem_end_pos = 0;
                                self.pem_key_pos = 0;
                                self.word = false;
                            }
                        } else {
                            self.pem_key_pos = u8::from(b == b'P');
                        }
                    }
                } else {
                    self.pem_end_pos = 0;
                    self.pem_key_pos = 0;
                }
                continue;
            }

            if let Some(prefix_idx) = self.matched {
                if flush_start < idx {
                    emit(&text[flush_start..idx]);
                }
                flush_start = idx + c.len_utf8();
                // An HTTP auth scheme may be separated from its token by multiple spaces/tabs.
                if SECRET_PREFIXES[prefix_idx].http_auth
                    && !self.hiding
                    && self.pending_len == 0
                    && matches!(c, ' ' | '\t')
                {
                    if c == '\t' {
                        self.matched_tab = true;
                    }
                    emit(&text[idx..flush_start]);
                    self.push_tail(c);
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
                    self.push_tail(c);
                    continue;
                }
                self.flush_pending(&mut emit, changed);
                self.hiding = false;
                self.matched = None;
                self.matched_tab = false;
                self.matched_auth_header = false;
                flush_start = idx;
            }

            if self.pem_hdr_len > 0 || (c == '-' && self.partial_len == 0) {
                let b_opt = c.is_ascii().then_some(c as u8);
                if let Some(b) = b_opt {
                    if self.pem_hdr_len < PEM_BEGIN.len() {
                        if b == PEM_BEGIN[self.pem_hdr_len] {
                            if flush_start < idx {
                                emit(&text[flush_start..idx]);
                            }
                            flush_start = idx + c.len_utf8();
                            self.pem_hdr[self.pem_hdr_len] = b;
                            self.pem_hdr_len += 1;
                            self.word = false;
                            self.push_tail(c);
                            continue;
                        }
                        if self.pem_hdr_len > 0 {
                            if let Ok(s) = std::str::from_utf8(&self.pem_hdr[..self.pem_hdr_len]) {
                                emit(s);
                            }
                            self.pem_hdr_len = 0;
                            flush_start = idx;
                            if b == b'-' {
                                self.pem_hdr[0] = b'-';
                                self.pem_hdr_len = 1;
                                flush_start = idx + c.len_utf8();
                                self.word = false;
                                self.push_tail(c);
                                continue;
                            }
                        }
                    } else if b != b'\n' && self.pem_hdr_len < self.pem_hdr.len() {
                        if flush_start < idx {
                            emit(&text[flush_start..idx]);
                        }
                        flush_start = idx + c.len_utf8();
                        self.pem_hdr[self.pem_hdr_len] = b;
                        self.pem_hdr_len += 1;
                        if self.pem_hdr[..self.pem_hdr_len].ends_with(PEM_KEY_MARK) {
                            emit("[REDACTED PEM PRIVATE KEY]");
                            *changed = true;
                            self.in_pem_block = true;
                            self.pem_hdr_len = 0;
                            self.pem_end_pos = 0;
                            self.pem_key_pos = 0;
                            self.word = false;
                            self.push_tail(c);
                        }
                        continue;
                    } else {
                        if let Ok(s) = std::str::from_utf8(&self.pem_hdr[..self.pem_hdr_len]) {
                            emit(s);
                        }
                        self.pem_hdr_len = 0;
                        flush_start = idx;
                        if b == b'-' {
                            self.pem_hdr[0] = b'-';
                            self.pem_hdr_len = 1;
                            flush_start = idx + c.len_utf8();
                            self.word = false;
                            self.push_tail(c);
                            continue;
                        }
                    }
                } else if self.pem_hdr_len > 0 {
                    if let Ok(s) = std::str::from_utf8(&self.pem_hdr[..self.pem_hdr_len]) {
                        emit(s);
                    }
                    self.pem_hdr_len = 0;
                    flush_start = idx;
                }
            }

            self.advance_partial(c);
            self.word = c.is_ascii_alphanumeric();
            self.push_tail(c);
        }
        if flush_start < text.len() {
            emit(&text[flush_start..]);
        }
    }

    fn finish_with(&mut self, mut emit: impl FnMut(&str), changed: &mut bool) {
        self.flush_pending(&mut emit, changed);
        if !self.in_pem_block
            && self.pem_hdr_len > 0
            && let Ok(s) = std::str::from_utf8(&self.pem_hdr[..self.pem_hdr_len])
        {
            emit(s);
        }
        self.pem_hdr_len = 0;
    }

    /// Flush any buffered tail once the input stream ends.
    pub fn finish(mut self) -> String {
        let mut out = String::new();
        let mut changed = false;
        self.finish_with(|s| out.push_str(s), &mut changed);
        out
    }
}

/// Words in a flag's name that say its value is a credential.
const SECRET_FLAG_WORDS: &[&str] = &[
    "key",
    "keys",
    "token",
    "tokens",
    "secret",
    "secrets",
    "password",
    "passwords",
    "passwd",
    "auth",
    "authorization",
    "credential",
    "credentials",
    "bearer",
    "apikey",
    "hftoken",
    "secretkey",
    "accesstoken",
    "authtoken",
];

/// Benign ML flags containing words like `token` / `tokens` that are NOT secrets.
const BENIGN_ML_FLAGS: &[&str] = &[
    "stop-token",
    "stop-tokens",
    "stop_token",
    "stop_tokens",
    "eos-token-id",
    "eos_token_id",
    "bos-token-id",
    "bos_token_id",
    "pad-token-id",
    "pad_token_id",
    "unk-token-id",
    "unk_token_id",
    "sep-token-id",
    "sep_token_id",
    "cls-token-id",
    "cls_token_id",
    "mask-token-id",
    "mask_token_id",
    "max-tokens",
    "max_tokens",
    "draft-tokens",
    "draft_tokens",
    "num-tokens",
    "num_tokens",
    "prompt-tokens",
    "prompt_tokens",
    "completion-tokens",
    "completion_tokens",
    "context-tokens",
    "context_tokens",
    "max-new-tokens",
    "max_new_tokens",
    "min-tokens",
    "min_tokens",
    "kv-tokens",
    "kv_tokens",
];

/// `argv` as it may be shown: the value of a credential flag (`--api-key k`,
/// `--hf-token=t`, `-apikey k`, `HF_TOKEN=t`) hidden, and any token inside
/// another argument redacted.
pub fn redact_argv(argv: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(argv.len());
    let mut hide_next = false;
    for arg in argv {
        if hide_next {
            hide_next = false;
            out.push("[REDACTED]".to_string());
            continue;
        }
        let flag_body = arg.strip_prefix("--").map(|rest| ("--", rest)).or_else(|| {
            arg.strip_prefix('-')
                .filter(|rest| !rest.is_empty() && !rest.starts_with('-'))
                .map(|rest| ("-", rest))
        });
        if let Some((prefix, flag)) = flag_body {
            let (name, value) = match flag.split_once('=') {
                Some((name, value)) => (name, Some(value)),
                None => (flag, None),
            };
            if is_secret_flag(name) {
                match value {
                    Some(_) => {
                        let mut redacted = String::with_capacity(prefix.len() + name.len() + 11);
                        redacted.push_str(prefix);
                        redacted.push_str(name);
                        redacted.push_str("=[REDACTED]");
                        out.push(redacted);
                    }
                    None => {
                        out.push(arg.clone());
                        hide_next = true;
                    }
                }
                continue;
            }
        } else if let Some((name, _)) = arg.split_once('=')
            && !name.is_empty()
            && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
            && is_secret_flag(name)
        {
            let mut redacted = String::with_capacity(name.len() + 11);
            redacted.push_str(name);
            redacted.push_str("=[REDACTED]");
            out.push(redacted);
            continue;
        }
        out.push(redact_secrets(arg).into_owned());
    }
    out
}

/// Whether a CLI flag name (without leading `-`/`--` or `=value`) refers to a credential.
pub fn is_secret_flag(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if BENIGN_ML_FLAGS.contains(&lower.as_str())
        || lower.ends_with("-token-id")
        || lower.ends_with("_token_id")
        || lower.ends_with("-token-ids")
        || lower.ends_with("_token_ids")
    {
        return false;
    }
    // Check whole normalized compound name (e.g. `apikey`, `hftoken`, `bearer`).
    let compact: String = lower.chars().filter(|c| *c != '-' && *c != '_').collect();
    if matches!(
        compact.as_str(),
        "apikey" | "apikeys" | "hftoken" | "bearer" | "secretkey" | "accesstoken" | "authtoken"
    ) {
        return true;
    }
    lower.split(['-', '_']).any(|word| {
        if word == "tokens" {
            // Only treat plural `tokens` as secret when not a count flag (handled above).
            return false;
        }
        SECRET_FLAG_WORDS.contains(&word)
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
    fn short_and_tab_http_credentials_are_redacted() {
        assert_eq!(
            redact_secrets("Authorization: Bearer abc"),
            "Authorization: Bearer [REDACTED]"
        );
        assert_eq!(redact_secrets("Bearer\tsecret"), "Bearer\t[REDACTED]");
        assert_eq!(redact_secrets("Basic a:b"), "Basic [REDACTED]");
        assert_eq!(redact_secrets("Basic dXNlcj=="), "Basic [REDACTED]");
        assert_eq!(redact_secrets("the Bearer was here"), "the Bearer was here");
        assert_eq!(redact_secrets("Basic ok"), "Basic ok");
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
    fn extended_secret_prefixes_urls_jwts_and_pems_are_redacted() {
        let cases = [
            ("sk-1234567890abcdef", "sk-[REDACTED]"),
            ("sk-ant-1234567890", "sk-ant-[REDACTED]"),
            ("ghp_abcdefghijklmno", "ghp_[REDACTED]"),
            ("gho_abcdefghijklmno", "gho_[REDACTED]"),
            ("ghs_abcdefghijklmno", "ghs_[REDACTED]"),
            ("ghu_abcdefghijklmno", "ghu_[REDACTED]"),
            ("github_pat_11ABCDEFGH22", "github_pat_[REDACTED]"),
            ("AKIAIOSFODNN7EXAMPLE", "AKIA[REDACTED]"),
            ("ASIAIOSFODNN7EXAMPLE", "ASIA[REDACTED]"),
            ("AIzaSyA1234567890", "AIza[REDACTED]"),
            ("xoxb-1234567890-abc", "xoxb-[REDACTED]"),
            ("xoxp-1234567890-abc", "xoxp-[REDACTED]"),
            (
                "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxIn0.sig",
                "eyJ[REDACTED]",
            ),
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

        let url = "https://alice:hunter2@example.com/repo";
        assert_eq!(redact_secrets(url), "https://[REDACTED]@example.com/repo");

        let pem = "start -----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA\n-----END RSA PRIVATE KEY----- end";
        assert_eq!(redact_secrets(pem), "start [REDACTED PEM PRIVATE KEY] end");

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
    fn secret_flag_redaction_covers_variants_and_excludes_ml_flags() {
        assert!(is_secret_flag("API-KEY"));
        assert!(is_secret_flag("api_keys"));
        assert!(is_secret_flag("apikey"));
        assert!(is_secret_flag("HF-TOKEN"));
        assert!(is_secret_flag("hftoken"));
        assert!(is_secret_flag("bearer"));
        assert!(is_secret_flag("credentials"));
        assert!(!is_secret_flag("max-tokens"));
        assert!(!is_secret_flag("stop-token"));
        assert!(!is_secret_flag("eos-token-id"));
        assert!(!is_secret_flag("bos-token-id"));
        assert!(!is_secret_flag("pad-token-id"));

        let argv: Vec<String> = [
            "serve",
            "--model",
            "m",
            "--API-KEY",
            "super-secret-1",
            "--apikey=compact-secret",
            "--hftoken",
            "hf_compact",
            "--bearer=tok123456",
            "-apikey",
            "single-dash-secret",
            "MY_KEY=env-secret",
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
            "--stop-token",
            "<|im_end|>",
            "--eos-token-id",
            "151645",
            "--bos-token-id",
            "151643",
            "--pad-token-id",
            "151644",
            "--note",
            "ghp_abcdefghijklmno",
        ]
        .map(String::from)
        .to_vec();
        let shown = redact_argv(&argv).join(" ");
        for secret in [
            "super-secret-1",
            "compact-secret",
            "hf_compact",
            "tok123456",
            "single-dash-secret",
            "env-secret",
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
        assert!(shown.contains("--apikey=[REDACTED]"), "{shown}");
        assert!(shown.contains("--hftoken [REDACTED]"), "{shown}");
        assert!(shown.contains("--bearer=[REDACTED]"), "{shown}");
        assert!(shown.contains("-apikey [REDACTED]"), "{shown}");
        assert!(shown.contains("MY_KEY=[REDACTED]"), "{shown}");
        assert!(shown.contains("--max-tokens 128"), "{shown}");
        assert!(shown.contains("--stop-token <|im_end|>"), "{shown}");
        assert!(shown.contains("--eos-token-id 151645"), "{shown}");
        assert!(shown.contains("--bos-token-id 151643"), "{shown}");
        assert!(shown.contains("--pad-token-id 151644"), "{shown}");
        assert!(shown.contains("--model m"), "{shown}");
    }

    #[test]
    fn streaming_redactor_redacts_multiline_pem_private_key_line_by_line() {
        let lines = [
            "prefix line\n",
            "-----BEGIN RSA PRIVATE KEY-----\n",
            "MIIEowIBAAKCAQEA0Z3VS5JJcds3xfn/ygWyF8PbnGy0AHB7M\n",
            "secondBase64BodyLineThatMustNeverLeak1234567890\n",
            "-----END RSA PRIVATE KEY-----\n",
            "suffix line\n",
        ];
        let expected = "prefix line\n[REDACTED PEM PRIVATE KEY]\nsuffix line\n";

        let mut redactor = Redactor::default();
        let mut out = String::new();
        for line in lines {
            redactor.push(line, &mut out);
        }
        out.push_str(&redactor.finish());
        assert_eq!(out, expected);

        // Also verify character-by-character streaming across header/footer boundaries.
        let full = lines.concat();
        let mut redactor = Redactor::default();
        let mut out = String::new();
        for c in full.chars() {
            let mut buf = [0u8; 4];
            redactor.push(c.encode_utf8(&mut buf), &mut out);
        }
        out.push_str(&redactor.finish());
        assert_eq!(out, expected);

        // Non-private-key PEM blocks (e.g. certificates) pass through intact.
        let cert = "-----BEGIN CERTIFICATE-----\nMIIBIjAN\n-----END CERTIFICATE-----\n";
        let mut redactor = Redactor::default();
        let mut out = String::new();
        redactor.push(cert, &mut out);
        out.push_str(&redactor.finish());
        assert_eq!(out, cert);
    }
}
