//! Count requested heap bytes across supervisor secret redaction (zero-copy
//! clean lines, arbitrary 1..7-byte chunked secret streams, and redact_argv)
//! with an independent whole-string reference oracle.
use std::alloc::{GlobalAlloc, Layout, System};
use std::borrow::Cow;
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-supervisor/src/redact.rs"]
mod redact;
use redact::{Redactor, is_secret_flag, redact_argv, redact_secrets};

struct Counter;
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicIsize = AtomicIsize::new(0);

#[global_allocator]
static MEMORY: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Relaxed);
        LIVE.fetch_add(layout.size() as isize, Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        BYTES.fetch_add(size, Relaxed);
        LIVE.fetch_add(size as isize - layout.size() as isize, Relaxed);
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

const ORACLE_PREFIXES: &[(&str, bool, bool, bool)] = &[
    // (prefix, requires_word_start, allow_b64_slash, may_extend_ant)
    ("hf_", true, false, false),
    ("sk-ant-", true, false, false),
    ("sk-", true, false, true),
    ("ghp_", true, false, false),
    ("github_pat_", true, false, false),
    ("AKIA", true, false, false),
    ("xoxb-", true, false, false),
    ("Bearer ", false, false, false),
    ("bearer ", false, false, false),
    ("Basic ", true, true, false),
    ("basic ", true, true, false),
];

fn oracle_tok_char(c: char, allow_b64_slash: bool) -> bool {
    c.is_ascii_alphanumeric()
        || matches!(c, '-' | '_' | '.' | '=')
        || (allow_b64_slash && matches!(c, '+' | '/'))
}

/// Independent whole-string reference redaction oracle.
fn oracle_redact(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    let mut prev_alnum = false;

    while i < input.len() {
        let rest = &input[i..];
        let matched = ORACLE_PREFIXES
            .iter()
            .copied()
            .find(|&(p, need_start, _, _)| (!need_start || !prev_alnum) && rest.starts_with(p));

        if let Some((prefix, _, allow_slash, may_ant)) = matched {
            out.push_str(prefix);
            i += prefix.len();
            if may_ant && input[i..].starts_with("ant-") {
                out.push_str("ant-");
                i += 4;
            }
            let start = i;
            let mut count = 0usize;
            for (off, c) in input[start..].char_indices() {
                if oracle_tok_char(c, allow_slash) {
                    count += 1;
                    i = start + off + c.len_utf8();
                } else {
                    break;
                }
            }
            if count >= 8 {
                out.push_str("[REDACTED]");
            } else {
                out.push_str(&input[start..i]);
            }
            prev_alnum = false;
            continue;
        }

        let c = rest.chars().next().expect("non-empty tail");
        out.push(c);
        i += c.len_utf8();
        prev_alnum = c.is_ascii_alphanumeric();
    }
    out
}

const ORACLE_FLAG_WORDS: &[&str] = &[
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

fn oracle_is_secret_flag(name: &str) -> bool {
    name.split(['-', '_'])
        .any(|part| ORACLE_FLAG_WORDS.iter().any(|&w| part.eq_ignore_ascii_case(w)))
}

fn oracle_redact_argv(argv: &[String]) -> Vec<String> {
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
                Some((n, v)) => (n, Some(v)),
                None => (flag, None),
            };
            if oracle_is_secret_flag(name) {
                match value {
                    Some(_) => out.push(format!("--{name}=[REDACTED]")),
                    None => {
                        out.push(arg.clone());
                        hide_next = true;
                    }
                }
                continue;
            }
        }
        out.push(oracle_redact(arg));
    }
    out
}

fn feed_chunked(input: &str, rng: &mut SplitMix64) -> (String, usize) {
    let before = BYTES.load(Relaxed);
    let mut redactor = Redactor::default();
    let mut out = String::new();
    let mut pos = 0usize;
    while pos < input.len() {
        let step = 1 + rng.next_usize(7);
        let mut end = (pos + step).min(input.len());
        while !input.is_char_boundary(end) {
            end += 1;
        }
        redactor.push(black_box(&input[pos..end]), &mut out);
        pos = end;
    }
    out.push_str(&redactor.finish());
    let used = BYTES.load(Relaxed) - before;
    (out, used)
}

fn make_token_body(rng: &mut SplitMix64, len: usize, allow_b64: bool) -> String {
    const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_=.";
    const B64_EXTRA: &[u8] = b"+/";
    let mut s = String::with_capacity(len);
    for _ in 0..len {
        let c = if allow_b64 && rng.next_usize(8) == 0 {
            B64_EXTRA[rng.next_usize(B64_EXTRA.len())]
        } else {
            ALPHABET[rng.next_usize(ALPHABET.len())]
        };
        s.push(c as char);
    }
    s
}

fn run_edge_checks() {
    // Clean lines must take the zero-copy Cow::Borrowed fast path.
    for clean in [
        "",
        "loss 2.5 at step 100",
        "epoch=3 lr=0.0001 throughput=412.7 tok/s",
        "loading weights from /models/llama-3/model.safetensors",
        "{\"status\":\"ok\",\"step\":42,\"mem_mb\":18240}",
        "Unicode log: café 🦀 世界 done",
    ] {
        let res = redact_secrets(clean);
        assert!(
            matches!(res, Cow::Borrowed(_)),
            "clean line allocated unexpectedly: {clean:?}"
        );
        assert_eq!(res.as_ref(), clean);
    }

    // Decoys must remain unchanged.
    for decoy in [
        "shelf_life_days = 30",
        "hf_ alone",
        "the Bearer was here",
        "path /models/hf_cache/x",
        "task-1234567890",
        "disk-usage-report",
        "ask-anything-now",
        "myghp_abcdefghijklmno",
        "BACKIAIOSFODNN7EXAMPLE",
        "myBasic dXNlcjpw+YX/z==",
        "sk-short",
        "sk-ant-1234567",
        "Basic ok",
        "loss=0.123 epoch=4",
    ] {
        assert_eq!(redact_secrets(decoy).as_ref(), decoy, "decoy mutated: {decoy}");
        assert_eq!(oracle_redact(decoy), decoy, "oracle decoy mismatch: {decoy}");
    }

    // Every credential prefix verified at every single split position.
    let cases = [
        ("hf_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789", "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"),
        ("Bearer abc.def-ghi_jkl123", "abc.def-ghi_jkl123"),
        ("bearer zzz.yyy-xxx_www999", "zzz.yyy-xxx_www999"),
        ("Authorization: Basic dXNlcjpw+YX/z==", "dXNlcjpw+YX/z=="),
        ("Authorization: basic YWJjOmRlZitnL2g=", "YWJjOmRlZitnL2g="),
        ("sk-1234567890abcdef", "1234567890abcdef"),
        ("sk-ant-1234567890", "1234567890"),
        ("ghp_abcdefghijklmno", "abcdefghijklmno"),
        ("github_pat_11ABCDEFGH22", "11ABCDEFGH22"),
        ("AKIAIOSFODNN7EXAMPLE", "IOSFODNN7EXAMPLE"),
        ("xoxb-1234567890-abc", "1234567890-abc"),
        ("XBearer 1234567890", "1234567890"),
    ];
    for (input, secret) in cases {
        let expected = oracle_redact(input);
        let whole = redact_secrets(input);
        assert_eq!(whole.as_ref(), expected, "whole mismatch on {input}");
        assert!(!whole.contains(secret), "secret leaked whole: {secret}");
        for (idx, _) in input.char_indices() {
            let mut r = Redactor::default();
            let mut out = String::new();
            r.push(&input[..idx], &mut out);
            r.push(&input[idx..], &mut out);
            out.push_str(&r.finish());
            assert_eq!(out, expected, "split {idx} mismatch on {input}");
            assert!(!out.contains(secret), "secret leaked at split {idx}: {secret}");
        }
    }

    // Secret flag detection checks.
    for flag in [
        "API-KEY",
        "api_keys",
        "HF-TOKEN",
        "client-secret",
        "SECRETS",
        "db_password",
        "PASSWORDS",
        "passwd",
        "auth",
        "Authorization",
        "credential",
        "credentials",
    ] {
        assert!(is_secret_flag(flag), "expected secret flag: {flag}");
    }
    for benign in ["max-tokens", "model", "tokenizer", "keyframe", "author", "batch-size"] {
        assert!(!is_secret_flag(benign), "false positive secret flag: {benign}");
    }
}

#[inline(never)]
fn run_pass(seed: u64) -> usize {
    let mut rng = SplitMix64(seed);
    let mut bytes = 0usize;

    let clean_lines = [
        "step 100 | loss 1.8421 | grad_norm 0.412 | lr 2.0e-4",
        "step 101 | loss 1.8310 | grad_norm 0.398 | lr 1.99e-4",
        "checkpoint saved to /var/lib/pmetal/runs/exp-42/step-100",
        "{\"event\":\"metrics\",\"epoch\":2,\"tokens_per_sec\":1284.3}",
        "eval complete: perplexity=6.41 exact_match=0.734",
        "metal cache warmed: 48 layers ready, unicode check café 🦀",
    ];

    let live_before = LIVE.load(Relaxed);
    {
        // 1. Clean-line zero-copy fast path under load.
        for _ in 0..80 {
            let line = clean_lines[rng.next_usize(clean_lines.len())];
            let before = BYTES.load(Relaxed);
            let res = redact_secrets(black_box(line));
            bytes += BYTES.load(Relaxed) - before;
            assert!(
                matches!(res, Cow::Borrowed(_)),
                "clean line must stay Cow::Borrowed: {line}"
            );
            assert_eq!(res.as_ref(), line);
            black_box(res);
        }

        // 2. Build multi-prefix streams containing secrets + decoys + UTF-8 prose.
        let specs: [(&str, bool); 9] = [
            ("hf_", false),
            ("Bearer ", false),
            ("Basic ", true),
            ("sk-", false),
            ("sk-ant-", false),
            ("ghp_", false),
            ("github_pat_", false),
            ("AKIA", false),
            ("xoxb-", false),
        ];
        for stream_idx in 0..16 {
            let mut stream = String::new();
            let mut secrets: Vec<String> = Vec::new();
            for j in 0..10 {
                let prefix_spec = specs[(stream_idx + j + rng.next_usize(specs.len())) % specs.len()];
                let body_len = 10 + rng.next_usize(26);
                let body = make_token_body(&mut rng, body_len, prefix_spec.1);
                if j % 3 == 0 {
                    stream.push_str("log café ");
                } else if j % 3 == 1 {
                    stream.push_str("hdr=");
                } else {
                    stream.push_str("req: ");
                }
                stream.push_str(prefix_spec.0);
                stream.push_str(&body);
                stream.push_str(if j % 2 == 0 { " ok;\n" } else { ", next=" });
                secrets.push(body);
            }
            // Append a decoy and a short non-secret suffix at the end.
            stream.push_str("myghp_notasecret1234 sk-short tail.");

            let expected = oracle_redact(&stream);

            // Whole-buffer call.
            let before = BYTES.load(Relaxed);
            let whole = redact_secrets(black_box(stream.as_str()));
            bytes += BYTES.load(Relaxed) - before;
            assert_eq!(whole.as_ref(), expected, "whole redact mismatch stream {stream_idx}");
            for secret in &secrets {
                assert!(
                    !whole.contains(secret.as_str()),
                    "leaked secret {secret} in whole stream {stream_idx}"
                );
            }
            black_box(whole);

            // Arbitrary 1..=7 byte chunked streaming call.
            let (chunked, used) = feed_chunked(&stream, &mut rng);
            bytes += used;
            assert_eq!(chunked, expected, "chunked redact mismatch stream {stream_idx}");
            for secret in &secrets {
                assert!(
                    !chunked.contains(secret.as_str()),
                    "leaked secret {secret} in chunked stream {stream_idx}"
                );
            }
            black_box(chunked);
        }

        // 3. Case-insensitive and plural redact_argv workload.
        let tok_hf = format!("hf_{}", make_token_body(&mut rng, 20, false));
        let tok_gh = format!("ghp_{}", make_token_body(&mut rng, 18, false));
        let tok_sk = format!("sk-ant-{}", make_token_body(&mut rng, 16, false));
        let val_api = make_token_body(&mut rng, 16, false);
        let val_keys = format!("{},{}", make_token_body(&mut rng, 10, false), make_token_body(&mut rng, 10, false));
        let val_pw = make_token_body(&mut rng, 14, false);
        let val_cred = make_token_body(&mut rng, 14, false);
        let val_creds = make_token_body(&mut rng, 14, false);

        let argv: Vec<String> = vec![
            "pmetal".into(),
            "serve".into(),
            "--model".into(),
            "qwen-3b".into(),
            "--API-KEY".into(),
            val_api.clone(),
            format!("--HF-TOKEN={tok_hf}"),
            "--api-keys".into(),
            val_keys.clone(),
            "--PASSWORDS".into(),
            val_pw.clone(),
            format!("--credential={val_cred}"),
            "--CREDENTIALS".into(),
            val_creds.clone(),
            "--max-tokens".into(),
            "256".into(),
            "--note".into(),
            format!("tok={tok_gh} key={tok_sk}"),
        ];
        let expected_argv = oracle_redact_argv(&argv);
        let before = BYTES.load(Relaxed);
        let actual_argv = redact_argv(black_box(argv.as_slice()));
        bytes += BYTES.load(Relaxed) - before;
        assert_eq!(actual_argv, expected_argv, "redact_argv mismatch");
        let joined = actual_argv.join(" ");
        for secret in [
            val_api.as_str(),
            &tok_hf[3..],
            val_keys.as_str(),
            val_pw.as_str(),
            val_cred.as_str(),
            val_creds.as_str(),
            &tok_gh[4..],
            &tok_sk[7..],
        ] {
            assert!(!joined.contains(secret), "redact_argv leaked secret {secret}: {joined}");
        }
        black_box(actual_argv);
    }

    let live_after = LIVE.load(Relaxed);
    assert!(
        live_after <= live_before,
        "heap leak detected: live_before={live_before}, live_after={live_after}"
    );
    bytes
}

fn main() {
    run_edge_checks();
    let mut bytes = run_pass(0x51a7_c0de_1234_5678);
    bytes += run_pass(0xd1b5_4a32_d192_ed03);
    println!("{{\"score\":{bytes}}}");
}
