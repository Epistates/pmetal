# Supervisor secret redactor

`crates/pmetal-supervisor/src/redact.rs` provides pure-`std` credential
redaction for whole log lines (`redact_secrets`), chunked output streams
(`Redactor`), and command-line arguments (`redact_argv`, `is_secret_flag`).

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
The standalone check needs no models, network, GPU, account, or Cargo build.

```sh
python3 -I -B challenges/supervisor-secret-redactor/check.py
```

AptLLM is an **external CLI** with **zero PMetal manifest dependency** (nothing
is added to `Cargo.toml`, `pyproject.toml`, or `pmetal-gui/package.json`).
Install the latest `@aptllm/cli` per
https://github.com/aptllm/aptllm-cli#install, then run:

```sh
aptllm --challenge supervisor-secret-redactor guide
aptllm --challenge supervisor-secret-redactor check
aptllm --challenge supervisor-secret-redactor baseline
aptllm --challenge supervisor-secret-redactor compare --base HEAD --dry-run
aptllm --challenge supervisor-secret-redactor compare --base HEAD --repeat 3 --progress
```

## Metric & oracle

- **Metric**: Requested heap bytes (`min`, lower is better). Counts every
  `alloc` and full `realloc` size across zero-copy clean lines, whole-buffer
  and arbitrary 1..=7-byte chunked secret streams (`hf_`, `Bearer `, `bearer `,
  `Basic `, `basic `, `sk-`, `sk-ant-`, `ghp_`, `github_pat_`, `AKIA`,
  `xoxb-`), and case-insensitive/plural `redact_argv` flags over two
  independent deterministic SplitMix64 passes.
- **Anti-cheat**: Asserts `Cow::Borrowed(_)` on clean lines, asserts zero net
  live-byte delta after dropping outputs, uses `std::hint::black_box`, runs two
  independent passes, checks every single-character split position, and asserts
  zero leaked credential substrings across all streams and `argv` flags.
- **Oracle**: An independent whole-string scanner oracle verifies exact output
  parity, decoy preservation, `is_secret_flag` case-insensitivity/plurals, and
  `redact_argv` redaction.

## Optimization ideas

- Replace `pending: String` inside `Redactor` with a fixed inline `[u8; 8]`
  buffer (since `pending` holds at most 7 token bytes before emitting
  `[REDACTED]` or flushing) to eliminate per-stream heap allocations.
- Return a `&'static str` or write into a caller-supplied buffer in
  `Redactor::finish` instead of returning an owned `String` when empty.
- Avoid scanning `text` 11 times in `redact_secrets` by using a fast byte
  dispatch or returning `Cow::Borrowed` without allocating when only false-
  positive prefixes (like `sk-short` or `myghp_`) appear.
- Pre-reserve exact or zero-alloc `Cow::Borrowed` segments in `redact_argv`.
- Keep `cargo test -p pmetal-supervisor --lib` green after edits.
