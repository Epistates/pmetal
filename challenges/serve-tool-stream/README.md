# Tool-call stream scanner

`ToolScanner` in `crates/pmetal-serve/src/tool_stream.rs` is the framing half
of `ToolStream` (`crates/pmetal-serve/src/tools.rs`): it cuts a model's reply
into plain text, raw tool-call blocks, and (Llama 3) a whole-reply bare-JSON
candidate as the text arrives, holding back only what is still undecided. The
same file holds `ToolFormat` with its start/end markers and
`ToolFormat::detect_source` (format detection from a chat template's Jinja).
It is pure `std`; JSON parsing, schema coercion and self-healing stay in
`tools.rs`.

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
The standalone check needs no models, network, GPU, account, or Cargo build.

```sh
python3 -I -B challenges/serve-tool-stream/check.py
```

AptLLM is an **external CLI** with **zero PMetal manifest dependency** (nothing
is added to `Cargo.toml`, `pyproject.toml`, or `pmetal-gui/package.json`).
Install the latest `@aptllm/cli` per
https://github.com/aptllm/aptllm-cli#install, then run:

```sh
aptllm --challenge serve-tool-stream guide
aptllm --challenge serve-tool-stream check
aptllm --challenge serve-tool-stream baseline
aptllm --challenge serve-tool-stream compare --base HEAD --dry-run
aptllm --challenge serve-tool-stream compare --base HEAD --repeat 3 --progress
```

## Metric & oracle

- **Metric**: Requested heap bytes (`min`, lower is better) across
  `ToolScanner::new`, `mark_started`, `push`, `finish`, drop, and
  `ToolFormat::detect_source`, over all seven formats (Hermes, QwenXml,
  Llama3, Mistral, Gemma4, Harmony, Inkling2), each reply fed at 1-, 2-, 3-,
  7-, 19-byte and random 1..=19-byte chunks snapped to UTF-8 char boundaries.
- **Corpus**: handcrafted cases plus deterministic SplitMix64 regimes: Unicode
  prose, dense false-start markers and stray end markers, calls between text,
  back-to-back calls with whitespace and nested start markers, unterminated
  blocks (with partial end markers), partial start markers at the end,
  leading-whitespace JSON (bare calls for Llama 3), and empty/whitespace-only
  replies.
- **Anti-cheat**: Single-threaded `#[global_allocator]` counts `alloc`,
  `alloc_zeroed` and full `realloc` sizes, asserts zero net live-byte delta
  after dropping each scanner, uses `std::hint::black_box`, runs two
  consecutive identical passes that must request exactly the same bytes, and
  interleaves pairs of scanners to check instance isolation. Segments are
  recorded into storage reserved before measurement, so only the scanner's
  own allocations count.
- **Oracle**: An independent whole-string reference scanner (its own marker
  table and byte search) gives, for every prefix the scanner has seen, the
  exact merged sequence of text, block and bare segments it must have emitted
  so far, and the final sequence after `finish`; `start`/`end`/`bare_json`
  and `detect_source` are checked against independent tables.
