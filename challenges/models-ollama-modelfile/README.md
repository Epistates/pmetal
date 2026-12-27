# Build and parse Ollama Modelfiles with less allocation

Edit [the Modelfile module](../../crates/pmetal-models/src/ollama.rs). It
builds Modelfiles from `ModelfileBuilder`, quotes free text and one-line
values, refuses values Ollama's parser would alter, and reads Modelfiles back
with a port of Ollama's own parser state machine.

From the repository root, use Python 3.11+ and the pinned Rust toolchain.

```sh
python3 challenges/run.py models-ollama-modelfile
```

The module derives `thiserror::Error`, which the offline checker cannot
fetch. [`thiserror_shim.rs`](thiserror_shim.rs) is a small std-only stand-in
for that derive: `check.py` compiles it with `rustc`, then builds the probe
against the unmodified module. Leave the shim, probe and checker unchanged.

The score counts requested heap bytes, including the full requested size of
each reallocation, inside calls to the module only. Lower is better. Two
independent passes, each with a different deterministic PRNG stream, drive 360+
generated builders per pass and a mix of hand-picked cases: typed and custom
parameters (including NaN and infinite floats), empty, padded, multi-line,
quote-bearing, Unicode and 6 KB values, the shipped chat templates, `"""` and
invisible code points that must be refused, and a missing `FROM`.

Every built file is compared byte for byte with an independent oracle and must
parse back to exactly the instructions it was built from. A table of
hand-written Modelfiles (comments, BOM, CRLF, case-insensitive instructions,
multi-line values) pins parser results and error messages with line numbers,
and generated Modelfiles plus PRNG-corrupted copies check parser invariants
and repeatability. Each pass must end with zero net live bytes.

Preserve the Modelfile text, quoting rules, error variants and messages, the
parser's results and line numbers, and zero `unsafe` code.

Use the [contributor workflow](../README.md) for a paired AptLLM comparison.
On a Mac, also run `cargo test --locked --profile ci -p pmetal-models --lib ollama`.
