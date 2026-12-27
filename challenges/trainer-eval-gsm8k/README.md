# Parse and match GSM8K answers with less allocation

Edit [the GSM8K parser](../../crates/pmetal-trainer/src/eval/gsm8k_parse.rs).
It extracts strict (`#### <num>`) and flexible (last number) answers, normalizes
predictions and references for exact match, and truncates generations at stop
sequences without depending on `regex`.

From the repository root, use Python 3.11+ and the pinned Rust toolchain.

```sh
python3 challenges/run.py trainer-eval-gsm8k
```

The score counts requested heap bytes, including the full requested size of
each reallocation. Lower is better. The probe precomputes oracle answers and
reserves its result vector before counting. It checks that live bytes return to
their starting value after each round.

Try eliminating unnecessary intermediate `String` allocations in `normalize`
and keeping extraction lean. Preserve exact regex semantics: strict matches
the first `#### (-?[0-9.,]+)`, flexible matches the last
`(-?[$0-9.,]{2,})|(-?[0-9]+)` with leftmost-first priority and greedy
matching, normalization removes `,`, then `$`, then `(?s).*#### `, then a
single trailing `.`, then calls Unicode `to_lowercase()`, and `truncate_at`
cuts at the first non-empty stop string.

Use the [contributor workflow](../README.md) for a paired AptLLM comparison.
On a Mac, also run `cargo test --locked --profile ci -p pmetal-trainer`.
