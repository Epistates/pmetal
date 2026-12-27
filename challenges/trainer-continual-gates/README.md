# Evaluate continual guard KL and regression gates with less allocation

Edit [the continual guard math module](../../crates/pmetal-trainer/src/continual_guard/gates_math.rs).
It computes max-shifted `f64` log-sum-exp, forward KL divergence between base
and edited logit vectors, off-subject firing/KL audit summaries, and anchor
regression gate checks with zero external crate dependencies.

From the repository root, use Python 3.11+ and the pinned Rust toolchain.

```sh
python3 challenges/run.py trainer-continual-gates
```

The score counts requested heap bytes, including the full requested size of
each reallocation. Lower is better. The probe prepares probe IDs and logit
fixtures before counting and checks results against an independent `f64`
reference oracle across extreme logit magnitudes (`[-1000, 1000]`), NaN/Inf
fail-closed handling, empty/mismatched slices, and exact threshold boundaries.
It checks that live bytes return to their starting value after each round.

Try eliminating unnecessary heap allocations in fail-closed error reporting
while keeping valid-path work allocation-free. Preserve max-shift numerical
stability, strict `>` gate threshold semantics, negative drift clamping,
minimum probe enforcement, and exact error categories for invalid metrics and
gate rejections.

Use the [contributor workflow](../README.md) for a paired AptLLM comparison.
On a Mac, also run `cargo test --locked --profile ci -p pmetal-trainer`.
