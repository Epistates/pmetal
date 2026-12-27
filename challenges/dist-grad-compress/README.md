# Compress gradients with less allocation

Edit [the gradient compression codec](../../crates/pmetal-distributed/src/compress_codec.rs).
It implements pure-`std` IEEE-754 `f16`/`bf16` conversions, TopK/Random/FP16/BF16/INT8/OneBit
compression and additive decompression, and error-feedback residual updates.

From the repository root, use Python 3.11+ and the pinned Rust toolchain.

```sh
python3 challenges/run.py dist-grad-compress
```

The score counts requested heap bytes across two independent deterministic
passes covering all six compression strategies and multi-step error feedback.
Lower is better. The probe verifies every output bit against an independent
reference oracle, checks error-feedback sum conservation, and verifies that
live bytes return to their starting value after each pass.

Try eliminating unnecessary temporary vectors in error-feedback updates,
pre-sizing sparse outputs, and avoiding redundant scans. Preserve bit-exact
`f16`/`bf16` round-to-nearest-even conversion, NaN/Inf propagation (including
poisoned INT8/OneBit scales), empty/zero handling, sparse tie-breaking, and
error-feedback conservation.

Use the [contributor workflow](../README.md) for a paired AptLLM comparison.
On a Mac, also run `cargo test --locked --profile ci -p pmetal-distributed`.
