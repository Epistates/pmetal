# Build TurboQuant Beta codebooks with less allocation

Edit [the Beta codebook builder](../../crates/pmetal-runtime/src/turboquant/codebook.rs).
It solves the Lloyd-Max quantizer for the Beta coordinate density
`f(x) ∝ (1 - x²)^((dim - 3) / 2)` used by TurboQuant rotations.

From the repository root, use Python 3.11+ and the pinned Rust toolchain.

```sh
python3 challenges/run.py runtime-turboquant-codebook
```

The score counts requested heap bytes, including the full requested size of
each reallocation, across two independent calls to `build_beta_codebook` for
each representative `(dim, bits)` pair. Lower is better. The probe computes its
independent reference codebooks before counting and checks that live heap
bytes return to their starting value after each call.

Try reducing intermediate quadrature and iteration allocations without
weakening accuracy or determinism. Preserve exact length (`1 << bits`),
finiteness, `[-1.0, 1.0]` bounds, strict monotonicity, exact symmetry,
parity with the independent reference centroids, and the Lloyd-Max fixed-point
residual limit. The two runs per pair must request the same number of bytes, so
hidden static caching inside `build_beta_codebook` is rejected.

Use the [contributor workflow](../README.md) for a paired AptLLM comparison.
On a Mac, also run `cargo test --locked --profile ci -p pmetal-runtime`.
