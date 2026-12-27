# Reduce UniPC schedule and coefficient allocations

Edit [the UniPC schedule module](../../crates/pmetal-video/src/unipc_schedule.rs).
It generates rectified-flow sigma and timestep grids and computes the scalar
predictor and corrector coefficients for `UniPCMultistepScheduler`.

From the repository root, use Python 3.11+ and the pinned Rust toolchain.

```sh
python3 challenges/run.py video-unipc-schedule
```

The score counts requested heap bytes, including the full requested size of
each reallocation. Lower is better. The probe excludes oracle work, checks
that live bytes return to their starting value after each pass, and runs two
independent seeded passes.

Preserve exact `f64` numerical parity across orders 1, 2, and 3, flow shifts
`1.0..=12.0`, dynamic shifting, `bh1`/`bh2` kernels, `predict_x0` modes,
small-step Taylor evaluation, zero-width and terminal-zero guards, strict
sigma monotonicity, and fail-closed error handling.

Use the [contributor workflow](../README.md) for a paired AptLLM comparison.
On a Mac, also run `cargo test --locked --profile ci -p pmetal-video`.
