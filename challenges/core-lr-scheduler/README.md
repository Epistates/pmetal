# Compute learning rate schedules with less IR work

Edit [the LR math module](../../crates/pmetal-core/src/lr_math.rs).
It computes `lr_at_step` and `warmup_steps_for_ratio` across all 6 schedule
families (`Constant`, `Linear`, `Cosine`, `CosineWithRestarts`, `Polynomial`,
and `Wsd` with `Linear`, `Cosine`, and `OneMinusSqrt` decay curves).

From the repository root, use Python 3.11+ and the pinned Rust toolchain.

```sh
python3 -I -B challenges/run.py core-lr-scheduler
```

The score counts reachable LLVM IR work units across the C-ABI entrypoints for
`lr_at_step` and `warmup_steps_for_ratio` (excluding `llvm.lifetime.*` and
`llvm.dbg.*`, and assigning fixed costs to non-trivial math intrinsics such as
`pow`, `cos`, `sqrt`, `ceil`, and `fmod`). Lower is better. The probe checks
zero heap allocations and exact `f64` parity (`<= 1e-12`) against an
independent analytical reference oracle across two deterministic passes.

Try simplifying redundant branches, factoring shared interpolation arithmetic,
or avoiding expensive transcendental calls where an exact equivalent exists.
Preserve all 6 schedules, all 3 WSD decay styles, `step == 0`,
`warmup_steps == 0`, `warmup_steps >= total_steps`, `step >= total_steps`,
`total_steps == 0`, restart counts `0..=8`, and fractional or negative
polynomial powers.

Use the [contributor workflow](../README.md) for a paired AptLLM comparison.
On a Mac, also run `cargo test --locked --profile ci -p pmetal-core`.
