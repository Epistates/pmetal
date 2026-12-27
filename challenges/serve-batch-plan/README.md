# Plan continuous batches with less allocation

Edit [the batch planner core](../../crates/pmetal-serve/src/batch_plan.rs).
It manages the slot pool, bounded pending queue, KV block-budget reservation
(sum and padded-row modes), overtake-barrier admission, and chunked
prefill/decode step planning for `ContinuousBatcher`.

From the repository root, use Python 3.11+ and the pinned Rust toolchain.

```sh
python3 challenges/run.py serve-batch-plan
```

The score counts requested heap bytes across two independent deterministic
high-churn traces covering enqueue, prefix-cache depth, overtake barriers,
chunked prefill, decode, cancel, and retire. Lower is better. The probe
compares every step and retired slot against an independent reference oracle
and checks that live bytes return to their starting value after each run.

Try reducing intermediate allocations in admission, step planning, decoding,
and retirement. Preserve zero KV-block over-commit, the exact `max_overtakes`
barrier, at-most-one prefilling slot, single-chunk `prefill_step_size == 0`,
prefix-depth chunk shrinking, cancel/decode ordering, and all `Slot` lifecycle
transitions.

Use the [contributor workflow](../README.md) for a paired AptLLM comparison.
On a Mac, also run `cargo test --locked --profile ci -p pmetal-serve`.
