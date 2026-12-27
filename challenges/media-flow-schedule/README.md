# Flow-matching schedule allocation probe

`calculate_dynamic_shift`, `resolve_effective_shift`, and `build_flow_schedule`
in `crates/pmetal-image/src/flow_schedule.rs` compute Diffusers-compatible
resolution-dependent log-SNR shifts and strictly decreasing Euler sigma /
timestep grids.

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
The standalone check needs no models, network, GPU, account, or Cargo build.

```sh
python3 -I -B challenges/media-flow-schedule/check.py
```

AptLLM is an **external CLI** with **zero PMetal manifest dependency** (nothing
is added to `Cargo.toml`, `pyproject.toml`, or `pmetal-gui/package.json`).
Install `@aptllm/cli` per https://github.com/aptllm/aptllm-cli#install,
then run:

```sh
aptllm --challenge media-flow-schedule guide
aptllm --challenge media-flow-schedule check
aptllm --challenge media-flow-schedule baseline
aptllm --challenge media-flow-schedule compare --base HEAD --dry-run
```

## Metric & oracle

- **Metric**: Requested heap bytes (`min`, lower is better). Counts every
  `alloc` and full `realloc` size across `calculate_dynamic_shift`,
  `resolve_effective_shift`, and `build_flow_schedule` over two independent
  SplitMix64 passes spanning step counts `1..=500`, training timestep counts
  `100, 1000, 2000`, static shifts, and dynamic resolution shifts.
- **Anti-cheat**: Asserts zero net live-byte delta after dropping schedules,
  uses `std::hint::black_box`, and runs two independent seeded passes.
- **Oracle**: An independent `f64` analytical reference checks exact `mu`,
  effective shift, per-step `sigmas` and `timesteps`, exact terminal `0.0`,
  initial `1.0`, strict monotonicity, finiteness, and fail-closed error
  variants (`ZeroInferenceSteps`, `InvalidShift`, `AllocationFailed`).
