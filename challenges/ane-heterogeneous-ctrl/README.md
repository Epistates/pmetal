# ANE heterogeneous draft controller

`AdaptiveDraftController` in `crates/pmetal-metal/src/ane/heterogeneous.rs`
adapts the speculative draft horizon `k` for heterogeneous GPU-target +
ANE-draft execution based on rolling acceptance rates and draft/verify
latencies.

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
The standalone check needs no models, network, GPU, account, or Cargo build.

```sh
python3 -I -B challenges/ane-heterogeneous-ctrl/check.py
```

AptLLM is an **external CLI** with **zero PMetal manifest dependency** (nothing
is added to `Cargo.toml`, `pyproject.toml`, or `pmetal-gui/package.json`).
Install the latest `@aptllm/cli` per
https://github.com/aptllm/aptllm-cli#install, then run:

```sh
aptllm --challenge ane-heterogeneous-ctrl guide
aptllm --challenge ane-heterogeneous-ctrl check
aptllm --challenge ane-heterogeneous-ctrl baseline
aptllm --challenge ane-heterogeneous-ctrl compare --base HEAD --dry-run
aptllm --challenge ane-heterogeneous-ctrl compare --base HEAD --repeat 3 --progress
```

## Metric & oracle

- **Metric**: Simulated wall-clock microseconds (`min`, lower is better) to emit
  a fixed target token count across four deterministic acceptance regimes
  (`steady-high`, `sudden-drop`, `bursty`, `alternating` including high draft
  overhead) over two independent SplitMix64 rounds.
- **Anti-cheat**: Single-threaded `#[global_allocator]` enforces **zero heap
  allocations** and zero live-byte leaks, uses `std::hint::black_box`, runs two
  independent deterministic seeds, and precomputes prefix-consistent acceptance
  streaks independent of the controller's chosen `k`.
- **Oracle**: Verifies `min_k <= k <= max_k`, `accepted <= drafted`, exact
  `HeterogeneousSummary` counters/latencies/rates, config sanitization,
  `drafted == 0` safety, directional grow/shrink behavior, and high
  draft-overhead capping.
