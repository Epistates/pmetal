# Hungarian alignment allocation probe

`hungarian` and `hungarian_max_weight` in `crates/pmetal-merge/src/hungarian.rs`
solve square linear assignment problems used for neuron/head alignment in model
merging, including negative weights, ties, and non-finite penalty handling.

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
The standalone check needs no models, network, GPU, account, or Cargo build.

```sh
python3 -I -B challenges/merge-hungarian-align/check.py
```

AptLLM is an **external CLI** with **zero PMetal manifest dependency** (nothing
is added to `Cargo.toml`, `pyproject.toml`, or `pmetal-gui/package.json`).
Install `@aptllm/cli` per https://github.com/aptllm/aptllm-cli#install,
then run:

```sh
aptllm --challenge merge-hungarian-align guide
aptllm --challenge merge-hungarian-align check
aptllm --challenge merge-hungarian-align baseline
aptllm --challenge merge-hungarian-align compare --base HEAD --dry-run
```

## Metric & oracle

- **Metric**: Requested heap bytes (`min`, lower is better). Counts every
  `alloc` and full `realloc` size across `hungarian` and `hungarian_max_weight`
  over two independent deterministic SplitMix64 rounds spanning `N=0, 1, 4..7`,
  and `N=8, 12, 16, 24, 32, 48, 64` (non-negative, negative, heavy ties,
  planted optima, continuous `f32`, and sparse `NaN`/`±inf` matrices).
- **Anti-cheat**: Asserts zero net live-byte delta after every call, uses
  `std::hint::black_box`, and runs two independent seeded passes.
- **Oracle**: Exact brute-force permutation search for `N<=7`, plus an
  independent `f64` Kuhn-Munkres solver with internal LP dual-feasibility and
  strong-duality checks for larger `N`, enforcing bijections, exact optima, and
  finite selection whenever a finite assignment exists.
