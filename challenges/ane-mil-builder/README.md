# ANE MIL 1.3 program builder

`MilProgram` in `crates/pmetal-metal/src/ane/mil.rs` constructs MIL 1.3 text
programs compiled by the Apple Neural Engine runtime.

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
The standalone check needs no models, network, GPU, account, or Cargo build.

```sh
python3 -I -B challenges/ane-mil-builder/check.py
```

AptLLM is an **external CLI** with **zero PMetal manifest dependency** (nothing
is added to `Cargo.toml`, `pyproject.toml`, or `pmetal-gui/package.json`).
Install the latest `@aptllm/cli` per
https://github.com/aptllm/aptllm-cli#install, then run:

```sh
aptllm --challenge ane-mil-builder guide
aptllm --challenge ane-mil-builder check
aptllm --challenge ane-mil-builder baseline
aptllm --challenge ane-mil-builder compare --base HEAD --dry-run
aptllm --challenge ane-mil-builder compare --base HEAD --repeat 3 --progress
```

## Metric & oracle

- **Metric**: Requested heap bytes (`min`, lower is better). Counts every
  `alloc` and full `realloc` size across `MilProgram::new`, `new_fp32`,
  `with_inputs`, all emit helpers (`conv`, `mul`, `add`, `sub`, `pow`, `unary`,
  `binary`, `reduce`, `reduce_sum`, `reduce_argmax_i32`, `reshape`, `transpose`,
  `matmul`, `softmax`, `sigmoid`, `concat`, `slice_by_size`, `cast`,
  `weight_const`, `int8_weight_const`, `lut_weight_const`, scalar/tensor consts,
  `raw`), `next_var`, `finalize`, and `finalize_multi` across two independent
  SplitMix64 passes.
- **Anti-cheat**: Asserts zero net live-byte delta after dropping outputs, uses
  `std::hint::black_box`, and runs two independent seeds/dimensions.
- **Oracle**: An independent reference formatter checks exact byte-for-byte MIL
  1.3 output text (header, double-brace dicts, shapes, attributes, variable
  numbering, `BLOBFILE(..., offset=uint64(64))`, single/multi outputs).

## Optimization ideas

- Write shapes directly into `self.text` via a `Display` adapter (`write_shape`)
  instead of allocating `Vec<String>` + `join(", ")` + `format!("[{}]")` in
  `format_shape` on every single emitted op (currently 6+ heap allocations per
  line).
- Stream `emit_int32_1d`, `emit_concat`, `with_inputs`, and `finalize_multi`
  directly into `self.text` with loops instead of `Vec<String>` / `.join(...)`.
- Reduce over-eager initial `String::with_capacity` reservations (`65536` in
  `with_inputs`, `16384` in `new_fp32`, `8192` in `new`) when smaller graphs
  are common, sizing to fit typical kernels without wasting capacity.
- Avoid redundant allocations in `emit_int8_weight_const` and
  `emit_lut_weight_const` (which currently format multiple shapes per call).
- Keep `cargo test -p pmetal-metal --lib ane::mil` green after edits.
