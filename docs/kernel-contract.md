# PMetal Kernel Contract (5-Gate Planted-Control Verification)

Every custom Metal kernel or tensor-runtime operator added to `pmetal-runtime` must satisfy the **5-gate planted-control contract** before it can be promoted onto a hot path.

The automated harness lives in [`crates/pmetal-runtime/tests/kernel_contract.rs`](../crates/pmetal-runtime/tests/kernel_contract.rs).

## The Five Gates

| Gate | Name | Requirement | Failure Action |
|------|------|-------------|----------------|
| **1** | **Finiteness** | Outputs contain zero `NaN`, `+Inf`, or `-Inf` values for well-conditioned inputs across representative magnitudes and dtypes (`F32`, `F16`, `BF16`). | Hard fail; block merge. |
| **2** | **Reference parity** | Output matches an independent FP64 host reference within declared tolerances (`atol`, `rtol`) appropriate to the precision tier (e.g. `1e-5` for FP32 FWHT / RMSNorm, `1e-3` for FP16/BF16 projections). | Hard fail; log max abs/rel error & worst index. |
| **3** | **Shape & stride edge cases** | Covers non-contiguous slices/transposes, odd/prime batch sizes, single-element/minimum valid widths, and boundary multiples (e.g., FWHT block sizes `32`, `64`, `128`; RoPE odd/offset positions). Invalid shapes must return explicit errors rather than silently reading out of bounds. | Hard fail; reject silent truncation or OOB reads. |
| **4** | **Determinism** | Repeated evaluations with identical inputs and seeds produce bit-exact identical outputs (or explicitly declared tolerance if an atomic reduction is documented as non-associative; default is **0 ULPs**). | Hard fail; investigate race/uninitialized threadgroup SRAM. |
| **5** | **Planted-fault sensitivity** | The verification harness itself must prove it is *not vacuous* by detecting **all four planted faults**: (a) injected `NaN`, (b) sign flip (`-y`), (c) off-by-one stride/index shift, and (d) stale additive bias (`+bias`). If any planted fault passes Gates 1–4, the test harness fails. | Hard fail; strengthen assertions/inputs. |

## Precision Tier Defaults

| Dtype | Typical `atol` | Typical `rtol` |
|-------|----------------|----------------|
| `F32` | `1e-5` | `1e-5` |
| `F16` | `5e-3` | `5e-3` |
| `BF16` | `2e-2` | `2e-2` |

Tighter tolerances are preferred whenever a kernel accumulates in FP32 and emits FP32.

## Why Planted-Control Sensitivity Matters

Standard unit tests routinely suffer from false confidence:
- Zero-initialized tensors hide sign flips and stride errors.
- Constant/uniform tensors hide off-by-one indexing bugs.
- Unchecked `abs_diff <= tol` comparisons can silently return `false` for `NaN` in some idioms if negated carelessly (`!(err > tol)` passes on `NaN`!).
- Symmetric inputs mask stale additive bias in one direction.

Gate 5 forces every kernel test harness to generate asymmetric, non-zero, non-constant inputs and prove that **each** of the four injected fault classes trips a specific gate failure:

1. **Injected `NaN`** → caught by Gate 1 (finiteness).
2. **Sign flip** → caught by Gate 2 (reference parity).
3. **Off-by-one stride** → caught by Gate 2 (reference parity) & Gate 3 (stride sensitivity).
4. **Stale bias** → caught by Gate 2 (reference parity).

## Running the Kernel Contract Tests

The harness is registered in `crates/pmetal-runtime/Cargo.toml` and verifies
`hadamard_transform`, `Rotary` inverse frequencies, and `exlr8_kernel`
dequant/GEMV/matmul against FP64 host references:

```bash
cargo test -p pmetal-runtime --test kernel_contract
```
