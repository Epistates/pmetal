# pmetal-merge

Merge model checkpoints and fuse LoRA adapters into standalone weights on Apple Silicon.

## Overview

The merge pipeline processes weights tensor by tensor to limit peak memory use. For checkpoint merging, select a strategy and source weights. For adapter fusion, use the matching base revision and verify that every target projection resolves to a checkpoint tensor.

It computes on `pmetal-runtime` arrays and needs only `pmetal-hub` (plus proc-macro
`pmetal-core-derive`) from the workspace. `pmetal-trainer` uses its checkpoint
helpers for full-parameter fine-tuning (including ANE), and the `pmetal` CLI
exposes it as `pmetal merge` and `pmetal fuse`.

## Merge Methods

| Method | Description | Reference |
|--------|-------------|-----------|
| **Linear** | Weighted averaging (model soups) | Wortsman et al., 2022 |
| **SLERP** | Spherical interpolation of two models, per-layer `t` | Shoemake, 1985 |
| **Multi-SLERP** | Weighted Karcher mean on the sphere for 3+ models | |
| **Task Arithmetic** | Weighted sum of task vectors; negative weights subtract a skill | Ilharco et al., 2023 |
| **TIES** | Trim, elect the sign by mass, disjoint mean | Yadav et al., 2023 |
| **DARE (TIES / Linear)** | Random drop and rescale, then TIES or a weighted sum | Yu et al., 2024 |
| **DELLA (TIES / Linear)** | Magnitude-ranked drop and rescale | Deep et al., 2024 |
| **Breadcrumbs** | Masks the smallest entries and the largest outliers | Davari and Belilovsky, 2024 |
| **Consensus** | TALL masks keep only coordinates several tasks claim | Wang et al., 2024 |
| **Model Stock** | Interpolates toward the pre-trained weights by task-vector angle | Jang et al., 2024 |
| **Fisher** | Fisher-weighted averaging from precomputed diagonal Fisher | Matena and Raffel, 2022 |
| **RegMean** | Closed-form merge from precomputed Gram matrices | Jin et al., 2023 |
| **RAM / RAM+** | Unique vs shared update handling for RL-trained agents | arXiv:2601.13572 |
| **Nearswap** | Per-parameter selection of the value nearest the base | |
| **Passthrough** | Layer stacking (frankenmerges) with `slices` | |

## Features

- **Streaming**: checkpoints are memory-mapped and one tensor is merged at a time, in f32
  and written in the target dtype; peak memory is a few tensors, not the models
- **Atomic, indexed output**: shards are written to scratch names and renamed into place with
  a `model.safetensors.index.json`; an interrupted merge leaves no torn model
- **Frankenmerges**: `slices` stack layer ranges of several models, with `config.json` updated
- **Per-tensor parameters**: `weight`, `density`, `t` and `lambda` take `filter` lists
  (`self_attn` vs `mlp`) and layer gradients (`t: [0, 0.5, 1]`)
- **Reproducible**: DARE and DELLA masks are keyed by `seed`, tensor name and model
- **FP8 checkpoints**: E4M3 weights with block-wise `weight_scale_inv` are dequantized on load
- **Vocabulary mismatches**: `vocab_mismatch: truncate | extend` reconciles embedding/head rows
- **MoE expert alignment (`moe_align` + `hungarian`)**: Hungarian-algorithm expert permutation matching (`align_experts`, `align_experts_sliced`) for both per-expert tensors and stacked 3D `gate_up_proj` / `switch_mlp` tensors (`permute_stacked_expert_tensor`, `permute_router_tensor`)
- **RegMean stability**: f64 Cholesky solve with scale-invariant Tikhonov ridge regularization (`RegMeanMerge::with_ridge`, `with_alpha`, `with_fallback_to_mean`)
- **LoRA fusing & f64 streaming merge (`lora_merge`)**: PEFT and `pmetal train` adapters, rsLoRA, DoRA, `alpha_pattern`, `fan_in_fan_out` (rejects `modules_to_save`), tiled `streaming_lora_merge` / `AccurateMergeConfig::with_low_memory(tile_size)`, and RMS-gated requantization (`QuantRefitConfig`, `quantize_refit_with_rms_gate`)

## Installation

```toml
[dependencies]
pmetal-merge = "0.14"
```

## Usage

### A merge, end to end

This offline integration example creates two checkpoints in a temporary directory and runs a merge with `MergeBuilder`. To merge existing checkpoints, supply model directories or Hugging Face repository IDs.

```rust
use std::collections::HashMap;
use std::path::Path;

use pmetal_merge::{MergeBuilder, MergeMethodConfig, SafetensorsLoader, TensorLoader};
use safetensors::{Dtype, tensor::TensorView};

fn write_model(dir: &Path, weights: [f32; 4]) {
    std::fs::create_dir_all(dir).unwrap();
    let bytes: Vec<u8> = weights.iter().flat_map(|v| v.to_le_bytes()).collect();
    let view = TensorView::new(Dtype::F32, vec![1, 4], &bytes).unwrap();
    let file = safetensors::serialize(HashMap::from([("w", view)]), None).unwrap();
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type": "test", "hidden_size": 4}"#).unwrap();
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let work = tempfile::tempdir()?;
    let (a, b) = (work.path().join("a"), work.path().join("b"));
    write_model(&a, [0.0, 2.0, 4.0, 6.0]);
    write_model(&b, [2.0, 4.0, 6.0, 8.0]);

    let merged = MergeBuilder::new()
        .method(MergeMethodConfig::Linear)
        .add_model(a.to_string_lossy())
        .add_model(b.to_string_lossy())
        .output(work.path().join("merged"))
        .dtype("float32")
        .run()?;

    let mut w = SafetensorsLoader::new(&merged)?.load_tensor("w")?;
    assert_eq!(w.to_f32_vec(4).unwrap(), [1.0, 3.0, 5.0, 7.0]);
    Ok(())
}
```

### Linear Merge

```rust,no_run
use std::path::PathBuf;

use pmetal_merge::{
    MergeConfig, MergeMethodConfig, MergeParameters, ModelConfig, ParameterSetting, run_merge,
};

fn weighted(path: &str, weight: f32) -> ModelConfig {
    ModelConfig {
        model: path.to_string(),
        parameters: MergeParameters::builder()
            .weight(ParameterSetting::Scalar(weight))
            .build(),
    }
}

fn linear() -> Result<(), Box<dyn std::error::Error>> {
    let config = MergeConfig::builder()
        .merge_method(MergeMethodConfig::Linear)
        .models(vec![weighted("model_a", 0.7), weighted("model_b", 0.3)])
        .output_path(PathBuf::from("merged_model"))
        .build();

    run_merge(&config)?;
    Ok(())
}
```

### SLERP & TIES Configuration

Method-specific knobs (`t`, `density`, `epsilon`, `gamma`, `lambda`) live in `MergeParameters`,
either globally or per model; task-vector methods (`Ties`, `Dare*`, `Della*`, `Breadcrumbs`,
`Consensus`, `TaskArithmetic`, `ModelStock`) take a `base_model`.

```rust,no_run
use std::path::PathBuf;

use pmetal_merge::{
    MergeConfig, MergeMethodConfig, MergeParameters, ModelConfig, ParameterSetting,
};

fn entry(path: &str) -> ModelConfig {
    ModelConfig { model: path.to_string(), parameters: MergeParameters::default() }
}

fn build_configs() -> (MergeConfig, MergeConfig) {
    let slerp = MergeConfig::builder()
        .merge_method(MergeMethodConfig::Slerp)
        .models(vec![entry("model_a"), entry("model_b")])
        .parameters(MergeParameters::builder().t(ParameterSetting::Scalar(0.5)).build())
        .output_path(PathBuf::from("merged_slerp"))
        .build();

    let ties = MergeConfig::builder()
        .merge_method(MergeMethodConfig::Ties)
        .models(vec![entry("task_a"), entry("task_b"), entry("task_c")])
        .base_model("base_model")
        .parameters(MergeParameters::builder().density(ParameterSetting::Scalar(0.5)).build())
        .output_path(PathBuf::from("merged_ties"))
        .build();
    (slerp, ties)
}
```

## Method Notes

- **Linear**: weighted average `Σ wᵢ·mᵢ / Σ wᵢ` (`normalize: false` skips division).
- **SLERP / Multi-SLERP**: geodesic interpolation along the sphere (`t` scalar, filtered, or layer-anchored); Multi-SLERP computes a weighted Karcher mean for 3+ models.
- **Task Arithmetic**: `base + λ·Σ wᵢ·(mᵢ − base)`.
- **TIES / DARE / DELLA**: trim (magnitude, random `1 − density`, or magnitude-ranked drop+rescale), optional sign election by total mass, disjoint mean, scaled by `λ`.
- **Breadcrumbs**: masks smallest `1 − density` and largest `γ` outliers without rescaling (`with_ties()` adds sign election).
- **Consensus (TALL)**: keeps coordinates claimed by ≥ `min_tasks` tasks (`|τₜ| ≥ tall_lambda·|τ_MTL − τₜ|`).
- **Model Stock**: `base + t·(mean(mᵢ) − base)` with `t = N·cosθ / (1 + (N−1)·cosθ)`.
- **Fisher / RegMean**: diagonal-Fisher weighting or closed-form Gram-matrix merge (library/YAML-only).
- **RAM / RAM+ / Nearswap / Passthrough**: unique-vs-shared RL update merging, nearest-to-base selection, and frankenmerge layer stacking (`slices`).

## Modules

| Module | Description |
|--------|-------------|
| `methods` | All merge strategy implementations (17 CLI/spec + Fisher & RegMean) |
| `lora_merge` | LoRA adapter folding, `streaming_lora_merge`, `AccurateMergeConfig`, `QuantRefitConfig` |
| `moe_align`, `hungarian` | Hungarian-algorithm expert permutation alignment for MoE merges (`hungarian`, `hungarian_max_weight`) |
| `sanity` | NaN/inf checks on merged tensors |
| *(re-exported)* | Configuration types (`MergeConfig`, `MergeBuilder`, `MergeMethodConfig`), sign election/disjoint merge, memory-mapped model loader and sharded writer (`SafetensorsLoader`), and sparsifiers (`sparsify_by_magnitude`, `dare_sparsify`, `della_sparsify`) |

## Feature flags

None.

## Requirements

- Rust 1.95 or later
- macOS 14 or later on Apple Silicon (merging computes on `pmetal-runtime` arrays)

## License

MIT OR Apache-2.0
