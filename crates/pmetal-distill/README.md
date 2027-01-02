# pmetal-distill

Knowledge distillation losses for training on Apple Silicon.

## Overview

This crate provides knowledge distillation utilities for training smaller student models to mimic larger teacher models. Every loss is an expression over `pmetal-runtime` arrays, so it runs on the GPU and the student is trained by differentiating it. The teacher is always a constant: no loss sends gradient into it.

`pmetal-trainer` builds its distillation trainers on it (`DistillationTrainer`, the RLKD and cross-vocabulary paths), and the `pmetal` CLI exposes them as `pmetal distill`. At runtime it depends only on `pmetal-runtime` from the workspace (plus proc-macro `pmetal-core-derive`).

## Installation

```toml
[dependencies]
pmetal-distill = "0.14"
```

## Loss Functions

| Loss | Description |
|------|-------------|
| **KL Divergence** | Forward or reverse KL at temperature `T` (Hinton et al., 2015) |
| **Jensen-Shannon** | Symmetric divergence |
| **Generalized JSD** (`JsdSkewedLoss`) | `JSD(β)` of GKD (Agarwal et al., 2024); `β = 0` / `1` are forward / reverse KL |
| **Skew KL** (`SkewKlLoss`) | DistiLLM's `KL(T ‖ αT + (1-α)S)` and its reverse (Ko et al., 2024) |
| **Soft Cross-Entropy** (`SoftCrossEntropyLoss`) | Temperature-scaled CE |
| **Logit MSE** (`MseLoss`) | Mean squared error directly on raw logits |
| **Sampled Token KL** (`SampledTokenKl`) | Random-Sampling KD over sampled offline teacher token targets |
| **Universal Logit** (`UniversalLogitLoss`) | ULD (Boizard et al., 2024): L1 between sorted distributions, for teachers and students with different tokenizers |
| **GKD** (`GkdLoss`) | On-policy distillation with a chosen divergence (Agarwal et al., 2024) |
| **Sparse KL** (`SparseKlLoss`) | Forward KL against a top-k teacher read from an offline cache, without a dense teacher |
| **Hidden State MSE / Cosine / L1** | Layer alignment, with a token mask |

`Distiller::compute_loss` multiplies the soft loss by `T²`, as in Hinton et
al. (2015), so its gradient keeps the same scale as temperature changes;
`UniversalLogitLoss` overrides `temperature_scale(T) = T` (linear), and losses
that never soften a distribution (such as logit MSE) opt out.

## Features

- **Memory-bounded chunked losses (`losses::chunked`)**: `chunked_kl_loss`, `chunked_jsd_loss`, and `chunked_taid_loss` (`DEFAULT_CHUNK_TOKENS = 256`) compute exact f32 divergences in `O(chunk_tokens * V)` memory instead of materializing full `[B, S, V]` buffers on 128K–262K vocabularies
- **TAID**: Temporally Adaptive Interpolated Distillation (Shing et al., ICLR 2025) — `TaidDistiller` with `TaidConfig::with_temperature` and serializable `TaidState` (`state()` / `restore_state()`); `Distiller::new_stateless` rejects stateful `LossType::Taid` at construction
- **Offline Distillation & Sharded Mmap Cache**: top-k, sampled, int8, or int4 teacher logits cached per sequence (`LogitCache`, `LogitCompressor`) plus sharded mmap storage (`ShardedLogitCacheWriter` / `ShardedLogitCacheReader`, `shard_XXXXXX.pmcache`, IEEE CRC-32 checksums, exclusive writer lock, 512 MiB default shard limit) and `TeacherInputs` provenance verification (`bind_inputs`, `verify_inputs`, `validate_encoding`)
- **Cross-Vocabulary Distillation**: top-k id alignment (`align_vocab_truncate`) for shared tokenizers or `UniversalLogitLoss` for different tokenizers
- **Progressive Distillation, Layer Matching & Reasoning-Aware**: temperature annealing schedules, `HiddenStateLoss` with optional trainable projection (`Option<Param<Array>>`), and entropy-weighted rationale masks (`generate_reasoning_mask`)

## Usage

`pmetal-distill` is the low-level loss/cache crate. It provides `Distiller`,
`TaidDistiller`, `LogitCache`, and `LogitCompressor` for use inside a higher-level
training loop. A loss takes the teacher's and the student's logits, `[batch, seq, vocab]`,
and returns a lazy scalar to differentiate:

```rust
use pmetal_distill::{DistillConfig, Distiller};
use pmetal_runtime::compat::Array;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // `DistillConfig::from_yaml_file` reads the same thing from disk.
    let config = DistillConfig::from_yaml("teacher: Qwen/Qwen3-8B\nstudent: Qwen/Qwen3-0.6B\n")?;
    let distiller = Distiller::new(config)?;

    let teacher = Array::from_f32_slice(&[2.0, 0.5, 0.1, 0.1, 0.1, 2.0, 0.5, 0.1], &[1, 2, 4]);
    let flat_student = Array::from_f32_slice(&[0.0; 8], &[1, 2, 4]);

    // (labels, per-token weights, step, total steps)
    let far = distiller.compute_loss(&teacher, &flat_student, None, None, 0, 100)?;
    let same = distiller.compute_loss(&teacher, &teacher, None, None, 0, 100)?;
    let (far, same): (f32, f32) = (far.total.item(), same.total.item());

    assert!(far > 0.01); // the student is not the teacher
    assert!(same.abs() < 1e-5); // a student that is the teacher owes nothing
    Ok(())
}
```

### TAID and offline top-k logit caching

```rust
use pmetal_distill::{CompressionMethod, LogitCache, TaidConfig, TaidDistiller};
use pmetal_runtime::compat::Array;

let teacher = Array::from_f32_slice(&[2.0, 0.5, 0.1, 0.1, 0.1, 2.0, 0.5, 0.1], &[1, 2, 4]);
let student = Array::from_f32_slice(&[0.0; 8], &[1, 2, 4]);

// Temporally Adaptive Interpolated Distillation (TAID).
let mut taid = TaidDistiller::new(TaidConfig::default()).unwrap();
let out = taid.compute_loss(&teacher, &student, None, None).unwrap();
let obj: f32 = out.distillation.item();
taid.observe(f64::from(obj), 0, 100);

// Offline top-k logit cache round-trip.
let dir = tempfile::tempdir().unwrap();
let mut cache = LogitCache::new(dir.path(), CompressionMethod::TopK, 2).unwrap();
cache.cache_sequence(0, &teacher).unwrap();
let sparse = cache.load_sequence_sparse(0).unwrap();
assert_eq!(sparse.shape(), [1, 2, 2]);
assert_eq!(sparse.k(), 2);
assert_eq!(sparse.vocab_size(), 4);
```

For end-to-end model training, use the `pmetal distill` CLI or
`pmetal_trainer::DistillationTrainer`.

## Modules

| Module | Description |
|--------|-------------|
| `losses` | Loss functions (`KlDivergenceLoss`, `JensenShannonLoss`, `JsdSkewedLoss`, `SkewKlLoss`, `SoftCrossEntropyLoss`, `MseLoss`, `SampledTokenKl`, `UniversalLogitLoss`, `GkdLoss`, `SparseKlLoss`, `HiddenStateLoss`) and `losses::chunked` (`chunked_kl_loss`, `chunked_jsd_loss`, `chunked_taid_loss`) |
| `taid` | Temporally Adaptive Interpolated Distillation (`TaidDistiller`, `TaidConfig`, `TaidState`) |
| `reasoning` | Rationale distillation for reasoning models (`RationaleLoss`, `OutcomeSupervisedRationaleLoss`, `generate_reasoning_mask`) |
| *(re-exported)* | `DistillConfig`, `OfflineConfig`, `DistillerBuilder`, `LogitCache`, `ShardedLogitCacheWriter`, `ShardedLogitCacheReader`, `TeacherInputs`, `LogitCompressor`, `CacheMetadata`, `CompressedLogits`, `SparseLogits`, `SparseTargets`, `DistillError` |

## Configuration

`DistillConfig` has `teacher`, `student`, `method` (`online`, `offline` or `progressive`),
`loss`, `offline`, `output_path` and `training`. The `loss` section:

| Key | Description | Default |
|-----|-------------|---------|
| `loss_type` | Which loss | `kl_divergence` |
| `temperature` | Softmax temperature | 2.0 |
| `alpha` | Soft/hard label balance | 0.5 |
| `reverse_kl` | Reverse KL (student ‖ teacher) | false |
| `rationale`, `rationale_weight` | Reasoning-aware distillation, and the weight of high-entropy tokens | false, 1.0 |
| `hidden_state` | Layer mapping, loss type and `weight` (default 0.1) for hidden-state alignment | none |
| `outcome_supervised`, `start_marker`, `end_marker` | Restrict rationale distillation to a delimited reasoning span | false, none, none |

## Feature flags

None.

## Requirements

- Rust 1.95 or later
- macOS 14 or later on Apple Silicon

## License

MIT OR Apache-2.0
