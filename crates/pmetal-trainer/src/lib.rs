//! Training loops and optimization for PMetal.
//!
//! This crate provides:
//! - The whole pipeline behind `pmetal train` ([`orchestrator::run_training`])
//! - Supervised Fine-Tuning (SFT), LoRA / QLoRA / DoRA, and full-parameter
//!   fine-tuning ([`TrainingLoop`], [`full_finetune`])
//! - Layer-streamed LoRA for training huge models in tight unified memory
//!   ([`streamed_lora`])
//! - Apple Neural Engine (ANE) full-parameter training (`ane_training`,
//!   feature `ane`) and DiffusionGemma LoRA training ([`diffusion_gemma_train`])
//! - Full-parameter pretraining ([`pretrain`])
//! - Offline preference optimization ([`preference`]): DPO, IPO, hinge,
//!   SimPO and ORPO on preference pairs, and KTO on labelled completions
//! - Group Relative Policy Optimization (GRPO), with DAPO's clip-higher,
//!   dynamic sampling and overlong penalty as a mode of the same trainer
//! - Knowledge distillation ([`distillation`], [`rlkd`]) and sentence-embedding
//!   training ([`embedding_trainer`])
//! - Draft-model training for speculative decoding ([`dflash_training`],
//!   [`mtp_training`])
//! - Benchmark evaluation harnesses ([`eval`])
//! - Learning rate schedulers, step-health checks ([`step_check`]), callbacks,
//!   and parameter grouping for per-layer learning rates
//!
//! # Separate Embedding Learning Rates
//!
//! PMetal supports separate learning rates for embeddings for improved training stability:
//!
//! - Embeddings use a lower learning rate (default 5e-5 vs 2e-4 for LoRA)
//! - Use [`ParamGroupOptimizer`] or the `--embedding-lr` CLI flag
//!
//! ```
//! use pmetal_core::OptimizerType;
//! use pmetal_trainer::ParamGroupOptimizerBuilder;
//!
//! let optimizer = ParamGroupOptimizerBuilder::new(OptimizerType::AdamW, 2e-4)
//!     .with_embedding_lr(5e-5)  // recommended default
//!     .with_weight_decay(0.01)
//!     .build();
//! # let _ = optimizer;
//! ```

#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub mod orchestrator;

pub mod adaptive_lr;
mod adaptive_lr_core;
pub mod ane_reward;
pub mod auto_drafter;
pub mod callbacks;
pub mod checkpoint;
pub mod chunked_loss;
pub mod continual_guard;
pub mod contrastive_loss;
pub mod dflash_training;
pub mod diffusion_gemma_train;
pub mod distillation;
pub mod embedding_trainer;
pub mod eval;
pub mod full_finetune;
pub mod grpo;
pub mod logprob_utils;
pub mod media_lora;
pub mod memory_watchdog;
pub mod mtp_training;
pub mod optimizer;
pub mod param_groups;
pub mod planner;
pub mod preference;
pub mod preflight;
pub mod pretrain;
pub mod remoe;
pub mod reward_model;
pub mod rlkd;
pub mod rollout;
pub mod run_manifest;
pub mod self_check;
pub mod sft;
pub mod slab_store;
pub mod step_check;
pub mod streamed_lora;
pub mod streamed_prove;
pub mod tensorboard;
pub mod training_loop;
pub mod volume_selector;

#[cfg(feature = "distributed")]
pub mod distributed_bridge;

#[cfg(feature = "ane")]
pub mod ane_training;
#[cfg(feature = "distributed")]
pub use distributed_bridge::{
    DiLoCoConfig, DiLoCoSync, DistributedGradientSync, DistributedMode, SyncStats, ZeROStage,
    ZeroShardedSync, ZeroStepStats, create_distributed_context,
};

#[cfg(feature = "ane")]
pub use ane_training::{AneTrainingLoop, AneTrainingLoopConfig};
#[cfg(feature = "ane")]
pub use pmetal_metal::ane::dynamic_trainer::{
    DynamicAneTrainer, DynamicAneTrainerConfig, IGNORE_TARGET, VocabMap,
};

pub use adaptive_lr::{AdaptiveLrConfig, AdaptiveLrController, LrControlCommand, LrEvent};
pub use ane_reward::{AsyncRewardModel, PendingRewards, PipelinedGrpoSession};
pub use auto_drafter::{
    AutoDrafterKind, AutoDrafterPlan, plan_auto_drafter, plan_auto_drafter_from_config_json,
    select_dflash_target_layers,
};
pub use callbacks::*;
pub use checkpoint::*;
pub use chunked_loss::{
    Bf16AdamWState, Bf16StochasticAdamWConfig, Bf16StochasticAdamWStep, IGNORE_INDEX,
    bf16_stochastic_round_keyed, bf16_to_f32, chunked_logprobs_and_loss, keyed_draw_16, rtne_bf16,
};
pub use continual_guard::{
    AdapterDeltaSummary, AdapterSnapshot, AnchorMetrics, AnchorReport, AuditBundle, CommitReceipt,
    ContinualGuard, ContinualGuardConfig, ContinualGuardError, DEFAULT_OFF_SUBJECT_PROBES,
    DeltaJournal, InMemoryLoraAdapter, JournalDeltaPayload, JournalRecord, JournalRecoveryReport,
    LoraAdapterTarget, OffSubjectReport, OffSubjectSuite, ProbeOutcome, SnapshotStorage,
    TensorSnapshot, compute_adapter_delta, compute_snapshot_digest, evaluate_anchor_gate,
    evaluate_off_subject_gate, kl_divergence_from_logits,
};
pub use diffusion_gemma_train::{
    DiffusionGemmaStepStats, DiffusionGemmaTrainConfig, DiffusionGemmaTrainer,
    diffusion_denoising_loss, encoder_ar_loss, quantize_diffusion_gemma_base,
    uniform_categorical_noise,
};
pub use distillation::*;
pub use embedding_trainer::{
    EmbeddingLossType, EmbeddingModel, EmbeddingResult, EmbeddingTrainer, EmbeddingTrainerConfig,
    EmbeddingTrainerError,
};
pub use grpo::*;
pub use media_lora::{
    FrozenMediaBlock, MEDIA_ACTIVATION_MARGIN, MEDIA_HEADROOM_MIN_BYTES, MEDIA_HEADROOM_SHARE,
    MediaArchitectureProfile, MediaBlockGeometry, MediaLoraFamily, MediaPlacementKind,
    MediaPlacementPlan, MediaPlacementRequest, PsssMediaBlockSource, build_media_streamed_trainer,
    media_flow_matching_step, media_headroom_bytes, plan_media_placement,
};
pub use memory_watchdog::{
    BOOT_DATA_VOLUME, DEFAULT_BOOT_FREE_FLOOR_BYTES, DEFAULT_POLL_INTERVAL,
    DEFAULT_SWAP_SPILL_REF_BYTES, MacOsMemoryProbe, MemoryWatchdog, MemoryWatchdogConfig,
    PRESSURE_CRITICAL, PRESSURE_NORMAL, PRESSURE_WARNING, REFERENCE_MEMORY_BYTES,
    SystemMemoryProbe, SystemMemorySample, WatchdogTrip, parse_sysctl_swap_used,
};
pub use mtp_training::*;
pub use optimizer::{
    Adafactor, Lion, MomentumSgd, ParamGroupOptimizer, ParamGroupOptimizerBuilder, SecondMoment,
    TrainOptimizer,
};
pub use param_groups::*;
pub use pmetal_core::LearningRateScheduler;
pub use preference::{
    KtoConfig, KtoSample, KtoTrainer, PreferenceError, PreferenceLoss, PreferencePair,
    PreferenceResult, PreferenceStepMetrics, PreferenceTrainer,
};
pub use preflight::{
    CHARS_PER_TOKEN, DATASET_PREFLIGHT_SCHEMA, DatasetIssue, DatasetPreflightReport, DatasetShape,
    MAX_PREFLIGHT_ROWS, PREFLIGHT_ERROR_SCHEMA, PreflightDiagnostic, PreflightError,
    PreflightErrorCode, PreflightExitCode, follow_schedule, validate_dataset_preflight,
};
pub use remoe::{
    ExpertResidencyMap, ReMoELocalityConfig, ReMoELocalityController, ReMoELocalityLossOutput,
    ReMoEStepMetrics, measure_hot_hit_rate, remoe_adapt_router_step, remoe_router_locality_loss,
};
pub use rlkd::{RlkdConfig, RlkdStepStats, RlkdTrainer};
pub use rollout::{
    EnvStep, MultiTurnConfig, MultiTurnTrajectory, RolloutConfig, RolloutEnvironment,
    parse_kv_cache_mode, sample_completions, sample_multiturn_trajectories,
    sample_multiturn_with_forward,
};
pub use run_manifest::{
    DatasetManifest, HardwareManifest, HyperparametersManifest, MANIFEST_SCHEMA_VERSION,
    ModelManifest, RUN_MANIFEST_FILENAME, ResultsManifest, RunManifest,
};
pub use self_check::{
    BF16_REL_ERR_LIMIT, FP32_REL_ERR_LIMIT, SELF_CHECK_SCHEMA, SelfCheckCacheKey, SelfCheckItem,
    SelfCheckReport, default_self_check_path, run_self_check, run_self_check_at,
};
pub use sft::*;
pub use slab_store::{
    SSS_ALIGNMENT, SSS_CHECKSUM_ALGO, SSS_FORMAT_VERSION, SSS_HEADER_BYTES, SSS_INDEX_SUFFIX,
    SSS_MAGIC, SSS_VOLUME_KEEP_FREE_FRACTION, SlabEntry, SlabKey, SssError, SssIndex, SssReader,
    SssWriter, StoreVolumeSelector, VolumeInfo, slab_crc32c,
};
pub use streamed_lora::{
    BoundaryCheckpointStore, SafetensorsDecoderSource, StreamedDecoderGeometry,
    StreamedDecoderLayer, StreamedLayerSource, StreamedLoraConfig, StreamedLoraMemoryEstimate,
    StreamedLoraTrainer, StreamedStepStats, streamed_lora_linear_vjp,
};
pub use streamed_prove::{
    AdapterTensorComparison, PROVE_SCHEMA, ProveConfig, ProveHardwarePin, ProveReceipt,
    ProveStepRecord, prove_streamed_equivalence,
};
pub use training_loop::*;

// Orchestrator re-exports
pub use orchestrator::{
    DispatchConfig, FullTrainingConfig, PhaseCallback, QLoraOrchConfig, QuantizationScheme,
    TrainingJobConfig, TrainingPhase, TrainingResult, resolve_dataset_path,
};

/// Compiles the code blocks in `README.md` as doctests, so the crate's front
/// page cannot drift away from its API. `cfg(doctest)` keeps the item out of
/// the rendered docs and out of every normal build.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
