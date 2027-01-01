//! Orchestrator configuration types and override merging.

#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// Configuration types
// ---------------------------------------------------------------------------

/// Quantization scheme for QLoRA.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum QuantizationScheme {
    #[default]
    None,
    Nf4,
    Fp4,
    Mxfp4,
    Int8,
}

/// QLoRA-specific configuration.
#[derive(Debug, Clone, pmetal_core::ConfigBuilder)]
#[non_exhaustive]
pub struct QLoraOrchConfig {
    pub scheme: QuantizationScheme,
    pub block_size: usize,
    pub double_quant: bool,
}

impl Default for QLoraOrchConfig {
    fn default() -> Self {
        Self {
            scheme: QuantizationScheme::None,
            block_size: 64,
            double_quant: false,
        }
    }
}

/// Quantization-Aware Training (QAT) configuration for the orchestrator.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct QatOrchConfig {
    /// Target scheme name (`int4`, `int4-sym`, `int8`, `nf4`, `nf4-dq`, `nvfp4`, `mxfp4`).
    pub scheme: String,
    /// Block group size for group-quantized schemes (32, 64, or 128).
    pub group_size: i32,
    /// Warmup fraction in `[0.0, 0.95]` before enabling STE fake quantization.
    pub delay_fraction: f32,
}

impl QatOrchConfig {
    /// Create a QAT configuration targeting `scheme` with group size `64` and `delay_fraction = 0.0`.
    #[must_use]
    pub fn new(scheme: impl Into<String>) -> Self {
        Self {
            scheme: scheme.into(),
            group_size: 64,
            delay_fraction: 0.0,
        }
    }

    /// Set the block group size (32, 64, or 128).
    #[must_use]
    pub fn with_group_size(mut self, group_size: i32) -> Self {
        self.group_size = group_size;
        self
    }

    /// Set the warmup fraction in `[0.0, 0.95]` before enabling STE fake quantization.
    #[must_use]
    pub fn with_delay_fraction(mut self, delay_fraction: f32) -> Self {
        self.delay_fraction = delay_fraction;
        self
    }
}

/// Dispatch / optimization flags.
#[derive(Debug, Clone, pmetal_core::ConfigBuilder)]
#[non_exhaustive]
pub struct DispatchConfig {
    pub sequence_packing: bool,
    /// Explicit override for the packing sequence length.
    ///
    /// When `None` (default), packing auto-computes the length from the p99 of
    /// sample lengths, rounded up to the next power of two.
    /// When `Some(n)`, `n` is used directly, bypassing the adaptive heuristic.
    pub pack_max_seq_len: Option<usize>,
    pub gradient_checkpointing: bool,
    pub gradient_checkpointing_layers: usize,
    pub cut_cross_entropy: bool,
    /// Auto-select precision/QLoRA, batch size, grad accum, CCE, and
    /// checkpointing for the active Apple Silicon hardware (`--auto`).
    pub auto_fit: bool,
    pub ane: bool,
    /// Stream frozen decoder layers directly from safetensors shards (`--stream-layers`).
    pub stream_layers: bool,
    /// Disable the background macOS memory-pressure / swap-growth watchdog (`--no-memory-guard`).
    pub no_memory_guard: bool,
    /// Loss scaling factor for ANE training. Multiplies dlogits before backward
    /// to prevent fp32 gradient underflow at >350M params. Default: 1.0.
    pub loss_scale: f32,
    /// Disable automatic adaptive LR (spike/plateau/divergence detection).
    /// Control file polling stays active for manual LR control via MCP/TUI.
    pub no_adaptive_lr: bool,
    #[cfg(feature = "distributed")]
    pub distributed: Option<pmetal_core::DistributedTrainingConfig>,
}

impl Default for DispatchConfig {
    fn default() -> Self {
        Self {
            sequence_packing: true,
            pack_max_seq_len: None,
            gradient_checkpointing: true,
            gradient_checkpointing_layers: 4,
            cut_cross_entropy: false,
            auto_fit: false,
            ane: false,
            stream_layers: false,
            no_memory_guard: false,
            loss_scale: 1.0,
            no_adaptive_lr: false,
            #[cfg(feature = "distributed")]
            distributed: None,
        }
    }
}

/// Complete training job configuration — replaces 38 positional parameters.
#[derive(Debug, Clone, pmetal_core::ConfigBuilder)]
#[non_exhaustive]
pub struct TrainingJobConfig {
    /// Model identifier (HF repo ID or local path).
    pub model_id: String,
    /// Dataset path or HF dataset ID.
    pub dataset: String,
    /// Optional evaluation dataset.
    pub eval_dataset: Option<String>,
    /// Output directory for weights and checkpoints.
    pub output_dir: String,
    /// LoRA configuration.
    pub lora: LoraConfig,
    /// Optional QLoRA quantization.
    pub qlora: Option<QLoraOrchConfig>,
    /// Optional Quantization-Aware Training (FakeQuant + STE).
    pub qat: Option<QatOrchConfig>,
    /// Train every weight of the model instead of LoRA adapters: a
    /// full-parameter fine-tune, which saves a whole model (see
    /// [`crate::full_finetune`]).
    pub full: Option<FullFineTuneConfig>,
    /// Core training hyperparameters.
    pub training: TrainingConfig,
    /// Optional dataset column overrides.
    pub columns: Option<DatasetColumnConfig>,
    /// Dispatch / optimization flags.
    pub dispatch: DispatchConfig,
    /// Optional YAML config file to load defaults from.
    pub config_path: Option<String>,
    /// Which flags were given, as opposed to left at their defaults. With a
    /// config file: a setting comes from the flag if it was given, else from
    /// the file, else from the default. The command line says which flags it
    /// was given (`Explicit::Only`); a job built from a spec on purpose has
    /// said every one of them.
    pub explicit: Explicit,
    /// Path for JSONL metrics output.
    pub log_metrics: Option<String>,
    /// Resume from latest checkpoint.
    pub resume: bool,
    /// Random seed.
    pub seed: u64,
}

impl Default for TrainingJobConfig {
    fn default() -> Self {
        Self {
            model_id: String::new(),
            dataset: String::new(),
            eval_dataset: None,
            output_dir: "./output".to_string(),
            lora: LoraConfig::default(),
            qlora: None,
            qat: None,
            full: None,
            training: TrainingConfig::default(),
            columns: None,
            dispatch: DispatchConfig::default(),
            config_path: None,
            explicit: Explicit::All,
            log_metrics: None,
            resume: false,
            seed: 42,
        }
    }
}

impl std::str::FromStr for QuantizationScheme {
    type Err = String;

    /// The names `--quantization` and a spec's `quantization` field use.
    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            "nf4" => Ok(Self::Nf4),
            "fp4" => Ok(Self::Fp4),
            "mxfp4" => Ok(Self::Mxfp4),
            "int8" => Ok(Self::Int8),
            other => Err(format!(
                "unknown quantization '{other}'; valid: none, nf4, fp4, mxfp4, int8"
            )),
        }
    }
}

impl TrainingJobConfig {
    /// The job a [`TrainSpec`](pmetal_core::jobs::TrainSpec) asks for.
    ///
    /// Every surface that runs a train spec (the command line, the GUI, the
    /// TUI) builds its job here, so a field the spec carries cannot reach the
    /// trainer from one surface and be dropped by another. The caller adjusts
    /// what is its own: the resolved dataset path, where metrics go, whether
    /// the run prints a summary.
    ///
    /// # Errors
    ///
    /// A name the spec holds that the trainer does not know (an optimizer, a
    /// schedule, a quantization scheme, a compression strategy), and a request
    /// for distributed training from a build without it.
    pub fn from_spec(spec: &pmetal_core::jobs::TrainSpec) -> Result<Self, String> {
        let scheme: QuantizationScheme = spec
            .quantization
            .as_deref()
            .map_or(Ok(QuantizationScheme::None), str::parse)?;
        let qlora = (scheme != QuantizationScheme::None).then_some(QLoraOrchConfig {
            scheme,
            block_size: spec.quant_block_size,
            double_quant: spec.double_quant,
        });
        let qat = spec.qat.as_ref().map(|scheme| QatOrchConfig {
            scheme: scheme.clone(),
            group_size: spec.quant_block_size as i32,
            delay_fraction: spec.qat_delay as f32,
        });
        #[cfg(not(feature = "distributed"))]
        if spec.distributed_auto || spec.distributed_peers.is_some() {
            return Err("this build has no distributed training support".to_string());
        }
        Ok(Self {
            model_id: spec.model.clone(),
            dataset: spec.dataset.clone(),
            eval_dataset: spec.eval_dataset.clone(),
            output_dir: spec.output_dir.clone(),
            lora: spec.lora_config(),
            qlora,
            qat,
            full: spec.full_finetune.then_some(FullFineTuneConfig {
                freeze_embeddings: spec.freeze_embeddings,
                skip_memory_check: spec.no_memory_check,
            }),
            training: spec.training_config()?,
            columns: DatasetColumnConfig::from_selectors(
                spec.text_column.clone(),
                spec.text_columns.as_deref(),
                spec.column_separator.clone(),
                spec.prompt_column.clone(),
                spec.response_column.clone(),
            ),
            dispatch: DispatchConfig {
                sequence_packing: !spec.no_sequence_packing,
                pack_max_seq_len: spec.pack_max_seq_len,
                gradient_checkpointing: !spec.no_gradient_checkpointing,
                cut_cross_entropy: spec.cut_cross_entropy,
                auto_fit: spec.auto_fit,
                ane: spec.ane,
                stream_layers: spec.stream_layers,
                no_memory_guard: spec.no_memory_guard,
                loss_scale: spec.loss_scale,
                no_adaptive_lr: spec.no_adaptive_lr,
                #[cfg(feature = "distributed")]
                distributed: spec.distributed_config()?,
                ..DispatchConfig::default()
            },
            config_path: spec.config_path.clone(),
            explicit: Explicit::All,
            log_metrics: spec.log_metrics.clone(),
            resume: spec.resume,
            seed: spec.seed,
        })
    }
}

/// Copy into `target` every field of `overrides` that a flag given on the
/// command line sets (`Explicit`).
///
/// A field no flag was given for is the caller saying nothing about it, so the
/// file's value stands; a field a flag was given for wins, even when the value
/// is the one the file has or the default. The fields are found by
/// serializing, so a field added to the config is merged without anyone
/// remembering to add a line here (the hand-copied version of this silently
/// dropped every field added after it was written); which flag sets which key
/// is `pmetal_core::jobs::FILE_KEYS`.
pub(super) fn merge_overrides<T>(
    target: &mut T,
    overrides: &T,
    section: FileSection,
    explicit: &Explicit,
) where
    T: serde::Serialize + serde::de::DeserializeOwned,
{
    let to_object = |value: &T| match serde_json::to_value(value) {
        Ok(serde_json::Value::Object(map)) => map,
        other => panic!("a config section serializes to an object, got {other:?}"),
    };
    let (mut merged, overrides) = (to_object(target), to_object(overrides));
    for (key, value) in overrides {
        if file_key_flag(section, &key).is_some_and(|flag| explicit.is_set(flag)) {
            merged.insert(key, value);
        }
    }
    *target = serde_json::from_value(serde_json::Value::Object(merged))
        .expect("a merge of two valid config sections is a valid config section");
}

pub(super) fn merge_lora_overrides(
    target: &mut LoraConfig,
    overrides: &LoraConfig,
    explicit: &Explicit,
) {
    merge_overrides(target, overrides, FileSection::Lora, explicit);
}

pub(super) fn merge_training_overrides(
    target: &mut TrainingConfig,
    overrides: &TrainingConfig,
    explicit: &Explicit,
) {
    merge_overrides(target, overrides, FileSection::Training, explicit);
}

/// The training loop's settings for a run: the config's training and LoRA
/// sections, and the dispatch choices.
pub(super) fn build_training_loop_config(
    full_config: &FullTrainingConfig,
    dispatch: &DispatchConfig,
    dataloader: &DataLoaderConfig,
    has_eval_dataset: bool,
) -> TrainingLoopConfig {
    TrainingLoopConfig {
        training: full_config.training.clone(),
        dataloader: dataloader.clone(),
        log_every: full_config.training.logging_steps.max(1),
        checkpoint_every: full_config.training.save_steps.unwrap_or(500),
        eval_every: if has_eval_dataset {
            full_config.training.eval_steps.unwrap_or(100)
        } else {
            0
        },
        use_sequence_packing: dispatch.sequence_packing,
        pack_max_seq_len: dispatch.pack_max_seq_len,
        gradient_checkpointing: dispatch.gradient_checkpointing,
        gradient_checkpointing_layers: dispatch.gradient_checkpointing_layers,
        embedding_lr: full_config
            .training
            .embedding_learning_rate
            .map(|v| v as f32),
        loraplus_lr_ratio: full_config.lora.loraplus_lr_ratio,
        use_cut_cross_entropy: dispatch.cut_cross_entropy,
        qat_delay_fraction: None,
        compile_step: false,
        #[cfg(feature = "distributed")]
        distributed: dispatch.distributed.clone(),
    }
}

pub(super) fn merge_job_overrides_into_full_config(
    full: &mut FullTrainingConfig,
    job: &TrainingJobConfig,
) {
    if !job.model_id.is_empty() {
        full.model.model_id = job.model_id.clone();
    }
    if !job.dataset.is_empty() {
        full.dataset.dataset_id = job.dataset.clone();
    }
    merge_lora_overrides(&mut full.lora, &job.lora, &job.explicit);
    merge_training_overrides(&mut full.training, &job.training, &job.explicit);
}
