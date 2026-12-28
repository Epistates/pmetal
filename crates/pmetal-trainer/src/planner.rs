//! Hardware-aware Apple Silicon training planner (`--auto`).
//!
//! Apple Silicon is a closed, deterministic hardware matrix (Base / Pro / Max /
//! Ultra with exact Unified Memory working sets, bandwidth, and Metal 4 / NAX
//! capabilities). Before loading a single weight tensor, [`plan_training`]
//! reads the checkpoint's `config.json` and the live [`pmetal_metal::MetalContext`]
//! device properties to choose a Pareto-optimal training configuration that
//! fits strictly inside macOS's safe memory headroom (~82% of recommended
//! working set) without triggering swap thrashing or OOM kills.
//!
//! Shared across `pmetal train --auto`, the TUI, Desktop Studio GUI, MCP
//! server, and Python SDK.

use std::path::Path;

use pmetal_core::OptimizerType;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::full_finetune::{MemoryEstimate, MemoryRequest, estimate_memory};

/// Fraction of the GPU's recommended working set reserved for training.
/// Leaving ~18% headroom keeps WindowServer, Metal command buffers, and macOS
/// system services out of swap during long runs.
const SAFE_WORKING_SET_FRACTION: f64 = 0.82;

/// Vocabulary threshold above which Cut Cross-Entropy (CCE) is enabled
/// automatically (Qwen 152K, Llama 3/4 128K, Gemma 262K).
const CCE_VOCAB_THRESHOLD: u64 = 65_536;

/// Target effective batch size in tokens for auto batch-size × grad-accum sizing.
const DEFAULT_TARGET_EFFECTIVE_TOKENS: u64 = 16_384;

/// Live or synthetic Apple Silicon hardware profile used for planning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareProfile {
    /// Human-readable device name (e.g. `"Apple M4 Max"`).
    pub device_name: String,
    /// Recommended GPU working set size in bytes (typically ~75% of physical UMA).
    pub recommended_working_set_bytes: u64,
    /// Whether the chip exposes Apple10 Neural Accelerators (Metal 4 / NAX).
    pub has_nax: bool,
    /// Whether unified memory is available (true on all Apple Silicon).
    pub has_unified_memory: bool,
}

impl HardwareProfile {
    /// Detect the active Apple Silicon device from [`pmetal_metal::MetalContext`].
    pub fn detect() -> Option<Self> {
        let ctx = pmetal_metal::MetalContext::global().ok()?;
        let p = ctx.properties();
        Some(Self {
            device_name: p.name.clone(),
            recommended_working_set_bytes: p.recommended_working_set_size,
            has_nax: p.has_nax,
            has_unified_memory: p.has_unified_memory,
        })
    }

    /// Construct a hardware profile from physical Unified Memory GiB (e.g. 16,
    /// 36, 64, 128, 512) using macOS's standard ~75% GPU working-set ratio.
    pub fn from_unified_memory_gib(name: impl Into<String>, gib: u64, has_nax: bool) -> Self {
        let total = gib * 1024 * 1024 * 1024;
        // macOS defaults wired GPU working set to ~75% of RAM (slightly lower
        // on 16 GiB machines where OS reserves ~4–5 GiB).
        let working_set = if gib <= 16 {
            (total as f64 * 0.70) as u64
        } else {
            (total as f64 * 0.78) as u64
        };
        Self {
            device_name: name.into(),
            recommended_working_set_bytes: working_set,
            has_nax,
            has_unified_memory: true,
        }
    }

    /// Safe memory budget in bytes (82% of recommended working set).
    pub fn safe_budget_bytes(&self) -> u64 {
        (self.recommended_working_set_bytes as f64 * SAFE_WORKING_SET_FRACTION) as u64
    }
}

/// Architecture geometry parsed from a HuggingFace `config.json` without
/// loading any checkpoint weights.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelProfile {
    /// `model_type` string from `config.json`.
    pub model_type: String,
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub num_hidden_layers: u64,
    pub num_attention_heads: u64,
    pub num_key_value_heads: u64,
    pub head_dim: u64,
    pub vocab_size: u64,
    pub max_position_embeddings: u64,
    pub tie_word_embeddings: bool,
    /// Total routed experts (`1` for dense models).
    pub num_experts: u64,
    /// Active experts per token (`1` for dense models).
    pub num_experts_per_tok: u64,
    /// Expert FFN width (`intermediate_size` when dense or unspecified).
    pub moe_intermediate_size: u64,
    /// Total model parameter count (approximate, within ~5% of checkpoint).
    pub total_params: u64,
    /// Active parameters per forward token (`== total_params` for dense models).
    pub active_params: u64,
    /// Embedding parameter count (`vocab_size * hidden_size`).
    pub embedding_params: u64,
    /// True for Gated DeltaNet hybrids (Qwen 3.5 / 3.6 / Qwen4-Exp) whose
    /// recurrent layers cannot reset across packed boundaries and have a
    /// tighter Metal resource envelope on long sequences.
    pub is_gdn_hybrid: bool,
}

impl ModelProfile {
    /// Parse a model directory's `config.json`.
    pub fn from_model_dir(model_dir: impl AsRef<Path>) -> Result<Self, String> {
        let path = model_dir.as_ref().join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        Self::from_config_json(&text)
    }

    /// Parse a `config.json` string (handling nested `text_config` for VLMs
    /// like Qwen3.5, Gemma 4, and Llama 4).
    pub fn from_config_json(json: &str) -> Result<Self, String> {
        let root: Value =
            serde_json::from_str(json).map_err(|e| format!("invalid config.json: {e}"))?;
        let text = root.get("text_config").unwrap_or(&root);

        let u64_field = |key: &str| -> Option<u64> {
            text.get(key)
                .or_else(|| root.get(key))
                .and_then(Value::as_u64)
        };
        let bool_field = |key: &str| -> bool {
            text.get(key)
                .or_else(|| root.get(key))
                .and_then(Value::as_bool)
                .unwrap_or(false)
        };

        use pmetal_core::model_type::{
            config_architectures, effective_model_type, resolve_architecture,
        };
        let model_type = effective_model_type(&root).unwrap_or_default();
        let architecture = resolve_architecture(&model_type, &config_architectures(&root))
            .map_err(|reason| reason.reason.to_owned())?;
        // Require the shape that drives the estimate. Optional widths may be
        // derived, but malformed dimensions must never select a smaller plan.
        let dimension = |key: &str| {
            u64_field(key)
                .filter(|&n| (1..=i32::MAX as u64).contains(&n))
                .ok_or_else(|| format!("missing or invalid model dimension {key}"))
        };
        for key in [
            "num_key_value_heads",
            "head_dim",
            "intermediate_size",
            "max_position_embeddings",
            "moe_intermediate_size",
            "intermediate_size_mlp",
            "num_local_experts",
            "num_experts",
            "n_routed_experts",
            "num_experts_per_tok",
        ] {
            if text
                .get(key)
                .or_else(|| root.get(key))
                .is_some_and(|v| !v.is_null())
            {
                dimension(key)?;
            }
        }
        let hidden_size = dimension("hidden_size")?;
        let num_hidden_layers = dimension("num_hidden_layers")?;
        let num_attention_heads = dimension("num_attention_heads")?;
        let num_key_value_heads = u64_field("num_key_value_heads").unwrap_or(num_attention_heads);
        let head_dim = u64_field("head_dim").unwrap_or(hidden_size / num_attention_heads);
        let intermediate_size = u64_field("intermediate_size").unwrap_or(hidden_size * 4);
        let vocab_size = dimension("vocab_size")?;
        let max_position_embeddings = u64_field("max_position_embeddings").unwrap_or(4096);
        let tie_word_embeddings = bool_field("tie_word_embeddings");

        let num_experts = u64_field("num_local_experts")
            .or_else(|| u64_field("num_experts"))
            .or_else(|| u64_field("n_routed_experts"))
            .unwrap_or(1)
            .max(1);
        let num_experts_per_tok = u64_field("num_experts_per_tok")
            .unwrap_or(1)
            .min(num_experts)
            .max(1);
        let moe_intermediate_size = u64_field("moe_intermediate_size")
            .or_else(|| u64_field("intermediate_size_mlp"))
            .unwrap_or(intermediate_size);

        let is_gdn_hybrid = architecture.is_some_and(|a| matches!(a.id, "Qwen3Next" | "Qwen4Exp"));
        // Bound every product before doing the fast u64 accounting below.
        let h = u128::from(hidden_size);
        let attention =
            2 * h * u128::from(num_attention_heads + num_key_value_heads) * u128::from(head_dim);
        let ffn = h
            * u128::from(num_experts)
            * (3 * u128::from(moe_intermediate_size.max(intermediate_size)) + 1);
        let upper = (attention + ffn)
            .saturating_mul(u128::from(num_hidden_layers))
            .saturating_add(2 * u128::from(vocab_size) * h);
        if head_dim == 0 || upper > u128::from(u64::MAX / 32) {
            return Err("invalid or unrepresentable model shape".into());
        }
        let embedding_params = vocab_size.saturating_mul(hidden_size);
        let lm_head_params = if tie_word_embeddings {
            0
        } else {
            embedding_params
        };
        let q_proj = hidden_size * (num_attention_heads * head_dim);
        let kv_proj = 2 * hidden_size * (num_key_value_heads * head_dim);
        let o_proj = (num_attention_heads * head_dim) * hidden_size;
        let attn_per_layer = q_proj + kv_proj + o_proj;

        let mlp_per_expert = 3 * hidden_size * moe_intermediate_size;
        let total_ffn_per_layer = if num_experts > 1 {
            num_experts * mlp_per_expert + hidden_size * num_experts
        } else {
            3 * hidden_size * intermediate_size
        };
        let active_ffn_per_layer = if num_experts > 1 {
            num_experts_per_tok * mlp_per_expert
        } else {
            3 * hidden_size * intermediate_size
        };

        let total_params = embedding_params
            + lm_head_params
            + num_hidden_layers * (attn_per_layer + total_ffn_per_layer);
        let active_params = embedding_params
            + lm_head_params
            + num_hidden_layers * (attn_per_layer + active_ffn_per_layer);

        Ok(Self {
            model_type,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            max_position_embeddings,
            tie_word_embeddings,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            total_params,
            active_params,
            embedding_params,
            is_gdn_hybrid,
        })
    }

    pub fn is_moe(&self) -> bool {
        self.num_experts > 1
    }
}

/// Optional user intent handed to [`plan_training`].
#[derive(Debug, Clone, Default)]
pub struct PlanGoal {
    /// Requested sequence length (auto-capped for GDN hybrids or tight UMA).
    pub max_seq_len: Option<usize>,
    /// Whether the user specifically wants a full-parameter fine-tune.
    pub full_finetune: bool,
    /// Target effective batch size in tokens (default: 16,384).
    pub target_effective_tokens: Option<u64>,
}

/// Recommended training mode chosen by [`plan_training`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlannedMode {
    /// Full-parameter BF16 fine-tuning.
    FullFineTune,
    /// Standard BF16 LoRA (base weights in BF16, adapters in FP32).
    LoraBf16,
    /// 4-bit QLoRA with NVIDIA FP4 (E2M1 + E4M3 block-16, fast packed matmul).
    QloraFp4,
    /// 4-bit QLoRA with NormalFloat (NF4, lowest quantization error per bit).
    QloraNf4,
    /// 4-bit QLoRA with NF4 + 8-bit double quantization (tightest 4-bit footprint).
    QloraNf4DoubleQuant,
    /// Explicit 8-bit LoRA with scale overhead.
    QloraInt8,
    /// Even 4-bit QLoRA exceeds unified memory; recommend NVMe layer-streamed LoRA.
    StreamedLora,
}

impl PlannedMode {
    /// `TrainSpec::quantization` value for this mode (`None` for BF16 / Full).
    pub fn quantization_name(self) -> Option<&'static str> {
        match self {
            Self::FullFineTune | Self::LoraBf16 | Self::StreamedLora => None,
            Self::QloraFp4 => Some("fp4"),
            Self::QloraInt8 => Some("int8"),
            Self::QloraNf4 | Self::QloraNf4DoubleQuant => Some("nf4"),
        }
    }

    /// Whether `double_quant` should be set for this mode.
    pub fn double_quant(self) -> bool {
        matches!(self, Self::QloraNf4DoubleQuant)
    }

    /// Average bytes per base parameter for memory estimation.
    fn base_bytes_per_param(self) -> f64 {
        match self {
            Self::FullFineTune | Self::LoraBf16 => 2.0,
            Self::QloraInt8 => 1.125,
            Self::QloraFp4 => 4.5 / 8.0,
            Self::QloraNf4 => 4.25 / 8.0,
            Self::QloraNf4DoubleQuant => 4.13 / 8.0,
            // Frozen streamed slabs are costed explicitly below.
            Self::StreamedLora => 2.0,
        }
    }
}

/// Complete, actionable training plan produced by [`plan_training`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingPlan {
    pub device_name: String,
    pub safe_budget_bytes: u64,
    pub mode: PlannedMode,
    pub fits_in_memory: bool,
    pub estimated_peak_bytes: u64,
    pub batch_size: usize,
    pub gradient_accumulation_steps: usize,
    pub max_seq_len: usize,
    pub lora_r: usize,
    pub lora_alpha: f32,
    pub learning_rate: f64,
    pub optimizer: OptimizerType,
    pub loraplus_lr_ratio: Option<f32>,
    pub gradient_checkpointing: bool,
    pub cut_cross_entropy: bool,
    pub sequence_packing: bool,
    /// Human-readable explanations of why each choice was made.
    pub reasons: Vec<String>,
}

impl TrainingPlan {
    /// Reprice the settings after applying user constraints and backend selection.
    pub fn validate_execution(&mut self, model: &ModelProfile) -> Result<(), String> {
        // An invalid override must never retain the proposal's fit verdict.
        self.fits_in_memory = false;
        self.estimated_peak_bytes = 0;
        self.reasons.clear();
        if self.batch_size == 0 || self.max_seq_len == 0 || self.gradient_accumulation_steps == 0 {
            return Err("batch, context and accumulation must all be positive".into());
        }
        if self.max_seq_len as u64 > model.max_position_embeddings {
            return Err(format!(
                "requested context {} exceeds model window {}",
                self.max_seq_len, model.max_position_embeddings
            ));
        }
        if self.mode == PlannedMode::StreamedLora
            && (model.is_moe()
                || model.is_gdn_hybrid
                || self.cut_cross_entropy
                || self.sequence_packing
                || !self.gradient_checkpointing)
        {
            return Err("streaming requires a dense decoder, boundary checkpoints, padded rows and materialized logits".into());
        }
        if self.batch_size > i32::MAX as usize
            || self.lora_r > i32::MAX as usize
            || (self.mode != PlannedMode::FullFineTune && self.lora_r == 0)
        {
            return Err("invalid batch size or adapter rank for the tensor backend".into());
        }
        if model.is_gdn_hybrid && (self.max_seq_len > 512 || self.sequence_packing) {
            return Err(
                "automatic GDN training requires unpacked sequences of at most 512 tokens".into(),
            );
        }
        let estimate = estimate_candidate_memory(
            model,
            CandidateConfig {
                mode: self.mode,
                lora_r: self.lora_r,
                optimizer: self.optimizer,
                batch_size: self.batch_size,
                seq_len: self.max_seq_len,
                gradient_checkpointing: self.gradient_checkpointing,
                cut_cross_entropy: self.cut_cross_entropy,
            },
        );
        self.estimated_peak_bytes = estimate.total();
        self.fits_in_memory = self.estimated_peak_bytes <= self.safe_budget_bytes;
        self.reasons.push(format!(
            "Effective {:?} with {:?} uses batch {}, accumulation {}, context {} and rank {}. Checkpointing={}, packing={}, Cut Cross-Entropy={}",
            self.mode, self.optimizer, self.batch_size, self.gradient_accumulation_steps,
            self.max_seq_len, self.lora_r, self.gradient_checkpointing,
            self.sequence_packing, self.cut_cross_entropy
        ));
        self.reasons.push(format!(
            "Estimated bytes for weights {}, gradients {}, optimizer {}, activations {} and overhead {} against a {} byte budget",
            estimate.weights, estimate.gradients, estimate.optimizer, estimate.activations,
            estimate.overhead, self.safe_budget_bytes
        ));
        if !self.fits_in_memory {
            return Err(format!(
                "effective {:?} plan exceeds the {} byte safe budget by {} bytes. Reduce batch size, context, or adapter rank",
                self.mode,
                self.safe_budget_bytes,
                self.estimated_peak_bytes - self.safe_budget_bytes
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct CandidateConfig {
    mode: PlannedMode,
    lora_r: usize,
    optimizer: OptimizerType,
    batch_size: usize,
    seq_len: usize,
    gradient_checkpointing: bool,
    cut_cross_entropy: bool,
}

/// Estimate peak memory for LoRA / QLoRA / Full fine-tuning given a candidate
/// mode and micro-batch configuration.
fn estimate_candidate_memory(model: &ModelProfile, cfg: CandidateConfig) -> MemoryEstimate {
    let non_embed_params = model.total_params.saturating_sub(model.embedding_params);
    // Embeddings stay in BF16; projections (including stacked routed MoE
    // experts quantized via `visit_experts_mut` in `pmetal-lora::qlora`) are
    // packed under QLoRA. Affine 4-bit gather_qmm experts store ~0.55 bytes per
    // weight (group_size=64 scales/biases) vs dense 2 bytes/param for BF16.
    let expert_params = if model.is_moe() {
        model
            .num_hidden_layers
            .saturating_mul(model.num_experts)
            .saturating_mul(3)
            .saturating_mul(model.hidden_size)
            .saturating_mul(model.moe_intermediate_size)
            .min(non_embed_params)
    } else {
        0
    };
    let dense_non_embed = non_embed_params.saturating_sub(expert_params);
    let expert_bytes_per_param = match cfg.mode {
        // 4-bit affine + bf16 scale/bias per 64 weights
        PlannedMode::QloraFp4 | PlannedMode::QloraNf4 | PlannedMode::QloraNf4DoubleQuant => 0.5625,
        // 8-bit affine + bf16 scale/bias per 64 weights
        PlannedMode::QloraInt8 => 1.0625,
        PlannedMode::LoraBf16 | PlannedMode::StreamedLora | PlannedMode::FullFineTune => {
            cfg.mode.base_bytes_per_param()
        }
    };
    let weight_bytes = (model.embedding_params as f64 * 2.0
        + dense_non_embed as f64 * cfg.mode.base_bytes_per_param()
        + expert_params as f64 * expert_bytes_per_param) as u64;

    let (trainable, half_precision) = if cfg.mode == PlannedMode::FullFineTune {
        (model.total_params, true)
    } else {
        // Dense attention Q/K/V/O + (for dense models) Gate/Up/Down per layer.
        let r = cfg.lora_r as u64;
        let attn_lora = 8 * model.hidden_size * r;
        let ffn_lora = if model.is_moe() {
            // Each routed expert attaches an `ExpertLora` adapter at rank
            // `(r / top_k).max(1)` across gate/up/down (`pmetal-lora::adapted`).
            let expert_rank = (r / model.num_experts_per_tok.max(1)).max(1);
            model
                .num_experts
                .saturating_mul(3)
                .saturating_mul(model.hidden_size + model.moe_intermediate_size)
                .saturating_mul(expert_rank)
        } else {
            3 * (model.hidden_size + model.intermediate_size) * r
        };
        let per_layer_lora = attn_lora.saturating_add(ffn_lora);
        let lora_params = model
            .num_hidden_layers
            .saturating_mul(per_layer_lora)
            .max(1_000_000);
        // Adapters train in f32 (no separate master copy).
        (lora_params, false)
    };

    let mut est = estimate_memory(&MemoryRequest {
        weight_bytes,
        params: model.total_params,
        trainable,
        half_precision,
        embedding_params: if cfg.mode == PlannedMode::FullFineTune {
            model.embedding_params
        } else {
            0
        },
        optimizer: cfg.optimizer,
        batch_size: cfg.batch_size as u64,
        seq_len: cfg.seq_len as u64,
        hidden: model.hidden_size,
        layers: model.num_hidden_layers,
        vocab: model.vocab_size,
        gradient_checkpointing: cfg.gradient_checkpointing,
        cut_cross_entropy: cfg.cut_cross_entropy,
    });
    if cfg.mode == PlannedMode::StreamedLora {
        let non_layer = model
            .embedding_params
            .saturating_mul(if model.tie_word_embeddings { 1 } else { 2 });
        let layer_params = model
            .total_params
            .saturating_sub(non_layer)
            .div_ceil(model.num_hidden_layers.max(1));
        let streamed = crate::streamed_lora::StreamedLoraConfig {
            num_layers: model.num_hidden_layers as usize,
            hidden_size: model.hidden_size as usize,
            bytes_per_frozen_layer: layer_params.saturating_mul(2),
            non_layer_bytes: non_layer.saturating_mul(2),
            total_lora_params: trainable,
            batch_size: cfg.batch_size,
            seq_len: cfg.seq_len,
            activation_elem_bytes: 4,
        }
        .estimate_memory();
        // The runner materializes logits and keeps a separate accumulated
        // gradient in addition to the current micro-batch's gradients.
        let logits = (cfg.batch_size as u64)
            .saturating_mul(cfg.seq_len as u64)
            .saturating_mul(model.vocab_size)
            .saturating_mul(4);
        est.weights = streamed
            .frozen_window_bytes
            .saturating_add(trainable.saturating_mul(4));
        est.gradients = trainable.saturating_mul(8);
        est.activations = streamed
            .streamed_peak_bytes
            .saturating_sub(streamed.frozen_window_bytes)
            .saturating_sub(streamed.lora_and_optimizer_bytes)
            .saturating_add(logits);
        return est;
    }
    // LoRA/QLoRA keeps base weights frozen so MLX retains fewer intermediate
    // backward buffers than full-parameter training (~70% of full-finetune
    // activations, and ~1 GiB runtime overhead on <=16 GiB systems).
    if cfg.mode != PlannedMode::FullFineTune {
        est.activations = (est.activations as f64 * 0.70) as u64;
        if model.total_params <= 10_000_000_000 {
            est.overhead = est.overhead.min(1_024 * 1_024 * 1_024);
        }
    }
    est
}

/// Compute a Pareto-optimal Apple Silicon training plan for `(hardware, model, goal)`.
pub fn plan_training(
    hardware: &HardwareProfile,
    model: &ModelProfile,
    goal: &PlanGoal,
) -> TrainingPlan {
    let budget = hardware.safe_budget_bytes();
    let mut reasons = Vec::new();

    // 1. Sequence length (respect GDN Metal buffer envelope automatically).
    let mut max_seq_len = goal.max_seq_len.unwrap_or(2048);
    if model.is_gdn_hybrid && max_seq_len > 512 {
        max_seq_len = 512;
        reasons.push(format!(
            "capped max_seq_len to 512 for {} GDN hybrid Metal buffer limits",
            model.model_type
        ));
    }
    max_seq_len = max_seq_len
        .min(model.max_position_embeddings as usize)
        .max(1);

    // 2. Cut Cross-Entropy: huge memory win on large vocabularies (>65K).
    let cut_cross_entropy = model.vocab_size >= CCE_VOCAB_THRESHOLD;
    if cut_cross_entropy {
        reasons.push(format!(
            "enabled Cut Cross-Entropy for {} vocabulary (avoids materializing full logits)",
            model.vocab_size
        ));
    }

    // 3. Sequence packing: on everywhere except recurrent GDN hybrids.
    let sequence_packing = !model.is_gdn_hybrid;
    if !sequence_packing {
        reasons.push(format!(
            "disabled sequence packing for {} recurrent GDN layers",
            model.model_type
        ));
    }

    // 4. LoRA rank scaled to active model capacity.
    let lora_r = if model.active_params >= 12_000_000_000 {
        32
    } else if model.active_params >= 2_000_000_000 {
        16
    } else {
        8
    };
    let lora_alpha = (lora_r * 2) as f32;

    // 5. Select precision / adaptation mode (and, when max_seq_len wasn't
    // explicitly pinned, step down sequence length if needed) to fit inside
    // the safe UMA budget.
    let preferred_qlora = if hardware.has_nax {
        PlannedMode::QloraFp4
    } else {
        PlannedMode::QloraNf4
    };

    let candidates: Vec<PlannedMode> = if goal.full_finetune {
        vec![PlannedMode::FullFineTune]
    } else {
        vec![
            PlannedMode::LoraBf16,
            preferred_qlora,
            PlannedMode::QloraNf4DoubleQuant,
        ]
    };

    let mut seq_candidates = vec![max_seq_len];
    if goal.max_seq_len.is_none() {
        for &fallback_seq in &[1024usize, 512, 256] {
            if fallback_seq < max_seq_len {
                seq_candidates.push(fallback_seq);
            }
        }
    }

    let eval_cand = |mode, optimizer, batch_size, seq_len, gradient_checkpointing| {
        estimate_candidate_memory(
            model,
            CandidateConfig {
                mode,
                lora_r,
                optimizer,
                batch_size,
                seq_len,
                gradient_checkpointing,
                cut_cross_entropy,
            },
        )
    };

    let mut chosen_mode = PlannedMode::StreamedLora;
    let mut chosen_opt = OptimizerType::AdamW;
    let mut chosen_ckpt = true;
    let mut chosen_seq_len = max_seq_len;
    let mut chosen_est = eval_cand(
        PlannedMode::QloraNf4DoubleQuant,
        OptimizerType::AdamW8bit,
        1,
        max_seq_len,
        true,
    );
    let mut fits = false;

    'search: for &seq_len in &seq_candidates {
        for &mode in &candidates {
            let opt = if mode == PlannedMode::FullFineTune {
                OptimizerType::AdamW8bit
            } else {
                OptimizerType::AdamW
            };
            // Check if uncheckpointed fits comfortably (<70% budget) first for max speed.
            let est_no_ckpt = eval_cand(mode, opt, 1, seq_len, false);
            if est_no_ckpt.total() <= (budget as f64 * 0.70) as u64 && model.num_hidden_layers < 36
            {
                chosen_mode = mode;
                chosen_opt = opt;
                chosen_ckpt = false;
                chosen_seq_len = seq_len;
                chosen_est = est_no_ckpt;
                fits = true;
                break 'search;
            }
            // Otherwise check with gradient checkpointing.
            let est_ckpt = eval_cand(mode, opt, 1, seq_len, true);
            if est_ckpt.total() <= budget {
                chosen_mode = mode;
                chosen_opt = opt;
                chosen_ckpt = true;
                chosen_seq_len = seq_len;
                chosen_est = est_ckpt;
                fits = true;
                break 'search;
            }
            // Try 8-bit AdamW if standard AdamW just missed the budget.
            if opt != OptimizerType::AdamW8bit {
                let est_8bit = eval_cand(mode, OptimizerType::AdamW8bit, 1, seq_len, true);
                if est_8bit.total() <= budget {
                    chosen_mode = mode;
                    chosen_opt = OptimizerType::AdamW8bit;
                    chosen_ckpt = true;
                    chosen_seq_len = seq_len;
                    chosen_est = est_8bit;
                    fits = true;
                    break 'search;
                }
            }
            chosen_est = est_ckpt;
        }
    }

    if chosen_seq_len < max_seq_len {
        reasons.push(format!(
            "reduced max_seq_len from {} to {} to fit within {:.1} GiB safe UMA budget",
            max_seq_len,
            chosen_seq_len,
            budget as f64 / (1024.0 * 1024.0 * 1024.0),
        ));
        max_seq_len = chosen_seq_len;
    }

    if !fits {
        if goal.full_finetune {
            chosen_mode = PlannedMode::FullFineTune;
            reasons.push(format!(
                "full fine-tune ({:.1} GiB est.) exceeds safe UMA budget ({:.1} GiB); consider LoRA/QLoRA",
                chosen_est.total() as f64 / (1024.0 * 1024.0 * 1024.0),
                budget as f64 / (1024.0 * 1024.0 * 1024.0),
            ));
        } else {
            chosen_mode = PlannedMode::StreamedLora;
            chosen_opt = OptimizerType::AdamW;
            chosen_ckpt = true;
            reasons.push(format!(
                "even 4-bit QLoRA ({:.1} GiB est.) exceeds safe UMA budget ({:.1} GiB on {}); use NVMe layer-streamed LoRA or a larger Mac/cluster",
                chosen_est.total() as f64 / (1024.0 * 1024.0 * 1024.0),
                budget as f64 / (1024.0 * 1024.0 * 1024.0),
                hardware.device_name,
            ));
        }
    } else {
        reasons.push(format!(
            "selected {:?} ({:.1} GiB est. vs {:.1} GiB safe UMA budget on {})",
            chosen_mode,
            chosen_est.total() as f64 / (1024.0 * 1024.0 * 1024.0),
            budget as f64 / (1024.0 * 1024.0 * 1024.0),
            hardware.device_name,
        ));
    }

    // 6. Scale micro-batch size up in powers of two while remaining under budget.
    // Cap uncheckpointed batch size at <= 4 and prevent tiny models (<= 3.5B)
    // from bloating onto huge UMA working sets (e.g., 128 GiB Macs).
    let mut batch_size = 1usize;
    if fits {
        let candidates: &[usize] = if chosen_ckpt { &[2, 4, 8, 16] } else { &[2, 4] };
        let scale_budget = if model.total_params <= 3_500_000_000 {
            let small_cap = chosen_est
                .weights
                .saturating_mul(6)
                .max(8 * 1024 * 1024 * 1024);
            budget.min(small_cap)
        } else {
            budget
        };
        for &candidate_bs in candidates {
            let est = eval_cand(
                chosen_mode,
                chosen_opt,
                candidate_bs,
                max_seq_len,
                chosen_ckpt,
            );
            if est.total() <= scale_budget {
                batch_size = candidate_bs;
                chosen_est = est;
            } else {
                break;
            }
        }
    }

    let streaming = chosen_mode == PlannedMode::StreamedLora;
    if streaming {
        let original_context = max_seq_len;
        for &length in &seq_candidates {
            chosen_est = eval_cand(chosen_mode, chosen_opt, batch_size, length, true);
            max_seq_len = length;
            fits = !model.is_moe() && !model.is_gdn_hybrid && chosen_est.total() <= budget;
            if fits {
                break;
            }
        }
        if original_context != max_seq_len {
            reasons.push(format!("streaming reduced context from {original_context} to {max_seq_len} to limit saved activations and logits"));
        }
        reasons.retain(|reason| !reason.starts_with("enabled Cut Cross-Entropy"));
        reasons.push("Streamed execution uses padded rows, materialized logits and resident embeddings. Verify decoder compatibility before loading.".into());
    }
    // 7. Compute gradient accumulation to hit target effective tokens/step.
    let target_tokens = goal
        .target_effective_tokens
        .unwrap_or(DEFAULT_TARGET_EFFECTIVE_TOKENS);
    let tokens_per_micro = (batch_size * max_seq_len).max(1) as u64;
    let gradient_accumulation_steps =
        target_tokens.div_ceil(tokens_per_micro).clamp(1, 32) as usize;

    // 8. Learning rate & LoRA+ ratio.
    let (learning_rate, loraplus_lr_ratio) = match chosen_mode {
        PlannedMode::FullFineTune => (2e-5, None),
        PlannedMode::LoraBf16 => {
            let lr = if model.active_params >= 20_000_000_000 {
                1e-4
            } else {
                2e-4
            };
            (lr, Some(16.0))
        }
        PlannedMode::QloraFp4
        | PlannedMode::QloraInt8
        | PlannedMode::QloraNf4
        | PlannedMode::QloraNf4DoubleQuant
        | PlannedMode::StreamedLora => {
            let lr = if model.active_params >= 20_000_000_000 {
                1e-4
            } else {
                1.5e-4
            };
            (lr, Some(16.0))
        }
    };

    TrainingPlan {
        device_name: hardware.device_name.clone(),
        safe_budget_bytes: budget,
        mode: chosen_mode,
        fits_in_memory: fits,
        estimated_peak_bytes: chosen_est.total(),
        batch_size,
        gradient_accumulation_steps,
        max_seq_len,
        lora_r,
        lora_alpha,
        learning_rate,
        optimizer: chosen_opt,
        loraplus_lr_ratio,
        gradient_checkpointing: chosen_ckpt,
        cut_cross_entropy: !streaming && cut_cross_entropy,
        sequence_packing: !streaming && sequence_packing,
        reasons,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_missing_or_invalid_dimensions() {
        let mut config = serde_json::json!({"model_type":"llama","num_hidden_layers":32,"num_attention_heads":16,"vocab_size":32000});
        assert!(ModelProfile::from_config_json(&config.to_string()).is_err());
        for value in [0, u64::MAX, i32::MAX as u64] {
            config["hidden_size"] = value.into();
            assert!(ModelProfile::from_config_json(&config.to_string()).is_err());
        }
    }

    #[test]
    fn aliases_and_overrides_use_the_same_execution_limits() {
        for alias in [
            "qwen3_6_moe",
            "qwen3_6_text",
            "qwen3.5",
            "qwen4_moe",
            "qwen4_exp",
        ] {
            let json = serde_json::json!({"text_config":{"model_type":alias,"hidden_size":1024,"num_hidden_layers":24,"num_attention_heads":16,"vocab_size":32000}});
            let model = ModelProfile::from_config_json(&json.to_string()).unwrap();
            assert!(model.is_gdn_hybrid, "{alias}");
            let hw = HardwareProfile::from_unified_memory_gib("test", 128, false);
            let mut plan = plan_training(&hw, &model, &PlanGoal::default());
            plan.batch_size = 1;
            plan.reasons.push("stale estimate".into());
            plan.validate_execution(&model).unwrap();
            assert!(plan.reasons[0].contains("batch 1,"));
            assert!(!plan.reasons.iter().any(|r| r.contains("stale")));
            plan.max_seq_len = 4096;
            assert!(plan.validate_execution(&model).is_err());
            assert!(!plan.fits_in_memory);
            assert!(plan.reasons.is_empty());
            plan.max_seq_len = 512;
            plan.safe_budget_bytes = 1;
            assert!(plan.validate_execution(&model).is_err());
            assert!(!plan.fits_in_memory);
        }
    }

    fn qwen3_0_6b() -> ModelProfile {
        ModelProfile::from_config_json(
            r#"{
                "model_type": "qwen3",
                "hidden_size": 1024,
                "intermediate_size": 3072,
                "num_hidden_layers": 28,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": 151936,
                "max_position_embeddings": 40960,
                "tie_word_embeddings": true
            }"#,
        )
        .unwrap()
    }

    fn qwen3_8b() -> ModelProfile {
        ModelProfile::from_config_json(
            r#"{
                "model_type": "qwen3",
                "hidden_size": 4096,
                "intermediate_size": 12288,
                "num_hidden_layers": 36,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": 151936,
                "max_position_embeddings": 40960,
                "tie_word_embeddings": false
            }"#,
        )
        .unwrap()
    }

    fn qwen35_35b_moe() -> ModelProfile {
        ModelProfile::from_config_json(
            r#"{
                "model_type": "qwen3_5_moe",
                "text_config": {
                    "model_type": "qwen3_5_moe_text",
                    "hidden_size": 2048,
                    "moe_intermediate_size": 512,
                    "num_hidden_layers": 40,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 4,
                    "head_dim": 256,
                    "vocab_size": 248320,
                    "max_position_embeddings": 262144,
                    "num_experts": 256,
                    "num_experts_per_tok": 8
                }
            }"#,
        )
        .unwrap()
    }

    fn llama_70b() -> ModelProfile {
        ModelProfile::from_config_json(
            r#"{
                "model_type": "llama",
                "hidden_size": 8192,
                "intermediate_size": 28672,
                "num_hidden_layers": 80,
                "num_attention_heads": 64,
                "num_key_value_heads": 8,
                "vocab_size": 128256,
                "max_position_embeddings": 131072,
                "tie_word_embeddings": false
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn small_model_on_16gb_air_uses_bf16_lora_and_cce() {
        let hw = HardwareProfile::from_unified_memory_gib("Apple M4", 16, false);
        let plan = plan_training(&hw, &qwen3_0_6b(), &PlanGoal::default());
        assert!(plan.fits_in_memory);
        assert_eq!(plan.mode, PlannedMode::LoraBf16);
        assert!(plan.cut_cross_entropy);
        assert!(plan.sequence_packing);
        assert!(plan.batch_size >= 2);
        assert!(plan.estimated_peak_bytes <= plan.safe_budget_bytes);
    }

    #[test]
    fn qwen3_8b_on_16gb_air_auto_drops_to_qlora_nf4() {
        let hw = HardwareProfile::from_unified_memory_gib("Apple M4", 16, false);
        let plan = plan_training(&hw, &qwen3_8b(), &PlanGoal::default());
        assert!(plan.fits_in_memory);
        assert!(matches!(
            plan.mode,
            PlannedMode::QloraNf4 | PlannedMode::QloraNf4DoubleQuant
        ));
        assert!(plan.cut_cross_entropy);
        assert!(plan.gradient_checkpointing);
        assert!(plan.estimated_peak_bytes <= plan.safe_budget_bytes);
    }

    #[test]
    fn qwen3_8b_on_128gb_m4_max_uses_bf16_lora_with_large_batch() {
        let hw = HardwareProfile::from_unified_memory_gib("Apple M4 Max", 128, false);
        let plan = plan_training(&hw, &qwen3_8b(), &PlanGoal::default());
        assert!(plan.fits_in_memory);
        assert_eq!(plan.mode, PlannedMode::LoraBf16);
        assert!(plan.batch_size >= 4);
        assert!(plan.estimated_peak_bytes <= plan.safe_budget_bytes);
    }

    #[test]
    fn gdn_moe_disables_packing_and_caps_seq_len() {
        let hw = HardwareProfile::from_unified_memory_gib("Apple M5 Max", 64, true);
        let model = qwen35_35b_moe();
        assert!(model.is_moe());
        assert!(model.is_gdn_hybrid);
        let plan = plan_training(&hw, &model, &PlanGoal::default());
        assert!(plan.fits_in_memory);
        assert!(!plan.sequence_packing);
        assert!(plan.max_seq_len <= 512);
        assert!(plan.cut_cross_entropy);
        // NAX/M5 prefers NVFP4 when QLoRA is needed.
        assert!(matches!(
            plan.mode,
            PlannedMode::LoraBf16 | PlannedMode::QloraFp4
        ));
    }

    #[test]
    fn llama_70b_recommends_streamed_on_36gb_and_qlora_on_128gb() {
        let m4_pro_36 = HardwareProfile::from_unified_memory_gib("Apple M4 Pro", 36, false);
        let plan_36 = plan_training(&m4_pro_36, &llama_70b(), &PlanGoal::default());
        assert!(plan_36.fits_in_memory);
        assert!(!plan_36.sequence_packing && !plan_36.cut_cross_entropy);
        assert_eq!(plan_36.optimizer, OptimizerType::AdamW);
        let mut effective = plan_36.clone();
        effective.validate_execution(&llama_70b()).unwrap();
        assert_eq!(effective.estimated_peak_bytes, plan_36.estimated_peak_bytes);
        assert_eq!(plan_36.mode, PlannedMode::StreamedLora);

        let m4_max_128 = HardwareProfile::from_unified_memory_gib("Apple M4 Max", 128, false);
        let plan_128 = plan_training(&m4_max_128, &llama_70b(), &PlanGoal::default());
        assert!(plan_128.fits_in_memory);
        assert!(matches!(
            plan_128.mode,
            PlannedMode::QloraNf4 | PlannedMode::QloraNf4DoubleQuant | PlannedMode::QloraFp4
        ));
        assert!(plan_128.estimated_peak_bytes <= plan_128.safe_budget_bytes);
    }

    #[test]
    fn qwen3_0_8b_auto_does_not_bloat_on_128gb_mac() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let hw = HardwareProfile::from_unified_memory_gib("Apple M4 Max", 128, false);
        let qwen3_0_8b = ModelProfile::from_config_json(
            r#"{
                "model_type": "qwen3",
                "hidden_size": 1024,
                "intermediate_size": 3072,
                "num_hidden_layers": 28,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": 151936,
                "max_position_embeddings": 40960,
                "tie_word_embeddings": true
            }"#,
        )
        .unwrap();
        let plan = plan_training(&hw, &qwen3_0_8b, &PlanGoal::default());
        assert!(plan.fits_in_memory);
        assert_eq!(plan.mode, PlannedMode::LoraBf16);
        assert!(
            plan.batch_size >= 2 && plan.batch_size <= 4,
            "got bs={}",
            plan.batch_size
        );
        assert!(
            plan.estimated_peak_bytes < 8 * GIB,
            "got peak={}",
            plan.estimated_peak_bytes
        );
    }
}
