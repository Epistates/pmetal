#![allow(unsafe_code)]

//! Dynamic weight ANE trainer — compile once, train forever.
//!
//! The kernels compile once at startup; weight updates are `memcpy` into
//! fp32 IOSurfaces. Zero recompilation after init.
//!
//! # Architecture
//!
//! ```text
//! ┌────────────────┐    ┌───────────────────┐    ┌──────────┐
//! │  CPU (vDSP)    │    │ IOSurface (fp32)   │    │   ANE    │
//! │  RMSNorm fwd   │───►│ act + weights      │───►│ matmul   │
//! │  SiLU deriv    │    │ per-ch interleaved  │    │ softmax  │
//! │  CrossEntropy  │◄───│ output results      │◄───│ sigmoid  │
//! │  Adam          │    └───────────────────┘    └──────────┘
//! │  cblas dW      │
//! └────────────────┘
//! ```

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use tracing::{debug, info};

use crate::accelerate;
use crate::ane::checkpoint::{self as ane_checkpoint, Checkpoint};
use crate::ane::dynamic_kernel::{self, DynamicKernelConfig, DynamicKernelOutput};
use crate::ane::iosurface::IoSurface;
use crate::ane::kernel::{self, TransformerKernelConfig};
use crate::ane::loss::{AneTrainingLoss, CrossEntropyLoss, IGNORE_INDEX};
use crate::ane::runtime::{AneModel, AneRuntime};
use crate::ane::scratch::{
    BackwardScratch, BackwardScratchIds, backward_scratch_entries, backward_scratch_ids,
};
use crate::buffer::{BufferUsage, MetalBuffer};
use crate::context::MetalContext;
use crate::error::{MetalError, Result};
use crate::kernels::BatchedCommandBuffer;
use crate::kernels::dw_gemm::{DwGemm, GPU_DW_MIN_DIM, ScratchPool};
use pmetal_core::adamw::{AdamWStepScalars, adamw_update};
use pmetal_core::{LearningRateScheduler, LrSchedulerType};

/// Maximum ANE kernel compilations permitted per process in `DynamicAneTrainer`,
/// staying safely below Apple's ~119-compile per-process ANE compiler limit.
pub const MAX_COMPILES_PER_PROCESS: usize = 100;

/// A target [`DynamicAneTrainer::train_batch`] leaves out of the loss:
/// padding, and prompt tokens a dataset masks with `-100`.
pub const IGNORE_TARGET: u16 = u16::MAX;

/// Configuration for the dynamic ANE trainer.
///
/// No `max_compiles` or `exhaustion_strategy` — those are irrelevant when
/// kernels compile exactly once. `accum_steps` controls gradient accumulation
/// before each Adam update.
#[derive(Debug, Clone)]
pub struct DynamicAneTrainerConfig {
    /// Model dimension.
    pub dim: usize,
    /// FFN hidden dimension.
    pub hidden_dim: usize,
    /// Number of attention heads.
    pub n_heads: usize,
    /// Number of key/value heads (GQA/MQA). Defaults to `n_heads` (MHA).
    pub n_kv_heads: usize,
    /// Per-head dimension. If `None`, computed as `dim / n_heads`.
    /// Models like Qwen3 use `head_dim=128` even when `dim/n_heads=64`.
    pub head_dim: Option<usize>,
    /// Number of transformer layers.
    pub n_layers: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Sequence length.
    pub seq_len: usize,
    /// Learning rate.
    pub learning_rate: f32,
    /// Adam beta1.
    pub adam_beta1: f32,
    /// Adam beta2.
    pub adam_beta2: f32,
    /// Adam epsilon.
    pub adam_eps: f32,
    /// Decoupled weight decay for the projection and embedding weights
    /// (RMSNorm weights are not decayed).
    pub weight_decay: f32,
    /// Gradient clipping norm.
    pub gradient_clip_norm: f32,
    /// Number of gradient accumulation steps per batch.
    pub accum_steps: usize,
    /// Warmup steps for cosine LR schedule.
    pub warmup_steps: usize,
    /// Minimum LR ratio for cosine decay.
    pub min_lr_ratio: f32,
    /// RMSNorm epsilon, used by both the CPU paths and the ANE kernels.
    /// Default: 1e-6.
    pub rms_norm_eps: f32,
    /// RoPE base frequency, from the checkpoint's `rope_theta`. Default: 1e6
    /// (Qwen's); Llama 2 uses 1e4 and Llama 3 5e5.
    pub rope_theta: f32,
    /// Loss scaling factor. Multiplies dlogits before backward and divides
    /// gradients after accumulation, against fp16 underflow in the ANE
    /// kernels. The trainer already scales by `seq_len` (see `grad_scale`);
    /// this applies on top. Default: 1.0.
    pub loss_scale: f32,
    /// Optional separate learning rate for embeddings. If `None`, uses base LR.
    /// Embeddings benefit from lower LR to prevent divergence from sparse
    /// token updates and magnitude drift through many layers.
    pub embedding_lr: Option<f32>,
}

impl Default for DynamicAneTrainerConfig {
    fn default() -> Self {
        Self {
            dim: 768,
            hidden_dim: 2048,
            n_heads: 12,
            n_kv_heads: 12,
            head_dim: None,
            n_layers: 12,
            vocab_size: 32000,
            seq_len: 256,
            learning_rate: 3e-4,
            adam_beta1: 0.9,
            adam_beta2: 0.999,
            adam_eps: 1e-8,
            weight_decay: 0.0,
            gradient_clip_norm: 1.0,
            accum_steps: 10,
            warmup_steps: 100,
            min_lr_ratio: 0.1,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            loss_scale: 1.0,
            embedding_lr: None,
        }
    }
}

/// Vocabulary compaction map for classifier speedup.
///
/// Reduces full vocab (e.g. 32K) to only tokens actually seen in training data
/// (e.g. ~9K), yielding ~3.5x speedup on the classifier matmul + cross-entropy.
/// Built once at training start from all batch tokens.
pub struct VocabMap {
    /// Number of active (compacted) tokens.
    pub compact_vocab: usize,
    /// Maps full vocab id → compact id (-1 if token unused).
    full_to_compact: Vec<i32>,
    /// Maps compact id → full vocab id.
    compact_to_full: Vec<usize>,
}

impl VocabMap {
    /// Build a VocabMap by scanning all tokens in the training batches.
    pub fn from_batches(batches: &[Vec<(Vec<u16>, Vec<u16>)>], full_vocab: usize) -> Self {
        let mut used = vec![false; full_vocab];
        for batch in batches {
            for (input, target) in batch {
                for &tok in input.iter().chain(target.iter()) {
                    let idx = tok as usize;
                    if idx < full_vocab {
                        used[idx] = true;
                    }
                }
            }
        }
        Self::from_used(used)
    }

    /// Build a VocabMap from u32 token IDs (supports vocab > 65536).
    ///
    /// Use this for models like Qwen3 (vocab_size=151936) where token IDs
    /// exceed the u16 range. After building the map, call `remap_u32` to
    /// convert u32 IDs to compact u16 IDs for ANE consumption.
    pub fn from_token_ids(token_ids: &[u32], full_vocab: usize) -> Self {
        let mut used = vec![false; full_vocab];
        for &tok in token_ids {
            let idx = tok as usize;
            if idx < full_vocab {
                used[idx] = true;
            }
        }
        Self::from_used(used)
    }

    fn from_used(used: Vec<bool>) -> Self {
        let full_vocab = used.len();
        let mut full_to_compact = vec![-1i32; full_vocab];
        let mut compact_to_full = Vec::new();
        for (i, &u) in used.iter().enumerate() {
            if u {
                full_to_compact[i] = compact_to_full.len() as i32;
                compact_to_full.push(i);
            }
        }
        let compact_vocab = compact_to_full.len();
        Self {
            compact_vocab,
            full_to_compact,
            compact_to_full,
        }
    }

    /// Remap a slice of full-vocab token ids to compact ids. [`IGNORE_TARGET`]
    /// passes through.
    pub fn remap_tokens(&self, tokens: &[u16]) -> Vec<u16> {
        tokens
            .iter()
            .map(|&t| {
                if t == IGNORE_TARGET {
                    return t;
                }
                let c = self.full_to_compact[t as usize];
                debug_assert!(c >= 0, "Token {} not in VocabMap", t);
                c as u16
            })
            .collect()
    }

    /// Remap u32 full-vocab token ids to compact u16 ids.
    ///
    /// For large-vocab models (vocab > 65536), this avoids the u16 truncation
    /// that would corrupt token IDs if cast directly.
    pub fn remap_u32(&self, tokens: &[u32]) -> Vec<u16> {
        tokens
            .iter()
            .map(|&t| {
                let idx = t as usize;
                debug_assert!(
                    idx < self.full_to_compact.len(),
                    "Token {} out of range (vocab={})",
                    t,
                    self.full_to_compact.len()
                );
                let c = self.full_to_compact[idx];
                debug_assert!(c >= 0, "Token {} not in VocabMap", t);
                c as u16
            })
            .collect()
    }
}

/// Per-layer tensors the training engine reads; a checkpoint must supply all.
const TRAINER_LAYER_TENSORS: [&str; 9] = [
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.down_proj.weight",
    "mlp.up_proj.weight",
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
];

impl DynamicAneTrainerConfig {
    /// Whether the ANE training engine implements this model.
    ///
    /// The training kernels are Llama-shaped: SiLU-gated FFN, no per-head q/k
    /// norm, plain RoPE, logits from the embedding matrix. That rules out
    /// Qwen3 (per-head q/k norm, which the loader never reads) as well as the
    /// hybrid, MoE and scaled-RoPE models; see `super::checkpoint`.
    pub fn is_ane_trainable(config_json: &serde_json::Value) -> std::result::Result<(), String> {
        super::checkpoint::check_model_type(config_json, &["llama", "mistral"], "training")?;
        super::checkpoint::check_shared_limits(config_json, "training")
    }

    /// The model-shape fields of a Hugging Face `config.json` (dimensions,
    /// head layout, layer and vocabulary counts, RMSNorm epsilon and RoPE
    /// base), the rest at their defaults, once the model passes
    /// [`is_ane_trainable`](Self::is_ane_trainable).
    ///
    /// `rope_theta` is read from the key of that name or from
    /// `rope_parameters`, where newer Transformers write it; a config that
    /// names none gets Llama's and Mistral's default, 10 000. Reading only
    /// the old key rotated every position of a model that wrote the new one
    /// at the wrong frequency.
    pub fn from_model_config(config_json: &serde_json::Value) -> std::result::Result<Self, String> {
        Self::is_ane_trainable(config_json)?;
        let int = |key: &str| -> std::result::Result<Option<usize>, String> {
            match config_json.get(key) {
                None | Some(serde_json::Value::Null) => Ok(None),
                Some(v) => v
                    .as_u64()
                    .map(|v| Some(v as usize))
                    .ok_or_else(|| format!("config.json: '{key}' is not a count")),
            }
        };
        let need = |key: &str| -> std::result::Result<usize, String> {
            int(key)?.ok_or_else(|| format!("config.json missing '{key}'"))
        };
        let n_heads = need("num_attention_heads")?;
        Ok(Self {
            dim: need("hidden_size")?,
            hidden_dim: need("intermediate_size")?,
            n_heads,
            n_kv_heads: int("num_key_value_heads")?.unwrap_or(n_heads),
            head_dim: int("head_dim")?,
            n_layers: need("num_hidden_layers")?,
            vocab_size: need("vocab_size")?,
            rms_norm_eps: config_json
                .get("rms_norm_eps")
                .and_then(|v| v.as_f64())
                .map_or(1e-6, |v| v as f32),
            rope_theta: super::checkpoint::rope_theta(config_json).map_or(10_000.0, |v| v as f32),
            ..Self::default()
        })
    }
}

/// Per-layer weight storage (f32, row-major).
/// One layer's weights. `w*` are `[out, in]`, as checkpoints store them and
/// as the weight gradients come out; `w*_t` are `[in, out]`.
///
/// A packed weight is read as `[in, out]` relative to the activation it
/// multiplies (see `IoSurface::write_packed_f32`), so a forward projection
/// takes `w*_t` and an input gradient, which multiplies by Wᵀ, takes `w*`.
/// The fused SDPA kernels are the exception for Wo: they transpose it
/// themselves and take `wo`.
struct LayerWeights {
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    w1: Vec<f32>,
    w2: Vec<f32>,
    w3: Vec<f32>,
    rms_att: Vec<f32>,
    rms_ffn: Vec<f32>,
    wq_t: Vec<f32>,
    wk_t: Vec<f32>,
    wv_t: Vec<f32>,
    wo_t: Vec<f32>,
    w1_t: Vec<f32>,
    w2_t: Vec<f32>,
    w3_t: Vec<f32>,
}

/// A weight's checkpoint name, its two Adam moments and its shape.
type AdamEntry<'a> = (String, &'a mut Vec<f32>, &'a mut Vec<f32>, Vec<usize>);

/// Adam state for a single parameter, stepped on the host by
/// [`adamw_update`], the arithmetic of the device AdamW in
/// `pmetal-runtime` (the ANE trainer keeps its weights in host memory).
struct AdamParam {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamParam {
    fn new(n: usize) -> Self {
        Self {
            m: vec![0.0; n],
            v: vec![0.0; n],
        }
    }
}

/// Per-layer Adam optimizer state.
struct LayerAdamState {
    wq: AdamParam,
    wk: AdamParam,
    wv: AdamParam,
    wo: AdamParam,
    w1: AdamParam,
    w2: AdamParam,
    w3: AdamParam,
    rms_att: AdamParam,
    rms_ffn: AdamParam,
}

/// Per-layer gradient accumulators.
///
/// Weight gradient fields (wq..w3) are `MetalBuffer<f32>` with `Shared` storage,
/// enabling zero-copy access from both the Metal GPU (dW GEMM accumulation) and
/// CPU (scale_inplace, sum_of_squares, adamw_update via `.as_mut_slice()`).
///
/// RMSNorm gradient fields remain `Vec<f32>` because they are tiny (dim elements)
/// and only written on CPU.
struct LayerGradients {
    wq: MetalBuffer<f32>,
    wk: MetalBuffer<f32>,
    wv: MetalBuffer<f32>,
    wo: MetalBuffer<f32>,
    w1: MetalBuffer<f32>,
    w2: MetalBuffer<f32>,
    w3: MetalBuffer<f32>,
    rms_att: Vec<f32>,
    rms_ffn: Vec<f32>,
}

impl LayerGradients {
    fn zero(&mut self) {
        self.wq.as_mut_slice().fill(0.0);
        self.wk.as_mut_slice().fill(0.0);
        self.wv.as_mut_slice().fill(0.0);
        self.wo.as_mut_slice().fill(0.0);
        self.w1.as_mut_slice().fill(0.0);
        self.w2.as_mut_slice().fill(0.0);
        self.w3.as_mut_slice().fill(0.0);
        self.rms_att.fill(0.0);
        self.rms_ffn.fill(0.0);
    }
}

/// Per-layer saved activations (f32, channel-first [D, S]).
struct LayerActivations {
    layer_in: Vec<f32>,
    /// Pre-norm for the attention block: RMSNorm(layer_in).
    xnorm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    o_out: Vec<f32>,
    /// Residual after attention: x2 = layer_in + o_out.
    x2: Vec<f32>,
    /// Pre-norm for the FFN block: RMSNorm(x2).
    ///
    /// Computed on CPU so the backward pass can form dW1 = dh1 @ x2norm^T
    /// and dW3 = dh3 @ x2norm^T correctly. The fused ANE FFN kernel also
    /// computes this norm internally but does not surface it as a tap.
    x2norm: Vec<f32>,
    h1: Vec<f32>,
    h3: Vec<f32>,
    silu_out: Vec<f32>,
    ffn_out: Vec<f32>,
}

/// Step timing metrics for dashboard integration.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct StepTimings {
    /// Time spent in RMSNorm forward/backward (CPU vDSP).
    pub rmsnorm_us: u64,
    /// Time spent in ANE forward passes.
    pub ane_fwd_us: u64,
    /// Time spent in ANE backward passes.
    pub ane_bwd_us: u64,
    /// Time spent writing to IOSurfaces.
    pub io_write_us: u64,
    /// Time spent reading from IOSurfaces.
    pub io_read_us: u64,
    /// Time spent in async cblas dW accumulation.
    pub cblas_dw_us: u64,
    /// Time spent in Adam optimizer update.
    pub adam_us: u64,
    /// Total step time.
    pub total_us: u64,
}

/// Compiled ANE kernels (shared across all layers).
///
/// Uses decomposed single-projection kernels indexed by `(IC, OC)` shape,
/// plus attention-only and backward kernels. Each projection is a simple
/// single-matmul kernel that compiles reliably at any model scale.
struct DynamicKernels {
    /// Projection kernels indexed by (input_channels, output_channels).
    projections: HashMap<(usize, usize), AneModel>,
    /// Fused SDPA forward (RMSNorm + QKV + Attn + Wo).
    /// `None` when decomposed attention is used (attention matrix too large for ANE SRAM).
    sdpa_fwd: Option<AneModel>,
    /// Fused FFN forward (RMSNorm + W1 + W3 + SiLU + W2).
    /// `None` when decomposed FFN is used (hidden_dim too large for ANE SRAM).
    ffn_fwd: Option<AneModel>,
    /// SDPA backward part 1 (dV, probs, dp).
    /// `None` when decomposed attention is used.
    sdpa_bwd1: Option<AneModel>,
    /// SDPA backward part 2 (dQ, dK).
    /// `None` when decomposed attention is used.
    sdpa_bwd2: Option<AneModel>,
    /// FFN backward W2^T (`None` on UltraFusion variant-B sets that reuse primary backward kernels).
    ffn_bwd_w2t: Option<AneModel>,
    /// FFN backward W1^T + W3^T (`None` on UltraFusion variant-B sets that reuse primary backward kernels).
    ffn_bwd_w13t: Option<AneModel>,
}

/// IOSurface pool for the decomposed dynamic pipeline.
struct DynIoPool {
    /// Projection IO surfaces indexed by (IC, OC).
    proj_inputs: HashMap<(usize, usize), IoSurface>,
    proj_outputs: HashMap<(usize, usize), IoSurface>,
    /// Fused forward IOSurfaces.
    sdpa_fwd_in: IoSurface,
    sdpa_fwd_out: IoSurface,
    ffn_fwd_in: IoSurface,
    ffn_fwd_out: IoSurface,
    /// SDPA backward IO surfaces (fp16).
    sdpa_bwd1_in: IoSurface,
    sdpa_bwd1_out: IoSurface,
    sdpa_bwd2_in: IoSurface,
    sdpa_bwd2_out: IoSurface,
    /// FFN backward IO surfaces.
    ffn_bwd_w2t_in: IoSurface,
    ffn_bwd_w2t_out: IoSurface,
    ffn_bwd_w13t_in: IoSurface,
    ffn_bwd_w13t_out: IoSurface,
}

/// Reusable per-step working buffers for [`DynamicAneTrainer::train_step_weighted`]
/// and [`DynamicAneTrainer::forward_layer`].
///
/// Pre-allocated lazily on first step and reused across micro-steps so the
/// classifier `[vocab, seq]` logit/gradient buffers (~150 MB+ on large-vocab
/// models) and per-layer ANE tap readback buffers do not trigger `mmap`/`munmap`
/// page-fault storms on every micro-step.
struct StepBuffers {
    x: Vec<f32>,
    x_final: Vec<f32>,
    logits: Vec<f32>,
    dlogits: Vec<f32>,
    dx: Vec<f32>,
    dy_final: Vec<f32>,
    sdpa_taps: Vec<f32>,
    ffn_taps: Vec<f32>,
    compact_embed: Vec<f32>,
    compact_embed_grad: Vec<f32>,
}

impl StepBuffers {
    fn new(d: usize, h: usize, s: usize, v: usize, qd: usize, kvd: usize) -> Self {
        let sdpa_out_ch = d + 2 * qd + 2 * kvd;
        Self {
            x: vec![0.0; d * s],
            x_final: vec![0.0; d * s],
            logits: vec![0.0; v * s],
            dlogits: vec![0.0; v * s],
            dx: vec![0.0; d * s],
            dy_final: vec![0.0; d * s],
            sdpa_taps: vec![0.0; sdpa_out_ch * s],
            ffn_taps: vec![0.0; 3 * h * s],
            compact_embed: Vec::new(),
            compact_embed_grad: Vec::new(),
        }
    }
}

/// Dynamic weight ANE trainer. Compiles 9+ kernels once, then trains forever.
pub struct DynamicAneTrainer {
    config: DynamicAneTrainerConfig,
    kernel_config: TransformerKernelConfig,
    layer_weights: Vec<LayerWeights>,
    kernels: Option<DynamicKernels>,
    io_pool: Option<DynIoPool>,
    layer_acts: Vec<LayerActivations>,
    layer_grads: Vec<LayerGradients>,
    layer_adam: Vec<LayerAdamState>,
    embed_weights: Vec<f32>,
    embed_grad: Vec<f32>,
    embed_adam: AdamParam,
    rms_final: Vec<f32>,
    rms_final_grad: Vec<f32>,
    rms_final_adam: AdamParam,
    adam_t: usize,
    /// The learning rate the last optimizer step used.
    last_lr: f32,
    /// Positions that counted in the last batch's loss.
    last_batch_tokens: usize,
    compile_count: usize,
    /// GPU dW GEMM dispatcher (None if dim < GPU_DW_MIN_DIM or Metal init fails).
    gpu_dw: Option<DwGemm>,
    /// Staging buffers for the activation copies (A and B operands) of the
    /// step's dW GEMMs. Every GEMM queued into the step's command buffer gets
    /// its own pair, reset once the buffer has executed.
    dw_scratch: Option<ScratchPool>,
    /// Metal context for GPU dW path.
    metal_ctx: Option<Arc<MetalContext>>,
    /// Latest step timings.
    pub last_timings: StepTimings,
    /// Pre-allocated backward scratch pool (initialized in compile_kernels).
    bwd_scratch: Option<BackwardScratch>,
    /// Scratch region IDs for backward_layer.
    bwd_ids: Option<BackwardScratchIds>,
    /// Lazily allocated reusable step working buffers (logits, dlogits, taps).
    step_bufs: Option<StepBuffers>,
    /// Pluggable loss function (default: CrossEntropyLoss).
    loss_fn: Option<Box<dyn AneTrainingLoss>>,
    /// Use decomposed attention (ANE projections + Accelerate BLAS attention)
    /// instead of fused SDPA kernel. Enabled automatically when the attention
    /// matrix exceeds ANE SRAM capacity (~4 MB threshold).
    decomposed_attn: bool,
    /// Use decomposed FFN (ANE projections + CPU SiLU) instead of fused FFN
    /// kernel. Enabled automatically when hidden_dim × seq exceeds ANE SRAM.
    decomposed_ffn: bool,
    /// Maps the compact ids `train_batch` takes back to the model's own.
    vocab_map: Option<VocabMap>,
    // --- ANE throughput degradation detection ---
    /// Baseline hardware execution time (ns) from first 5 calibration steps.
    /// `None` until the calibration window is filled.
    baseline_hw_ns: Option<u64>,
    /// Ring buffer of the last 8 `hw_execution_time_ns` samples from the SDPA
    /// forward kernel (or largest fused projection kernel in decomposed mode).
    hw_ring: VecDeque<u64>,
    /// Total ANE dispatches recorded since the last kernel refresh.
    total_ane_evals: u64,
    /// Training step number at which kernels were last compiled / refreshed.
    last_refresh_step: usize,
    /// Fraction above baseline that triggers a kernel refresh (default 1.15 = 15%).
    refresh_threshold: f32,
    /// Maximum ANE dispatches before a proactive safety refresh (default 25 000).
    /// Doubled when dual-die alternation is active (Ultra chips).
    max_evals_before_refresh: u64,
    // --- Dual-die ANE alternation (UltraFusion / M3/M4/M5 Ultra) ---
    /// Second set of compiled kernels for dual-die alternation (Ultra only).
    ///
    /// The MIL programs in this set are trivially different (variant=1 no-op)
    /// from the primary set so the ANE daemon assigns them to the second die.
    kernels_b: Option<DynamicKernels>,
    /// Second IOSurface pool paired with `kernels_b`.
    io_pool_b: Option<DynIoPool>,
    /// Toggle: which kernel set to use this step (false = A, true = B).
    use_kernel_set_b: bool,
}

/// Encode a dW GEMM (`C += A @ B^T`) into a BatchedCommandBuffer (GPU path),
/// or fall back to cblas GEMM (CPU path).
///
/// Free function to avoid borrow conflicts with `backward_layer`, which holds
/// immutable borrows on `self.kernels` / `self.io_pool` while dispatching GEMMs.
#[allow(clippy::too_many_arguments)]
fn encode_dw_gemm(
    gpu_dw: Option<&DwGemm>,
    scratch: Option<&ScratchPool>,
    batch: Option<&mut BatchedCommandBuffer>,
    a_data: &[f32],
    b_data: &[f32],
    c_buf: &MetalBuffer<f32>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    if let (Some(dw), Some(scratch), Some(batch)) = (gpu_dw, scratch, batch) {
        // GPU path: stage the activations in buffers of their own (the batch
        // runs after every one of its GEMMs has been encoded), encode the GEMM.
        dw.queue_gemm_accum_staged(batch, scratch, a_data, b_data, c_buf, m, n, k, 1.0, 1.0)?;
    } else {
        // CPU cblas fallback: no GPU batch is active (`gpu_dw`/`batch` are None),
        // and the trainer owns `c_buf` exclusively for this backward step.
        #[allow(unsafe_code)]
        let c_slice = unsafe { c_buf.as_mut_slice_unchecked() };
        accelerate::gemm(a_data, b_data, c_slice, m, n, k, 1.0, 1.0, false, true);
    }
    Ok(())
}

mod backward;
mod checkpoint;
mod forward;
mod init;
mod step;

/// Write f32 `tensors` (name, data, shape) to `path` as one safetensors file.
///
/// Written beside the destination and renamed over it, so a run killed
/// mid-write (or a full disk) leaves the previous checkpoint intact.
fn write_f32_safetensors(
    tensors: &[(String, &[f32], Vec<usize>)],
    path: &std::path::Path,
) -> Result<()> {
    use safetensors::{Dtype, tensor::TensorView};

    let views = tensors
        .iter()
        .map(|(name, data, shape)| {
            let bytes: &[u8] = zerocopy::IntoBytes::as_bytes(*data);
            TensorView::new(Dtype::F32, shape.clone(), bytes)
                .map(|view| (name.as_str(), view))
                .map_err(|e| MetalError::InvalidConfig(format!("tensor {name}: {e}")))
        })
        .collect::<Result<Vec<_>>>()?;
    let metadata = std::collections::HashMap::from([("format".to_string(), "pt".to_string())]);
    let name = path.file_name().map_or_else(
        || "checkpoint".into(),
        |name| name.to_string_lossy().into_owned(),
    );
    let partial = path.with_file_name(format!(".{name}.partial"));
    let written = safetensors::serialize_to_file(views, Some(metadata), &partial)
        .map_err(|e| e.to_string())
        .and_then(|()| std::fs::rename(&partial, path).map_err(|e| e.to_string()));
    written.map_err(|e| {
        let _ = std::fs::remove_file(&partial);
        MetalError::InvalidConfig(format!("Failed to write {}: {e}", path.display()))
    })
}

/// Transpose a [rows, cols] row-major matrix to [cols, rows].
fn transpose_weight(src: &[f32], dst: &mut [f32], rows: usize, cols: usize) {
    debug_assert_eq!(src.len(), rows * cols);
    debug_assert_eq!(dst.len(), rows * cols);
    accelerate::matrix_transpose(dst, src, rows, cols);
}

#[cfg(test)]
mod tests;
