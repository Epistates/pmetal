//! Text generation on the ANE, built on [`super::extend`].
//!
//! The model's layers run as a few multi-layer extend programs over a KV cache
//! held in IOSurfaces, the final norm and logits as one more program, and the
//! token embedding is a lookup in an fp16 table on the CPU. Weights come
//! straight from a Hugging Face checkpoint, int8 by default, and compile once:
//! Apple's ANE service caches the programs for later runs.
//!
//! Every pass carries up to `width` tokens for about the cost of one, so a
//! prompt goes through `width` tokens at a time.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder};

use crate::ane::checkpoint::{self, Checkpoint};
use crate::ane::coexec::{AneGpuCoExecutor, CoExecConfig, CoExecSurface, DEFAULT_MIN_ANE_WIDTH};
use crate::ane::extend::{
    ExtendConfig, ExtendModel, LayerWeights, WeightFormat, gen_lm_head, lm_head_pieces,
};
use crate::ane::iosurface::IoSurface;
use crate::ane::runtime::{AneModel, AneRuntime};
use crate::buffer::{BufferUsage, MetalBuffer};
use crate::context::MetalContext;
use crate::error::{MetalError, Result};
use crate::kernels::metal4_ops::{Metal4Matmul, Metal4MatmulDtype};

/// Minimum prompt length before opt-in ANE+GPU co-execution activates.
pub const COEXEC_MIN_PROMPT_LEN: usize = 64;

/// Return whether ANE+GPU co-execution should run for the given request shape.
#[inline]
#[must_use]
pub fn should_use_gpu_coexec(
    enable_gpu_coexec: bool,
    prompt_len: usize,
    total_cols: usize,
) -> bool {
    enable_gpu_coexec && prompt_len >= COEXEC_MIN_PROMPT_LEN && total_cols >= DEFAULT_MIN_ANE_WIDTH
}

/// Manages reusable zero-copy `f16` co-execution surfaces, quarantine/reallocation
/// of poisoned surfaces, and clean downgrade to pure ANE on any GPU error.
struct CoExecSurfaceGuard {
    executor: AneGpuCoExecutor,
    input_surface: Option<CoExecSurface>,
    output_surface: Option<CoExecSurface>,
    downgraded: bool,
    quarantined_count: usize,
}

impl CoExecSurfaceGuard {
    fn new(executor: AneGpuCoExecutor) -> Self {
        Self {
            executor,
            input_surface: None,
            output_surface: None,
            downgraded: false,
            quarantined_count: 0,
        }
    }

    #[inline]
    fn is_active(&self) -> bool {
        !self.downgraded
    }

    fn ensure_surfaces(
        &mut self,
        input_cols: usize,
        output_cols: usize,
        inner_dim: usize,
    ) -> Result<(&CoExecSurface, &CoExecSurface)> {
        let need_input = match &self.input_surface {
            Some(s) if !s.is_poisoned() && s.cols() == input_cols && s.inner_dim() == inner_dim => {
                false
            }
            Some(s) => {
                if s.is_poisoned() {
                    self.quarantined_count += 1;
                }
                true
            }
            None => true,
        };
        if need_input {
            self.input_surface = None;
            self.input_surface = Some(
                self.executor
                    .alloc_shared_surface_f16(input_cols, inner_dim, false)?,
            );
        }

        let need_output = match &self.output_surface {
            Some(s)
                if !s.is_poisoned() && s.cols() == output_cols && s.inner_dim() == inner_dim =>
            {
                false
            }
            Some(s) => {
                if s.is_poisoned() {
                    self.quarantined_count += 1;
                }
                true
            }
            None => true,
        };
        if need_output {
            self.output_surface = None;
            self.output_surface = Some(self.executor.alloc_shared_surface_f16(
                output_cols,
                inner_dim,
                false,
            )?);
        }

        let inp = self.input_surface.as_ref().ok_or_else(|| {
            MetalError::ExecutionFailed("coexec input surface allocation missing".to_string())
        })?;
        let out = self.output_surface.as_ref().ok_or_else(|| {
            MetalError::ExecutionFailed("coexec output surface allocation missing".to_string())
        })?;
        Ok((inp, out))
    }

    fn quarantine_and_downgrade(&mut self, err: &MetalError) {
        let had_poisoned = self
            .input_surface
            .as_ref()
            .is_some_and(CoExecSurface::is_poisoned)
            || self
                .output_surface
                .as_ref()
                .is_some_and(CoExecSurface::is_poisoned);
        if had_poisoned || matches!(err, MetalError::GpuTimeout { .. }) {
            self.quarantined_count += 1;
        }
        // Drop poisoned/stale surfaces immediately so they can never be reused.
        self.input_surface = None;
        self.output_surface = None;
        self.downgraded = true;
        tracing::warn!(
            error = %err,
            quarantined_count = self.quarantined_count,
            "ANE+GPU co-execution failed; quarantined surfaces and downgraded to pure ANE"
        );
    }
}

struct GpuCoExecState {
    guard: CoExecSurfaceGuard,
    matmul: Metal4Matmul,
    head_weight: MetalBuffer<half::f16>,
    normed_input: MetalBuffer<half::f16>,
    final_norm: Vec<f32>,
}

impl GpuCoExecState {
    fn try_new(
        vocab: usize,
        dim: usize,
        width: usize,
        final_norm: &[f32],
        head_weight_f32: &[f32],
    ) -> Option<Self> {
        let ctx = match MetalContext::global() {
            Ok(ctx) => ctx,
            Err(err) => {
                tracing::warn!(error = %err, "MetalContext unavailable; keeping pure ANE execution");
                return None;
            }
        };
        let matmul = match Metal4Matmul::new(Arc::clone(&ctx), Metal4MatmulDtype::F16) {
            Ok(op) => op,
            Err(err) => {
                tracing::info!(error = %err, "Metal4Matmul unavailable; keeping pure ANE execution");
                return None;
            }
        };
        let head_f16: Vec<half::f16> = head_weight_f32
            .iter()
            .map(|&v| half::f16::from_f32(v))
            .collect();
        let head_weight = match MetalBuffer::from_slice(&ctx, &head_f16, BufferUsage::GpuReadOnly) {
            Ok(buf) => buf,
            Err(err) => {
                tracing::warn!(error = %err, "failed to allocate GPU LM-head weights; keeping pure ANE");
                return None;
            }
        };
        let normed_input = match MetalBuffer::zeros(&ctx, width * dim, BufferUsage::Shared) {
            Ok(buf) => buf,
            Err(err) => {
                tracing::warn!(error = %err, "failed to allocate coexec input buffer; keeping pure ANE");
                return None;
            }
        };
        let cfg = CoExecConfig::tuned_for_shape(vocab, width);
        let executor = AneGpuCoExecutor::new(ctx, cfg);
        let mut guard = CoExecSurfaceGuard::new(executor);
        if let Err(err) = guard.ensure_surfaces(dim, vocab, width) {
            tracing::warn!(error = %err, "failed to allocate coexec f16 surfaces; keeping pure ANE");
            return None;
        }
        Some(Self {
            guard,
            matmul,
            head_weight,
            normed_input,
            final_norm: final_norm.to_vec(),
        })
    }
}

/// How to build an [`AneLm`].
#[derive(Debug, Clone)]
pub struct AneLmOptions {
    /// Tokens per pass: a prompt goes through this many at a time, and a
    /// decode pass verifies up to this many less one guesses. Attention costs
    /// in proportion, so 16 (a DFlash block) decodes 15-25% faster than 32 on
    /// Qwen3-4B, while a prompt takes twice the passes.
    pub width: usize,
    /// KV cache slots: the longest prompt plus output the model can run.
    /// Attention reads every slot, so a smaller cache is faster.
    pub capacity: usize,
    /// Projection weight storage.
    pub weights: WeightFormat,
    /// Weight bytes per layer program, which decides how many layers each
    /// holds. About 1 GB works well.
    pub max_program_bytes: usize,
    /// Layers whose output a [`Drafter`] reads ([`Drafter::taps`]),
    /// ascending; empty for none.
    pub taps: Vec<usize>,
    /// Run FP16 overflow preflight on embedding/norm weights before ANE
    /// compilation and apply zero-overhead RMSNorm weight scaling if needed.
    pub fp16_preflight: bool,
    /// Adaptively tune the speculative draft horizon `K` using
    /// [`crate::ane::heterogeneous::AdaptiveDraftController`].
    pub adaptive_draft: bool,
    /// Opt-in concurrent ANE + Metal GPU co-execution for long prefills
    /// (`prompt_len >= 64 && total_cols >= DEFAULT_MIN_ANE_WIDTH`).
    ///
    /// Defaults to `false` (pure ANE execution unchanged). On
    /// `MetalError::GpuTimeout` or any `MetalError`, poisoned surfaces are
    /// quarantined/dropped and execution downgrades cleanly to pure ANE.
    pub enable_gpu_coexec: bool,
}

impl Default for AneLmOptions {
    fn default() -> Self {
        Self {
            width: 16,
            capacity: 2048,
            weights: WeightFormat::Int8,
            max_program_bytes: 1 << 30,
            taps: Vec::new(),
            fp16_preflight: true,
            adaptive_draft: true,
            enable_gpu_coexec: false,
        }
    }
}

/// Whether [`AneLm`] implements the model `config` (a `config.json`)
/// describes: Qwen3-shaped dense models.
pub fn check_supported(config: &serde_json::Value) -> std::result::Result<(), String> {
    checkpoint::check_model_type(config, &["qwen3"], "inference")?;
    checkpoint::check_architecture_limits(config, "inference")
}

/// How [`AneLm::generate`] decodes.
#[derive(Debug, Clone)]
pub struct GenerateOptions {
    /// Most tokens to generate.
    pub max_new: usize,
    /// Tokens that end generation (and are returned).
    pub stop: Vec<u32>,
}

/// Decides each generated token from the logits at its position.
///
/// A generation asks for its tokens in order, one call per position: the
/// tokens returned before a call are exactly the tokens that precede its
/// position. So a sampler whose decision reads the tokens before it (a
/// repetition penalty) records each token it returns, and a speculative
/// decoder never shows it a position past a guess it would reject. Only the
/// last call's token may go unused, when generation stops.
pub trait TokenSampler {
    /// The token at the next position, from its `[vocab]` logits.
    fn sample(&mut self, logits: &[f32]) -> Result<u32>;
}

/// The most likely token, the first on a tie.
pub struct Greedy;

impl TokenSampler for Greedy {
    fn sample(&mut self, logits: &[f32]) -> Result<u32> {
        Ok(argmax(logits))
    }
}

/// Guesses at what follows a context, for [`AneLm::generate`] to verify.
pub trait Drafter {
    /// Layers whose output (the residual stream after them) the drafter
    /// reads, ascending. The model must be built with them in
    /// [`AneLmOptions::taps`].
    fn taps(&self) -> &[usize] {
        &[]
    }

    /// Forget everything observed: a new generation starts.
    fn reset(&mut self) {}

    /// The tapped layers' output for the next `n` tokens of context, as they
    /// are decided: `[n, taps * dim]`, token-major, the taps in order. Every
    /// context token is observed once, in order, before a draft follows it,
    /// except the last, which [`draft`](Self::draft) is asked to continue.
    fn observe(&mut self, hidden: &[f32], n: usize) -> Result<()> {
        let _ = (hidden, n);
        Ok(())
    }

    /// Up to `max` tokens likely to follow `context`.
    fn draft(&mut self, context: &[u32], max: usize) -> Result<Vec<u32>>;
}

/// No guesses: one token per pass.
pub struct NoDraft;

impl Drafter for NoDraft {
    fn draft(&mut self, _: &[u32], _: usize) -> Result<Vec<u32>> {
        Ok(Vec::new())
    }
}

/// Prompt lookup: find the last `n` tokens earlier in the context (the
/// longest `n` from `max_ngram` down to `min_ngram` that matches) and guess
/// the tokens that followed them. No draft model; it pays off wherever
/// output repeats its input, as in code edits, quoting and structured text.
pub struct PromptLookup {
    /// Longest n-gram to match.
    pub max_ngram: usize,
    /// Shortest n-gram to match.
    pub min_ngram: usize,
}

impl Default for PromptLookup {
    fn default() -> Self {
        Self {
            max_ngram: 4,
            min_ngram: 2,
        }
    }
}

impl Drafter for PromptLookup {
    fn draft(&mut self, context: &[u32], max: usize) -> Result<Vec<u32>> {
        for n in (self.min_ngram..=self.max_ngram).rev() {
            if max == 0 || context.len() <= n {
                continue;
            }
            let tail = &context[context.len() - n..];
            // The most recent earlier occurrence.
            if let Some(at) = (0..context.len() - n)
                .rev()
                .find(|&i| &context[i..i + n] == tail)
            {
                let from = at + n;
                return Ok(context[from..(from + max).min(context.len())].to_vec());
            }
        }
        Ok(Vec::new())
    }
}

/// Statistics for one [`AneLm::generate`] call.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct GenerationStats {
    /// Prompt tokens.
    pub prompt_tokens: usize,
    /// Tokens generated.
    pub generated_tokens: usize,
    /// Seconds spent on the prompt.
    pub prefill_secs: f64,
    /// Seconds spent generating.
    pub decode_secs: f64,
    /// Of `decode_secs`, the seconds the drafter took (drafting and
    /// observing).
    pub draft_secs: f64,
    /// Decode passes run.
    pub passes: usize,
    /// Guesses verified.
    pub drafted_tokens: usize,
    /// Guesses kept.
    pub accepted_tokens: usize,
}

/// A language model compiled for the ANE.
pub struct AneLm {
    cfg: ExtendConfig,
    vocab: usize,
    layers: ExtendModel,
    head: AneModel,
    /// The logits, one surface per LM head piece, each `[rows, W]`.
    head_out: Vec<IoSurface>,
    /// Optional split in-graph ANE argmax head chunks for low-bandwidth greedy decode.
    argmax_head: Option<SplitArgmaxHead>,
    /// `[vocab, dim]` fp16.
    embed: Vec<half::f16>,
    taps: Vec<usize>,
    /// Positions the last [`step`](AneLm::step) ran, whose logits the head
    /// surfaces hold.
    last_n: usize,
    /// Whether speculative generation dynamically tunes draft horizon `K`.
    adaptive_draft: bool,
    /// Optional opt-in ANE + Metal GPU co-execution state for long prefills.
    coexec: Option<GpuCoExecState>,
    /// Active prompt length during `generate()` prefill (`0` outside prefill).
    active_prefill_len: usize,
}

/// Chunked in-graph ANE argmax LM head built from
/// [`crate::ane::lm_head::build_split_lm_head_argmax_mil`].
///
/// Outputs three tiny FP16 `[1, 1, 1, width]` surfaces per chunk
/// (`o_b`, `o_g`, `o_val`, alphabetical ANE binding order) and reconstructs
/// `local_index = o_g * ARGMAX_BLOCK_SIZE + o_b` on the host.
pub struct SplitArgmaxHead {
    plan: crate::ane::lm_head::AneSplitLmHeadPlan,
    models: Vec<AneModel>,
    out_b: Vec<IoSurface>,
    out_g: Vec<IoSurface>,
    out_val: Vec<IoSurface>,
    width: usize,
}

impl SplitArgmaxHead {
    /// Compile chunked `rmsnorm + conv + factored G×B FP16 argmax` programs for
    /// greedy decode over `[vocab, dim]` weights.
    pub fn compile(
        final_norm: &[f32],
        rms_norm_eps: f32,
        weights: &[f32],
        vocab: usize,
        dim: usize,
        width: usize,
        format: WeightFormat,
    ) -> Result<Self> {
        let plan = crate::ane::lm_head::AneSplitLmHeadPlan::new(
            vocab,
            dim,
            crate::ane::lm_head::DEFAULT_MAX_LM_HEAD_CHUNK,
        );
        let rt = AneRuntime::global()?;
        let mut models = Vec::with_capacity(plan.num_chunks());
        let mut out_b = Vec::with_capacity(plan.num_chunks());
        let mut out_g = Vec::with_capacity(plan.num_chunks());
        let mut out_val = Vec::with_capacity(plan.num_chunks());
        for range in &plan.chunks {
            let chunk_vocab = range.len();
            let slice = &weights[range.start * dim..range.end * dim];
            let ko = crate::ane::lm_head::build_split_lm_head_argmax_mil(
                final_norm,
                rms_norm_eps,
                slice,
                chunk_vocab,
                dim,
                width,
                format,
            );
            let model = rt.compile(ko.mil_text.as_bytes(), Some(&ko.weights))?;
            models.push(model);
            out_b.push(IoSurface::for_tensor(1, width)?);
            out_g.push(IoSurface::for_tensor(1, width)?);
            out_val.push(IoSurface::for_tensor(1, width)?);
        }
        Ok(Self {
            plan,
            models,
            out_b,
            out_g,
            out_val,
            width,
        })
    }

    /// Evaluate all chunks over `hidden_surface` and return global greedy
    /// token id at position `pos` (`< width`).
    pub fn argmax_at(&self, hidden_surface: &IoSurface, pos: usize) -> Result<u32> {
        assert!(pos < self.width, "position {pos} >= width {}", self.width);
        let mut winners = Vec::with_capacity(self.models.len());
        let mut b_buf = vec![0.0f32; self.width];
        let mut g_buf = vec![0.0f32; self.width];
        let mut val_buf = vec![0.0f32; self.width];
        for (((model, b_surf), g_surf), val_surf) in self
            .models
            .iter()
            .zip(&self.out_b)
            .zip(&self.out_g)
            .zip(&self.out_val)
        {
            model.evaluate(&[hidden_surface], &[b_surf, g_surf, val_surf])?;
            b_surf.read_fp16_as_f32(&mut b_buf, 0, 1, self.width);
            g_surf.read_fp16_as_f32(&mut g_buf, 0, 1, self.width);
            val_surf.read_fp16_as_f32(&mut val_buf, 0, 1, self.width);
            winners.push(crate::ane::lm_head::ChunkWinner {
                local_index: crate::ane::lm_head::decode_factored_argmax(g_buf[pos], b_buf[pos]),
                value: val_buf[pos],
            });
        }
        Ok(crate::ane::lm_head::reduce_chunk_winners(&self.plan, &winners).0)
    }
}

/// The tensors one layer reads, under `model.layers.{i}.`.
const LAYER_TENSORS: [&str; 11] = [
    "input_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "post_attention_layernorm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
];

/// What a `config.json` says about the model, checked against what the
/// engine implements and the options it's built with.
#[derive(Debug)]
struct ModelShape {
    cfg: ExtendConfig,
    n_layers: usize,
    vocab: usize,
    rope_theta: f32,
    /// Whether the logits come from the embedding table.
    tied: bool,
}

impl ModelShape {
    fn from_config(config: &serde_json::Value, opts: &AneLmOptions) -> Result<Self> {
        let invalid = |why: String| MetalError::InvalidConfig(why);
        check_supported(config).map_err(invalid)?;
        let get = |key: &str| -> Result<usize> {
            config
                .get(key)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| invalid(format!("config.json has no {key}")))
        };
        let (dim, n_heads) = (get("hidden_size")?, get("num_attention_heads")?);
        if n_heads == 0 {
            return Err(invalid("config.json: num_attention_heads is 0".into()));
        }
        let cfg = ExtendConfig {
            dim,
            hidden_dim: get("intermediate_size")?,
            n_heads,
            n_kv_heads: get("num_key_value_heads").unwrap_or(n_heads),
            head_dim: get("head_dim").unwrap_or(dim / n_heads),
            width: opts.width,
            capacity: opts.capacity,
            rms_norm_eps: config["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            weights: opts.weights,
        };
        let n_layers = get("num_hidden_layers")?;
        if !opts.taps.is_sorted_by(|a, b| a < b) || opts.taps.last().is_some_and(|&t| t >= n_layers)
        {
            return Err(invalid(format!(
                "taps {:?} must ascend within the model's {n_layers} layers",
                opts.taps
            )));
        }
        // A cache longer than the context the model was trained for would
        // attend to positions it has never seen.
        if let Some(trained) = config
            .get("max_position_embeddings")
            .and_then(|v| v.as_u64())
        {
            if opts.capacity as u64 > trained {
                return Err(invalid(format!(
                    "KV capacity {} is past the model's {trained}-token context \
                     (max_position_embeddings)",
                    opts.capacity
                )));
            }
        }
        Ok(Self {
            cfg,
            n_layers,
            vocab: get("vocab_size")?,
            // The Hugging Face default for Qwen3 when a config names none.
            rope_theta: checkpoint::rope_theta(config).unwrap_or(1e6) as f32,
            // Hugging Face defaults tie_word_embeddings to true.
            tied: config
                .get("tie_word_embeddings")
                .and_then(|v| v.as_bool())
                .unwrap_or(true),
        })
    }
}

/// The tensor the logits are computed from, which a checkpoint must have.
fn head_tensor(tied: bool, has_lm_head: bool) -> Result<&'static str> {
    match (tied, has_lm_head) {
        (true, _) => Ok("model.embed_tokens.weight"),
        (false, true) => Ok("lm_head.weight"),
        // Falling back to the embedding table would run a different model.
        (false, false) => Err(MetalError::InvalidConfig(
            "config.json says tie_word_embeddings is false, but the checkpoint has no \
             lm_head.weight"
                .into(),
        )),
    }
}

impl AneLm {
    /// Load and compile the model in `dir`.
    pub fn load(dir: &Path, opts: &AneLmOptions) -> Result<Self> {
        Self::load_with_activation_peak(dir, opts, None)
    }

    /// Load and compile the model in `dir`, passing an optional calibrated
    /// residual-stream peak magnitude (`peak_activation_abs`) to FP16 preflight
    /// overflow analysis.
    pub fn load_with_activation_peak(
        dir: &Path,
        opts: &AneLmOptions,
        peak_activation_abs: Option<f32>,
    ) -> Result<Self> {
        let config: serde_json::Value = {
            let text = std::fs::read_to_string(dir.join("config.json"))
                .map_err(|e| MetalError::InvalidConfig(format!("config.json: {e}")))?;
            serde_json::from_str(&text)
                .map_err(|e| MetalError::InvalidConfig(format!("config.json: {e}")))?
        };
        let ModelShape {
            mut cfg,
            n_layers,
            vocab,
            rope_theta,
            tied,
        } = ModelShape::from_config(&config, opts)?;

        let ckpt = Checkpoint::open(dir)?;
        let (d, h, qd, kvd, hd) = (
            cfg.dim,
            cfg.hidden_dim,
            cfg.q_dim(),
            cfg.kv_dim(),
            cfg.head_dim,
        );
        // Every tensor, before the first (slow) compile.
        let head_name = head_tensor(tied, ckpt.contains("lm_head.weight"))?;
        ckpt.require(
            ["model.embed_tokens.weight", "model.norm.weight", head_name]
                .map(String::from)
                .into_iter()
                .chain(checkpoint::layer_tensors(n_layers, &LAYER_TENSORS)),
        )?;

        // Embedding table, final norm and LM head.
        let mut embed_f32 = ckpt.f32("model.embed_tokens.weight", vocab * d)?;
        let final_norm = ckpt.f32("model.norm.weight", d)?;
        let head_weight = if tied {
            embed_f32.clone()
        } else {
            ckpt.f32(head_name, vocab * d)?
        };
        let mut fp16_alpha: Option<f32> = None;
        if opts.fp16_preflight {
            // Inspect embedding, final norm, and sampled transformer layer
            // projections/norms (first, middle, last layer) so preflight catches
            // overflow risk in layer weights and residual projections, not just
            // token embeddings.
            let mut probe_buffers: Vec<Vec<f32>> = Vec::new();
            let mut sample_layers = vec![0usize];
            if n_layers > 2 {
                sample_layers.push(n_layers / 2);
            }
            if n_layers > 1 {
                sample_layers.push(n_layers - 1);
            }
            for i in sample_layers {
                for (suffix, elems) in [
                    ("input_layernorm.weight", d),
                    ("post_attention_layernorm.weight", d),
                    ("self_attn.o_proj.weight", d * qd),
                    ("mlp.down_proj.weight", d * h),
                ] {
                    if let Ok(buf) = ckpt.f32(&format!("model.layers.{i}.{suffix}"), elems) {
                        probe_buffers.push(buf);
                    }
                }
            }
            let mut weight_slices: Vec<&[f32]> = Vec::with_capacity(2 + probe_buffers.len());
            weight_slices.push(&embed_f32);
            weight_slices.push(&final_norm);
            for buf in &probe_buffers {
                weight_slices.push(buf.as_slice());
            }
            let report = crate::ane::fp16_preflight::analyze_fp16_compatibility(
                &weight_slices,
                peak_activation_abs,
                crate::ane::fp16_preflight::DEFAULT_FP16_SAFE_CEILING,
            );
            drop(probe_buffers);
            if report.needs_scaling {
                let alpha = report.recommended_alpha;
                tracing::warn!(
                    max_weight_abs = report.max_weight_abs,
                    overflowing = report.overflowing_tensors,
                    alpha,
                    "ANE FP16 preflight detected overflow risk; applying residual-invariant weight scaling"
                );
                // Scale the residual stream (embed + every layer's wo & w_down)
                // and adjust rms_norm_eps by alpha^2 while keeping final_norm
                // and head_weight unscaled so every RMSNorm output and final
                // logits remain mathematically invariant.
                let mut empty_res: [&mut [f32]; 0] = [];
                crate::ane::fp16_preflight::apply_rmsnorm_weight_scaling(
                    &mut embed_f32,
                    &mut empty_res,
                    alpha,
                );
                cfg.rms_norm_eps =
                    crate::ane::fp16_preflight::scaled_rms_eps(cfg.rms_norm_eps, alpha);
                fp16_alpha = Some(alpha);
            }
        }
        let embed: Vec<half::f16> = embed_f32.iter().map(|&v| half::f16::from_f32(v)).collect();
        drop(embed_f32);
        let rt = AneRuntime::global()?;
        let coexec = if should_use_gpu_coexec(opts.enable_gpu_coexec, COEXEC_MIN_PROMPT_LEN, vocab)
        {
            GpuCoExecState::try_new(vocab, d, opts.width, &final_norm, &head_weight)
        } else {
            None
        };
        let head_kernel = gen_lm_head(&cfg, &final_norm, &head_weight, vocab)?;
        drop(head_weight);
        let head = rt.compile(head_kernel.mil_text.as_bytes(), Some(&head_kernel.weights))?;
        drop(head_kernel);

        // Layers, a program's worth at a time.
        let layer_elems = 2 * qd * d + 2 * kvd * d + 3 * h * d;
        let layer_bytes = match opts.weights {
            WeightFormat::Fp16 => layer_elems * 2,
            WeightFormat::Int8 => layer_elems,
            WeightFormat::Lut6 => (layer_elems * 3).div_ceil(4),
            WeightFormat::Lut4 => layer_elems.div_ceil(2),
        }
        .max(1);
        let per_program = (opts.max_program_bytes / layer_bytes).clamp(1, n_layers);
        let started = Instant::now();
        let layers = ExtendModel::compile(
            cfg.clone(),
            rope_theta,
            n_layers,
            per_program,
            &opts.taps,
            |i| {
                let t = |name: &str, n: usize| ckpt.f32(&format!("model.layers.{i}.{name}"), n);
                let mut wo = t("self_attn.o_proj.weight", d * qd)?;
                let mut w_down = t("mlp.down_proj.weight", d * h)?;
                if let Some(alpha) = fp16_alpha {
                    for v in &mut wo {
                        *v *= alpha;
                    }
                    for v in &mut w_down {
                        *v *= alpha;
                    }
                }
                Ok(LayerWeights {
                    rms_att: t("input_layernorm.weight", d)?,
                    wq: t("self_attn.q_proj.weight", qd * d)?,
                    wk: t("self_attn.k_proj.weight", kvd * d)?,
                    wv: t("self_attn.v_proj.weight", kvd * d)?,
                    wo,
                    q_norm: t("self_attn.q_norm.weight", hd)?,
                    k_norm: t("self_attn.k_norm.weight", hd)?,
                    rms_ffn: t("post_attention_layernorm.weight", d)?,
                    w_gate: t("mlp.gate_proj.weight", h * d)?,
                    w_up: t("mlp.up_proj.weight", h * d)?,
                    w_down,
                })
            },
        )?;
        tracing::info!(
            layers = n_layers,
            per_program,
            secs = format!("{:.1}", started.elapsed().as_secs_f64()),
            "ANE layers ready"
        );

        Ok(Self {
            head_out: lm_head_pieces(vocab, d)
                .into_iter()
                .map(|(_, rows)| IoSurface::for_tensor(rows, opts.width))
                .collect::<Result<_>>()?,
            argmax_head: None,
            cfg,
            vocab,
            layers,
            head,
            embed,
            taps: opts.taps.clone(),
            last_n: 0,
            adaptive_draft: opts.adaptive_draft,
            coexec,
            active_prefill_len: 0,
        })
    }

    /// Install a pre-compiled [`SplitArgmaxHead`] for low-bandwidth in-graph
    /// ANE greedy decode via [`step_argmax`](Self::step_argmax).
    pub fn set_argmax_head(&mut self, head: SplitArgmaxHead) {
        self.argmax_head = Some(head);
    }

    /// Run `tokens` through the model and return the greedy next token id at
    /// the last position. Uses the in-graph split ANE argmax head when
    /// installed via [`set_argmax_head`](Self::set_argmax_head), otherwise
    /// falls back to the full logits head.
    pub fn step_argmax(&mut self, tokens: &[u32]) -> Result<u32> {
        let n = tokens.len();
        if n == 0 {
            return Err(MetalError::InvalidConfig(
                "step_argmax requires at least one token".into(),
            ));
        }
        let Some(ref argmax_head) = self.argmax_head else {
            return Ok(self.step(tokens)?.argmax(n - 1));
        };
        let d = self.cfg.dim;
        let mut x = vec![0.0f32; d * n];
        for (t, &token) in tokens.iter().enumerate() {
            let row = self
                .embed
                .get(token as usize * d..(token as usize + 1) * d)
                .ok_or_else(|| {
                    MetalError::InvalidConfig(format!(
                        "token {token} is past the vocabulary ({})",
                        self.vocab
                    ))
                })?;
            for (c, v) in row.iter().enumerate() {
                x[c * n + t] = v.to_f32();
            }
        }
        let hidden_surface = self.layers.extend_to_surface(&x, n)?;
        self.last_n = n;
        argmax_head.argmax_at(hidden_surface, n - 1)
    }

    /// Vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.vocab
    }

    /// Tokens per pass.
    pub fn width(&self) -> usize {
        self.cfg.width
    }

    /// KV cache slots.
    pub fn capacity(&self) -> usize {
        self.cfg.capacity
    }

    /// Tokens in the KV cache.
    pub fn position(&self) -> usize {
        self.layers.position()
    }

    /// Forget the cache from `pos` on.
    pub fn truncate(&mut self, pos: usize) {
        self.layers.truncate(pos);
    }

    /// Run `tokens` (at most [`width`](Self::width)) at the next positions
    /// and return their logits.
    pub fn step(&mut self, tokens: &[u32]) -> Result<Logits<'_>> {
        let (d, n) = (self.cfg.dim, tokens.len());
        let mut x = vec![0.0f32; d * n];
        for (t, &token) in tokens.iter().enumerate() {
            let row = self
                .embed
                .get(token as usize * d..(token as usize + 1) * d)
                .ok_or_else(|| {
                    MetalError::InvalidConfig(format!(
                        "token {token} is past the vocabulary ({})",
                        self.vocab
                    ))
                })?;
            for (c, v) in row.iter().enumerate() {
                x[c * n + t] = v.to_f32();
            }
        }
        // Zero-copy handoff: pass ExtendModel's final hidden IoSurface straight
        // into the LM head without CPU readback, re-padding, or write-back.
        let hidden_surface = self.layers.extend_to_surface(&x, n)?;
        let outputs: Vec<&IoSurface> = self.head_out.iter().collect();

        let use_coexec = n == self.cfg.width
            && self.coexec.as_ref().is_some_and(|c| c.guard.is_active())
            && should_use_gpu_coexec(true, self.active_prefill_len, self.vocab);

        if use_coexec {
            let (dim, width, vocab, eps) = (
                self.cfg.dim,
                self.cfg.width,
                self.vocab,
                self.cfg.rms_norm_eps,
            );
            let head = &self.head;
            let head_out = &self.head_out;
            let mut ran_ane = false;

            let coexec_res: Result<()> = (|| {
                let coexec = self.coexec.as_mut().ok_or_else(|| {
                    MetalError::ExecutionFailed("coexec state unavailable".to_string())
                })?;

                // Prepare RMSNormed [width, dim] f16 activations for the GPU LM-head slice.
                let mut hidden_bits = vec![0u16; dim * width];
                hidden_surface.with_fp16(|bits| {
                    hidden_bits.copy_from_slice(&bits[..dim * width]);
                });
                let normed_slice = coexec.normed_input.as_mut_slice();
                for t in 0..width {
                    let mut sum_sq = 0.0f32;
                    for c in 0..dim {
                        let v = half::f16::from_bits(hidden_bits[c * width + t]).to_f32();
                        sum_sq += v * v;
                    }
                    let inv_rms = 1.0f32 / (sum_sq / dim as f32 + eps).sqrt();
                    for c in 0..dim {
                        let v = half::f16::from_bits(hidden_bits[c * width + t]).to_f32();
                        normed_slice[t * dim + c] =
                            half::f16::from_f32(v * inv_rms * coexec.final_norm[c]);
                    }
                }

                coexec.guard.ensure_surfaces(dim, vocab, width)?;
                let in_surf = coexec.guard.input_surface.as_ref().ok_or_else(|| {
                    MetalError::ExecutionFailed(
                        "coexec input surface allocation missing".to_string(),
                    )
                })?;
                let out_surf = coexec.guard.output_surface.as_ref().ok_or_else(|| {
                    MetalError::ExecutionFailed(
                        "coexec output surface allocation missing".to_string(),
                    )
                })?;
                let matmul = &coexec.matmul;
                let head_weight = &coexec.head_weight;
                let normed_input = &coexec.normed_input;

                let ane_done = std::sync::atomic::AtomicBool::new(false);
                let ane_done_ref = &ane_done;
                let report = coexec.guard.executor.execute_output_sliced(
                    in_surf,
                    out_surf,
                    |_inp, _out, _ane_slices| {
                        head.evaluate(&[hidden_surface], &outputs)?;
                        ane_done_ref.store(true, std::sync::atomic::Ordering::Release);
                        Ok(())
                    },
                    |_ctx, cb, _inp, out, gpu_slices| {
                        let encoder = cb
                            .computeCommandEncoder()
                            .ok_or(MetalError::EncoderCreation)?;
                        for slice in gpu_slices {
                            let m = slice.len;
                            let n_cols = width;
                            let k = dim;
                            let a_byte_offset = slice
                                .start
                                .checked_mul(k)
                                .and_then(|e| e.checked_mul(std::mem::size_of::<half::f16>()))
                                .ok_or_else(|| {
                                    MetalError::InvalidConfig(
                                        "coexec LM-head weight offset overflow".to_string(),
                                    )
                                })?;
                            let c_byte_offset = slice.byte_offset_f16(width);
                            #[allow(unsafe_code)]
                            // SAFETY: `head_weight` is `[vocab, dim]` f16, `normed_input` is
                            // `[width, dim]` f16, and `out` is `[vocab, width]` f16; offsets
                            // and element counts are validated inside `encode_raw_buffers_on_encoder`.
                            unsafe {
                                matmul.encode_raw_buffers_on_encoder(
                                    &encoder,
                                    Metal4MatmulDtype::F16,
                                    head_weight.metal_buffer(),
                                    a_byte_offset,
                                    m * k,
                                    normed_input.metal_buffer(),
                                    0,
                                    n_cols * k,
                                    out.raw_metal_buffer(),
                                    c_byte_offset,
                                    m * n_cols,
                                    m,
                                    n_cols,
                                    k,
                                    1.0,
                                    0.0,
                                )?;
                            }
                        }
                        encoder.endEncoding();
                        Ok(())
                    },
                );
                ran_ane = ane_done.load(std::sync::atomic::Ordering::Acquire);
                let report = report?;

                // Merge GPU-computed slices into the matching `head_out` piece surfaces.
                if let Some(gpu_buf) = out_surf.metal_buffer_f16() {
                    let gpu_bits = gpu_buf.as_slice();
                    let pieces = lm_head_pieces(vocab, dim);
                    for slice in report.plan.gpu_slices() {
                        for (piece_idx, &(piece_start, piece_rows)) in pieces.iter().enumerate() {
                            let piece_end = piece_start + piece_rows;
                            let ov_start = slice.start.max(piece_start);
                            let ov_end = slice.end().min(piece_end);
                            if ov_start < ov_end {
                                let src_off = ov_start * width;
                                let dst_off = (ov_start - piece_start) * width;
                                let len = (ov_end - ov_start) * width;
                                head_out[piece_idx].with_fp16_mut(|dst| {
                                    dst[dst_off..dst_off + len]
                                        .copy_from_slice(&gpu_bits[src_off..src_off + len]);
                                });
                            }
                        }
                    }
                }
                Ok(())
            })();

            if let Err(err) = coexec_res {
                if let Some(coexec) = self.coexec.as_mut() {
                    coexec.guard.quarantine_and_downgrade(&err);
                }
                if !ran_ane {
                    self.head.evaluate(&[hidden_surface], &outputs)?;
                }
            }
        } else {
            self.head.evaluate(&[hidden_surface], &outputs)?;
        }

        self.last_n = n;
        Ok(self.logits())
    }

    /// The logits of the last [`step`](Self::step).
    fn logits(&self) -> Logits<'_> {
        Logits {
            pieces: &self.head_out,
            dim: self.cfg.dim,
            vocab: self.vocab,
            width: self.cfg.width,
            n: self.last_n,
        }
    }

    /// Generate after `prompt`, starting from an empty cache, until
    /// `opts.max_new` tokens, a token in `opts.stop`, or `on_token` returning
    /// false, each token from `sampler`. Returns the generated tokens.
    ///
    /// Each pass verifies the drafter's guesses at what follows alongside the
    /// next token, for about the cost of the next token alone, and keeps the
    /// guesses the model agrees with. The output is what decoding one token
    /// at a time would produce, in distribution when sampling: the sampler
    /// decides each position in turn, and a guess is kept only when the
    /// token it decides there equals it, so it never sees a position past a
    /// rejected guess ([`TokenSampler`]).
    pub fn generate(
        &mut self,
        prompt: &[u32],
        opts: &GenerateOptions,
        sampler: &mut dyn TokenSampler,
        drafter: &mut dyn Drafter,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, GenerationStats)> {
        generate_loop(self, prompt, opts, sampler, drafter, on_token)
    }
}

/// What the generation loop asks of a model: [`AneLm`], or a stand-in the
/// loop's tests can run on the CPU.
trait Pass {
    /// Tokens per pass.
    fn width(&self) -> usize;
    /// KV cache slots.
    fn capacity(&self) -> usize;
    /// Tokens in the KV cache.
    fn position(&self) -> usize;
    /// Forget the cache from `pos` on.
    fn truncate(&mut self, pos: usize);
    /// The layers whose output the model keeps for a drafter.
    fn taps(&self) -> &[usize];
    /// Whether speculative drafting should adapt its draft horizon `K`.
    fn adaptive_draft(&self) -> bool {
        false
    }
    /// Hint the upcoming prefill prompt length (`0` once prefill ends).
    fn set_prefill_len(&mut self, _prompt_len: usize) {}
    /// Run `tokens` at the next positions, keeping their logits for
    /// [`row`](Self::row) and tapped output for [`tapped`](Self::tapped).
    fn run(&mut self, tokens: &[u32]) -> Result<()>;
    /// Position `t`'s logits from the last [`run`](Self::run), `[vocab]`.
    fn row(&self, t: usize) -> Vec<f32>;
    /// The tapped output for `tokens` of the last run, token-major.
    fn tapped(&self, tokens: std::ops::Range<usize>) -> Vec<f32>;
}

impl Pass for AneLm {
    fn width(&self) -> usize {
        self.cfg.width
    }
    fn capacity(&self) -> usize {
        self.cfg.capacity
    }
    fn position(&self) -> usize {
        self.layers.position()
    }
    fn truncate(&mut self, pos: usize) {
        self.layers.truncate(pos);
    }
    fn taps(&self) -> &[usize] {
        &self.taps
    }
    fn adaptive_draft(&self) -> bool {
        self.adaptive_draft
    }
    fn set_prefill_len(&mut self, prompt_len: usize) {
        self.active_prefill_len = prompt_len;
    }
    fn run(&mut self, tokens: &[u32]) -> Result<()> {
        self.step(tokens).map(|_| ())
    }
    fn row(&self, t: usize) -> Vec<f32> {
        self.logits().row(t)
    }
    fn tapped(&self, tokens: std::ops::Range<usize>) -> Vec<f32> {
        self.layers.tapped(tokens)
    }
}

/// [`AneLm::generate`] over any [`Pass`].
fn generate_loop<P: Pass>(
    pass: &mut P,
    prompt: &[u32],
    opts: &GenerateOptions,
    sampler: &mut dyn TokenSampler,
    drafter: &mut dyn Drafter,
    mut on_token: impl FnMut(u32) -> bool,
) -> Result<(Vec<u32>, GenerationStats)> {
    if prompt.is_empty() {
        return Err(MetalError::InvalidConfig("empty prompt".into()));
    }
    if prompt.len() > pass.capacity() {
        return Err(MetalError::InvalidConfig(format!(
            "the prompt is {} tokens; the KV cache holds {}",
            prompt.len(),
            pass.capacity()
        )));
    }
    drafter.reset();
    // The drafter reads tapped layers only if the model was built with
    // exactly those.
    let tapping = !drafter.taps().is_empty();
    if tapping && drafter.taps() != pass.taps() {
        return Err(MetalError::InvalidConfig(format!(
            "the drafter reads layers {:?}; the model was built tapping {:?}",
            drafter.taps(),
            pass.taps()
        )));
    }
    let mut stats = GenerationStats {
        prompt_tokens: prompt.len(),
        ..Default::default()
    };
    let max_new = opts.max_new.min(pass.capacity() - prompt.len());
    pass.truncate(0);
    if max_new == 0 {
        return Ok((Vec::new(), stats));
    }

    let started = Instant::now();
    let chunks: Vec<&[u32]> = prompt.chunks(pass.width()).collect();
    let mut next = 0;
    pass.set_prefill_len(prompt.len());
    let prefill_res: Result<()> = (|| {
        for (i, chunk) in chunks.iter().enumerate() {
            pass.run(chunk)?;
            if i + 1 == chunks.len() {
                next = sampler.sample(&pass.row(chunk.len() - 1))?;
            }
            if tapping {
                drafter.observe(&pass.tapped(0..chunk.len()), chunk.len())?;
            }
        }
        Ok(())
    })();
    pass.set_prefill_len(0);
    prefill_res?;
    stats.prefill_secs = started.elapsed().as_secs_f64();

    let started = Instant::now();
    let mut context = prompt.to_vec();
    let mut out = Vec::with_capacity(max_new);
    let max_width_guesses = pass.width().saturating_sub(1).max(1);
    let mut adaptive_controller = pass.adaptive_draft().then(|| {
        crate::ane::heterogeneous::AdaptiveDraftController::new(
            crate::ane::heterogeneous::HeterogeneousSpecConfig {
                min_draft_tokens: 1,
                max_draft_tokens: max_width_guesses,
                initial_draft_tokens: max_width_guesses.min(4),
                ..Default::default()
            },
        )
    });
    'decode: loop {
        // `next` is decided; emit it.
        out.push(next);
        context.push(next);
        if opts.stop.contains(&next) || !on_token(next) || out.len() >= max_new {
            break;
        }

        // Verify `next` and up to width - 1 guesses in one pass. The
        // cache has room for every token fed, so a guess can't push the
        // output past max_new.
        let room = (max_new - out.len()).min(pass.capacity() - pass.position() - 1);
        let mut feed = vec![next];
        let drafting = Instant::now();
        let target_horizon = adaptive_controller
            .as_ref()
            .map_or(pass.width() - 1, |c| c.draft_tokens());
        let max_guesses = room.min(pass.width() - 1).min(target_horizon);
        // A drafter asked for `max_guesses` may return more; the pass takes
        // no more than that.
        feed.extend(
            drafter
                .draft(&context, max_guesses)?
                .into_iter()
                .take(max_guesses),
        );
        let draft_elapsed = drafting.elapsed();
        stats.draft_secs += draft_elapsed.as_secs_f64();
        let start = pass.position();
        let verifying = Instant::now();
        pass.run(&feed)?;
        let verify_elapsed = verifying.elapsed();
        stats.passes += 1;
        let drafted_this_round = feed.len() - 1;
        stats.drafted_tokens += drafted_this_round;
        // The sampler decides the position after `next`, then, while it
        // agrees with the guess there, the one after that guess.
        let mut kept = 0;
        next = sampler.sample(&pass.row(0))?;
        while kept + 1 < feed.len() && next == feed[kept + 1] {
            kept += 1;
            next = sampler.sample(&pass.row(kept))?;
        }
        pass.truncate(start + 1 + kept);
        stats.accepted_tokens += kept;
        if let Some(controller) = adaptive_controller.as_mut()
            && drafted_this_round > 0
        {
            controller.observe(crate::ane::heterogeneous::HeterogeneousStepMetrics {
                drafted: drafted_this_round,
                accepted: kept,
                draft_time: draft_elapsed,
                verify_time: verify_elapsed,
            });
        }
        if tapping {
            let observing = Instant::now();
            drafter.observe(&pass.tapped(0..kept + 1), kept + 1)?;
            stats.draft_secs += observing.elapsed().as_secs_f64();
        }
        for &token in &feed[1..=kept] {
            out.push(token);
            context.push(token);
            if opts.stop.contains(&token) || !on_token(token) || out.len() >= max_new {
                break 'decode;
            }
        }
    }
    stats.decode_secs = started.elapsed().as_secs_f64();
    stats.generated_tokens = out.len();
    Ok((out, stats))
}

/// Index of the largest value; the first one on a tie (0 if empty).
fn argmax(values: &[f32]) -> u32 {
    if values.is_empty() {
        return 0;
    }
    let mut best = 0;
    for (i, v) in values.iter().enumerate().skip(1) {
        if *v > values[best] {
            best = i;
        }
    }
    best as u32
}

/// The logits from one [`AneLm::step`].
pub struct Logits<'a> {
    pieces: &'a [IoSurface],
    dim: usize,
    vocab: usize,
    width: usize,
    n: usize,
}

impl Logits<'_> {
    /// Positions with logits.
    pub fn len(&self) -> usize {
        self.n
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Position `t`'s logits, `[vocab]`.
    pub fn row(&self, t: usize) -> Vec<f32> {
        assert!(t < self.n, "position {t} of {}", self.n);
        let w = self.width;
        let mut row = vec![0.0f32; self.vocab];
        let mut tmp_bits = Vec::new();
        let mut offset = 0usize;
        for (piece, (_, rows)) in self.pieces.iter().zip(lm_head_pieces(self.vocab, self.dim)) {
            piece.with_fp16(|bits| {
                let dst = &mut row[offset..offset + rows];
                if w == 1 {
                    crate::neon_convert::f16_to_f32_bulk(&bits[..rows], dst);
                } else {
                    tmp_bits.resize(rows, 0);
                    for v in 0..rows {
                        tmp_bits[v] = bits[v * w + t];
                    }
                    crate::neon_convert::f16_to_f32_bulk(&tmp_bits[..rows], dst);
                }
            });
            offset += rows;
        }
        row
    }

    /// Position `t`'s most likely token.
    pub fn argmax(&self, t: usize) -> u32 {
        argmax(&self.row(t))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_the_first_max() {
        let mut greedy = Greedy;
        assert_eq!(greedy.sample(&[0.1, 0.5, 0.3, 0.9, 0.2]).unwrap(), 3);
        assert_eq!(
            greedy.sample(&[-1.0, -2.0, 5.0, -3.0, 4.0, 0.0]).unwrap(),
            2
        );
        assert_eq!(greedy.sample(&[0.0; 100]).unwrap(), 0);
    }

    // ---- The generation loop, on a model that runs on the CPU ----------

    const VOCAB: u32 = 50;

    /// The token a context leads to: a function of its last two tokens, so a
    /// model that has seen a different token before a position reads a
    /// different answer there.
    fn successor(context: &[u32]) -> u32 {
        let last = context[context.len() - 1];
        let before = context.len().checked_sub(2).map_or(0, |i| context[i]);
        (last * 31 + before * 7 + 3) % VOCAB
    }

    /// A [`Pass`] whose logits peak at [`successor`] of the tokens in its
    /// cache and fall off with distance from it, and whose tapped output for
    /// a token is its position.
    struct FakeLm {
        width: usize,
        capacity: usize,
        taps: Vec<usize>,
        cache: Vec<u32>,
        rows: Vec<Vec<f32>>,
        first_new: usize,
    }

    impl FakeLm {
        fn new(width: usize, capacity: usize, taps: Vec<usize>) -> Self {
            Self {
                width,
                capacity,
                taps,
                cache: Vec::new(),
                rows: Vec::new(),
                first_new: 0,
            }
        }
    }

    impl Pass for FakeLm {
        fn width(&self) -> usize {
            self.width
        }
        fn capacity(&self) -> usize {
            self.capacity
        }
        fn position(&self) -> usize {
            self.cache.len()
        }
        fn truncate(&mut self, pos: usize) {
            self.cache.truncate(pos);
        }
        fn taps(&self) -> &[usize] {
            &self.taps
        }
        fn run(&mut self, tokens: &[u32]) -> Result<()> {
            assert!(!tokens.is_empty() && tokens.len() <= self.width);
            if self.cache.len() + tokens.len() > self.capacity {
                return Err(MetalError::InvalidConfig("KV cache full".into()));
            }
            self.first_new = self.cache.len();
            self.cache.extend_from_slice(tokens);
            self.rows = (0..tokens.len())
                .map(|i| {
                    let best = successor(&self.cache[..self.first_new + i + 1]);
                    (0..VOCAB)
                        .map(|j| -(j as f32 - best as f32).abs())
                        .collect()
                })
                .collect();
            Ok(())
        }
        fn row(&self, t: usize) -> Vec<f32> {
            self.rows[t].clone()
        }
        fn tapped(&self, tokens: std::ops::Range<usize>) -> Vec<f32> {
            tokens.map(|t| (self.first_new + t) as f32).collect()
        }
    }

    /// Decides by the logits, avoiding the tokens it returned last: a
    /// sampler whose decision reads its own history, as a repetition
    /// penalty does. It also checks the contract that the tokens it has
    /// returned are exactly the tokens before the position it is asked
    /// about, which the model's logits encode.
    struct Avoiding {
        prompt: Vec<u32>,
        returned: Vec<u32>,
        window: usize,
    }

    impl Avoiding {
        fn new(prompt: &[u32], window: usize) -> Self {
            Self {
                prompt: prompt.to_vec(),
                returned: Vec::new(),
                window,
            }
        }
    }

    impl TokenSampler for Avoiding {
        fn sample(&mut self, logits: &[f32]) -> Result<u32> {
            let context: Vec<u32> = self.prompt.iter().chain(&self.returned).copied().collect();
            let model_saw = argmax(logits);
            assert_eq!(
                model_saw,
                successor(&context),
                "the sampler was shown a position that doesn't follow its own tokens"
            );
            let recent = &self.returned[self.returned.len().saturating_sub(self.window)..];
            let mut best: Option<(f32, u32)> = None;
            for (token, &logit) in logits.iter().enumerate() {
                let token = token as u32;
                if recent.contains(&token) {
                    continue;
                }
                if best.is_none_or(|(b, _)| logit > b) {
                    best = Some((logit, token));
                }
            }
            let token = best.unwrap().1;
            self.returned.push(token);
            Ok(token)
        }
    }

    /// Guesses from a closure `(context, max)`.
    struct Guesses<F: FnMut(&[u32], usize) -> Vec<u32>>(F);

    impl<F: FnMut(&[u32], usize) -> Vec<u32>> Drafter for Guesses<F> {
        fn draft(&mut self, context: &[u32], max: usize) -> Result<Vec<u32>> {
            Ok((self.0)(context, max))
        }
    }

    /// A drafter reading tap 0 (each token's position) that guesses via
    /// `inner` and records what it was shown.
    struct Watching<D: Drafter> {
        inner: D,
        seen: Vec<f32>,
        resets: usize,
    }

    impl<D: Drafter> Drafter for Watching<D> {
        fn taps(&self) -> &[usize] {
            &[0]
        }
        fn reset(&mut self) {
            self.resets += 1;
            self.seen.clear();
        }
        fn observe(&mut self, hidden: &[f32], n: usize) -> Result<()> {
            assert_eq!(hidden.len(), n);
            self.seen.extend_from_slice(hidden);
            Ok(())
        }
        fn draft(&mut self, context: &[u32], max: usize) -> Result<Vec<u32>> {
            self.inner.draft(context, max)
        }
    }

    /// The continuation the model would produce, one token at a time.
    fn walk(prompt: &[u32], n: usize) -> Vec<u32> {
        let mut context = prompt.to_vec();
        for _ in 0..n {
            context.push(successor(&context));
        }
        context[prompt.len()..].to_vec()
    }

    fn settings(max_new: usize) -> GenerateOptions {
        GenerateOptions {
            max_new,
            stop: Vec::new(),
        }
    }

    const PROMPT: [u32; 5] = [4, 17, 9, 33, 21];

    fn run_with(
        lm: &mut FakeLm,
        opts: &GenerateOptions,
        drafter: &mut dyn Drafter,
    ) -> (Vec<u32>, GenerationStats) {
        generate_loop(lm, &PROMPT, opts, &mut Greedy, drafter, |_| true).unwrap()
    }

    /// Guesses that are right, wrong, partly right, and (against the trait's
    /// word) more than asked for.
    fn drafters() -> Vec<(&'static str, Box<dyn Drafter>)> {
        let oracle = |context: &[u32], max: usize| walk(context, max);
        let wrong = |context: &[u32], max: usize| {
            walk(context, max)
                .into_iter()
                .map(|t| (t + 1) % VOCAB)
                .collect()
        };
        let partly = |context: &[u32], max: usize| {
            let mut guesses = walk(context, max);
            if let Some(g) = guesses.get_mut(2) {
                *g = (*g + 1) % VOCAB;
            }
            guesses
        };
        let too_many = |context: &[u32], max: usize| walk(context, max + 40);
        vec![
            ("none", Box::new(NoDraft)),
            ("prompt lookup", Box::new(PromptLookup::default())),
            ("oracle", Box::new(Guesses(oracle))),
            ("wrong", Box::new(Guesses(wrong))),
            ("partly right", Box::new(Guesses(partly))),
            ("too many", Box::new(Guesses(too_many))),
        ]
    }

    #[test]
    fn guesses_change_the_speed_not_the_tokens() {
        for width in [1, 2, 4, 16] {
            for max_new in [0, 1, 2, 3, 5, 15, 16, 17, 40] {
                let want = walk(&PROMPT, max_new);
                for (name, mut drafter) in drafters() {
                    let mut lm = FakeLm::new(width, 128, Vec::new());
                    let (got, stats) = run_with(&mut lm, &settings(max_new), drafter.as_mut());
                    assert_eq!(got, want, "width {width}, max_new {max_new}, {name}");
                    assert_eq!(stats.generated_tokens, want.len());
                    assert!(stats.accepted_tokens <= stats.drafted_tokens);
                }
            }
        }
    }

    #[test]
    fn right_guesses_cut_the_passes_and_wrong_ones_cost_nothing_but_the_pass() {
        let mut lm = FakeLm::new(8, 256, Vec::new());
        let mut oracle = Guesses(|context: &[u32], max| walk(context, max));
        let (out, stats) = run_with(&mut lm, &settings(64), &mut oracle);
        assert_eq!(out.len(), 64);
        assert_eq!(stats.accepted_tokens, stats.drafted_tokens);
        // 1 token + 7 guesses per pass, after the one from the prompt.
        assert!(stats.passes <= 9, "{} passes", stats.passes);

        let mut lm = FakeLm::new(8, 256, Vec::new());
        let mut wrong = Guesses(|context: &[u32], max| {
            walk(context, max)
                .into_iter()
                .map(|t| (t + 1) % VOCAB)
                .collect()
        });
        let (_, stats) = run_with(&mut lm, &settings(64), &mut wrong);
        assert_eq!(stats.accepted_tokens, 0);
        assert_eq!(stats.passes, 63, "one pass per token");
    }

    #[test]
    fn a_stateful_sampler_sees_only_positions_that_follow_its_own_tokens() {
        let reference = {
            let mut lm = FakeLm::new(1, 128, Vec::new());
            let mut sampler = Avoiding::new(&PROMPT, 3);
            generate_loop(
                &mut lm,
                &PROMPT,
                &settings(40),
                &mut sampler,
                &mut NoDraft,
                |_| true,
            )
            .unwrap()
            .0
        };
        assert_ne!(
            reference,
            walk(&PROMPT, 40),
            "the sampler changes the tokens"
        );
        for width in [2, 4, 16] {
            for (name, mut drafter) in drafters() {
                let mut lm = FakeLm::new(width, 128, Vec::new());
                let mut sampler = Avoiding::new(&PROMPT, 3);
                let (got, _) = generate_loop(
                    &mut lm,
                    &PROMPT,
                    &settings(40),
                    &mut sampler,
                    drafter.as_mut(),
                    |_| true,
                )
                .unwrap();
                assert_eq!(got, reference, "width {width}, {name}");
            }
        }
    }

    #[test]
    fn generation_stops_at_a_stop_token_and_when_the_caller_says() {
        let all = walk(&PROMPT, 40);
        let stop_at = 9;
        // A token that first appears at `stop_at`, so nothing earlier ends it.
        let stop = all[stop_at];
        let first = all.iter().position(|&t| t == stop).unwrap();
        for (name, mut drafter) in drafters() {
            let mut lm = FakeLm::new(8, 128, Vec::new());
            let opts = GenerateOptions {
                max_new: 40,
                stop: vec![stop],
            };
            let (got, stats) = run_with(&mut lm, &opts, drafter.as_mut());
            assert_eq!(got, all[..=first], "stop token, {name}");
            assert_eq!(stats.generated_tokens, first + 1);

            let mut lm = FakeLm::new(8, 128, Vec::new());
            let mut asked = 0;
            let (got, _) = generate_loop(
                &mut lm,
                &PROMPT,
                &settings(40),
                &mut Greedy,
                drafter.as_mut(),
                |_| {
                    asked += 1;
                    asked < 6
                },
            )
            .unwrap();
            assert_eq!(got, all[..6], "on_token returning false, {name}");
        }
    }

    #[test]
    fn the_cache_bounds_the_output_and_a_prompt_that_does_not_fit_is_refused() {
        let room = 10;
        for (name, mut drafter) in drafters() {
            let mut lm = FakeLm::new(8, PROMPT.len() + room, Vec::new());
            let (got, _) = run_with(&mut lm, &settings(1000), drafter.as_mut());
            assert_eq!(got, walk(&PROMPT, room), "{name}");
            assert!(lm.position() <= lm.capacity());
        }
        // A cache the prompt fills exactly leaves nothing to generate.
        let mut lm = FakeLm::new(8, PROMPT.len(), Vec::new());
        let (got, stats) = run_with(&mut lm, &settings(8), &mut NoDraft);
        assert!(got.is_empty());
        assert_eq!(stats.generated_tokens, 0);

        // And one that doesn't fit is refused before any pass runs.
        let mut lm = FakeLm::new(8, PROMPT.len() - 1, Vec::new());
        let err = generate_loop(
            &mut lm,
            &PROMPT,
            &settings(8),
            &mut Greedy,
            &mut NoDraft,
            |_| true,
        )
        .unwrap_err();
        assert!(err.to_string().contains("KV cache holds"), "{err}");
        assert_eq!(lm.position(), 0, "nothing ran");
    }

    #[test]
    fn a_tapping_drafter_sees_every_fed_token_once_in_order() {
        for width in [1, 3, 16] {
            for max_new in [1, 2, 7, 33] {
                for (name, inner) in drafters() {
                    let mut lm = FakeLm::new(width, 128, vec![0]);
                    let mut watching = Watching {
                        inner: BoxedDrafter(inner),
                        seen: Vec::new(),
                        resets: 0,
                    };
                    let (out, _) = run_with(&mut lm, &settings(max_new), &mut watching);
                    let in_order: Vec<f32> = (0..watching.seen.len()).map(|i| i as f32).collect();
                    assert_eq!(
                        watching.seen, in_order,
                        "width {width}, max_new {max_new}, {name}: positions seen"
                    );
                    // Every context token but the last one emitted.
                    assert!(
                        watching.seen.len() >= PROMPT.len() + out.len() - 1,
                        "width {width}, max_new {max_new}, {name}: only {} seen",
                        watching.seen.len()
                    );
                    assert_eq!(watching.resets, 1);
                }
            }
        }
    }

    /// A boxed drafter, so the list above can be wrapped.
    struct BoxedDrafter(Box<dyn Drafter>);

    impl Drafter for BoxedDrafter {
        fn draft(&mut self, context: &[u32], max: usize) -> Result<Vec<u32>> {
            self.0.draft(context, max)
        }
    }

    #[test]
    fn a_drafter_reading_other_layers_than_the_model_taps_is_refused() {
        let mut lm = FakeLm::new(4, 64, vec![1, 2]);
        let mut watching = Watching {
            inner: NoDraft,
            seen: Vec::new(),
            resets: 0,
        };
        let err = generate_loop(
            &mut lm,
            &PROMPT,
            &settings(4),
            &mut Greedy,
            &mut watching,
            |_| true,
        )
        .unwrap_err();
        assert!(err.to_string().contains("tapping"), "{err}");
    }

    #[test]
    fn prompt_lookup_guesses_what_followed_the_last_occurrence() {
        let mut lookup = PromptLookup::default();
        // "5 6 7 8 | 1 5 6 7": the tail "5 6 7" occurred before, followed by 8.
        let context = [5, 6, 7, 8, 1, 5, 6, 7];
        assert_eq!(lookup.draft(&context, 3).unwrap(), vec![8, 1, 5]);
        assert_eq!(lookup.draft(&context, 1).unwrap(), vec![8]);
        assert!(lookup.draft(&context, 0).unwrap().is_empty());
        // Nothing earlier matches a 2-gram of fresh tokens.
        assert!(lookup.draft(&[1, 2, 3, 4, 5, 6], 4).unwrap().is_empty());
        // The most recent earlier occurrence wins.
        let context = [1, 2, 9, 1, 2, 8, 1, 2];
        assert_eq!(lookup.draft(&context, 1).unwrap(), vec![8]);
    }

    // ---- config.json ----------------------------------------------------

    fn qwen3_config() -> serde_json::Value {
        serde_json::json!({
            "model_type": "qwen3",
            "hidden_size": 64,
            "intermediate_size": 192,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "num_hidden_layers": 6,
            "vocab_size": 1000,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000,
            "max_position_embeddings": 4096,
            "tie_word_embeddings": true,
        })
    }

    #[test]
    fn the_shape_comes_from_config_json() {
        let opts = AneLmOptions {
            capacity: 256,
            ..AneLmOptions::default()
        };
        let shape = ModelShape::from_config(&qwen3_config(), &opts).unwrap();
        assert_eq!((shape.n_layers, shape.vocab), (6, 1000));
        assert_eq!(
            (
                shape.cfg.dim,
                shape.cfg.n_heads,
                shape.cfg.n_kv_heads,
                shape.cfg.head_dim
            ),
            (64, 4, 2, 32)
        );
        assert_eq!((shape.cfg.width, shape.cfg.capacity), (16, 256));
        assert_eq!(shape.rope_theta, 1e6);
        assert!(shape.tied);

        // transformers' newer layout, and an untied head.
        let mut config = qwen3_config();
        config["rope_theta"] = serde_json::Value::Null;
        config["rope_parameters"] = serde_json::json!({"rope_type": "default", "rope_theta": 5e6});
        config["tie_word_embeddings"] = serde_json::json!(false);
        let shape = ModelShape::from_config(&config, &opts).unwrap();
        assert_eq!(shape.rope_theta, 5e6);
        assert!(!shape.tied);
    }

    #[test]
    fn a_config_the_engine_would_misread_is_refused_up_front() {
        let opts = AneLmOptions {
            capacity: 256,
            ..AneLmOptions::default()
        };
        let refused = |edit: &dyn Fn(&mut serde_json::Value), opts: &AneLmOptions| {
            let mut config = qwen3_config();
            edit(&mut config);
            ModelShape::from_config(&config, opts)
                .unwrap_err()
                .to_string()
        };
        assert!(refused(&|c| c["model_type"] = "llama".into(), &opts).contains("llama"));
        assert!(
            refused(
                &|c| c["rope_parameters"] = serde_json::json!({"rope_type": "yarn", "factor": 4.0}),
                &opts
            )
            .contains("yarn")
        );
        assert!(
            refused(
                &|c| {
                    c.as_object_mut().unwrap().remove("hidden_size");
                },
                &opts
            )
            .contains("hidden_size")
        );
        assert!(
            refused(&|c| c["num_attention_heads"] = 0.into(), &opts)
                .contains("num_attention_heads")
        );
        let past = AneLmOptions {
            capacity: 8192,
            ..AneLmOptions::default()
        };
        assert!(refused(&|_| {}, &past).contains("max_position_embeddings"));
        let taps = AneLmOptions {
            capacity: 256,
            taps: vec![2, 6],
            ..AneLmOptions::default()
        };
        assert!(refused(&|_| {}, &taps).contains("taps"));
        let unsorted = AneLmOptions {
            taps: vec![3, 1],
            ..taps
        };
        assert!(refused(&|_| {}, &unsorted).contains("taps"));
    }

    #[test]
    fn an_untied_head_must_be_in_the_checkpoint() {
        assert_eq!(
            head_tensor(true, false).unwrap(),
            "model.embed_tokens.weight"
        );
        assert_eq!(
            head_tensor(true, true).unwrap(),
            "model.embed_tokens.weight"
        );
        assert_eq!(head_tensor(false, true).unwrap(), "lm_head.weight");
        let err = head_tensor(false, false).unwrap_err().to_string();
        assert!(err.contains("lm_head.weight"), "{err}");
    }

    #[test]
    fn gpu_coexec_option_defaults_false_and_enforces_thresholds() {
        let opts = AneLmOptions::default();
        assert!(!opts.enable_gpu_coexec);
        assert!(!should_use_gpu_coexec(false, 128, 1024));
        assert!(!should_use_gpu_coexec(
            true,
            COEXEC_MIN_PROMPT_LEN - 1,
            1024
        ));
        assert!(!should_use_gpu_coexec(
            true,
            COEXEC_MIN_PROMPT_LEN,
            DEFAULT_MIN_ANE_WIDTH - 1
        ));
        assert!(should_use_gpu_coexec(
            true,
            COEXEC_MIN_PROMPT_LEN,
            DEFAULT_MIN_ANE_WIDTH
        ));
    }

    #[test]
    fn gpu_coexec_guard_quarantines_poisoned_surfaces_and_downgrades() {
        let ctx = MetalContext::global().expect("MetalContext initialization");
        let exec = AneGpuCoExecutor::with_default_config(ctx);
        let mut guard = CoExecSurfaceGuard::new(exec);
        assert!(guard.is_active());
        assert_eq!(guard.quarantined_count, 0);

        {
            let (inp, out) = guard.ensure_surfaces(64, 128, 16).unwrap();
            assert!(inp.is_f16() && out.is_f16());
            assert_eq!(inp.cols(), 64);
            assert_eq!(out.cols(), 128);
            assert_eq!(inp.inner_dim(), 16);
            inp.mark_poisoned();
        }

        // Poisoned surface is dropped and reallocated cleanly.
        {
            let (inp, out) = guard.ensure_surfaces(64, 128, 16).unwrap();
            assert!(!inp.is_poisoned());
            assert!(!out.is_poisoned());
            assert_eq!(guard.quarantined_count, 1);
        }

        // GpuTimeout quarantines surfaces and downgrades to pure ANE.
        guard.quarantine_and_downgrade(&MetalError::GpuTimeout {
            operation_id: 42,
            timeout: std::time::Duration::from_millis(5),
        });
        assert!(!guard.is_active());
        assert!(guard.input_surface.is_none());
        assert!(guard.output_surface.is_none());
        assert_eq!(guard.quarantined_count, 2);

        // Any other MetalError also downgrades cleanly without panicking.
        let ctx2 = MetalContext::global().expect("MetalContext initialization");
        let mut guard2 = CoExecSurfaceGuard::new(AneGpuCoExecutor::with_default_config(ctx2));
        guard2.ensure_surfaces(32, 64, 16).unwrap();
        guard2.quarantine_and_downgrade(&MetalError::ExecutionFailed("simulated".into()));
        assert!(!guard2.is_active());
        assert!(guard2.input_surface.is_none());
        assert!(guard2.output_surface.is_none());
    }
}
