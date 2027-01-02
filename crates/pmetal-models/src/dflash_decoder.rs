//! DFlash speculative-decoding loop.
//!
//! Glues a DFlash draft model of either generation
//! ([`crate::dflash_drafts::DFlashDraft`]) together with a compatible causal
//! target so a single call to [`DFlashDecoder::generate`] runs the full
//! draft→verify→accept→rollback cycle.
//!
//! # Verification
//!
//! A draft proposes a path. The target samples each position with its own
//! [`DecodeSampler`], keeping matching proposals and replacing the first
//! mismatch with its own draw. A fully matched path earns one bonus draw.
//!
//! Block verification evaluates all rows together and rewinds rejected
//! state. Quantized block and single-token kernels can produce different
//! logits. Qwen4 defaults to checking each proposal with the same cache
//! updates and forward shape as [`DFlashDecoder::generate_plain`]. This
//! avoids speculative writes and replay, but still costs one target step
//! per output token.
//!
//! # Target model support
//!
//! Targets plug in via the [`DFlashTarget`] trait: Qwen3 and Qwen3.5 on both
//! engines, Qwen4 MoE on the dynamic engine. On Qwen3.5 a rejected tail is rewound out of the GDN layers'
//! recurrent state as well as the attention caches, by replaying the
//! verify's recurrence inputs over the accepted prefix (a [`MambaCache`] on
//! the `DynamicModel` engine, the native target's own on the native one).
//!
//! # Context
//!
//! The draft cross-attends to the target's tapped hidden states of every
//! context position. The decoder hands it the states of the positions
//! decided since the last draft (`target_hidden`) and the draft keeps the
//! earlier ones in its own cache, so each draft sees the whole context:
//! the accepted positions of every round, not only the last.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use pmetal_runtime::compat::{Array, Dtype, Exception, Module, ops};
use pmetal_runtime::decode::DecodeSampler;

use pmetal_cache::kv_cache::{KVCache, KVCacheConfig, MambaCache};
use pmetal_cache::speculative::SpecCapture;

use crate::dflash_drafts::DFlashDraft;
use crate::generation::GenerationConfig;
use crate::traits::ModelConfig;

// ----------------------------------------------------------------------------
// Target trait
// ----------------------------------------------------------------------------

/// Target model contract for DFlash speculative decoding.
///
/// A target implementation supplies token embedding, hidden-state-capturing
/// forward, lm_head projection, and KV cache construction. The DFlash loop
/// never touches the internal architecture beyond these hooks, which makes
/// it trivial to add new architectures (Llama, Gemma, …) once their forward
/// pass grows a `SpecCapture` tap point.
pub trait DFlashTarget {
    /// Whether linear verification should use the plain decode kernel to
    /// preserve token parity across block-dependent target implementations.
    fn requires_tokenwise_verification(&self) -> bool {
        false
    }

    /// Embed a `[B, T]` token id tensor into `[B, T, hidden]`.
    fn embed_tokens(&mut self, input_ids: &Array) -> Result<Array, Exception>;

    /// Forward pass over a token sequence that updates `kv_cache` (and,
    /// for hybrid architectures, `mamba_cache`) in place and records
    /// hidden states / GDN verify inputs into `capture`.
    ///
    /// Returns logits of shape `[B, T, vocab_size]`.
    fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
        capture: &mut SpecCapture,
    ) -> Result<Array, Exception>;

    /// [`Self::forward_with_capture`] over a prompt, returning the logits of
    /// its last position alone, `[B, 1, vocab_size]`: the only row a prefill
    /// reads, where the logits of every position of a long prompt are
    /// gigabytes. The default runs the full forward and slices; a target
    /// that can skip the LM head on the other positions overrides it.
    fn prefill_with_capture(
        &mut self,
        input_ids: &Array,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
        capture: &mut SpecCapture,
    ) -> Result<Array, Exception> {
        let logits = self.forward_with_capture(input_ids, None, kv_cache, mamba_cache, capture)?;
        let t = logits.dim(1);
        Ok(logits.slice(&[0, t - 1, 0], &[logits.dim(0), t, logits.dim(2)]))
    }

    /// Forward over a drafted block (the last accepted token, then the
    /// guesses), which [`Self::rollback_rejected`] may then partly undo.
    /// Defaults to [`Self::forward_with_capture`]; a target that owns
    /// recurrent state it can't simply trim records here what it needs to
    /// rewind.
    fn verify_with_capture(
        &mut self,
        input_ids: &Array,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
        capture: &mut SpecCapture,
    ) -> Result<Array, Exception> {
        self.forward_with_capture(input_ids, None, kv_cache, mamba_cache, capture)
    }

    /// Apply the target's lm_head to hidden states of shape `[B, T, hidden]`.
    fn lm_head_project(&mut self, hidden: &Array) -> Result<Array, Exception>;

    /// Hidden size — the last axis of the embedding / lm_head input.
    fn target_hidden_size(&self) -> i32;

    /// Number of transformer layers (used to size the KV cache).
    fn target_num_layers(&self) -> usize;

    /// Number of KV heads per layer.
    fn target_num_kv_heads(&self) -> i32;

    /// Head dimension of the target's attention.
    fn target_head_dim(&self) -> i32;

    /// Whether this target has any linear-attention (GDN / Mamba) layers
    /// and therefore needs a [`MambaCache`] alongside its KV cache.
    fn target_needs_mamba_cache(&self) -> bool {
        false
    }

    /// Forget any state the target keeps itself between forwards, before a
    /// new generation. The default keeps none: its caches are the ones
    /// [`Self::make_kv_cache`] and [`Self::make_mamba_cache`] hand out.
    fn reset_state(&mut self) {}

    /// Construct a fresh KV cache sized for `max_seq_len` tokens.
    fn make_kv_cache(&self, max_seq_len: usize) -> KVCache {
        let config = KVCacheConfig::new(
            self.target_num_layers(),
            max_seq_len,
            self.target_num_kv_heads() as usize,
            self.target_head_dim() as usize,
        );
        KVCache::new(config)
    }

    /// Construct a fresh KV cache with a requested
    /// [`pmetal_cache::kv_cache::CacheMode`]. Defaults to
    /// [`Self::make_kv_cache`]; [`DynamicModel`] overrides it so quantized /
    /// TurboQuant caches are honored during speculative decode.
    fn make_kv_cache_with_mode(
        &self,
        max_seq_len: usize,
        _mode: pmetal_cache::kv_cache::CacheMode,
    ) -> KVCache {
        self.make_kv_cache(max_seq_len)
    }

    /// Construct a fresh Mamba cache for hybrid architectures, or `None`
    /// for pure-attention targets. Default: `None`.
    fn make_mamba_cache(&self) -> Option<MambaCache> {
        None
    }

    /// Rollback the target's KV state by `n` tokens after a partial-accept
    /// verify step. Default: delegates to [`KVCache::rollback`] on the
    /// provided external cache.
    ///
    /// Native-engine targets own their own cache and override this to
    /// rewind the internal state (recurrent layers included, from what
    /// [`Self::verify_with_capture`] recorded), ignoring the external
    /// `kv_cache` arg.
    /// Such targets should also return a dummy cache from
    /// [`DFlashTarget::make_kv_cache`] that is never touched.
    ///
    /// A cache that can't give back all `n` tokens (a sliding window that
    /// has already dropped them) is an error: the rejected tokens would stay
    /// in it and every later token would attend to them.
    fn rollback_rejected(&mut self, kv_cache: &mut KVCache, n: usize) -> Result<(), Exception> {
        let removed = kv_cache.rollback(n);
        if removed != n {
            return Err(Exception::custom(format!(
                "DFlash: the target's KV cache rolled back {removed} of {n} rejected tokens"
            )));
        }
        Ok(())
    }

    /// Rollback both KV cache and hybrid recurrent/indexer/PLE state after
    /// verifying `block` and accepting `accepted_inputs` leading tokens.
    #[allow(clippy::too_many_arguments)]
    fn rollback_hybrid_rejected(
        &mut self,
        kv_cache: &mut KVCache,
        mamba_cache: Option<&mut MambaCache>,
        mamba_snapshots: Option<&[pmetal_cache::kv_cache::MambaSnapshot]>,
        capture: &mut SpecCapture,
        block: &[u32],
        accepted_inputs: usize,
    ) -> Result<(), Exception> {
        let rejected = block.len().saturating_sub(accepted_inputs);
        if rejected > 0 {
            self.rollback_rejected(kv_cache, rejected)?;
            if let (Some(mamba), Some(snaps)) = (mamba_cache, mamba_snapshots) {
                let num_layers = mamba.num_layers();
                let mut per_layer: Vec<Option<pmetal_cache::kv_cache::GdnVerifyInputs>> =
                    Vec::with_capacity(num_layers);
                for layer_idx in 0..num_layers {
                    per_layer.push(capture.gdn_inputs.remove(&layer_idx));
                }
                mamba.rewind_from_snapshots(snaps, &per_layer, accepted_inputs)?;
            }
        }
        Ok(())
    }

    /// Whether this target supports tree-verify — per-position RoPE +
    /// custom additive attention mask on the forward pass. The default
    /// is `false`; the [`crate::dflash_native_target::NativeQwen3Target`]
    /// override returns `true`.
    fn supports_tree_verify(&self) -> bool {
        false
    }

    /// The dtype of the target's attention (the raw runtime dtype id), which
    /// the tree-verify mask must match: the runtime's attention rejects a
    /// mask of another dtype. Default: bf16.
    fn tree_mask_dtype(&self) -> i32 {
        Dtype::Bfloat16.as_i32()
    }

    /// Tree-verify forward pass. `position_ids` carries the per-token
    /// absolute positions and `attention_mask` is the additive mask
    /// (`0` visible / `-inf` hidden) built by `ddtree::compile_tree`.
    /// Default impl returns `Unsupported`, so implementations that
    /// opt in must override both this and [`Self::supports_tree_verify`].
    fn forward_tree_verify(
        &mut self,
        _input_ids: &Array,
        _position_ids: &Array,
        _attention_mask: &Array,
        _parents: &[i32],
        _kv_cache: Option<&mut KVCache>,
        _capture: &mut SpecCapture,
    ) -> Result<Array, Exception> {
        Err(Exception::custom(
            "DFlashTarget: tree verify not supported for this target",
        ))
    }

    /// Compact the target's KV cache after a tree-verify round: the
    /// `tree_length` rows at `[past_length..past_length+tree_length]`
    /// are reduced to `accepted_indices.len()` rows (in the same
    /// order).
    fn compact_tree_cache(
        &mut self,
        kv_cache: Option<&mut KVCache>,
        past_length: usize,
        tree_length: usize,
        accepted_indices: &[usize],
    ) -> Result<(), Exception> {
        let Some(cache) = kv_cache else {
            return Err(Exception::custom(
                "DFlashTarget::compact_tree_cache requires an active KVCache",
            ));
        };
        cache.compact_tree_suffix(past_length, tree_length, accepted_indices)
    }
}

/// A target the decoder borrows: a caller that keeps its model (a server's)
/// decodes with `DFlashDecoder::new(&mut model, draft)`. Every hook is
/// forwarded, the defaulted ones included, so a target's overrides hold.
impl<T: DFlashTarget + ?Sized> DFlashTarget for &mut T {
    fn requires_tokenwise_verification(&self) -> bool {
        (**self).requires_tokenwise_verification()
    }

    fn embed_tokens(&mut self, input_ids: &Array) -> Result<Array, Exception> {
        (**self).embed_tokens(input_ids)
    }

    fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
        capture: &mut SpecCapture,
    ) -> Result<Array, Exception> {
        (**self).forward_with_capture(input_ids, mask, kv_cache, mamba_cache, capture)
    }

    fn prefill_with_capture(
        &mut self,
        input_ids: &Array,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
        capture: &mut SpecCapture,
    ) -> Result<Array, Exception> {
        (**self).prefill_with_capture(input_ids, kv_cache, mamba_cache, capture)
    }

    fn verify_with_capture(
        &mut self,
        input_ids: &Array,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
        capture: &mut SpecCapture,
    ) -> Result<Array, Exception> {
        (**self).verify_with_capture(input_ids, kv_cache, mamba_cache, capture)
    }

    fn lm_head_project(&mut self, hidden: &Array) -> Result<Array, Exception> {
        (**self).lm_head_project(hidden)
    }

    fn target_hidden_size(&self) -> i32 {
        (**self).target_hidden_size()
    }

    fn target_num_layers(&self) -> usize {
        (**self).target_num_layers()
    }

    fn target_num_kv_heads(&self) -> i32 {
        (**self).target_num_kv_heads()
    }

    fn target_head_dim(&self) -> i32 {
        (**self).target_head_dim()
    }

    fn target_needs_mamba_cache(&self) -> bool {
        (**self).target_needs_mamba_cache()
    }

    fn reset_state(&mut self) {
        (**self).reset_state();
    }

    fn make_kv_cache(&self, max_seq_len: usize) -> KVCache {
        (**self).make_kv_cache(max_seq_len)
    }

    fn make_kv_cache_with_mode(
        &self,
        max_seq_len: usize,
        mode: pmetal_cache::kv_cache::CacheMode,
    ) -> KVCache {
        (**self).make_kv_cache_with_mode(max_seq_len, mode)
    }

    fn make_mamba_cache(&self) -> Option<MambaCache> {
        (**self).make_mamba_cache()
    }

    fn rollback_rejected(&mut self, kv_cache: &mut KVCache, n: usize) -> Result<(), Exception> {
        (**self).rollback_rejected(kv_cache, n)
    }

    fn rollback_hybrid_rejected(
        &mut self,
        kv_cache: &mut KVCache,
        mamba_cache: Option<&mut MambaCache>,
        mamba_snapshots: Option<&[pmetal_cache::kv_cache::MambaSnapshot]>,
        capture: &mut SpecCapture,
        block: &[u32],
        accepted_inputs: usize,
    ) -> Result<(), Exception> {
        (**self).rollback_hybrid_rejected(
            kv_cache,
            mamba_cache,
            mamba_snapshots,
            capture,
            block,
            accepted_inputs,
        )
    }

    fn supports_tree_verify(&self) -> bool {
        (**self).supports_tree_verify()
    }

    fn tree_mask_dtype(&self) -> i32 {
        (**self).tree_mask_dtype()
    }

    fn forward_tree_verify(
        &mut self,
        input_ids: &Array,
        position_ids: &Array,
        attention_mask: &Array,
        parents: &[i32],
        kv_cache: Option<&mut KVCache>,
        capture: &mut SpecCapture,
    ) -> Result<Array, Exception> {
        (**self).forward_tree_verify(
            input_ids,
            position_ids,
            attention_mask,
            parents,
            kv_cache,
            capture,
        )
    }

    fn compact_tree_cache(
        &mut self,
        kv_cache: Option<&mut KVCache>,
        past_length: usize,
        tree_length: usize,
        accepted_indices: &[usize],
    ) -> Result<(), Exception> {
        (**self).compact_tree_cache(kv_cache, past_length, tree_length, accepted_indices)
    }
}

// ----------------------------------------------------------------------------
// Configuration / outputs
// ----------------------------------------------------------------------------

/// Runtime configuration for [`DFlashDecoder::generate`].
#[derive(Debug, Clone)]
pub struct DFlashConfig {
    /// How many tokens to generate, which tokens stop the generation, and how
    /// each is drawn: the target's own sampling, as plain decoding would
    /// draw it. [`GenerationConfig::greedy`] is greedy decoding.
    pub generation: GenerationConfig,
    /// Optional override for the draft block size. `None` uses the value
    /// stored in the draft model config.
    pub speculative_tokens: Option<usize>,
    /// Whether tree verification ([`DFlashDecoder::generate_ddtree`])
    /// shrinks its tree while the draft keeps winning. It never grows past
    /// the budget it is given.
    pub adaptive_tree_budget: bool,
    /// Whether linear DFlash rounds dynamically adapt the draft verify width
    /// using [`crate::speculative::AdaptiveDraftBudget`].
    pub adaptive_draft_width: bool,
    /// KV cache mode for target attention caches (e.g., `Standard`, `Quantized`, `TurboQuant`).
    pub cache_mode: pmetal_cache::kv_cache::CacheMode,
    /// Fuse lightweight online folded INT8 Markov / n-gram siblings & continuations
    /// with DFlash / DFlash2 / DSpark drafting (enables multi-branch tree verify
    /// on DFlash2/DSpark with strictly zero Gumbel noise on greedy targets).
    pub markov_fusion: bool,
    /// Logit boost applied to folded INT8 Markov transitions when `markov_fusion` is active.
    pub markov_boost: f32,
    /// Set from another thread to end the generation after the step in
    /// flight: the output holds the tokens decided so far. How a caller
    /// stops a long run (Ctrl-C in the Python bindings).
    pub cancel: Option<Arc<AtomicBool>>,
}

impl DFlashConfig {
    /// Decode as `generation` says.
    pub fn new(generation: GenerationConfig) -> Self {
        Self {
            generation,
            speculative_tokens: None,
            adaptive_tree_budget: true,
            adaptive_draft_width: false,
            cache_mode: pmetal_cache::kv_cache::CacheMode::Standard,
            markov_fusion: false,
            markov_boost: 1.25,
            cancel: None,
        }
    }

    /// Enable or disable adaptive verify width selection for linear DFlash decoding.
    #[must_use]
    pub fn with_adaptive_draft_width(mut self, enabled: bool) -> Self {
        self.adaptive_draft_width = enabled;
        self
    }

    /// Enable or disable DSpark-style folded INT8 Markov / n-gram fusion.
    #[must_use]
    pub fn with_markov_fusion(mut self, enabled: bool) -> Self {
        self.markov_fusion = enabled;
        self
    }

    /// Set the folded INT8 Markov transition logit boost.
    #[must_use]
    pub fn with_markov_boost(mut self, boost: f32) -> Self {
        self.markov_boost = boost.max(0.0);
        self
    }
}

/// Effective draft-tree Gumbel noise scale for `gen_config` (strictly `0.0` for
/// noise-free greedy draft trees).
#[inline]
#[must_use]
pub fn draft_tree_noise_scale(gen_config: &GenerationConfig) -> f32 {
    crate::speculative_gate::draft_tree_noise_scale(gen_config.do_sample, gen_config.temperature)
}

/// Derive the [`crate::speculative_gate::DraftTreeNoisePolicy`] for `gen_config`.
#[inline]
#[must_use]
pub fn draft_tree_noise_policy(
    gen_config: &GenerationConfig,
) -> crate::speculative_gate::DraftTreeNoisePolicy {
    crate::speculative_gate::DraftTreeNoisePolicy::for_sampling(
        gen_config.do_sample,
        gen_config.temperature,
        Some(crate::speculative_gate::DEFAULT_TREE_PRUNE_SIGMA),
    )
}

impl Default for DFlashConfig {
    fn default() -> Self {
        Self::new(GenerationConfig::greedy(128))
    }
}

/// End-of-run metrics for one [`DFlashDecoder::generate`] call.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct DFlashMetrics {
    /// Accepted-token counts per speculative step. One entry per iteration.
    pub acceptance_lengths: Vec<usize>,
    /// Total new tokens produced (not counting the prompt).
    pub num_generated: usize,
    /// Number of proposals, excluding the seed token of each block.
    pub total_drafted: usize,
    /// Number of accepted proposals retained in the output.
    pub total_accepted: usize,
}

impl DFlashMetrics {
    /// Average acceptance length. Returns 0.0 for a run with no iterations.
    pub fn avg_acceptance_length(&self) -> f32 {
        if self.acceptance_lengths.is_empty() {
            0.0
        } else {
            let sum: usize = self.acceptance_lengths.iter().sum();
            sum as f32 / self.acceptance_lengths.len() as f32
        }
    }

    /// Acceptance rate = accepted / drafted. Zero when nothing was drafted.
    pub fn acceptance_rate(&self) -> f32 {
        if self.total_drafted == 0 {
            0.0
        } else {
            self.total_accepted as f32 / self.total_drafted as f32
        }
    }
}

/// Result of a [`DFlashDecoder::generate`] call.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct DFlashOutput {
    /// Token ids, including the prompt. A stop token ends the generation and
    /// is not part of the output.
    pub tokens: Vec<u32>,
    /// Whether a stop token ended the generation.
    pub stopped_by_token: bool,
    /// Metrics collected during the run.
    pub metrics: DFlashMetrics,
}

// ----------------------------------------------------------------------------
// Decoder
// ----------------------------------------------------------------------------

/// One generation in flight: the target's caches, the draft's context, the
/// tokens so far and the sampler that draws them.
struct Run {
    kv_cache: KVCache,
    mamba_cache: Option<MambaCache>,
    capture: SpecCapture,
    draft_cache: Vec<KVCache>,
    sampler: DecodeSampler,
    /// The prompt, then what has been generated.
    tokens: Vec<u32>,
    /// The target's tapped hidden states of the positions decided since the
    /// last draft.
    target_hidden: Array,
    metrics: DFlashMetrics,
    prompt_len: usize,
    /// `prompt_len + max_new_tokens`.
    total_max: usize,
    /// A stop token was drawn, or the length is reached.
    finished: bool,
    /// A stop token was drawn.
    stopped_by_token: bool,
    /// [`DFlashConfig::cancel`].
    cancel: Option<Arc<AtomicBool>>,
    /// How many of `tokens` have gone to the caller's `on_token`.
    delivered: usize,
}

impl Run {
    /// Append drawn tokens, stopping at a stop token (which is dropped), the
    /// length limit, or a cancellation.
    fn emit(&mut self, drawn: &[u32], config: &GenerationConfig) {
        for &token in drawn {
            if config.is_stop_token(token) {
                self.stopped_by_token = true;
                self.finished = true;
                return;
            }
            if self.tokens.len() >= self.total_max {
                self.finished = true;
                return;
            }
            self.tokens.push(token);
        }
        self.finished = self.tokens.len() >= self.total_max
            || self
                .cancel
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::SeqCst));
    }

    /// Mid-tick partial emission for a verified speculative block: streams
    /// each accepted token to `on_token` immediately as it is validated rather
    /// than buffering the entire speculative round first. A stop token or
    /// length limit can truncate even the matched proposals preceding it.
    ///
    /// Returns the number of tokens actually kept and delivered.
    fn emit_verified_streaming(
        &mut self,
        path: &[u32],
        drafted: usize,
        config: &GenerationConfig,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> usize {
        let before = self.tokens.len();
        for &token in path {
            if config.is_stop_token(token) {
                self.stopped_by_token = true;
                self.finished = true;
                break;
            }
            if self.tokens.len() >= self.total_max {
                self.finished = true;
                break;
            }
            self.tokens.push(token);
            self.delivered = self.tokens.len();
            if !on_token(token) {
                self.finished = true;
                break;
            }
        }
        if !self.finished {
            self.finished = self.tokens.len() >= self.total_max
                || self
                    .cancel
                    .as_ref()
                    .is_some_and(|flag| flag.load(Ordering::SeqCst));
        }
        let kept = self.tokens.len() - before;
        self.metrics.acceptance_lengths.push(kept);
        self.metrics.total_drafted += drafted;
        self.metrics.total_accepted += kept.min(path.len().saturating_sub(1));
        kept
    }

    /// Hand the tokens decided since the last call to `on_token`, in order. A
    /// `false` from it ends the generation.
    fn deliver(&mut self, on_token: &mut dyn FnMut(u32) -> bool) {
        while self.delivered < self.tokens.len() {
            let token = self.tokens[self.delivered];
            self.delivered += 1;
            if !on_token(token) {
                self.finished = true;
                return;
            }
        }
    }

    fn finish(mut self) -> DFlashOutput {
        self.metrics.num_generated = self.tokens.len() - self.prompt_len;
        DFlashOutput {
            tokens: self.tokens,
            stopped_by_token: self.stopped_by_token,
            metrics: self.metrics,
        }
    }
}

/// DFlash speculative decoder.
///
/// Holds a target model, a DFlash draft, and a reusable [`SpecCapture`]
/// buffer. One instance is intended to service many `generate` calls — the
/// draft / target weights stay resident and only the per-request KV caches
/// are allocated fresh.
pub struct DFlashDecoder<T: DFlashTarget> {
    target: T,
    draft: DFlashDraft,
    target_layer_ids: Vec<usize>,
    force_block_verify: bool,
    stochastic_tree_verify: bool,
}

impl<T: DFlashTarget> DFlashDecoder<T> {
    /// Create a new decoder.
    ///
    /// `target_layer_ids` tells the loop which target layers to tap for the
    /// draft's conditioning input; it must match the
    /// `dflash_config.target_layer_ids` the draft was trained with, which
    /// it takes from the draft (either generation).
    pub fn new(target: T, draft: impl Into<DFlashDraft>) -> Self {
        let draft = draft.into();
        let target_layer_ids = draft.target_layer_ids();
        Self {
            target,
            draft,
            target_layer_ids,
            force_block_verify: false,
            stochastic_tree_verify: false,
        }
    }

    /// Enable stochastic tree verification in [`Self::generate_ddtree_with`]
    /// when a non-greedy sampler is supplied, instead of falling back to linear
    /// DFlash verification.
    #[must_use]
    pub fn with_stochastic_tree_verify(mut self, enabled: bool) -> Self {
        self.stochastic_tree_verify = enabled;
        self
    }

    /// Opt into batched verification even for targets whose batched logits
    /// may differ from their single-token logits. Intended for benchmarks.
    #[must_use]
    pub fn with_block_verification(mut self, enabled: bool) -> Self {
        self.force_block_verify = enabled;
        self
    }

    /// Whether linear rounds verify with single-token target forwards.
    pub fn verifies_tokenwise(&self) -> bool {
        !self.force_block_verify && self.target.requires_tokenwise_verification()
    }

    /// Borrow the underlying target model (mutably).
    pub fn target_mut(&mut self) -> &mut T {
        &mut self.target
    }

    /// Borrow the underlying draft model.
    pub fn draft(&self) -> &DFlashDraft {
        &self.draft
    }

    /// Take the draft model back, for a caller that lends it to a decoder
    /// for one request and keeps it between requests.
    pub fn into_draft(self) -> DFlashDraft {
        self.draft
    }

    /// The draft block size a run uses: the override, within what the draft
    /// was trained for.
    fn block_size(&self, config: &DFlashConfig) -> usize {
        config
            .speculative_tokens
            .unwrap_or_else(|| self.draft.block_size())
            .max(1)
            .min(self.draft.block_size())
    }

    /// Start a generation: reset the target, prefill the prompt (recording
    /// the tapped hidden states the draft conditions on) and draw the first
    /// token. `headroom` is how many tokens past the last emitted one a
    /// verify step writes before it rolls the rejected tail back.
    fn begin(
        &mut self,
        prompt: &[u32],
        config: &DFlashConfig,
        headroom: usize,
        mut sampler: DecodeSampler,
    ) -> Result<(Run, Array), Exception> {
        if prompt.is_empty() {
            return Err(Exception::custom("DFlash: the prompt has no tokens"));
        }
        let total_max = prompt
            .len()
            .checked_add(config.generation.max_new_tokens)
            .filter(|&n| {
                n.checked_add(headroom)
                    .is_some_and(|size| size <= i32::MAX as usize)
            })
            .ok_or_else(|| {
                Exception::custom("DFlash: sequence length exceeds the runtime index range")
            })?;
        self.target.reset_state();
        let mut kv_cache = self
            .target
            .make_kv_cache_with_mode(total_max + headroom, config.cache_mode);

        // Defensive sanity check: rolling back across a sliding-window
        // eviction boundary would silently produce wrong outputs because
        // the rolled-back positions may already have been dropped from
        // the cache. Refuse to run if the cache window is smaller than the
        // block size we may need to rewind.
        let cache_window = match kv_cache.config().mode {
            pmetal_cache::kv_cache::CacheMode::SlidingWindow { window_size } => Some(window_size),
            pmetal_cache::kv_cache::CacheMode::Rotating { max_size, .. } => Some(max_size),
            _ => None,
        };
        if let Some(window) = cache_window
            && window < headroom + 1
        {
            return Err(Exception::custom(format!(
                "DFlashDecoder: target cache window ({window}) must be larger than \
                 the speculative block ({headroom}) so a rejected-tail rollback \
                 can land on positions that are still in the window."
            )));
        }
        let mut mamba_cache = self.target.make_mamba_cache();
        let mut capture = SpecCapture::with_layers(self.target_layer_ids.clone());
        let draft_cache = self.draft.make_cache(total_max);

        // Retain draft taps in prompt order but bound the target's attention
        // and vocabulary projections just as in ordinary cached generation.
        let mut taps = Vec::new();
        let last_logits = crate::generation::run_cached_prefill_chunks(
            prompt,
            config.generation.prefill_step_size,
            |input| {
                capture.clear();
                let logits = self.target.prefill_with_capture(
                    input,
                    Some(&mut kv_cache),
                    mamba_cache.as_mut(),
                    &mut capture,
                )?;
                let hidden = capture.stack_hidden()?;
                if input.dim(1) as usize != prompt.len() {
                    hidden.eval();
                }
                taps.push(hidden);
                Ok(logits)
            },
        )?;
        let first = read_token(&sampler.sample(&last_row(&last_logits)))?;
        let target_hidden = join_taps(taps);

        let mut run = Run {
            kv_cache,
            mamba_cache,
            capture,
            draft_cache,
            sampler,
            tokens: prompt.to_vec(),
            target_hidden,
            metrics: DFlashMetrics::default(),
            prompt_len: prompt.len(),
            total_max,
            finished: config.generation.max_new_tokens == 0,
            stopped_by_token: false,
            cancel: config.cancel.clone(),
            delivered: prompt.len(),
        };
        if !run.finished {
            run.emit(&[first], &config.generation);
        }
        Ok((run, last_logits))
    }

    /// Run the DFlash draft/verify loop from `prompt`.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        config: &DFlashConfig,
    ) -> Result<DFlashOutput, Exception> {
        self.generate_with(
            prompt,
            config,
            config.generation.sampler(prompt),
            &mut |_| true,
        )
    }

    /// [`generate`](Self::generate) drawing through `sampler`, which must
    /// continue `prompt` (see [`GenerationConfig::sampler`]): a caller that
    /// wants more of the draw than the config says, such as a grammar the
    /// output must follow (`DecodeSampler::with_processor`), builds it
    /// itself. `on_token` sees each token as it is decided, a round's tokens
    /// together; returning `false` ends the generation.
    pub fn generate_with(
        &mut self,
        prompt: &[u32],
        config: &DFlashConfig,
        sampler: DecodeSampler,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<DFlashOutput, Exception> {
        let max_block_size = self.block_size(config);
        if max_block_size < 2 {
            // A block of one has nothing to guess.
            return self.plain_with(prompt, config, sampler, on_token);
        }
        let tokenwise = self.verifies_tokenwise();
        let headroom = if tokenwise { 1 } else { max_block_size };
        let (mut run, _) = self.begin(prompt, config, headroom, sampler)?;
        run.deliver(on_token);

        let mut adaptive_budget = config
            .adaptive_draft_width
            .then(|| crate::speculative::AdaptiveDraftBudget::new(max_block_size - 1, 0.25));

        while !run.finished {
            let remaining = run.total_max.saturating_sub(run.tokens.len());
            let draft_len = match adaptive_budget.as_ref() {
                Some(budget) => budget.next_depth(remaining.saturating_sub(1)),
                None if tokenwise => (max_block_size - 1).min(remaining),
                None => max_block_size - 1,
            };
            let block_size = draft_len + 1;

            // Draft: start with the latest accepted token, fill the rest
            // with mask-token noise.
            let seed_token = *run.tokens.last().expect("the prompt is not empty");
            let mut block = Vec::with_capacity(block_size);
            block.push(seed_token);
            if draft_len > 0 {
                block.resize(block_size, self.draft.mask_token_id() as u32);

                // noise_embedding is the target's token embedding of the block.
                let noise_embedding = self.target.embed_tokens(&array_from_row(&block))?;

                // `target_hidden` holds only the positions since the last draft;
                // the draft cache holds the rest of the context.
                let target = &mut self.target;
                let drafted = self.draft.propose(
                    &noise_embedding,
                    seed_token as i32,
                    &run.target_hidden,
                    &mut run.draft_cache,
                    &mut |hidden| target.lm_head_project(hidden),
                    draft_len,
                )?;
                for (slot, token) in block[1..].iter_mut().zip(read_tokens(&drafted)?) {
                    *slot = token;
                }
            }

            if tokenwise {
                let before = run.tokens.len();
                let mut taps = Vec::with_capacity(block_size);
                let mut matched = 0;
                for position in 0..block_size {
                    let (token, _) = self.target_step(&mut run)?;
                    run.emit(&[token], &config.generation);
                    run.deliver(on_token);
                    let agrees = block.get(position + 1) == Some(&token);
                    if agrees && !run.stopped_by_token {
                        matched += 1;
                    }
                    if run.finished {
                        break;
                    }
                    taps.push(run.capture.stack_hidden()?);
                    if !agrees {
                        break;
                    }
                }
                run.metrics
                    .acceptance_lengths
                    .push(run.tokens.len() - before);
                run.metrics.total_drafted += draft_len;
                run.metrics.total_accepted += matched;
                if let Some(budget) = adaptive_budget.as_mut() {
                    budget.observe(draft_len, matched);
                }
                if !run.finished {
                    if draft_len == 0 {
                        taps.insert(0, run.target_hidden.clone());
                    }
                    run.target_hidden = join_taps(taps);
                }
                continue;
            }

            // Snapshot the Mamba cache BEFORE verify so a partial-accept
            // rollback can replay the GDN/Indexer/PLE state through only the
            // accepted prefix. Pure-attention targets (Qwen3) have no
            // mamba_cache and this is a no-op.
            let mamba_snapshot: Option<Vec<pmetal_cache::kv_cache::MambaSnapshot>> =
                run.mamba_cache.as_ref().map(|c| c.snapshot());

            // Verify: one target forward pass over the whole block.
            run.capture.clear();
            let verify_logits = self.target.verify_with_capture(
                &array_from_row(&block),
                Some(&mut run.kv_cache),
                run.mamba_cache.as_mut(),
                &mut run.capture,
            )?;
            let verifier_hidden_all = run.capture.stack_hidden()?;

            // What the target draws at every position of the block, in one
            // block on a fork: the positions past the first disagreement are
            // never used, and only the kept tokens are committed.
            let rows = verify_logits.reshape(&[block_size as i32, verify_logits.dim(-1)]);
            let mut fork = run.sampler.fork();
            let drawn = read_tokens(&fork.sample_block(&rows))?;

            // Accept the longest prefix of the drafts the target drew too,
            // plus the token it drew where they part (or after the last).
            let matched = if draft_len > 0 {
                longest_prefix_match(&block[1..], &drawn[..draft_len])
            } else {
                0
            };
            let accepted_inputs = matched + 1;
            tracing::trace!(
                drafted = ?&block[1..],
                drawn = ?&drawn,
                matched,
                "dflash round"
            );

            if let Some(budget) = adaptive_budget.as_mut() {
                budget.observe(draft_len, matched);
            }

            // Rollback rejected positions in the target's KV & hybrid caches.
            self.target.rollback_hybrid_rejected(
                &mut run.kv_cache,
                run.mamba_cache.as_mut(),
                mamba_snapshot.as_deref(),
                &mut run.capture,
                &block,
                accepted_inputs,
            )?;

            // Commit & mid-tick stream accepted tokens immediately (only commit kept tokens).
            let emitted = &drawn[..accepted_inputs];
            let kept =
                run.emit_verified_streaming(emitted, draft_len, &config.generation, on_token);
            if kept > 0 {
                run.sampler.commit(&emitted[..kept]);
            }

            // The next draft step conditions on the tapped hidden states of
            // the accepted positions (accumulate unconsumed states if draft_len == 0).
            if draft_len == 0 {
                run.target_hidden =
                    ops::concatenate_axis(&[&run.target_hidden, &verifier_hidden_all], 1);
            } else {
                run.target_hidden = slice_axis_1(&verifier_hidden_all, 0, accepted_inputs as i32);
            }
        }
        Ok(run.finish())
    }

    /// Plain decoding with the same target and sampler, one token per forward
    /// and no draft: what [`Self::generate`] must reproduce, greedy or
    /// seeded, and the speed it is measured against. The metrics count one
    /// token per step.
    pub fn generate_plain(
        &mut self,
        prompt: &[u32],
        config: &DFlashConfig,
    ) -> Result<DFlashOutput, Exception> {
        self.plain_with(
            prompt,
            config,
            config.generation.sampler(prompt),
            &mut |_| true,
        )
    }

    // Plain and tokenwise verification must execute exactly the same
    // forward, sampling and history updates, including for seeded draws.
    fn target_step(&mut self, run: &mut Run) -> Result<(u32, Array), Exception> {
        run.capture.clear();
        let input = array_from_row(&run.tokens[run.tokens.len() - 1..]);
        let logits = self.target.forward_with_capture(
            &input,
            None,
            Some(&mut run.kv_cache),
            run.mamba_cache.as_mut(),
            &mut run.capture,
        )?;
        let token = read_token(&run.sampler.sample(&last_row(&logits)))?;
        Ok((token, logits))
    }

    fn plain_with(
        &mut self,
        prompt: &[u32],
        config: &DFlashConfig,
        sampler: DecodeSampler,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<DFlashOutput, Exception> {
        let (mut run, _) = self.begin(prompt, config, 1, sampler)?;
        run.deliver(on_token);
        let mut metrics = DFlashMetrics::default();
        while !run.finished {
            let (token, _) = self.target_step(&mut run)?;
            run.emit(&[token], &config.generation);
            run.deliver(on_token);
            metrics.acceptance_lengths.push(1);
        }
        let mut output = run.finish();
        // One token per step, the step that drew a stop token included.
        output.metrics.acceptance_lengths = metrics.acceptance_lengths;
        Ok(output)
    }

    /// The target's two likeliest next tokens after `prefix` and their
    /// logits, from one forward over it: how close a call it was where two
    /// decodings of the same target part ways.
    pub fn next_token_top_two(&mut self, prefix: &[u32]) -> Result<[(u32, f32); 2], Exception> {
        self.target.reset_state();
        let mut kv = self.target.make_kv_cache(prefix.len() + 1);
        let mut mamba = self.target.make_mamba_cache();
        let mut capture = SpecCapture::with_layers(Vec::new());
        let logits = self.target.prefill_with_capture(
            &array_from_row(prefix),
            Some(&mut kv),
            mamba.as_mut(),
            &mut capture,
        )?;
        Self::top_two(&logits)
    }

    /// Replay plain generation through the specified generated position.
    /// Return raw logits only if all draws, including that position, match.
    pub fn replay_plain_top_two(
        &mut self,
        prompt: &[u32],
        config: &DFlashConfig,
        generated: &[u32],
    ) -> Result<[(u32, f32); 2], Exception> {
        if generated.is_empty() || generated.len() > config.generation.max_new_tokens {
            return Err(Exception::custom("DFlash: invalid replay length"));
        }
        let (mut run, mut logits) =
            self.begin(prompt, config, 1, config.generation.sampler(prompt))?;
        for (i, &expected) in generated.iter().enumerate() {
            if i > 0 && !run.finished {
                let (token, step_logits) = self.target_step(&mut run)?;
                logits = step_logits;
                run.emit(&[token], &config.generation);
            }
            if run.tokens.get(prompt.len() + i) != Some(&expected) {
                return Err(Exception::custom(format!(
                    "DFlash: plain replay diverged at generated token {i}"
                )));
            }
        }
        Self::top_two(&logits)
    }

    fn top_two(logits: &Array) -> Result<[(u32, f32); 2], Exception> {
        let last = last_row(logits).as_dtype(Dtype::Float32.as_i32());
        let _ = last.eval();
        pmetal_runtime::check_unobserved_error()
            .map_err(|e| Exception::custom(format!("top two: {e}")))?;
        let values = last.as_slice::<f32>();
        let mut best = [(0u32, f32::NEG_INFINITY); 2];
        for (token, &logit) in values.iter().enumerate() {
            if logit > best[0].1 {
                best = [(token as u32, logit), best[0]];
            } else if logit > best[1].1 {
                best[1] = (token as u32, logit);
            }
        }
        Ok(best)
    }

    /// Tree-verify variant of [`Self::generate`]. For each draft round
    /// we build a budget-bounded candidate tree from the draft's
    /// output logits (via [`crate::ddtree::build_tree`]), compile it
    /// into verify-friendly inputs, run the target forward with the
    /// per-position RoPE and tree-visibility mask, then walk the
    /// posterior argmax through the tree to accept whichever path the
    /// target selects. This gives the target MULTIPLE siblings to
    /// choose from at each position instead of forcing it to accept a
    /// single linear prefix — significantly higher expected
    /// acceptance length per round when the draft is only moderately
    /// off (which is exactly pmetal's bf16-noise situation on iter
    /// 2+ of linear DFlash).
    ///
    /// **Adaptive budget.** The `tree_budget` argument is treated
    /// as the BASE; an EMA over recent matched counts may shrink
    /// the effective budget per round when the draft is winning
    /// consistently (a smaller tree captures the same useful
    /// candidates at lower per-round cost). The budget is never
    /// grown past the base — empirically the throughput plateau
    /// runs out around `base = 12-24` on Qwen3-4B, and growing
    /// past that costs more than it gains. Turn it off with
    /// [`DFlashConfig::adaptive_tree_budget`] for benchmarking.
    ///
    /// **Numerics note.** The tree forward routes through MLX's
    /// `has_mask=true` SDPA kernel specialization, while greedy
    /// decode and linear DFlash use `do_causal=true`. These
    /// specializations are mathematically equivalent but produce
    /// slightly different bf16 numerics due to different fused
    /// instruction orderings inside the steel attention kernel
    /// (see `mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.h`
    /// in ml-explore/mlx). The K/V values
    /// written to cache stay bit-exact (they come from RoPE +
    /// projection, both kernel-identical to the linear path), so
    /// the drift only affects which TOKEN the target picks at
    /// argmax — and only on positions where two top tokens are
    /// near-tied. At temperature > 0 this is invisible; at
    /// temperature = 0 it can produce 1–3 token differences from
    /// the canonical greedy baseline over a 128-token generation.
    /// The trade is roughly +25% throughput vs linear DFlash on
    /// Qwen3-4B at base budget 12. Callers that need strict
    /// greedy reproducibility should use [`Self::generate`]
    /// (linear) or set `tree_budget = 0`.
    ///
    /// Falls back to linear [`Self::generate`] when the target does
    /// not override [`DFlashTarget::supports_tree_verify`] (i.e.,
    /// anything that's not `NativeQwen3Target` today), for a DFlash 2
    /// draft, whose selector proposes one path rather than per-position
    /// distributions to branch on, and for any decoding that is not the
    /// plain argmax (a temperature, a penalty, a bias): the tree walks the
    /// target's argmax at every node, and a sampled token or one shaped by
    /// the history of its path has no such per-node reading.
    pub fn generate_ddtree(
        &mut self,
        prompt: &[u32],
        config: &DFlashConfig,
        tree_budget: usize,
    ) -> Result<DFlashOutput, Exception> {
        let sampler = config.generation.sampler(prompt);
        self.generate_ddtree_with(prompt, config, tree_budget, sampler, &mut |_| true)
    }

    /// Streaming variant of [`Self::generate_ddtree`] taking a caller-built
    /// [`DecodeSampler`] (e.g. with structured grammar processors) and calling
    /// `on_token` for every emitted token immediately as each accepted token is
    /// verified (mid-tick partial emission).
    ///
    /// Guarantees **zero Gumbel/sampling noise in greedy draft trees**: whenever
    /// `!config.generation.do_sample || config.generation.temperature <= 0.0`,
    /// `noise_scale == 0.0` and both tree candidate selection and tree verification
    /// execute deterministically with pure argmax.
    pub fn generate_ddtree_with(
        &mut self,
        prompt: &[u32],
        config: &DFlashConfig,
        tree_budget: usize,
        sampler: DecodeSampler,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<DFlashOutput, Exception> {
        let noise_policy = draft_tree_noise_policy(&config.generation);
        let is_greedy_target = noise_policy.is_noise_free();
        let can_markov_fuse_tree =
            config.markov_fusion && (self.draft.is_dflash2() || self.draft.is_dspark());
        if !self.target.supports_tree_verify()
            || tree_budget == 0
            || ((self.draft.is_dflash2() || self.draft.is_dspark()) && !can_markov_fuse_tree)
            || (!is_greedy_target && !sampler.is_plain_argmax() && !self.stochastic_tree_verify)
        {
            return self.generate_with(prompt, config, sampler, on_token);
        }
        let block_size = self.block_size(config);
        // Tree horizon = `block_size - 1` (the root eats one slot, the
        // other positions are drafted). Matches DDTree upstream.
        let draft_horizon = block_size.saturating_sub(1);
        if draft_horizon == 0 {
            return self.generate_with(prompt, config, sampler, on_token);
        }
        let tree_budget = tree_budget.max(1);
        let max_tree_nodes = 1 + tree_budget; // +1 for the root

        let tree_config;
        let active_config = if matches!(
            config.cache_mode,
            pmetal_cache::kv_cache::CacheMode::Standard
        ) {
            config
        } else {
            tracing::warn!(
                requested_cache_mode = ?config.cache_mode,
                "DDTree speculative verify requires CacheMode::Standard; switching cache mode to Standard"
            );
            tree_config = DFlashConfig {
                cache_mode: pmetal_cache::kv_cache::CacheMode::Standard,
                ..config.clone()
            };
            &tree_config
        };

        // Every round writes `max_tree_nodes` tokens and keeps at most
        // `max_tree_nodes - 1` (tree_budget) after compaction, so the cache
        // needs room for `prompt + max_new_tokens + max_tree_nodes` at peak.
        let (mut run, _) = self.begin(prompt, active_config, max_tree_nodes, sampler)?;
        run.deliver(on_token);
        let mut past_length = prompt.len(); // cache length after prefill
        let tree_seed = config.generation.seed.unwrap_or(0);
        let mut markov_drafter = config
            .markov_fusion
            .then(crate::speculative_gate::OnlineMarkovNgramDrafter::default);
        if let Some(ref mut md) = markov_drafter {
            md.observe_tokens(&run.tokens);
        }

        // ── Adaptive tree budget state ────────────────────────────────
        // The budget passed in is the BASE — it caps how big the tree
        // can be. We may shrink the EFFECTIVE budget per round when
        // the recent acceptance rate suggests the draft is winning
        // (in which case a smaller tree captures the same useful
        // candidates at lower per-round cost). We only ever shrink:
        // growing past `base_budget` consistently hurts throughput
        // because compute scales linearly with tree size while accept
        // length plateaus. Shrink-only adaptation is purely a Pareto
        // improvement.
        let base_budget = tree_budget;
        let min_budget = (base_budget / 3).max(4);
        let mut effective_budget = base_budget;
        // EMA over per-round `matched` (= accepted_count - 1). The
        // optimistic prior of 1.5 keeps the budget at base for the
        // first few rounds while the EMA warms up.
        let mut ema_matched: f32 = 1.5;
        let ema_alpha: f32 = 0.35;

        while !run.finished {
            let seed_token = *run.tokens.last().expect("the prompt is not empty");
            let prev_before_seed =
                (run.tokens.len() >= 2).then(|| run.tokens[run.tokens.len() - 2]);

            // ── Draft: build noise embedding and run draft forward ──
            let mut block = Vec::with_capacity(block_size);
            block.push(seed_token);
            block.resize(block_size, self.draft.mask_token_id() as u32);
            let noise_embedding = self.target.embed_tokens(&array_from_row(&block))?;

            let target = &mut self.target;
            let tree = if let Some(draft_logits) = self.draft.guess_logits(
                &noise_embedding,
                &run.target_hidden,
                &mut run.draft_cache,
                &mut |hidden| target.lm_head_project(hidden),
                draft_horizon,
            )? {
                // [draft_horizon, vocab]
                let draft_logits_2d =
                    draft_logits.reshape(&[draft_horizon as i32, draft_logits.dim(2)]);
                // Apply folded INT8 Markov fusion and/or stochastic Gumbel tree noise.
                // On greedy targets (`noise_policy.is_noise_free()`), strictly ZERO noise
                // is ever injected.
                let scored_logits = if !noise_policy.is_noise_free() || markov_drafter.is_some() {
                    let vocab = draft_logits_2d.dim(1) as usize;
                    let f32_arr = draft_logits_2d.as_dtype(Dtype::Float32.as_i32());
                    let _ = f32_arr.eval();
                    pmetal_runtime::check_unobserved_error()
                        .map_err(|e| Exception::custom(format!("DFlash draft logits: {e}")))?;
                    let mut buf = f32_arr.as_slice::<f32>().to_vec();
                    let mut p2 = prev_before_seed;
                    let mut p1 = seed_token;
                    for depth in 0..draft_horizon {
                        let row = &mut buf[depth * vocab..(depth + 1) * vocab];
                        if let Some(ref md) = markov_drafter {
                            md.fuse_logits_row(
                                p2,
                                p1,
                                row,
                                config.markov_boost,
                                &noise_policy,
                                tree_seed,
                                past_length as u64 + depth as u64,
                            );
                            // Advance greedy state estimate for deeper Markov conditioning.
                            let mut best_tok = 0u32;
                            let mut best_v = f32::NEG_INFINITY;
                            for (tid, &val) in row.iter().enumerate() {
                                if val > best_v {
                                    best_v = val;
                                    best_tok = tid as u32;
                                }
                            }
                            p2 = Some(p1);
                            p1 = best_tok;
                        } else {
                            noise_policy.apply_to_logits_row(
                                row,
                                tree_seed,
                                past_length as u64 + depth as u64,
                            );
                        }
                    }
                    Array::from_f32_slice(&buf, &[draft_horizon as i32, vocab as i32])
                } else {
                    draft_logits_2d
                };
                crate::ddtree::build_tree(&scored_logits, effective_budget)
            } else {
                // DFlash-2 / DSpark linear proposal fused with folded INT8 Markov sibling branches.
                let drafted_arr = self.draft.propose(
                    &noise_embedding,
                    seed_token as i32,
                    &run.target_hidden,
                    &mut run.draft_cache,
                    &mut |hidden| target.lm_head_project(hidden),
                    draft_horizon,
                )?;
                let linear_draft = read_tokens(&drafted_arr)?;
                let md = markov_drafter.as_ref().ok_or_else(|| {
                    Exception::custom("DFlash-2/DSpark tree verify requires markov_fusion")
                })?;
                md.build_fused_markov_tree(
                    prev_before_seed,
                    seed_token,
                    &linear_draft,
                    effective_budget,
                    &noise_policy,
                    tree_seed,
                    past_length as u64,
                )
            };

            let compiled = crate::ddtree::compile_tree(
                &tree,
                seed_token as i32,
                past_length as i32,
                past_length as i32,
                self.target.tree_mask_dtype(),
            );
            let tree_length = compiled.current_length;

            // ── Verify: target forward with tree inputs ─────────────
            run.capture.clear();
            let verify_logits = self.target.forward_tree_verify(
                &compiled.verify_input_ids,
                &compiled.verify_position_ids,
                &compiled.attention_mask,
                &compiled.parents,
                Some(&mut run.kv_cache),
                &mut run.capture,
            )?;
            // Greedy target ALWAYS verifies with pure noise-free argmax.
            let verifier_tokens = if !is_greedy_target
                && self.stochastic_tree_verify
                && !run.sampler.is_plain_argmax()
            {
                let mut tree_sampler = run.sampler.fork();
                let logits_2d = verify_logits.reshape(&[tree_length as i32, verify_logits.dim(-1)]);
                let sampled = read_tokens(&tree_sampler.sample_block(&logits_2d))?;
                sampled.into_iter().map(|t| t as i32).collect()
            } else {
                argmax_last_axis(&verify_logits)?
            };
            let verifier_hidden_all = run.capture.stack_hidden()?;

            // ── Walk the verified path ──────────────────────────────
            let (accepted_indices, bonus_token) =
                crate::ddtree::follow_verified_tree(&tree.child_maps, &verifier_tokens);
            let accepted_count = accepted_indices.len();
            let matched = accepted_count.saturating_sub(1);

            tracing::trace!(
                budget = effective_budget,
                tree_length,
                accepted = accepted_count,
                matched,
                bonus = bonus_token,
                ema = ema_matched,
                "ddtree round"
            );

            // ── Adaptive budget update ──────────────────────────────
            if config.adaptive_tree_budget {
                ema_matched = ema_matched * (1.0 - ema_alpha) + matched as f32 * ema_alpha;
                effective_budget = if ema_matched >= 2.0 {
                    (base_budget / 2).max(min_budget)
                } else if ema_matched >= 1.2 {
                    (base_budget * 2 / 3).max(min_budget)
                } else {
                    base_budget
                };
            }

            // ── Commit & mid-tick partial stream accepted path ──────
            // `accepted_indices[0]` is the root — the seed we already
            // have in `run.tokens`. For positions 1..accepted_count
            // we pull the tree's token id.
            let mut emitted: Vec<u32> = accepted_indices[1..]
                .iter()
                .map(|&idx| tree.node_token_ids[idx - 1] as u32)
                .collect();
            emitted.push(bonus_token as u32);
            let kept = run.emit_verified_streaming(
                &emitted,
                tree_length.saturating_sub(1),
                &config.generation,
                on_token,
            );
            if kept > 0 {
                run.sampler.commit(&emitted[..kept]);
                if let Some(ref mut md) = markov_drafter {
                    md.observe_tokens(&emitted[..kept]);
                }
            }

            // ── Compact the cache strictly to kept accepted positions ─
            // Roll back both rejected tree branches AND any accepted nodes past
            // an early stop-token / max_new_tokens boundary.
            let keep_tree_nodes = if run.finished {
                kept.min(accepted_count)
            } else {
                accepted_count
            };
            let kept_indices = &accepted_indices[..keep_tree_nodes];
            self.target.compact_tree_cache(
                Some(&mut run.kv_cache),
                past_length,
                tree_length,
                kept_indices,
            )?;
            past_length += keep_tree_nodes;

            // ── Next round's target_hidden = selected rows ─────────
            if !run.finished && keep_tree_nodes > 0 {
                let accepted_i32: Vec<i32> = kept_indices.iter().map(|&i| i as i32).collect();
                let idx_arr = Array::from_slice(&accepted_i32, &[keep_tree_nodes as i32]);
                run.target_hidden = verifier_hidden_all.take_axis(&idx_arr, 1);
            }
        }
        Ok(run.finish())
    }
}

// ----------------------------------------------------------------------------
// Array <-> Vec helpers
// ----------------------------------------------------------------------------

fn array_from_row(tokens: &[u32]) -> Array {
    let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
    Array::from_slice(&ids, &[1, ids.len() as i32])
}

fn slice_axis_1(arr: &Array, start: i32, stop: i32) -> Array {
    let rank = arr.shape().len();
    let mut start_v = vec![0i32; rank];
    let mut stop_v: Vec<i32> = arr.shape().to_vec();
    start_v[1] = start;
    stop_v[1] = stop;
    arr.slice(&start_v, &stop_v)
}

/// Join captured hidden states in chronological order along the time axis.
fn join_taps(mut taps: Vec<Array>) -> Array {
    if taps.len() == 1 {
        taps.pop().expect("one captured chunk")
    } else {
        ops::concatenate_axis(&taps.iter().collect::<Vec<_>>(), 1)
    }
}

/// `[B, 1, vocab]` logits of one position as `[B, vocab]`.
fn last_row(logits: &Array) -> Array {
    logits.reshape(&[logits.dim(0), logits.dim(-1)])
}

/// The one token of an evaluated-on-demand `[1]` or scalar array.
fn read_token(token: &Array) -> Result<u32, Exception> {
    token
        .try_eval()
        .map_err(|e| Exception::custom(format!("DFlash sampling: {e}")))?;
    Ok(token.item_u32())
}

/// Materialize a lazy array of unsigned token ids.
fn read_tokens(ids: &Array) -> Result<Vec<u32>, Exception> {
    let ids = ids.as_dtype(Dtype::Uint32.as_i32());
    let _ = ids.eval();
    pmetal_runtime::check_unobserved_error()
        .map_err(|e| Exception::custom(format!("DFlash tokens: {e}")))?;
    Ok(ids.as_slice::<u32>().to_vec())
}

/// Compute `argmax(logits, axis=-1)` and materialize the result as token ids.
fn argmax_last_axis(logits: &Array) -> Result<Vec<i32>, Exception> {
    let argmax = ops::argmax_axis(logits, -1);
    let _ = argmax.eval();
    pmetal_runtime::check_unobserved_error()
        .map_err(|e| Exception::custom(format!("DFlash verify argmax: {e}")))?;
    Ok(argmax.as_slice::<u32>().iter().map(|&u| u as i32).collect())
}

fn longest_prefix_match(drafted: &[u32], verifier: &[u32]) -> usize {
    drafted
        .iter()
        .zip(verifier.iter())
        .take_while(|(d, v)| d == v)
        .count()
}

// ----------------------------------------------------------------------------
// Qwen3 target implementation
// ----------------------------------------------------------------------------

use crate::DynamicModel;
use crate::architectures::qwen3::Qwen3ForCausalLM;
use crate::architectures::qwen3_next::Qwen3NextForCausalLM;

impl DFlashTarget for Qwen3ForCausalLM {
    fn embed_tokens(&mut self, input_ids: &Array) -> Result<Array, Exception> {
        Module::forward(&mut self.model.embed_tokens, input_ids)
    }

    fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        _mamba_cache: Option<&mut MambaCache>,
        capture: &mut SpecCapture,
    ) -> Result<Array, Exception> {
        // Qwen3 has no linear-attention layers — mamba_cache is unused.
        Qwen3ForCausalLM::forward_with_capture(self, input_ids, mask, kv_cache, capture)
    }

    fn lm_head_project(&mut self, hidden: &Array) -> Result<Array, Exception> {
        if let Some(ref mut lm_head) = self.lm_head {
            Ok(lm_head.forward(hidden)?)
        } else {
            Ok(self.model.embed_tokens.as_linear(hidden))
        }
    }

    fn target_hidden_size(&self) -> i32 {
        self.config.hidden_size
    }

    fn target_num_layers(&self) -> usize {
        self.config.num_hidden_layers as usize
    }

    fn target_num_kv_heads(&self) -> i32 {
        self.config.num_kv_heads()
    }

    fn target_head_dim(&self) -> i32 {
        self.config.get_head_dim()
    }

    fn make_kv_cache_with_mode(
        &self,
        max_seq_len: usize,
        mode: pmetal_cache::kv_cache::CacheMode,
    ) -> KVCache {
        let mut cfg = KVCacheConfig::new(
            self.target_num_layers(),
            max_seq_len,
            self.target_num_kv_heads() as usize,
            self.target_head_dim() as usize,
        )
        .with_mode(mode);
        let dt = self.model.embed_tokens.weight.as_ref().dtype();
        if matches!(dt, Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16) {
            cfg = cfg.with_dtype(dt);
        }
        KVCache::new(cfg)
    }

    fn supports_tree_verify(&self) -> bool {
        !self.config.use_sliding_window
    }

    fn tree_mask_dtype(&self) -> i32 {
        let dt = self.model.embed_tokens.weight.as_ref().dtype();
        match dt {
            Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16 => dt.as_i32(),
            _ => Dtype::Bfloat16.as_i32(),
        }
    }

    fn forward_tree_verify(
        &mut self,
        input_ids: &Array,
        position_ids: &Array,
        attention_mask: &Array,
        _parents: &[i32],
        kv_cache: Option<&mut KVCache>,
        capture: &mut SpecCapture,
    ) -> Result<Array, Exception> {
        let pos_1d = position_ids.reshape(&[-1]);
        let hidden = self.model.forward_with_capture(
            input_ids,
            Some(attention_mask),
            kv_cache,
            Some(&pos_1d),
            Some(capture),
        )?;
        self.lm_head_project(&hidden)
    }
}

// ----------------------------------------------------------------------------
// DynamicModel target implementation
// ----------------------------------------------------------------------------

/// Apply Gemma 4-style final logit softcap: `cap * tanh(x / cap)`.
/// Returns the input unchanged when `cap` is `None`.
fn apply_logit_softcap(logits: &Array, cap: Option<f32>) -> Array {
    match cap {
        Some(c) => {
            // Pre-cast the scalar to the logit dtype. A bare `from_f32`
            // here would promote bf16 logits to f32 for the divide/tanh
            // round-trip (same footgun as gemma4_native). Cheap post-
            // forward op, but the rule applies everywhere.
            let c_arr = Array::from_f32(c).as_dtype(logits.dtype().as_i32());
            let scaled = logits.divide(&c_arr);
            let tanh = pmetal_runtime::compat::ops::tanh(&scaled);
            tanh.multiply(&c_arr)
        }
        None => logits.clone(),
    }
}

/// Return an explicit "not yet wired" error for architectures that do not
/// yet have a `forward_with_capture` entry point. Callers should see a
/// clear message telling them which model type is missing capture support.
fn dflash_architecture_unsupported(name: &str) -> Exception {
    Exception::custom(format!(
        "DFlashTarget: {name} does not support speculative hidden-state capture"
    ))
}

/// Collapse each captured Qwen4 hyper-connection to the width expected by
/// the draft. Prefill needs every tap but only the last target projection.
fn qwen4_capture_hidden(
    m: &mut crate::architectures::qwen4_exp::Qwen4ExpForCausalLM,
    input_ids: &Array,
    mask: Option<&Array>,
    kv_cache: Option<&mut KVCache>,
    mamba_cache: Option<&mut MambaCache>,
    capture: &mut SpecCapture,
) -> Result<Array, Exception> {
    let hidden = m.model.forward_with_cache_and_capture(
        input_ids,
        mask,
        kv_cache,
        mamba_cache,
        Some(capture),
    )?;
    let hc_width = m.config.hc_count * m.config.hidden_size;
    for h in capture.hidden_states.values_mut() {
        if h.ndim() == 3 && h.dim(2) == hc_width {
            *h = m.model.hyper_connection_mixer.mix(h).0;
        }
    }
    Ok(hidden)
}

impl DFlashTarget for DynamicModel {
    fn requires_tokenwise_verification(&self) -> bool {
        matches!(self, Self::Qwen4Exp(_))
    }

    fn embed_tokens(&mut self, input_ids: &Array) -> Result<Array, Exception> {
        match self {
            Self::Qwen3(m) => Module::forward(&mut m.model.embed_tokens, input_ids),
            Self::Qwen3Next(m) => Module::forward(&mut m.model.embed_tokens, input_ids),
            Self::Llama(m) => Module::forward(&mut m.model.embed_tokens, input_ids),
            Self::Qwen2(m) => Module::forward(&mut m.model.embed_tokens, input_ids),
            Self::Gemma(m) => Module::forward(&mut m.model.embed_tokens, input_ids),
            Self::Mistral(m) => Module::forward(&mut m.model.embed_tokens, input_ids),
            Self::Phi(m) => Module::forward(&mut m.model.embed_tokens, input_ids),
            Self::Phi4(m) => Module::forward(&mut m.model.embed_tokens, input_ids),
            Self::DeepSeek(m) => Module::forward(&mut m.model.embed_tokens, input_ids),
            Self::Qwen3MoE(m) => Module::forward(&mut m.model.embed_tokens, input_ids),
            Self::Mixtral(m) => Module::forward(&mut m.model.embed_tokens, input_ids),
            Self::Olmoe(m) => Module::forward(&mut m.model.embed_tokens, input_ids),
            Self::Glm4Moe(m) => Module::forward(&mut m.model.embed_tokens, input_ids),
            Self::Gemma4(m) => Ok(m.model.embed_tokens.forward(input_ids)),
            Self::GptOss(m) => {
                // GptOss's `Embedding` forward is `&self` only; use the
                // explicit forward rather than `Module::forward` to avoid
                // borrow issues.
                Ok(m.model.embed_tokens.forward(input_ids))
            }
            Self::Llama4(_) => Err(dflash_architecture_unsupported("Llama4")),
            Self::Cohere(_) => Err(dflash_architecture_unsupported("Cohere")),
            Self::Granite(_) => Err(dflash_architecture_unsupported("Granite")),
            Self::NemotronH(_) => Err(dflash_architecture_unsupported("NemotronH")),
            Self::Qwen4Exp(m) => Ok(m.model.embed_tokens.forward(input_ids)),
            Self::MuseGlimmer(m) => m.model.embed(input_ids),
            Self::Nanbeige(m) => Module::forward(&mut m.model.embed_tokens, input_ids),
            Self::Lfm3(m) => Module::forward(&mut m.model.embed_tokens, input_ids),
            Self::MiniCpm5MoE(m) => Module::forward(&mut m.model.embed_tokens, input_ids),
            Self::Lfm2(m) | Self::Lfm2Moe(m) => {
                Module::forward(&mut m.model.embed_tokens, input_ids)
            }
            Self::Flint(m) => Module::forward(&mut m.model.embed_tokens, input_ids),
            Self::MiniMaxM3(m) => Module::forward(&mut m.model.embed_tokens, input_ids),
            Self::Step5(m) => Module::forward(&mut m.model.embed_tokens, input_ids),
            // Mllama's decoder interleaves cross-attention layers whose KV
            // comes from images, so a text-only draft model cannot mirror it.
            Self::Mllama(_) => Err(dflash_architecture_unsupported("Mllama")),
            Self::Inkling2(_) => Err(dflash_architecture_unsupported("Inkling2")),
            Self::DeepSeekV4(_) => Err(dflash_architecture_unsupported("DeepSeekV4")),
            Self::KimiLinear(_) => Err(dflash_architecture_unsupported("KimiLinear")),
            Self::Mistral4(_) => Err(dflash_architecture_unsupported("Mistral4")),
            Self::Bert(_) | Self::DiffusionGemma(_) => Err(Exception::custom(
                "DFlashTarget: BERT / DiffusionGemma are not causal LMs and cannot serve as DFlash targets",
            )),
        }
    }

    fn prefill_with_capture(
        &mut self,
        input_ids: &Array,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
        capture: &mut SpecCapture,
    ) -> Result<Array, Exception> {
        if let Self::Qwen4Exp(model) = self {
            let hidden =
                qwen4_capture_hidden(model, input_ids, None, kv_cache, mamba_cache, capture)?;
            let t = hidden.dim(1);
            return Ok(model.lm_head_forward(&ops::slice_axis(&hidden, 1, t - 1, t)));
        }
        let logits = self.forward_with_capture(input_ids, None, kv_cache, mamba_cache, capture)?;
        let t = logits.dim(1);
        Ok(ops::slice_axis(&logits, 1, t - 1, t))
    }

    fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
        capture: &mut SpecCapture,
    ) -> Result<Array, Exception> {
        match self {
            Self::Qwen3(m) => <Qwen3ForCausalLM as DFlashTarget>::forward_with_capture(
                m,
                input_ids,
                mask,
                kv_cache,
                mamba_cache,
                capture,
            ),
            Self::Qwen3Next(m) => <Qwen3NextForCausalLM as DFlashTarget>::forward_with_capture(
                m,
                input_ids,
                mask,
                kv_cache,
                mamba_cache,
                capture,
            ),
            Self::Llama(m) => {
                // Pure attention — mamba_cache is unused.
                let _ = mamba_cache;
                m.forward_with_capture(input_ids, mask, kv_cache, capture)
            }
            Self::Qwen2(m) => {
                let _ = mamba_cache;
                m.forward_with_capture(input_ids, mask, kv_cache, capture)
            }
            Self::Gemma(m) => {
                let _ = mamba_cache;
                m.forward_with_capture(input_ids, mask, kv_cache, capture)
            }
            Self::Mistral(m) => {
                let _ = mamba_cache;
                m.forward_with_capture(input_ids, mask, kv_cache, capture)
            }
            Self::Phi(m) => {
                let _ = mamba_cache;
                m.forward_with_capture(input_ids, mask, kv_cache, capture)
            }
            Self::Phi4(m) => {
                let _ = mamba_cache;
                m.forward_with_capture(input_ids, mask, kv_cache, capture)
            }
            Self::DeepSeek(m) => {
                let _ = mamba_cache;
                m.forward_with_capture(input_ids, mask, kv_cache, capture)
            }
            Self::Qwen3MoE(m) => {
                let _ = mamba_cache;
                m.forward_with_capture(input_ids, mask, kv_cache, capture)
            }
            Self::Gemma4(m) => {
                let _ = mamba_cache;
                m.forward_with_capture(input_ids, mask, kv_cache, capture)
            }
            Self::GptOss(m) => {
                let _ = mamba_cache;
                m.forward_with_capture(input_ids, mask, kv_cache, capture)
            }
            Self::Llama4(_) => Err(dflash_architecture_unsupported("Llama4")),
            Self::Cohere(_) => Err(dflash_architecture_unsupported("Cohere")),
            Self::Granite(_) => Err(dflash_architecture_unsupported("Granite")),
            Self::NemotronH(_) => Err(dflash_architecture_unsupported("NemotronH")),
            Self::Qwen4Exp(m) => {
                let hidden =
                    qwen4_capture_hidden(m, input_ids, mask, kv_cache, mamba_cache, capture)?;
                Ok(m.lm_head_forward(&hidden))
            }
            Self::MuseGlimmer(m) => {
                let _ = mamba_cache;
                m.forward_with_capture(input_ids, mask, kv_cache, capture)
            }
            Self::Nanbeige(m) => {
                let _ = mamba_cache;
                m.forward_with_capture(input_ids, mask, kv_cache, capture)
            }
            Self::Lfm3(m) => {
                m.forward_with_capture(input_ids, mask, kv_cache, mamba_cache, capture)
            }
            Self::MiniCpm5MoE(m) => {
                let _ = mamba_cache;
                m.forward_with_capture(input_ids, mask, kv_cache, capture)
            }
            Self::Lfm2(m) | Self::Lfm2Moe(m) => {
                m.forward_with_capture(input_ids, mask, kv_cache, mamba_cache, capture)
            }
            Self::Flint(m) => {
                let _ = mamba_cache;
                m.forward_with_capture(input_ids, mask, kv_cache, capture)
            }
            Self::MiniMaxM3(m) => {
                m.forward_with_capture(input_ids, mask, kv_cache, mamba_cache, capture)
            }
            Self::Step5(m) => {
                let _ = mamba_cache;
                m.forward_with_capture(input_ids, mask, kv_cache, capture)
            }
            Self::Mixtral(m) => {
                let _ = mamba_cache;
                m.forward_with_capture(input_ids, mask, kv_cache, capture)
            }
            Self::Olmoe(m) => {
                let _ = mamba_cache;
                m.forward_with_capture(input_ids, mask, kv_cache, capture)
            }
            Self::Glm4Moe(m) => {
                let _ = mamba_cache;
                m.forward_with_capture(input_ids, mask, kv_cache, capture)
            }
            Self::Mllama(_) => Err(dflash_architecture_unsupported("Mllama")),
            Self::Inkling2(_) => Err(dflash_architecture_unsupported("Inkling2")),
            Self::DeepSeekV4(_) => Err(dflash_architecture_unsupported("DeepSeekV4")),
            Self::KimiLinear(_) => Err(dflash_architecture_unsupported("KimiLinear")),
            Self::Mistral4(_) => Err(dflash_architecture_unsupported("Mistral4")),
            Self::Bert(_) | Self::DiffusionGemma(_) => Err(Exception::custom(
                "DFlashTarget: BERT / DiffusionGemma are not causal LMs",
            )),
        }
    }

    fn lm_head_project(&mut self, hidden: &Array) -> Result<Array, Exception> {
        match self {
            Self::Qwen3(m) => <Qwen3ForCausalLM as DFlashTarget>::lm_head_project(m, hidden),
            Self::Qwen3Next(m) => {
                <Qwen3NextForCausalLM as DFlashTarget>::lm_head_project(m, hidden)
            }
            Self::Llama(m) => match &mut m.lm_head {
                Some(lm) => Ok(Module::forward(lm, hidden)?),
                None => Ok(m.model.embed_tokens.as_linear(hidden)),
            },
            Self::Qwen2(m) => match &mut m.lm_head {
                Some(lm) => Ok(Module::forward(lm, hidden)?),
                None => Ok(m.model.embed_tokens.as_linear(hidden)),
            },
            Self::Gemma(m) => {
                let logits = m.model.embed_tokens.as_linear(hidden);
                Ok(apply_logit_softcap(
                    &logits,
                    m.config().final_logit_softcapping,
                ))
            }
            Self::Mistral(m) => match &mut m.lm_head {
                Some(lm) => Ok(Module::forward(lm, hidden)?),
                None => Ok(m.model.embed_tokens.as_linear(hidden)),
            },
            // Through `project_logits`, which handles the tied-head case.
            // Phi-4-mini ties, so a direct `lm_head` projection here draws on
            // a head the checkpoint never filled.
            Self::Phi(m) | Self::Phi4(m) => m.project_logits(hidden),
            Self::DeepSeek(m) => Ok(m.lm_head_forward(hidden)),
            Self::Qwen3MoE(m) => match &mut m.lm_head {
                Some(lm) => Ok(Module::forward(lm, hidden)?),
                None => Ok(m.model.embed_tokens.as_linear(hidden)),
            },
            Self::GptOss(m) => match &mut m.lm_head {
                Some(lm) => Ok(Module::forward(lm, hidden)?),
                None => Ok(m.model.embed_tokens.as_linear(hidden)),
            },
            Self::Gemma4(m) => {
                // Gemma 4 ties embeddings + applies final-logit softcap.
                let logits = m.model.embed_tokens.as_linear(hidden);
                Ok(apply_logit_softcap(
                    &logits,
                    m.config.final_logit_softcapping,
                ))
            }
            Self::Qwen4Exp(m) => Ok(m.lm_head_forward(hidden)),
            Self::MuseGlimmer(m) => m.project_logits(hidden),
            Self::Nanbeige(m) => m.project_logits(hidden),
            Self::Lfm3(m) => m.project_logits(hidden),
            Self::MiniCpm5MoE(m) => m.project_logits(hidden),
            Self::Lfm2(m) | Self::Lfm2Moe(m) => m.project_logits(hidden),
            Self::Flint(m) => m.project_logits(hidden),
            Self::MiniMaxM3(m) => m.project_logits(hidden),
            Self::Step5(m) => m.project_logits(hidden),
            Self::Mixtral(m) => m.project_logits(hidden),
            Self::Olmoe(m) => m.project_logits(hidden),
            Self::Glm4Moe(m) => m.project_logits(hidden),
            _ => Err(dflash_architecture_unsupported("lm_head_project")),
        }
    }

    fn target_hidden_size(&self) -> i32 {
        DynamicModel::hidden_size(self)
    }

    fn target_num_layers(&self) -> usize {
        // Delegate to create_cache which carries num_layers on the returned
        // config. A tiny allocation, but only called once at generate start.
        self.create_cache(1).config().num_layers
    }

    fn target_num_kv_heads(&self) -> i32 {
        self.create_cache(1).config().num_kv_heads as i32
    }

    fn target_head_dim(&self) -> i32 {
        self.create_cache(1).config().head_dim as i32
    }

    fn target_needs_mamba_cache(&self) -> bool {
        self.create_mamba_cache().is_some()
    }

    fn make_kv_cache(&self, max_seq_len: usize) -> KVCache {
        DynamicModel::create_cache(self, max_seq_len)
    }

    fn make_kv_cache_with_mode(
        &self,
        max_seq_len: usize,
        mode: pmetal_cache::kv_cache::CacheMode,
    ) -> KVCache {
        DynamicModel::create_decode_cache_with_mode(self, max_seq_len, mode)
    }

    fn make_mamba_cache(&self) -> Option<MambaCache> {
        DynamicModel::create_mamba_cache(self)
    }

    fn supports_tree_verify(&self) -> bool {
        match self {
            // The local band is indexed by contiguous KV rows. Tree
            // siblings occupy different rows at the same logical depth.
            Self::MuseGlimmer(_) => false,
            Self::Qwen3(m) => !m.config.use_sliding_window,
            Self::Qwen2(m) => !m.config().use_sliding_window,
            Self::Qwen3MoE(_) => true,
            Self::Mistral(m) => m.config().sliding_window.is_none(),
            Self::Step5(m) => m.config().sliding_window.is_none(),
            Self::Llama(_)
            | Self::DeepSeek(_)
            | Self::Phi(_)
            | Self::Phi4(_)
            | Self::Nanbeige(_)
            | Self::MiniCpm5MoE(_)
            | Self::Flint(_)
            | Self::Mixtral(_)
            | Self::Olmoe(_)
            | Self::Glm4Moe(_) => true,
            _ => false,
        }
    }

    fn tree_mask_dtype(&self) -> i32 {
        self.compute_dtype().as_i32()
    }

    fn forward_tree_verify(
        &mut self,
        input_ids: &Array,
        position_ids: &Array,
        attention_mask: &Array,
        _parents: &[i32],
        kv_cache: Option<&mut KVCache>,
        capture: &mut SpecCapture,
    ) -> Result<Array, Exception> {
        if !self.supports_tree_verify() {
            return Err(Exception::custom(format!(
                "DFlashTarget: tree verify is not supported for target architecture {:?}",
                self.architecture()
            )));
        }
        let pos_1d = position_ids.reshape(&[-1]);
        let hidden = match self {
            Self::Qwen3(m) => m.model.forward_with_capture(
                input_ids,
                Some(attention_mask),
                kv_cache,
                Some(&pos_1d),
                Some(capture),
            )?,
            Self::Llama(m) => m.model.forward_with_capture(
                input_ids,
                Some(attention_mask),
                kv_cache,
                Some(&pos_1d),
                Some(capture),
            )?,
            Self::Qwen2(m) => m.model.forward_with_capture(
                input_ids,
                Some(attention_mask),
                kv_cache,
                Some(&pos_1d),
                Some(capture),
            )?,
            Self::Mistral(m) => m.model.forward_with_capture(
                input_ids,
                Some(attention_mask),
                kv_cache,
                Some(&pos_1d),
                Some(capture),
            )?,
            Self::Qwen3MoE(m) => m.model.forward_with_capture(
                input_ids,
                Some(attention_mask),
                kv_cache,
                Some(&pos_1d),
                Some(capture),
            )?,
            Self::DeepSeek(m) => m.model.forward_with_capture(
                input_ids,
                Some(attention_mask),
                kv_cache,
                Some(&pos_1d),
                Some(capture),
            )?,
            Self::Phi(m) | Self::Phi4(m) => m.model.forward_with_capture(
                input_ids,
                Some(attention_mask),
                kv_cache,
                Some(&pos_1d),
                Some(capture),
            )?,
            Self::Nanbeige(m) => m.model.forward_with_capture(
                input_ids,
                Some(attention_mask),
                kv_cache,
                Some(&pos_1d),
                Some(capture),
            )?,
            Self::MiniCpm5MoE(m) => m.model.forward_with_capture(
                input_ids,
                Some(attention_mask),
                kv_cache,
                Some(&pos_1d),
                Some(capture),
            )?,
            Self::Flint(m) => m.model.forward_with_capture(
                input_ids,
                Some(attention_mask),
                kv_cache,
                Some(&pos_1d),
                Some(capture),
            )?,
            Self::Step5(m) => m.model.forward_with_capture(
                input_ids,
                Some(attention_mask),
                kv_cache,
                Some(&pos_1d),
                Some(capture),
            )?,
            Self::Mixtral(m) => m.model.forward_with_capture(
                input_ids,
                Some(attention_mask),
                kv_cache,
                Some(&pos_1d),
                Some(capture),
            )?,
            Self::Olmoe(m) => m.model.forward_with_capture(
                input_ids,
                Some(attention_mask),
                kv_cache,
                Some(&pos_1d),
                Some(capture),
            )?,
            Self::Glm4Moe(m) => m.model.forward_with_capture(
                input_ids,
                Some(attention_mask),
                kv_cache,
                Some(&pos_1d),
                Some(capture),
            )?,
            _ => unreachable!("guarded by supports_tree_verify"),
        };
        self.lm_head_project(&hidden)
    }

    fn rollback_hybrid_rejected(
        &mut self,
        kv_cache: &mut KVCache,
        mut mamba_cache: Option<&mut MambaCache>,
        mamba_snapshots: Option<&[pmetal_cache::kv_cache::MambaSnapshot]>,
        capture: &mut SpecCapture,
        block: &[u32],
        accepted_inputs: usize,
    ) -> Result<(), Exception> {
        let rejected = block.len().saturating_sub(accepted_inputs);
        if rejected == 0 {
            return Ok(());
        }
        if let (Some(mamba), Some(snaps)) = (mamba_cache.as_deref_mut(), mamba_snapshots) {
            // Hybrid architectures without `GdnVerifyInputs` capture (Qwen4Exp,
            // Lfm2, Lfm2Moe, Lfm3, MiniMaxM3, or any stateful hybrid target
            // whose capture produced no GDN inputs) must restore the pre-verify
            // snapshot, roll back the entire verify block in KVCache, and replay
            // the accepted prefix so recurrent/conv state stays synced with KV.
            let needs_snapshot_replay = matches!(
                self,
                Self::Qwen4Exp(_)
                    | Self::Lfm2(_)
                    | Self::Lfm2Moe(_)
                    | Self::Lfm3(_)
                    | Self::MiniMaxM3(_)
            ) || (accepted_inputs > 0
                && capture.gdn_inputs.is_empty()
                && snaps.iter().enumerate().any(|(i, s)| {
                    s.conv_state.is_some()
                        || s.ssm_state.is_some()
                        || mamba
                            .get(i)
                            .is_some_and(|e| e.conv_state.is_some() || e.ssm_state.is_some())
                }));
            if needs_snapshot_replay {
                for (layer_idx, entry_snap) in snaps.iter().enumerate() {
                    if let Some(entry) = mamba.get_mut(layer_idx) {
                        entry.restore(entry_snap);
                    }
                }
                let removed = kv_cache.rollback(block.len());
                if removed != block.len() {
                    return Err(Exception::custom(format!(
                        "DFlash {:?} rollback expected {} tokens, got {removed}",
                        self.architecture(),
                        block.len()
                    )));
                }
                if accepted_inputs > 0 {
                    let _ = self.forward_with_hybrid_cache_last(
                        &array_from_row(&block[..accepted_inputs]),
                        None,
                        Some(kv_cache),
                        Some(mamba),
                    )?;
                }
                return Ok(());
            }
        }
        self.rollback_rejected(kv_cache, rejected)?;
        if let (Some(mamba), Some(snaps)) = (mamba_cache, mamba_snapshots) {
            let num_layers = mamba.num_layers();
            let mut per_layer: Vec<Option<pmetal_cache::kv_cache::GdnVerifyInputs>> =
                Vec::with_capacity(num_layers);
            for layer_idx in 0..num_layers {
                per_layer.push(capture.gdn_inputs.remove(&layer_idx));
            }
            mamba.rewind_from_snapshots(snaps, &per_layer, accepted_inputs)?;
        }
        Ok(())
    }
}

impl DFlashTarget for Qwen3NextForCausalLM {
    fn embed_tokens(&mut self, input_ids: &Array) -> Result<Array, Exception> {
        Module::forward(&mut self.model.embed_tokens, input_ids)
    }

    fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
        capture: &mut SpecCapture,
    ) -> Result<Array, Exception> {
        let h = self.model.forward_with_cache_and_capture(
            input_ids,
            mask,
            kv_cache,
            None,
            mamba_cache,
            Some(capture),
        )?;
        // lm_head projection.
        if let Some(ref mut lm_head) = self.lm_head {
            Ok(lm_head.forward(&h)?)
        } else {
            Ok(self.model.embed_tokens.as_linear(&h))
        }
    }

    fn lm_head_project(&mut self, hidden: &Array) -> Result<Array, Exception> {
        if let Some(ref mut lm_head) = self.lm_head {
            Ok(lm_head.forward(hidden)?)
        } else {
            Ok(self.model.embed_tokens.as_linear(hidden))
        }
    }

    fn target_hidden_size(&self) -> i32 {
        self.config.hidden_size
    }

    fn target_num_layers(&self) -> usize {
        self.config.num_hidden_layers as usize
    }

    fn target_num_kv_heads(&self) -> i32 {
        self.config.num_kv_heads()
    }

    fn target_head_dim(&self) -> i32 {
        self.config.head_dim()
    }

    fn target_needs_mamba_cache(&self) -> bool {
        true
    }

    fn make_mamba_cache(&self) -> Option<MambaCache> {
        Some(MambaCache::new(self.config.num_hidden_layers as usize))
    }

    fn make_kv_cache_with_mode(
        &self,
        max_seq_len: usize,
        mode: pmetal_cache::kv_cache::CacheMode,
    ) -> KVCache {
        let mut cfg = KVCacheConfig::new(
            self.target_num_layers(),
            max_seq_len,
            self.target_num_kv_heads() as usize,
            self.target_head_dim() as usize,
        )
        .with_mode(mode);
        let dt = self.model.embed_tokens.weight.as_ref().dtype();
        if matches!(dt, Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16) {
            cfg = cfg.with_dtype(dt);
        }
        KVCache::new(cfg)
    }
}

// ----------------------------------------------------------------------------
// Tests
// ----------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::architectures::dflash_draft::{DFlashDraftConfig, DFlashDraftModel, DFlashExtras};
    use crate::architectures::qwen3::Qwen3Config;
    use serial_test::serial;

    /// A small vocabulary so that a random draft is right often enough for
    /// a run to accept some of its guesses as well as reject others.
    const VOCAB: i32 = 9;

    fn tiny_target() -> Qwen3ForCausalLM {
        let config = Qwen3Config {
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 4,
            num_attention_heads: 2,
            num_key_value_heads: Some(1),
            head_dim: 16,
            vocab_size: VOCAB,
            ..Default::default()
        };
        Qwen3ForCausalLM::new(config).unwrap()
    }

    fn tiny_draft(block_size: i32) -> DFlashDraftModel {
        let config = DFlashDraftConfig {
            model_type: "dflash_qwen3".to_string(),
            hidden_size: 32,
            num_hidden_layers: 2,
            intermediate_size: 64,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            rms_norm_eps: 1e-6,
            vocab_size: VOCAB,
            max_position_embeddings: 64,
            rope_theta: Some(10_000.0),
            head_dim: 16,
            tie_word_embeddings: true,
            block_size,
            dflash_config: DFlashExtras {
                // Tap the last two layers of the tiny 4-layer target.
                target_layer_ids: vec![2, 3],
                mask_token_id: 5,
                ..Default::default()
            },
            ..Default::default()
        };
        DFlashDraftModel::new(config).unwrap()
    }

    fn config(generation: GenerationConfig) -> DFlashConfig {
        DFlashConfig::new(generation)
    }

    #[test]
    #[serial]
    fn test_dflash_decoder_generates_expected_number_of_tokens() {
        // Random weights are fine — we're validating the *plumbing*:
        //   1. prefill captures hidden states at the tapped layers
        //   2. draft produces a block of tokens (via the target lm_head)
        //   3. verify returns logits, argmax acceptance advances the sequence
        //   4. rollback on partial accept does not break subsequent forwards
        //   5. the loop terminates at `max_new_tokens`
        let mut decoder = DFlashDecoder::new(tiny_target(), tiny_draft(4));
        let output = decoder
            .generate(&[1, 2, 3, 4, 5], &config(GenerationConfig::greedy(12)))
            .unwrap();

        assert_eq!(
            output.tokens.len(),
            5 + 12,
            "should produce max_new_tokens after prompt"
        );
        assert_eq!(output.metrics.num_generated, 12);
        assert!(
            output.metrics.acceptance_lengths.iter().all(|&a| a >= 1),
            "every speculative step must accept at least the bonus token"
        );
        assert_eq!(
            output.metrics.total_drafted,
            3 * output.metrics.acceptance_lengths.len(),
            "each four-token block contains a seed and three proposals"
        );
        assert!(output.metrics.total_accepted < output.metrics.num_generated);
    }

    #[test]
    #[serial]
    fn replay_checks_each_draw_and_ranks_cached_logits() {
        let mut decoder = DFlashDecoder::new(tiny_target(), tiny_draft(4));
        let prompt = [1u32, 2, 3];
        let cfg = config(GenerationConfig::greedy(5));
        let plain = decoder.generate_plain(&prompt, &cfg).unwrap();
        let mut generated = plain.tokens[prompt.len()..].to_vec();
        for count in [1, 4] {
            let ranks = decoder
                .replay_plain_top_two(&prompt, &cfg, &generated[..count])
                .unwrap();
            assert_eq!(ranks[0].0, generated[count - 1]);
        }
        generated[1] ^= 1;
        assert!(
            decoder
                .replay_plain_top_two(&prompt, &cfg, &generated)
                .is_err()
        );
    }

    #[test]
    #[serial]
    fn a_stop_token_ends_the_decode_and_is_left_out() {
        let mut decoder = DFlashDecoder::new(tiny_target(), tiny_draft(4));
        let prompt = [1u32, 2, 3];
        let plain = decoder
            .generate_plain(&prompt, &config(GenerationConfig::greedy(10)))
            .unwrap();
        let made = &plain.tokens[prompt.len()..];
        let stop = made[4];
        let at = made.iter().position(|&t| t == stop).unwrap();

        let stopping = config(GenerationConfig::greedy(32).with_stop_tokens(vec![stop]));
        let speculative = decoder.generate(&prompt, &stopping).unwrap();
        assert!(speculative.metrics.total_accepted <= at.saturating_sub(1));
        let plain_stopped = decoder.generate_plain(&prompt, &stopping).unwrap();
        for out in [&speculative, &plain_stopped] {
            assert_eq!(out.tokens, plain.tokens[..prompt.len() + at]);
            assert_eq!(out.metrics.num_generated, at);
        }
    }

    /// Speculation changes the speed and not the tokens: greedy DFlash is
    /// greedy decoding, the draft being right or wrong, and so is a seeded
    /// DFlash run that draws through the filters, the penalties and a bias,
    /// the target drawing at each position as plain decoding draws it. The
    /// draft here is random, so most blocks are rejected after a token or
    /// two and every round rolls the target's cache back.
    #[test]
    #[serial]
    fn dflash_decodes_the_tokens_plain_decoding_does() {
        let prompt = [1u32, 2, 3, 4, 5];
        let configs = [
            GenerationConfig::greedy(40),
            GenerationConfig::greedy(40)
                .with_repetition_penalty(1.3)
                .with_presence_penalty(0.4)
                .with_logit_bias(3, 2.0),
            GenerationConfig::sampling(40, 1.0)
                .with_top_k(0)
                .with_top_p(1.0)
                .with_min_p(0.0)
                .with_repetition_penalty(1.0)
                .with_seed(13),
            GenerationConfig::sampling(40, 0.8)
                .with_top_k(5)
                .with_top_p(0.9)
                .with_frequency_penalty(0.3)
                .with_seed(5),
        ];
        let mut accepted_somewhere = false;
        for block_size in [2, 3, 5] {
            let mut decoder = DFlashDecoder::new(tiny_target(), tiny_draft(block_size));
            for (i, generation) in configs.iter().enumerate() {
                let config = config(generation.clone());
                let plain = decoder.generate_plain(&prompt, &config).unwrap();
                let speculative = decoder.generate(&prompt, &config).unwrap();
                pmetal_runtime::check_unobserved_error().expect("no runtime op failed");
                assert_eq!(
                    speculative.tokens, plain.tokens,
                    "block {block_size}, config {i}"
                );
                assert_eq!(speculative.metrics.num_generated, 40);
                accepted_somewhere |= speculative.metrics.total_accepted > 0;
            }
        }
        assert!(
            accepted_somewhere,
            "no draft was ever accepted: the acceptance path went untested"
        );
    }

    /// A seed fixes the draw of every position, so a seeded run repeats and
    /// another seed gives other tokens.
    #[test]
    #[serial]
    fn a_seeded_dflash_run_repeats() {
        let mut decoder = DFlashDecoder::new(tiny_target(), tiny_draft(4));
        let seeded = |seed| {
            config(
                GenerationConfig::sampling(24, 1.2)
                    .with_top_k(0)
                    .with_top_p(1.0)
                    .with_min_p(0.0)
                    .with_repetition_penalty(1.0)
                    .with_seed(seed),
            )
        };
        let first = decoder.generate(&[1, 2, 3], &seeded(7)).unwrap();
        assert_eq!(
            decoder.generate(&[1, 2, 3], &seeded(7)).unwrap().tokens,
            first.tokens
        );
        assert_ne!(
            decoder.generate(&[1, 2, 3], &seeded(8)).unwrap().tokens,
            first.tokens
        );
    }

    #[test]
    #[serial]
    fn degenerate_requests() {
        let mut decoder = DFlashDecoder::new(tiny_target(), tiny_draft(4));
        assert!(decoder.generate(&[], &DFlashConfig::default()).is_err());
        let none = decoder
            .generate(&[1, 2], &config(GenerationConfig::greedy(0)))
            .unwrap();
        assert_eq!(none.tokens, vec![1, 2]);
        // A block of one is plain decoding.
        let one = DFlashConfig {
            speculative_tokens: Some(1),
            ..config(GenerationConfig::greedy(6))
        };
        let out = decoder.generate(&[1, 2], &one).unwrap();
        assert_eq!(out.metrics.num_generated, 6);
    }

    /// `generate_with` hands each token to the callback as it is decided, in
    /// order and once, and a `false` from it ends the generation; a stop token
    /// is reported as the reason, not shown.
    #[test]
    #[serial]
    fn tokens_stream_to_the_callback_as_they_are_decided() {
        let prompt = [1u32, 2, 3];
        let mut decoder = DFlashDecoder::new(tiny_target(), tiny_draft(4));
        let config = config(GenerationConfig::greedy(20));
        let whole = decoder.generate(&prompt, &config).unwrap();

        let mut seen = Vec::new();
        let streamed = decoder
            .generate_with(
                &prompt,
                &config,
                config.generation.sampler(&prompt),
                &mut |t| {
                    seen.push(t);
                    true
                },
            )
            .unwrap();
        assert_eq!(seen, whole.tokens[prompt.len()..]);
        assert_eq!(streamed.tokens, whole.tokens);
        assert!(!streamed.stopped_by_token);

        // Ended by the callback after 7 tokens.
        let mut seen = Vec::new();
        let cut = decoder
            .generate_with(
                &prompt,
                &config,
                config.generation.sampler(&prompt),
                &mut |t| {
                    seen.push(t);
                    seen.len() < 7
                },
            )
            .unwrap();
        assert_eq!(seen, whole.tokens[prompt.len()..prompt.len() + 7]);
        assert!(cut.tokens.len() >= prompt.len() + 7);

        // A stop token: not delivered, and the reason says so.
        let stop = whole.tokens[prompt.len() + 4];
        let at = whole.tokens[prompt.len()..]
            .iter()
            .position(|&t| t == stop)
            .unwrap();
        let stopping = DFlashConfig::new(GenerationConfig::greedy(20).with_stop_tokens(vec![stop]));
        let mut seen = Vec::new();
        let out = decoder
            .generate_with(
                &prompt,
                &stopping,
                stopping.generation.sampler(&prompt),
                &mut |t| {
                    seen.push(t);
                    true
                },
            )
            .unwrap();
        assert_eq!(seen, whole.tokens[prompt.len()..prompt.len() + at]);
        assert!(out.stopped_by_token);
    }

    /// A cancellation ends the run after the step in flight, with the tokens
    /// decided so far, instead of running to the length limit.
    #[test]
    #[serial]
    fn cancel_ends_the_run_early() {
        let mut decoder = DFlashDecoder::new(tiny_target(), tiny_draft(4));
        let cancelled = Arc::new(AtomicBool::new(true));
        for speculative_tokens in [Some(1), None] {
            let config = DFlashConfig {
                speculative_tokens,
                cancel: Some(cancelled.clone()),
                ..config(GenerationConfig::greedy(64))
            };
            let out = decoder.generate(&[1, 2], &config).unwrap();
            // The first token comes with the prefill; the step after it is
            // the one that was in flight, so a block's worth at most.
            assert!(
                (1..=4).contains(&out.metrics.num_generated),
                "{speculative_tokens:?}: generated {} of 64 after a cancel",
                out.metrics.num_generated
            );
        }
        // Uncancelled, the same request runs to its length.
        let free = DFlashConfig {
            cancel: Some(Arc::new(AtomicBool::new(false))),
            ..config(GenerationConfig::greedy(64))
        };
        assert_eq!(
            decoder
                .generate(&[1, 2], &free)
                .unwrap()
                .metrics
                .num_generated,
            64
        );
    }

    #[test]
    #[serial]
    fn dynamic_model_qwen3_ddtree_runs_tree_verify_and_matches_greedy() {
        let qwen = tiny_target();
        let draft = tiny_draft(4);
        let prompt = [1u32, 2, 3, 4];
        let mut target = DynamicModel::Qwen3(qwen);
        assert!(target.supports_tree_verify());

        let gen_cfg = GenerationConfig::greedy(12);
        let mut decoder = DFlashDecoder::new(&mut target, draft);
        let plain = decoder
            .generate_plain(&prompt, &config(gen_cfg.clone()))
            .unwrap();
        let tree = decoder
            .generate_ddtree(&prompt, &config(gen_cfg), 8)
            .unwrap();
        assert_eq!(tree.tokens, plain.tokens);
        assert_eq!(tree.metrics.num_generated, 12);
        assert!(
            tree.metrics.total_drafted > 0,
            "tree verify must propose draft tree nodes instead of bypassing ddtree"
        );
    }

    #[test]
    #[serial]
    fn dynamic_model_lfm3_partial_rejection_matches_sequential_forward() {
        use crate::architectures::lfm3::{Lfm3Config, Lfm3ForCausalLM};

        let cfg = Lfm3Config {
            model_type: "lfm3".to_string(),
            vocab_size: 32,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 3,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(4),
            max_position_embeddings: 64,
            norm_eps: 1e-5,
            tie_word_embeddings: true,
            conv_bias: false,
            conv_l_cache: 3,
            layer_types: Some(vec![
                "conv".to_string(),
                "sliding_attention".to_string(),
                "full_attention".to_string(),
            ]),
            sliding_window: Some(8),
            use_sandwich_norm: true,
            rope_parameters: None,
            rope_theta: Some(10_000.0),
        };
        let mut target = DynamicModel::Lfm3(Lfm3ForCausalLM::new(cfg).unwrap());

        let prompt = [1u32, 3, 5];
        let block = [7u32, 9, 11, 13];
        let accepted_inputs = 2usize;
        let next_tok = [15u32];

        // Ground truth: prefill prompt, advance only accepted_inputs, then next_tok.
        let mut ref_kv = target.make_kv_cache(32);
        let mut ref_mamba = target.make_mamba_cache().unwrap();
        let _ = target
            .forward_with_hybrid_cache_last(
                &array_from_row(&prompt),
                None,
                Some(&mut ref_kv),
                Some(&mut ref_mamba),
            )
            .unwrap();
        let _ = target
            .forward_with_hybrid_cache_last(
                &array_from_row(&block[..accepted_inputs]),
                None,
                Some(&mut ref_kv),
                Some(&mut ref_mamba),
            )
            .unwrap();
        let mut expected = target
            .forward_with_hybrid_cache_last(
                &array_from_row(&next_tok),
                None,
                Some(&mut ref_kv),
                Some(&mut ref_mamba),
            )
            .unwrap();
        expected.eval();

        // Speculative path: prefill prompt, verify full block, rollback partial reject, then next_tok.
        let mut kv = target.make_kv_cache(32);
        let mut mamba = target.make_mamba_cache().unwrap();
        let _ = target
            .forward_with_hybrid_cache_last(
                &array_from_row(&prompt),
                None,
                Some(&mut kv),
                Some(&mut mamba),
            )
            .unwrap();
        let snaps = mamba.snapshot();
        let mut capture = SpecCapture::with_layers(vec![]);
        let _ = target
            .forward_with_capture(
                &array_from_row(&block),
                None,
                Some(&mut kv),
                Some(&mut mamba),
                &mut capture,
            )
            .unwrap();
        target
            .rollback_hybrid_rejected(
                &mut kv,
                Some(&mut mamba),
                Some(&snaps),
                &mut capture,
                &block,
                accepted_inputs,
            )
            .unwrap();
        assert_eq!(kv.seq_len(), prompt.len() + accepted_inputs);
        let mut got = target
            .forward_with_hybrid_cache_last(
                &array_from_row(&next_tok),
                None,
                Some(&mut kv),
                Some(&mut mamba),
            )
            .unwrap();
        got.eval();

        let exp_vals = expected.to_f32_vec(32).unwrap();
        let got_vals = got.to_f32_vec(32).unwrap();
        let max_diff = exp_vals
            .iter()
            .zip(&got_vals)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "Lfm3 partial rejection desynced recurrent/KV state: max_diff={max_diff}"
        );
    }

    #[test]
    #[serial]
    fn greedy_ddtree_is_noise_free_across_seeds_and_with_markov_fusion() {
        let qwen = tiny_target();
        let draft = tiny_draft(4);
        let prompt = [1u32, 2, 3, 4];
        let mut target = DynamicModel::Qwen3(qwen);

        let mut gen_a = GenerationConfig::greedy(10);
        gen_a.seed = Some(11);
        let mut gen_b = GenerationConfig::greedy(10);
        gen_b.seed = Some(99999);
        assert_eq!(draft_tree_noise_scale(&gen_a), 0.0);
        assert_eq!(draft_tree_noise_scale(&gen_b), 0.0);

        let mut decoder = DFlashDecoder::new(&mut target, draft).with_stochastic_tree_verify(true);
        let plain = decoder
            .generate_plain(&prompt, &config(gen_a.clone()))
            .unwrap();
        let tree_a = decoder
            .generate_ddtree(&prompt, &config(gen_a).with_markov_fusion(true), 8)
            .unwrap();
        let tree_b = decoder
            .generate_ddtree(&prompt, &config(gen_b).with_markov_fusion(true), 8)
            .unwrap();

        // Zero Gumbel noise on greedy targets -> bit-identical tokens regardless of seed!
        assert_eq!(tree_a.tokens, plain.tokens);
        assert_eq!(tree_b.tokens, plain.tokens);
        assert!(tree_a.metrics.total_drafted > 0);
    }
}
