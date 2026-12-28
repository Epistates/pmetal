//! Trait for trainable LoRA/QLoRA models.
//!
//! This trait provides a common interface for models that can be trained
//! with gradient descent, supporting both standard LoRA and QLoRA.

use pmetal_cache::kv_cache::KVCache;
use pmetal_runtime::compat::ModuleParameters;
use pmetal_runtime::compat::{Array, FlattenedModuleParam};

use crate::LoraError;

/// Trait for models that can be trained with LoRA/QLoRA.
///
/// This trait combines the requirements for:
/// - Forward pass (computing logits from input IDs)
/// - Parameter access (for autodiff and checkpointing)
/// - LoRA adapter management
///
/// [`AdaptedModel`](crate::AdaptedModel) and [`DynamicLoraModel`](crate::DynamicLoraModel)
/// implement this trait.
pub trait TrainableModel: ModuleParameters {
    /// Perform forward pass through the model.
    ///
    /// # Arguments
    /// * `input_ids` - Token IDs [batch, seq_len]
    /// * `mask` - Optional attention mask
    ///
    /// # Returns
    /// Logits [batch, seq_len, vocab_size]
    fn forward(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Array, LoraError>;

    /// Perform forward pass with explicit position IDs.
    ///
    /// This is used for packed sequence training where position IDs
    /// need to reset at sequence boundaries.
    ///
    /// # Arguments
    /// * `input_ids` - Token IDs [batch, seq_len]
    /// * `mask` - Optional attention mask
    /// * `position_ids` - Position indices `[seq_len]`
    ///
    /// # Returns
    /// Logits [batch, seq_len, vocab_size]
    fn forward_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        position_ids: &Array,
    ) -> Result<Array, LoraError> {
        // Default implementation: ignore position_ids and use standard forward
        // Models that support packed sequences should override this
        let _ = position_ids;
        self.forward(input_ids, mask)
    }

    /// Whether [`forward_with_positions`] actually applies the positions.
    ///
    /// The default above accepts `position_ids` and ignores them, and several
    /// architectures override it with a version that does the same. That is
    /// indistinguishable from real support at the call site, which matters
    /// because sequence packing is on by default: a model answering `false`
    /// here is one whose positions run straight through the boundary between
    /// two packed sequences instead of restarting.
    ///
    /// The block-diagonal mask still stops one sequence attending to another,
    /// and plain RoPE rotates by the *difference* between positions, so a
    /// uniform shift cancels inside a sealed-off block. What the shift does
    /// reach is everything reading the absolute position — Llama 4's attention
    /// temperature tuning, Phi-3's LongRoPE table selection — and any position
    /// running past the trained window.
    ///
    /// [`forward_with_positions`]: Self::forward_with_positions
    fn supports_packed_positions(&self) -> bool {
        false
    }

    /// Whether this model's attention layers honor thread-local packed
    /// `cu_seqlens` set via [`pmetal_runtime::nn::with_packed_cu_seqlens`].
    ///
    /// When `true`, packed multi-sequence batches can omit the dense `O(T²)`
    /// block-diagonal attention mask and wrap forward+backward execution in
    /// `with_packed_cu_seqlens`, dispatching varlen causal SDPA per segment
    /// with full autograd and gradient-checkpointing recomputation isolation.
    fn supports_varlen_packed_sdpa(&self) -> bool {
        false
    }

    /// Whether any layer carries recurrent state along the sequence that it
    /// cannot reset at a packed boundary (a gated delta net). Such a layer
    /// runs straight through the boundary between two packed sequences: the
    /// attention mask can't stop it, so the second sequence would start from
    /// the first one's state. Training loops must not pack these models. A
    /// layer that resets on its own, from the position ids
    /// ([`supports_packed_positions`](Self::supports_packed_positions)), as a
    /// Mamba-2 layer does, does not count.
    fn has_recurrent_layers(&self) -> bool {
        false
    }

    /// Where the model's output head sits among its parameters, when it is a
    /// layer of its own; see
    /// [`pmetal_models::dispatcher::DynamicModel::output_projection_path`].
    ///
    /// Found by identity, not by name, so the trainer's parameter groups
    /// train the head (and an adapter on it) at the embedding rate whatever
    /// the head is called. `None` when the model ties its head to the token
    /// embedding, or doesn't say.
    fn output_projection_path(&mut self) -> Option<String> {
        None
    }

    /// Perform forward pass for Vision-Language Models with image inputs.
    ///
    /// This is used for VLM training (e.g., Llama 3.2 Vision) where the model
    /// receives both text tokens and image pixel values.
    ///
    /// # Arguments
    /// * `input_ids` - Token IDs [batch, seq_len]
    /// * `mask` - Optional attention mask
    /// * `pixel_values` - Optional image pixel values [batch, channels, height, width]
    ///
    /// # Returns
    /// Logits [batch, seq_len, vocab_size]
    fn forward_with_images(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        pixel_values: Option<&Array>,
    ) -> Result<Array, LoraError> {
        // Default implementation: ignore pixel_values for text-only models
        let _ = pixel_values;
        self.forward(input_ids, mask)
    }

    /// Check if this model supports multimodal (image+text) inputs.
    fn is_multimodal(&self) -> bool {
        false
    }

    /// Perform forward pass with KV cache for efficient inference.
    ///
    /// KV caching stores previously computed key and value tensors,
    /// avoiding redundant computation for past tokens during generation.
    /// This provides O(n) complexity instead of O(n²) per token.
    ///
    /// # Arguments
    /// * `input_ids` - Token IDs [batch, seq_len]
    /// * `mask` - Optional attention mask
    /// * `cache` - Optional mutable reference to KV cache
    ///
    /// # Returns
    /// Logits [batch, seq_len, vocab_size]
    fn forward_with_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, LoraError> {
        // Default implementation: ignore cache and use standard forward
        // Models that support KV cache should override this
        let _ = cache;
        self.forward(input_ids, mask)
    }

    /// [`forward_with_cache`](Self::forward_with_cache) returning only the last
    /// position's logits, `[batch, 1, vocab_size]`, for a caller that samples
    /// from them alone (a prefill, a decode step).
    ///
    /// A model that can run its head on one position overrides this; the
    /// default computes every position's logits and slices.
    fn forward_with_cache_last(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, LoraError> {
        let logits = self.forward_with_cache(input_ids, mask, cache)?;
        Ok(pmetal_runtime::decode::last_token_hidden(&logits))
    }

    /// Recurrent state carried alongside the KV cache during policy rollouts.
    fn rollout_state(&self) -> Option<pmetal_cache::kv_cache::MambaCache> {
        None
    }

    /// Return last-position logits and advance both parts of the rollout state.
    fn rollout_step(
        &mut self,
        input: &Array,
        cache: &mut pmetal_cache::kv_cache::KVCache,
        _state: Option<&mut pmetal_cache::kv_cache::MambaCache>,
    ) -> Result<Array, LoraError> {
        self.forward_with_cache_last(input, None, Some(cache))
    }

    /// Create a KV cache for this model.
    ///
    /// Creates an appropriately sized cache based on the model's configuration.
    ///
    /// # Arguments
    /// * `max_seq_len` - Maximum sequence length to cache
    ///
    /// # Returns
    /// A new KVCache instance, or None if the model doesn't support caching
    fn create_cache(&self, _max_seq_len: usize) -> Option<KVCache> {
        // Default: no cache support
        None
    }

    /// Create a KV cache with a specific quantization mode.
    ///
    /// Builds a cache configured with the given [`pmetal_cache::kv_cache::CacheMode`],
    /// enabling quantized KV storage (e.g., 4-bit or 8-bit) to reduce memory during
    /// generation.  Falls back to the standard mode when the model does not support
    /// caching.
    ///
    /// # Arguments
    /// * `max_seq_len` - Maximum sequence length to cache
    /// * `mode` - Cache mode (e.g., `CacheMode::Quantized { bits: 8, group_size: 64 }`)
    ///
    /// # Returns
    /// A new KVCache instance with the requested mode, or None if the model doesn't
    /// support caching.
    fn create_cache_with_mode(
        &self,
        max_seq_len: usize,
        mode: pmetal_cache::kv_cache::CacheMode,
    ) -> Option<KVCache> {
        self.create_cache(max_seq_len).map(|c| {
            let config = c.config().clone().with_mode(mode);
            KVCache::new(config)
        })
    }

    /// Check if this model supports KV caching for efficient inference.
    fn supports_kv_cache(&self) -> bool {
        false
    }

    /// Get the number of trainable parameters.
    fn num_trainable_params(&self) -> usize;

    /// Get all LoRA parameters as a flat HashMap.
    ///
    /// This is used for checkpointing and saving adapters.
    fn lora_parameters(&self) -> FlattenedModuleParam;

    /// Set LoRA parameters from a HashMap.
    ///
    /// This is used for restoring from checkpoints.
    fn set_lora_parameters(&mut self, params: &FlattenedModuleParam);

    /// Save LoRA weights to a safetensors file, in PEFT's layout.
    fn save_lora_weights(&self, path: impl AsRef<std::path::Path>) -> Result<(), LoraError>;

    /// Load LoRA weights from a safetensors file or an adapter directory, in
    /// PEFT's layout or the one earlier releases wrote.
    fn load_lora_weights(&mut self, path: impl AsRef<std::path::Path>) -> Result<(), LoraError>;

    /// The modules carrying an adapter, as `target_modules` spells them. What an
    /// `adapter_config.json` has to list, since an empty `target_modules` in a
    /// training config means "every linear layer" and a PEFT config can't say
    /// that by omission.
    fn adapter_target_modules(&self) -> Vec<String> {
        Vec::new()
    }

    /// Enable gradient checkpointing for memory-efficient training.
    ///
    /// Gradient checkpointing trades compute for memory by periodically
    /// evaluating intermediate tensors to break the computation graph.
    /// This allows ~2x larger batch sizes with ~30% slowdown.
    ///
    /// # Arguments
    /// * `layers_per_block` - Number of layers between checkpoints.
    ///   Lower = more memory savings but slower. Recommended: 4.
    ///
    /// Default implementation does nothing. Models that support checkpointing
    /// should override this method.
    fn enable_gradient_checkpointing(&mut self, _layers_per_block: usize) {
        // Default: no-op. Models that support checkpointing override this.
    }

    /// Disable gradient checkpointing.
    fn disable_gradient_checkpointing(&mut self) {
        // Default: no-op.
    }

    /// Check if gradient checkpointing is supported by this model.
    fn supports_gradient_checkpointing(&self) -> bool {
        false
    }

    /// NEFTune forward: apply uniform embedding noise before the transformer layers.
    ///
    /// Implements the NEFTune regularisation from Jain et al. (2023):
    /// "NEFTune: Noisy Embeddings Improve Instruction Finetuning"
    ///
    /// For each training step, uniform noise U(-mag, mag) is added to the embedding
    /// output, where `mag = alpha / sqrt(seq_len * embed_dim)`.  This is applied
    /// only during forward passes that contribute to gradient computation (i.e. inside
    /// `value_and_grad`); it has no effect at inference time.
    ///
    /// # Arguments
    /// * `input_ids`   - Token IDs [batch, seq_len]
    /// * `mask`        - Optional attention mask
    /// * `noise_alpha` - NEFTune alpha hyperparameter (recommended: 5.0–15.0)
    ///
    /// The default implementation falls back to the regular `forward`, so models that
    /// do not override this method silently skip the noise injection.  Override it when
    /// the embedding lookup is directly accessible.
    fn forward_noised(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        _noise_alpha: f32,
    ) -> Result<Array, LoraError> {
        // Default: delegate to forward without noise injection.
        // Override in concrete model types that expose the embedding layer.
        self.forward(input_ids, mask)
    }

    /// Turn NEFTune embedding noise on (`Some(alpha)`) or off (`None`) for the
    /// forward passes that follow, whichever forward they are (logits, hidden
    /// states, packed positions, images), and report whether this model has an
    /// embedding to put it on. A model that does not ignores the request.
    ///
    /// Set it around the forward being differentiated and clear it after, so
    /// nothing else that shares the model (an eval pass, a generation)
    /// inherits the noise.
    fn set_neftune_alpha(&mut self, alpha: Option<f32>) -> bool {
        let _ = alpha;
        false
    }

    /// Toggle Quantization-Aware Training (QAT) fake quantization on or off
    /// across all attached layers, returning the number of layers updated.
    ///
    /// Used by delayed QAT schedules to warm up in full precision and enable
    /// STE fake quantization for the final recovery phase.
    fn set_qat_enabled(&mut self, enabled: bool) -> usize {
        let _ = enabled;
        0
    }

    /// Forward pass returning hidden states BEFORE the lm_head projection.
    ///
    /// Used by Cut Cross-Entropy (CCE) to avoid materializing the full [batch, seq,
    /// vocab_size] logits tensor. For large vocabularies (e.g., 150K Qwen tokens),
    /// this saves up to 37x peak memory during the loss computation.
    ///
    /// # Arguments
    /// * `input_ids` - Token IDs [batch, seq_len]
    /// * `mask`      - Optional attention mask
    ///
    /// # Returns
    /// `Some(Ok(hidden_states))` of shape [batch, seq_len, hidden_dim] when the model
    /// supports this path, or `None` when it does not. A model that answers
    /// [`lm_head`](Self::lm_head) must have this, and
    /// [`forward_hidden_with_positions`](Self::forward_hidden_with_positions) for
    /// packed batches: the trainer decides on cut cross-entropy from the head,
    /// and a missing forward then fails the step rather than switching losses.
    fn forward_hidden(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
    ) -> Option<Result<Array, LoraError>> {
        let _ = (input_ids, mask);
        None
    }

    /// Forward pass returning hidden states with explicit position IDs (packed sequences).
    ///
    /// Same as `forward_hidden` but supplies position IDs that reset at packed-sequence
    /// boundaries, enabling correct RoPE embeddings for packed training.
    fn forward_hidden_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        position_ids: &Array,
    ) -> Option<Result<Array, LoraError>> {
        let _ = (input_ids, mask, position_ids);
        None
    }

    /// Toggle training mode (e.g. LoRA input dropout) on or off across the
    /// model. Training loops enable this for gradient steps and disable it
    /// during evaluation and inference.
    fn set_training(&mut self, _training: bool) {}

    /// Whether this model supports temporarily bypassing its LoRA adapters
    /// via [`set_adapters_enabled`](Self::set_adapters_enabled) so reference
    /// log-probs (e.g. GRPO/DPO KL) can be evaluated on the base weights
    /// without loading a second copy of the model.
    fn supports_adapter_bypass(&self) -> bool {
        false
    }

    /// Enable (`true`) or temporarily bypass (`false`) attached LoRA adapters.
    fn set_adapters_enabled(&mut self, _enabled: bool) {}

    /// The LM head as cut cross-entropy computes the loss from it, with any
    /// adapter on the head folded in and the architecture's logit scale and
    /// softcap; see [`pmetal_models::dispatcher::DynamicModel::lm_head`].
    ///
    /// Call it inside the function being differentiated, after the trainer
    /// has put the traced adapter parameters in place: a head taken before
    /// that is a constant to autograd, and an adapter on it trains on nothing.
    ///
    /// Returns `None` if the model does not expose its LM head in that form;
    /// the trainer then says so once and computes the loss from the logits.
    fn lm_head(&self) -> Option<pmetal_models::dispatcher::LmHead> {
        None
    }
}
