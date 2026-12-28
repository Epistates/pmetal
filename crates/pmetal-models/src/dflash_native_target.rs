//! Native-runtime [`DFlashTarget`] for Qwen3 / Qwen3.5.
//!
//! Routes the DFlash verify-step target forward through the fused
//! `pmetal_native_models::qwen3_native::forward_step_with_capture` path instead
//! of the dynamic `pmetal-models` forward. Two wins fall out:
//!
//! 1. **Speed** — the native path runs the parallel-replay verify
//!    forward on the fused kernels with minimal per-op dispatch, which
//!    cuts the target-forward cost per verify step.
//! 2. **Numerical parity with the reference** — the native runtime uses
//!    the same fused attention + MLP kernels as the reference Qwen3
//!    forward, which is what the DFlash draft was trained against. Without this, the
//!    draft's cross-attention sees subtly different target hidden
//!    states and acceptance rate drops.
//!
//! Only Qwen3 / Qwen3.5 are wired today. Other architectures continue
//! to use the dynamic `DynamicModel` path. The dispatch lives in
//! `pmetal/src/commands/dflash.rs`.

use std::path::Path;

use pmetal_cache::kv_cache::{KVCache, MambaCache};
use pmetal_cache::speculative::SpecCapture;
use pmetal_native_models::qwen3_native::{
    self, GdnReplay, GdnTreeReplay, NativeCache, NativeWeights,
};
use pmetal_runtime::compat::{Array, Exception};

use crate::dflash_decoder::DFlashTarget;

/// DFlash target backed by the fused native-runtime Qwen3 forward.
///
/// On Qwen3.5 (GDN + gated attention) a verify records each GDN layer's
/// recurrence inputs, and a partial accept replays them over the accepted
/// prefix ([`qwen3_native::rewind_verify`]): a GDN state can't be trimmed
/// like a KV cache.
pub struct NativeQwen3Target {
    weights: NativeWeights,
    cache: NativeCache,
    /// The last verify's GDN recurrence inputs, one per GDN layer.
    gdn_replays: Vec<GdnReplay>,
    /// The last tree-verify's GDN recurrence inputs, one per GDN layer.
    gdn_tree_replays: Vec<GdnTreeReplay>,
    /// Tokens in the last verify.
    verified: i32,
    hidden_size: i32,
    num_layers: usize,
    num_kv_heads: i32,
    head_dim: i32,
}

impl NativeQwen3Target {
    /// Load weights from `model_dir` into the fused native runtime.
    /// Returns a target that owns its own `NativeCache`.
    ///
    /// Fails cleanly if the model is not a supported Qwen3 / Qwen3.5
    /// checkpoint. Callers should fall back to the dynamic path on
    /// error.
    pub fn load(model_dir: &Path) -> Result<Self, String> {
        let config = qwen3_native::load_config(model_dir)
            .map_err(|e| format!("qwen3_native::load_config: {e}"))?;
        let weights = qwen3_native::load_model(model_dir, &config)
            .map_err(|e| format!("qwen3_native::load_model: {e}"))?;
        let cache = NativeCache::new_empty(&weights);
        let hidden_size = config.hidden_size;
        let num_layers = config.num_hidden_layers as usize;
        // For pure-attention Qwen3 all layers have the same num_kv_heads.
        // Qwen3.5 is hybrid (GDN + attention); we report the attention
        // layers' head config, which is what the dummy external KV cache
        // sizing wants.
        let num_kv_heads = config
            .num_key_value_heads
            .unwrap_or(config.num_attention_heads);
        let head_dim = config
            .head_dim
            .unwrap_or(config.hidden_size / config.num_attention_heads);
        Ok(Self {
            weights,
            cache,
            gdn_replays: Vec::new(),
            gdn_tree_replays: Vec::new(),
            verified: 0,
            hidden_size,
            num_layers,
            num_kv_heads,
            head_dim,
        })
    }
}

impl NativeQwen3Target {
    /// Whether the model has GDN layers, whose state a rejected tail has to
    /// be replayed out of.
    fn has_gdn(&self) -> bool {
        !self.cache.gdn_caches.is_empty()
    }

    /// Forward `input_ids`, recording the tapped layers into `capture` and,
    /// when `rewindable`, what undoing a tail of it takes. With
    /// `last_logits_only` the logits are those of the last position alone.
    fn forward_tapped(
        &mut self,
        input_ids: &Array,
        capture: &mut SpecCapture,
        rewindable: bool,
        last_logits_only: bool,
    ) -> Result<Array, Exception> {
        // Snapshot the requested layers the decoder is tapping. The
        // native forward writes them in ascending layer order; we then
        // record each into the SpecCapture at the same key.
        let tap_layers: Vec<usize> = capture.requested_hidden_layers.clone();
        let mut captured: Vec<Array> = Vec::with_capacity(tap_layers.len());
        let replays = (rewindable && self.has_gdn()).then_some(&mut self.gdn_replays);
        let logits = qwen3_native::forward_step_with_capture(
            &self.weights,
            input_ids,
            &mut self.cache,
            &tap_layers,
            &mut captured,
            replays,
            last_logits_only,
        );
        if captured.len() != tap_layers.len() {
            return Err(Exception::custom(format!(
                "NativeQwen3Target: forward_step_with_capture returned {} hidden states, \
                 expected {} (taps={:?})",
                captured.len(),
                tap_layers.len(),
                tap_layers
            )));
        }
        for (idx, h) in tap_layers.iter().zip(captured) {
            capture.record_hidden(*idx, h);
        }
        Ok(logits)
    }
}

impl DFlashTarget for NativeQwen3Target {
    fn embed_tokens(&mut self, input_ids: &Array) -> Result<Array, Exception> {
        // DFlash's `noise_embedding = target.embed_tokens(block_input)` is the
        // lookup the native forward itself takes.
        Ok(qwen3_native::embed_tokens(&self.weights, input_ids))
    }

    fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        _mask: Option<&Array>,
        _kv_cache: Option<&mut KVCache>,
        _mamba_cache: Option<&mut MambaCache>,
        capture: &mut SpecCapture,
    ) -> Result<Array, Exception> {
        self.gdn_replays.clear();
        self.gdn_tree_replays.clear();
        self.verified = 0;
        self.forward_tapped(input_ids, capture, false, false)
    }

    fn prefill_with_capture(
        &mut self,
        input_ids: &Array,
        _kv_cache: Option<&mut KVCache>,
        _mamba_cache: Option<&mut MambaCache>,
        capture: &mut SpecCapture,
    ) -> Result<Array, Exception> {
        self.gdn_replays.clear();
        self.gdn_tree_replays.clear();
        self.verified = 0;
        self.forward_tapped(input_ids, capture, false, true)
    }

    fn verify_with_capture(
        &mut self,
        input_ids: &Array,
        _kv_cache: Option<&mut KVCache>,
        _mamba_cache: Option<&mut MambaCache>,
        capture: &mut SpecCapture,
    ) -> Result<Array, Exception> {
        self.verified = input_ids.dim(1);
        self.forward_tapped(input_ids, capture, true, false)
    }

    fn lm_head_project(&mut self, hidden: &Array) -> Result<Array, Exception> {
        if !self.weights.tie_word_embeddings && self.weights.lm_head_w.is_none() {
            return Err(Exception::custom(
                "NativeQwen3Target: untied model has no lm_head_w loaded".to_string(),
            ));
        }
        Ok(qwen3_native::lm_head(&self.weights, hidden))
    }

    fn reset_state(&mut self) {
        self.cache = NativeCache::new_empty(&self.weights);
        self.gdn_replays.clear();
        self.gdn_tree_replays.clear();
        self.verified = 0;
    }

    fn target_hidden_size(&self) -> i32 {
        self.hidden_size
    }

    fn target_num_layers(&self) -> usize {
        self.num_layers
    }

    fn target_num_kv_heads(&self) -> i32 {
        self.num_kv_heads
    }

    fn target_head_dim(&self) -> i32 {
        self.head_dim
    }

    /// The external KV cache from [`DFlashTarget::make_kv_cache`] is a
    /// placeholder that the decode loop never writes to. Rewind our
    /// internal `NativeCache` instead.
    fn rollback_rejected(&mut self, _kv_cache: &mut KVCache, n: usize) -> Result<(), Exception> {
        if !self.has_gdn() {
            qwen3_native::try_rollback_cache(&mut self.cache, n as i32)
                .map_err(|e| Exception::custom(format!("NativeQwen3Target: {e}")))?;
            return Ok(());
        }
        // Only a verify recorded what replaying its GDN layers takes, and
        // only `verified - n` of its tokens stay.
        let accepted = self.verified - n as i32;
        qwen3_native::rewind_verify(&mut self.cache, &self.gdn_replays, self.verified, accepted)
            .map_err(|e| Exception::custom(format!("NativeQwen3Target: {e}")))?;
        self.gdn_replays.clear();
        Ok(())
    }

    fn tree_mask_dtype(&self) -> i32 {
        self.weights.model_dtype
    }

    /// Hybrid GDN + attention models are supported via single-pass tree-conv1d
    /// + SRAM tree-GDN kernels with post-accept path state commit.
    fn supports_tree_verify(&self) -> bool {
        true
    }

    fn forward_tree_verify(
        &mut self,
        input_ids: &Array,
        position_ids: &Array,
        attention_mask: &Array,
        parents: &[i32],
        _kv_cache: Option<&mut KVCache>,
        capture: &mut SpecCapture,
    ) -> Result<Array, Exception> {
        let tap_layers: Vec<usize> = capture.requested_hidden_layers.clone();
        let mut captured: Vec<Array> = Vec::with_capacity(tap_layers.len());
        let has_gdn = self.has_gdn();
        let logits = qwen3_native::try_forward_step_tree_verify(
            &self.weights,
            input_ids,
            &mut self.cache,
            position_ids,
            attention_mask,
            parents,
            &tap_layers,
            &mut captured,
            has_gdn.then_some(&mut self.gdn_tree_replays),
        )
        .map_err(|e| Exception::custom(format!("NativeQwen3Target: {e}")))?;
        if captured.len() != tap_layers.len() {
            return Err(Exception::custom(format!(
                "NativeQwen3Target: forward_step_tree_verify returned {} hidden states, \
                 expected {} (taps={:?})",
                captured.len(),
                tap_layers.len(),
                tap_layers
            )));
        }
        for (idx, h) in tap_layers.iter().zip(captured) {
            capture.record_hidden(*idx, h);
        }
        Ok(logits)
    }

    fn compact_tree_cache(
        &mut self,
        _kv_cache: Option<&mut KVCache>,
        past_length: usize,
        tree_length: usize,
        accepted_indices: &[usize],
    ) -> Result<(), Exception> {
        let replays = self.has_gdn().then_some(self.gdn_tree_replays.as_slice());
        qwen3_native::compact_tree_cache_with_gdn(
            &mut self.cache,
            past_length as i32,
            tree_length as i32,
            accepted_indices,
            replays,
        )
        .map_err(|e| Exception::custom(format!("NativeQwen3Target: {e}")))?;
        self.gdn_tree_replays.clear();
        Ok(())
    }
}
