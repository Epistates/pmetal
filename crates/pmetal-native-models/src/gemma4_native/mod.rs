//! Standalone Gemma 4 inference engine — zero dependency on `pmetal-models`.
//!
//! This is the Gemma 4 counterpart of [`crate::qwen3_native`]: every hot-path
//! op goes directly through [`pmetal_runtime::InlineArray`] (stack-allocated `mlx::core::array`
//! values routed through the `mlx_inline_*` C bridge), so there are no heap
//! allocations or Rust wrapper roundtrips per op.
//!
//! Gemma 4-specific features (text tower only):
//! * Per-layer-type `head_dim` (full=512, sliding=256).
//! * Per-layer-type `num_kv_heads` (`num_global_key_value_heads` for full
//!   layers, `num_key_value_heads` for sliding).
//! * `attention_k_eq_v`: full layers have NO `v_proj` — values come from the
//!   raw `k_proj` output BEFORE `k_norm` is applied.
//! * `v_norm`: RMSNorm **without** a learnable scale on the values.
//! * Per-layer-type partial RoPE. Full layers use a custom inverse-frequency
//!   array (the reference `ProportionalRoPE`) — `freqs[i] = base^(2i/head_dim)` for
//!   `i in 0..rotated_dims/2` with the remaining slots filled with `inf` so
//!   `fast::rope(..., freqs=)` leaves them untouched.
//! * Per-layer `layer_scalar` multiplier applied at the end of each decoder
//!   layer forward.
//! * Per-layer embeddings / gating (`hidden_size_per_layer_input`) used by
//!   the E2B/E4B checkpoints.
//! * KV-sharing (`num_kv_shared_layers`) used by the E2B/E4B checkpoints.
//! * Final logit softcap: `softcap * tanh(logits / softcap)`.
//! * Embedding scale by `sqrt(hidden_size)` (shared with Gemma 2/3).
//! * Tanh-approximation GELU in the MLP (matching MLX's `nn.gelu_approx`).
//!
//! Weights are pre-transposed to `[in, out]` at load time (`w.t()`) so the
//! per-decode matmuls are contiguous.

mod attention;
mod cache;
mod config;
mod forward;
mod load;
mod weights;

pub use attention::{Gemma4LayerRope, gemma4_layer_rope};
pub use cache::{LayerCache, NativeCache, SLIDING_SLACK, build_cache};
pub use config::{Gemma4Config, Gemma4RopeConfig, Gemma4RopeLayerConfig, load_config};
pub use forward::{
    benchmark_trial, forward_step, forward_step_last, generate, prefill_first_token, try_generate,
};
pub use load::{
    Gemma4NativeLoadOptions, load_model, load_model_with_options, normalize_checkpoint_key,
};
pub use weights::{
    AttentionKv, LayerWeights, MoeWeights, NativeWeights, PerLayerGateWeights, PerLayerInputWeights,
};

#[cfg(test)]
mod tests;
