//! Shared causal-LM head helpers, KV-cache constructors, and forwarding macros.
//!
//! Eliminates repetitive `forward` / `forward_with_cache` /
//! `forward_with_cache_last` / `forward_with_positions` / `forward_with_capture`
//! and `impl CausalLMModel` boilerplate across dense transformer architectures.

use crate::traits::ModelConfig;
use pmetal_cache::kv_cache::{KVCache, KVCacheConfig};
use pmetal_runtime::compat::{Array, Exception, Module, nn};

/// Build an untied LM head when `tie_word_embeddings` is `false`, or `None`
/// when output logits share the input embedding matrix.
pub fn build_lm_head(
    hidden_size: i32,
    vocab_size: i32,
    tie_word_embeddings: bool,
) -> Result<Option<nn::Linear>, Exception> {
    if !tie_word_embeddings {
        Ok(Some(
            nn::LinearBuilder::new(hidden_size, vocab_size)
                .bias(false)
                .build()?,
        ))
    } else {
        Ok(None)
    }
}

/// Project normalized hidden states onto vocabulary logits using either the
/// untied `lm_head` linear layer or the tied `embed_tokens` table.
#[inline]
pub fn project_lm_head(
    lm_head: Option<&mut nn::Linear>,
    embed_tokens: &nn::Embedding,
    hidden_states: &Array,
) -> Result<Array, Exception> {
    match lm_head {
        Some(head) => Module::forward(head, hidden_states),
        None => Ok(embed_tokens.as_linear(hidden_states)),
    }
}

/// Create a standard [`KVCache`] sized from any [`ModelConfig`].
pub fn create_kv_cache(config: &impl ModelConfig, max_seq_len: usize) -> KVCache {
    KVCache::new(KVCacheConfig::new(
        config.num_hidden_layers() as usize,
        max_seq_len,
        config.num_kv_heads() as usize,
        config.head_dim() as usize,
    ))
}

/// Implement the three thin trunk forwarding wrappers (`forward`,
/// `forward_with_cache`, `forward_with_positions`) in terms of
/// `forward_with_capture`.
#[macro_export]
macro_rules! impl_model_forwards {
    () => {
        /// Forward pass without cache.
        pub fn forward(
            &mut self,
            input_ids: &pmetal_runtime::compat::Array,
            mask: Option<&pmetal_runtime::compat::Array>,
        ) -> Result<pmetal_runtime::compat::Array, pmetal_runtime::compat::Exception> {
            self.forward_with_cache(input_ids, mask, None)
        }

        /// Forward pass with optional KV cache.
        pub fn forward_with_cache(
            &mut self,
            input_ids: &pmetal_runtime::compat::Array,
            mask: Option<&pmetal_runtime::compat::Array>,
            cache: Option<&mut pmetal_cache::kv_cache::KVCache>,
        ) -> Result<pmetal_runtime::compat::Array, pmetal_runtime::compat::Exception> {
            self.forward_with_capture(input_ids, mask, cache, None, None)
        }

        /// Forward pass with explicit per-token rotary positions (for packed sequences).
        pub fn forward_with_positions(
            &mut self,
            input_ids: &pmetal_runtime::compat::Array,
            mask: Option<&pmetal_runtime::compat::Array>,
            positions: Option<&pmetal_runtime::compat::Array>,
        ) -> Result<pmetal_runtime::compat::Array, pmetal_runtime::compat::Exception> {
            self.forward_with_capture(input_ids, mask, None, positions, None)
        }
    };
}

/// Implement the five standard `*ForCausalLM` forwarding methods (`forward`,
/// `forward_with_cache`, `forward_with_cache_last`, `forward_with_positions`,
/// `forward_with_capture`) delegating to `self.model` and `self.$project(&h)`.
#[macro_export]
macro_rules! impl_causal_lm_forwards {
    ($project:ident) => {
        /// Forward pass producing logits `[batch, seq_len, vocab_size]`.
        pub fn forward(
            &mut self,
            input_ids: &pmetal_runtime::compat::Array,
            mask: Option<&pmetal_runtime::compat::Array>,
        ) -> Result<pmetal_runtime::compat::Array, pmetal_runtime::compat::Exception> {
            self.forward_with_cache(input_ids, mask, None)
        }

        /// Forward pass with optional KV cache.
        pub fn forward_with_cache(
            &mut self,
            input_ids: &pmetal_runtime::compat::Array,
            mask: Option<&pmetal_runtime::compat::Array>,
            cache: Option<&mut pmetal_cache::kv_cache::KVCache>,
        ) -> Result<pmetal_runtime::compat::Array, pmetal_runtime::compat::Exception> {
            let hidden_states = self.model.forward_with_cache(input_ids, mask, cache)?;
            self.$project(&hidden_states)
        }

        /// [`forward_with_cache`](Self::forward_with_cache) with the LM head
        /// run on the last position alone, returning `[B, 1, vocab]`.
        pub fn forward_with_cache_last(
            &mut self,
            input_ids: &pmetal_runtime::compat::Array,
            mask: Option<&pmetal_runtime::compat::Array>,
            cache: Option<&mut pmetal_cache::kv_cache::KVCache>,
        ) -> Result<pmetal_runtime::compat::Array, pmetal_runtime::compat::Exception> {
            let hidden_states = self.model.forward_with_cache(input_ids, mask, cache)?;
            let last = pmetal_runtime::decode::last_token_hidden(&hidden_states);
            self.$project(&last)
        }

        /// Forward pass with explicit per-token rotary positions (for packed sequences).
        pub fn forward_with_positions(
            &mut self,
            input_ids: &pmetal_runtime::compat::Array,
            mask: Option<&pmetal_runtime::compat::Array>,
            positions: Option<&pmetal_runtime::compat::Array>,
        ) -> Result<pmetal_runtime::compat::Array, pmetal_runtime::compat::Exception> {
            let hidden_states = self
                .model
                .forward_with_positions(input_ids, mask, positions)?;
            self.$project(&hidden_states)
        }

        /// Forward pass with optional hidden-state capture for DFlash speculative decoding.
        pub fn forward_with_capture(
            &mut self,
            input_ids: &pmetal_runtime::compat::Array,
            mask: Option<&pmetal_runtime::compat::Array>,
            cache: Option<&mut pmetal_cache::kv_cache::KVCache>,
            capture: &mut pmetal_cache::speculative::SpecCapture,
        ) -> Result<pmetal_runtime::compat::Array, pmetal_runtime::compat::Exception> {
            let hidden_states =
                self.model
                    .forward_with_capture(input_ids, mask, cache, None, Some(capture))?;
            self.$project(&hidden_states)
        }
    };
}

/// Implement [`crate::traits::CausalLMModel`] for a causal LM struct whose
/// inherent `new`, `forward`, `config`, and `eval` match the standard contract.
#[macro_export]
macro_rules! impl_causal_lm_model {
    ($model:ty, $config:ty) => {
        impl $crate::traits::CausalLMModel for $model {
            type Config = $config;

            fn new(config: Self::Config) -> Result<Self, pmetal_runtime::compat::Exception> {
                Self::new(config)
            }

            fn forward(
                &mut self,
                input_ids: &pmetal_runtime::compat::Array,
                mask: Option<&pmetal_runtime::compat::Array>,
            ) -> Result<pmetal_runtime::compat::Array, pmetal_runtime::compat::Exception> {
                Self::forward(self, input_ids, mask)
            }

            fn config(&self) -> &Self::Config {
                Self::config(self)
            }

            fn eval(&self) -> Result<(), pmetal_runtime::compat::Exception> {
                pmetal_runtime::compat::ModuleParametersExt::eval(self)
            }
        }
    };
}
