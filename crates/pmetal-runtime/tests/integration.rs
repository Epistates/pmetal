//! Consolidated integration test harness.
//!
//! Compiling every integration test module into one binary avoids linking
//! static MLX / Metal libraries dozens of times per crate.

mod adamw_bench;
mod autograd_callbacks;
mod buffer_cache_limit;
mod buffer_cache_limit_env;
mod checked_chain;
mod checkpoint_memory;
mod compat_bce;
mod compat_dtype_flow;
mod compat_ops_semantics;
mod compile_cache_threads;
mod compiled_cache_keys;
mod compiled_fn;
mod conv1d_graph;
mod device_controls;
mod eval_batch;
mod external_array;
mod generation_stream_leak;
mod generation_stream_threads;
mod gradient_checkpointing;
mod logit_row_stats;
mod metal_kernel;
#[cfg(feature = "native-models")]
mod moe_prefill_bench;
mod multi_axis_shape_ops;
mod random_sampling;
mod rope_scaling_parity;
mod runtime_soundness;
mod safetensors_load;
mod safetensors_save;
mod sdpa_vjp;
mod select_axis_regression;
mod smoke;
mod strided_readback;
mod unseeded_draws;
