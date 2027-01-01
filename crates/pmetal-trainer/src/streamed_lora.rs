//! Layer-streamed LoRA fine-tuning for huge models on small unified memory.
//!
//! Streams frozen base decoder layers directly from original HuggingFace
//! safetensors shards (zero disk duplication via
//! [`pmetal_models::layer_stream::SafetensorsLayerStreamer`]) while keeping
//! compact LoRA adapters (`A`, `B`) and AdamW moments resident on GPU.
//!
//! During each training step:
//! 1. **Forward (`0..L`)**: stream layer `i` (with double-buffered prefetch of
//!    `i + 1`), checkpoint only the layer-boundary hidden state `h_i`, apply
//!    the frozen base layer + resident LoRA delta, and drop the frozen layer
//!    slab immediately.
//! 2. **Loss**: compute cross-entropy on the final hidden state and obtain
//!    `d_hidden` at the top of layer `L - 1`.
//! 3. **Backward (`L-1..0`)**: stream frozen layer `i` back from NVMe / OS
//!    page cache, recompute layer `i` from `h_i` under MLX autodiff to obtain
//!    exact LoRA adapter gradients `(dA_i, dB_i)` and upstream `d_h_i`, then
//!    drop the frozen slab before stepping to `i - 1`.
//!
//! Peak GPU memory scales with **2 frozen layers + LoRA adapters + boundary
//! checkpoints + resident embeddings and head**. Include the loss workspace
//! and runtime overhead when budgeting a complete training run.

use pmetal_runtime::compat::{Array, Exception, FlattenedModuleParam};
use pmetal_runtime::inline_array::value_and_grad;
use serde::{Deserialize, Serialize};
use std::rc::Rc;
use std::sync::Arc;

pub use crate::preflight::follow_schedule;

/// Configuration for memory budgeting and execution of layer-streamed LoRA.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamedLoraConfig {
    /// Total decoder layers in the base model.
    pub num_layers: usize,
    /// Model hidden dimension.
    pub hidden_size: usize,
    /// Average raw bytes per frozen decoder layer (bf16 or quantized).
    pub bytes_per_frozen_layer: u64,
    /// Non-layer frozen bytes (embeddings + lm_head).
    pub non_layer_bytes: u64,
    /// Total trainable LoRA parameters across all layers.
    pub total_lora_params: u64,
    /// Sequence length per micro-batch.
    pub seq_len: usize,
    /// Micro-batch size.
    pub batch_size: usize,
    /// Bytes per element for boundary hidden checkpoints (2 for bf16, 4 for f32).
    pub activation_elem_bytes: usize,
}

/// Memory footprint comparison between standard resident LoRA and
/// layer-streamed LoRA.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamedLoraMemoryEstimate {
    /// GPU bytes for two frozen decoder slabs and resident non-layer weights.
    pub frozen_window_bytes: u64,
    /// GPU bytes for resident LoRA weights + gradients + AdamW (m, v) in fp32.
    pub lora_and_optimizer_bytes: u64,
    /// GPU bytes for `num_layers` layer-boundary hidden checkpoints.
    pub boundary_checkpoint_bytes: u64,
    /// Estimated peak GPU bytes during a streamed forward/backward step.
    pub streamed_peak_bytes: u64,
    /// Equivalent GPU bytes if the entire frozen model stayed resident.
    pub resident_baseline_bytes: u64,
    /// Memory reduction factor (`resident_baseline / streamed_peak`).
    pub memory_reduction_factor: f64,
}

impl StreamedLoraConfig {
    /// Estimate peak GPU memory for layer-streamed LoRA vs full-resident LoRA.
    pub fn estimate_memory(&self) -> StreamedLoraMemoryEstimate {
        // Double-buffered frozen slabs (active layer + prefetched next layer).
        // The current runner retains embeddings, final norm and head throughout
        // the sweep, including while both decoder slabs are resident.
        let frozen_window_bytes = self
            .bytes_per_frozen_layer
            .saturating_mul(2)
            .saturating_add(self.non_layer_bytes);
        // LoRA weights (fp32) + grads (fp32) + AdamW m & v (2 x fp32) = 16 bytes/param.
        let lora_and_optimizer_bytes = self.total_lora_params.saturating_mul(16);
        let one_boundary = (self.batch_size as u64)
            .saturating_mul(self.seq_len as u64)
            .saturating_mul(self.hidden_size as u64)
            .saturating_mul(self.activation_elem_bytes as u64);
        let boundary_checkpoint_bytes = one_boundary.saturating_mul(self.num_layers as u64);
        // Single-layer recomputation activation scratch (~4x boundary tensor).
        let local_activation_scratch = one_boundary.saturating_mul(4);

        let streamed_peak_bytes = frozen_window_bytes
            .saturating_add(lora_and_optimizer_bytes)
            .saturating_add(boundary_checkpoint_bytes)
            .saturating_add(local_activation_scratch);

        let full_model_bytes = self
            .bytes_per_frozen_layer
            .saturating_mul(self.num_layers as u64)
            .saturating_add(self.non_layer_bytes);
        let resident_baseline_bytes = full_model_bytes
            .saturating_add(lora_and_optimizer_bytes)
            .saturating_add(boundary_checkpoint_bytes)
            .saturating_add(local_activation_scratch);

        let memory_reduction_factor = if streamed_peak_bytes == 0 {
            1.0
        } else {
            resident_baseline_bytes as f64 / streamed_peak_bytes as f64
        };

        StreamedLoraMemoryEstimate {
            frozen_window_bytes,
            lora_and_optimizer_bytes,
            boundary_checkpoint_bytes,
            streamed_peak_bytes,
            resident_baseline_bytes,
            memory_reduction_factor,
        }
    }
}

/// Stores detached layer-boundary hidden states (`h_0 .. h_{L-1}`) during the
/// forward sweep so the reverse backward sweep can recompute each layer's
/// local graph on demand while holding at most one frozen layer in memory.
#[derive(Default)]
pub struct BoundaryCheckpointStore {
    inputs: Vec<Option<Array>>,
}

impl BoundaryCheckpointStore {
    /// Allocate checkpoint slots for `num_layers` decoder layers.
    pub fn with_layers(num_layers: usize) -> Self {
        Self {
            inputs: vec![None; num_layers],
        }
    }

    /// Save the materialized input hidden state entering `layer_idx`.
    ///
    /// Evaluates the boundary tensor so no upstream autograd graph stays alive
    /// across layers.
    pub fn save(&mut self, layer_idx: usize, hidden: &Array) -> Result<(), Exception> {
        let len = self.inputs.len();
        let slot = self.inputs.get_mut(layer_idx).ok_or_else(|| {
            Exception::custom(format!(
                "boundary checkpoint layer {layer_idx} out of range (len={len})"
            ))
        })?;
        let detached = pmetal_runtime::compat::ops::stop_gradient(hidden);
        detached.eval();
        *slot = Some(detached);
        Ok(())
    }

    /// Consume the saved input hidden state when entering layer `layer_idx` in
    /// the reverse backward pass, freeing its memory immediately afterward.
    pub fn take(&mut self, layer_idx: usize) -> Result<Array, Exception> {
        self.inputs
            .get_mut(layer_idx)
            .and_then(Option::take)
            .ok_or_else(|| {
                Exception::custom(format!("missing boundary checkpoint for layer {layer_idx}"))
            })
    }

    /// Number of boundary checkpoints currently resident.
    pub fn resident_count(&self) -> usize {
        self.inputs.iter().filter(|s| s.is_some()).count()
    }
}

/// Execute a single streamed linear+LoRA layer's exact reverse-mode VJP:
/// given saved boundary input `x` (`[B, S, D_in]`), frozen weight `w`
/// (`[D_out, D_in]`), resident LoRA factors `a` (`[R, D_in]`) and `b`
/// (`[D_out, R]`), scale `alpha_over_r`, and upstream gradient `dy`
/// (`[B, S, D_out]`), returns `(dx, d_a, d_b)` without needing the whole model
/// resident in memory.
pub fn streamed_lora_linear_vjp(
    x: &Array,
    w: &Array,
    a: &Array,
    b: &Array,
    scale: f32,
    dy: &Array,
) -> (Array, Array, Array) {
    let scale_arr = Array::from_f32(scale).as_dtype(x.dtype_raw());
    // Flatten batch/seq dims to [N, D] for clean 2D matmuls.
    let orig_shape = x.shape().to_vec();
    let d_in = *orig_shape.last().unwrap_or(&0);
    let d_out = *dy.shape().last().unwrap_or(&0);
    assert!(
        d_in > 0 && d_out > 0,
        "streamed_lora_linear_vjp requires non-empty last dimensions (got d_in={d_in}, d_out={d_out})"
    );
    let n_tokens = (x.size() / d_in as usize) as i32;

    let x2 = x.reshape(&[n_tokens, d_in]);
    let dy2 = dy.reshape(&[n_tokens, d_out]);

    // Forward intermediate: h = x @ A^T  -> [N, R]
    let h = x2.matmul(&a.t());
    // dB = scale * dy^T @ h  -> [D_out, R]
    let d_b = dy2.t().matmul(&h).multiply(&scale_arr);
    // dh = scale * dy @ B    -> [N, R]
    let dh = dy2.matmul(b).multiply(&scale_arr);
    // dA = dh^T @ x          -> [R, D_in]
    let d_a = dh.t().matmul(&x2);
    // dx = dy @ W + dh @ A   -> [N, D_in]
    let dx2 = dy2.matmul(w).add(&dh.matmul(a));
    let dx = dx2.reshape(&orig_shape);

    (dx, d_a, d_b)
}

/// Source of frozen base decoder layers streamed on demand from safetensors
/// shards (or NVMe / mmap / custom storage) for [`StreamedLoraTrainer`].
pub trait StreamedLayerSource {
    /// Frozen base weights for a single decoder layer. Dropped immediately
    /// after that layer's forward or backward pass finishes.
    type FrozenLayer;

    /// Total number of decoder layers `L`.
    fn num_layers(&self) -> usize;

    /// Stream frozen base weights for `layer_idx` into unified memory.
    fn load_layer(&mut self, layer_idx: usize) -> Result<Self::FrozenLayer, Exception>;

    /// Optional hint to begin prefetching `layer_idx` into the OS page cache
    /// while the current layer executes on GPU.
    fn prefetch_layer(&mut self, _layer_idx: usize) {}

    /// Execute decoder layer `layer_idx` given its frozen base weights, its
    /// resident LoRA adapter parameter map, and the layer input `hidden`.
    ///
    /// Must be pure in `(hidden, adapters)` so MLX autograd can compute exact
    /// layer-local VJPs during the reverse backward sweep.
    fn forward_layer(
        frozen: &Self::FrozenLayer,
        adapters: &FlattenedModuleParam,
        hidden: &Array,
    ) -> Result<Array, Exception>;
}

/// Statistics returned by a single [`StreamedLoraTrainer::step`] execution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamedStepStats {
    /// Scalar training loss for this step.
    pub loss: f32,
    /// Number of decoder layers streamed in forward + backward.
    pub layers_streamed: usize,
    /// Peak boundary checkpoints held simultaneously (equals `num_layers`).
    pub peak_boundary_checkpoints: usize,
}

/// End-to-end multi-layer decoder LoRA trainer that streams frozen base layers
/// one at a time while keeping only LoRA adapters and boundary checkpoints
/// resident in unified memory.
///
/// Works with **any** nonlinear transformer / MoE / hybrid decoder block
/// implementing [`StreamedLayerSource`]: during the reverse backward sweep
/// (`L-1..0`), each layer is streamed back from NVMe / page cache, recomputed
/// locally from its saved boundary hidden state `h_i`, differentiated via MLX
/// reverse-mode VJP (`d(<f_i(h_i, A_i, B_i), dh_{i+1}>)`), and dropped before
/// moving to layer `i - 1`.
pub struct StreamedLoraTrainer<S: StreamedLayerSource> {
    source: S,
    adapters: Vec<FlattenedModuleParam>,
    watchdog: Option<Arc<crate::memory_watchdog::MemoryWatchdog>>,
}

/// Parameter names shared by accumulated gradients, optimizers and snapshots.
pub(crate) fn adapter_name(layer: usize, name: &str) -> Rc<str> {
    Rc::from(format!("layers.{layer}.{name}"))
}

impl<S: StreamedLayerSource> pmetal_runtime::compat::ModuleParameters for StreamedLoraTrainer<S> {
    fn num_parameters(&self) -> usize {
        self.adapters.iter().map(|layer| layer.len()).sum()
    }

    fn parameters(&self) -> pmetal_runtime::compat::ModuleParamRef<'_> {
        self.adapters
            .iter()
            .enumerate()
            .flat_map(|(i, layer)| {
                layer.iter().map(move |(k, v)| {
                    (
                        adapter_name(i, k),
                        pmetal_runtime::compat::NestedValue::Value(v),
                    )
                })
            })
            .collect()
    }

    fn parameters_mut(&mut self) -> pmetal_runtime::compat::ModuleParamMut<'_> {
        self.adapters
            .iter_mut()
            .enumerate()
            .flat_map(|(i, layer)| {
                layer.iter_mut().map(move |(k, v)| {
                    (
                        adapter_name(i, k),
                        pmetal_runtime::compat::NestedValue::Value(v),
                    )
                })
            })
            .collect()
    }
}

impl<S: StreamedLayerSource> StreamedLoraTrainer<S> {
    /// Create a streamed LoRA trainer with one resident adapter parameter map
    /// per decoder layer (`adapters.len() == source.num_layers()`).
    pub fn new(source: S, adapters: Vec<FlattenedModuleParam>) -> Result<Self, Exception> {
        if adapters.len() != source.num_layers() {
            return Err(Exception::custom(format!(
                "StreamedLoraTrainer: expected {} adapter maps, got {}",
                source.num_layers(),
                adapters.len()
            )));
        }
        Ok(Self {
            source,
            adapters,
            watchdog: None,
        })
    }

    /// Attach a [`crate::memory_watchdog::MemoryWatchdog`] so [`Self::step`]
    /// halts cleanly at a step boundary when the watchdog trips.
    pub fn with_watchdog(mut self, watchdog: Arc<crate::memory_watchdog::MemoryWatchdog>) -> Self {
        self.watchdog = Some(watchdog);
        self
    }

    /// Borrow the attached memory watchdog, if any.
    pub fn watchdog(&self) -> Option<&crate::memory_watchdog::MemoryWatchdog> {
        self.watchdog.as_deref()
    }

    fn check_watchdog(&self) -> Result<(), Exception> {
        if let Some(wd) = &self.watchdog {
            if wd.is_tripped() {
                let reason = wd
                    .trip()
                    .map(|t| t.reason)
                    .unwrap_or_else(|| "watchdog stop flag set".to_owned());
                return Err(Exception::custom(format!(
                    "memory watchdog tripped at step boundary: {reason}"
                )));
            }
        }
        Ok(())
    }

    /// Borrow the resident LoRA adapter parameter maps (one per layer).
    pub fn adapters(&self) -> &[FlattenedModuleParam] {
        &self.adapters
    }

    /// Mutably borrow the resident LoRA adapter parameter maps.
    pub fn adapters_mut(&mut self) -> &mut [FlattenedModuleParam] {
        &mut self.adapters
    }

    /// Borrow the underlying layer source.
    pub fn source(&self) -> &S {
        &self.source
    }

    /// Execute one complete streamed forward + loss + reverse backward +
    /// per-layer optimizer step:
    ///
    /// 1. Forward sweep `0..L`: checkpoint `h_i`, stream frozen layer `i`,
    ///    compute `h_{i+1}`, drop frozen layer `i`.
    /// 2. Top loss + upstream gradient `(loss, d_h_L)` from `loss_fn(&h_L)`.
    /// 3. Reverse backward sweep `L-1..0`: pop `h_i`, stream frozen layer `i`,
    ///    compute exact `(d_h_i, adapter_grads_i)` via layer-local VJP, drop
    ///    frozen layer `i`, and call `optimizer_step(i, &mut adapters[i], grads_i)`.
    pub fn step<L, O>(
        &mut self,
        input_hidden: &Array,
        mut loss_fn: L,
        mut optimizer_step: O,
    ) -> Result<StreamedStepStats, Exception>
    where
        L: FnMut(&Array) -> Array,
        O: FnMut(usize, &mut FlattenedModuleParam, FlattenedModuleParam) -> Result<(), Exception>,
    {
        self.check_watchdog()?;
        let num_layers = self.source.num_layers();
        let mut store = BoundaryCheckpointStore::with_layers(num_layers);

        // 1. Streamed forward sweep (0..L): at most one frozen layer resident.
        let mut hidden = input_hidden.clone();
        for layer_idx in 0..num_layers {
            store.save(layer_idx, &hidden)?;
            // Consume the outstanding handle before scheduling the next slab.
            // The source has only one pending slot.
            let frozen = self.source.load_layer(layer_idx)?;
            if layer_idx + 1 < num_layers {
                self.source.prefetch_layer(layer_idx + 1);
            }
            let next_hidden = S::forward_layer(&frozen, &self.adapters[layer_idx], &hidden)?;
            // Materialize boundary output so frozen layer can be dropped immediately.
            let detached = pmetal_runtime::compat::ops::stop_gradient(&next_hidden);
            detached.eval();
            drop(frozen);
            hidden = detached;
        }
        let peak_boundary_checkpoints = store.resident_count();

        // 2. Compute scalar loss and top-of-stack hidden gradient `d_h_L`.
        let (loss_arr, top_grads) =
            value_and_grad(|args: &[Array]| loss_fn(&args[0]), &[hidden], &[]);
        loss_arr.eval();
        let mut upstream_grad = top_grads
            .into_iter()
            .next()
            .ok_or_else(|| Exception::custom("streamed loss_fn returned no hidden gradient"))?;
        upstream_grad.eval();
        let loss = loss_arr.item_f32();

        // 3. Streamed reverse backward sweep (L-1..0): exact layer-local VJP.
        for layer_idx in (0..num_layers).rev() {
            let h_in = store.take(layer_idx)?;
            let frozen = self.source.load_layer(layer_idx)?;
            if layer_idx > 0 {
                self.source.prefetch_layer(layer_idx - 1);
            }

            // Stable key ordering so flat arg slices match adapter keys 1:1.
            let mut keys: Vec<Rc<str>> = self.adapters[layer_idx].keys().cloned().collect();
            keys.sort();

            let mut diff_args: Vec<Array> = Vec::with_capacity(1 + keys.len());
            diff_args.push(h_in);
            for k in &keys {
                diff_args.push(self.adapters[layer_idx][k].clone());
            }

            let keys_ref = &keys;
            let frozen_ref = &frozen;
            let forward_err: std::cell::RefCell<Option<Exception>> = std::cell::RefCell::new(None);
            let (vjp_scalar, grads) = value_and_grad(
                |args: &[Array]| {
                    let h = &args[0];
                    let mut local_adapters = FlattenedModuleParam::new();
                    for (idx, key) in keys_ref.iter().enumerate() {
                        local_adapters.insert(key.clone(), args[1 + idx].clone());
                    }
                    let dy = &args[1 + keys_ref.len()];
                    let out = match S::forward_layer(frozen_ref, &local_adapters, h) {
                        Ok(out) => out,
                        Err(err) => {
                            *forward_err.borrow_mut() = Some(err);
                            return Array::from_f32(0.0);
                        }
                    };
                    // Scalar inner product <out, dy> differentiates to exact VJP:
                    // d<out, dy>/d(h, adapters) = (J_h^T dy, J_adapters^T dy).
                    out.multiply(dy).sum_all()
                },
                &diff_args,
                std::slice::from_ref(&upstream_grad),
            );
            if let Some(err) = forward_err.into_inner() {
                drop(frozen);
                return Err(err);
            }
            // Evaluate all layer gradients before dropping the frozen layer slab!
            vjp_scalar.eval();
            for g in &grads {
                g.eval();
            }
            drop(frozen);

            let mut grad_iter = grads.into_iter();
            upstream_grad = grad_iter
                .next()
                .ok_or_else(|| Exception::custom("missing hidden VJP gradient"))?;

            let mut adapter_grads = FlattenedModuleParam::new();
            for (key, g) in keys.into_iter().zip(grad_iter) {
                adapter_grads.insert(key, g);
            }

            optimizer_step(layer_idx, &mut self.adapters[layer_idx], adapter_grads)?;
        }

        debug_assert_eq!(store.resident_count(), 0);
        self.check_watchdog()?;
        Ok(StreamedStepStats {
            loss,
            layers_streamed: num_layers,
            peak_boundary_checkpoints,
        })
    }
}

/// Geometry parameters for [`SafetensorsDecoderSource`] (read from `config.json`).
#[derive(Debug, Clone)]
pub struct StreamedDecoderGeometry {
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    pub head_dim: i32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub lora_scale: f32,
}

impl StreamedDecoderGeometry {
    /// Read decoder geometry from a HuggingFace checkpoint's `config.json`.
    pub fn from_model_dir(model_dir: &std::path::Path, lora_scale: f32) -> Result<Self, Exception> {
        Self::parse(model_dir, lora_scale).map(|(geometry, _, _)| geometry)
    }

    fn parse(
        model_dir: &std::path::Path,
        lora_scale: f32,
    ) -> Result<(Self, crate::planner::ModelProfile, bool), Exception> {
        let cfg_text = std::fs::read_to_string(model_dir.join("config.json"))
            .map_err(|e| Exception::custom(format!("read config.json: {e}")))?;
        let val: serde_json::Value = serde_json::from_str(&cfg_text)
            .map_err(|e| Exception::custom(format!("parse config.json: {e}")))?;
        let cfg = val.get("text_config").unwrap_or(&val);
        use pmetal_core::model_type::{
            config_architectures, effective_model_type, resolve_architecture,
        };
        let family = effective_model_type(&val).unwrap_or_default();
        let arch = resolve_architecture(&family, &config_architectures(&val))
            .map_err(|err| Exception::custom(err.reason.to_owned()))?;
        let non_default_rope = ["rope_scaling", "rope_parameters"].iter().any(|key| {
            cfg.get(*key).filter(|v| !v.is_null()).is_some_and(|rope| {
                if !rope.is_object() {
                    return true;
                }
                match rope.get("rope_type").or_else(|| rope.get("type")) {
                    None | Some(serde_json::Value::Null) => false,
                    Some(v) => v.as_str() != Some("default"),
                }
            })
        });
        if !arch.is_some_and(|a| matches!(a.id, "Llama" | "Qwen2" | "Qwen3" | "Mistral"))
            || non_default_rope
            || cfg["sliding_window"]
                .as_u64()
                .is_some_and(|n| n > 0 && cfg["use_sliding_window"].as_bool() != Some(false))
            || cfg["hidden_act"]
                .as_str()
                .is_some_and(|act| !matches!(act, "silu" | "swish"))
            || cfg["partial_rotary_factor"]
                .as_f64()
                .is_some_and(|v| v != 1.0)
            || !val["quantization"].is_null()
            || !val["quantization_config"].is_null()
        {
            return Err(Exception::custom(format!(
                "streamed LoRA requires a supported dense unquantized SwiGLU decoder with full default RoPE and global attention, got {family}"
            )));
        }
        let profile =
            crate::planner::ModelProfile::from_config_json(&cfg_text).map_err(Exception::custom)?;
        let hidden_size = profile.hidden_size as i32;
        let intermediate_size = i32::try_from(profile.intermediate_size)
            .map_err(|_| Exception::custom("streamed intermediate size overflow"))?;
        let num_attention_heads = profile.num_attention_heads as i32;
        let num_key_value_heads = profile.num_key_value_heads as i32;
        let head_dim = profile.head_dim as i32;
        let rms_norm_eps = cfg["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32;
        let rope_theta = cfg["rope_parameters"]["rope_theta"]
            .as_f64()
            .or_else(|| cfg["rope_theta"].as_f64())
            .unwrap_or(10_000.0) as f32;
        if profile.is_moe()
            || num_attention_heads % num_key_value_heads != 0
            || num_attention_heads.checked_mul(head_dim).is_none()
            || head_dim % 2 != 0
            || ![rms_norm_eps, rope_theta, lora_scale]
                .iter()
                .all(|v| v.is_finite() && *v > 0.0)
        {
            return Err(Exception::custom(
                "invalid streamed decoder geometry or scaling",
            ));
        }
        Ok((
            Self {
                hidden_size,
                intermediate_size,
                num_attention_heads,
                num_key_value_heads,
                head_dim,
                rms_norm_eps,
                rope_theta,
                lora_scale,
            },
            profile,
            arch.is_some_and(|a| a.id == "Qwen3"),
        ))
    }

    fn validate_weights(
        &self,
        streamer: &pmetal_models::SafetensorsLayerStreamer,
        profile: &crate::planner::ModelProfile,
        qk_norm: bool,
    ) -> Result<(), Exception> {
        use pmetal_models::layer_stream::TensorSliceSpec;
        use pmetal_runtime::compat::Dtype;
        fn require(
            spec: Option<&TensorSliceSpec>,
            name: &str,
            shape: &[i32],
        ) -> Result<(), Exception> {
            let tensor =
                spec.ok_or_else(|| Exception::custom(format!("missing streamed tensor {name}")))?;
            if tensor.shape != shape
                || !matches!(
                    tensor.dtype,
                    Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16
                )
            {
                return Err(Exception::custom(format!(
                    "expected floating-point {name} {shape:?}, found {:?} {:?}",
                    tensor.dtype, tensor.shape
                )));
            }
            Ok(())
        }
        if streamer.num_layers() as u64 != profile.num_hidden_layers {
            return Err(Exception::custom(format!(
                "expected {} decoder layers, found {}",
                profile.num_hidden_layers,
                streamer.num_layers()
            )));
        }
        let h = self.hidden_size;
        let v = i32::try_from(profile.vocab_size)
            .map_err(|_| Exception::custom("invalid vocabulary size"))?;
        for (name, shape) in [
            ("embed_tokens.weight", &[v, h][..]),
            ("norm.weight", &[h][..]),
        ] {
            require(
                streamer
                    .non_layer_spec(&format!("model.{name}"))
                    .or_else(|| streamer.non_layer_spec(name)),
                name,
                shape,
            )?;
        }
        if !profile.tie_word_embeddings || streamer.has_non_layer_tensor("lm_head.weight") {
            require(
                streamer.non_layer_spec("lm_head.weight"),
                "lm_head.weight",
                &[v, h],
            )?;
        }
        let q = self.num_attention_heads * self.head_dim;
        let kv = self.num_key_value_heads * self.head_dim;
        let f = self.intermediate_size;
        for (idx, layer) in streamer.layers().iter().enumerate() {
            if layer.layer_idx != idx {
                return Err(Exception::custom(format!("missing decoder layer {idx}")));
            }
            let prefix = format!("model.layers.{idx}.");
            let lookup = |key: &str| layer.tensors.iter().find(|t| t.name == key);
            for name in ["input_layernorm", "post_attention_layernorm"] {
                let key = format!("{prefix}{name}.weight");
                require(lookup(&key), &key, &[h])?;
            }
            for name in ["q_norm", "k_norm"] {
                let key = format!("{prefix}self_attn.{name}.weight");
                if qk_norm || lookup(&key).is_some() {
                    require(lookup(&key), &key, &[self.head_dim])?;
                }
            }
            for (name, rows, cols) in [
                ("self_attn.q_proj", q, h),
                ("self_attn.k_proj", kv, h),
                ("self_attn.v_proj", kv, h),
                ("self_attn.o_proj", h, q),
                ("mlp.gate_proj", f, h),
                ("mlp.up_proj", f, h),
                ("mlp.down_proj", h, f),
            ] {
                let key = format!("{prefix}{name}.weight");
                require(lookup(&key), &key, &[rows, cols])?;
                let bias = format!("{prefix}{name}.bias");
                if let Some(spec) = lookup(&bias) {
                    require(Some(spec), &bias, &[rows])?;
                }
            }
        }
        Ok(())
    }
}

/// Frozen weights for one standard pre-norm SwiGLU GQA decoder layer streamed
/// from a safetensors checkpoint.
pub struct StreamedDecoderLayer {
    pub weights: pmetal_models::layer_stream::StreamedLayerWeights,
    pub geometry: StreamedDecoderGeometry,
}

/// Production [`StreamedLayerSource`] backed by
/// [`pmetal_models::SafetensorsLayerStreamer`].
///
/// Streams frozen pre-norm GQA + RoPE + SwiGLU transformer decoder layers
/// (Llama / Qwen2 / Qwen3 / Mistral layout) directly from HuggingFace
/// safetensors shards with double-buffered async prefetch, applying resident
/// LoRA adapters keyed as `"{proj}.lora_a"` / `"{proj}.lora_b"` (where `proj`
/// is any of `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`,
/// `down_proj`).
pub struct SafetensorsDecoderSource {
    streamer: pmetal_models::SafetensorsLayerStreamer,
    geometry: StreamedDecoderGeometry,
    prefetched: Option<(usize, pmetal_models::layer_stream::PrefetchedLayer)>,
}

impl SafetensorsDecoderSource {
    /// Open a HuggingFace safetensors checkpoint directory for layer-streamed LoRA.
    pub fn open(model_dir: &std::path::Path, lora_scale: f32) -> Result<Self, Exception> {
        let (geometry, profile, qk_norm) = StreamedDecoderGeometry::parse(model_dir, lora_scale)?;
        let streamer = pmetal_models::SafetensorsLayerStreamer::open(model_dir)
            .map_err(|e| Exception::custom(format!("open SafetensorsLayerStreamer: {e}")))?;
        geometry.validate_weights(&streamer, &profile, qk_norm)?;
        Ok(Self {
            streamer,
            geometry,
            prefetched: None,
        })
    }

    /// Underlying safetensors streamer (for residency planning and I/O stats).
    pub fn streamer(&self) -> &pmetal_models::SafetensorsLayerStreamer {
        &self.streamer
    }

    /// Borrow parsed decoder geometry from `config.json`.
    pub fn geometry(&self) -> &StreamedDecoderGeometry {
        &self.geometry
    }

    /// Initialize one resident LoRA `(lora_a, lora_b)` parameter map per decoder layer.
    pub fn init_layer_adapters(
        &self,
        rank: i32,
        targets: &[String],
    ) -> Result<Vec<FlattenedModuleParam>, Exception> {
        let g = &self.geometry;
        let q_out = g.num_attention_heads * g.head_dim;
        let kv_out = g.num_key_value_heads * g.head_dim;
        let specs = [
            ("q_proj", g.hidden_size, q_out),
            ("k_proj", g.hidden_size, kv_out),
            ("v_proj", g.hidden_size, kv_out),
            ("o_proj", q_out, g.hidden_size),
            ("gate_proj", g.hidden_size, g.intermediate_size),
            ("up_proj", g.hidden_size, g.intermediate_size),
            ("down_proj", g.intermediate_size, g.hidden_size),
        ];
        if rank <= 0
            || targets
                .iter()
                .any(|t| t != "all-linear" && !specs.iter().any(|(name, _, _)| t == name))
        {
            return Err(Exception::custom(
                "streamed LoRA needs a positive rank and supported projection targets",
            ));
        }
        let mut layers = Vec::with_capacity(self.streamer.num_layers());
        let a_std = 1.0f32 / (rank.max(1) as f32).sqrt();
        for _layer_idx in 0..self.streamer.num_layers() {
            let mut map = FlattenedModuleParam::new();
            for &(name, in_dim, out_dim) in &specs {
                let targeted =
                    targets.is_empty() || targets.iter().any(|t| t == "all-linear" || t == name);
                if !targeted {
                    continue;
                }
                let lora_a = pmetal_runtime::compat::random::normal(
                    &[rank, in_dim],
                    pmetal_runtime::compat::Dtype::Float32,
                )
                .multiply(&Array::from_f32(a_std));
                let lora_b = pmetal_runtime::compat::ops::zeros(
                    &[out_dim, rank],
                    pmetal_runtime::compat::Dtype::Float32,
                );
                lora_a.eval();
                lora_b.eval();
                map.insert(Rc::from(format!("{name}.lora_a")), lora_a);
                map.insert(Rc::from(format!("{name}.lora_b")), lora_b);
            }
            layers.push(map);
        }
        Ok(layers)
    }

    fn proj(
        x: &Array,
        weights: &pmetal_models::layer_stream::StreamedLayerWeights,
        adapters: &FlattenedModuleParam,
        suffix: &str,
        short_name: &str,
        lora_scale: f32,
    ) -> Result<Array, Exception> {
        let prefix = format!("model.layers.{}.", weights.layer_idx);
        let key = format!("{prefix}{suffix}");
        let w = weights
            .tensors
            .get(&key)
            .ok_or_else(|| Exception::custom(format!("streamed layer missing tensor '{key}'")))?;
        let mut out = x.matmul(&w.t());
        let bias_key = key.replace(".weight", ".bias");
        if let Some(b) = weights.tensors.get(&bias_key) {
            out = out.add(b);
        }
        let a_key = format!("{short_name}.lora_a");
        let b_key = format!("{short_name}.lora_b");
        if let (Some(a), Some(b)) = (adapters.get(a_key.as_str()), adapters.get(b_key.as_str())) {
            let delta = x
                .matmul(&a.t())
                .matmul(&b.t())
                .multiply(&Array::from_f32(lora_scale));
            out = out.add(&delta);
        }
        Ok(out)
    }
}

impl StreamedLayerSource for SafetensorsDecoderSource {
    type FrozenLayer = StreamedDecoderLayer;

    fn num_layers(&self) -> usize {
        self.streamer.num_layers()
    }

    fn prefetch_layer(&mut self, layer_idx: usize) {
        if layer_idx < self.streamer.num_layers() {
            if let Ok(handle) = self.streamer.prefetch_layer(layer_idx) {
                self.prefetched = Some((layer_idx, handle));
            }
        }
    }

    fn load_layer(&mut self, layer_idx: usize) -> Result<Self::FrozenLayer, Exception> {
        let weights = match self.prefetched.take() {
            Some((idx, handle)) if idx == layer_idx => handle.wait()?,
            _ => self.streamer.load_layer(layer_idx)?,
        };
        Ok(StreamedDecoderLayer {
            weights,
            geometry: self.geometry.clone(),
        })
    }

    fn forward_layer(
        frozen: &Self::FrozenLayer,
        adapters: &FlattenedModuleParam,
        hidden: &Array,
    ) -> Result<Array, Exception> {
        use pmetal_runtime::compat::{fast, nn};

        let g = &frozen.geometry;
        let w = &frozen.weights;
        let p = format!("model.layers.{}.", w.layer_idx);
        let in_norm_w = w
            .tensors
            .get(&format!("{p}input_layernorm.weight"))
            .ok_or_else(|| Exception::custom("missing input_layernorm.weight"))?;
        let post_norm_w = w
            .tensors
            .get(&format!("{p}post_attention_layernorm.weight"))
            .ok_or_else(|| Exception::custom("missing post_attention_layernorm.weight"))?;

        let b = hidden.dim(0);
        let s = hidden.dim(1);
        let h_norm = fast::rms_norm(hidden, in_norm_w, g.rms_norm_eps);

        let q = Self::proj(
            &h_norm,
            w,
            adapters,
            "self_attn.q_proj.weight",
            "q_proj",
            g.lora_scale,
        )?;
        let k = Self::proj(
            &h_norm,
            w,
            adapters,
            "self_attn.k_proj.weight",
            "k_proj",
            g.lora_scale,
        )?;
        let v = Self::proj(
            &h_norm,
            w,
            adapters,
            "self_attn.v_proj.weight",
            "v_proj",
            g.lora_scale,
        )?;

        let q = q
            .reshape(&[b, s, g.num_attention_heads, g.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let k = k
            .reshape(&[b, s, g.num_key_value_heads, g.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let v = v
            .reshape(&[b, s, g.num_key_value_heads, g.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);

        // Optional Qwen3 QK-norm.
        let q = match w.tensors.get(&format!("{p}self_attn.q_norm.weight")) {
            Some(qn) => fast::rms_norm(&q, qn, g.rms_norm_eps),
            None => q,
        };
        let k = match w.tensors.get(&format!("{p}self_attn.k_norm.weight")) {
            Some(kn) => fast::rms_norm(&k, kn, g.rms_norm_eps),
            None => k,
        };

        let q = fast::rope(&q, g.head_dim, false, g.rope_theta, 1.0, 0);
        let k = fast::rope(&k, g.head_dim, false, g.rope_theta, 1.0, 0);

        let scale = (g.head_dim as f32).sqrt().recip();
        let attn = q.sdpa(&k, &v, scale, "causal");
        let attn =
            attn.transpose_axes(&[0, 2, 1, 3])
                .reshape(&[b, s, g.num_attention_heads * g.head_dim]);
        let o = Self::proj(
            &attn,
            w,
            adapters,
            "self_attn.o_proj.weight",
            "o_proj",
            g.lora_scale,
        )?;
        let h = hidden.add(&o);

        let mlp_in = fast::rms_norm(&h, post_norm_w, g.rms_norm_eps);
        let gate = Self::proj(
            &mlp_in,
            w,
            adapters,
            "mlp.gate_proj.weight",
            "gate_proj",
            g.lora_scale,
        )?;
        let up = Self::proj(
            &mlp_in,
            w,
            adapters,
            "mlp.up_proj.weight",
            "up_proj",
            g.lora_scale,
        )?;
        let act = nn::silu(&gate).multiply(&up);
        let down = Self::proj(
            &act,
            w,
            adapters,
            "mlp.down_proj.weight",
            "down_proj",
            g.lora_scale,
        )?;
        Ok(h.add(&down))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_estimate_retains_embeddings_and_both_decoder_slabs() {
        // 27B dense model (64 layers x ~850 MiB bf16 = ~54 GiB resident) with rank-16 LoRA.
        let cfg_27b = StreamedLoraConfig {
            num_layers: 64,
            hidden_size: 5120,
            bytes_per_frozen_layer: 850u64 << 20,
            non_layer_bytes: 2u64 << 30,
            total_lora_params: 24_000_000,
            seq_len: 512,
            batch_size: 1,
            activation_elem_bytes: 2,
        };
        let est = cfg_27b.estimate_memory();
        assert_eq!(est.frozen_window_bytes, (1700u64 << 20) + (2u64 << 30));
        assert!(est.streamed_peak_bytes > est.frozen_window_bytes);
        assert!(est.resident_baseline_bytes > est.streamed_peak_bytes);
    }

    #[test]
    fn streamed_two_layer_lora_forward_backward_matches_full_resident_vjp() {
        // 2-layer stacked linear+LoRA network: y = L1(L0(x)), loss = 0.5 * sum(y^2) -> dy = y.
        let x0 = Array::from_f32_slice(&[0.5, -1.0, 0.25, 1.5, -0.5, 0.75, 0.1, -0.2], &[1, 2, 4]);
        let w0 = Array::from_f32_slice(
            &[
                0.2, -0.1, 0.3, 0.4, -0.5, 0.2, 0.1, -0.3, 0.4, 0.6, -0.2, 0.1, -0.1, 0.3, 0.5,
                -0.4,
            ],
            &[4, 4],
        );
        let a0 = Array::from_f32_slice(&[0.1, -0.2, 0.3, 0.05, -0.15, 0.25, -0.1, 0.2], &[2, 4]);
        let b0 = Array::from_f32_slice(&[0.3, -0.1, 0.2, 0.4, -0.2, 0.1, 0.5, -0.3], &[4, 2]);

        let w1 = Array::from_f32_slice(
            &[
                -0.3, 0.5, 0.1, -0.2, 0.2, -0.4, 0.3, 0.6, 0.1, 0.2, -0.5, 0.4, 0.4, -0.1, 0.2, 0.3,
            ],
            &[4, 4],
        );
        let a1 = Array::from_f32_slice(&[0.2, 0.1, -0.3, 0.15, -0.25, 0.05, 0.4, -0.1], &[2, 4]);
        let b1 = Array::from_f32_slice(&[-0.2, 0.3, 0.4, -0.1, 0.15, 0.25, -0.35, 0.2], &[4, 2]);
        let scale = 2.0f32;

        let forward_layer = |x: &Array, w: &Array, a: &Array, b: &Array| -> Array {
            let base = x.matmul(&w.t());
            let lora = x
                .matmul(&a.t())
                .matmul(&b.t())
                .multiply(&Array::from_f32(scale));
            base.add(&lora)
        };

        // Streamed forward with boundary checkpointing (0..2)
        let mut store = BoundaryCheckpointStore::with_layers(2);
        store.save(0, &x0).unwrap();
        let h1 = forward_layer(&x0, &w0, &a0, &b0);
        store.save(1, &h1).unwrap();
        let y = forward_layer(&h1, &w1, &a1, &b1);
        assert_eq!(store.resident_count(), 2);

        // Streamed backward in reverse (1..0), dropping each boundary checkpoint as consumed.
        let dy = y.clone();
        let h1_saved = store.take(1).unwrap();
        let (dh1, mut da1, mut db1) =
            streamed_lora_linear_vjp(&h1_saved, &w1, &a1, &b1, scale, &dy);
        let x0_saved = store.take(0).unwrap();
        let (_dx0, mut da0, mut db0) =
            streamed_lora_linear_vjp(&x0_saved, &w0, &a0, &b0, scale, &dh1);
        assert_eq!(store.resident_count(), 0);

        // Finite-difference numerical verification of all 4 LoRA gradients!
        let loss_fn = |a0_: &Array, b0_: &Array, a1_: &Array, b1_: &Array| -> f32 {
            let h = forward_layer(&x0, &w0, a0_, b0_);
            let out = forward_layer(&h, &w1, a1_, b1_);
            let mut s = out.square().sum_all().multiply(&Array::from_f32(0.5));
            s.to_f32_vec(1).unwrap()[0]
        };
        let eps = 1e-3f32;
        let check_grad = |got: &mut Array, orig: &Array, which: usize| {
            let got_vals = got.to_f32_vec(8).unwrap();
            let orig_vals = orig.clone().to_f32_vec(8).unwrap();
            for idx in 0..8 {
                let mut plus = orig_vals.clone();
                let mut minus = orig_vals.clone();
                plus[idx] += eps;
                minus[idx] -= eps;
                let shape = orig.shape();
                let p = Array::from_f32_slice(&plus, shape);
                let m = Array::from_f32_slice(&minus, shape);
                let (lp, lm) = match which {
                    0 => (loss_fn(&p, &b0, &a1, &b1), loss_fn(&m, &b0, &a1, &b1)),
                    1 => (loss_fn(&a0, &p, &a1, &b1), loss_fn(&a0, &m, &a1, &b1)),
                    2 => (loss_fn(&a0, &b0, &p, &b1), loss_fn(&a0, &b0, &m, &b1)),
                    _ => (loss_fn(&a0, &b0, &a1, &p), loss_fn(&a0, &b0, &a1, &m)),
                };
                let fd = (lp - lm) / (2.0 * eps);
                assert!(
                    (got_vals[idx] - fd).abs() < 5e-3,
                    "param {which}[{idx}]: analytic={}, fd={}",
                    got_vals[idx],
                    fd
                );
            }
        };
        check_grad(&mut da0, &a0, 0);
        check_grad(&mut db0, &b0, 1);
        check_grad(&mut da1, &a1, 2);
        check_grad(&mut db1, &b1, 3);
    }

    #[test]
    fn streamed_lora_trainer_4layer_nonlinear_decoder_matches_resident_autograd_with_peak_1_slab() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        struct TrackedLayer {
            w: Array,
            active: Arc<AtomicUsize>,
        }
        impl Drop for TrackedLayer {
            fn drop(&mut self) {
                self.active.fetch_sub(1, Ordering::SeqCst);
            }
        }

        struct MockDecoderSource {
            weights: Vec<Array>,
            active: Arc<AtomicUsize>,
            peak_active: Arc<AtomicUsize>,
            prefetches: usize,
            pending: Option<usize>,
        }

        impl StreamedLayerSource for MockDecoderSource {
            type FrozenLayer = TrackedLayer;

            fn num_layers(&self) -> usize {
                self.weights.len()
            }

            fn load_layer(&mut self, layer_idx: usize) -> Result<Self::FrozenLayer, Exception> {
                if let Some(pending) = self.pending.take() {
                    assert_eq!(pending, layer_idx, "prefetch consumed out of order");
                }
                let now = self.active.fetch_add(1, Ordering::SeqCst) + 1;
                self.peak_active.fetch_max(now, Ordering::SeqCst);
                Ok(TrackedLayer {
                    w: self.weights[layer_idx].clone(),
                    active: Arc::clone(&self.active),
                })
            }

            fn prefetch_layer(&mut self, layer_idx: usize) {
                assert!(
                    self.pending.replace(layer_idx).is_none(),
                    "discarded prefetch"
                );
                self.prefetches += 1;
            }

            fn forward_layer(
                frozen: &Self::FrozenLayer,
                adapters: &FlattenedModuleParam,
                hidden: &Array,
            ) -> Result<Array, Exception> {
                // Nonlinear residual decoder block: h + silu(h @ W^T + 2.0 * (h @ A^T) @ B^T)
                let a = &adapters["lora_a"];
                let b = &adapters["lora_b"];
                let proj = hidden.matmul(&frozen.w.t()).add(
                    &hidden
                        .matmul(&a.t())
                        .matmul(&b.t())
                        .multiply(&Array::from_f32(2.0)),
                );
                let act = pmetal_runtime::compat::nn::silu(&proj);
                Ok(hidden.add(&act))
            }
        }

        let num_layers = 4usize;
        let dim = 4i32;
        let rank = 2i32;

        let weights: Vec<Array> = (0..num_layers)
            .map(|l| {
                let vals: Vec<f32> = (0..(dim * dim) as usize)
                    .map(|i| (((l * 19 + i * 7 + 3) % 23) as f32 - 11.0) * 0.04)
                    .collect();
                Array::from_f32_slice(&vals, &[dim, dim])
            })
            .collect();

        let make_adapters = || -> Vec<FlattenedModuleParam> {
            (0..num_layers)
                .map(|l| {
                    let a_vals: Vec<f32> = (0..(rank * dim) as usize)
                        .map(|i| (((l * 13 + i * 5 + 1) % 17) as f32 - 8.0) * 0.05)
                        .collect();
                    let b_vals: Vec<f32> = (0..(dim * rank) as usize)
                        .map(|i| (((l * 11 + i * 3 + 2) % 19) as f32 - 9.0) * 0.05)
                        .collect();
                    let mut m = FlattenedModuleParam::new();
                    m.insert(
                        Rc::from("lora_a"),
                        Array::from_f32_slice(&a_vals, &[rank, dim]),
                    );
                    m.insert(
                        Rc::from("lora_b"),
                        Array::from_f32_slice(&b_vals, &[dim, rank]),
                    );
                    m
                })
                .collect()
        };

        let x = Array::from_f32_slice(&[0.4, -0.7, 0.2, 0.9, -0.3, 0.5, -0.6, 0.1], &[1, 2, dim]);
        let target =
            Array::from_f32_slice(&[1.0, 0.0, -0.5, 0.5, 0.2, -0.8, 0.4, 0.3], &[1, 2, dim]);

        let active = Arc::new(AtomicUsize::new(0));
        let peak_active = Arc::new(AtomicUsize::new(0));
        let source = MockDecoderSource {
            weights: weights.clone(),
            active: Arc::clone(&active),
            peak_active: Arc::clone(&peak_active),
            prefetches: 0,
            pending: None,
        };
        let init_adapters = make_adapters();
        let mut trainer = StreamedLoraTrainer::new(source, init_adapters.clone()).unwrap();

        // Capture exact streamed gradients on step 1 without mutating adapters yet.
        let mut streamed_grads: Vec<Option<FlattenedModuleParam>> = vec![None; num_layers];
        let stats = trainer
            .step(
                &x,
                |h| h.subtract(&target).square().mean(None),
                |layer_idx, _params, grads| {
                    streamed_grads[layer_idx] = Some(grads);
                    Ok(())
                },
            )
            .unwrap();

        assert_eq!(stats.layers_streamed, num_layers);
        assert_eq!(stats.peak_boundary_checkpoints, num_layers);
        assert_eq!(
            peak_active.load(Ordering::SeqCst),
            1,
            "at most 1 frozen layer slab may be resident at any point!"
        );
        assert_eq!(active.load(Ordering::SeqCst), 0, "all frozen slabs dropped");
        assert_eq!(trainer.source().prefetches, 2 * (num_layers - 1));

        // Reference: full-resident standard MLX autodiff across all 4 layers at once.
        let mut flat_init = Vec::with_capacity(num_layers * 2);
        for m in &init_adapters {
            flat_init.push(m["lora_a"].clone());
            flat_init.push(m["lora_b"].clone());
        }
        let (ref_loss, ref_grads) = value_and_grad(
            |args: &[Array]| {
                let mut h = x.clone();
                for l in 0..num_layers {
                    let a = &args[2 * l];
                    let b = &args[2 * l + 1];
                    let proj = h.matmul(&weights[l].t()).add(
                        &h.matmul(&a.t())
                            .matmul(&b.t())
                            .multiply(&Array::from_f32(2.0)),
                    );
                    h = h.add(&pmetal_runtime::compat::nn::silu(&proj));
                }
                h.subtract(&target).square().mean(None)
            },
            &flat_init,
            &[],
        );
        ref_loss.eval();
        assert!((stats.loss - ref_loss.item_f32()).abs() < 1e-5);

        for l in 0..num_layers {
            let sg = streamed_grads[l].as_ref().unwrap();
            for (k_idx, key) in ["lora_a", "lora_b"].iter().enumerate() {
                let got = &sg[*key];
                let want = &ref_grads[2 * l + k_idx];
                let diff = got.subtract(want).abs().max(None);
                diff.eval();
                assert!(
                    diff.item_f32() < 1e-5,
                    "layer {l} {key} grad mismatch: max_diff={}",
                    diff.item_f32()
                );
            }
        }

        // Now run 5 streamed SGD steps and confirm loss strictly decreases!
        let mut losses = Vec::new();
        for _ in 0..5 {
            let st = trainer
                .step(
                    &x,
                    |h| h.subtract(&target).square().mean(None),
                    |_layer_idx, params, grads| {
                        let lr = Array::from_f32(0.1);
                        for (k, g) in grads {
                            let updated = params[&k].subtract(&g.multiply(&lr));
                            updated.eval();
                            params.insert(k, updated);
                        }
                        Ok(())
                    },
                )
                .unwrap();
            losses.push(st.loss);
        }
        assert!(
            losses.last().unwrap() < losses.first().unwrap(),
            "expected loss to decrease across streamed SGD steps: {losses:?}"
        );
    }

    #[test]
    fn decoder_geometry_accepts_rope_parameters_without_rope_type() {
        let dir = tempfile::tempdir().unwrap();
        let base_cfg = serde_json::json!({
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 128,
            "rms_norm_eps": 1e-6,
            "hidden_act": "silu",
            "rope_parameters": {
                "rope_theta": 1000000.0
            }
        });
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_string_pretty(&base_cfg).unwrap(),
        )
        .unwrap();
        let geom = StreamedDecoderGeometry::from_model_dir(dir.path(), 2.0)
            .expect("rope_parameters without rope_type should default to \"default\"");
        assert_eq!(geom.hidden_size, 64);

        let mut scaled_cfg = base_cfg;
        scaled_cfg["rope_parameters"]["rope_type"] = serde_json::json!("linear");
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_string_pretty(&scaled_cfg).unwrap(),
        )
        .unwrap();
        assert!(StreamedDecoderGeometry::from_model_dir(dir.path(), 2.0).is_err());
    }

    #[test]
    fn streamed_step_propagates_forward_error_inside_vjp() {
        struct FailOnSecondSource {
            forwards: std::cell::Cell<usize>,
        }
        impl StreamedLayerSource for FailOnSecondSource {
            type FrozenLayer = std::rc::Rc<std::cell::Cell<usize>>;
            fn num_layers(&self) -> usize {
                1
            }
            fn load_layer(&mut self, _layer_idx: usize) -> Result<Self::FrozenLayer, Exception> {
                let n = self.forwards.get() + 1;
                self.forwards.set(n);
                Ok(std::rc::Rc::new(std::cell::Cell::new(n)))
            }
            fn forward_layer(
                frozen: &Self::FrozenLayer,
                _adapters: &FlattenedModuleParam,
                hidden: &Array,
            ) -> Result<Array, Exception> {
                if frozen.get() >= 2 {
                    return Err(Exception::custom("simulated vjp layer failure"));
                }
                Ok(hidden.clone())
            }
        }

        let x = Array::from_f32_slice(&[1.0, 2.0], &[1, 2, 1]);
        let mut adapters = FlattenedModuleParam::new();
        adapters.insert(Rc::from("lora_a"), Array::from_f32_slice(&[1.0], &[1, 1]));
        let mut trainer = StreamedLoraTrainer::new(
            FailOnSecondSource {
                forwards: std::cell::Cell::new(0),
            },
            vec![adapters],
        )
        .unwrap();
        let err = trainer
            .step(
                &x,
                |h| h.square().mean(None),
                |_idx, _params, _grads| Ok(()),
            )
            .expect_err("VJP forward error must propagate as Err instead of panicking");
        assert!(
            err.to_string().contains("simulated vjp layer failure"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn streamed_step_stops_at_boundary_when_watchdog_trips() {
        use crate::memory_watchdog::{
            MemoryWatchdog, MemoryWatchdogConfig, PRESSURE_CRITICAL, SystemMemoryProbe,
            SystemMemorySample,
        };
        struct CriticalProbe;
        impl SystemMemoryProbe for CriticalProbe {
            fn sample(&self) -> Option<SystemMemorySample> {
                Some(SystemMemorySample {
                    swap_used_bytes: 0,
                    pressure_level: PRESSURE_CRITICAL,
                    boot_free_bytes: 100 * (1u64 << 30),
                })
            }
        }
        struct SingleLayerSource {
            loads: usize,
        }
        impl StreamedLayerSource for SingleLayerSource {
            type FrozenLayer = ();
            fn num_layers(&self) -> usize {
                1
            }
            fn load_layer(&mut self, _layer_idx: usize) -> Result<(), Exception> {
                self.loads += 1;
                Ok(())
            }
            fn forward_layer(
                _frozen: &(),
                _adapters: &FlattenedModuleParam,
                hidden: &Array,
            ) -> Result<Array, Exception> {
                Ok(hidden.clone())
            }
        }

        let wd = Arc::new(MemoryWatchdog::start_with_probe(
            MemoryWatchdogConfig {
                enabled: true,
                poll_interval: std::time::Duration::from_millis(10),
                swap_spill_bytes: 100,
                swap_stop_bytes: 500,
                boot_free_floor_bytes: 1000,
                stop_on_critical_pressure: true,
            },
            Arc::new(CriticalProbe),
        ));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while !wd.is_tripped() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(wd.is_tripped());

        let x = Array::from_f32_slice(&[1.0], &[1, 1, 1]);
        let mut trainer = StreamedLoraTrainer::new(
            SingleLayerSource { loads: 0 },
            vec![FlattenedModuleParam::new()],
        )
        .unwrap()
        .with_watchdog(wd);
        let err = trainer
            .step(&x, |h| h.square().mean(None), |_i, _p, _g| Ok(()))
            .expect_err("tripped watchdog must halt before loading layers");
        assert!(err.to_string().contains("memory watchdog tripped"));
        assert_eq!(trainer.source().loads, 0);
    }
}
