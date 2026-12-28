//! Real multi-Mac pipeline-parallel and hybrid JACCL-TP × PP stage executor.
//!
//! Wraps a [`DynamicModel`] layer slice inside a dedicated [`ModelThread`] so
//! all MLX arrays, lazy graphs, and KV/Mamba caches live on a single thread
//! while implementing [`PipelineStageExecutor`] for async network transport.

use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;

use pmetal_cache::kv_cache::{KVCache, MambaCache};
use pmetal_distributed::activation_transport::DtypeTag;
use pmetal_distributed::pipeline::{PipelineStageConfig, PipelineStageExecutor};
use pmetal_distributed::tensor_parallel::plan::build_plan;
use pmetal_distributed::{
    ActivationMessage, DistributedError, DistributedResult, PIPELINE_RESET_NONCE, ReduceOp,
};
use pmetal_models::DynamicModel;
use pmetal_models::dispatcher::DynamicModelLoadOptions;
use pmetal_models::model_thread::{ModelThread, ModelThreadStartError};
use pmetal_runtime::compat::{Array, Dtype, Exception};
use pmetal_runtime::distributed::Group;

/// Configuration for loading a single pipeline-parallel (and optionally
/// intra-clique tensor-parallel) model stage.
#[derive(Clone)]
pub struct StageLoadConfig {
    /// Local checkpoint directory containing `config.json` and `.safetensors`.
    pub model_dir: PathBuf,
    /// Pipeline stage descriptor (layer range, `is_first`, `is_last`, wire dtype).
    pub stage_config: PipelineStageConfig,
    /// Maximum sequence length reserved in this stage's owned KV cache slots.
    pub max_seq_len: usize,
    /// Keep pre-quantized checkpoint weights packed when loading.
    pub keep_quantized: bool,
    /// Intra-stage Tensor Parallel clique size (`1` for pure PP).
    pub tp_group_size: usize,
    /// Optional pre-initialized MLX distributed group for intra-clique TP.
    /// When `None` and `tp_group_size > 1`, `Group::init(true)` is called.
    pub tp_group: Option<Arc<Group>>,
}

impl std::fmt::Debug for StageLoadConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StageLoadConfig")
            .field("model_dir", &self.model_dir)
            .field("stage_config", &self.stage_config)
            .field("max_seq_len", &self.max_seq_len)
            .field("keep_quantized", &self.keep_quantized)
            .field("tp_group_size", &self.tp_group_size)
            .field("has_tp_group", &self.tp_group.is_some())
            .finish()
    }
}

struct StageModelState {
    model: DynamicModel,
    cache: KVCache,
    mamba_cache: Option<MambaCache>,
    layer_range: Range<usize>,
    is_first: bool,
    is_last: bool,
    wire_dtype: DtypeTag,
    compute_dtype: Dtype,
    tp_group: Option<Arc<Group>>,
}

/// Metadata extracted from a checkpoint's `config.json`.
#[derive(Debug, Clone)]
pub struct CheckpointStageMeta {
    pub arch_name: String,
    pub num_layers: usize,
    pub vocab_size: u32,
    pub text_config: serde_json::Value,
}

/// Read architecture name, layer count, and vocab size from `config.json`.
pub fn read_checkpoint_stage_meta(
    model_dir: &std::path::Path,
) -> DistributedResult<CheckpointStageMeta> {
    let config_path = model_dir.join("config.json");
    let text = std::fs::read_to_string(&config_path).map_err(|e| {
        DistributedError::Config(format!("failed to read {}: {e}", config_path.display()))
    })?;
    let root: serde_json::Value = serde_json::from_str(&text).map_err(|e| {
        DistributedError::Config(format!("invalid JSON in {}: {e}", config_path.display()))
    })?;
    let text_config = root
        .get("text_config")
        .cloned()
        .unwrap_or_else(|| root.clone());
    let arch_name = root
        .get("architectures")
        .and_then(|a| a.as_array())
        .and_then(|a| a.first())
        .and_then(|v| v.as_str())
        .or_else(|| text_config.get("model_type").and_then(|v| v.as_str()))
        .or_else(|| root.get("model_type").and_then(|v| v.as_str()))
        .unwrap_or("llama")
        .to_string();
    let num_layers = text_config
        .get("num_hidden_layers")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| {
            DistributedError::Config(format!(
                "missing `num_hidden_layers` in {}",
                config_path.display()
            ))
        })? as usize;
    let vocab_size = text_config
        .get("vocab_size")
        .and_then(|v| v.as_u64())
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| {
            DistributedError::Config(format!("missing `vocab_size` in {}", config_path.display()))
        })?;
    Ok(CheckpointStageMeta {
        arch_name,
        num_layers,
        vocab_size,
        text_config,
    })
}

/// Encode prompt token IDs as a `[1, seq_len]` `Uint32` [`ActivationMessage`]
/// for feeding into stage 0 of a pipeline using [`DynamicModelStageExecutor`].
pub fn encode_prompt_tokens(token_ids: &[u32], nonce: u64) -> ActivationMessage {
    let mut data = Vec::with_capacity(token_ids.len() * 4);
    for &id in token_ids {
        data.extend_from_slice(&id.to_le_bytes());
    }
    ActivationMessage {
        nonce,
        layer_id: 0,
        shape: vec![1, token_ids.len() as u32],
        dtype: DtypeTag::Uint32,
        data,
    }
}

/// Layer-sharded [`DynamicModel`] executor backed by a dedicated [`ModelThread`].
pub struct DynamicModelStageExecutor {
    stage_config: PipelineStageConfig,
    thread: ModelThread<StageModelState>,
    vocab_size: u32,
    total_layers: usize,
    compute_dtype: Dtype,
}

impl DynamicModelStageExecutor {
    /// Load only `cfg.stage_config.layer_range` (plus embeddings on stage 0 and
    /// final norm/head on the last stage) onto a dedicated model thread.
    ///
    /// When `cfg.tp_group_size > 1`, constructs a tensor-parallel sharding plan
    /// via [`build_plan`] and applies it transactionally via
    /// [`DynamicModel::apply_sharding_plan`].
    pub fn load(cfg: StageLoadConfig) -> DistributedResult<Self> {
        let meta = read_checkpoint_stage_meta(&cfg.model_dir)?;
        let stage_config = cfg.stage_config.clone();
        let layer_range = stage_config.layer_range.clone();
        if layer_range.start > layer_range.end || layer_range.end > meta.num_layers {
            return Err(DistributedError::Config(format!(
                "stage layer_range {:?} out of bounds for {}-layer checkpoint",
                layer_range, meta.num_layers
            )));
        }

        let tp_plan = if cfg.tp_group_size > 1 {
            Some(
                build_plan(&meta.arch_name, &meta.text_config, cfg.tp_group_size)
                    .map_err(|e| DistributedError::Config(format!("build_plan failed: {e}")))?,
            )
        } else {
            None
        };

        let (dtype_tx, dtype_rx) = std::sync::mpsc::sync_channel::<Dtype>(1);
        let init_stage_cfg = stage_config.clone();
        let model_dir = cfg.model_dir.clone();
        let max_seq_len = cfg.max_seq_len.max(1);
        let keep_quantized = cfg.keep_quantized;
        let tp_group_size = cfg.tp_group_size;
        let provided_tp_group = cfg.tp_group.clone();

        let thread = ModelThread::spawn("pmetal-pp-stage", move || {
            let load_opts = DynamicModelLoadOptions {
                keep_quantized,
                ..DynamicModelLoadOptions::default()
            };
            let mut model = DynamicModel::load_layer_range(
                &model_dir,
                init_stage_cfg.layer_range.clone(),
                init_stage_cfg.is_first,
                init_stage_cfg.is_last,
                load_opts,
            )
            .map_err(|e| format!("load_layer_range failed: {e}"))?;

            let tp_group = if let Some(plan) = tp_plan {
                let group = match provided_tp_group {
                    Some(g) => g,
                    None => Arc::new(
                        Group::init(true)
                            .map_err(|e| format!("JACCL TP Group::init(true) failed: {e}"))?,
                    ),
                };
                if (group.size().max(1) as usize) != tp_group_size {
                    return Err(format!(
                        "TP group size mismatch: expected {tp_group_size}, got {}",
                        group.size()
                    ));
                }
                model
                    .apply_sharding_plan(&plan, Arc::clone(&group))
                    .map_err(|e| format!("apply_sharding_plan failed: {e}"))?;
                Some(group)
            } else {
                None
            };

            let base_cache = model.decode_cache_config(max_seq_len);
            let owned = init_stage_cfg.layer_range.clone();
            let base_for_shapes = base_cache.clone();
            // Zero-head descriptors for non-owned layers keep per-stage cache
            // metadata and compressed-cache allocations proportional to this
            // stage's layer slice rather than the full model depth.
            let stage_cache_cfg = base_cache.with_layer_shapes(move |layer| {
                if owned.contains(&layer) {
                    base_for_shapes.layer_shape(layer)
                } else {
                    (0, base_for_shapes.head_dim, base_for_shapes.value_head_dim)
                }
            });
            let cache = KVCache::new(stage_cache_cfg);
            let mamba_cache = model.create_mamba_cache();
            let compute_dtype = model.compute_dtype();
            let _ = dtype_tx.send(compute_dtype);

            Ok::<StageModelState, String>(StageModelState {
                model,
                cache,
                mamba_cache,
                layer_range: init_stage_cfg.layer_range,
                is_first: init_stage_cfg.is_first,
                is_last: init_stage_cfg.is_last,
                wire_dtype: init_stage_cfg.wire_dtype,
                compute_dtype,
                tp_group,
            })
        })
        .map_err(|e| match e {
            ModelThreadStartError::Init(msg) => DistributedError::Protocol(msg),
            other => DistributedError::Protocol(other.to_string()),
        })?;

        let compute_dtype = dtype_rx
            .recv()
            .map_err(|_| DistributedError::Protocol("model thread exited during load".into()))?;

        Ok(Self {
            stage_config,
            thread,
            vocab_size: meta.vocab_size,
            total_layers: meta.num_layers,
            compute_dtype,
        })
    }

    /// Vocabulary size declared in the checkpoint's `config.json`.
    pub fn vocab_size(&self) -> u32 {
        self.vocab_size
    }

    /// Total number of decoder layers declared in the checkpoint's `config.json`.
    pub fn total_layers(&self) -> usize {
        self.total_layers
    }

    /// Native compute dtype reported by the loaded [`DynamicModel`].
    pub fn compute_dtype(&self) -> Dtype {
        self.compute_dtype
    }
}

fn dtype_tag_to_mlx(tag: DtypeTag) -> DistributedResult<Dtype> {
    match tag {
        DtypeTag::Float32 => Ok(Dtype::Float32),
        DtypeTag::Float16 => Ok(Dtype::Float16),
        DtypeTag::BFloat16 => Ok(Dtype::Bfloat16),
        DtypeTag::Uint32 => Err(DistributedError::Protocol(
            "cannot convert Uint32 dtype tag to floating-point MLX dtype".into(),
        )),
        other => Err(DistributedError::Protocol(format!(
            "unsupported activation dtype tag: {other:?}"
        ))),
    }
}

fn decode_token_ids_array(msg: &ActivationMessage) -> Result<Array, Exception> {
    if msg.dtype != DtypeTag::Uint32 {
        return Err(Exception::custom(format!(
            "first pipeline stage expects Uint32 token IDs, got {:?}",
            msg.dtype
        )));
    }
    if !msg.data.len().is_multiple_of(4) {
        return Err(Exception::custom(format!(
            "token payload byte length {} is not a multiple of 4",
            msg.data.len()
        )));
    }
    let ids: Vec<i32> = msg
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| u32::from_le_bytes(*chunk) as i32)
        .collect();
    let shape: Vec<i32> = match msg.shape.as_slice() {
        [len] => vec![1, *len as i32],
        [b, len] => vec![*b as i32, *len as i32],
        other => {
            return Err(Exception::custom(format!(
                "invalid token ID tensor shape {other:?} (expected [seq] or [batch, seq])"
            )));
        }
    };
    let expected: usize = shape
        .iter()
        .try_fold(1usize, |acc, &d| {
            if d < 0 {
                None
            } else {
                acc.checked_mul(d as usize)
            }
        })
        .ok_or_else(|| Exception::custom(format!("invalid token shape {shape:?}")))?;
    if expected != ids.len() {
        return Err(Exception::custom(format!(
            "token payload length {} does not match shape {shape:?}",
            ids.len()
        )));
    }
    Ok(Array::from_i32_slice_shaped(&ids, &shape))
}

fn decode_hidden_array(msg: &ActivationMessage, compute_dtype: Dtype) -> Result<Array, Exception> {
    msg.validate_payload()
        .map_err(|e| Exception::custom(e.to_string()))?;
    let shape: Vec<i32> = msg.shape.iter().map(|&d| d as i32).collect();
    let values: Vec<f32> = match msg.dtype {
        DtypeTag::Float32 => msg
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        DtypeTag::Float16 => msg
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::f16::from_le_bytes(*c).to_f32())
            .collect(),
        DtypeTag::BFloat16 => msg
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_le_bytes(*c).to_f32())
            .collect(),
        DtypeTag::Uint32 => {
            return Err(Exception::custom(
                "non-first pipeline stage received Uint32 token IDs instead of hidden states",
            ));
        }
        other => {
            return Err(Exception::custom(format!(
                "unsupported activation dtype tag: {other:?}"
            )));
        }
    };
    let arr = Array::from_f32_slice(&values, &shape);
    if compute_dtype == Dtype::Float32 {
        Ok(arr)
    } else {
        Ok(arr.as_dtype(compute_dtype))
    }
}

fn encode_array_message(
    arr: &Array,
    target_tag: DtypeTag,
    layer_id: u32,
    nonce: u64,
) -> Result<ActivationMessage, Exception> {
    let target_dtype =
        dtype_tag_to_mlx(target_tag).map_err(|e| Exception::custom(e.to_string()))?;
    let typed = if arr.dtype() == target_dtype {
        arr.clone()
    } else {
        arr.as_dtype(target_dtype)
    };
    typed.eval();

    let shape: Vec<u32> = typed.shape().iter().map(|&d| d as u32).collect();
    let expected_bytes = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
        .and_then(|elems| elems.checked_mul(target_tag.element_size()))
        .ok_or_else(|| Exception::custom("output activation byte size overflow"))?;

    let contiguous = if typed.external_buffer_view().is_some() {
        typed
    } else {
        let c = typed.reshape(&[-1]);
        c.eval();
        c
    };
    let view = contiguous
        .external_buffer_view()
        .ok_or_else(|| Exception::custom("evaluated contiguous tensor lacks ExternalBufferView"))?;
    if view.nbytes != expected_bytes {
        return Err(Exception::custom(format!(
            "ExternalBufferView byte length {} != expected {} for shape {shape:?} ({target_tag:?})",
            view.nbytes, expected_bytes
        )));
    }
    // SAFETY: `contiguous` is alive on the current thread, fully evaluated,
    // row-contiguous, and no GPU command mutates it during this copy.
    #[allow(unsafe_code)]
    let data = unsafe { view.as_bytes() }.to_vec();
    Ok(ActivationMessage {
        nonce,
        layer_id,
        shape,
        dtype: target_tag,
        data,
    })
}

fn run_stage_forward(
    state: &mut StageModelState,
    initial_hidden: Array,
    nonce: u64,
) -> Result<ActivationMessage, Exception> {
    let hidden = state.model.forward_layer_range(
        &initial_hidden,
        state.layer_range.clone(),
        None,
        Some(&mut state.cache),
        None,
    )?;
    let last_layer = state.layer_range.end.saturating_sub(1) as u32;
    if state.is_last {
        let logits = state.model.apply_final_norm_and_head(&hidden)?;
        // `HybridJacclPpOrchestrator` samples fp32 logits on the last stage.
        encode_array_message(&logits, DtypeTag::Float32, last_layer, nonce)
    } else {
        encode_array_message(&hidden, state.wire_dtype, last_layer, nonce)
    }
}

fn reset_state_caches(state: &mut StageModelState) {
    state.cache.reset();
    if let Some(mamba) = state.mamba_cache.as_mut() {
        mamba.reset();
    }
}

impl PipelineStageExecutor for DynamicModelStageExecutor {
    fn stage_config(&self) -> &PipelineStageConfig {
        &self.stage_config
    }

    fn forward_stage<'life0, 'life1, 'async_trait>(
        &'life0 mut self,
        activation: &'life1 ActivationMessage,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<Output = DistributedResult<ActivationMessage>>
                + Send
                + 'async_trait,
        >,
    >
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        let msg = activation.clone();
        let thread = self.thread.clone();
        Box::pin(async move {
            let result = thread
                .call(move |state| {
                    if msg.nonce == PIPELINE_RESET_NONCE {
                        reset_state_caches(state);
                        return Ok(pmetal_distributed::pipeline_reset_message());
                    }
                    let hidden = if state.is_first {
                        let input_ids = decode_token_ids_array(&msg)?;
                        state.model.embed_tokens(&input_ids)?
                    } else {
                        decode_hidden_array(&msg, state.compute_dtype)?
                    };
                    run_stage_forward(state, hidden, msg.nonce)
                })
                .map_err(|e| DistributedError::Protocol(e.to_string()))?;
            result.map_err(|e| DistributedError::Protocol(e.to_string()))
        })
    }

    fn forward_next_token<'life0, 'async_trait>(
        &'life0 mut self,
        token_id: u32,
        nonce: u64,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<Output = DistributedResult<ActivationMessage>>
                + Send
                + 'async_trait,
        >,
    >
    where
        'life0: 'async_trait,
        Self: 'async_trait,
    {
        let thread = self.thread.clone();
        Box::pin(async move {
            let result = thread
                .call(move |state| {
                    if !state.is_first {
                        return Err(Exception::custom(
                            "forward_next_token called on non-first pipeline stage",
                        ));
                    }
                    let input_ids = Array::from_i32_slice_shaped(&[token_id as i32], &[1, 1]);
                    let hidden = state.model.embed_tokens(&input_ids)?;
                    run_stage_forward(state, hidden, nonce)
                })
                .map_err(|e| DistributedError::Protocol(e.to_string()))?;
            result.map_err(|e| DistributedError::Protocol(e.to_string()))
        })
    }

    fn all_reduce_tp<'life0, 'life1, 'async_trait>(
        &'life0 mut self,
        tensor: &'life1 mut [f32],
        op: ReduceOp,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = DistributedResult<()>> + Send + 'async_trait>,
    >
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        let values = tensor.to_vec();
        let thread = self.thread.clone();
        Box::pin(async move {
            let reduced = thread
                .call(move |state| {
                    let Some(group) = state.tp_group.as_ref() else {
                        return Ok(values);
                    };
                    if group.size() <= 1 || values.is_empty() {
                        return Ok(values);
                    }
                    let len = values.len() as i32;
                    let input = Array::from_f32_slice(&values, &[len]);
                    let mut summed = pmetal_runtime::distributed::all_sum(&input, Some(group))
                        .map_err(|e| format!("JACCL TP all_sum failed: {e}"))?;
                    if matches!(op, ReduceOp::Mean) {
                        summed = summed.mul_scalar(1.0 / group.size() as f32);
                    }
                    summed.eval();
                    let view = summed
                        .external_buffer_view()
                        .ok_or_else(|| "reduced TP tensor lacks ExternalBufferView".to_string())?;
                    // SAFETY: `summed` is alive and evaluated on the owning thread.
                    #[allow(unsafe_code)]
                    let bytes = unsafe { view.as_bytes() };
                    Ok::<Vec<f32>, String>(
                        bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|c| f32::from_le_bytes(*c))
                            .collect(),
                    )
                })
                .map_err(|e| DistributedError::Protocol(e.to_string()))?
                .map_err(DistributedError::Protocol)?;
            if reduced.len() == tensor.len() {
                tensor.copy_from_slice(&reduced);
            }
            Ok(())
        })
    }

    fn reset_kv_cache(&mut self) {
        let _ = self.thread.call(reset_state_caches);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_distributed::activation_codec::ActivationCodec;
    use pmetal_distributed::pipeline::{HybridJacclPpConfig, HybridJacclPpOrchestrator};
    use pmetal_distributed::pipeline_harness::{PipelineHarness, PipelineHarnessConfig};
    use pmetal_distributed::topology::NodeProfile;
    use pmetal_models::architectures::llama::{LlamaConfig, LlamaForCausalLM};
    use pmetal_runtime::compat::ModuleParametersExt;
    use std::net::SocketAddr;

    fn pick_free_port() -> u16 {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.local_addr().unwrap().port()
    }

    fn build_synthetic_llama_checkpoint(dir: &std::path::Path) -> LlamaConfig {
        let cfg = LlamaConfig {
            model_type: "llama".to_string(),
            vocab_size: 64,
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 4,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(8),
            max_position_embeddings: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            rope_scaling: None,
            rope_parameters: None,
            hidden_act: "silu".to_string(),
            tie_word_embeddings: false,
        };
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_string(&cfg).unwrap(),
        )
        .unwrap();
        let model = DynamicModel::Llama(LlamaForCausalLM::new(cfg.clone()).unwrap());
        let flat = model.flatten_params();
        let entries: Vec<(&str, &Array)> = flat.iter().map(|(k, v)| (k.as_ref(), v)).collect();
        Array::save_safetensors(dir.join("model.safetensors").to_str().unwrap(), &entries).unwrap();
        cfg
    }

    fn greedy_unsharded(
        model_dir: &std::path::Path,
        prompt: &[u32],
        max_tokens: usize,
    ) -> Vec<u32> {
        let mut model = DynamicModel::load(model_dir).unwrap();
        let mut cache = model.create_cache(prompt.len() + max_tokens + 8);
        let input_i32: Vec<i32> = prompt.iter().map(|&id| id as i32).collect();
        let mut logits = model
            .forward_with_cache(
                &Array::from_i32_slice_shaped(&input_i32, &[1, prompt.len() as i32]),
                None,
                Some(&mut cache),
            )
            .unwrap();
        let mut out = Vec::with_capacity(max_tokens);
        for step in 0..max_tokens {
            logits.eval();
            let shape = logits.shape();
            let seq_len = shape[1] as usize;
            let vocab = shape[2] as usize;
            let view = logits.external_buffer_view().unwrap();
            // SAFETY: `logits` is alive and evaluated on the test thread.
            #[allow(unsafe_code)]
            let bytes = unsafe { view.as_bytes() };
            let start = (seq_len - 1) * vocab * 4;
            let last = &bytes[start..start + vocab * 4];
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (i, chunk) in last.as_chunks::<4>().0.iter().enumerate() {
                let v = f32::from_le_bytes(*chunk);
                if v > best_val {
                    best_val = v;
                    best_id = i as u32;
                }
            }
            out.push(best_id);
            if step + 1 >= max_tokens {
                break;
            }
            logits = model
                .forward_with_cache(
                    &Array::from_i32_slice_shaped(&[best_id as i32], &[1, 1]),
                    None,
                    Some(&mut cache),
                )
                .unwrap();
        }
        out
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn two_stage_loopback_matches_unsharded_dynamic_model_token_for_token() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = build_synthetic_llama_checkpoint(dir.path());
        let prompt1 = [1u32, 7, 13, 21];
        let prompt2 = [5u32, 9, 2];
        let max_tokens = 8usize;

        let expected1 = greedy_unsharded(dir.path(), &prompt1, max_tokens);
        let expected2 = greedy_unsharded(dir.path(), &prompt2, max_tokens);

        let port0 = pick_free_port();
        let port1 = pick_free_port();
        let result_port = pick_free_port();
        let peer_addrs: Vec<Vec<SocketAddr>> = vec![
            vec![SocketAddr::from(([127, 0, 0, 1], port0))],
            vec![SocketAddr::from(([127, 0, 0, 1], port1))],
        ];
        // Equal RAM profiles split 4 layers evenly: stage 0 = 0..2, stage 1 = 2..4.
        let mut profile = NodeProfile::default();
        profile.total_ram = 16 * (1u64 << 30);
        profile.available_ram = 16 * (1u64 << 30);
        let profiles = vec![profile.clone(), profile];

        let harness_cfg = PipelineHarnessConfig {
            num_layers: cfg.num_hidden_layers as usize,
            activation_port: port0,
            result_port,
            wire_dtype: DtypeTag::Float32,
            codec: ActivationCodec::None,
            connection_timeout_ms: 10_000,
            max_retries: 50,
            secret: None,
            allow_plaintext: true,
        };

        let (h0, h1) = tokio::try_join!(
            PipelineHarness::start_explicit(
                peer_addrs.clone(),
                profiles.clone(),
                0,
                harness_cfg.clone()
            ),
            PipelineHarness::start_explicit(peer_addrs, profiles, 1, harness_cfg),
        )
        .unwrap();
        assert_eq!(h0.plan.layer_range(), 0..2);
        assert_eq!(h1.plan.layer_range(), 2..4);

        let exec0 = DynamicModelStageExecutor::load(StageLoadConfig {
            model_dir: dir.path().to_path_buf(),
            stage_config: h0.plan.local_stage().clone(),
            max_seq_len: 64,
            keep_quantized: false,
            tp_group_size: 1,
            tp_group: None,
        })
        .unwrap();
        let exec1 = DynamicModelStageExecutor::load(StageLoadConfig {
            model_dir: dir.path().to_path_buf(),
            stage_config: h1.plan.local_stage().clone(),
            max_seq_len: 64,
            keep_quantized: false,
            tp_group_size: 1,
            tp_group: None,
        })
        .unwrap();

        let pp_cfg0 = HybridJacclPpConfig::new(
            h0.plan.local_stage().clone(),
            0,
            1,
            0,
            2,
            max_tokens,
            vec![],
            cfg.vocab_size as u32,
        )
        .unwrap();
        let pp_cfg1 = HybridJacclPpConfig::new(
            h1.plan.local_stage().clone(),
            0,
            1,
            1,
            2,
            max_tokens,
            vec![],
            cfg.vocab_size as u32,
        )
        .unwrap();

        let mut orch0 = HybridJacclPpOrchestrator::new(pp_cfg0, h0.stage, exec0);
        let mut orch1 = HybridJacclPpOrchestrator::new(pp_cfg1, h1.stage, exec1);

        let worker = tokio::spawn(async move {
            orch1.run_worker_loop().await.unwrap();
        });

        let mut streamed1 = Vec::new();
        let got1 = orch0
            .run_prompt_streaming(encode_prompt_tokens(&prompt1, 1), |tok| {
                streamed1.push(tok);
            })
            .await
            .unwrap();
        assert_eq!(got1, expected1, "prompt 1 token mismatch vs unsharded");
        assert_eq!(streamed1, expected1);

        // Second prompt on the same live worker loop must reset KV caches via PIPELINE_RESET_NONCE.
        let mut streamed2 = Vec::new();
        let got2 = orch0
            .run_prompt_streaming(encode_prompt_tokens(&prompt2, 2), |tok| {
                streamed2.push(tok);
            })
            .await
            .unwrap();
        assert_eq!(got2, expected2, "prompt 2 token mismatch after KV reset");
        assert_eq!(streamed2, expected2);

        drop(orch0);
        worker.await.unwrap();
    }
}
