//! `Model`: a model kept loaded for repeated generation.
//!
//! A model's arrays belong to the thread that built them (MLX streams are
//! per-thread) and `DynamicModel` is not `Send`. So the model lives on a
//! thread of its own (`ModelThread`): it is built there, every generation runs
//! there, and it is dropped there. A `Model` handle is the channel to that
//! thread, which makes it `Send + Sync`: any Python thread may call it (one
//! generation at a time runs), and the GIL is released while it works, so a
//! generation does not stop the rest of the program.
//!
//! Call `model.close()` (or use `with Model.load(...) as model:`) to release
//! the model thread and unified memory deterministically. Ctrl-C ends a
//! generation at its next token and raises `KeyboardInterrupt`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use pmetal_data::Tokenizer;
use pmetal_lib::cache::kv_cache::{CacheMode, KVCache, KVCacheConfig, MambaCache};
use pmetal_lib::cache::prefix_cache::PrefixCache;
use pmetal_lib::lora::peft::{ADAPTER_CONFIG, lora_config_from_peft};
use pmetal_lib::lora::{DynamicLoraModel, TrainableModel};
use pmetal_models::dispatcher::DynamicModelLoadOptions;
use pmetal_models::generation::{
    decode_pipelined, generate_cached_async_streaming, run_cached_prefill_chunks_at,
};
use pmetal_models::model_thread::{ModelThread, ModelThreadStartError};
use pmetal_models::{DynamicModel, GenerationConfig, IsqMode, apply_isq};
use pmetal_runtime::compat::Exception;
use pmetal_runtime::compat::ops::select_axis;
use pmetal_runtime::decode::last_token_logits;
use pyo3::exceptions::{PyStopAsyncIteration, PyValueError};
use pyo3::panic::PanicException;
use pyo3::prelude::*;

use crate::config::{PyGenerationConfig, PyModelArchitecture};
use crate::error::{
    backend_err, config_err, file_not_found_err, model_load_err, tokenizer_err,
    unsupported_architecture_err,
};
use crate::hub::{HubArgs, resolve_model};
use crate::runtime::{
    Inbox, call_interruptible, inbox, recv_interruptible, resolve_future, runtime,
};
use crate::tokenizer::PyTokenizer;

/// What the model thread sends back from a generation.
pub(crate) enum Event {
    /// One token, as it is generated (streaming only).
    Token(u32),
    /// The end, with all the tokens when they were not streamed.
    Done(Result<Vec<u32>, String>),
}

/// Unread tokens a stream lets the model thread get ahead by.
const STREAM_LEAD: usize = 64;

/// How often a contending reader thread checks for Ctrl-C.
const LOCK_POLL: Duration = Duration::from_millis(50);

/// Default number of cached prefixes when `prefix_cache=True`.
const DEFAULT_PREFIX_CACHE_ENTRIES: usize = 32;

/// Number of tokens retained before attempting sliding-window compaction.
const COMPACT_TOKEN_THRESHOLD: usize = 16;

fn thread_gone() -> PyErr {
    PanicException::new_err(
        "the model's thread failed while generating (see the log); reload the model",
    )
}

fn closed_err() -> PyErr {
    PyValueError::new_err("model is closed")
}

/// Either a plain `DynamicModel` or a merged `DynamicLoraModel`.
enum LoadedModel {
    Base(Box<DynamicModel>),
    Lora(Box<DynamicLoraModel>),
}

impl LoadedModel {
    fn architecture(&self) -> pmetal_models::ModelArchitecture {
        match self {
            Self::Base(m) => m.architecture(),
            Self::Lora(m) => m.architecture(),
        }
    }

    fn base_cache_config(&self, max_seq_len: usize) -> KVCacheConfig {
        match self {
            Self::Base(m) => m.decode_cache_config(max_seq_len),
            Self::Lora(m) => m
                .create_inference_kv_cache(max_seq_len)
                .map_or_else(|| KVCacheConfig::new(0, 0, 0, 0), |c| c.config().clone()),
        }
    }

    fn create_mamba_cache(&self) -> Option<MambaCache> {
        match self {
            Self::Base(m) => m.create_mamba_cache(),
            Self::Lora(m) => m.create_mamba_cache(),
        }
    }

    fn forward_last(
        &mut self,
        input: &pmetal_runtime::compat::Array,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<pmetal_runtime::compat::Array, Exception> {
        match self {
            Self::Base(m) => m.forward_with_hybrid_cache_last(input, None, kv_cache, mamba_cache),
            Self::Lora(m) => m
                .forward_with_hybrid_cache_last(input, None, kv_cache, mamba_cache)
                .map_err(|e| Exception::custom(e.to_string())),
        }
    }
}

/// Default fallback context length for prefix-cache KV sizing when
/// `config.json` does not declare `max_position_embeddings`.
const DEFAULT_PREFIX_CACHE_MAX_SEQ_LEN: usize = 32_768;

/// Read the model's declared context window from `config.json`, checking both
/// top-level and multimodal `text_config.max_position_embeddings`.
fn model_config_max_seq_len(model_path: &Path) -> usize {
    std::fs::read_to_string(model_path.join("config.json"))
        .ok()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        .and_then(|val| {
            val.get("max_position_embeddings")
                .or_else(|| val.get("text_config")?.get("max_position_embeddings"))
                .and_then(serde_json::Value::as_u64)
        })
        .map(|n| n as usize)
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_PREFIX_CACHE_MAX_SEQ_LEN)
}

/// All mutable state living exclusively on the model thread.
struct ModelState {
    model: LoadedModel,
    cache_mode: CacheMode,
    prefix_cache: Option<PrefixCache>,
    prefix_cache_max_seq_len: usize,
}

fn validate_kv_bits(name: &str, bits: u8) -> Result<u8, String> {
    if matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) {
        Ok(bits)
    } else {
        Err(format!(
            "{name} must be one of 2, 3, 4, 5, 6, or 8, got {bits}"
        ))
    }
}

fn resolve_cache_mode(
    kv_quant: Option<u8>,
    kv_k_bits: Option<u8>,
    kv_v_bits: Option<u8>,
    kv_group_size: Option<usize>,
) -> Result<CacheMode, String> {
    let group_size = kv_group_size.unwrap_or(64);
    if group_size == 0 {
        return Err("kv_group_size must be at least 1".to_string());
    }
    if kv_k_bits.is_some() || kv_v_bits.is_some() {
        let fallback = match kv_quant {
            Some(0) | None => 8,
            Some(b) => validate_kv_bits("kv_quant", b)?,
        };
        let key_bits = kv_k_bits.map_or(Ok(fallback), |b| validate_kv_bits("kv_k_bits", b))?;
        let value_bits = kv_v_bits.map_or(Ok(fallback), |b| validate_kv_bits("kv_v_bits", b))?;
        return Ok(CacheMode::AsymmetricQuantized {
            key_bits,
            value_bits,
            group_size,
        });
    }
    match kv_quant {
        None | Some(0) => Ok(CacheMode::Standard),
        Some(bits) => Ok(CacheMode::Quantized {
            bits: validate_kv_bits("kv_quant", bits)?,
            group_size,
        }),
    }
}

fn load_lora_config(lora_path: &Path) -> Result<pmetal_core::LoraConfig, String> {
    let dir = if lora_path.is_file() {
        lora_path.parent().unwrap_or(lora_path)
    } else {
        lora_path
    };
    let config_file = dir.join(ADAPTER_CONFIG);
    let Ok(text) = std::fs::read_to_string(config_file) else {
        return Ok(pmetal_core::LoraConfig::default());
    };
    let value: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("adapter_config.json: {e}"))?;
    lora_config_from_peft(&value).map_err(|e| e.to_string())
}

fn generate_with_state(
    state: &mut ModelState,
    ids: &[u32],
    config: GenerationConfig,
    mut on_token: impl FnMut(u32) -> bool,
) -> Result<(), String> {
    let needed = ids.len() + config.max_new_tokens + 64;
    let mut mamba = state.model.create_mamba_cache();
    let use_prefix_cache = state.prefix_cache.is_some()
        && mamba.is_none()
        && ids.len() > 1
        && needed <= state.prefix_cache_max_seq_len;
    // Keep `KVCacheConfig.max_seq_len` fixed across requests within the model's
    // context window so varying `max_new_tokens` does not cause false misses or
    // `KVCacheConfig` mismatch errors (`PartialEq` includes `max_seq_len`).
    let max_seq_len = if use_prefix_cache {
        state.prefix_cache_max_seq_len
    } else {
        needed
    };
    let base_cfg = state.model.base_cache_config(max_seq_len);
    let mut cache = DynamicModel::cache_from_config(base_cfg, state.cache_mode);

    if use_prefix_cache && let Some(ref mut prefix_cache) = state.prefix_cache {
        let kv_config = cache.config().clone();
        let hit = prefix_cache
            .find_longest_prefix_for(ids, &kv_config, None)
            .map_err(|e| e.to_string())?;
        let covered = match hit {
            Some(hit) if hit.prefix_len < ids.len() => {
                cache = hit.restored_cache;
                hit.prefix_len
            }
            _ => 0,
        };
        let mut sampler = config.sampler(ids);
        let logits = run_cached_prefill_chunks_at(
            &ids[covered..],
            covered,
            config.prefill_step_size,
            |chunk| state.model.forward_last(chunk, Some(&mut cache), None),
        )
        .map_err(|e| e.to_string())?;
        prefix_cache.insert(ids, &cache);
        let _ = decode_pipelined(
            &last_token_logits(&logits),
            &mut sampler,
            config.max_new_tokens,
            |input, _| {
                Ok(select_axis(
                    &state.model.forward_last(input, Some(&mut cache), None)?,
                    0,
                    1,
                ))
            },
            |token, _| {
                if config.is_stop_token(token) || !on_token(token) {
                    return std::ops::ControlFlow::Break(());
                }
                std::ops::ControlFlow::Continue(())
            },
        )
        .map_err(|e| e.to_string())?;
        return Ok(());
    }

    generate_cached_async_streaming(
        |input, cache| state.model.forward_last(input, Some(cache), mamba.as_mut()),
        ids,
        config,
        &mut cache,
        on_token,
    )
    .map(|_| ())
    .map_err(|e| e.to_string())
}

/// A model, loaded and ready to generate.
///
/// Example:
///
/// ```python
/// with pmetal.Model.load("Qwen/Qwen3-0.6B") as model:
///     text = model.generate("The capital of France is", max_tokens=16, temperature=0.0)
///     for piece in model.stream("Once upon a time", max_tokens=64):
///         print(piece, end="", flush=True)
/// ```
#[pyclass(name = "Model", module = "pmetal", frozen)]
pub struct PyModel {
    thread: Mutex<Option<ModelThread<Option<ModelState>>>>,
    active_cancel: Mutex<Option<Arc<AtomicBool>>>,
    tokenizer: Py<PyTokenizer>,
    model_path: PathBuf,
    architecture: PyModelArchitecture,
    /// The model's own sampling defaults (its `generation_config.json`).
    defaults: GenerationConfig,
}

impl PyModel {
    fn lock_thread(&self) -> std::sync::MutexGuard<'_, Option<ModelThread<Option<ModelState>>>> {
        self.thread.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn thread_handle(&self) -> PyResult<ModelThread<Option<ModelState>>> {
        self.lock_thread().clone().ok_or_else(closed_err)
    }

    fn set_active_cancel(&self, cancel: Arc<AtomicBool>) {
        *self.active_cancel.lock().unwrap_or_else(|p| p.into_inner()) = Some(cancel);
    }

    fn clear_active_cancel(&self, cancel: &Arc<AtomicBool>) {
        let mut active = self.active_cancel.lock().unwrap_or_else(|p| p.into_inner());
        if active
            .as_ref()
            .is_some_and(|current| Arc::ptr_eq(current, cancel))
        {
            *active = None;
        }
    }

    /// The prompt's tokens and the generation they ask for, encoding with the GIL released.
    fn request(
        &self,
        py: Python<'_>,
        prompt: &str,
        config: Option<&PyGenerationConfig>,
    ) -> PyResult<(Vec<u32>, GenerationConfig)> {
        let tokenizer = &self.tokenizer.get().inner;
        let ids = py
            .detach(|| tokenizer.encode(prompt))
            .map_err(tokenizer_err)?;
        if ids.is_empty() {
            return Err(PyValueError::new_err("the prompt has no tokens"));
        }
        let mut resolved = config.map_or_else(
            || self.defaults.clone(),
            |c| c.resolve(self.defaults.clone()),
        );
        if let Some(eos) = tokenizer.eos_token_id() {
            if !resolved.stop_tokens.contains(&eos) {
                resolved.stop_tokens.push(eos);
            }
        }
        Ok((ids, resolved))
    }

    /// Start a generation on the model thread; its tokens arrive on the
    /// returned channel, ending with `Done`.
    fn start(
        &self,
        ids: Vec<u32>,
        config: GenerationConfig,
        cancel: Arc<AtomicBool>,
        stream: bool,
    ) -> PyResult<Arc<Inbox<Event>>> {
        let thread = self.thread_handle()?;
        let (tx, rx) = inbox(if stream { STREAM_LEAD } else { 1 });
        self.set_active_cancel(cancel.clone());
        let submit = thread.submit(move |slot: &mut Option<ModelState>| {
            let Some(state) = slot.as_mut() else {
                let _ = tx.send(Event::Done(Err("model is closed".to_string())));
                return;
            };
            let sent = tx.clone();
            let mut tokens = Vec::new();
            let result = generate_with_state(state, &ids, config, |token| {
                if stream {
                    // Blocks while the reader is `STREAM_LEAD` behind; fails
                    // once it is gone.
                    if sent.send(Event::Token(token)).is_err() {
                        return false;
                    }
                } else {
                    tokens.push(token);
                }
                !cancel.load(Ordering::SeqCst)
            })
            .map(|()| tokens);
            let _ = tx.send(Event::Done(result));
        });
        if submit.is_err() {
            return Err(thread_gone());
        }
        Ok(Arc::new(rx))
    }
}

#[pymethods]
impl PyModel {
    /// Load a model from a local directory or a Hub id.
    ///
    /// The download and the load both run with the GIL released and respond to
    /// Ctrl-C.
    ///
    /// Args:
    ///     path_or_id: A model directory, or a Hub id (`org/name`, or `org/name:Q4_K_M` for one GGUF quantization).
    ///     fp8: Quantize the weights to FP8 as they load (about half the memory).
    ///     revision: Branch, tag or commit of a Hub model.
    ///     token: Hub access token; `HF_TOKEN` or `hf auth login` when None.
    ///     isq: Optional in-situ quantization mode (`"q4"`, `"q6"`, `"q8"`, `"mxfp4"`, `"nvfp4"`, `"dynamic-q4"`, `"dynamic-q8"`, `"auto"`).
    ///     kv_quant: Uniform KV-cache quantization bits (`2`, `3`, `4`, `5`, `6`, `8`; `0` or None disables).
    ///     kv_k_bits: Asymmetric key cache quantization bits (overrides `kv_quant` for keys).
    ///     kv_v_bits: Asymmetric value cache quantization bits (overrides `kv_quant` for values).
    ///     kv_group_size: Group size for quantized KV caches (default 64).
    ///     lora: Optional path to a LoRA adapter directory or safetensors file to merge on load.
    ///     prefix_cache: Enable in-memory KV prefix reuse across repeated prompts on pure-attention models.
    #[staticmethod]
    #[pyo3(signature = (
        path_or_id,
        fp8=false,
        *,
        revision=None,
        token=None,
        isq=None,
        kv_quant=None,
        kv_k_bits=None,
        kv_v_bits=None,
        kv_group_size=None,
        lora=None,
        prefix_cache=false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn load(
        py: Python<'_>,
        path_or_id: PathBuf,
        fp8: bool,
        revision: Option<String>,
        token: Option<String>,
        isq: Option<String>,
        kv_quant: Option<u8>,
        kv_k_bits: Option<u8>,
        kv_v_bits: Option<u8>,
        kv_group_size: Option<usize>,
        lora: Option<PathBuf>,
        prefix_cache: bool,
    ) -> PyResult<Self> {
        let isq_mode = match isq {
            Some(ref raw) => raw.parse::<IsqMode>().map_err(config_err)?,
            None => IsqMode::Off,
        };
        if fp8 && isq_mode.is_active() {
            return Err(config_err(
                "cannot combine fp8=True with an active isq mode; choose one",
            ));
        }
        let cache_mode = resolve_cache_mode(kv_quant, kv_k_bits, kv_v_bits, kv_group_size)
            .map_err(config_err)?;
        if let Some(ref lora_path) = lora
            && !lora_path.exists()
        {
            return Err(file_not_found_err(format!(
                "{}: no such LoRA adapter path",
                lora_path.display()
            )));
        }

        let hub = HubArgs {
            revision,
            token,
            ..HubArgs::default()
        };
        let model_path = resolve_model(py, &path_or_id.to_string_lossy(), &hub)?;
        let tokenizer = py.detach(|| {
            let inner = crate::tokenizer::load_from_dir(&model_path)?;
            Ok::<_, PyErr>(PyTokenizer::new(Arc::new(inner), &model_path))
        })?;
        let tokenizer = Py::new(py, tokenizer)?;
        let defaults = GenerationConfig::from_model_dir(&model_path);

        crate::system::init_device(py)?;
        let path = model_path.clone();
        let thread = call_interruptible(py, move || {
            ModelThread::spawn("pmetal-model", move || {
                let model = if let Some(lora_path) = lora {
                    let lora_config = load_lora_config(&lora_path)?;
                    let mut adapted = DynamicLoraModel::from_pretrained(&path, lora_config)
                        .map_err(|e| format!("LoRA load: {e}"))?;
                    adapted
                        .load_lora_weights(&lora_path)
                        .map_err(|e| format!("LoRA weights: {e}"))?;
                    adapted
                        .merge_lora()
                        .map_err(|e| format!("LoRA merge: {e}"))?;
                    if isq_mode.is_active() {
                        apply_isq(adapted.model_mut(), isq_mode, None)
                            .map_err(|e| format!("LoRA ISQ: {e}"))?;
                    } else if fp8 {
                        adapted
                            .quantize_fp8()
                            .map_err(|e| format!("LoRA FP8 quantization: {e}"))?;
                    }
                    adapted.eval_all().map_err(|e| format!("LoRA eval: {e}"))?;
                    LoadedModel::Lora(Box::new(adapted))
                } else {
                    let options = DynamicModelLoadOptions {
                        isq: isq_mode,
                        ..Default::default()
                    };
                    let mut base = DynamicModel::load_with_options(&path, options)
                        .map_err(|e| e.to_string())?;
                    if fp8 {
                        base.quantize_fp8().map_err(|e| e.to_string())?;
                    }
                    LoadedModel::Base(Box::new(base))
                };
                let prefix_cache_max_seq_len = model_config_max_seq_len(&path);
                let prefix_cache =
                    prefix_cache.then(|| PrefixCache::new(DEFAULT_PREFIX_CACHE_ENTRIES, 0));
                Ok::<_, String>(Some(ModelState {
                    model,
                    cache_mode,
                    prefix_cache,
                    prefix_cache_max_seq_len,
                }))
            })
        })?;
        let thread = thread.map_err(|e| match e {
            ModelThreadStartError::Init(msg) => model_load_err(msg),
            other => backend_err(other),
        })?;
        let architecture = thread
            .call(|slot| slot.as_ref().map(|s| s.model.architecture()))
            .map_err(|_| thread_gone())?
            .ok_or_else(thread_gone)?;
        let architecture =
            PyModelArchitecture::try_from(architecture).map_err(unsupported_architecture_err)?;
        Ok(Self {
            thread: Mutex::new(Some(thread)),
            active_cancel: Mutex::new(None),
            tokenizer,
            model_path,
            architecture,
            defaults,
        })
    }

    /// Whether `close()` has been called on this model.
    #[getter]
    fn closed(&self) -> bool {
        self.lock_thread().is_none()
    }

    /// Release the model thread and its unified memory.
    ///
    /// Repeated calls are safe.
    fn close(&self, py: Python<'_>) {
        if let Some(cancel) = self
            .active_cancel
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
        {
            cancel.store(true, Ordering::SeqCst);
        }
        let thread = self.lock_thread().take();
        if let Some(thread) = thread {
            py.detach(|| {
                let _ = thread.call(|slot| {
                    *slot = None;
                    pmetal_runtime::inline_array::clear_cache();
                });
            });
        }
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        if slf.closed() {
            return Err(closed_err());
        }
        Ok(slf)
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(&self, py: Python<'_>, _args: &Bound<'_, pyo3::types::PyTuple>) {
        self.close(py);
    }

    /// Generate text continuing `prompt`.
    ///
    /// The prompt is tokenized as given: no chat template is applied. Sampling
    /// starts from the model's own defaults (its `generation_config.json`);
    /// `config` and the keyword arguments override them.
    ///
    /// Args:
    ///     prompt: The text to continue.
    ///     config: A `GenerationConfig`; every field it leaves unset keeps the model's default.
    ///     max_tokens: At most this many new tokens.
    ///     temperature: Sampling temperature; 0 or less is greedy.
    ///     top_k: Keep the k likeliest tokens (0 keeps all).
    ///     top_p: Keep the smallest set of likeliest tokens whose probabilities reach top_p.
    ///     min_p: Drop tokens less than min_p times as likely as the likeliest.
    ///     repetition_penalty: Above 1 discourages repeats.
    ///     frequency_penalty: Subtracted per previous occurrence of a token.
    ///     presence_penalty: Subtracted once from every token that occurred.
    ///     seed: Seeds the draws: the same seed gives the same text.
    ///     stop_tokens: Token ids that end the generation, besides the end-of-sequence token.
    ///     logit_bias: Added to token logits before sampling, `{token_id: bias}`.
    ///
    /// Returns:
    ///     The generated text (the prompt is not included).
    #[pyo3(signature = (prompt, config=None, *, max_tokens=None, temperature=None, top_k=None,
        top_p=None, min_p=None, repetition_penalty=None, frequency_penalty=None,
        presence_penalty=None, seed=None, stop_tokens=None, logit_bias=None))]
    #[allow(clippy::too_many_arguments)]
    fn generate(
        &self,
        py: Python<'_>,
        prompt: &str,
        config: Option<&PyGenerationConfig>,
        max_tokens: Option<usize>,
        temperature: Option<f32>,
        top_k: Option<usize>,
        top_p: Option<f32>,
        min_p: Option<f32>,
        repetition_penalty: Option<f32>,
        frequency_penalty: Option<f32>,
        presence_penalty: Option<f32>,
        seed: Option<u64>,
        stop_tokens: Option<Vec<u32>>,
        logit_bias: Option<std::collections::HashMap<u32, f32>>,
    ) -> PyResult<String> {
        let overrides = PyGenerationConfig::from_parts(
            config,
            max_tokens,
            temperature,
            top_k,
            top_p,
            min_p,
            repetition_penalty,
            frequency_penalty,
            presence_penalty,
            seed,
            stop_tokens,
            logit_bias,
        );
        let (ids, resolved) = self.request(py, prompt, Some(&overrides))?;
        let cancel = Arc::new(AtomicBool::new(false));
        let rx = self.start(ids, resolved, cancel.clone(), false)?;
        let waited = recv_interruptible(py, &rx, &cancel);
        self.clear_active_cancel(&cancel);

        match waited? {
            Some(Event::Done(Ok(generated))) => {
                let tokenizer = &self.tokenizer.get().inner;
                py.detach(|| tokenizer.decode(&generated))
                    .map_err(tokenizer_err)
            }
            Some(Event::Done(Err(message))) => Err(backend_err(message)),
            Some(Event::Token(_)) | None => Err(thread_gone()),
        }
    }

    /// Like `generate`, but yields the text piece by piece as it is produced.
    ///
    /// Closing the iterator (or dropping it) ends the generation. Supports both
    /// synchronous (`for piece in model.stream(...)`) and asynchronous
    /// (`async for piece in model.stream(...)`) iteration.
    #[pyo3(signature = (prompt, config=None, *, max_tokens=None, temperature=None, top_k=None,
        top_p=None, min_p=None, repetition_penalty=None, frequency_penalty=None,
        presence_penalty=None, seed=None, stop_tokens=None, logit_bias=None))]
    #[allow(clippy::too_many_arguments)]
    fn stream(
        &self,
        py: Python<'_>,
        prompt: &str,
        config: Option<&PyGenerationConfig>,
        max_tokens: Option<usize>,
        temperature: Option<f32>,
        top_k: Option<usize>,
        top_p: Option<f32>,
        min_p: Option<f32>,
        repetition_penalty: Option<f32>,
        frequency_penalty: Option<f32>,
        presence_penalty: Option<f32>,
        seed: Option<u64>,
        stop_tokens: Option<Vec<u32>>,
        logit_bias: Option<std::collections::HashMap<u32, f32>>,
    ) -> PyResult<PyTextStream> {
        let overrides = PyGenerationConfig::from_parts(
            config,
            max_tokens,
            temperature,
            top_k,
            top_p,
            min_p,
            repetition_penalty,
            frequency_penalty,
            presence_penalty,
            seed,
            stop_tokens,
            logit_bias,
        );
        let (ids, resolved) = self.request(py, prompt, Some(&overrides))?;
        let cancel = Arc::new(AtomicBool::new(false));
        let rx = self.start(ids, resolved, cancel.clone(), true)?;
        Ok(PyTextStream::new(
            self.tokenizer.get().inner.clone(),
            cancel,
            rx,
        ))
    }

    /// Async-iterable alias for `stream`: yields text pieces via `async for`.
    #[pyo3(signature = (prompt, config=None, *, max_tokens=None, temperature=None, top_k=None,
        top_p=None, min_p=None, repetition_penalty=None, frequency_penalty=None,
        presence_penalty=None, seed=None, stop_tokens=None, logit_bias=None))]
    #[allow(clippy::too_many_arguments)]
    fn astream(
        &self,
        py: Python<'_>,
        prompt: &str,
        config: Option<&PyGenerationConfig>,
        max_tokens: Option<usize>,
        temperature: Option<f32>,
        top_k: Option<usize>,
        top_p: Option<f32>,
        min_p: Option<f32>,
        repetition_penalty: Option<f32>,
        frequency_penalty: Option<f32>,
        presence_penalty: Option<f32>,
        seed: Option<u64>,
        stop_tokens: Option<Vec<u32>>,
        logit_bias: Option<std::collections::HashMap<u32, f32>>,
    ) -> PyResult<PyTextStream> {
        self.stream(
            py,
            prompt,
            config,
            max_tokens,
            temperature,
            top_k,
            top_p,
            min_p,
            repetition_penalty,
            frequency_penalty,
            presence_penalty,
            seed,
            stop_tokens,
            logit_bias,
        )
    }

    /// Generate structured JSON conforming to `schema` (dict or JSON string).
    ///
    /// Applies a JSON-output system hint, generates deterministically (unless
    /// `temperature` is supplied), extracts the JSON object/array, validates
    /// top-level `type` and `required` keys against `schema`, and returns the
    /// parsed Python value.
    #[pyo3(signature = (prompt, schema, *, max_tokens=512, temperature=0.0, seed=None))]
    fn generate_json(
        &self,
        py: Python<'_>,
        prompt: &str,
        schema: &Bound<'_, PyAny>,
        max_tokens: usize,
        temperature: f32,
        seed: Option<u64>,
    ) -> PyResult<Py<PyAny>> {
        let json_mod = py.import("json")?;
        let schema_str: String = if let Ok(s) = schema.extract::<String>() {
            s
        } else {
            json_mod
                .call_method1("dumps", (schema,))?
                .extract::<String>()?
        };
        let schema_val: serde_json::Value = serde_json::from_str(&schema_str)
            .map_err(|e| PyValueError::new_err(format!("invalid JSON schema: {e}")))?;
        let wrapped = format!(
            "Respond ONLY with valid JSON matching this JSON Schema:\n{schema_str}\n\n{prompt}"
        );
        let raw = self.generate(
            py,
            &wrapped,
            None,
            Some(max_tokens),
            Some(temperature),
            None,
            None,
            None,
            None,
            None,
            None,
            seed,
            None,
            None,
        )?;
        let candidate = extract_json_slice(&raw);
        let parsed: serde_json::Value = serde_json::from_str(candidate).map_err(|e| {
            PyValueError::new_err(format!("model output was not valid JSON ({e}): {raw}"))
        })?;
        validate_basic_json_schema(&parsed, &schema_val)
            .map_err(|e| PyValueError::new_err(format!("JSON schema validation failed: {e}")))?;
        let canonical = serde_json::to_string(&parsed)
            .map_err(|e| PyValueError::new_err(format!("JSON encode failed: {e}")))?;
        Ok(json_mod.call_method1("loads", (canonical,))?.unbind())
    }

    /// Generate a response with OpenAI-compatible tool definitions.
    ///
    /// Returns a dict `{"content": str, "tool_calls": list[dict]}` where each
    /// parsed `<tool_call>{...}</tool_call>` block is decoded into
    /// `{"name": ..., "arguments": ...}`.
    #[pyo3(signature = (messages, tools, *, max_tokens=512, temperature=0.0, seed=None))]
    fn chat_with_tools(
        &self,
        py: Python<'_>,
        messages: &Bound<'_, PyAny>,
        tools: &Bound<'_, PyAny>,
        max_tokens: usize,
        temperature: f32,
        seed: Option<u64>,
    ) -> PyResult<Py<PyAny>> {
        let json_mod = py.import("json")?;
        let msgs_str: String = json_mod.call_method1("dumps", (messages,))?.extract()?;
        let tools_str: String = json_mod.call_method1("dumps", (tools,))?.extract()?;
        let prompt = format!(
            "Available tools (JSON):\n{tools_str}\n\n\
             When invoking a tool, emit <tool_call>{{\"name\": \"...\", \"arguments\": {{...}}}}</tool_call>.\n\
             Conversation:\n{msgs_str}\n\nAssistant:"
        );
        let raw = self.generate(
            py,
            &prompt,
            None,
            Some(max_tokens),
            Some(temperature),
            None,
            None,
            None,
            None,
            None,
            None,
            seed,
            None,
            None,
        )?;
        let (content, calls) = parse_tool_call_blocks(&raw);
        let result = pyo3::types::PyDict::new(py);
        result.set_item("content", content)?;
        let py_calls = pyo3::types::PyList::empty(py);
        for call in calls {
            let encoded = serde_json::to_string(&call)
                .map_err(|e| PyValueError::new_err(format!("tool call encode failed: {e}")))?;
            py_calls.append(json_mod.call_method1("loads", (encoded,))?)?;
        }
        result.set_item("tool_calls", py_calls)?;
        Ok(result.into_any().unbind())
    }

    /// Score candidate choices against `prompt` using next-token log-probabilities.
    ///
    /// Returns `{"choice": str, "scores": dict[str, float], "probabilities": dict[str, float]}`.
    #[pyo3(signature = (prompt, choices))]
    fn decide(&self, py: Python<'_>, prompt: &str, choices: Vec<String>) -> PyResult<Py<PyAny>> {
        if choices.is_empty() {
            return Err(PyValueError::new_err("choices must not be empty"));
        }
        let tokenizer = self.tokenizer.get().inner.clone();
        let prompt_ids = py
            .detach(|| tokenizer.encode(prompt))
            .map_err(tokenizer_err)?;
        if prompt_ids.is_empty() {
            return Err(PyValueError::new_err("prompt has no tokens"));
        }
        let mut choice_first_tokens: Vec<(String, u32)> = Vec::with_capacity(choices.len());
        for c in &choices {
            let ids = py.detach(|| tokenizer.encode(c)).map_err(tokenizer_err)?;
            let first = *ids
                .first()
                .ok_or_else(|| PyValueError::new_err(format!("choice `{c}` tokenized empty")))?;
            choice_first_tokens.push((c.clone(), first));
        }
        let thread = self.thread_handle()?;
        let raw_scores = py
            .detach(|| {
                thread.call(
                    move |slot: &mut Option<ModelState>| -> Result<Vec<(String, f32)>, String> {
                        let state = slot.as_mut().ok_or_else(|| "model is closed".to_string())?;
                        let mut mamba = state.model.create_mamba_cache();
                        let base_cfg = state.model.base_cache_config(prompt_ids.len() + 8);
                        let mut cache = DynamicModel::cache_from_config(base_cfg, state.cache_mode);
                        let input_i32: Vec<i32> = prompt_ids.iter().map(|&id| id as i32).collect();
                        let input = pmetal_runtime::compat::Array::from_i32_slice_shaped(
                            &input_i32,
                            &[1, input_i32.len() as i32],
                        );
                        let logits = state
                            .model
                            .forward_last(&input, Some(&mut cache), mamba.as_mut())
                            .map_err(|e| e.to_string())?;
                        let last = last_token_logits(&logits);
                        last.try_eval().map_err(|e| e.to_string())?;
                        let row = last.as_slice::<f32>();
                        Ok(choice_first_tokens
                            .into_iter()
                            .map(|(label, tok)| {
                                let s = row.get(tok as usize).copied().unwrap_or(f32::NEG_INFINITY);
                                (label, s)
                            })
                            .collect())
                    },
                )
            })
            .map_err(|_| thread_gone())?
            .map_err(backend_err)?;

        let max_s = raw_scores
            .iter()
            .map(|(_, s)| *s)
            .fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = raw_scores.iter().map(|(_, s)| (s - max_s).exp()).collect();
        let sum_exp: f32 = exps.iter().sum::<f32>().max(1e-12);
        let scores_dict = pyo3::types::PyDict::new(py);
        let probs_dict = pyo3::types::PyDict::new(py);
        let mut best_label = raw_scores[0].0.clone();
        let mut best_prob = -1.0f32;
        for ((label, score), e) in raw_scores.iter().zip(exps.iter()) {
            let prob = *e / sum_exp;
            scores_dict.set_item(label, *score)?;
            probs_dict.set_item(label, prob)?;
            if prob > best_prob {
                best_prob = prob;
                best_label = label.clone();
            }
        }
        let out = pyo3::types::PyDict::new(py);
        out.set_item("choice", best_label)?;
        out.set_item("scores", scores_dict)?;
        out.set_item("probabilities", probs_dict)?;
        Ok(out.into_any().unbind())
    }

    /// The model's tokenizer.
    #[getter]
    fn tokenizer(&self, py: Python<'_>) -> Py<PyTokenizer> {
        self.tokenizer.clone_ref(py)
    }

    /// The model's architecture.
    #[getter]
    fn architecture(&self) -> PyModelArchitecture {
        self.architecture.clone()
    }

    /// Where the model's files are.
    #[getter]
    fn path(&self) -> String {
        self.model_path.to_string_lossy().into_owned()
    }

    fn __repr__(&self) -> String {
        format!(
            "Model(path={:?}, architecture={:?}, closed={})",
            self.model_path.display().to_string(),
            self.architecture,
            self.closed()
        )
    }
}

struct StreamState {
    rx: Option<Arc<Inbox<Event>>>,
    tokens: Vec<u32>,
    /// Bytes of the decoded text already yielded.
    emitted: usize,
    /// True while a reader holds the active pull turn.
    busy: bool,
    /// True once `close()`, `Done`, or an error has terminated the stream.
    closed: bool,
}

/// Shared state between `PyTextStream` and async `__anext__` workers.
struct StreamCore {
    tokenizer: Arc<Tokenizer>,
    cancel: Arc<AtomicBool>,
    state: Mutex<StreamState>,
    changed: Condvar,
}

impl StreamCore {
    fn lock(&self) -> std::sync::MutexGuard<'_, StreamState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn close(&self) {
        self.cancel.store(true, Ordering::SeqCst);
        let mut state = self.lock();
        state.closed = true;
        state.rx = None;
        self.changed.notify_all();
    }

    /// Release the active pull turn when a reader exits (even on error or unwind).
    fn release_turn(&self, terminate: bool) {
        let mut state = self.lock();
        if terminate {
            state.closed = true;
            state.rx = None;
        }
        state.busy = false;
        self.changed.notify_all();
    }

    /// Acquire the active pull turn synchronously (for async worker threads).
    fn acquire_turn_blocking(&self) -> Option<Arc<Inbox<Event>>> {
        let mut state = self.lock();
        while state.busy && !state.closed {
            state = self.changed.wait(state).unwrap_or_else(|p| p.into_inner());
        }
        if state.closed {
            return None;
        }
        let rx = state.rx.clone()?;
        state.busy = true;
        Some(rx)
    }

    /// Acquire the active pull turn while remaining responsive to Ctrl-C.
    fn acquire_turn_interruptible(&self, py: Python<'_>) -> PyResult<Option<Arc<Inbox<Event>>>> {
        loop {
            py.check_signals()?;
            let mut state = self.lock();
            if state.closed {
                return Ok(None);
            }
            if !state.busy {
                let Some(rx) = state.rx.clone() else {
                    return Ok(None);
                };
                state.busy = true;
                return Ok(Some(rx));
            }
            drop(state);
            py.detach(|| {
                let guard = self.lock();
                if guard.busy && !guard.closed {
                    let _ = self
                        .changed
                        .wait_timeout_while(guard, LOCK_POLL, |s| s.busy && !s.closed)
                        .unwrap_or_else(|p| p.into_inner());
                }
            });
        }
    }
}

/// RAII guard ensuring `StreamCore::busy` is always cleared on scope exit.
struct TurnGuard<'a> {
    core: &'a StreamCore,
    terminate: bool,
}

impl Drop for TurnGuard<'_> {
    fn drop(&mut self) {
        self.core.release_turn(self.terminate);
    }
}

/// Extract newly completed UTF-8 text from `text`, safely handling multi-byte
/// boundaries and sliding-window token compaction.
fn extract_stream_piece(
    tokens: &mut Vec<u32>,
    emitted: &mut usize,
    text: &str,
    final_flush: bool,
    decode: impl Fn(&[u32]) -> Result<String, String>,
) -> Option<String> {
    // A byte-fallback or SentencePiece token can end mid-character; wait for
    // the rest of its UTF-8 bytes unless this is the end of the stream.
    if !final_flush && text.ends_with('\u{FFFD}') {
        return None;
    }
    let start = if *emitted <= text.len() && text.is_char_boundary(*emitted) {
        *emitted
    } else if *emitted > text.len() {
        return None;
    } else {
        // Advance to the next valid UTF-8 char boundary rather than dropping
        // the rest of the stream silently.
        let mut idx = *emitted;
        while idx < text.len() && !text.is_char_boundary(idx) {
            idx += 1;
        }
        idx
    };
    let piece = text.get(start..).filter(|p| !p.is_empty())?.to_string();
    *emitted = text.len();

    // Keep decode cost O(1) per token instead of O(N^2) by retaining only the
    // last token as context when its standalone decode matches the exact suffix.
    if !final_flush && tokens.len() >= COMPACT_TOKEN_THRESHOLD {
        if let Some(&last_token) = tokens.last() {
            let tail = [last_token];
            if let Ok(tail_text) = decode(&tail)
                && !tail_text.is_empty()
                && !tail_text.ends_with('\u{FFFD}')
                && text.ends_with(&tail_text)
            {
                tokens.clear();
                tokens.push(last_token);
                *emitted = tail_text.len();
            }
        }
    }
    Some(piece)
}

/// The pieces of one streamed generation.
#[pyclass(name = "TextStream", module = "pmetal", frozen)]
pub struct PyTextStream {
    core: Arc<StreamCore>,
}

impl PyTextStream {
    fn new(tokenizer: Arc<Tokenizer>, cancel: Arc<AtomicBool>, rx: Arc<Inbox<Event>>) -> Self {
        Self {
            core: Arc::new(StreamCore {
                tokenizer,
                cancel,
                state: Mutex::new(StreamState {
                    rx: Some(rx),
                    tokens: Vec::new(),
                    emitted: 0,
                    busy: false,
                    closed: false,
                }),
                changed: Condvar::new(),
            }),
        }
    }
}

impl Drop for PyTextStream {
    fn drop(&mut self) {
        self.core.close();
    }
}

fn pull_blocking(core: &StreamCore) -> Result<Option<String>, PyErr> {
    let Some(rx) = core.acquire_turn_blocking() else {
        return Ok(None);
    };
    let mut guard = TurnGuard {
        core,
        terminate: false,
    };
    loop {
        if core.cancel.load(Ordering::SeqCst) {
            guard.terminate = true;
            return Ok(None);
        }
        match rx.recv() {
            Ok(Event::Token(token)) => {
                let snapshot = {
                    let mut state = core.lock();
                    if state.closed {
                        guard.terminate = true;
                        return Ok(None);
                    }
                    state.tokens.push(token);
                    state.tokens.clone()
                };
                let text = core.tokenizer.decode(&snapshot).map_err(|e| {
                    guard.terminate = true;
                    tokenizer_err(e)
                })?;
                let mut state = core.lock();
                if state.closed {
                    guard.terminate = true;
                    return Ok(None);
                }
                let s = &mut *state;
                if let Some(piece) =
                    extract_stream_piece(&mut s.tokens, &mut s.emitted, &text, false, |slice| {
                        core.tokenizer.decode(slice).map_err(|e| e.to_string())
                    })
                {
                    return Ok(Some(piece));
                }
            }
            Ok(Event::Done(Ok(_))) => {
                guard.terminate = true;
                let snapshot = core.lock().tokens.clone();
                if snapshot.is_empty() {
                    return Ok(None);
                }
                let text = core.tokenizer.decode(&snapshot).map_err(tokenizer_err)?;
                let mut state = core.lock();
                let s = &mut *state;
                return Ok(extract_stream_piece(
                    &mut s.tokens,
                    &mut s.emitted,
                    &text,
                    true,
                    |slice| core.tokenizer.decode(slice).map_err(|e| e.to_string()),
                ));
            }
            Ok(Event::Done(Err(message))) => {
                guard.terminate = true;
                return Err(backend_err(message));
            }
            Err(_) => {
                guard.terminate = true;
                return Err(thread_gone());
            }
        }
    }
}

#[pymethods]
impl PyTextStream {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&self, py: Python<'_>) -> PyResult<Option<String>> {
        let Some(rx) = self.core.acquire_turn_interruptible(py)? else {
            return Ok(None);
        };
        let mut guard = TurnGuard {
            core: &self.core,
            terminate: false,
        };
        loop {
            match recv_interruptible(py, &rx, &self.core.cancel) {
                Ok(Some(Event::Token(token))) => {
                    let snapshot = {
                        let mut state = self.core.lock();
                        if state.closed {
                            guard.terminate = true;
                            return Ok(None);
                        }
                        state.tokens.push(token);
                        state.tokens.clone()
                    };
                    let tokenizer = &self.core.tokenizer;
                    let text = py.detach(|| tokenizer.decode(&snapshot)).map_err(|e| {
                        guard.terminate = true;
                        tokenizer_err(e)
                    })?;
                    let (mut tokens, mut emitted) = {
                        let state = self.core.lock();
                        if state.closed {
                            guard.terminate = true;
                            return Ok(None);
                        }
                        (state.tokens.clone(), state.emitted)
                    };
                    let piece = py.detach(|| {
                        extract_stream_piece(&mut tokens, &mut emitted, &text, false, |slice| {
                            tokenizer.decode(slice).map_err(|e| e.to_string())
                        })
                    });
                    {
                        let mut state = self.core.lock();
                        if state.closed {
                            guard.terminate = true;
                            return Ok(None);
                        }
                        state.tokens = tokens;
                        state.emitted = emitted;
                    }
                    if let Some(piece) = piece {
                        return Ok(Some(piece));
                    }
                }
                Ok(Some(Event::Done(Ok(_)))) => {
                    guard.terminate = true;
                    let snapshot = self.core.lock().tokens.clone();
                    if snapshot.is_empty() {
                        return Ok(None);
                    }
                    let tokenizer = &self.core.tokenizer;
                    let text = py
                        .detach(|| tokenizer.decode(&snapshot))
                        .map_err(tokenizer_err)?;
                    let mut state = self.core.lock();
                    let s = &mut *state;
                    return Ok(extract_stream_piece(
                        &mut s.tokens,
                        &mut s.emitted,
                        &text,
                        true,
                        |slice| tokenizer.decode(slice).map_err(|e| e.to_string()),
                    ));
                }
                Ok(Some(Event::Done(Err(message)))) => {
                    guard.terminate = true;
                    return Err(backend_err(message));
                }
                Ok(None) => {
                    guard.terminate = true;
                    return Err(thread_gone());
                }
                Err(e) => {
                    guard.terminate = true;
                    return Err(e);
                }
            }
        }
    }

    fn __aiter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    /// Return an awaitable yielding the next text piece, or raising `StopAsyncIteration`.
    fn __anext__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let loop_obj = py.import("asyncio")?.call_method0("get_running_loop")?;
        let fut = loop_obj.call_method0("create_future")?;
        if self.core.lock().closed {
            fut.call_method1("set_exception", (PyStopAsyncIteration::new_err(""),))?;
            return Ok(fut);
        }
        let rt = runtime()?;
        let core = self.core.clone();
        let event_loop = loop_obj.unbind();
        let future = fut.clone().unbind();
        rt.spawn_blocking(move || {
            let outcome = match pull_blocking(&core) {
                Ok(Some(piece)) => Python::attach(|py| {
                    piece
                        .into_pyobject(py)
                        .map(|s| s.into_any().unbind())
                        .map_err(PyErr::from)
                }),
                Ok(None) => Err(PyStopAsyncIteration::new_err("")),
                Err(err) => Err(err),
            };
            resolve_future(&event_loop, &future, outcome);
        });
        Ok(fut)
    }

    /// End the generation; the iterator then yields nothing more.
    fn close(&self) {
        self.core.close();
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(&self, _args: &Bound<'_, pyo3::types::PyTuple>) {
        self.close();
    }

    fn __aenter__<'py>(slf: PyRef<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let loop_obj = py.import("asyncio")?.call_method0("get_running_loop")?;
        let fut = loop_obj.call_method0("create_future")?;
        fut.call_method1("set_result", (slf,))?;
        Ok(fut)
    }

    #[pyo3(signature = (*_args))]
    fn __aexit__<'py>(
        &self,
        py: Python<'py>,
        _args: &Bound<'py, pyo3::types::PyTuple>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.close();
        let loop_obj = py.import("asyncio")?.call_method0("get_running_loop")?;
        let fut = loop_obj.call_method0("create_future")?;
        fut.call_method1("set_result", (py.None(),))?;
        Ok(fut)
    }
}

fn extract_json_slice(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("```json") {
        if let Some(end) = rest.rfind("```") {
            return rest[..end].trim();
        }
    } else if let Some(rest) = trimmed.strip_prefix("```")
        && let Some(end) = rest.rfind("```")
    {
        return rest[..end].trim();
    }
    if let (Some(start), Some(end)) = (trimmed.find(['{', '[']), trimmed.rfind(['}', ']']))
        && start <= end
    {
        return &trimmed[start..=end];
    }
    trimmed
}

fn validate_basic_json_schema(
    value: &serde_json::Value,
    schema: &serde_json::Value,
) -> Result<(), String> {
    if let Some(expected_type) = schema.get("type").and_then(serde_json::Value::as_str) {
        let ok = match expected_type {
            "object" => value.is_object(),
            "array" => value.is_array(),
            "string" => value.is_string(),
            "number" => value.is_number(),
            "integer" => value.is_i64() || value.is_u64(),
            "boolean" => value.is_boolean(),
            "null" => value.is_null(),
            _ => true,
        };
        if !ok {
            return Err(format!("expected JSON type `{expected_type}`, got {value}"));
        }
    }
    if let (Some(obj), Some(req)) = (
        value.as_object(),
        schema.get("required").and_then(serde_json::Value::as_array),
    ) {
        for key in req.iter().filter_map(serde_json::Value::as_str) {
            if !obj.contains_key(key) {
                return Err(format!("missing required field `{key}`"));
            }
        }
    }
    Ok(())
}

fn parse_tool_call_blocks(raw: &str) -> (String, Vec<serde_json::Value>) {
    let mut calls = Vec::new();
    let mut rest = raw;
    let mut content = String::new();
    while let Some(start) = rest.find("<tool_call>") {
        content.push_str(&rest[..start]);
        let after = &rest[start + "<tool_call>".len()..];
        let Some(end) = after.find("</tool_call>") else {
            content.push_str(&rest[start..]);
            rest = "";
            break;
        };
        let body = after[..end].trim();
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(body) {
            calls.push(val);
        }
        rest = &after[end + "</tool_call>".len()..];
    }
    content.push_str(rest);
    (content.trim().to_string(), calls)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incremental_utf8_holds_incomplete_multibyte_until_complete() {
        let mut tokens = vec![1];
        let mut emitted = 0;
        // Simulate partial UTF-8 sequence rendering as replacement character.
        assert_eq!(
            extract_stream_piece(&mut tokens, &mut emitted, "\u{FFFD}", false, |_| Ok(
                String::new()
            )),
            None
        );
        tokens.push(2);
        let piece = extract_stream_piece(&mut tokens, &mut emitted, "😀", false, |_| {
            Ok("😀".to_string())
        });
        assert_eq!(piece.as_deref(), Some("😀"));
        assert_eq!(emitted, "😀".len());
    }

    #[test]
    fn incremental_compaction_verifies_suffix_before_trimming() {
        let mut tokens: Vec<u32> = (0..COMPACT_TOKEN_THRESHOLD as u32).collect();
        let mut emitted = 0;
        let full = "hello world";
        // Mismatched standalone tail decode must not trim context.
        let piece = extract_stream_piece(&mut tokens, &mut emitted, full, false, |_| {
            Ok("DIFFERENT".to_string())
        });
        assert_eq!(piece.as_deref(), Some("hello world"));
        assert_eq!(tokens.len(), COMPACT_TOKEN_THRESHOLD);
        assert_eq!(emitted, full.len());

        // Matching suffix decode compacts cleanly to 1 token.
        tokens.push(99);
        let full2 = "hello world!";
        let piece2 = extract_stream_piece(&mut tokens, &mut emitted, full2, false, |_| {
            Ok("!".to_string())
        });
        assert_eq!(piece2.as_deref(), Some("!"));
        assert_eq!(tokens, vec![99]);
        assert_eq!(emitted, 1);
    }

    #[test]
    fn kv_bits_validation_rejects_invalid_values() {
        assert!(resolve_cache_mode(Some(4), None, None, Some(64)).is_ok());
        assert!(resolve_cache_mode(None, Some(8), Some(4), Some(64)).is_ok());
        assert!(resolve_cache_mode(Some(3), None, None, None).is_ok());
        assert!(resolve_cache_mode(Some(7), None, None, None).is_err());
        assert!(resolve_cache_mode(Some(4), None, None, Some(0)).is_err());
    }

    #[test]
    fn incremental_final_flush_emits_trailing_replacement_char() {
        let mut tokens = vec![1];
        let mut emitted = 0;
        let piece = extract_stream_piece(&mut tokens, &mut emitted, "ok\u{FFFD}", true, |_| {
            Ok(String::new())
        });
        assert_eq!(piece.as_deref(), Some("ok\u{FFFD}"));
    }

    #[test]
    fn structured_json_and_tool_call_helpers_parse_correctly() {
        let raw = "```json\n{\"city\":\"SF\",\"temp\":18}\n```";
        let sliced = extract_json_slice(raw);
        let val: serde_json::Value = serde_json::from_str(sliced).unwrap();
        let schema = serde_json::json!({"type": "object", "required": ["city", "temp"]});
        assert!(validate_basic_json_schema(&val, &schema).is_ok());
        let bad_schema = serde_json::json!({"type": "object", "required": ["missing"]});
        assert!(validate_basic_json_schema(&val, &bad_schema).is_err());

        let (text, calls) = parse_tool_call_blocks(
            "Checking.\n<tool_call>{\"name\":\"weather\",\"arguments\":{\"city\":\"SF\"}}</tool_call>",
        );
        assert_eq!(text, "Checking.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["name"], "weather");
    }
}
