//! The models a server holds, supporting both single-slot readiness and
//! multi-model LRU pool management with lazy on-demand loading and eviction.

use crate::error::{ServeError, ServeResult};
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use tokio::sync::{Mutex, RwLock};

struct Slot<T> {
    id: String,
    engine: OnceLock<Arc<T>>,
}

/// One served model: its id, and the engine once it is ready.
pub struct ModelSlot<T> {
    slot: Arc<Slot<T>>,
}

impl<T> Clone for ModelSlot<T> {
    fn clone(&self) -> Self {
        Self {
            slot: Arc::clone(&self.slot),
        }
    }
}

impl<T> ModelSlot<T> {
    /// A slot for model `id`, still loading.
    pub fn loading(id: impl Into<String>) -> Self {
        Self {
            slot: Arc::new(Slot {
                id: id.into(),
                engine: OnceLock::new(),
            }),
        }
    }

    /// A slot for model `id`, ready with `engine`.
    pub fn ready(id: impl Into<String>, engine: T) -> Self {
        let slot = Self::loading(id);
        slot.fill(engine);
        slot
    }

    /// Hand the slot its loaded engine. A slot is filled once; a second
    /// engine is dropped.
    pub fn fill(&self, engine: T) {
        let _ = self.slot.engine.set(Arc::new(engine));
    }

    /// The id requests name this model by.
    pub fn id(&self) -> &str {
        &self.slot.id
    }

    /// Whether the model has loaded.
    pub fn is_ready(&self) -> bool {
        self.slot.engine.get().is_some()
    }

    /// The engine, or [`ServeError::ModelLoading`] while it loads.
    pub fn get(&self) -> ServeResult<&Arc<T>> {
        self.slot
            .engine
            .get()
            .ok_or_else(|| ServeError::ModelLoading(self.slot.id.clone()))
    }
}

/// Async factory used by [`LlmPool`] to load a model on demand when requested.
pub type LlmLoader = Arc<
    dyn Fn(
            &str,
        )
            -> Pin<Box<dyn Future<Output = ServeResult<crate::engine::InferenceEngine>> + Send>>
        + Send
        + Sync,
>;

struct PoolEntry {
    engine: Arc<crate::engine::InferenceEngine>,
    last_seq: u64,
}

/// Dynamic multi-model LRU pool for resident [`crate::engine::InferenceEngine`] instances.
pub struct LlmPool {
    entries: RwLock<HashMap<String, PoolEntry>>,
    load_mutex: Mutex<()>,
    loader: RwLock<Option<LlmLoader>>,
    max_loaded: usize,
    seq: AtomicU64,
}

impl Default for LlmPool {
    fn default() -> Self {
        Self::new(default_max_models())
    }
}

fn default_max_models() -> usize {
    std::env::var("PMETAL_MAX_MODELS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2)
        .max(1)
}

impl LlmPool {
    /// Create a pool holding up to `max_loaded` resident language models.
    pub fn new(max_loaded: usize) -> Self {
        Self {
            entries: RwLock::new(HashMap::new()),
            load_mutex: Mutex::new(()),
            loader: RwLock::new(None),
            max_loaded: max_loaded.max(1),
            seq: AtomicU64::new(1),
        }
    }

    /// Configure the async on-demand loader called when an unloaded model is requested.
    pub async fn set_loader(&self, loader: LlmLoader) {
        *self.loader.write().await = Some(loader);
    }

    /// Configure the loader synchronously (for server builders).
    pub fn set_loader_sync(&self, loader: LlmLoader) {
        if let Ok(mut guard) = self.loader.try_write() {
            *guard = Some(loader);
        }
    }

    /// Whether a dynamic loader has been configured.
    pub fn has_loader(&self) -> bool {
        self.loader.try_read().map(|g| g.is_some()).unwrap_or(false)
    }

    /// Fetch a loaded engine synchronously, touching its LRU order.
    pub fn get_cached(&self, id: &str) -> Option<Arc<crate::engine::InferenceEngine>> {
        let mut guard = self.entries.try_write().ok()?;
        let entry = guard.get_mut(id)?;
        entry.last_seq = self.seq.fetch_add(1, Ordering::Relaxed);
        Some(Arc::clone(&entry.engine))
    }

    /// Return the most-recently-used loaded engine if any exists.
    pub fn latest_ready(&self) -> Option<Arc<crate::engine::InferenceEngine>> {
        let guard = self.entries.try_read().ok()?;
        guard
            .values()
            .max_by_key(|e| e.last_seq)
            .map(|e| Arc::clone(&e.engine))
    }

    /// Snapshot `(id, engine)` for every loaded model in the pool.
    pub fn list_loaded(&self) -> Vec<(String, Arc<crate::engine::InferenceEngine>)> {
        let Ok(guard) = self.entries.try_read() else {
            return Vec::new();
        };
        let mut items: Vec<_> = guard
            .iter()
            .map(|(k, v)| (v.last_seq, k.clone(), Arc::clone(&v.engine)))
            .collect();
        items.sort_by_key(|a| std::cmp::Reverse(a.0));
        items.into_iter().map(|(_, k, e)| (k, e)).collect()
    }

    /// Insert or refresh a loaded engine, evicting the LRU engine when at capacity.
    pub async fn insert(&self, id: String, engine: Arc<crate::engine::InferenceEngine>) {
        let mut evicted = None;
        {
            let mut guard = self.entries.write().await;
            if !guard.contains_key(&id) && guard.len() >= self.max_loaded {
                if let Some(lru_key) = guard
                    .iter()
                    .min_by_key(|(_, e)| e.last_seq)
                    .map(|(k, _)| k.clone())
                {
                    tracing::info!(evicted = %lru_key, loading = %id, "Evicting LRU model from pool");
                    evicted = guard.remove(&lru_key).map(|e| e.engine);
                }
            }
            let seq = self.seq.fetch_add(1, Ordering::Relaxed);
            guard.insert(
                id,
                PoolEntry {
                    engine,
                    last_seq: seq,
                },
            );
        }
        if let Some(engine) = evicted {
            drop(engine);
            pmetal_runtime::inline_array::clear_cache();
        }
    }

    /// Fetch `id` if already resident, or load it lazily via the configured loader.
    pub async fn get_or_load(&self, id: &str) -> ServeResult<Arc<crate::engine::InferenceEngine>> {
        if let Some(engine) = self.get_cached(id) {
            return Ok(engine);
        }
        let _guard = self.load_mutex.lock().await;
        if let Some(engine) = self.get_cached(id) {
            return Ok(engine);
        }
        let loader = self
            .loader
            .read()
            .await
            .clone()
            .ok_or_else(|| ServeError::ModelNotFound(id.to_owned()))?;
        let engine = Arc::new(loader(id).await?);
        self.insert(id.to_owned(), Arc::clone(&engine)).await;
        Ok(engine)
    }

    /// Evict `id` from the resident pool, freeing Metal buffer cache if removed.
    pub async fn unload(&self, id: &str) -> bool {
        let removed = {
            let mut guard = self.entries.write().await;
            guard.remove(id).map(|e| e.engine)
        };
        if let Some(engine) = removed {
            drop(engine);
            pmetal_runtime::inline_array::clear_cache();
            true
        } else {
            false
        }
    }
}

/// The models a server holds, by kind.
#[derive(Default)]
pub struct ServedModels {
    /// The language model (chat, completions, messages, embeddings).
    pub llm: Option<ModelSlot<crate::engine::InferenceEngine>>,
    /// The text-to-speech model (`/v1/audio/speech`).
    #[cfg(feature = "speech")]
    pub speech: Option<ModelSlot<crate::speech::SpeechEngine>>,
    /// The speech-to-text model (`/v1/audio/transcriptions`).
    #[cfg(feature = "speech")]
    pub transcription: Option<ModelSlot<crate::transcription::TranscriptionEngine>>,
    /// The image generation model (`/v1/images/generations`, `/v1/images/edits`).
    #[cfg(feature = "image")]
    pub image_gen: Option<ModelSlot<crate::image_gen::ImageGenEngine>>,
    /// The image super-resolution model (`/v1/images/upscale`).
    #[cfg(feature = "image")]
    pub image_upscale: Option<ModelSlot<crate::image_upscale::ImageUpscaleEngine>>,
    /// The text-to-song music model (`/v1/audio/music`).
    #[cfg(feature = "music")]
    pub music: Option<ModelSlot<crate::music::MusicEngine>>,
    /// The video generation model (`/v1/videos/generations`).
    #[cfg(feature = "video")]
    pub video: Option<ModelSlot<crate::video::VideoEngine>>,
}

impl ServedModels {
    /// A server holding only a language model slot.
    pub fn with_llm(llm: ModelSlot<crate::engine::InferenceEngine>) -> Self {
        Self {
            llm: Some(llm),
            #[cfg(feature = "speech")]
            speech: None,
            #[cfg(feature = "speech")]
            transcription: None,
            #[cfg(feature = "image")]
            image_gen: None,
            #[cfg(feature = "image")]
            image_upscale: None,
            #[cfg(feature = "music")]
            music: None,
            #[cfg(feature = "video")]
            video: None,
        }
    }
}
