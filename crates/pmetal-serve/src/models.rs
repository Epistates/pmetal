//! The models a server holds, supporting both single-slot readiness and
//! multi-model LRU pool management with lazy on-demand loading, reliable
//! contention-safe locking, and busy-engine eviction protection.

use crate::error::{ServeError, ServeResult};
use std::collections::HashMap;
use std::future::Future;
use std::ops::Deref;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};
use tokio::sync::Mutex;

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

/// Generic async model loader used by [`ModelPool`].
type PoolLoader<T> =
    Arc<dyn Fn(&str) -> Pin<Box<dyn Future<Output = ServeResult<T>> + Send>> + Send + Sync>;

/// RAII lease guarding an active request on a pooled engine.
///
/// While any lease (or external [`Arc`] clone) is held, the pool marks the
/// engine busy and skips it during LRU eviction so active requests never trigger
/// `max_loaded + 1` unified-memory spikes.
pub struct PooledEngineLease<T = crate::engine::InferenceEngine> {
    engine: Arc<T>,
    active_requests: Arc<AtomicUsize>,
}

impl<T> PooledEngineLease<T> {
    fn acquire(engine: Arc<T>, active_requests: Arc<AtomicUsize>) -> Self {
        active_requests.fetch_add(1, Ordering::AcqRel);
        Self {
            engine,
            active_requests,
        }
    }

    /// Underlying shared engine handle.
    pub fn engine(&self) -> &Arc<T> {
        &self.engine
    }
}

impl<T> Deref for PooledEngineLease<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.engine
    }
}

impl<T> Drop for PooledEngineLease<T> {
    fn drop(&mut self) {
        self.active_requests.fetch_sub(1, Ordering::AcqRel);
    }
}

struct PoolEntry<T> {
    engine: Arc<T>,
    active_requests: Arc<AtomicUsize>,
    last_seq: u64,
}

impl<T> PoolEntry<T> {
    /// Whether any caller holds either an explicit [`PooledEngineLease`] or an
    /// active [`Arc`] clone outside the pool table.
    fn is_busy(&self) -> bool {
        self.active_requests.load(Ordering::Acquire) > 0 || Arc::strong_count(&self.engine) > 1
    }
}

/// Generic contention-safe multi-model LRU pool with busy-engine eviction
/// protection.
struct ModelPool<T> {
    entries: RwLock<HashMap<String, PoolEntry<T>>>,
    load_mutex: Mutex<()>,
    loader: RwLock<Option<PoolLoader<T>>>,
    max_loaded: usize,
    seq: AtomicU64,
    on_evict: fn(),
}

impl<T: Send + Sync + 'static> ModelPool<T> {
    fn new(max_loaded: usize, on_evict: fn()) -> Self {
        Self {
            entries: RwLock::new(HashMap::new()),
            load_mutex: Mutex::new(()),
            loader: RwLock::new(None),
            max_loaded: max_loaded.max(1),
            seq: AtomicU64::new(1),
            on_evict,
        }
    }

    fn set_loader_sync(&self, loader: PoolLoader<T>) {
        let mut guard = self.loader.write().unwrap_or_else(|e| e.into_inner());
        *guard = Some(loader);
    }

    fn has_loader(&self) -> bool {
        self.loader
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    fn contains(&self, id: &str) -> bool {
        self.entries
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(id)
    }

    fn active_requests(&self, id: &str) -> usize {
        let guard = self.entries.read().unwrap_or_else(|e| e.into_inner());
        guard.get(id).map_or(0, |entry| {
            let explicit = entry.active_requests.load(Ordering::Acquire);
            let external_refs = Arc::strong_count(&entry.engine).saturating_sub(1);
            explicit.max(external_refs)
        })
    }

    fn get_cached(&self, id: &str) -> Option<Arc<T>> {
        let mut guard = self.entries.write().unwrap_or_else(|e| e.into_inner());
        let entry = guard.get_mut(id)?;
        entry.last_seq = self.seq.fetch_add(1, Ordering::Relaxed);
        Some(Arc::clone(&entry.engine))
    }

    fn get_cached_lease(&self, id: &str) -> Option<PooledEngineLease<T>> {
        let mut guard = self.entries.write().unwrap_or_else(|e| e.into_inner());
        let entry = guard.get_mut(id)?;
        entry.last_seq = self.seq.fetch_add(1, Ordering::Relaxed);
        Some(PooledEngineLease::acquire(
            Arc::clone(&entry.engine),
            Arc::clone(&entry.active_requests),
        ))
    }

    fn latest_ready(&self) -> Option<Arc<T>> {
        let guard = self.entries.read().unwrap_or_else(|e| e.into_inner());
        guard
            .values()
            .max_by_key(|e| e.last_seq)
            .map(|e| Arc::clone(&e.engine))
    }

    fn list_loaded(&self) -> Vec<(String, Arc<T>)> {
        let guard = self.entries.read().unwrap_or_else(|e| e.into_inner());
        let mut items: Vec<_> = guard
            .iter()
            .map(|(k, v)| (v.last_seq, k.clone(), Arc::clone(&v.engine)))
            .collect();
        items.sort_by_key(|a| std::cmp::Reverse(a.0));
        items.into_iter().map(|(_, k, e)| (k, e)).collect()
    }

    /// Ensure capacity for a new model `loading_id` by evicting the least-recently-used
    /// **idle** resident engine BEFORE loading the replacement into unified memory.
    ///
    /// Returns `Err(ServeError::Busy)` if the pool is at capacity and every
    /// resident engine currently has in-flight requests, preventing a
    /// `max_loaded + 1` unified-memory OOM spike.
    fn evict_idle_for_capacity(&self, loading_id: &str) -> ServeResult<()> {
        let evicted = {
            let mut guard = self.entries.write().unwrap_or_else(|e| e.into_inner());
            if guard.contains_key(loading_id) || guard.len() < self.max_loaded {
                return Ok(());
            }
            let lru_idle_key = guard
                .iter()
                .filter(|(_, entry)| !entry.is_busy())
                .min_by_key(|(_, entry)| entry.last_seq)
                .map(|(k, _)| k.clone());
            match lru_idle_key {
                Some(victim_key) => {
                    tracing::info!(
                        evicted = %victim_key,
                        loading = %loading_id,
                        "Evicting idle LRU model from pool"
                    );
                    guard.remove(&victim_key).map(|entry| entry.engine)
                }
                None => {
                    tracing::warn!(
                        loading = %loading_id,
                        max_loaded = self.max_loaded,
                        "All resident models are busy; refusing eviction to avoid max_loaded + 1 memory spike"
                    );
                    return Err(ServeError::Busy);
                }
            }
        };
        if let Some(engine) = evicted {
            drop(engine);
            (self.on_evict)();
        }
        Ok(())
    }

    fn insert_inner(
        &self,
        id: String,
        engine: Arc<T>,
        allow_over_capacity: bool,
    ) -> ServeResult<Arc<AtomicUsize>> {
        let mut evicted = None;
        let active = Arc::new(AtomicUsize::new(0));
        {
            let mut guard = self.entries.write().unwrap_or_else(|e| e.into_inner());
            if !guard.contains_key(&id) && guard.len() >= self.max_loaded {
                if let Some(lru_idle_key) = guard
                    .iter()
                    .filter(|(_, entry)| !entry.is_busy())
                    .min_by_key(|(_, entry)| entry.last_seq)
                    .map(|(k, _)| k.clone())
                {
                    tracing::info!(
                        evicted = %lru_idle_key,
                        loading = %id,
                        "Evicting idle LRU model from pool"
                    );
                    evicted = guard.remove(&lru_idle_key).map(|e| e.engine);
                } else if !allow_over_capacity {
                    return Err(ServeError::Busy);
                } else {
                    tracing::warn!(
                        loading = %id,
                        max_loaded = self.max_loaded,
                        "Skipping eviction of busy resident models during direct insert"
                    );
                }
            }
            let seq = self.seq.fetch_add(1, Ordering::Relaxed);
            guard.insert(
                id,
                PoolEntry {
                    engine,
                    active_requests: Arc::clone(&active),
                    last_seq: seq,
                },
            );
        }
        if let Some(engine) = evicted {
            drop(engine);
            (self.on_evict)();
        }
        Ok(active)
    }

    async fn get_or_load(&self, id: &str) -> ServeResult<Arc<T>> {
        if let Some(engine) = self.get_cached(id) {
            return Ok(engine);
        }
        let _load_guard = self.load_mutex.lock().await;
        if let Some(engine) = self.get_cached(id) {
            return Ok(engine);
        }
        let loader = self
            .loader
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .ok_or_else(|| ServeError::ModelNotFound(id.to_owned()))?;

        // Free an idle LRU slot BEFORE allocating the next model's weights so
        // unified memory never peaks at `max_loaded + 1`.
        self.evict_idle_for_capacity(id)?;

        let engine = Arc::new(loader(id).await?);
        self.insert_inner(id.to_owned(), Arc::clone(&engine), false)?;
        Ok(engine)
    }

    async fn get_or_load_lease(&self, id: &str) -> ServeResult<PooledEngineLease<T>> {
        if let Some(lease) = self.get_cached_lease(id) {
            return Ok(lease);
        }
        let _load_guard = self.load_mutex.lock().await;
        if let Some(lease) = self.get_cached_lease(id) {
            return Ok(lease);
        }
        let loader = self
            .loader
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .ok_or_else(|| ServeError::ModelNotFound(id.to_owned()))?;

        self.evict_idle_for_capacity(id)?;

        let engine = Arc::new(loader(id).await?);
        let active = self.insert_inner(id.to_owned(), Arc::clone(&engine), false)?;
        Ok(PooledEngineLease::acquire(engine, active))
    }

    fn unload(&self, id: &str) -> bool {
        let removed = {
            let mut guard = self.entries.write().unwrap_or_else(|e| e.into_inner());
            guard.remove(id).map(|e| e.engine)
        };
        if let Some(engine) = removed {
            drop(engine);
            (self.on_evict)();
            true
        } else {
            false
        }
    }
}

/// Dynamic multi-model LRU pool for resident [`crate::engine::InferenceEngine`] instances.
pub struct LlmPool {
    inner: ModelPool<crate::engine::InferenceEngine>,
    /// Optional unified-memory ceiling (bytes) used to evict idle engines by
    /// actual memory footprint rather than only a fixed slot count.
    max_memory_bytes: Option<u64>,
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
            inner: ModelPool::new(max_loaded, pmetal_runtime::inline_array::clear_cache),
            max_memory_bytes: std::env::var("PMETAL_MAX_MODEL_MEMORY_BYTES")
                .ok()
                .and_then(|s| s.parse().ok()),
        }
    }

    /// Create a pool bounded primarily by unified-memory bytes (with
    /// `max_loaded` as an upper safety cap).
    pub fn with_memory_budget(max_loaded: usize, max_memory_bytes: u64) -> Self {
        Self {
            inner: ModelPool::new(max_loaded, pmetal_runtime::inline_array::clear_cache),
            max_memory_bytes: Some(max_memory_bytes),
        }
    }

    /// Approximate total model weight bytes currently resident in the pool.
    pub fn resident_bytes(&self) -> u64 {
        self.inner
            .list_loaded()
            .into_iter()
            .fold(0u64, |acc, (_, e)| {
                acc.saturating_add(e.model_metadata().model_size_bytes)
            })
    }

    /// Evict idle LRU models until either `available_bytes >= min_free_bytes`
    /// (estimated from each evicted model's reported size) or total resident
    /// bytes drop within `max_memory_bytes`. Never evicts models with active
    /// in-flight requests. Returns the number of engines evicted.
    pub fn evict_under_memory_pressure(&self, available_bytes: u64, min_free_bytes: u64) -> usize {
        let mut evicted_count = 0usize;
        let mut projected_available = available_bytes;
        let mut projected_resident = self.resident_bytes();
        loop {
            let over_budget = self
                .max_memory_bytes
                .is_some_and(|cap| projected_resident > cap);
            let low_free = projected_available < min_free_bytes;
            if !over_budget && !low_free {
                break;
            }
            let victim = {
                let guard = self.inner.entries.read().unwrap_or_else(|e| e.into_inner());
                guard
                    .iter()
                    .filter(|(_, entry)| !entry.is_busy())
                    .min_by_key(|(_, entry)| entry.last_seq)
                    .map(|(k, entry)| (k.clone(), entry.engine.model_metadata().model_size_bytes))
            };
            let Some((victim_key, victim_bytes)) = victim else {
                break;
            };
            if self.inner.unload(&victim_key) {
                evicted_count += 1;
                projected_available = projected_available.saturating_add(victim_bytes);
                projected_resident = projected_resident.saturating_sub(victim_bytes);
                tracing::info!(
                    evicted = %victim_key,
                    freed_mb = victim_bytes / (1024 * 1024),
                    "Evicted idle model under unified-memory pressure"
                );
            } else {
                break;
            }
        }
        evicted_count
    }

    /// Configure the async on-demand loader called when an unloaded model is requested.
    pub async fn set_loader(&self, loader: LlmLoader) {
        self.inner.set_loader_sync(loader);
    }

    /// Configure the loader synchronously (for server builders).
    pub fn set_loader_sync(&self, loader: LlmLoader) {
        self.inner.set_loader_sync(loader);
    }

    /// Whether a dynamic loader has been configured.
    pub fn has_loader(&self) -> bool {
        self.inner.has_loader()
    }

    /// Whether `id` is currently resident in the pool without touching LRU order.
    pub fn contains(&self, id: &str) -> bool {
        self.inner.contains(id)
    }

    /// Active in-flight request count (leases or external handles) for `id`.
    pub fn active_requests(&self, id: &str) -> usize {
        self.inner.active_requests(id)
    }

    /// Fetch a loaded engine synchronously, touching its LRU order.
    pub fn get_cached(&self, id: &str) -> Option<Arc<crate::engine::InferenceEngine>> {
        self.inner.get_cached(id)
    }

    /// Fetch a loaded engine wrapped in an RAII [`PooledEngineLease`].
    pub fn get_cached_lease(&self, id: &str) -> Option<PooledEngineLease> {
        self.inner.get_cached_lease(id)
    }

    /// Return the most-recently-used loaded engine if any exists.
    pub fn latest_ready(&self) -> Option<Arc<crate::engine::InferenceEngine>> {
        self.inner.latest_ready()
    }

    /// Snapshot `(id, engine)` for every loaded model in the pool.
    pub fn list_loaded(&self) -> Vec<(String, Arc<crate::engine::InferenceEngine>)> {
        self.inner.list_loaded()
    }

    /// Insert or refresh a loaded engine, evicting an **idle** LRU engine when
    /// at capacity (never evicting an engine with active in-flight requests).
    pub async fn insert(&self, id: String, engine: Arc<crate::engine::InferenceEngine>) {
        let _ = self.inner.insert_inner(id, engine, true);
    }

    /// Fetch `id` if already resident, or evict an idle LRU entry and load `id`
    /// lazily via the configured loader. Returns [`ServeError::Busy`] if all
    /// `max_loaded` resident models are currently serving requests.
    pub async fn get_or_load(&self, id: &str) -> ServeResult<Arc<crate::engine::InferenceEngine>> {
        self.inner.get_or_load(id).await
    }

    /// Like [`Self::get_or_load`], returning an explicit RAII [`PooledEngineLease`].
    pub async fn get_or_load_lease(&self, id: &str) -> ServeResult<PooledEngineLease> {
        self.inner.get_or_load_lease(id).await
    }

    /// Evict `id` from the resident pool, freeing Metal buffer cache if removed.
    pub async fn unload(&self, id: &str) -> bool {
        self.inner.unload(id)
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
    /// The text-to-image / image-edit model (`/v1/images/generations`, `/v1/images/edits`).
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

#[cfg(test)]
mod tests {
    use super::*;

    struct TrackedEngine {
        id: String,
        live_counter: Arc<AtomicUsize>,
    }

    impl Drop for TrackedEngine {
        fn drop(&mut self) {
            self.live_counter.fetch_sub(1, Ordering::SeqCst);
        }
    }

    fn noop_evict() {}

    fn tracked_loader(live: Arc<AtomicUsize>, peak: Arc<AtomicUsize>) -> PoolLoader<TrackedEngine> {
        Arc::new(move |id: &str| {
            let id = id.to_owned();
            let live = Arc::clone(&live);
            let peak = Arc::clone(&peak);
            Box::pin(async move {
                let now = live.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(now, Ordering::SeqCst);
                Ok(TrackedEngine {
                    id,
                    live_counter: live,
                })
            })
        })
    }

    #[tokio::test]
    async fn lru_eviction_skips_busy_engine_and_never_exceeds_max_loaded() {
        let live = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let pool = ModelPool::new(2, noop_evict);
        pool.set_loader_sync(tracked_loader(Arc::clone(&live), Arc::clone(&peak)));

        // Load A (oldest) and keep it BUSY via an active RAII lease.
        let lease_a = pool.get_or_load_lease("model-a").await.unwrap();
        assert_eq!(lease_a.id, "model-a");
        assert_eq!(pool.active_requests("model-a"), 1);

        // Load B (newer) and immediately drop its handle so B is IDLE.
        {
            let b = pool.get_or_load("model-b").await.unwrap();
            assert_eq!(b.id, "model-b");
        }
        assert_eq!(pool.active_requests("model-b"), 0);

        // Loading C must skip busy A (even though A is older!) and evict idle B BEFORE loading C.
        let lease_c = pool.get_or_load_lease("model-c").await.unwrap();
        assert_eq!(lease_c.id, "model-c");
        assert!(pool.contains("model-a"), "busy model-a must not be evicted");
        assert!(!pool.contains("model-b"), "idle model-b should be evicted");
        assert!(pool.contains("model-c"));
        // Peak simultaneously live models never exceeded max_loaded (2) — no `max_loaded + 1` spike!
        assert_eq!(peak.load(Ordering::SeqCst), 2);

        // Now BOTH A and C are busy -> loading D must refuse with ServeError::Busy.
        let err = pool.get_or_load("model-d").await.err().expect("busy error");
        assert!(
            matches!(err, ServeError::Busy),
            "expected Busy, got {err:?}"
        );
        assert_eq!(peak.load(Ordering::SeqCst), 2);

        // Releasing lease_a makes A idle and eligible for eviction.
        drop(lease_a);
        assert_eq!(pool.active_requests("model-a"), 0);
        let d = pool.get_or_load("model-d").await.unwrap();
        assert_eq!(d.id, "model-d");
        assert!(!pool.contains("model-a"));
        assert!(pool.contains("model-c"));
        assert_eq!(peak.load(Ordering::SeqCst), 2);
        drop(d);
        drop(lease_c);
    }

    #[tokio::test]
    async fn concurrent_pool_reads_and_writes_never_silently_drop() {
        let live = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let pool = Arc::new(ModelPool::new(4, noop_evict));
        pool.set_loader_sync(tracked_loader(Arc::clone(&live), Arc::clone(&peak)));

        let _ = pool.get_or_load("m1").await.unwrap();
        let _ = pool.get_or_load("m2").await.unwrap();

        let mut tasks = Vec::new();
        for i in 0..16 {
            let p = Arc::clone(&pool);
            tasks.push(tokio::spawn(async move {
                for _ in 0..50 {
                    assert!(
                        p.has_loader(),
                        "has_loader must never spuriously return false"
                    );
                    let target = if i % 2 == 0 { "m1" } else { "m2" };
                    assert!(
                        p.get_cached(target).is_some(),
                        "get_cached({target}) must never silently miss under contention"
                    );
                    assert!(
                        p.latest_ready().is_some(),
                        "latest_ready must never silently return None under contention"
                    );
                    assert!(
                        p.list_loaded().len() >= 2,
                        "list_loaded must never silently return empty under contention"
                    );
                }
            }));
        }
        for t in tasks {
            t.await.unwrap();
        }
    }
}
