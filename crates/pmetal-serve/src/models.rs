//! The models a server holds, each in a slot that is empty until the model
//! has loaded.
//!
//! A server can hold a language model, a text-to-speech model and so on, each
//! named by the id requests use for it. A slot starts loading (the server
//! answers `503` with `Retry-After` for its model) and is filled once, when the
//! model has loaded and warmed up; from then on requests reach it without a
//! lock. A slot is a shared handle: the server reads it while the loader that
//! holds a clone fills it.

use crate::error::{ServeError, ServeResult};
use std::sync::{Arc, OnceLock};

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
    /// The image super-resolution model (`/v1/images/upscale`).
    #[cfg(feature = "image")]
    pub image_upscale: Option<ModelSlot<crate::image_upscale::ImageUpscaleEngine>>,
    /// The text-to-song music model (`/v1/audio/music`).
    #[cfg(feature = "music")]
    pub music: Option<ModelSlot<crate::music::MusicEngine>>,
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
            image_upscale: None,
            #[cfg(feature = "music")]
            music: None,
        }
    }
}
