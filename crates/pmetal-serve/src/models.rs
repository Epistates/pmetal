//! The models a server holds, each in a slot that is empty until the model
//! has loaded.
//!
//! A server can hold a language model, a text-to-speech model and so on, each
//! named by the id requests use for it. A slot starts loading (the server
//! answers `503` with `Retry-After` for its model) and is filled once, when the
//! model has loaded and warmed up; from then on requests reach it without a
//! lock.

use crate::error::{ServeError, ServeResult};
use std::sync::{Arc, OnceLock};

/// One served model: its id, and the engine once it is ready.
pub struct ModelSlot<T> {
    id: String,
    engine: OnceLock<Arc<T>>,
    created: OnceLock<i64>,
}

impl<T> ModelSlot<T> {
    /// A slot for model `id`, still loading.
    pub fn loading(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            engine: OnceLock::new(),
            created: OnceLock::new(),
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
        if self.engine.set(Arc::new(engine)).is_ok() {
            let _ = self.created.set(chrono::Utc::now().timestamp());
        }
    }

    /// The id requests name this model by.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Whether the model has loaded.
    pub fn is_ready(&self) -> bool {
        self.engine.get().is_some()
    }

    /// When the model became ready (Unix seconds), once it has.
    pub fn created(&self) -> Option<i64> {
        self.created.get().copied()
    }

    /// The engine, or [`ServeError::ModelLoading`] while it loads.
    pub fn get(&self) -> ServeResult<&Arc<T>> {
        self.engine
            .get()
            .ok_or_else(|| ServeError::ModelLoading(self.id.clone()))
    }
}
