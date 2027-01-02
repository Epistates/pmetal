//! The commands the webview can call.
//!
//! Each is a thin wrapper over [`AppState`] or a module; the rules live there.
//! Every command is listed in `build.rs`, which is what lets the capability
//! file name them one by one: a command not listed there cannot be called at
//! all.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tauri::ipc::Channel;
use tauri::{AppHandle, Emitter, Manager, State};
use tauri_plugin_dialog::DialogExt;

use crate::adapters::{self, TrainedAdapter};
use crate::datasets::{self, DatasetPeek};
use crate::error::{AppError, Result};
use crate::hub::{self, CachedDatasetInfo, DatasetSearchResult, DownloadView, HubSearchResult};
use crate::inference::{self, ChatTurn};
use crate::jobs::form::FormInfo;
use crate::jobs::kinds::{self, FieldIssue};
use crate::jobs::{EventSink, JobView, OutputLine, OutputPage, StartError, StepPage};
use crate::models::{self as app_models, CachedModel};
use crate::state::{AppState, ConfigView, SettingsPatch};
use crate::system::{self as app_system, ModelFitInfo, SystemInfo};

mod chat;
mod downloads;
mod jobs;
mod models;
mod ops;
mod platform;
mod system;

#[allow(unused_imports)]
pub use chat::*;
#[allow(unused_imports)]
pub use downloads::*;
#[allow(unused_imports)]
pub use jobs::*;
#[allow(unused_imports)]
pub use models::*;
#[allow(unused_imports)]
pub use ops::*;
#[allow(unused_imports)]
pub use platform::*;
#[allow(unused_imports)]
pub use system::*;

// Events
// ---------------------------------------------------------------------------

/// Sends job updates to the webview as Tauri events.
pub struct TauriJobEvents(pub AppHandle);

impl EventSink for TauriJobEvents {
    fn update(&self, job: &JobView) {
        let _ = self.0.emit("job-update", job);
    }

    fn output(&self, id: &str, lines: &[OutputLine]) {
        let _ = self.0.emit(
            "job-output",
            serde_json::json!({ "job_id": id, "lines": lines }),
        );
    }

    fn resync(&self) {
        let _ = self.0.emit("jobs-resync", ());
    }
}

#[cfg(test)]
mod tests;
