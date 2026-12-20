//! Shared training orchestrator: the one pipeline behind `pmetal train`, the
//! TUI, the GUI, the MCP server and the Python bindings.
//!
//! [`run_training`] is the single entry point. It handles:
//! - Model/dataset resolution (HF download or local path)
//! - Tokenization with chat template detection
//! - ANE training path (with GPU fallback)
//! - QLoRA and standard LoRA paths
//! - All dispatch modes: packed, compiled, metal-fused, standard
//! - Adaptive LR, checkpointing, metrics callbacks

use std::path::{Path, PathBuf};

/// The sections of a training config file, loaded and checked by `pmetal-core`.
pub use pmetal_core::FullTrainingConfig;
use pmetal_core::jobs::{Explicit, FileSection, file_key_flag};
use pmetal_core::{ConfigValidator, LoraConfig, TrainingCallback, TrainingConfig, TrainingInfo};
use pmetal_data::{
    DataLoaderConfig, DatasetColumnConfig, DatasetFormat, DatasetSource, Tokenizer,
    TrainingDataset, resolve_dataset_source,
};
use pmetal_lora::{DynamicLoraModel, QLoraConfig, QLoraScheme, TrainableModel};
use pmetal_models::WeightFormat;
use pmetal_runtime::compat::ModuleParametersExt;

use crate::full_finetune::{self, FullFineTuneConfig};
use crate::{
    AdaptiveLrConfig, CheckpointManager, MetricsJsonCallback, TrainingLoop, TrainingLoopConfig,
};

#[cfg(feature = "distributed")]
type DistributedSyncOption = Option<crate::distributed_bridge::DistributedMode>;
#[cfg(not(feature = "distributed"))]
type DistributedSyncOption = Option<()>;

#[cfg(feature = "distributed")]
fn take_distributed_sync(sync: &mut DistributedSyncOption) -> DistributedSyncOption {
    sync.take()
}

#[cfg(not(feature = "distributed"))]
fn take_distributed_sync(_: &mut DistributedSyncOption) -> DistributedSyncOption {
    None
}

#[cfg(feature = "distributed")]
fn attach_distributed_sync(training_loop: &mut TrainingLoop, sync: DistributedSyncOption) {
    if let Some(mode) = sync {
        training_loop.set_distributed_mode(mode);
    }
}

#[cfg(not(feature = "distributed"))]
fn attach_distributed_sync(_: &mut TrainingLoop, _: DistributedSyncOption) {}

mod ane;
mod config;
mod io;
mod paths;
mod phase;
mod run;

#[allow(unused_imports)]
use ane::*;
#[allow(unused_imports)]
use config::*;
pub use config::{
    DispatchConfig, QLoraOrchConfig, QatOrchConfig, QuantizationScheme, TrainingJobConfig,
};
#[allow(unused_imports)]
pub(crate) use io::resolve_model_path;
#[allow(unused_imports)]
use io::*;
pub use io::{format_param_count, resolve_dataset_path, save_adapter};
#[allow(unused_imports)]
use paths::*;
#[allow(unused_imports)]
use phase::*;
pub use phase::{PhaseCallback, TrainingPhase, TrainingResult};
pub use run::run_training;

#[cfg(test)]
mod tests;
