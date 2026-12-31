//! Unified model loading policy shared across `pmetal` CLI and `pmetal-serve`.
//!
//! Consolidates precision/encoding, in-situ quantization (ISQ), KV cache mode,
//! layer residency/placement, MoE expert offloading, and ANE execution knobs
//! into a single builder-style configuration object.

use std::path::PathBuf;

use pmetal_cache::kv_cache::CacheMode;
use pmetal_runtime::disk_embedding::PleOffloadMode;

use crate::dispatcher::DynamicModelLoadOptions;
use crate::expert_offload::ExpertOffloadOptions;
use crate::isq::IsqMode;
use crate::looped_depth::LoopedDepthConfig;
use crate::moe_routing::MoeRoutingOverride;

/// Placement strategy for decoder layers and routed experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModelPlacement {
    /// Automatically choose resident, layer-streamed, or expert-offloaded based
    /// on the available working-set budget.
    #[default]
    Auto,
    /// Keep all layers resident in unified memory.
    Resident,
    /// Pin `resident_layers` decoder layers and stream the tail from NVMe.
    LayerStreamed { resident_layers: usize },
    /// Stream routed MoE experts from NVMe/packed files/GGUF.
    ExpertOffload,
}

/// Shared, declarative policy controlling how a checkpoint is loaded and placed.
///
/// Designed as the single canonical load configuration consumed by both
/// `pmetal` CLI commands and `pmetal-serve` (Wave 3).
#[derive(Debug, Clone, PartialEq)]
pub struct ModelLoadPolicy {
    /// Keep pre-quantized (MLX/GGUF) weights packed rather than unpacking to BF16/F32.
    pub keep_quantized: bool,
    /// Optional in-situ quantization mode applied during/after loading.
    pub isq: IsqMode,
    /// Optional importance matrix path guiding AWQ norm-folding and ISQ.
    pub isq_imatrix: Option<PathBuf>,
    /// Target KV cache precision / compression mode.
    pub kv_cache_mode: CacheMode,
    /// Decoder / MoE placement strategy.
    pub placement: ModelPlacement,
    /// Explicit memory budget in bytes for automatic residency planning.
    pub memory_budget_bytes: Option<u64>,
    /// Expert offload runtime options (cache budget, eviction policy, prefetch).
    pub expert_offload: ExpertOffloadOptions,
    /// PLE / n-gram embedding table offload mode.
    pub ple_offload: PleOffloadMode,
    /// Optional donor checkpoint directory supplying PLE / n-gram weights.
    pub ple_model_dir: Option<PathBuf>,
    /// Runtime MoE routing override (top-k / α norm rescaling).
    pub moe_routing: MoeRoutingOverride,
    /// Optional looped-depth execution config (e.g. Qwen4-Exp).
    pub looped_depth: Option<LoopedDepthConfig>,
    /// Prefer Apple Neural Engine execution when available and supported.
    pub use_ane: bool,
}

impl Default for ModelLoadPolicy {
    fn default() -> Self {
        Self {
            keep_quantized: true,
            isq: IsqMode::Off,
            isq_imatrix: None,
            kv_cache_mode: CacheMode::Standard,
            placement: ModelPlacement::Auto,
            memory_budget_bytes: None,
            expert_offload: ExpertOffloadOptions::default(),
            ple_offload: PleOffloadMode::default(),
            ple_model_dir: None,
            moe_routing: MoeRoutingOverride::default(),
            looped_depth: None,
            use_ane: false,
        }
    }
}

impl ModelLoadPolicy {
    /// Start from the default inference load policy.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set whether pre-quantized checkpoints remain packed.
    #[must_use]
    pub fn keep_quantized(mut self, keep: bool) -> Self {
        self.keep_quantized = keep;
        self
    }

    /// Configure in-situ quantization mode.
    #[must_use]
    pub fn with_isq(mut self, isq: IsqMode) -> Self {
        self.isq = isq;
        self
    }

    /// Configure an importance matrix file for AWQ norm-folding and ISQ.
    #[must_use]
    pub fn with_isq_imatrix(mut self, path: PathBuf) -> Self {
        self.isq_imatrix = Some(path);
        self
    }

    /// Configure the KV cache mode.
    #[must_use]
    pub fn with_kv_cache_mode(mut self, mode: CacheMode) -> Self {
        self.kv_cache_mode = mode;
        self
    }

    /// Configure layer/expert placement.
    #[must_use]
    pub fn with_placement(mut self, placement: ModelPlacement) -> Self {
        self.placement = placement;
        self
    }

    /// Set an explicit working-set memory budget in bytes.
    #[must_use]
    pub fn with_memory_budget_bytes(mut self, budget: u64) -> Self {
        self.memory_budget_bytes = Some(budget);
        self
    }

    /// Configure MoE expert offload runtime options.
    #[must_use]
    pub fn with_expert_offload(mut self, options: ExpertOffloadOptions) -> Self {
        self.expert_offload = options;
        self
    }

    /// Configure PLE / n-gram table offload mode.
    #[must_use]
    pub fn with_ple_offload(mut self, mode: PleOffloadMode) -> Self {
        self.ple_offload = mode;
        self
    }

    /// Configure optional PLE donor checkpoint directory.
    #[must_use]
    pub fn with_ple_model_dir(mut self, dir: PathBuf) -> Self {
        self.ple_model_dir = Some(dir);
        self
    }

    /// Configure MoE routing override.
    #[must_use]
    pub fn with_moe_routing(mut self, override_cfg: MoeRoutingOverride) -> Self {
        self.moe_routing = override_cfg;
        self
    }

    /// Configure looped-depth execution.
    #[must_use]
    pub fn with_looped_depth(mut self, config: LoopedDepthConfig) -> Self {
        self.looped_depth = Some(config);
        self
    }

    /// Enable or disable Apple Neural Engine preference.
    #[must_use]
    pub fn with_ane(mut self, enabled: bool) -> Self {
        self.use_ane = enabled;
        self
    }

    /// Project this policy onto [`DynamicModelLoadOptions`].
    pub fn to_dynamic_load_options(&self) -> DynamicModelLoadOptions {
        DynamicModelLoadOptions {
            prefer_expert_offload: matches!(self.placement, ModelPlacement::ExpertOffload),
            keep_quantized: self.keep_quantized,
            ple_model_dir: self.ple_model_dir.clone(),
            ple_offload: self.ple_offload,
            moe_routing: self.moe_routing,
            looped_depth: self.looped_depth.clone(),
            isq: self.isq,
            isq_working_set_bytes: self.memory_budget_bytes,
            isq_imatrix: self.isq_imatrix.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_maps_into_dynamic_load_options() {
        let policy = ModelLoadPolicy::new()
            .keep_quantized(false)
            .with_isq(IsqMode::Q4)
            .with_placement(ModelPlacement::ExpertOffload)
            .with_memory_budget_bytes(16 << 30)
            .with_ane(true);
        let opts = policy.to_dynamic_load_options();
        assert!(!opts.keep_quantized);
        assert_eq!(opts.isq, IsqMode::Q4);
        assert_eq!(opts.isq_working_set_bytes, Some(16 << 30));
        assert!(opts.prefer_expert_offload);
        assert_eq!(policy.memory_budget_bytes, Some(16 << 30));
        assert!(policy.use_ane);
    }
}
