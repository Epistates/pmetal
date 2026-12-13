//! Hardware-adaptive MoE + PLE offload planner ("BigMoe-style" profiling).
//!
//! Inspects the unified-memory working set, safetensors/packed-expert footprint,
//! and optional SSD read throughput to size:
//! - the in-memory expert LRU cache (`expert_cache_bytes`),
//! - the page-aligned pread slab budget (`slab_bytes`),
//! - the PLE n-gram table offload policy (`ple_offload`), and
//! - the recommended prefill chunk size (`recommended_prefill_step_size`).

use std::collections::HashSet;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

use pmetal_runtime::disk_embedding::PleOffloadMode;

use crate::expert_layout::ExpertPackLayout;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;
const PROBE_READ_BYTES: usize = 4 * 1024 * 1024;
const DEFAULT_EXPERT_RECORD_BYTES: usize = 2 * 1024 * 1024;

/// Detected device memory & storage profile used for adaptive offload planning.
#[derive(Debug, Clone, PartialEq)]
pub struct HardwareProfile {
    /// Recommended GPU/unified working set in bytes.
    pub working_set_bytes: u64,
    /// Memory bandwidth in GB/s.
    pub bandwidth_gbps: f64,
    /// Optional measured sequential SSD read throughput in GB/s.
    pub ssd_read_gbps: Option<f64>,
}

impl HardwareProfile {
    /// Probe Metal device properties and optionally benchmark up to 4 MiB of
    /// sequential read throughput from `probe_dir`.
    pub fn detect(probe_dir: Option<&Path>) -> Self {
        let (working_set_bytes, bandwidth_gbps) =
            match pmetal_metal::context::MetalContext::global() {
                Ok(ctx) => {
                    let props = ctx.properties();
                    (
                        props.recommended_working_set_size,
                        props.memory_bandwidth_gbps,
                    )
                }
                Err(_) => (16 * GIB, 100.0),
            };
        let ssd_read_gbps = probe_dir.and_then(probe_dir_read_gbps);
        Self {
            working_set_bytes,
            bandwidth_gbps,
            ssd_read_gbps,
        }
    }
}

/// Adaptive memory/offload plan for a Mixture-of-Experts checkpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct AdaptiveOffloadPlan {
    /// Recommended PLE / n-gram offload mode.
    pub ple_offload: PleOffloadMode,
    /// Whether routed experts should be served via SSD offloading.
    pub offload_experts: bool,
    /// Budget in bytes for the in-memory expert LRU cache.
    pub expert_cache_bytes: usize,
    /// Budget in bytes for each pread slab window.
    pub slab_bytes: usize,
    /// Recommended prefill chunk size in tokens.
    pub recommended_prefill_step_size: usize,
    /// Estimated resident non-expert, non-PLE base weights in bytes.
    pub resident_base_bytes: u64,
    /// Total routed expert payload in bytes.
    pub total_expert_bytes: u64,
    /// Estimated fraction of routed experts that fit in the RAM LRU cache (`0.0..=1.0`).
    pub estimated_cache_coverage: f32,
}

impl AdaptiveOffloadPlan {
    /// Human-readable one-line summary for startup logging.
    pub fn summary(&self) -> String {
        format!(
            "offload_experts={} cache={} MiB ({:.1}% coverage) slab={} MiB ple={:?} prefill_step={} base={:.2} GiB experts={:.2} GiB",
            self.offload_experts,
            self.expert_cache_bytes / (1024 * 1024),
            self.estimated_cache_coverage * 100.0,
            self.slab_bytes / (1024 * 1024),
            self.ple_offload,
            self.recommended_prefill_step_size,
            self.resident_base_bytes as f64 / GIB as f64,
            self.total_expert_bytes as f64 / GIB as f64,
        )
    }
}

/// Build an adaptive offload plan from a model directory, optional packed
/// experts directory, target context length, active `top_k`, and detected hardware.
pub fn plan_moe_offload(
    model_dir: &Path,
    experts_dir: Option<&Path>,
    context_len: usize,
    top_k: usize,
    hardware: &HardwareProfile,
) -> AdaptiveOffloadPlan {
    let sizes = inspect_checkpoint_sizes(model_dir, experts_dir);
    let kv_estimate_bytes = estimate_kv_bytes(model_dir, context_len);
    plan_moe_offload_from_sizes(
        sizes.resident_base_bytes,
        sizes.ple_bytes,
        sizes.total_expert_bytes,
        sizes.expert_size,
        kv_estimate_bytes,
        experts_dir.is_some(),
        top_k,
        hardware,
    )
}

/// Pure sizing core of [`plan_moe_offload`], separated for deterministic testing.
#[allow(clippy::too_many_arguments)]
pub fn plan_moe_offload_from_sizes(
    resident_base_bytes: u64,
    ple_bytes: u64,
    total_expert_bytes: u64,
    expert_size: usize,
    kv_estimate_bytes: u64,
    has_experts_dir: bool,
    top_k: usize,
    hardware: &HardwareProfile,
) -> AdaptiveOffloadPlan {
    let working_set = hardware.working_set_bytes.max(4 * GIB);
    let usable_budget = ((working_set as f64) * 0.75) as u64;
    let activation_headroom = if working_set <= 24 * GIB {
        512 * MIB
    } else if working_set <= 48 * GIB {
        GIB
    } else {
        2 * GIB
    };

    let recommended_prefill_step_size = if working_set <= 24 * GIB {
        512
    } else if working_set <= 48 * GIB {
        1024
    } else {
        2048
    };

    let fixed_footprint = resident_base_bytes
        .saturating_add(kv_estimate_bytes)
        .saturating_add(activation_headroom);
    let headroom = usable_budget.saturating_sub(fixed_footprint);

    let ple_offload = if ple_bytes == 0 {
        PleOffloadMode::Auto
    } else if ple_bytes > 4 * GIB || ple_bytes > headroom / 2 {
        PleOffloadMode::On
    } else {
        PleOffloadMode::Auto
    };

    let ple_resident_cost = if matches!(ple_offload, PleOffloadMode::On) {
        0
    } else {
        ple_bytes
    };
    let expert_headroom = headroom.saturating_sub(ple_resident_cost);

    let offload_experts = if has_experts_dir {
        true
    } else {
        total_expert_bytes > expert_headroom && total_expert_bytes > 0
    };

    let effective_expert_size = expert_size.max(64 * 1024);
    let slab_min = top_k
        .max(16)
        .saturating_mul(effective_expert_size)
        .saturating_mul(4);
    let slab_cap = if working_set <= 24 * GIB {
        128 * MIB as usize
    } else if working_set <= 48 * GIB {
        256 * MIB as usize
    } else {
        1024 * MIB as usize
    };
    let slab_bytes = slab_min.max(64 * MIB as usize).min(slab_cap);

    let expert_cache_bytes = if !offload_experts || total_expert_bytes == 0 {
        0
    } else {
        // Reserve slab_bytes out of expert_headroom before sizing the RAM LRU cache.
        let cache_budget = expert_headroom
            .saturating_sub(slab_bytes as u64)
            .min(total_expert_bytes);
        let slots = (cache_budget as usize) / effective_expert_size;
        slots.saturating_mul(effective_expert_size)
    };

    let estimated_cache_coverage = if total_expert_bytes == 0 {
        0.0
    } else if !offload_experts {
        1.0
    } else {
        (expert_cache_bytes as f64 / total_expert_bytes as f64).clamp(0.0, 1.0) as f32
    };

    AdaptiveOffloadPlan {
        ple_offload,
        offload_experts,
        expert_cache_bytes,
        slab_bytes,
        recommended_prefill_step_size,
        resident_base_bytes,
        total_expert_bytes,
        estimated_cache_coverage,
    }
}

struct CheckpointSizes {
    resident_base_bytes: u64,
    ple_bytes: u64,
    total_expert_bytes: u64,
    expert_size: usize,
}

fn inspect_checkpoint_sizes(model_dir: &Path, experts_dir: Option<&Path>) -> CheckpointSizes {
    let mut resident_base_bytes = 0u64;
    let mut ple_bytes = 0u64;
    let mut total_expert_bytes = 0u64;
    let mut expert_size = DEFAULT_EXPERT_RECORD_BYTES;

    if let Some(dir) = experts_dir
        && let Ok(layout) = ExpertPackLayout::load(dir)
    {
        expert_size = layout.expert_size.max(1);
        total_expert_bytes = (layout.num_layers as u64)
            .saturating_mul(layout.num_experts as u64)
            .saturating_mul(layout.expert_size as u64);
    }

    let mut shard_files: HashSet<String> = HashSet::new();
    let index_path = model_dir.join("model.safetensors.index.json");
    if let Ok(raw) = std::fs::read_to_string(&index_path)
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
        && let Some(map) = val.get("weight_map").and_then(|w| w.as_object())
    {
        for file in map.values().filter_map(|v| v.as_str()) {
            shard_files.insert(file.to_string());
        }
    } else if model_dir.join("model.safetensors").exists() {
        shard_files.insert("model.safetensors".to_string());
    }

    let mut parsed_any = false;
    for shard in &shard_files {
        let path = model_dir.join(shard);
        if let Ok(tensors) = read_safetensors_tensor_sizes(&path) {
            parsed_any = true;
            for (name, bytes) in tensors {
                if name.contains(".ngram_embedding.") || name.contains("embed_tokens_per_layer") {
                    ple_bytes = ple_bytes.saturating_add(bytes);
                } else if name.contains(".mlp.experts.") || name.contains(".mlp.switch_mlp.") {
                    if experts_dir.is_none() {
                        total_expert_bytes = total_expert_bytes.saturating_add(bytes);
                    }
                } else if !name.starts_with("model.visual.")
                    && !name.starts_with("visual.")
                    && !name.starts_with("vision_tower.")
                    && !name.starts_with("model.vision_tower.")
                    && !name.starts_with("mtp.")
                    && !name.contains(".mtp.")
                {
                    resident_base_bytes = resident_base_bytes.saturating_add(bytes);
                }
            }
        }
    }

    if !parsed_any {
        // Fallback: sum file sizes if headers couldn't be parsed.
        for shard in &shard_files {
            if let Ok(meta) = std::fs::metadata(model_dir.join(shard)) {
                resident_base_bytes = resident_base_bytes.saturating_add(meta.len());
            }
        }
    }

    CheckpointSizes {
        resident_base_bytes,
        ple_bytes,
        total_expert_bytes,
        expert_size,
    }
}

fn read_safetensors_tensor_sizes(path: &Path) -> std::io::Result<Vec<(String, u64)>> {
    let mut file = std::fs::File::open(path)?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > 128 * 1024 * 1024 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid safetensors header length",
        ));
    }
    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut header_bytes)?;
    let meta: serde_json::Value = serde_json::from_slice(&header_bytes)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let Some(obj) = meta.as_object() else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(obj.len());
    for (name, info) in obj {
        if name == "__metadata__" {
            continue;
        }
        if let Some(offsets) = info.get("data_offsets").and_then(|v| v.as_array())
            && offsets.len() == 2
            && let (Some(start), Some(end)) = (offsets[0].as_u64(), offsets[1].as_u64())
        {
            out.push((name.clone(), end.saturating_sub(start)));
        }
    }
    Ok(out)
}

fn estimate_kv_bytes(model_dir: &Path, context_len: usize) -> u64 {
    let Ok(raw) = std::fs::read_to_string(model_dir.join("config.json")) else {
        return 256 * MIB;
    };
    let Ok(root) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return 256 * MIB;
    };
    let cfg = root.get("text_config").unwrap_or(&root);
    let num_layers = cfg
        .get("num_hidden_layers")
        .and_then(|v| v.as_u64())
        .unwrap_or(32);
    let attn_interval = cfg
        .get("full_attention_interval")
        .and_then(|v| v.as_u64())
        .unwrap_or(1)
        .max(1);
    let attn_layers = if cfg.get("linear_num_key_heads").is_some() {
        (num_layers / attn_interval).max(1)
    } else {
        num_layers
    };
    let kv_heads = cfg
        .get("num_key_value_heads")
        .and_then(|v| v.as_u64())
        .unwrap_or(2);
    let head_dim = cfg.get("head_dim").and_then(|v| v.as_u64()).unwrap_or(128);
    // 2 tensors (K+V) * 2 bytes (bf16/fp16) per token per attention layer.
    attn_layers
        .saturating_mul(kv_heads)
        .saturating_mul(head_dim)
        .saturating_mul(4)
        .saturating_mul(context_len as u64)
}

fn probe_dir_read_gbps(dir: &Path) -> Option<f64> {
    let target = ["layer_00.bin", "model.safetensors"]
        .into_iter()
        .map(|name| dir.join(name))
        .find(|p| p.is_file())
        .or_else(|| {
            std::fs::read_dir(dir)
                .ok()?
                .filter_map(Result::ok)
                .map(|e| e.path())
                .find(|p| {
                    p.is_file()
                        && matches!(
                            p.extension().and_then(|e| e.to_str()),
                            Some("bin") | Some("safetensors")
                        )
                })
        })?;
    let mut file = std::fs::File::open(target).ok()?;
    let mut buf = vec![0u8; PROBE_READ_BYTES];
    let started = Instant::now();
    let n = file.read(&mut buf).ok()?;
    let secs = started.elapsed().as_secs_f64();
    if n == 0 || secs <= 0.0 {
        return None;
    }
    Some((n as f64 / 1e9) / secs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constrained_16gb_mac_plans_offload_and_streaming_ple() {
        // 16 GB MacBook running a 36 GB Q4 Qwen4-35B-A3B checkpoint (~4 GB base, ~14 GB PLE, ~18 GB experts).
        let hw = HardwareProfile {
            working_set_bytes: 16 * GIB,
            bandwidth_gbps: 150.0,
            ssd_read_gbps: Some(5.0),
        };
        let plan = plan_moe_offload_from_sizes(
            4 * GIB,
            14 * GIB,
            18 * GIB,
            1024 * 1024,
            512 * MIB,
            true,
            16, // WYN k=16
            &hw,
        );
        assert!(plan.offload_experts);
        assert_eq!(plan.ple_offload, PleOffloadMode::On);
        assert_eq!(plan.recommended_prefill_step_size, 512);
        assert!(plan.expert_cache_bytes > 0);
        assert!(plan.expert_cache_bytes < 18 * GIB as usize);
        assert!(plan.slab_bytes >= 64 * MIB as usize);
        assert!(plan.estimated_cache_coverage > 0.0 && plan.estimated_cache_coverage < 1.0);
    }

    #[test]
    fn large_128gb_mac_keeps_full_expert_cache_and_2048_prefill() {
        let hw = HardwareProfile {
            working_set_bytes: 128 * GIB,
            bandwidth_gbps: 800.0,
            ssd_read_gbps: Some(7.0),
        };
        let plan =
            plan_moe_offload_from_sizes(8 * GIB, 2 * GIB, 18 * GIB, 1024 * 1024, GIB, true, 8, &hw);
        assert!(plan.offload_experts);
        assert_eq!(plan.recommended_prefill_step_size, 2048);
        assert_eq!(plan.expert_cache_bytes, 18 * GIB as usize);
        assert!((plan.estimated_cache_coverage - 1.0).abs() < 1e-5);
    }

    #[test]
    fn without_experts_dir_auto_detects_when_model_fits_vs_overflows() {
        let hw = HardwareProfile {
            working_set_bytes: 64 * GIB,
            bandwidth_gbps: 400.0,
            ssd_read_gbps: None,
        };
        let fits = plan_moe_offload_from_sizes(
            6 * GIB,
            0,
            12 * GIB,
            1024 * 1024,
            512 * MIB,
            false,
            8,
            &hw,
        );
        assert!(!fits.offload_experts);

        let overflows = plan_moe_offload_from_sizes(
            12 * GIB,
            0,
            80 * GIB,
            1024 * 1024,
            512 * MIB,
            false,
            8,
            &hw,
        );
        assert!(overflows.offload_experts);
    }
}
