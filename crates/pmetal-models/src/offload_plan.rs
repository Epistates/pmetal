//! Hardware-adaptive placement for MoE experts and per-layer embeddings.
//!
//! Inspects the unified-memory working set, safetensors/packed-expert footprint,
//! and optional SSD read throughput to size:
//! - the in-memory expert LRU cache (`expert_cache_bytes`),
//! - the page-aligned pread slab budget (`slab_bytes`),
//! - the PLE n-gram table offload policy (`ple_offload`), and
//! - the recommended prefill chunk size (`recommended_prefill_step_size`).

mod automatic;
pub use automatic::AutoResidencyOptions;

use std::collections::HashSet;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

use pmetal_runtime::disk_embedding::PleOffloadMode;

use crate::expert_layout::ExpertPackLayout;
use crate::expert_prefetch::{ExpertPrefetchMode, resolve_expert_prefetch};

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

    /// Cap the effective working set to an explicit RAM ceiling in GiB
    /// (matching `--target-ram-gb`).
    pub fn with_target_ram_gb(mut self, target_ram_gb: f64) -> Self {
        if target_ram_gb.is_finite() && target_ram_gb > 0.0 {
            let cap = ((target_ram_gb * GIB as f64) as u64).max(4 * GIB);
            self.working_set_bytes = self.working_set_bytes.min(cap);
        }
        self
    }

    /// Resolve whether async background MoE expert prefetching should be enabled
    /// for `mode` on this hardware profile.
    pub fn should_prefetch_experts(&self, mode: ExpertPrefetchMode) -> bool {
        resolve_expert_prefetch(mode, self)
    }

    /// Recommend an explicit [`ExpertPrefetchMode`] (`On` or `Off`) for this
    /// hardware profile based on UMA bandwidth and measured SSD throughput.
    pub fn recommended_expert_prefetch(&self) -> ExpertPrefetchMode {
        if resolve_expert_prefetch(ExpertPrefetchMode::Auto, self) {
            ExpertPrefetchMode::On
        } else {
            ExpertPrefetchMode::Off
        }
    }
}

/// Calibrated MoE offloading & residency-bias routing policy.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct OffloadPolicy {
    /// Selected logit bonus for RAM-resident experts (`0.0` = exact routing).
    pub residency_bias: f32,
    /// Recommended host RAM cache budget in MiB.
    pub expert_cache_mb: usize,
    /// Cache eviction policy (`lfu` or `lru`).
    pub policy: crate::expert_offload::ExpertCachePolicy,
    /// Whether to `mlock`-pin the expert cache arena.
    pub pin_memory: bool,
    /// Simulated expert cache hit rate (`0.0..=1.0`) under this policy.
    pub estimated_hit_rate: f64,
    /// Mean per-token routing probability-mass KL divergence vs. unbiased top-k.
    pub estimated_kl_delta: f64,
}

/// Three-phase workload calibration (`Profile -> Calibrate -> Tournament`) for
/// residency-bias MoE routing under an explicit routing KL quality budget.
///
/// Given per-token router logits (`router_traces`), an expert RAM slot budget
/// (`resident_slots`), active `top_k`, and `quality_budget_kl`, sweeps candidate
/// biases `[0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]` on an LFU simulator and picks
/// the highest-hit-rate policy within `quality_budget_kl`.
pub fn calibrate_residency_bias(
    router_traces: &[Vec<f32>],
    resident_slots: usize,
    top_k: usize,
    quality_budget_kl: f64,
) -> OffloadPolicy {
    use std::collections::HashMap;

    const CANDIDATE_BIASES: [f32; 7] = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0];
    let fallback = OffloadPolicy {
        residency_bias: 0.0,
        expert_cache_mb: 0,
        policy: crate::expert_offload::ExpertCachePolicy::Lfu,
        pin_memory: true,
        estimated_hit_rate: 0.0,
        estimated_kl_delta: 0.0,
    };
    if router_traces.is_empty() || resident_slots == 0 || top_k == 0 {
        return fallback;
    }

    let mut best: Option<OffloadPolicy> = None;
    for &bias in &CANDIDATE_BIASES {
        // Simple LFU residency simulator over `router_traces`.
        let mut counts: HashMap<usize, u64> = HashMap::new();
        let mut resident: Vec<usize> = Vec::with_capacity(resident_slots);
        let mut hits = 0u64;
        let mut lookups = 0u64;
        let mut kl_sum = 0.0f64;

        for logits in router_traces {
            if logits.is_empty() {
                continue;
            }
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f64> = logits
                .iter()
                .map(|&l| f64::from((l - max_l).exp()))
                .collect();
            let sum_e: f64 = exps.iter().sum::<f64>().max(1e-12);
            let probs: Vec<f64> = exps.into_iter().map(|e| e / sum_e).collect();

            // Unbiased top-k mass
            let mut exact_order: Vec<usize> = (0..logits.len()).collect();
            exact_order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
            let k = top_k.min(logits.len());
            let exact_mass: f64 = exact_order[..k]
                .iter()
                .map(|&i| probs[i])
                .sum::<f64>()
                .max(1e-12);

            // Biased top-k selection
            let mut biased_order: Vec<usize> = (0..logits.len()).collect();
            biased_order.sort_by(|&a, &b| {
                let la = logits[a] + if resident.contains(&a) { bias } else { 0.0 };
                let lb = logits[b] + if resident.contains(&b) { bias } else { 0.0 };
                lb.total_cmp(&la)
            });
            let chosen_mass: f64 = biased_order[..k]
                .iter()
                .map(|&i| probs[i])
                .sum::<f64>()
                .max(1e-12);

            // Routing mass KL surrogate: log(exact_mass / chosen_mass) >= 0
            kl_sum += (exact_mass / chosen_mass).ln().max(0.0);

            for &e in &biased_order[..k] {
                lookups += 1;
                if resident.contains(&e) {
                    hits += 1;
                } else if resident.len() < resident_slots {
                    resident.push(e);
                } else if let Some((pos, _)) = resident
                    .iter()
                    .enumerate()
                    .min_by_key(|&(_, id)| counts.get(id).copied().unwrap_or(0))
                {
                    resident[pos] = e;
                }
                *counts.entry(e).or_insert(0) += 1;
            }
        }

        let hit_rate = if lookups > 0 {
            hits as f64 / lookups as f64
        } else {
            0.0
        };
        let kl_delta = kl_sum / (router_traces.len().max(1) as f64);
        if kl_delta <= quality_budget_kl {
            let cand = OffloadPolicy {
                residency_bias: bias,
                expert_cache_mb: 0,
                policy: crate::expert_offload::ExpertCachePolicy::Lfu,
                pin_memory: true,
                estimated_hit_rate: hit_rate,
                estimated_kl_delta: kl_delta,
            };
            if best
                .as_ref()
                .is_none_or(|b| cand.estimated_hit_rate > b.estimated_hit_rate + 1e-9)
            {
                best = Some(cand);
            }
        }
    }

    best.unwrap_or(fallback)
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
    /// Whether async background MoE expert prefetching is recommended on this hardware.
    pub expert_prefetch: bool,
}

impl AdaptiveOffloadPlan {
    /// Human-readable one-line summary for startup logging.
    pub fn summary(&self) -> String {
        format!(
            "offload_experts={} cache={} MiB ({:.1}% coverage) slab={} MiB prefetch={} ple={:?} prefill_step={} base={:.2} GiB experts={:.2} GiB",
            self.offload_experts,
            self.expert_cache_bytes / (1024 * 1024),
            self.estimated_cache_coverage * 100.0,
            self.slab_bytes / (1024 * 1024),
            self.expert_prefetch,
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

    let expert_prefetch =
        offload_experts && hardware.should_prefetch_experts(ExpertPrefetchMode::Auto);

    AdaptiveOffloadPlan {
        ple_offload,
        offload_experts,
        expert_cache_bytes,
        slab_bytes,
        recommended_prefill_step_size,
        resident_base_bytes,
        total_expert_bytes,
        estimated_cache_coverage,
        expert_prefetch,
    }
}

struct CheckpointSizes {
    resident_base_bytes: u64,
    ple_bytes: u64,
    total_expert_bytes: u64,
    expert_size: usize,
}

fn routed_layer(name: &str) -> Option<&str> {
    let (layer, key) = name
        .strip_prefix("layers.")
        .or_else(|| name.split_once(".layers.").map(|(_, rest)| rest))
        .and_then(|rest| rest.split_once('.'))?;
    if [
        "moe.experts.",
        "moe.switch_mlp.",
        "mlp.experts.",
        "mlp.switch_mlp.",
        "experts.",
        "block_sparse_moe.experts.",
        "block_sparse_moe.switch_mlp.",
        "block_sparse_moe.input_linear.",
        "block_sparse_moe.output_linear.",
        "feed_forward.experts.",
        "feed_forward.switch_mlp.",
        "mixer.experts.",
        "mixer.switch_mlp.",
    ]
    .iter()
    .any(|prefix| key.starts_with(prefix))
        && !name.contains(".mtp.")
        && !name.starts_with("mtp.")
    {
        Some(layer)
    } else {
        None
    }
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

    let packed_layout = total_expert_bytes > 0;
    let mut nvfp4_records = 0u64;
    let mut routed_layers = HashSet::new();
    let single = "model.safetensors";
    let index = if model_dir.join(single).is_file() {
        None
    } else {
        pmetal_core::safetensors_index::ShardIndex::read(
            &model_dir.join("model.safetensors.index.json"),
        )
        .ok()
    };
    let shard_files = index
        .as_ref()
        .map_or_else(|| vec![single], |idx| idx.shards());

    let mut parsed_any = false;
    for shard in &shard_files {
        let path = model_dir.join(shard);
        if let Ok(tensors) = read_safetensors_tensor_sizes(&path) {
            parsed_any = true;
            for (name, bytes) in tensors {
                if index
                    .as_ref()
                    .is_some_and(|idx| idx.shard_of(&name) != Some(*shard))
                {
                    continue;
                }
                if name.contains(".ngram_embedding.") || name.contains("embed_tokens_per_layer") {
                    ple_bytes = ple_bytes.saturating_add(bytes);
                } else if let Some(layer) = routed_layer(&name) {
                    if !packed_layout && !name.ends_with(".input_global_scale") {
                        routed_layers.insert(layer.to_owned());
                        nvfp4_records += u64::from(name.ends_with(".w1.weight_packed"));
                        total_expert_bytes = total_expert_bytes.saturating_add(bytes);
                    }
                } else if !name.starts_with("model.visual.")
                    && !name.starts_with("visual.")
                    && !name.starts_with("vision_tower.")
                    && !name.starts_with("patch_merge_mlp.")
                    && !name.starts_with("multi_modal_projector.")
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

    // Direct streams keep the original representation, including scale and bias
    // tensors. Count sparse layers only, since hybrid models skip some layers.
    let mut records = nvfp4_records;
    if records == 0
        && !routed_layers.is_empty()
        && let Ok(data) = std::fs::read(model_dir.join("config.json"))
        && let Ok(root) = serde_json::from_slice::<serde_json::Value>(&data)
    {
        let cfg = root.get("text_config").unwrap_or(&root);
        if let Some(n) = ["num_experts", "n_routed_experts", "num_local_experts"]
            .iter()
            .find_map(|k| cfg[k].as_u64())
        {
            records = n.saturating_mul(routed_layers.len() as u64);
        }
    }
    if let Some(bytes) = total_expert_bytes.checked_div(records) {
        expert_size = bytes.max(1) as usize;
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
    // MiniMax stores one extra index key and a single dummy value per layer.
    let index_bytes = cfg
        .pointer("/sparse_attention_config/sparse_index_dim")
        .and_then(|v| v.as_u64())
        .map_or(0, |dim| {
            dim.saturating_add(1)
                .saturating_mul(2)
                .saturating_mul(num_layers)
        });
    // 2 tensors (K+V) * 2 bytes (bf16/fp16) per token per attention layer.
    attn_layers
        .saturating_mul(kv_heads)
        .saturating_mul(head_dim)
        .saturating_mul(4)
        .saturating_add(index_bytes)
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
    fn sparse_records_exclude_shared_weights_and_dense_layers() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"text_config":{"num_local_experts":2,"num_hidden_layers":8}}"#,
        )
        .unwrap();
        let header = serde_json::to_vec(&serde_json::json!({
            "model.layers.2.feed_forward.experts.gate_up_proj":{"data_offsets":[0,512]},
            "model.layers.5.feed_forward.experts.gate_up_proj":{"data_offsets":[512,1024]},
            "model.layers.5.feed_forward.shared_experts.gate_proj.weight":{"data_offsets":[1024,1088]}
        })).unwrap();
        let mut data = (header.len() as u64).to_le_bytes().to_vec();
        data.extend(header);
        std::fs::write(dir.path().join("model.safetensors"), data).unwrap();
        let sizes = inspect_checkpoint_sizes(dir.path(), Some(dir.path()));
        assert_eq!(sizes.resident_base_bytes, 64);
        assert_eq!(sizes.total_expert_bytes, 1024);
        assert_eq!(sizes.expert_size, 256);
    }

    #[test]
    fn native_minimax_experts_and_index_cache_are_accounted_separately() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            include_str!("../tests/fixtures/minimax_sparse.json"),
        )
        .unwrap();
        let header=serde_json::to_vec(&serde_json::json!({
            "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_packed":{"data_offsets":[0,512]},
            "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_scale":{"data_offsets":[512,576]},
            "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_global_scale":{"data_offsets":[576,580]},
            "language_model.model.layers.1.block_sparse_moe.experts.0.w1.input_global_scale":{"data_offsets":[580,584]},
            "language_model.model.layers.1.block_sparse_moe.shared_experts.gate_proj.weight":{"data_offsets":[584,648]}
        })).unwrap();
        let mut data = (header.len() as u64).to_le_bytes().to_vec();
        data.extend(header);
        std::fs::write(dir.path().join("model.safetensors"), data).unwrap();
        let sizes = inspect_checkpoint_sizes(dir.path(), Some(dir.path()));
        assert_eq!(sizes.resident_base_bytes, 64);
        assert_eq!(sizes.total_expert_bytes, 580);
        assert_eq!(sizes.expert_size, 580);
        assert_eq!(
            estimate_kv_bytes(dir.path(), 32),
            32 * 2 * (2 * 16 * 4 + 17 * 2)
        );
    }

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
        assert!(!plan.expert_prefetch);
        assert_eq!(hw.recommended_expert_prefetch(), ExpertPrefetchMode::Off);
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
        assert!(plan.expert_prefetch);
        assert_eq!(hw.recommended_expert_prefetch(), ExpertPrefetchMode::On);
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

    #[test]
    fn with_target_ram_gb_caps_working_set_and_calibrates_residency_bias() {
        let hw = HardwareProfile {
            working_set_bytes: 128 * GIB,
            bandwidth_gbps: 800.0,
            ssd_read_gbps: Some(7.0),
        }
        .with_target_ram_gb(16.0);
        assert_eq!(hw.working_set_bytes, 16 * GIB);

        // Traces where expert 0 is persistently warm and experts 2/3 fluctuate closely.
        let mut traces = Vec::new();
        for i in 0..24 {
            let alt = if i % 2 == 0 { 1.5 } else { 1.2 };
            let other = if i % 2 == 0 { 1.2 } else { 1.5 };
            traces.push(vec![2.5, alt, other, -1.0]);
        }
        let policy = calibrate_residency_bias(&traces, 2, 2, 0.25);
        assert!(
            policy.residency_bias > 0.0,
            "expected positive bias: {policy:?}"
        );
        assert!(policy.estimated_kl_delta <= 0.25);
        assert!(policy.estimated_hit_rate >= 0.5);
    }
}
