//! Header-only placement for the shared inference and serving paths.
use super::{HardwareProfile, MIB, routed_layer};
use crate::dispatcher::{DynamicModel, DynamicModelLoadOptions, ModelArchitecture};
use crate::expert_offload::{ExpertCachePolicy, ExpertOffloadOptions, PAGE, RETAINED_SLABS};
use crate::expert_prefetch::{ExpertPrefetchMode, resolve_expert_prefetch};
use pmetal_runtime::{compat::Exception, disk_embedding::PleOffloadMode};
use std::{collections::HashSet, path::Path};

/// Preferences for automatic placement. None of these change routing logits.
#[derive(Clone, Copy, Debug, Default)]
pub struct AutoResidencyOptions {
    /// Reserve space for the lazy Glimmer image encoder alongside the decoder.
    pub reserve_glimmer_vision: bool,
    /// Preserve explicitly requested table placement on PLE models.
    pub ple_offload: PleOffloadMode,
    /// Upper limit on the expert cache. Zero disables caching.
    pub expert_cache_bytes: Option<usize>,
    /// Override the runtime's default eviction policy.
    pub policy: Option<ExpertCachePolicy>,
    /// Request page locking for the expert cache.
    pub pin_memory: bool,
    /// Override expert prefetch selection.
    pub prefetch: Option<ExpertPrefetchMode>,
}

#[derive(Debug, Default)]
struct Footprint {
    fixed: u64,
    ple: u64,
    experts: u64,
    record: u64,
    top_k: u64,
    kv: u64,
}

fn inspect(dir: &Path, context: usize, sequences: usize) -> Result<Footprint, Exception> {
    let raw = std::fs::read_to_string(dir.join("config.json"))
        .map_err(|e| Exception::custom(e.to_string()))?;
    let root = crate::dispatcher::config_value(&raw)?;
    let cfg = root.get("text_config").unwrap_or(&root);
    let get = |name: &str| cfg[name].as_u64().filter(|n| *n > 0);
    let mut size = Footprint::default();
    let mut sparse = HashSet::new();
    // A partial or stale index must fail before we choose resident loading.
    for shard in
        crate::layer_stream::stream_shards(dir).map_err(|e| Exception::custom(e.to_string()))?
    {
        for (name, info) in shard.tensors {
            let bytes = (info.data_offsets.1 - info.data_offsets.0) as u64;
            let target =
                if name.contains(".ngram_embedding.") || name.contains("embed_tokens_per_layer") {
                    &mut size.ple
                } else if let Some(layer) = routed_layer(&name) {
                    sparse.insert(layer.to_owned());
                    &mut size.experts
                } else {
                    &mut size.fixed
                };
            *target = target.saturating_add(bytes);
        }
    }
    if size.experts > 0 {
        let n = ["num_experts", "n_routed_experts", "num_local_experts"]
            .into_iter()
            .find_map(get)
            .ok_or_else(|| {
                Exception::custom("missing routed expert count for automatic placement")
            })?;
        size.top_k = [
            "num_experts_per_tok",
            "top_k_experts",
            "moe_top_k",
            "num_selected_experts",
        ]
        .into_iter()
        .find_map(get)
        .unwrap_or(n);
        if size.top_k > n {
            return Err(Exception::custom("routing top-k exceeds expert count"));
        }
        size.record = size
            .experts
            .div_ceil((sparse.len() as u64).saturating_mul(n));
    }
    let layers =
        get("num_hidden_layers").ok_or_else(|| Exception::custom("missing decoder depth"))?;
    let heads = get("num_attention_heads")
        .ok_or_else(|| Exception::custom("missing attention head count"))?;
    let kv_heads = get("num_key_value_heads").unwrap_or(heads);
    let width = get("head_dim")
        .or_else(|| get("hidden_size").map(|h| h.div_ceil(heads)))
        .ok_or_else(|| Exception::custom("missing attention head width"))?;
    // Full-history F32 cache, including index slots. Count all decoder
    // layers conservatively when the checkpoint omits its layer schedule.
    let full = cfg["layer_types"]
        .as_array()
        .filter(|v| v.len() as u64 == layers)
        .map_or(layers, |types| {
            types
                .iter()
                .filter(|v| v.as_str() != Some("linear_attention"))
                .count() as u64
        });
    let index = cfg
        .pointer("/sparse_attention_config/sparse_index_dim")
        .and_then(|v| v.as_u64())
        .or_else(|| get("indexer_head_dim"))
        .map_or(0, |n| n.saturating_add(1));
    let keys = width.max(
        get("qk_nope_head_dim")
            .unwrap_or(0)
            .saturating_add(get("qk_rope_head_dim").unwrap_or(0)),
    );
    let values = get("v_head_dim").unwrap_or(width);
    let rows = kv_heads
        .saturating_mul(keys.saturating_add(values))
        .saturating_add(index);
    let state = [
        layers - full,
        get("linear_num_value_heads").unwrap_or(heads),
        get("linear_key_head_dim").unwrap_or(width),
        get("linear_value_head_dim").unwrap_or(width),
    ]
    .into_iter()
    .fold(1u64, u64::saturating_mul);
    size.kv = rows
        .saturating_mul(full)
        .saturating_mul(context as u64)
        .saturating_add(state)
        .saturating_mul(4)
        .saturating_mul(sequences as u64);
    Ok(size)
}

#[derive(Debug)]
struct Placement {
    ple: PleOffloadMode,
    stream: Option<ExpertOffloadOptions>,
    peak: u64,
}

impl Footprint {
    fn place(
        &self,
        budget: u64,
        opts: AutoResidencyOptions,
        hardware: &HardwareProfile,
    ) -> Result<Placement, Exception> {
        let usable = budget - budget.div_ceil(5);
        let mut ple = opts.ple_offload;
        let mut fixed = self.fixed.saturating_add(self.kv);
        if ple == PleOffloadMode::Auto
            && self.ple > 0
            && fixed.saturating_add(self.ple).saturating_add(self.experts) > usable
        {
            ple = PleOffloadMode::On;
        }
        if !matches!(ple, PleOffloadMode::On | PleOffloadMode::Disable) {
            fixed = fixed.saturating_add(self.ple);
        }
        let all = fixed.saturating_add(self.experts);
        if all <= usable {
            return Ok(Placement {
                ple,
                stream: None,
                peak: all,
            });
        }
        let mut runtime = ExpertOffloadOptions::default();
        let prefetch = resolve_expert_prefetch(opts.prefetch.unwrap_or(runtime.prefetch), hardware);
        let routed = self.record.saturating_mul(self.top_k);
        let aligned = |n: u64| n.div_ceil(PAGE as u64).saturating_mul(PAGE as u64);
        // One active read can coexist with all retained buffers and two
        // prefetched routes. Do not silently grow a slab beyond the budget.
        let buffers = RETAINED_SLABS as u64 + 1;
        if prefetch {
            fixed = fixed.saturating_add(routed.saturating_mul(2));
        }
        let minimum = fixed.saturating_add(aligned(routed).saturating_mul(buffers));
        if minimum > usable || routed == 0 || routed > i32::MAX as u64 - PAGE as u64 {
            return Err(Exception::custom(format!(
                "MoE placement cannot fit the base, KV and routed buffers: minimum {minimum} bytes, usable {usable} bytes after headroom. Reduce context or concurrent slots, or increase the budget"
            )));
        }
        let available = usable - fixed;
        let desired = (available / buffers / 4)
            .min(256 * MIB)
            .min(runtime.slab_bytes as u64)
            .min(self.experts)
            .max(routed);
        let slab = aligned(desired).min((available / buffers) / (PAGE as u64) * PAGE as u64);
        let overhead = fixed + buffers * slab;
        let cap = opts
            .expert_cache_bytes
            .unwrap_or(if runtime.cache_bytes == 0 {
                usize::MAX
            } else {
                runtime.cache_bytes
            });
        let cache =
            (usable - overhead).min(cap as u64).min(self.experts) / self.record * self.record;
        runtime.cache_bytes = cache as usize;
        runtime.slab_bytes = slab as usize;
        runtime.pin_memory |= opts.pin_memory;
        runtime.policy = opts.policy.unwrap_or(runtime.policy);
        runtime.prefetch = if prefetch {
            ExpertPrefetchMode::On
        } else {
            ExpertPrefetchMode::Off
        };
        runtime.adaptive_cache = cache > 0 && opts.expert_cache_bytes.is_none();
        Ok(Placement {
            ple,
            stream: Some(runtime),
            peak: overhead + cache,
        })
    }
}

impl DynamicModel {
    /// Choose resident weights, streamed decoder layers or streamed routed
    /// experts before loading checkpoint payloads. The budget is an estimate.
    pub fn load_auto_resident(
        dir: impl AsRef<Path>,
        budget: u64,
        context: usize,
        sequences: usize,
        opts: AutoResidencyOptions,
    ) -> Result<Self, Exception> {
        let dir = dir.as_ref();
        let arch = ModelArchitecture::detect(dir)?;
        if !arch.supports_moe_offload() {
            return Self::load_budgeted_decoder(
                dir,
                budget,
                context,
                sequences,
                opts.reserve_glimmer_vision,
            )
            .map(|(m, _)| m);
        }
        if budget == 0 || context == 0 || sequences == 0 {
            return Err(Exception::custom(
                "budget, context and sequences must be positive",
            ));
        }
        let footprint = inspect(dir, context, sequences)?;
        let placement = footprint.place(budget, opts, &HardwareProfile::detect(Some(dir)))?;
        tracing::info!(
            %arch,
            stream_experts = placement.stream.is_some(),
            ple = ?placement.ple,
            kv_bytes = footprint.kv,
            estimated_peak_bytes = placement.peak,
            expert_bytes = footprint.experts,
            cache_bytes = placement.stream.map_or(0, |s| s.cache_bytes),
            slab_bytes = placement.stream.map_or(0, |s| s.slab_bytes),
            "Automatic MoE residency plan"
        );
        let mut model = Self::load_with_options(
            dir,
            DynamicModelLoadOptions {
                keep_quantized: true,
                prefer_expert_offload: placement.stream.is_some(),
                ple_offload: placement.ple,
                ..Default::default()
            },
        )?;
        if let Some(runtime) = placement.stream {
            model.enable_expert_offloading_with_options(dir, runtime)?;
        } else if model.requires_expert_offloading() {
            return Err(Exception::custom(
                "checkpoint requires explicit expert offloading",
            ));
        }
        Ok(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::offload_plan::GIB;

    #[test]
    fn placement_respects_budget_and_explicit_limits() {
        let hw = HardwareProfile {
            working_set_bytes: 64 * GIB,
            bandwidth_gbps: 400.,
            ssd_read_gbps: Some(5.),
        };
        let size = Footprint {
            fixed: GIB,
            kv: GIB,
            ple: 4 * GIB,
            experts: 10 * GIB,
            record: 2 * MIB,
            top_k: 8,
        };
        let opts = AutoResidencyOptions {
            prefetch: Some(ExpertPrefetchMode::On),
            ..Default::default()
        };
        assert!(size.place(24 * GIB, opts, &hw).unwrap().stream.is_none());
        let tables_only = size.place(16 * GIB, opts, &hw).unwrap();
        assert_eq!(tables_only.ple, PleOffloadMode::On);
        assert!(tables_only.stream.is_none());
        let mixed = size.place(6 * GIB, opts, &hw).unwrap();
        let runtime = mixed.stream.unwrap();
        assert_eq!(mixed.ple, PleOffloadMode::On);
        assert!(runtime.slab_bytes >= 16 * MIB as usize);
        assert_eq!(runtime.slab_bytes % PAGE, 0);
        assert_eq!(runtime.cache_bytes % size.record as usize, 0);
        assert_eq!(
            mixed.peak,
            2 * GIB
                + 32 * MIB
                + (RETAINED_SLABS as u64 + 1) * runtime.slab_bytes as u64
                + runtime.cache_bytes as u64
        );
        assert!(mixed.peak <= 6 * GIB * 4 / 5);
        assert!(size.place(2 * GIB, opts, &hw).is_err());
        assert!(
            size.place(
                6 * GIB,
                AutoResidencyOptions {
                    ple_offload: PleOffloadMode::Off,
                    ..opts
                },
                &hw
            )
            .is_err()
        );
        let capped = size
            .place(
                6 * GIB,
                AutoResidencyOptions {
                    expert_cache_bytes: Some(0),
                    ..opts
                },
                &hw,
            )
            .unwrap();
        assert_eq!(capped.stream.unwrap().cache_bytes, 0);
    }
}
