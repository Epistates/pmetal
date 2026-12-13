//! Automatic cluster sharding planner for multi-Mac distributed serving and
//! training.
//!
//! Combines [`crate::topology::NodeProfile`], [`crate::fabric::InterfaceKind`],
//! and [`crate::layer_assignment::assign_layers_proportional`] to choose the
//! highest-throughput feasible parallelism strategy for a model on a given
//! cluster:
//!
//! - [`ParallelismStrategy::SingleNode`]: the model + KV budget fits on one
//!   machine with headroom.
//! - [`ParallelismStrategy::TensorParallel`]: all nodes are linked over
//!   Thunderbolt/RDMA, `num_kv_heads` divides evenly by `world_size`, and
//!   sharded weights + KV fit on every rank.
//! - [`ParallelismStrategy::PipelineParallel`]: heterogeneous memory pools or
//!   Ethernet/Wi-Fi links — layers are apportioned proportionally to each
//!   node's available memory.
//! - [`ParallelismStrategy::HybridTpPp`]: large clusters (`>= 4` nodes) over
//!   Thunderbolt where `tp_degree` divides both `world_size` and
//!   `num_kv_heads`, keeping TP groups compact while pipelining across stages.

use crate::fabric::InterfaceKind;
use crate::layer_assignment::assign_layers_proportional;
use crate::rdma::{RdmaLink, partition_into_rdma_cliques};
use crate::topology::NodeProfile;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::ops::Range;

/// Minimum fraction of each node's available memory kept free as OS/MLX
/// scratch headroom when evaluating fit.
pub const DEFAULT_MEMORY_HEADROOM: f64 = 0.15;

/// Model resource profile supplied to [`plan_cluster_sharding`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelWorkloadSpec {
    /// Human-readable model identifier.
    pub model_id: String,
    /// Total number of transformer decoder layers.
    pub num_layers: usize,
    /// Number of query attention heads.
    pub num_heads: usize,
    /// Number of key/value heads (for GQA divisibility checks).
    pub num_kv_heads: usize,
    /// Total parameter footprint in bytes (at active quantization dtype).
    pub param_bytes: u64,
    /// Non-layer bytes replicated on every stage (embeddings + lm_head + norms).
    pub non_layer_bytes: u64,
    /// Estimated KV-cache + activation working set in bytes for the target
    /// concurrency and context length.
    pub kv_cache_bytes: u64,
}

impl ModelWorkloadSpec {
    /// Total single-node memory required (weights + KV/activation budget).
    pub fn total_bytes(&self) -> u64 {
        self.param_bytes.saturating_add(self.kv_cache_bytes)
    }

    /// Approximate weight bytes per transformer layer.
    pub fn bytes_per_layer(&self) -> u64 {
        let layer_bytes = self.param_bytes.saturating_sub(self.non_layer_bytes);
        if self.num_layers == 0 {
            0
        } else {
            layer_bytes / self.num_layers as u64
        }
    }
}

/// Selected distributed execution topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
#[serde(rename_all = "snake_case")]
pub enum ParallelismStrategy {
    /// Entire model fits comfortably on rank 0 without sharding.
    SingleNode,
    /// Weights and KV heads are sharded across all ranks (requires fast fabric).
    TensorParallel,
    /// Layers are partitioned across ranks proportional to usable memory.
    PipelineParallel,
    /// Tensor parallelism within `tp_degree`-node groups, pipelined across stages.
    HybridTpPp,
}

/// Per-rank placement and memory accounting inside a [`ClusterShardPlan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RankShardAssignment {
    /// Global rank index (`0..world_size`).
    pub rank: usize,
    /// Node chip description (e.g. `"Apple M4 Max"`).
    pub chip_name: String,
    /// Tensor-parallel group index (`0` for pure PP or SingleNode).
    pub tp_rank: usize,
    /// Pipeline stage index (`0` for pure TP or SingleNode).
    pub pp_stage: usize,
    /// Assigned transformer layer range `[start, end)`.
    pub layer_range: Range<usize>,
    /// Estimated weight + KV bytes resident on this rank.
    pub estimated_bytes: u64,
    /// Usable memory budget on this node (after headroom reserve).
    pub usable_budget_bytes: u64,
}

/// Complete sharding decision produced by [`plan_cluster_sharding`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterShardPlan {
    /// Model identifier this plan targets.
    pub model_id: String,
    /// Chosen execution strategy.
    pub strategy: ParallelismStrategy,
    /// Tensor-parallel degree (`1` for SingleNode / pure PP).
    pub tp_degree: usize,
    /// Pipeline-parallel degree (`1` for SingleNode / pure TP).
    pub pp_degree: usize,
    /// Weakest interconnect link limiting collective bandwidth.
    pub limiting_fabric: String,
    /// Whether every rank fits within its usable memory budget.
    pub fits: bool,
    /// Per-rank assignments covering all `num_layers`.
    pub ranks: Vec<RankShardAssignment>,
    /// Short human-readable rationale for the chosen strategy.
    pub rationale: String,
}

fn usable_bytes(profile: &NodeProfile, headroom: f64) -> u64 {
    let raw = if profile.gpu_memory > 0 {
        profile.gpu_memory
    } else if profile.available_ram > 0 {
        profile.available_ram
    } else {
        profile.total_ram
    };
    let keep = (1.0 - headroom.clamp(0.0, 0.5)).max(0.5);
    (raw as f64 * keep) as u64
}

fn largest_tp_divisor(world_size: usize, num_kv_heads: usize, max_tp: usize) -> usize {
    let cap = world_size.min(num_kv_heads).min(max_tp);
    for tp in (2..=cap).rev() {
        if world_size % tp == 0 && num_kv_heads % tp == 0 {
            return tp;
        }
    }
    1
}

/// Compute an optimal distributed shard plan for `workload` across `nodes`
/// connected by `limiting_fabric`.
///
/// # Panics
/// Does not panic; returns a `fits = false` plan if `nodes` is empty or the
/// aggregate cluster memory cannot hold the workload.
pub fn plan_cluster_sharding(
    nodes: &[NodeProfile],
    limiting_fabric: InterfaceKind,
    workload: &ModelWorkloadSpec,
) -> ClusterShardPlan {
    let fabric_name = format!("{limiting_fabric:?}").to_lowercase();
    if nodes.is_empty() {
        return ClusterShardPlan {
            model_id: workload.model_id.clone(),
            strategy: ParallelismStrategy::SingleNode,
            tp_degree: 1,
            pp_degree: 1,
            limiting_fabric: fabric_name.clone(),
            fits: false,
            ranks: Vec::new(),
            rationale: "no cluster nodes provided".into(),
        };
    }

    let budgets: Vec<u64> = nodes
        .iter()
        .map(|n| usable_bytes(n, DEFAULT_MEMORY_HEADROOM))
        .collect();
    let world_size = nodes.len();
    let total_needed = workload.total_bytes();

    // 1. Single-node fast path: avoid network latency whenever rank 0 fits cleanly.
    if world_size == 1 || budgets[0] >= total_needed {
        let fits = budgets[0] >= total_needed;
        return ClusterShardPlan {
            model_id: workload.model_id.clone(),
            strategy: ParallelismStrategy::SingleNode,
            tp_degree: 1,
            pp_degree: 1,
            limiting_fabric: fabric_name.clone(),
            fits,
            ranks: vec![RankShardAssignment {
                rank: 0,
                chip_name: nodes[0].chip_name.clone(),
                tp_rank: 0,
                pp_stage: 0,
                layer_range: 0..workload.num_layers,
                estimated_bytes: total_needed,
                usable_budget_bytes: budgets[0],
            }],
            rationale: if fits {
                "model and KV budget fit within rank 0 usable memory".into()
            } else {
                "single node provided but workload exceeds usable memory budget".into()
            },
        };
    }

    let fast_fabric = matches!(limiting_fabric, InterfaceKind::Thunderbolt);
    let min_budget = budgets.iter().copied().min().unwrap_or(0);
    let max_budget = budgets.iter().copied().max().unwrap_or(1).max(1);
    let balanced_memory = (min_budget as f64 / max_budget as f64) >= 0.75;

    // 2. Pure Tensor Parallelism: fast Thunderbolt fabric, balanced memory,
    //    and KV heads divisible by world_size.
    if fast_fabric && balanced_memory && workload.num_kv_heads % world_size == 0 {
        let per_rank_bytes = workload
            .non_layer_bytes
            .saturating_add(
                (workload
                    .param_bytes
                    .saturating_sub(workload.non_layer_bytes))
                    / world_size as u64,
            )
            .saturating_add(workload.kv_cache_bytes / world_size as u64);
        let fits = budgets.iter().all(|&b| b >= per_rank_bytes);
        if fits || world_size <= 4 {
            let ranks = nodes
                .iter()
                .enumerate()
                .map(|(rank, node)| RankShardAssignment {
                    rank,
                    chip_name: node.chip_name.clone(),
                    tp_rank: rank,
                    pp_stage: 0,
                    layer_range: 0..workload.num_layers,
                    estimated_bytes: per_rank_bytes,
                    usable_budget_bytes: budgets[rank],
                })
                .collect();
            return ClusterShardPlan {
                model_id: workload.model_id.clone(),
                strategy: ParallelismStrategy::TensorParallel,
                tp_degree: world_size,
                pp_degree: 1,
                limiting_fabric: fabric_name.clone(),
                fits,
                ranks,
                rationale: format!(
                    "Thunderbolt fabric with balanced nodes and {} KV heads divisible by {world_size}",
                    workload.num_kv_heads
                ),
            };
        }
    }

    // 3. Hybrid TP x PP on larger Thunderbolt clusters (>= 4 nodes) when a
    //    clean TP divisor exists (up to 4-way TP per stage).
    if fast_fabric && world_size >= 4 && balanced_memory {
        let tp = largest_tp_divisor(world_size, workload.num_kv_heads, 4);
        let pp = world_size / tp;
        if tp >= 2 && pp >= 2 && workload.num_layers >= pp {
            let stage_ram: Vec<u64> = (0..pp)
                .map(|s| {
                    budgets[s * tp..(s + 1) * tp]
                        .iter()
                        .copied()
                        .min()
                        .unwrap_or(1)
                        .max(1)
                })
                .collect();
            let ranges =
                assign_layers_proportional(workload.num_layers, &stage_ram).unwrap_or_default();
            let bytes_per_layer = workload.bytes_per_layer();
            let kv_per_layer = if workload.num_layers == 0 {
                0
            } else {
                workload.kv_cache_bytes / workload.num_layers as u64
            };
            let mut ranks = Vec::with_capacity(world_size);
            let mut fits = true;
            for (stage, range) in ranges.into_iter().enumerate() {
                let stage_layers = range.len() as u64;
                let extra = if stage == 0 || stage + 1 == pp {
                    workload.non_layer_bytes / 2
                } else {
                    0
                };
                let per_rank = extra
                    .saturating_add((stage_layers * bytes_per_layer) / tp as u64)
                    .saturating_add((stage_layers * kv_per_layer) / tp as u64);
                for tp_rank in 0..tp {
                    let rank = stage * tp + tp_rank;
                    if budgets[rank] < per_rank {
                        fits = false;
                    }
                    ranks.push(RankShardAssignment {
                        rank,
                        chip_name: nodes[rank].chip_name.clone(),
                        tp_rank,
                        pp_stage: stage,
                        layer_range: range.clone(),
                        estimated_bytes: per_rank,
                        usable_budget_bytes: budgets[rank],
                    });
                }
            }
            return ClusterShardPlan {
                model_id: workload.model_id.clone(),
                strategy: ParallelismStrategy::HybridTpPp,
                tp_degree: tp,
                pp_degree: pp,
                limiting_fabric: fabric_name.clone(),
                fits,
                ranks,
                rationale: format!(
                    "{tp}-way tensor parallelism inside stages across {pp} pipeline stages over Thunderbolt"
                ),
            };
        }
    }

    // 4. Pipeline Parallelism proportional to each node's usable memory.
    let stage_ram: Vec<u64> = budgets.iter().map(|&b| b.max(1)).collect();
    let ranges = match assign_layers_proportional(workload.num_layers, &stage_ram) {
        Ok(ranges) => ranges,
        Err(_) => (0..world_size)
            .map(|r| {
                if r < workload.num_layers {
                    r..r + 1
                } else {
                    workload.num_layers..workload.num_layers
                }
            })
            .collect(),
    };
    let bytes_per_layer = workload.bytes_per_layer();
    let kv_per_layer = if workload.num_layers == 0 {
        0
    } else {
        workload.kv_cache_bytes / workload.num_layers as u64
    };

    let mut ranks = Vec::with_capacity(world_size);
    let mut fits = true;
    for (rank, range) in ranges.into_iter().enumerate() {
        let stage_layers = range.len() as u64;
        let extra = if rank == 0 || rank + 1 == world_size {
            workload.non_layer_bytes / 2
        } else {
            0
        };
        let estimated = extra
            .saturating_add(stage_layers * bytes_per_layer)
            .saturating_add(stage_layers * kv_per_layer);
        if budgets[rank] < estimated {
            fits = false;
        }
        ranks.push(RankShardAssignment {
            rank,
            chip_name: nodes[rank].chip_name.clone(),
            tp_rank: 0,
            pp_stage: rank,
            layer_range: range,
            estimated_bytes: estimated,
            usable_budget_bytes: budgets[rank],
        });
    }

    ClusterShardPlan {
        model_id: workload.model_id.clone(),
        strategy: ParallelismStrategy::PipelineParallel,
        tp_degree: 1,
        pp_degree: world_size,
        limiting_fabric: fabric_name.clone(),
        fits,
        ranks,
        rationale: if !fast_fabric {
            format!(
                "proportional pipeline parallelism selected for {fabric_name} fabric to minimize collective round-trips"
            )
        } else {
            "proportional pipeline parallelism selected for heterogeneous memory or non-divisible KV heads"
                .into()
        },
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Multi-candidate placement previews (RDMA cliques, disaggregation, SSD stream)
// ────────────────────────────────────────────────────────────────────────────

/// Concrete execution transport / runtime mode for a [`PlacementPreview`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
#[serde(rename_all = "snake_case")]
pub enum PlacementBackend {
    /// Single-Mac Metal / MLX execution (zero network hops).
    LocalMetal,
    /// Full-mesh Thunderbolt 5 RDMA via MLX JACCL (~3 µs all-reduce).
    MlxJacclRdma,
    /// Multi-node TCP/Thunderbolt ring collectives.
    MlxRing,
    /// Hybrid JACCL RDMA inside Thunderbolt cliques + Noise-encrypted pipeline
    /// stages across cliques (unlocks partial RDMA meshes).
    HybridJacclPp,
    /// Disaggregated Prefill / Decode across heterogeneous nodes (eliminates
    /// prefill-induced inter-token latency spikes).
    DisaggregatedPd,
    /// Zero-duplication direct-safetensors SSD layer streaming (allows running
    /// models exceeding aggregate cluster RAM).
    SsdStreamed,
}

/// Live per-node state fed to [`preview_cluster_placements`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlacementNodeState {
    /// Stable node identifier (e.g., PeerId or friendly hostname).
    pub node_id: String,
    /// Hardware profile.
    pub profile: NodeProfile,
    /// Metal `maxRecommendedWorkingSetSize` (~75% of Mac RAM). When set,
    /// effective usable memory is capped at this limit to avoid load-time OOM.
    pub gpu_working_set_bytes: Option<u64>,
    /// Bytes already occupied by loaded models on this node.
    pub resident_bytes: u64,
    /// Bytes reserved by models currently loading (prevents concurrent
    /// double-placement races).
    pub pending_load_bytes: u64,
    /// Fraction `[0.0, 1.0]` of this model's weights already cached on local SSD.
    pub cached_weight_fraction: f64,
    /// Whether macOS `rdma_ctl` is enabled and an RDMA interface is active.
    pub rdma_enabled: bool,
    /// Unified memory bandwidth in GB/s (e.g., `546.0` M4 Max, `819.0` M3 Ultra).
    pub memory_bandwidth_gbps: f64,
    /// Dense FP16/BF16 compute throughput in TFLOPS for prefill role selection.
    pub prefill_tflops: f64,
}

impl PlacementNodeState {
    /// Available usable memory after clamping to Metal's recommended working
    /// set, subtracting already-resident and in-flight loading models, and
    /// preserving `headroom`.
    pub fn effective_budget_bytes(&self, headroom: f64) -> u64 {
        let base = usable_bytes(&self.profile, headroom);
        let capped = match self.gpu_working_set_bytes {
            Some(ws) if ws > 0 => base.min(ws),
            _ => base,
        };
        capped
            .saturating_sub(self.resident_bytes)
            .saturating_sub(self.pending_load_bytes)
    }
}

/// Ranked candidate placement returned by [`preview_cluster_placements`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlacementPreview {
    /// Underlying rank/layer shard plan.
    pub plan: ClusterShardPlan,
    /// Execution backend selected for this candidate.
    pub backend: PlacementBackend,
    /// Per-node memory delta (`node_id -> bytes`) required to deploy this preview.
    pub memory_delta_by_node: BTreeMap<String, u64>,
    /// Estimated steady-state decode speed (tokens/sec) for batch size 1.
    pub estimated_decode_tps: f64,
    /// Average local weight-cache fraction `[0.0, 1.0]` across participating nodes.
    pub cache_locality_score: f64,
    /// Disjoint RDMA cliques used when `backend` is `MlxJacclRdma` or `HybridJacclPp`.
    pub jaccl_cliques: Vec<Vec<usize>>,
    /// Dedicated prefill node IDs (populated for `DisaggregatedPd`).
    pub prefill_nodes: Vec<String>,
    /// Dedicated decode node IDs (populated for `DisaggregatedPd`).
    pub decode_nodes: Vec<String>,
    /// Number of transformer layers streamed from SSD (`> 0` for `SsdStreamed`).
    pub ssd_stream_layers: usize,
    /// Actionable human-readable explanation if `!plan.fits`.
    pub refusal_reason: Option<String>,
}

/// Enumerate and rank all candidate placements for `workload` across `nodes`.
///
/// Feasible previews are ordered first by estimated decode throughput (with a
/// tie-breaking bonus for local weight cache locality and RDMA availability),
/// followed by infeasible previews carrying actionable `refusal_reason`
/// diagnostics.
pub fn preview_cluster_placements(
    nodes: &[PlacementNodeState],
    limiting_fabric: InterfaceKind,
    rdma_links: &[RdmaLink],
    workload: &ModelWorkloadSpec,
) -> Vec<PlacementPreview> {
    if nodes.is_empty() {
        return Vec::new();
    }

    let fabric_name = format!("{limiting_fabric:?}").to_lowercase();
    let budgets: Vec<u64> = nodes
        .iter()
        .map(|n| n.effective_budget_bytes(DEFAULT_MEMORY_HEADROOM))
        .collect();
    let total_needed = workload.total_bytes();
    let param_gb = (workload.param_bytes as f64 / (1u64 << 30) as f64).max(0.1);
    let mut previews = Vec::new();

    // 1. Single-node candidate: pick the fastest / best-cached node that fits
    //    (or the largest-budget node for refusal diagnostics).
    let best_single_idx = (0..nodes.len())
        .max_by(|&a, &b| {
            let fa = budgets[a] >= total_needed;
            let fb = budgets[b] >= total_needed;
            fa.cmp(&fb)
                .then_with(|| {
                    let sa = nodes[a].memory_bandwidth_gbps
                        * (1.0 + 0.1 * nodes[a].cached_weight_fraction.clamp(0.0, 1.0));
                    let sb = nodes[b].memory_bandwidth_gbps
                        * (1.0 + 0.1 * nodes[b].cached_weight_fraction.clamp(0.0, 1.0));
                    sa.total_cmp(&sb)
                })
                .then_with(|| budgets[a].cmp(&budgets[b]))
        })
        .unwrap_or(0);
    {
        let n = &nodes[best_single_idx];
        let budget = budgets[best_single_idx];
        let fits = budget >= total_needed;
        let mut delta = BTreeMap::new();
        delta.insert(n.node_id.clone(), total_needed);
        let bw = n.memory_bandwidth_gbps.max(50.0);
        let est_tps = if fits { (bw * 0.78) / param_gb } else { 0.0 };
        previews.push(PlacementPreview {
            plan: ClusterShardPlan {
                model_id: workload.model_id.clone(),
                strategy: ParallelismStrategy::SingleNode,
                tp_degree: 1,
                pp_degree: 1,
                limiting_fabric: "local".into(),
                fits,
                ranks: vec![RankShardAssignment {
                    rank: 0,
                    chip_name: n.profile.chip_name.clone(),
                    tp_rank: 0,
                    pp_stage: 0,
                    layer_range: 0..workload.num_layers,
                    estimated_bytes: total_needed,
                    usable_budget_bytes: budget,
                }],
                rationale: format!("single-node Metal execution on {}", n.node_id),
            },
            backend: PlacementBackend::LocalMetal,
            memory_delta_by_node: delta,
            estimated_decode_tps: est_tps,
            cache_locality_score: n.cached_weight_fraction.clamp(0.0, 1.0),
            jaccl_cliques: Vec::new(),
            prefill_nodes: Vec::new(),
            decode_nodes: Vec::new(),
            ssd_stream_layers: 0,
            refusal_reason: (!fits).then(|| {
                format!(
                    "{} has {:.1} GiB usable after working-set/resident limits, needs {:.1} GiB",
                    n.node_id,
                    budget as f64 / (1u64 << 30) as f64,
                    total_needed as f64 / (1u64 << 30) as f64,
                )
            }),
        });
    }

    if nodes.len() >= 2 {
        let world_size = nodes.len();
        let cliques = partition_into_rdma_cliques(world_size, rdma_links);
        let all_rdma_enabled = nodes.iter().all(|n| n.rdma_enabled);
        let is_full_rdma_mesh =
            all_rdma_enabled && cliques.len() == 1 && cliques[0].len() == world_size;

        // 2. Pure Tensor Parallelism (JACCL RDMA when full mesh, else MlxRing).
        {
            let divisible = workload.num_kv_heads % world_size == 0;
            let per_rank = workload
                .non_layer_bytes
                .saturating_add(
                    workload
                        .param_bytes
                        .saturating_sub(workload.non_layer_bytes)
                        / world_size as u64,
                )
                .saturating_add(workload.kv_cache_bytes / world_size as u64);
            let mem_ok = budgets.iter().all(|&b| b >= per_rank);
            let fits = divisible && mem_ok;
            let backend = if is_full_rdma_mesh {
                PlacementBackend::MlxJacclRdma
            } else {
                PlacementBackend::MlxRing
            };
            let agg_bw: f64 = nodes
                .iter()
                .map(|n| n.memory_bandwidth_gbps.max(50.0))
                .sum();
            // RDMA achieves ~85% scaling efficiency on 2–4 Macs; TCP ring ~52%.
            let eff = if is_full_rdma_mesh {
                0.78 * 0.88
            } else if matches!(limiting_fabric, InterfaceKind::Thunderbolt) {
                0.78 * 0.60
            } else {
                0.78 * 0.30
            };
            let est_tps = if fits { (agg_bw * eff) / param_gb } else { 0.0 };
            let mut delta = BTreeMap::new();
            let ranks = nodes
                .iter()
                .enumerate()
                .map(|(rank, n)| {
                    delta.insert(n.node_id.clone(), per_rank);
                    RankShardAssignment {
                        rank,
                        chip_name: n.profile.chip_name.clone(),
                        tp_rank: rank,
                        pp_stage: 0,
                        layer_range: 0..workload.num_layers,
                        estimated_bytes: per_rank,
                        usable_budget_bytes: budgets[rank],
                    }
                })
                .collect();
            let locality = nodes
                .iter()
                .map(|n| n.cached_weight_fraction.clamp(0.0, 1.0))
                .sum::<f64>()
                / world_size as f64;
            let refusal = if !divisible {
                Some(format!(
                    "num_kv_heads={} is not evenly divisible by world_size={world_size}",
                    workload.num_kv_heads
                ))
            } else if !mem_ok {
                let smallest = (0..world_size).min_by_key(|&i| budgets[i]).unwrap_or(0);
                Some(format!(
                    "node {} has {:.1} GiB usable but TP shard requires {:.1} GiB; use Pipeline parallelism",
                    nodes[smallest].node_id,
                    budgets[smallest] as f64 / (1u64 << 30) as f64,
                    per_rank as f64 / (1u64 << 30) as f64,
                ))
            } else {
                None
            };
            previews.push(PlacementPreview {
                plan: ClusterShardPlan {
                    model_id: workload.model_id.clone(),
                    strategy: ParallelismStrategy::TensorParallel,
                    tp_degree: world_size,
                    pp_degree: 1,
                    limiting_fabric: if is_full_rdma_mesh {
                        "rdma_tb5".into()
                    } else {
                        fabric_name.clone()
                    },
                    fits,
                    ranks,
                    rationale: if is_full_rdma_mesh {
                        format!("{world_size}-way JACCL/RDMA tensor parallelism across full Thunderbolt 5 mesh")
                    } else {
                        format!("{world_size}-way ring tensor parallelism over {fabric_name}")
                    },
                },
                backend,
                memory_delta_by_node: delta,
                estimated_decode_tps: est_tps,
                cache_locality_score: locality,
                jaccl_cliques: if is_full_rdma_mesh {
                    cliques.clone()
                } else {
                    Vec::new()
                },
                prefill_nodes: Vec::new(),
                decode_nodes: Vec::new(),
                ssd_stream_layers: 0,
                refusal_reason: refusal,
            });
        }

        // 3. Hybrid JACCL-TP × Encrypted-PP on partial RDMA meshes!
        //    When the cluster splits cleanly into >= 2 equal-sized RDMA cliques
        //    of size k >= 2 (e.g. two TB5 pairs connected by Ethernet), run
        //    JACCL TP inside each clique and pipeline across cliques.
        if cliques.len() >= 2
            && cliques
                .iter()
                .all(|c| c.len() == cliques[0].len() && c.len() >= 2)
            && workload.num_kv_heads % cliques[0].len() == 0
            && workload.num_layers >= cliques.len()
            && nodes.iter().all(|n| n.rdma_enabled)
        {
            let tp = cliques[0].len();
            let pp = cliques.len();
            let stage_ram: Vec<u64> = cliques
                .iter()
                .map(|c| c.iter().map(|&idx| budgets[idx]).min().unwrap_or(1).max(1))
                .collect();
            let ranges =
                assign_layers_proportional(workload.num_layers, &stage_ram).unwrap_or_default();
            let bytes_per_layer = workload.bytes_per_layer();
            let kv_per_layer = if workload.num_layers == 0 {
                0
            } else {
                workload.kv_cache_bytes / workload.num_layers as u64
            };
            let mut ranks = Vec::with_capacity(world_size);
            let mut delta = BTreeMap::new();
            let mut fits = true;
            for (stage, (clique, range)) in cliques.iter().zip(ranges).enumerate() {
                let stage_layers = range.len() as u64;
                let extra = if stage == 0 || stage + 1 == pp {
                    workload.non_layer_bytes / 2
                } else {
                    0
                };
                let per_rank = extra
                    .saturating_add((stage_layers * bytes_per_layer) / tp as u64)
                    .saturating_add((stage_layers * kv_per_layer) / tp as u64);
                for (tp_rank, &node_idx) in clique.iter().enumerate() {
                    if budgets[node_idx] < per_rank {
                        fits = false;
                    }
                    delta.insert(nodes[node_idx].node_id.clone(), per_rank);
                    ranks.push(RankShardAssignment {
                        rank: node_idx,
                        chip_name: nodes[node_idx].profile.chip_name.clone(),
                        tp_rank,
                        pp_stage: stage,
                        layer_range: range.clone(),
                        estimated_bytes: per_rank,
                        usable_budget_bytes: budgets[node_idx],
                    });
                }
            }
            ranks.sort_by_key(|r| r.rank);
            // Batch-1 decode executes pipeline stages sequentially; each stage
            // reads 1/pp of model weights at its TP clique's aggregate bandwidth.
            let total_stage_time: f64 = cliques
                .iter()
                .map(|c| {
                    let stage_bw = c
                        .iter()
                        .map(|&idx| nodes[idx].memory_bandwidth_gbps.max(50.0))
                        .sum::<f64>()
                        * 0.72;
                    (param_gb / pp as f64) / stage_bw
                })
                .sum();
            let hop_overhead_s = (pp as f64) * (limiting_fabric.nominal_latency_us() as f64 * 1e-6);
            let est_tps = if fits && (total_stage_time + hop_overhead_s) > 0.0 {
                1.0 / (total_stage_time + hop_overhead_s)
            } else {
                0.0
            };
            let locality = nodes
                .iter()
                .map(|n| n.cached_weight_fraction.clamp(0.0, 1.0))
                .sum::<f64>()
                / world_size as f64;
            previews.push(PlacementPreview {
                plan: ClusterShardPlan {
                    model_id: workload.model_id.clone(),
                    strategy: ParallelismStrategy::HybridTpPp,
                    tp_degree: tp,
                    pp_degree: pp,
                    limiting_fabric: format!("rdma_cliques+{fabric_name}"),
                    fits,
                    ranks,
                    rationale: format!(
                        "partial RDMA mesh decomposed into {pp} cliques of {tp} (Hybrid JACCL-TP × Encrypted-PP)"
                    ),
                },
                backend: PlacementBackend::HybridJacclPp,
                memory_delta_by_node: delta,
                estimated_decode_tps: est_tps,
                cache_locality_score: locality,
                jaccl_cliques: cliques.clone(),
                prefill_nodes: Vec::new(),
                decode_nodes: Vec::new(),
                ssd_stream_layers: 0,
                refusal_reason: (!fits)
                    .then(|| "stage memory exceeds smallest clique member's usable budget".into()),
            });
        }

        // 4. Proportional Pipeline Parallelism across heterogeneous nodes.
        {
            let stage_ram: Vec<u64> = budgets.iter().map(|&b| b.max(1)).collect();
            let ranges = assign_layers_proportional(workload.num_layers, &stage_ram)
                .unwrap_or_else(|_| std::iter::once(0..workload.num_layers).collect());
            let bytes_per_layer = workload.bytes_per_layer();
            let kv_per_layer = if workload.num_layers == 0 {
                0
            } else {
                workload.kv_cache_bytes / workload.num_layers as u64
            };
            let mut ranks = Vec::with_capacity(world_size);
            let mut delta = BTreeMap::new();
            let mut fits = true;
            let mut total_stage_time = 0.0_f64;
            for (rank, range) in ranges.into_iter().enumerate() {
                let stage_layers = range.len() as u64;
                let extra = if rank == 0 || rank + 1 == world_size {
                    workload.non_layer_bytes / 2
                } else {
                    0
                };
                let est_bytes = extra
                    .saturating_add(stage_layers * bytes_per_layer)
                    .saturating_add(stage_layers * kv_per_layer);
                if budgets[rank] < est_bytes {
                    fits = false;
                }
                delta.insert(nodes[rank].node_id.clone(), est_bytes);
                let stage_gb = (stage_layers * bytes_per_layer) as f64 / (1u64 << 30) as f64;
                let bw = nodes[rank].memory_bandwidth_gbps.max(50.0) * 0.78;
                total_stage_time += stage_gb / bw;
                ranks.push(RankShardAssignment {
                    rank,
                    chip_name: nodes[rank].profile.chip_name.clone(),
                    tp_rank: 0,
                    pp_stage: rank,
                    layer_range: range,
                    estimated_bytes: est_bytes,
                    usable_budget_bytes: budgets[rank],
                });
            }
            let hop_overhead_s =
                (world_size as f64) * (limiting_fabric.nominal_latency_us() as f64 * 1e-6);
            let est_tps = if fits && (total_stage_time + hop_overhead_s) > 0.0 {
                1.0 / (total_stage_time + hop_overhead_s)
            } else {
                0.0
            };
            let locality = nodes
                .iter()
                .map(|n| n.cached_weight_fraction.clamp(0.0, 1.0))
                .sum::<f64>()
                / world_size as f64;
            let agg_budget: u64 = budgets.iter().sum();
            previews.push(PlacementPreview {
                plan: ClusterShardPlan {
                    model_id: workload.model_id.clone(),
                    strategy: ParallelismStrategy::PipelineParallel,
                    tp_degree: 1,
                    pp_degree: world_size,
                    limiting_fabric: fabric_name.clone(),
                    fits,
                    ranks,
                    rationale: format!(
                        "proportional {world_size}-stage pipeline parallelism over {fabric_name}"
                    ),
                },
                backend: PlacementBackend::MlxRing,
                memory_delta_by_node: delta,
                estimated_decode_tps: est_tps,
                cache_locality_score: locality,
                jaccl_cliques: Vec::new(),
                prefill_nodes: Vec::new(),
                decode_nodes: Vec::new(),
                ssd_stream_layers: 0,
                refusal_reason: (!fits).then(|| {
                    format!(
                        "aggregate usable memory ({:.1} GiB) cannot hold {:.1} GiB workload",
                        agg_budget as f64 / (1u64 << 30) as f64,
                        total_needed as f64 / (1u64 << 30) as f64,
                    )
                }),
            });
        }

        // 5. Disaggregated Prefill / Decode placement: when at least 2 nodes
        //    can each hold the model, dedicate the highest-TFLOPS node to
        //    prefill and the highest-memory-bandwidth node to decode so heavy
        //    prompts never stall decode ITL.
        let fitting_nodes: Vec<usize> = (0..world_size)
            .filter(|&i| budgets[i] >= total_needed)
            .collect();
        if fitting_nodes.len() >= 2
            && let Some(&decode_idx) = fitting_nodes.iter().max_by(|&&a, &&b| {
                nodes[a]
                    .memory_bandwidth_gbps
                    .total_cmp(&nodes[b].memory_bandwidth_gbps)
            })
            && let Some(&prefill_idx) = fitting_nodes
                .iter()
                .filter(|&&i| i != decode_idx)
                .max_by(|&&a, &&b| nodes[a].prefill_tflops.total_cmp(&nodes[b].prefill_tflops))
        {
            let mut delta = BTreeMap::new();
            delta.insert(nodes[prefill_idx].node_id.clone(), total_needed);
            delta.insert(nodes[decode_idx].node_id.clone(), total_needed);
            let decode_bw = nodes[decode_idx].memory_bandwidth_gbps.max(50.0);
            // Slight bonus over single-node under concurrent load because prefill
            // never interrupts decode batches.
            let est_tps = (decode_bw * 0.80) / param_gb;
            let locality = 0.5
                * (nodes[prefill_idx].cached_weight_fraction.clamp(0.0, 1.0)
                    + nodes[decode_idx].cached_weight_fraction.clamp(0.0, 1.0));
            previews.push(PlacementPreview {
                plan: ClusterShardPlan {
                    model_id: workload.model_id.clone(),
                    strategy: ParallelismStrategy::SingleNode,
                    tp_degree: 1,
                    pp_degree: 1,
                    limiting_fabric: fabric_name.clone(),
                    fits: true,
                    ranks: vec![
                        RankShardAssignment {
                            rank: prefill_idx,
                            chip_name: nodes[prefill_idx].profile.chip_name.clone(),
                            tp_rank: 0,
                            pp_stage: 0,
                            layer_range: 0..workload.num_layers,
                            estimated_bytes: total_needed,
                            usable_budget_bytes: budgets[prefill_idx],
                        },
                        RankShardAssignment {
                            rank: decode_idx,
                            chip_name: nodes[decode_idx].profile.chip_name.clone(),
                            tp_rank: 0,
                            pp_stage: 0,
                            layer_range: 0..workload.num_layers,
                            estimated_bytes: total_needed,
                            usable_budget_bytes: budgets[decode_idx],
                        },
                    ],
                    rationale: format!(
                        "disaggregated prefill ({}) -> INT8/MLA KV stream -> decode ({})",
                        nodes[prefill_idx].node_id, nodes[decode_idx].node_id
                    ),
                },
                backend: PlacementBackend::DisaggregatedPd,
                memory_delta_by_node: delta,
                estimated_decode_tps: est_tps,
                cache_locality_score: locality,
                jaccl_cliques: Vec::new(),
                prefill_nodes: vec![nodes[prefill_idx].node_id.clone()],
                decode_nodes: vec![nodes[decode_idx].node_id.clone()],
                ssd_stream_layers: 0,
                refusal_reason: None,
            });
        }
    }

    // 6. Zero-duplication SSD-Streamed hybrid fallback when aggregate RAM
    //    cannot fit the full model (leapfrogs exo, which hard-refuses!).
    let any_ram_fit = previews.iter().any(|p| p.plan.fits);
    if !any_ram_fit {
        let best_idx = (0..nodes.len()).max_by_key(|&i| budgets[i]).unwrap_or(0);
        let n = &nodes[best_idx];
        let budget = budgets[best_idx];
        let bpl = workload.bytes_per_layer().max(1);
        let working_floor = workload
            .non_layer_bytes
            .saturating_add(workload.kv_cache_bytes)
            .saturating_add(bpl.saturating_mul(2));
        let fits = budget >= working_floor;
        let resident_layers = if fits {
            ((budget.saturating_sub(workload.non_layer_bytes + workload.kv_cache_bytes)) / bpl)
                .saturating_sub(2) as usize
        } else {
            0
        }
        .min(workload.num_layers);
        let streamed_layers = workload.num_layers.saturating_sub(resident_layers);
        let mut delta = BTreeMap::new();
        delta.insert(n.node_id.clone(), budget.min(total_needed));
        // NVMe sequential read ~6.5 GB/s on Apple Silicon internal SSD.
        let streamed_gb = (streamed_layers as u64 * bpl) as f64 / (1u64 << 30) as f64;
        let resident_gb = (resident_layers as u64 * bpl) as f64 / (1u64 << 30) as f64;
        let step_s = (streamed_gb / 6.5) + (resident_gb / n.memory_bandwidth_gbps.max(50.0));
        let est_tps = if fits && step_s > 0.0 {
            1.0 / step_s
        } else {
            0.0
        };
        previews.push(PlacementPreview {
            plan: ClusterShardPlan {
                model_id: workload.model_id.clone(),
                strategy: ParallelismStrategy::SingleNode,
                tp_degree: 1,
                pp_degree: 1,
                limiting_fabric: "nvme_ssd".into(),
                fits,
                ranks: vec![RankShardAssignment {
                    rank: best_idx,
                    chip_name: n.profile.chip_name.clone(),
                    tp_rank: 0,
                    pp_stage: 0,
                    layer_range: 0..workload.num_layers,
                    estimated_bytes: working_floor.min(budget),
                    usable_budget_bytes: budget,
                }],
                rationale: format!(
                    "hybrid zero-copy SSD layer streaming on {} ({resident_layers} resident + {streamed_layers} streamed layers)",
                    n.node_id
                ),
            },
            backend: PlacementBackend::SsdStreamed,
            memory_delta_by_node: delta,
            estimated_decode_tps: est_tps,
            cache_locality_score: n.cached_weight_fraction.clamp(0.0, 1.0),
            jaccl_cliques: Vec::new(),
            prefill_nodes: Vec::new(),
            decode_nodes: Vec::new(),
            ssd_stream_layers: streamed_layers,
            refusal_reason: (!fits).then(|| {
                format!(
                    "even with SSD streaming, {} needs {:.1} GiB for embeddings/KV/2-layer slab but only {:.1} GiB is usable",
                    n.node_id,
                    working_floor as f64 / (1u64 << 30) as f64,
                    budget as f64 / (1u64 << 30) as f64,
                )
            }),
        });
    }

    // Rank feasible previews first by effective score (throughput + cache locality bonus).
    previews.sort_by(|a, b| {
        b.plan.fits.cmp(&a.plan.fits).then_with(|| {
            let sa = a.estimated_decode_tps * (1.0 + 0.05 * a.cache_locality_score);
            let sb = b.estimated_decode_tps * (1.0 + 0.05 * b.cache_locality_score);
            sb.total_cmp(&sa)
        })
    });
    previews
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mac_node(chip: &str, gib: u64) -> NodeProfile {
        let bytes = gib << 30;
        NodeProfile {
            total_ram: bytes,
            available_ram: bytes,
            cpu_cores: 16,
            gpu_memory: bytes,
            chip_name: chip.to_string(),
            unified_memory: true,
        }
    }

    fn llama_70b_q4() -> ModelWorkloadSpec {
        ModelWorkloadSpec {
            model_id: "llama-3.3-70b-q4".into(),
            num_layers: 80,
            num_heads: 64,
            num_kv_heads: 8,
            param_bytes: 42u64 << 30,
            non_layer_bytes: 2u64 << 30,
            kv_cache_bytes: 8u64 << 30,
        }
    }

    #[test]
    fn picks_single_node_when_rank_zero_has_headroom() {
        let nodes = vec![mac_node("Apple M4 Max", 128), mac_node("Apple M4 Max", 128)];
        let plan = plan_cluster_sharding(&nodes, InterfaceKind::Thunderbolt, &llama_70b_q4());
        assert_eq!(plan.strategy, ParallelismStrategy::SingleNode);
        assert!(plan.fits);
        assert_eq!(plan.ranks.len(), 1);
        assert_eq!(plan.ranks[0].layer_range, 0..80);
    }

    #[test]
    fn picks_tensor_parallel_on_balanced_thunderbolt_cluster() {
        let nodes = vec![mac_node("Apple M4 Max", 48), mac_node("Apple M4 Max", 48)];
        let plan = plan_cluster_sharding(&nodes, InterfaceKind::Thunderbolt, &llama_70b_q4());
        assert_eq!(plan.strategy, ParallelismStrategy::TensorParallel);
        assert_eq!((plan.tp_degree, plan.pp_degree), (2, 1));
        assert!(plan.fits);
        assert_eq!(plan.ranks.len(), 2);
        assert_eq!(plan.ranks[0].layer_range, 0..80);
    }

    #[test]
    fn picks_proportional_pipeline_on_heterogeneous_or_ethernet_cluster() {
        let nodes = vec![mac_node("Apple M4 Max", 48), mac_node("Apple M4 Pro", 24)];
        let plan = plan_cluster_sharding(&nodes, InterfaceKind::Ethernet, &llama_70b_q4());
        assert_eq!(plan.strategy, ParallelismStrategy::PipelineParallel);
        assert_eq!((plan.tp_degree, plan.pp_degree), (1, 2));
        assert!(plan.fits);
        assert!(plan.ranks[0].layer_range.len() > plan.ranks[1].layer_range.len());
        assert_eq!(
            plan.ranks[0].layer_range.len() + plan.ranks[1].layer_range.len(),
            80
        );
    }

    #[test]
    fn picks_hybrid_tp_pp_on_large_thunderbolt_cluster_when_kv_heads_restrict_full_tp() {
        let nodes = vec![
            mac_node("Apple M4 Ultra", 192),
            mac_node("Apple M4 Ultra", 192),
            mac_node("Apple M4 Ultra", 192),
            mac_node("Apple M4 Ultra", 192),
        ];
        let huge = ModelWorkloadSpec {
            model_id: "frontier-400b-q4".into(),
            num_layers: 96,
            num_heads: 64,
            num_kv_heads: 2, // Divisible by 2, not 4 -> triggers 2x2 Hybrid TPxPP!
            param_bytes: 240u64 << 30,
            non_layer_bytes: 4u64 << 30,
            kv_cache_bytes: 32u64 << 30,
        };
        let plan = plan_cluster_sharding(&nodes, InterfaceKind::Thunderbolt, &huge);
        assert_eq!(plan.strategy, ParallelismStrategy::HybridTpPp);
        assert_eq!((plan.tp_degree, plan.pp_degree), (2, 2));
        assert!(plan.fits);
        assert_eq!(plan.ranks.len(), 4);
    }

    fn state_node(
        id: &str,
        chip: &str,
        gib: u64,
        bw: f64,
        tflops: f64,
        rdma: bool,
    ) -> PlacementNodeState {
        let bytes = gib << 30;
        PlacementNodeState {
            node_id: id.to_owned(),
            profile: mac_node(chip, gib),
            gpu_working_set_bytes: Some((bytes as f64 * 0.75) as u64),
            resident_bytes: 0,
            pending_load_bytes: 0,
            cached_weight_fraction: 1.0,
            rdma_enabled: rdma,
            memory_bandwidth_gbps: bw,
            prefill_tflops: tflops,
        }
    }

    #[test]
    fn preview_ranks_full_mesh_jaccl_rdma_above_pipeline() {
        let nodes = vec![
            state_node("studio-1", "Apple M3 Ultra", 96, 819.0, 54.0, true),
            state_node("studio-2", "Apple M3 Ultra", 96, 819.0, 54.0, true),
        ];
        let links = vec![
            RdmaLink::thunderbolt5(0, 1, "rdma_en2"),
            RdmaLink::thunderbolt5(1, 0, "rdma_en2"),
        ];
        let previews =
            preview_cluster_placements(&nodes, InterfaceKind::Thunderbolt, &links, &llama_70b_q4());
        assert!(previews[0].plan.fits);
        assert_eq!(previews[0].backend, PlacementBackend::MlxJacclRdma);
        assert_eq!(previews[0].jaccl_cliques, vec![vec![0, 1]]);
        assert!(previews[0].estimated_decode_tps > 20.0);
    }

    #[test]
    fn preview_proposes_hybrid_jaccl_pp_on_partial_rdma_mesh() {
        let nodes = vec![
            state_node("m1", "Apple M4 Max", 64, 546.0, 36.0, true),
            state_node("m2", "Apple M4 Max", 64, 546.0, 36.0, true),
            state_node("m3", "Apple M4 Max", 64, 546.0, 36.0, true),
            state_node("m4", "Apple M4 Max", 64, 546.0, 36.0, true),
        ];
        // Two Thunderbolt 5 RDMA pairs bridged by Ethernet — not a full mesh.
        let links = vec![
            RdmaLink::thunderbolt5(0, 1, "rdma_en2"),
            RdmaLink::thunderbolt5(1, 0, "rdma_en2"),
            RdmaLink::thunderbolt5(2, 3, "rdma_en2"),
            RdmaLink::thunderbolt5(3, 2, "rdma_en2"),
        ];
        let big = ModelWorkloadSpec {
            model_id: "qwen3-235b-q4".into(),
            num_layers: 94,
            num_heads: 64,
            num_kv_heads: 4,
            param_bytes: 130u64 << 30,
            non_layer_bytes: 3u64 << 30,
            kv_cache_bytes: 12u64 << 30,
        };
        let previews = preview_cluster_placements(&nodes, InterfaceKind::Ethernet, &links, &big);
        let hybrid = previews
            .iter()
            .find(|p| p.backend == PlacementBackend::HybridJacclPp)
            .expect("hybrid JACCL-TP x Encrypted-PP preview must be generated");
        assert!(hybrid.plan.fits);
        assert_eq!((hybrid.plan.tp_degree, hybrid.plan.pp_degree), (2, 2));
        assert_eq!(hybrid.jaccl_cliques, vec![vec![0, 1], vec![2, 3]]);
    }

    #[test]
    fn preview_proposes_disaggregated_pd_and_accounts_for_working_set() {
        let nodes = vec![
            state_node("prefill-max", "Apple M4 Max", 128, 546.0, 42.0, false),
            state_node("decode-ultra", "Apple M3 Ultra", 256, 819.0, 38.0, false),
        ];
        let previews =
            preview_cluster_placements(&nodes, InterfaceKind::Thunderbolt, &[], &llama_70b_q4());
        let pd = previews
            .iter()
            .find(|p| p.backend == PlacementBackend::DisaggregatedPd)
            .expect("disaggregated PD preview must be offered when >= 2 nodes fit");
        assert!(pd.plan.fits);
        assert_eq!(pd.prefill_nodes, vec!["prefill-max"]);
        assert_eq!(pd.decode_nodes, vec!["decode-ultra"]);
    }

    #[test]
    fn preview_offers_ssd_streamed_fallback_when_ram_insufficient() {
        let mut small = state_node("mbp-24", "Apple M4 Pro", 24, 273.0, 20.0, false);
        // Reserve 2 GiB as already pending so working set drops further.
        small.pending_load_bytes = 2u64 << 30;
        let previews =
            preview_cluster_placements(&[small], InterfaceKind::Ethernet, &[], &llama_70b_q4());
        let ssd = previews
            .iter()
            .find(|p| p.backend == PlacementBackend::SsdStreamed)
            .expect("SSD streamed fallback preview must be generated");
        assert!(ssd.plan.fits);
        assert!(ssd.ssd_stream_layers > 0);
        assert!(ssd.estimated_decode_tps > 0.0);
        // Meanwhile LocalMetal preview explains why it did not fit.
        let local = previews
            .iter()
            .find(|p| p.backend == PlacementBackend::LocalMetal)
            .unwrap();
        assert!(!local.plan.fits);
        assert!(local.refusal_reason.is_some());
    }
}
