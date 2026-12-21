//! Heterogeneous unequal-RAM cluster auto-sharding planner.
//!
//! Computes pipeline-parallel stage assignments across Apple Silicon peers with
//! unequal RAM and bandwidth, reserving safety headroom, excluding peers that
//! cannot safely hold a stage, and minimizing bottleneck stage latency via
//! [`assign_layers`] and [`best_ring_order`].

use crate::error::{DistributedError, DistributedResult};
use crate::layer_assignment::{LayerProblem, StageNode, assign_layers, best_ring_order};
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;

const GIB: u64 = 1u64 << 30;
const MIN_HEADROOM: u64 = (5 * GIB) / 2;
const DEFAULT_LINK_GBPS: f64 = 40.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PeerMemorySpec {
    pub node_id: String,
    pub chip_name: String,
    pub total_ram_bytes: u64,
    pub working_set_bytes: u64,
    pub bandwidth_gbps: f64,
    pub link_gbps: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelMemorySpec {
    pub num_layers: usize,
    pub per_layer_weight_bytes: u64,
    pub embedding_bytes: u64,
    pub head_bytes: u64,
    pub kv_budget_per_layer_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExcludedPeer {
    pub node_id: String,
    pub chip_name: String,
    pub usable_bytes: u64,
    pub min_required_bytes: u64,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeStagePlan {
    pub rank: usize,
    pub node_id: String,
    pub chip_name: String,
    pub layer_start: usize,
    pub layer_end: usize,
    pub weight_bytes: u64,
    pub kv_bytes: u64,
    pub headroom_bytes: u64,
    pub estimated_stage_tok_s: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeterogeneousPlan {
    pub stages: Vec<NodeStagePlan>,
    pub excluded_peers: Vec<ExcludedPeer>,
    pub ring_order: Vec<String>,
    pub estimated_bottleneck_tok_s: f64,
}

fn cfg(msg: impl Into<String>) -> DistributedError {
    DistributedError::Config(msg.into())
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (GIB as f64)
}

/// Safety reserve kept free per node: `max(2.5 GiB, 18% of total_ram_bytes)`.
pub fn safety_headroom_bytes(total_ram_bytes: u64) -> u64 {
    ((u128::from(total_ram_bytes).saturating_mul(18) / 100) as u64).max(MIN_HEADROOM)
}

/// Memory available for weights and KV cache after working-set clamp and headroom.
pub fn usable_memory_bytes(peer: &PeerMemorySpec) -> u64 {
    peer.working_set_bytes
        .min(peer.total_ram_bytes)
        .saturating_sub(safety_headroom_bytes(peer.total_ram_bytes))
}

fn default_bw(chip: &str, ram_gb: f64) -> f64 {
    let l = chip.to_ascii_lowercase();
    let new = l.contains("m4") || l.contains("m5");
    match (l.contains("ultra"), l.contains("max"), l.contains("pro")) {
        (true, _, _) => 800.0,
        (_, true, _) => {
            if new {
                546.0
            } else {
                400.0
            }
        }
        (_, _, true) => {
            if new {
                273.0
            } else {
                200.0
            }
        }
        _ if new => 120.0,
        _ if l.contains("m3") || l.contains("m2") => 100.0,
        _ if l.contains("m1") => 68.0,
        _ if ram_gb >= 96.0 => 546.0,
        _ if ram_gb >= 32.0 => 273.0,
        _ => 100.0,
    }
}

fn pos_f64(raw: &str, label: &str) -> DistributedResult<f64> {
    let v: f64 = raw
        .trim()
        .parse()
        .map_err(|e| cfg(format!("invalid {label} '{raw}': {e}")))?;
    if !v.is_finite() || v <= 0.0 {
        return Err(cfg(format!("{label} must be finite positive, got '{raw}'")));
    }
    Ok(v)
}

/// Parse compact CLI syntax `id[:chip]:ram_gb[:bw_gbps[:link_gbps]]`.
pub fn parse_peer_spec(raw: &str) -> DistributedResult<PeerMemorySpec> {
    let s = raw.trim();
    let p: Vec<&str> = s.split(':').collect();
    if s.is_empty() || !(2..=5).contains(&p.len()) || p[0].trim().is_empty() {
        return Err(cfg(format!(
            "invalid peer spec '{s}': expected id[:chip]:ram_gb[:bw_gbps[:link_gbps]]"
        )));
    }
    let num1 = p[1].trim().parse::<f64>().is_ok();
    let (chip, ram_s, bw_s, link_s) = match (p.len(), num1) {
        (2, _) => ("Apple Silicon", p[1], None, None),
        (3, true) => ("Apple Silicon", p[1], Some(p[2]), None),
        (3, false) => (p[1].trim(), p[2], None, None),
        (4, true) => ("Apple Silicon", p[1], Some(p[2]), Some(p[3])),
        (4, false) => (p[1].trim(), p[2], Some(p[3]), None),
        _ => (p[1].trim(), p[2], Some(p[3]), Some(p[4])),
    };
    if chip.is_empty() {
        return Err(cfg(format!("invalid peer spec '{s}': empty chip name")));
    }
    let ram_gb = pos_f64(ram_s, "ram_gb")?;
    let total_f64 = ram_gb * (GIB as f64);
    if !total_f64.is_finite() || !(1.0..=(u64::MAX as f64)).contains(&total_f64) {
        return Err(cfg(format!("ram_gb '{ram_s}' out of range")));
    }
    let total = total_f64.round() as u64;
    Ok(PeerMemorySpec {
        node_id: p[0].trim().to_owned(),
        chip_name: chip.to_owned(),
        total_ram_bytes: total,
        working_set_bytes: (u128::from(total).saturating_mul(3) / 4) as u64,
        bandwidth_gbps: bw_s
            .map_or_else(|| Ok(default_bw(chip, ram_gb)), |x| pos_f64(x, "bw_gbps"))?,
        link_gbps: link_s.map_or(Ok(DEFAULT_LINK_GBPS), |x| pos_f64(x, "link_gbps"))?,
    })
}

fn link_bps(a: &PeerMemorySpec, b: &PeerMemorySpec) -> u64 {
    let g = a.link_gbps.min(b.link_gbps);
    if !g.is_finite() || g <= 0.0 {
        1
    } else {
        ((g * 1e9) / 8.0).round().max(1.0) as u64
    }
}

type Score = (f64, u64, u64, u64, Vec<String>);

fn candidate_orders(active: &[(&PeerMemorySpec, u64)]) -> Vec<Vec<usize>> {
    fn perm(buf: &mut [usize], k: usize, out: &mut Vec<Vec<usize>>) {
        if k == buf.len() {
            out.push(buf.to_vec());
            return;
        }
        for i in k..buf.len() {
            buf.swap(k, i);
            perm(buf, k + 1, out);
            buf.swap(k, i);
        }
    }
    let m = active.len();
    if m <= 4 {
        let (mut buf, mut out) = ((0..m).collect::<Vec<_>>(), Vec::new());
        perm(&mut buf, 0, &mut out);
        return out;
    }
    let mat: Vec<Vec<u64>> = (0..m)
        .map(|i| {
            (0..m)
                .map(|j| {
                    if i == j {
                        0
                    } else {
                        link_bps(active[i].0, active[j].0)
                    }
                })
                .collect()
        })
        .collect();
    let mut orders = vec![
        [0].into_iter().chain(2..m).chain([1]).collect(),
        (0..m).collect(),
    ];
    if let Ok(ring) = best_ring_order(&mat)
        && let Some((pos, _)) = ring
            .iter()
            .enumerate()
            .max_by_key(|&(_, &i)| (active[i].1, Reverse(&active[i].0.node_id)))
    {
        let mut rot = ring[pos..].to_vec();
        rot.extend_from_slice(&ring[..pos]);
        orders.insert(0, rot);
    }
    orders
}

fn evaluate(
    active: &[(&PeerMemorySpec, u64)],
    order: &[usize],
    layer_bytes: &[u64],
    model: &ModelMemorySpec,
) -> Option<(Vec<NodeStagePlan>, Score)> {
    let m = order.len();
    let nodes: Vec<StageNode> = order
        .iter()
        .map(|&i| StageNode {
            available_ram: active[i].1,
            speed: active[i].0.bandwidth_gbps,
        })
        .collect();
    let ranges = assign_layers(&LayerProblem {
        layer_bytes,
        layer_cost: None,
        first_stage_bytes: model.embedding_bytes,
        last_stage_bytes: model.head_bytes,
        nodes: &nodes,
    })
    .ok()?;
    let (mut stages, mut b_time, mut min_hr) = (Vec::with_capacity(m), 0.0_f64, u64::MAX);
    for (rank, (&i, range)) in order.iter().zip(ranges).enumerate() {
        let (spec, usable) = active[i];
        let cnt = range.len() as u64;
        let extra = (if rank == 0 { model.embedding_bytes } else { 0 })
            .saturating_add(if rank + 1 == m { model.head_bytes } else { 0 });
        let weight_bytes = cnt
            .saturating_mul(model.per_layer_weight_bytes)
            .saturating_add(extra);
        let kv_bytes = cnt.saturating_mul(model.kv_budget_per_layer_bytes);
        let headroom_bytes = usable.saturating_sub(weight_bytes.saturating_add(kv_bytes));
        min_hr = min_hr.min(headroom_bytes);
        b_time = b_time.max((cnt as f64) / spec.bandwidth_gbps);
        let tps = if weight_bytes == 0 {
            0.0
        } else {
            (spec.bandwidth_gbps * 1e9) / (weight_bytes as f64)
        };
        stages.push(NodeStagePlan {
            rank,
            node_id: spec.node_id.clone(),
            chip_name: spec.chip_name.clone(),
            layer_start: range.start,
            layer_end: range.end,
            weight_bytes,
            kv_bytes,
            headroom_bytes,
            estimated_stage_tok_s: if tps.is_finite() { tps } else { 0.0 },
        });
    }
    let min_link = (0..m)
        .map(|i| link_bps(active[order[i]].0, active[order[(i + 1) % m]].0))
        .min()
        .unwrap_or(u64::MAX);
    let ids = order.iter().map(|&i| active[i].0.node_id.clone()).collect();
    Some((stages, (b_time, min_link, min_hr, active[order[0]].1, ids)))
}

fn better(a: &Score, b: &Score) -> bool {
    let eps = 1e-12 * a.0.abs().max(b.0.abs()).max(1.0);
    if (a.0 - b.0).abs() > eps {
        a.0 < b.0
    } else {
        (a.1, a.2, a.3, &b.4) > (b.1, b.2, b.3, &a.4)
    }
}

/// Plan a heterogeneous pipeline-parallel assignment across unequal-RAM peers.
pub fn plan_heterogeneous_pipeline(
    peers: &[PeerMemorySpec],
    model: &ModelMemorySpec,
) -> DistributedResult<HeterogeneousPlan> {
    if peers.is_empty() || model.num_layers == 0 {
        return Err(cfg("need at least one peer and one layer"));
    }
    if peers.iter().any(|p| {
        !p.bandwidth_gbps.is_finite()
            || p.bandwidth_gbps <= 0.0
            || !p.link_gbps.is_finite()
            || p.link_gbps <= 0.0
    }) {
        return Err(cfg("bandwidth_gbps and link_gbps must be finite positive"));
    }
    let min_layer = model
        .per_layer_weight_bytes
        .saturating_add(model.kv_budget_per_layer_bytes);
    let total_req = (min_layer as u128)
        .saturating_mul(model.num_layers as u128)
        .saturating_add(u128::from(model.embedding_bytes))
        .saturating_add(u128::from(model.head_bytes));
    let (mut active, mut excluded_peers) = (Vec::with_capacity(peers.len()), Vec::new());
    let ex = |v: &mut Vec<ExcludedPeer>, p: &PeerMemorySpec, usable: u64, reason: String| {
        v.push(ExcludedPeer {
            node_id: p.node_id.clone(),
            chip_name: p.chip_name.clone(),
            usable_bytes: usable,
            min_required_bytes: min_layer,
            reason,
        });
    };
    for p in peers {
        let usable = usable_memory_bytes(p);
        if usable < min_layer {
            ex(
                &mut excluded_peers,
                p,
                usable,
                format!(
                    "usable {:.2} GiB (after {:.2} GiB headroom) < 1-layer min {:.2} GiB",
                    gib(usable),
                    gib(safety_headroom_bytes(p.total_ram_bytes)),
                    gib(min_layer)
                ),
            );
        } else {
            active.push((p, usable));
        }
    }
    active.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| b.0.bandwidth_gbps.total_cmp(&a.0.bandwidth_gbps))
            .then_with(|| a.0.node_id.cmp(&b.0.node_id))
    });
    while active.len() > model.num_layers {
        if let Some((p, u)) = active.pop() {
            ex(
                &mut excluded_peers,
                p,
                u,
                format!("more peers than {} model layers", model.num_layers),
            );
        }
    }
    if active.is_empty() {
        return Err(cfg(format!(
            "no peer can hold 1 layer ({:.2} GiB min; model {:.2} GiB)",
            gib(min_layer),
            total_req as f64 / (GIB as f64)
        )));
    }
    let layer_bytes = vec![min_layer; model.num_layers];
    loop {
        let best = candidate_orders(&active)
            .iter()
            .filter_map(|ord| evaluate(&active, ord, &layer_bytes, model))
            .reduce(|a, c| if better(&c.1, &a.1) { c } else { a });
        if let Some((stages, _)) = best {
            let ring_order = stages.iter().map(|s| s.node_id.clone()).collect();
            let b = stages
                .iter()
                .map(|s| s.estimated_stage_tok_s)
                .fold(f64::INFINITY, f64::min);
            excluded_peers.sort_by(|a, b| a.node_id.cmp(&b.node_id));
            return Ok(HeterogeneousPlan {
                stages,
                excluded_peers,
                ring_order,
                estimated_bottleneck_tok_s: if b.is_finite() { b } else { 0.0 },
            });
        }
        if active.len() <= 1 {
            let rem: u128 = active.iter().map(|(_, u)| u128::from(*u)).sum();
            return Err(cfg(format!(
                "aggregate usable memory ({:.2} GiB, {} excluded) cannot fit model ({:.2} GiB)",
                rem as f64 / (GIB as f64),
                excluded_peers.len(),
                total_req as f64 / (GIB as f64)
            )));
        }
        if let Some((p, u)) = active.pop() {
            ex(
                &mut excluded_peers,
                p,
                u,
                format!(
                    "usable {:.2} GiB cannot fit embedding/head overhead",
                    gib(u)
                ),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk(id: &str, chip: &str, ram_gb: u64, bw: f64, link: f64) -> PeerMemorySpec {
        let total = ram_gb * GIB;
        PeerMemorySpec {
            node_id: id.into(),
            chip_name: chip.into(),
            total_ram_bytes: total,
            working_set_bytes: (total * 3) / 4,
            bandwidth_gbps: bw,
            link_gbps: link,
        }
    }

    fn mdl(layers: usize, l_mb: u64, e_mb: u64, h_mb: u64, kv_mb: u64) -> ModelMemorySpec {
        ModelMemorySpec {
            num_layers: layers,
            per_layer_weight_bytes: l_mb << 20,
            embedding_bytes: e_mb << 20,
            head_bytes: h_mb << 20,
            kv_budget_per_layer_bytes: kv_mb << 20,
        }
    }

    #[test]
    fn safety_headroom_floor_percent_and_overflow() {
        assert_eq!(safety_headroom_bytes(0), (5 * GIB) / 2);
        assert_eq!(safety_headroom_bytes(8 * GIB), (5 * GIB) / 2);
        assert_eq!(safety_headroom_bytes(16 * GIB), (16 * GIB * 18) / 100);
        assert_eq!(safety_headroom_bytes(128 * GIB), (128 * GIB * 18) / 100);
        assert_eq!(
            safety_headroom_bytes(u64::MAX),
            ((u128::from(u64::MAX) * 18) / 100) as u64
        );
    }

    #[test]
    fn m4_128_plus_m1_8_small_and_70b_models() {
        let studio = mk("studio", "M4-Max", 128, 546.0, 120.0);
        let mini = mk("mini", "M1", 8, 68.0, 40.0);
        let p = plan_heterogeneous_pipeline(
            &[mini.clone(), studio.clone()],
            &mdl(32, 128, 256, 256, 16),
        )
        .unwrap();
        assert!(p.excluded_peers.is_empty());
        assert_eq!(p.ring_order, vec!["studio", "mini"]);
        assert!(p.stages[0].layer_end > p.stages[1].layer_end - p.stages[1].layer_start);
        assert!(p.stages[1].weight_bytes + p.stages[1].kv_bytes <= usable_memory_bytes(&mini));
        assert!(p.stages[1].headroom_bytes > 0 && p.estimated_bottleneck_tok_s > 0.0);

        let p70 = plan_heterogeneous_pipeline(
            &[mini.clone(), studio.clone()],
            &mdl(80, 512, 3072, 3072, 64),
        )
        .unwrap();
        assert_eq!(p70.ring_order, vec!["studio"]);
        assert_eq!(p70.stages[0].layer_end, 80);
        assert_eq!(p70.excluded_peers[0].node_id, "mini");
        assert!(!p70.excluded_peers[0].reason.is_empty());
        let oom = plan_heterogeneous_pipeline(&[mini, studio], &mdl(80, 1792, 1024, 1024, 64));
        assert!(oom.unwrap_err().to_string().contains("cannot fit"));
    }

    #[test]
    fn three_node_uneven_cluster_and_determinism() {
        let studio = mk("studio", "M4-Max", 128, 546.0, 120.0);
        let mbp = mk("mbp", "M3-Pro", 36, 150.0, 40.0);
        let air = mk("air", "M2", 16, 100.0, 40.0);
        let m = mdl(64, 512, 2048, 2048, 32);
        let pa =
            plan_heterogeneous_pipeline(&[air.clone(), mbp.clone(), studio.clone()], &m).unwrap();
        assert_eq!(
            pa,
            plan_heterogeneous_pipeline(&[studio, air, mbp], &m).unwrap()
        );
        assert_eq!(pa.stages.len(), 3);
        assert_eq!(pa.stages[0].node_id, "studio");
        assert_eq!(pa.stages.last().unwrap().layer_end, 64);
        assert!(
            pa.stages
                .windows(2)
                .all(|w| w[0].layer_end == w[1].layer_start)
        );

        let (a, b) = (
            mk("alpha", "M4-Max", 64, 400.0, 80.0),
            mk("beta", "M4-Max", 64, 400.0, 80.0),
        );
        let p1 =
            plan_heterogeneous_pipeline(&[a.clone(), b.clone()], &mdl(32, 512, 2048, 2048, 32))
                .unwrap();
        assert_eq!(p1.ring_order, vec!["alpha", "beta"]);
        assert_eq!(
            p1,
            plan_heterogeneous_pipeline(&[b, a], &mdl(32, 512, 2048, 2048, 32)).unwrap()
        );
    }

    #[test]
    fn parse_peer_spec_formats_and_errors() {
        let full = parse_peer_spec("studio:M4-Max:128:546:120").unwrap();
        assert_eq!(full.node_id, "studio");
        assert_eq!(full.chip_name, "M4-Max");
        assert_eq!(full.total_ram_bytes, 128 * GIB);
        assert_eq!(full.working_set_bytes, 96 * GIB);
        assert_eq!(full.bandwidth_gbps, 546.0);
        assert_eq!(full.link_gbps, 120.0);
        let mini = parse_peer_spec("mini:M1:8").unwrap();
        assert_eq!((mini.total_ram_bytes, mini.bandwidth_gbps), (8 * GIB, 68.0));
        let num = parse_peer_spec("box:64:300:80").unwrap();
        assert_eq!((num.total_ram_bytes, num.link_gbps), (64 * GIB, 80.0));
        for bad in [
            "",
            "id",
            ":M1:8",
            "id::8",
            "id:M1:0",
            "id:M1:-8",
            "id:M1:nan",
            "id:M1:8:inf",
            "id:M1:8:1:-1",
            "a:b:c:d:e:f",
        ] {
            assert!(parse_peer_spec(bad).is_err(), "{bad}");
        }
    }
}
