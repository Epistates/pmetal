//! Thunderbolt 5 RDMA / JACCL topology discovery, clique decomposition, and
//! MLX distributed launch-matrix generation.
//!
//! Apple's JACCL backend enables ~3 µs RDMA collectives over Thunderbolt 5 on
//! macOS 26.2+ (`rdma_ctl enable`). Standard JACCL requires an all-to-all mesh
//! among participating ranks; if even a single cable is absent in a 4+ node
//! cluster, naive planners fail back to TCP for every node.
//!
//! This module improves on all-or-nothing RDMA planning in two ways:
//!
//! 1. **Native probing** ([`LocalRdmaCapabilities::probe`]): inspects
//!    `rdma_ctl status` and local `rdma_en*` interfaces without panicking on
//!    older macOS releases or non-macOS hosts.
//! 2. **Maximal RDMA clique decomposition** ([`find_rdma_cliques`],
//!    [`partition_into_rdma_cliques`]): extracts full-mesh RDMA cliques from
//!    arbitrary physical cabling graphs so clusters with partial Thunderbolt 5
//!    meshing can run **Hybrid JACCL-TP × Encrypted-PP** instead of degrading
//!    the entire cluster to TCP.

use crate::error::{DistributedError, DistributedResult};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
use std::net::SocketAddr;
use std::process::Command;

/// Reported state of macOS `rdma_ctl` on the local host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RdmaCtlStatus {
    /// `rdma_ctl status` explicitly reports RDMA enabled.
    Enabled,
    /// `rdma_ctl status` reports RDMA disabled (user must run `rdma_ctl enable` in Recovery).
    Disabled,
    /// `rdma_ctl` binary is absent (macOS < 26.2 or non-macOS platform).
    Unavailable,
    /// `rdma_ctl` ran but produced unrecognized output.
    Unknown,
}

/// Local host's RDMA / Thunderbolt 5 capabilities.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalRdmaCapabilities {
    /// Kernel RDMA control state (`rdma_ctl status`).
    pub rdma_ctl: RdmaCtlStatus,
    /// Active RDMA device interfaces discovered on this host (e.g. `rdma_en2`).
    pub rdma_interfaces: Vec<String>,
    /// Whether `MLX_METAL_FAST_SYNCH=1` is recommended for JACCL execution.
    pub fast_synch_recommended: bool,
}

impl LocalRdmaCapabilities {
    /// True when the local host can participate in JACCL RDMA collectives.
    pub fn is_ready(&self) -> bool {
        self.rdma_ctl == RdmaCtlStatus::Enabled && !self.rdma_interfaces.is_empty()
    }

    /// Probe local macOS RDMA status and `rdma_en*` interfaces safely.
    ///
    /// Never panics and never fails hard if `rdma_ctl` is absent or restricted.
    pub fn probe() -> Self {
        let rdma_ctl = probe_rdma_ctl();
        let rdma_interfaces = probe_local_rdma_interfaces();
        let fast_synch_recommended =
            rdma_ctl == RdmaCtlStatus::Enabled && !rdma_interfaces.is_empty();
        Self {
            rdma_ctl,
            rdma_interfaces,
            fast_synch_recommended,
        }
    }
}

/// Parse stdout/stderr from `rdma_ctl status` into [`RdmaCtlStatus`].
pub fn parse_rdma_ctl_output(output: &str) -> RdmaCtlStatus {
    let lower = output.to_ascii_lowercase();
    let has_off_token = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| tok == "off");
    if lower.contains("disabled") || lower.contains("not enabled") || has_off_token {
        RdmaCtlStatus::Disabled
    } else if lower.contains("enabled") || lower.contains("active") {
        RdmaCtlStatus::Enabled
    } else {
        RdmaCtlStatus::Unknown
    }
}

fn probe_rdma_ctl() -> RdmaCtlStatus {
    #[cfg(target_os = "macos")]
    {
        match Command::new("rdma_ctl").arg("status").output() {
            Ok(out) => {
                let combined = format!(
                    "{}\n{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
                if combined.trim().is_empty() {
                    if out.status.success() {
                        RdmaCtlStatus::Enabled
                    } else {
                        RdmaCtlStatus::Unknown
                    }
                } else {
                    parse_rdma_ctl_output(&combined)
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => RdmaCtlStatus::Unavailable,
            Err(_) => RdmaCtlStatus::Unknown,
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        RdmaCtlStatus::Unavailable
    }
}

fn probe_local_rdma_interfaces() -> Vec<String> {
    let mut found = BTreeSet::new();

    // 1. Enumerate via getifaddrs (fast, no subprocess).
    if let Ok(addrs) = if_addrs::get_if_addrs() {
        for ifa in addrs {
            if is_rdma_interface_name(&ifa.name) {
                found.insert(ifa.name);
            }
        }
    }

    // 2. On macOS, RDMA devices may appear in `ibv_devices` or `ifconfig -l`
    //    even before an IPv4 address is bound.
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = Command::new("ifconfig").arg("-l").output()
            && out.status.success()
        {
            for name in String::from_utf8_lossy(&out.stdout).split_whitespace() {
                if is_rdma_interface_name(name) {
                    found.insert(name.to_owned());
                }
            }
        }
    }

    found.into_iter().collect()
}

/// True if `name` follows Apple's macOS Thunderbolt RDMA naming (`rdma_en*` / `rdma*`).
pub fn is_rdma_interface_name(name: &str) -> bool {
    name.to_ascii_lowercase().starts_with("rdma")
}

/// A directed physical RDMA link observed between two cluster nodes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RdmaLink {
    /// Source node index in the cluster node list.
    pub from_node: usize,
    /// Destination node index in the cluster node list.
    pub to_node: usize,
    /// Local RDMA device name on `from_node` reaching `to_node` (e.g. `"rdma_en2"`).
    pub source_iface: String,
    /// Estimated link bandwidth in Gbps (e.g. `80.0` for TB5 symmetric).
    pub bandwidth_gbps: f64,
    /// Estimated one-way RDMA latency in microseconds (e.g. `3.0`).
    pub latency_us: f64,
}

impl RdmaLink {
    /// Construct a nominal Thunderbolt 5 RDMA link (`80 Gbps`, `3 µs`).
    pub fn thunderbolt5(from_node: usize, to_node: usize, source_iface: impl Into<String>) -> Self {
        Self {
            from_node,
            to_node,
            source_iface: source_iface.into(),
            bandwidth_gbps: 80.0,
            latency_us: 3.0,
        }
    }
}

/// All-to-all `N × N` JACCL RDMA device connectivity matrix.
///
/// Serializes directly to the JSON structure expected by MLX's
/// `MLX_IBV_DEVICES` configuration file/variable (`null` on the diagonal,
/// `"rdma_enX"` on every off-diagonal `[i][j]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JacclMeshMatrix {
    /// Ordered node identifiers corresponding to rank `0..N`.
    pub node_ids: Vec<String>,
    /// `devices[i][j]` is the RDMA interface on rank `i` wired to rank `j`.
    pub devices: Vec<Vec<Option<String>>>,
}

impl JacclMeshMatrix {
    /// Verify every off-diagonal entry is populated and the diagonal is `None`.
    pub fn is_full_mesh(&self) -> bool {
        let n = self.node_ids.len();
        if n < 2 || self.devices.len() != n {
            return false;
        }
        for (i, row) in self.devices.iter().enumerate() {
            if row.len() != n {
                return false;
            }
            for (j, cell) in row.iter().enumerate() {
                if i == j {
                    if cell.is_some() {
                        return false;
                    }
                } else if cell.is_none() {
                    return false;
                }
            }
        }
        true
    }

    /// Serialize `devices` into the exact JSON format expected by MLX JACCL
    /// (`MLX_IBV_DEVICES`).
    pub fn to_mlx_ibv_devices_json(&self) -> DistributedResult<String> {
        serde_json::to_string(&self.devices).map_err(|e| {
            DistributedError::Protocol(format!("failed to serialize JACCL matrix: {e}"))
        })
    }
}

/// Ready-to-apply MLX JACCL environment configuration for one rank.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JacclLaunchEnv {
    /// Serialized `MLX_IBV_DEVICES` JSON matrix.
    pub mlx_ibv_devices_json: String,
    /// Coordinator IP:port (`MLX_JACCL_COORDINATOR`) reachable by every rank.
    pub mlx_jaccl_coordinator: SocketAddr,
    /// Rank index within this JACCL group (`MLX_RANK`).
    pub mlx_rank: usize,
    /// World size of this JACCL group (`MLX_WORLD_SIZE`).
    pub mlx_world_size: usize,
    /// Enable `MLX_METAL_FAST_SYNCH=1` for low-latency GPU sync.
    pub mlx_metal_fast_synch: bool,
}

impl JacclLaunchEnv {
    /// Construct launch environment for `rank` in `mesh` using `coordinator`.
    pub fn for_rank(
        mesh: &JacclMeshMatrix,
        rank: usize,
        coordinator: SocketAddr,
        fast_synch: bool,
    ) -> DistributedResult<Self> {
        let world_size = mesh.node_ids.len();
        if rank >= world_size {
            return Err(DistributedError::Config(format!(
                "JACCL rank {rank} out of bounds for world_size {world_size}"
            )));
        }
        if !mesh.is_full_mesh() {
            return Err(DistributedError::Config(
                "JACCL requires a full bidirectional RDMA mesh across all group ranks".into(),
            ));
        }
        Ok(Self {
            mlx_ibv_devices_json: mesh.to_mlx_ibv_devices_json()?,
            mlx_jaccl_coordinator: coordinator,
            mlx_rank: rank,
            mlx_world_size: world_size,
            mlx_metal_fast_synch: fast_synch,
        })
    }

    /// Write the `MLX_IBV_DEVICES` matrix JSON to `path` and return the
    /// `(KEY, VALUE)` environment pairs suitable for `Command::envs` (MLX's
    /// JACCL backend expects `MLX_IBV_DEVICES` to be a filesystem path).
    pub fn write_and_export_env(
        &self,
        devices_json_path: &std::path::Path,
    ) -> DistributedResult<Vec<(&'static str, String)>> {
        std::fs::write(devices_json_path, self.mlx_ibv_devices_json.as_bytes())?;
        Ok(self.as_env_pairs_with_devices_file(devices_json_path))
    }

    /// Export `(KEY, VALUE)` pairs pointing `MLX_IBV_DEVICES` at an already
    /// written JSON file path.
    pub fn as_env_pairs_with_devices_file(
        &self,
        devices_json_path: &std::path::Path,
    ) -> Vec<(&'static str, String)> {
        let mut envs = vec![
            (
                "MLX_IBV_DEVICES",
                devices_json_path.to_string_lossy().into_owned(),
            ),
            (
                "MLX_JACCL_COORDINATOR",
                self.mlx_jaccl_coordinator.to_string(),
            ),
            ("MLX_RANK", self.mlx_rank.to_string()),
            ("MLX_WORLD_SIZE", self.mlx_world_size.to_string()),
        ];
        if self.mlx_metal_fast_synch {
            envs.push(("MLX_METAL_FAST_SYNCH", "1".to_owned()));
        }
        envs
    }

    /// Export `(KEY, VALUE)` environment pairs with inline JSON in
    /// `MLX_IBV_DEVICES` (useful for diagnostics; prefer
    /// [`Self::write_and_export_env`] when launching MLX JACCL processes).
    pub fn as_env_pairs(&self) -> Vec<(&'static str, String)> {
        let mut envs = vec![
            ("MLX_IBV_DEVICES", self.mlx_ibv_devices_json.clone()),
            (
                "MLX_JACCL_COORDINATOR",
                self.mlx_jaccl_coordinator.to_string(),
            ),
            ("MLX_RANK", self.mlx_rank.to_string()),
            ("MLX_WORLD_SIZE", self.mlx_world_size.to_string()),
        ];
        if self.mlx_metal_fast_synch {
            envs.push(("MLX_METAL_FAST_SYNCH", "1".to_owned()));
        }
        envs
    }
}

/// Build an all-to-all [`JacclMeshMatrix`] for the given ordered `clique` of
/// node indices, validating that every ordered pair `(u, v)` has a directed
/// [`RdmaLink`].
pub fn build_jaccl_mesh(
    node_ids: &[String],
    clique: &[usize],
    links: &[RdmaLink],
) -> DistributedResult<JacclMeshMatrix> {
    if clique.len() < 2 {
        return Err(DistributedError::Config(
            "JACCL mesh requires at least 2 nodes".into(),
        ));
    }
    let mut seen_nodes = BTreeSet::new();
    for &idx in clique {
        if !seen_nodes.insert(idx) {
            return Err(DistributedError::Config(format!(
                "duplicate node index {idx} in JACCL clique"
            )));
        }
    }
    let mut lookup: HashMap<(usize, usize), &str> = HashMap::with_capacity(links.len());
    for link in links {
        lookup
            .entry((link.from_node, link.to_node))
            .or_insert(link.source_iface.as_str());
    }

    let n = clique.len();
    let mut ids = Vec::with_capacity(n);
    for &idx in clique {
        let id = node_ids
            .get(idx)
            .ok_or_else(|| DistributedError::Config(format!("clique index {idx} out of bounds")))?;
        ids.push(id.clone());
    }

    let mut devices = vec![vec![None; n]; n];
    for (i, &u) in clique.iter().enumerate() {
        for (j, &v) in clique.iter().enumerate() {
            if i == j {
                continue;
            }
            let iface = lookup.get(&(u, v)).ok_or_else(|| {
                DistributedError::Config(format!(
                    "missing directed RDMA link from node {} ({u}) to node {} ({v})",
                    ids[i], ids[j]
                ))
            })?;
            devices[i][j] = Some((*iface).to_owned());
        }
    }

    Ok(JacclMeshMatrix {
        node_ids: ids,
        devices,
    })
}

/// Find all maximal bidirectional RDMA cliques of size `>= 2` using
/// Bron-Kerbosch with pivoting.
///
/// Returned cliques are sorted largest-first, then lexicographically by node
/// index for deterministic placement across all nodes in the cluster.
pub fn find_rdma_cliques(num_nodes: usize, links: &[RdmaLink]) -> Vec<Vec<usize>> {
    let adj = bidirectional_adjacency(num_nodes, links);
    let mut r = Vec::new();
    let p: BTreeSet<usize> = (0..num_nodes).collect();
    let x = BTreeSet::new();
    let mut cliques = Vec::new();
    bron_kerbosch(&adj, &mut r, p, x, &mut cliques);

    cliques.retain(|c| c.len() >= 2);
    for c in &mut cliques {
        c.sort_unstable();
    }
    cliques.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    cliques
}

/// Partition `0..num_nodes` into disjoint RDMA cliques (size `>= 2`) plus any
/// remaining singleton nodes so partial Thunderbolt 5 meshes can still execute
/// **Hybrid JACCL-TP (inside cliques) × Encrypted-PP (across cliques)**.
///
/// Prefers equal-sized cliques of size `>= 2` when possible (ideal for
/// symmetric hybrid `TP × PP` stages).
pub fn partition_into_rdma_cliques(num_nodes: usize, links: &[RdmaLink]) -> Vec<Vec<usize>> {
    let mut remaining: BTreeSet<usize> = (0..num_nodes).collect();
    let mut groups: Vec<Vec<usize>> = Vec::new();

    while remaining.len() >= 2 {
        // Filter links strictly to remaining nodes and find maximal cliques.
        let filtered: Vec<RdmaLink> = links
            .iter()
            .filter(|l| remaining.contains(&l.from_node) && remaining.contains(&l.to_node))
            .cloned()
            .collect();
        let cliques = find_rdma_cliques(num_nodes, &filtered);
        let Some(best) = cliques.into_iter().next() else {
            break;
        };
        for &node in &best {
            remaining.remove(&node);
        }
        groups.push(best);
    }

    for leftover in remaining {
        groups.push(vec![leftover]);
    }
    groups.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    groups
}

fn bidirectional_adjacency(num_nodes: usize, links: &[RdmaLink]) -> Vec<BTreeSet<usize>> {
    let mut directed: BTreeSet<(usize, usize)> = BTreeSet::new();
    for l in links {
        if l.from_node < num_nodes && l.to_node < num_nodes && l.from_node != l.to_node {
            directed.insert((l.from_node, l.to_node));
        }
    }
    let mut adj = vec![BTreeSet::new(); num_nodes];
    for &(u, v) in &directed {
        if directed.contains(&(v, u)) {
            adj[u].insert(v);
            adj[v].insert(u);
        }
    }
    adj
}

fn bron_kerbosch(
    adj: &[BTreeSet<usize>],
    r: &mut Vec<usize>,
    mut p: BTreeSet<usize>,
    mut x: BTreeSet<usize>,
    out: &mut Vec<Vec<usize>>,
) {
    if p.is_empty() && x.is_empty() {
        out.push(r.clone());
        return;
    }

    // Pivot: choose u in P U X maximizing |P ∩ N(u)|.
    let pivot = p
        .union(&x)
        .copied()
        .max_by_key(|&u| adj[u].intersection(&p).count());

    let candidates: Vec<usize> = match pivot {
        Some(u) => p.difference(&adj[u]).copied().collect(),
        None => p.iter().copied().collect(),
    };

    for v in candidates {
        r.push(v);
        let p_next: BTreeSet<usize> = p.intersection(&adj[v]).copied().collect();
        let x_next: BTreeSet<usize> = x.intersection(&adj[v]).copied().collect();
        bron_kerbosch(adj, r, p_next, x_next, out);
        r.pop();
        p.remove(&v);
        x.insert(v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_rdma_ctl_variants() {
        assert_eq!(
            parse_rdma_ctl_output("RDMA is enabled"),
            RdmaCtlStatus::Enabled
        );
        assert_eq!(
            parse_rdma_ctl_output("RDMA status: active"),
            RdmaCtlStatus::Enabled
        );
        assert_eq!(
            parse_rdma_ctl_output("RDMA is disabled"),
            RdmaCtlStatus::Disabled
        );
        assert_eq!(
            parse_rdma_ctl_output("RDMA is not enabled"),
            RdmaCtlStatus::Disabled
        );
        assert_eq!(parse_rdma_ctl_output(""), RdmaCtlStatus::Unknown);
    }

    #[test]
    fn full_mesh_jaccl_matrix_and_launch_env() {
        let ids = vec!["studio-a".to_owned(), "studio-b".to_owned()];
        let links = vec![
            RdmaLink::thunderbolt5(0, 1, "rdma_en2"),
            RdmaLink::thunderbolt5(1, 0, "rdma_en3"),
        ];
        let mesh = build_jaccl_mesh(&ids, &[0, 1], &links).unwrap();
        assert!(mesh.is_full_mesh());
        assert_eq!(
            mesh.to_mlx_ibv_devices_json().unwrap(),
            r#"[[null,"rdma_en2"],["rdma_en3",null]]"#
        );

        let coord: SocketAddr = "169.254.1.1:52417".parse().unwrap();
        let env = JacclLaunchEnv::for_rank(&mesh, 1, coord, true).unwrap();
        let pairs = env.as_env_pairs();
        assert!(pairs.contains(&("MLX_RANK", "1".to_owned())));
        assert!(pairs.contains(&("MLX_WORLD_SIZE", "2".to_owned())));
        assert!(pairs.contains(&("MLX_METAL_FAST_SYNCH", "1".to_owned())));
    }

    #[test]
    fn partial_mesh_decomposes_into_two_rdma_cliques() {
        // 4 Mac Studios wired as two Thunderbolt 5 pairs (0-1 and 2-3),
        // without cross-pair RDMA cables (e.g. Ethernet between pairs).
        // Standard JACCL rejects all 4 nodes; PMetal decomposes into 2 cliques
        // for Hybrid JACCL-TP=2 × Encrypted-PP=2.
        let links = vec![
            RdmaLink::thunderbolt5(0, 1, "rdma_en2"),
            RdmaLink::thunderbolt5(1, 0, "rdma_en2"),
            RdmaLink::thunderbolt5(2, 3, "rdma_en2"),
            RdmaLink::thunderbolt5(3, 2, "rdma_en2"),
        ];
        let cliques = find_rdma_cliques(4, &links);
        assert_eq!(cliques, vec![vec![0, 1], vec![2, 3]]);

        let partition = partition_into_rdma_cliques(4, &links);
        assert_eq!(partition, vec![vec![0, 1], vec![2, 3]]);
    }

    #[test]
    fn asymmetric_rdma_link_is_not_treated_as_clique() {
        let links = vec![RdmaLink::thunderbolt5(0, 1, "rdma_en2")];
        assert!(find_rdma_cliques(2, &links).is_empty());

        let ids = vec!["a".to_owned(), "b".to_owned()];
        assert!(build_jaccl_mesh(&ids, &[0, 1], &links).is_err());
    }

    #[test]
    fn local_rdma_probe_never_panics() {
        let caps = LocalRdmaCapabilities::probe();
        assert_eq!(
            caps.is_ready(),
            caps.rdma_ctl == RdmaCtlStatus::Enabled && !caps.rdma_interfaces.is_empty()
        );
        assert_eq!(caps.fast_synch_recommended, caps.is_ready());
        assert!(
            caps.rdma_interfaces
                .iter()
                .all(|iface| is_rdma_interface_name(iface)),
            "unexpected non-rdma interface: {:?}",
            caps.rdma_interfaces
        );
    }

    #[test]
    fn rdma_interface_name_prefix_matching() {
        assert!(is_rdma_interface_name("rdma_en2"));
        assert!(is_rdma_interface_name("RDMA_EN0"));
        assert!(is_rdma_interface_name("rdma0"));
        assert!(is_rdma_interface_name("rdma"));
        assert!(!is_rdma_interface_name("en0"));
        assert!(!is_rdma_interface_name("bridge0"));
        assert!(!is_rdma_interface_name(""));
    }
}
