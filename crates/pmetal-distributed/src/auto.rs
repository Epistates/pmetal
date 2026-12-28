//! Auto-discovery distributed backend.
//!
//! This module provides a zero-configuration distributed training backend
//! that automatically discovers peers on the local network using mDNS/Bonjour.
//!
//! # Usage
//!
//! ```no_run
//! use pmetal_distributed::{AutoDiscoveryBackend, DistributedContext, ReduceOp};
//! use std::time::Duration;
//!
//! # async fn sync(gradients: &mut [f32]) -> anyhow::Result<()> {
//! // Create backend with automatic peer discovery
//! let backend = AutoDiscoveryBackend::new().await?;
//!
//! // Wait for peers to join and establish the ring
//! backend.wait_for_peers(2, Duration::from_secs(30)).await?;
//! backend.establish_ring().await?;
//!
//! // Use for distributed training
//! let ctx = DistributedContext::new(Box::new(backend));
//! ctx.all_reduce_f32(gradients, ReduceOp::Mean).await?;
//! # Ok(())
//! # }
//! ```

use crate::collective::{HeartbeatMonitorHandle, RingCollective};
use crate::discovery::{DiscoveryEvent, DiscoveryService};
use crate::error::DistributedError;
use crate::fabric::{InterfaceKind, LocalFabric, probe_local_fabric};
use crate::identity::NodeIdentity;
use crate::link_recovery::{LinkEpoch, PeerStatus};
use crate::namespace::NetworkNamespace;
use crate::peer::PeerId;
use crate::secret::ClusterSecret;
use crate::topology::{NodeProfile, SharedTopology, new_shared_topology};
use crate::transport::{Channel, LinkSecurity, RingMembership, TcpTransport, negotiate_ring_epoch};
use crate::{DistributedBackend, ReduceOp};
use anyhow::Result;
use async_trait::async_trait;
use pmetal_core::sync::{locked, read_locked, write_locked};
use std::net::SocketAddr;
use std::ops::Range;
use std::sync::{Arc, RwLock};
use std::time::Duration;
use tokio::sync::{Mutex, mpsc};
use tracing::{debug, error, info, warn};

/// Default port for gradient exchange.
const DEFAULT_GRADIENT_PORT: u16 = 52416;

/// Default port for discovery/libp2p.
const DEFAULT_DISCOVERY_PORT: u16 = 52415;

/// Configuration for auto-discovery backend.
#[derive(Debug, Clone, pmetal_core::ConfigBuilder)]
#[non_exhaustive]
pub struct AutoDiscoveryConfig {
    /// Port for gradient exchange (default: 52416).
    pub gradient_port: u16,
    /// Port for libp2p discovery (default: 52415).
    pub discovery_port: u16,
    /// Minimum peers required before training can start.
    pub min_peers: usize,
    /// Maximum time to wait for peers.
    pub peer_timeout: Duration,
    /// Local node profile (for topology awareness).
    pub profile: NodeProfile,
    /// The cluster secret that admits machines to the ring and encrypts its
    /// traffic. Left unset it is looked up as [`ClusterSecret::resolve`]
    /// does (`PMETAL_CLUSTER_SECRET`, then `~/.pmetal/cluster_secret`).
    pub secret: Option<ClusterSecret>,
    /// Allow an unauthenticated, unencrypted ring when no secret exists.
    /// Anyone on the network can then read gradients and inject their own;
    /// for local experiments only.
    pub allow_plaintext: bool,
}

impl Default for AutoDiscoveryConfig {
    fn default() -> Self {
        Self {
            gradient_port: DEFAULT_GRADIENT_PORT,
            discovery_port: DEFAULT_DISCOVERY_PORT,
            min_peers: 1,
            peer_timeout: Duration::from_secs(60),
            profile: NodeProfile::default(),
            secret: None,
            allow_plaintext: false,
        }
    }
}

/// Auto-discovery distributed backend.
///
/// Automatically discovers peers on the local network using mDNS/Bonjour
/// and establishes connections for gradient synchronization.
pub struct AutoDiscoveryBackend {
    /// Our node identity.
    identity: NodeIdentity,
    /// Configuration.
    config: AutoDiscoveryConfig,
    /// Local network fabric snapshot (Thunderbolt / Ethernet / Wi-Fi NICs).
    /// Used to classify peer addresses and pick the best fabric per ring edge.
    fabric: Arc<LocalFabric>,
    /// Cluster topology.
    topology: SharedTopology,
    /// Discovery state.
    discovery_state: Arc<RwLock<crate::discovery::DiscoveryState>>,
    /// How the ring's links are protected.
    security: LinkSecurity,
    /// The formed ring behind a recoverable `RwLock`. Swapped out when
    /// `reconnect_ring` rebuilds after a transient link drop or topology change.
    ring: Arc<RwLock<Option<Arc<RingCollective>>>>,
    /// Serializes concurrent `establish_ring` / `reconnect_ring` attempts so
    /// only one caller performs TCP connection setup at a time.
    ring_init_lock: Mutex<()>,
    /// Cancellable background heartbeat monitor driving `needs_health_poll`.
    heartbeat_handle: std::sync::Mutex<Option<HeartbeatMonitorHandle>>,
    /// Background task running the libp2p discovery swarm; aborted on Drop so
    /// the discovery socket (default port 52415) is released immediately.
    discovery_handle: tokio::task::JoinHandle<()>,
    /// Background task continuously draining discovery events into `topology`
    /// so the bounded channel never fills and deadlocks the swarm.
    event_pump_handle: tokio::task::JoinHandle<()>,
}

impl Drop for AutoDiscoveryBackend {
    fn drop(&mut self) {
        if let Some(handle) = locked(&self.heartbeat_handle).take() {
            handle.cancel();
            drop(handle);
        }
        self.discovery_handle.abort();
        self.event_pump_handle.abort();
    }
}

impl AutoDiscoveryBackend {
    /// Create a new auto-discovery backend with default configuration.
    pub async fn new() -> Result<Self> {
        Self::with_config(AutoDiscoveryConfig::default()).await
    }

    /// Create a new auto-discovery backend with custom configuration.
    pub async fn with_config(config: AutoDiscoveryConfig) -> Result<Self> {
        let security = LinkSecurity::from_config(&crate::config::DistributedConfig {
            secret: config.secret.clone(),
            allow_plaintext: config.allow_plaintext,
            ..crate::config::DistributedConfig::new(Vec::new(), 0)
        })?;
        let identity = NodeIdentity::load_or_generate()?;
        let namespace = NetworkNamespace::default();
        let fabric = Arc::new(probe_local_fabric());
        let topology = new_shared_topology(*identity.peer_id(), config.profile.clone());

        // Seed the local node's advertised addresses from the fabric probe so
        // that peer-side ring formation can prefer Thunderbolt right away.
        {
            let mut t = write_locked(&topology);
            let local_addrs: Vec<_> = fabric
                .advertised_addrs()
                .into_iter()
                .map(|(ip, kind)| (SocketAddr::new(ip, config.gradient_port), kind))
                .collect();
            t.set_local_addrs(local_addrs);
        }

        let (event_tx, mut event_rx) = mpsc::channel(256);

        let mut discovery = DiscoveryService::new(
            identity.clone(),
            namespace.clone(),
            config.discovery_port,
            event_tx,
        );
        // Peers prove they hold the cluster secret before they count as
        // members; without that, any machine on the LAN joins the topology.
        if let LinkSecurity::Authenticated(secret) = &security {
            discovery = discovery.with_secret(secret.clone());
        }
        let discovery_state = discovery.state();

        let discovery_handle = tokio::spawn(async move {
            if let Err(e) = discovery.run().await {
                error!("Discovery service error: {}", e);
            }
        });

        // Continuously pump discovery events into `topology` so the bounded
        // channel can never fill and stall the libp2p swarm after wait_for_peers.
        let pump_fabric = Arc::clone(&fabric);
        let pump_topology = Arc::clone(&topology);
        let pump_state = Arc::clone(&discovery_state);
        let event_pump_handle = tokio::spawn(async move {
            while let Some(event) = event_rx.recv().await {
                apply_discovery_event(&pump_fabric, &pump_topology, &pump_state, event);
            }
        });

        let tb_count = fabric
            .interfaces()
            .iter()
            .filter(|i| i.kind == InterfaceKind::Thunderbolt)
            .count();
        info!(
            "AutoDiscoveryBackend initialized: peer_id={}, gradient_port={}, discovery_port={}, tb_ifaces={}",
            identity.peer_id(),
            config.gradient_port,
            config.discovery_port,
            tb_count,
        );

        Ok(Self {
            identity,
            config,
            fabric,
            topology,
            discovery_state,
            security,
            ring: Arc::new(RwLock::new(None)),
            ring_init_lock: Mutex::new(()),
            heartbeat_handle: std::sync::Mutex::new(None),
            discovery_handle,
            event_pump_handle,
        })
    }

    /// Snapshot of this node's network fabric (NICs and their kinds).
    /// Used by `pmetal cluster status` and for fabric-aware routing decisions.
    pub fn fabric(&self) -> Arc<LocalFabric> {
        Arc::clone(&self.fabric)
    }

    /// Get the local node's peer ID.
    pub fn peer_id(&self) -> &PeerId {
        self.identity.peer_id()
    }

    /// Get the local node's peer ID as a string.
    pub fn peer_id_string(&self) -> String {
        self.identity.peer_id_string()
    }

    /// Get the current cluster topology.
    pub fn topology(&self) -> SharedTopology {
        Arc::clone(&self.topology)
    }

    /// Get the number of discovered peers.
    pub fn peer_count(&self) -> usize {
        read_locked(&self.discovery_state).connected_count()
    }

    /// Wait for the minimum number of peers configured in [`AutoDiscoveryConfig`].
    pub async fn wait_for_configured_peers(&self) -> Result<usize> {
        self.wait_for_peers(self.config.min_peers, self.config.peer_timeout)
            .await
    }

    /// Wait for a minimum number of peers to be discovered.
    ///
    /// Returns the number of peers found, or an error if timeout occurs.
    pub async fn wait_for_peers(
        &self,
        min_peers: usize,
        timeout_duration: Duration,
    ) -> Result<usize> {
        info!(
            "Waiting for {} peers (timeout: {:?})",
            min_peers, timeout_duration
        );

        let start = std::time::Instant::now();

        while start.elapsed() < timeout_duration {
            let count = self.peer_count();
            if count >= min_peers {
                info!("Found {} peers, proceeding", count);
                return Ok(count);
            }

            // Brief sleep before checking again
            tokio::time::sleep(Duration::from_millis(50)).await;
        }

        let count = self.peer_count();
        if count >= min_peers {
            Ok(count)
        } else {
            Err(DistributedError::Protocol(format!(
                "Timeout waiting for peers: found {} of {} required",
                count, min_peers
            ))
            .into())
        }
    }
}

/// Apply a discovery event to the shared cluster topology.
fn apply_discovery_event(
    fabric: &LocalFabric,
    topology: &SharedTopology,
    discovery_state: &Arc<RwLock<crate::discovery::DiscoveryState>>,
    event: DiscoveryEvent,
) {
    match event {
        DiscoveryEvent::PeerDiscovered { peer_id, addresses } => {
            debug!("Discovered peer: {} at {:?}", peer_id, addresses);
        }
        DiscoveryEvent::PeerConnected { peer_id, address } => {
            let kind = fabric.classify_peer(&address.ip());
            info!(
                "Connected to peer: {} at {} via {}",
                peer_id,
                address,
                kind.tag()
            );

            let extra = read_locked(discovery_state)
                .get_peer(&peer_id)
                .map(|p| p.all_socket_addrs())
                .unwrap_or_default();
            let all_addrs = compose_peer_addrs(fabric, address, kind, &extra);

            let mut topology = write_locked(topology);
            topology.add_node(peer_id, all_addrs);
        }
        DiscoveryEvent::PeerDisconnected { peer_id } => {
            warn!("Disconnected from peer: {}", peer_id);

            let mut topology = write_locked(topology);
            topology.remove_node(&peer_id);
        }
        DiscoveryEvent::PeerExpired { peer_id } => {
            debug!("Peer expired: {}", peer_id);
        }
    }
}

impl AutoDiscoveryBackend {
    /// Internal ring setup — performs the actual TCP connection work with
    /// mandatory Ed25519 rank-to-`PeerId` authentication and epoch negotiation.
    async fn establish_ring_inner(
        &self,
        proposed_epoch: u64,
    ) -> Result<(Arc<RingCollective>, u64)> {
        // Collect all needed data from topology while holding the lock
        let (local_rank, world_size, endpoints, peer_ids, typed_peer_ids, peer_id_bytes) = {
            let topology = read_locked(&self.topology);

            if !topology.can_form_ring() {
                return Err(DistributedError::Protocol(
                    "Not enough peers to form ring (need at least 2 nodes)".into(),
                )
                .into());
            }

            let ring_order = topology.ring_order();
            let local_rank = topology.local_rank();
            let world_size = ring_order.len();

            // Collect every fabric path per peer in ring order, best first.
            // The transport will try them in order on connect failure, so a
            // disconnected Thunderbolt cable falls back to Ethernet without
            // reforming the ring.
            let mut endpoints: Vec<Vec<SocketAddr>> = Vec::with_capacity(ring_order.len());
            for n in &ring_order {
                let v: Vec<SocketAddr> = n
                    .addrs
                    .iter()
                    .map(|(a, _)| SocketAddr::new(a.ip(), self.config.gradient_port))
                    .collect();
                endpoints.push(v);
            }

            // Collect peer IDs for logging and Ed25519 handshake binding.
            let peer_ids: Vec<String> = ring_order.iter().map(|n| n.peer_id.to_base58()).collect();
            let typed_peer_ids: Vec<PeerId> = ring_order.iter().map(|n| n.peer_id).collect();
            let peer_id_bytes: Vec<Vec<u8>> =
                ring_order.iter().map(|n| n.peer_id.to_bytes()).collect();

            (
                local_rank,
                world_size,
                endpoints,
                peer_ids,
                typed_peer_ids,
                peer_id_bytes,
            )
        }; // topology lock released here

        info!(
            "Establishing ring: rank={}/{}, peers={:?}",
            local_rank, world_size, peer_ids
        );

        let reachable_count = endpoints.iter().filter(|e| !e.is_empty()).count();
        if reachable_count < 2 {
            return Err(DistributedError::Protocol(
                "Not enough peers with known addresses to form ring".into(),
            )
            .into());
        }

        let config = crate::config::DistributedConfig {
            nodes: endpoints
                .iter()
                .map(|e| {
                    e.first().copied().unwrap_or_else(|| {
                        "0.0.0.0:0".parse().expect("placeholder addr always valid")
                    })
                })
                .collect(),
            fallback_addrs: endpoints
                .iter()
                .map(|e| e.iter().skip(1).copied().collect())
                .collect(),
            rank: local_rank,
            connection_timeout_ms: 30000,
            max_retries: 50,
            secret: None,
            allow_plaintext: false,
            identity: Some(self.identity.clone()),
            peer_ids: Some(typed_peer_ids),
        };

        // Every rank must agree on who is in the ring, and that is a fact
        // about peer identities, not about addresses (each machine sees its
        // peers at different, fabric-specific ones).
        let membership = RingMembership::from_ids(local_rank, &peer_id_bytes);
        let (mut sender, mut receiver) = TcpTransport::connect_ring(
            &config,
            self.security.clone(),
            membership,
            None,
            Channel::Ring,
        )
        .await?;

        let negotiated_epoch = if proposed_epoch > 0 {
            negotiate_ring_epoch(&mut sender, &mut receiver, world_size, proposed_epoch).await?
        } else {
            0
        };

        info!("Ring established successfully (epoch={})", negotiated_epoch);
        let ring = Arc::new(RingCollective::new(
            local_rank, world_size, sender, receiver,
        ));
        Ok((ring, negotiated_epoch))
    }

    fn install_ring(&self, ring: Arc<RingCollective>) {
        let next_rank = (ring.rank() + 1) % ring.world_size();
        let topology = Arc::clone(&self.topology);
        let ring_weak = Arc::downgrade(&ring);
        let hb = ring.spawn_heartbeat_monitor(Duration::from_secs(1), move |status| {
            let topo = read_locked(&topology);
            let ring_order = topo.ring_order();
            let peer_alive = ring_order.get(next_rank).is_some();
            if peer_alive {
                if let Some(r) = ring_weak.upgrade() {
                    let _ = r.record_heartbeat_ack(status.epoch, Duration::from_millis(0));
                }
            } else {
                warn!(
                    "Heartbeat poll: next ring peer (rank {}) missing from topology (epoch={:?})",
                    next_rank, status.epoch
                );
            }
        });
        if let Some(prev_hb) = locked(&self.heartbeat_handle).replace(hb) {
            prev_hb.cancel();
        }
        *write_locked(&self.ring) = Some(ring);
    }

    /// Ensure the ring is established (or re-established if previously
    /// invalidated). Concurrent callers serialize through `ring_init_lock`.
    pub async fn establish_ring(&self) -> Result<()> {
        self.ring().await.map(|_| ())
    }

    /// Re-establish the ring after a transient link drop or topology change,
    /// negotiating a strictly higher monotonic [`LinkEpoch`] across ranks and
    /// restarting the background heartbeat monitor.
    pub async fn reconnect_ring(&self) -> Result<LinkEpoch> {
        let _guard = self.ring_init_lock.lock().await;
        let current_epoch = read_locked(&self.ring)
            .as_ref()
            .map(|r| r.current_epoch().epoch)
            .unwrap_or(0);
        let proposed = current_epoch.saturating_add(1);
        let (new_ring, negotiated) = self.establish_ring_inner(proposed).await?;
        let epoch = LinkEpoch::new(negotiated, 0);
        self.install_ring(new_ring);
        Ok(epoch)
    }

    /// Drop the active ring handle and cancel its heartbeat monitor so the next
    /// collective or [`Self::establish_ring`] forms a fresh ring from topology.
    pub fn invalidate_ring(&self) {
        if let Some(hb) = locked(&self.heartbeat_handle).take() {
            hb.cancel();
        }
        *write_locked(&self.ring) = None;
    }

    async fn ring(&self) -> Result<Arc<RingCollective>> {
        let existing = read_locked(&self.ring).clone();
        if let Some(existing) = existing
            && !existing.is_poisoned()
            && !existing.is_degraded()
        {
            return Ok(existing);
        }
        let _guard = self.ring_init_lock.lock().await;
        let existing = read_locked(&self.ring).clone();
        if let Some(existing) = existing {
            if !existing.is_poisoned() && !existing.is_degraded() {
                return Ok(existing);
            }
            let proposed = existing.current_epoch().epoch.saturating_add(1);
            let (new_ring, _epoch) = self.establish_ring_inner(proposed).await?;
            self.install_ring(Arc::clone(&new_ring));
            return Ok(new_ring);
        }
        let (new_ring, _epoch) = self.establish_ring_inner(0).await?;
        self.install_ring(Arc::clone(&new_ring));
        Ok(new_ring)
    }

    /// Check if a healthy ring is currently established.
    pub fn is_ring_ready(&self) -> bool {
        read_locked(&self.ring)
            .as_ref()
            .is_some_and(|r| !r.is_poisoned() && !r.is_degraded())
    }

    /// Active monotonic [`LinkEpoch`] if a ring is established.
    pub fn current_epoch(&self) -> Option<LinkEpoch> {
        read_locked(&self.ring).as_ref().map(|r| r.current_epoch())
    }

    /// Snapshot the next-peer health status if a ring is established.
    pub fn peer_status(&self) -> Option<PeerStatus> {
        read_locked(&self.ring).as_ref().map(|r| r.peer_status())
    }

    /// True if the active ring is degraded and awaiting recovery.
    pub fn is_degraded(&self) -> bool {
        read_locked(&self.ring)
            .as_ref()
            .is_some_and(|r| r.is_degraded())
    }
}

#[async_trait]
impl DistributedBackend for AutoDiscoveryBackend {
    fn rank(&self) -> usize {
        match read_locked(&self.ring).as_ref() {
            Some(ring) => ring.rank(),
            None => read_locked(&self.topology).local_rank(),
        }
    }

    fn world_size(&self) -> usize {
        match read_locked(&self.ring).as_ref() {
            Some(ring) => ring.world_size(),
            None => read_locked(&self.topology).node_count(),
        }
    }

    async fn all_reduce_f32(&self, data: &mut [f32], op: ReduceOp) -> Result<()> {
        self.ring().await?.all_reduce(data, op).await
    }

    async fn reduce_scatter_f32(&self, data: &mut [f32], op: ReduceOp) -> Result<Range<usize>> {
        self.ring().await?.reduce_scatter(data, op).await
    }

    async fn all_gather_f32_in_place(&self, data: &mut [f32]) -> Result<()> {
        self.ring().await?.all_gather_in_place(data).await
    }

    async fn all_gather_bytes(&self, local: &[u8]) -> Result<Vec<Vec<u8>>> {
        self.ring().await?.all_gather_bytes(local).await
    }

    async fn broadcast(&self, buffer: &mut [u8], root: usize) -> Result<()> {
        self.ring().await?.broadcast(buffer, root).await
    }

    async fn barrier(&self) -> Result<()> {
        self.ring().await?.barrier().await
    }

    fn traffic(&self) -> Option<(u64, u64)> {
        read_locked(&self.ring).as_ref().map(|r| r.traffic())
    }
}

/// Build the deduplicated `(addr, kind)` list for a freshly-connected peer.
///
/// `primary` / `primary_kind` come from libp2p's actual dialed connection;
/// `extra` is every other multiaddr the peer advertised. We classify each
/// `extra` against our local fabric snapshot and append it if it's not
/// already present in the list. The output is suitable to pass straight to
/// [`crate::topology::ClusterTopology::add_node`].
fn compose_peer_addrs(
    fabric: &LocalFabric,
    primary: SocketAddr,
    primary_kind: InterfaceKind,
    extra: &[SocketAddr],
) -> Vec<(SocketAddr, InterfaceKind)> {
    let mut all_addrs: Vec<(SocketAddr, InterfaceKind)> = vec![(primary, primary_kind)];
    for sa in extra {
        if all_addrs.iter().any(|(existing, _)| *existing == *sa) {
            continue;
        }
        let k = fabric.classify_peer(&sa.ip());
        all_addrs.push((*sa, k));
    }
    all_addrs
}

impl std::fmt::Debug for AutoDiscoveryBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AutoDiscoveryBackend")
            .field("peer_id", &self.identity.peer_id_string())
            .field("peer_count", &self.peer_count())
            .field("ring_ready", &self.is_ring_ready())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fabric::InterfaceInfo;
    use std::net::Ipv4Addr;

    fn fabric_with(ifaces: Vec<(&str, InterfaceKind, Vec<Ipv4Addr>)>) -> LocalFabric {
        let interfaces = ifaces
            .into_iter()
            .map(|(name, kind, ips)| InterfaceInfo {
                name: name.to_string(),
                addrs: ips.into_iter().map(std::net::IpAddr::V4).collect(),
                kind,
                link_speed: None,
            })
            .collect();
        LocalFabric::from_interfaces(interfaces)
    }

    #[test]
    fn compose_peer_addrs_classifies_extra_multiaddrs() {
        // Local fabric: TB on 169.254.1.10, Ethernet on 192.168.1.5.
        let fabric = fabric_with(vec![
            (
                "bridge0",
                InterfaceKind::Thunderbolt,
                vec![Ipv4Addr::new(169, 254, 1, 10)],
            ),
            (
                "en0",
                InterfaceKind::Ethernet,
                vec![Ipv4Addr::new(192, 168, 1, 5)],
            ),
        ]);

        // Peer dialed in over Ethernet first; their TB address is in `extra`.
        let primary: SocketAddr = "192.168.1.42:52415".parse().unwrap();
        let extra: Vec<SocketAddr> = vec![
            "169.254.1.42:52415".parse().unwrap(), // TB path
            "192.168.1.42:52415".parse().unwrap(), // duplicate of primary — dedup
        ];

        let out = compose_peer_addrs(&fabric, primary, InterfaceKind::Ethernet, &extra);

        // Primary first, then the TB addr; dedup drops the duplicate.
        assert_eq!(out.len(), 2, "got {:?}", out);
        assert_eq!(out[0], (primary, InterfaceKind::Ethernet));
        assert_eq!(out[1].1, InterfaceKind::Thunderbolt);
    }

    #[test]
    fn compose_peer_addrs_empty_extra() {
        let fabric = fabric_with(vec![]);
        let primary: SocketAddr = "10.0.0.1:5000".parse().unwrap();
        let out = compose_peer_addrs(&fabric, primary, InterfaceKind::Unknown, &[]);
        assert_eq!(out, vec![(primary, InterfaceKind::Unknown)]);
    }

    #[test]
    fn topology_set_local_addrs_seeds_local_node_for_advertise() {
        // This test exercises the topology integration path that
        // AutoDiscoveryBackend::with_config uses at startup: probe fabric →
        // build advertised addrs → set on local node. We verify that the
        // local node's primary fabric is the highest-ranked interface.
        let local_id = PeerId::random();
        let mut topo = crate::topology::ClusterTopology::new(
            local_id,
            crate::topology::NodeProfile::default(),
        );

        let fabric = fabric_with(vec![
            (
                "bridge0",
                InterfaceKind::Thunderbolt,
                vec![Ipv4Addr::new(169, 254, 1, 1)],
            ),
            (
                "en0",
                InterfaceKind::Ethernet,
                vec![Ipv4Addr::new(192, 168, 1, 50)],
            ),
        ]);

        let local_addrs: Vec<_> = fabric
            .advertised_addrs()
            .into_iter()
            .map(|(ip, kind)| (SocketAddr::new(ip, 52416), kind))
            .collect();
        topo.set_local_addrs(local_addrs);

        let local = topo.get_node(&local_id).expect("local node present");
        assert_eq!(local.addrs.len(), 2);
        assert_eq!(local.best_addr().unwrap().1, InterfaceKind::Thunderbolt);
    }
}
