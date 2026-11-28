//! Discovery namespacing: keeps clusters and versions from seeing each other.
//!
//! The namespace names the libp2p protocol and gossip topics, so nodes of
//! different clusters or different pmetal versions ignore one another.
//!
//! **It is not a security boundary.** The namespace is derived from the version
//! string and an optional cluster name, both of which anyone on the network
//! can learn or guess; membership is proved by the [`ClusterSecret`](crate::secret::ClusterSecret),
//! which keys the transport handshake and the attestation discovery requires.
//!
//! # Usage
//!
//! ```ignore
//! let namespace = NetworkNamespace::new("pmetal/0.1.0", Some("my-cluster"));
//! let psk = namespace.psk();
//! ```
//!
//! # Environment Variable
//!
//! The namespace can be overridden via `PMETAL_NAMESPACE` environment variable.

use sha3::{Digest, Sha3_256};
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::net::IpAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tracing::info;

/// Current distributed wire protocol version. Bumped whenever incompatible
/// collective / activation / control-plane schemas change.
pub const CURRENT_WIRE_VERSION: u16 = 1;

/// Duration after which an incompatible peer is forgotten if no new Hello arrives.
pub const INCOMPATIBLE_PEER_TTL: Duration = Duration::from_secs(30);

/// Upper bound on tracked incompatible peer addresses to bound memory under
/// spoofed discovery floods.
pub const MAX_TRACKED_INCOMPATIBLE_ADDRS: usize = 64;

/// Default version string.
const DEFAULT_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Environment variable for namespace override.
const NAMESPACE_ENV_VAR: &str = "PMETAL_NAMESPACE";

/// Network namespace for cluster isolation.
#[derive(Debug, Clone)]
pub struct NetworkNamespace {
    /// Version string (e.g., "pmetal/0.1.0").
    version: String,
    /// Optional cluster name for additional isolation.
    cluster: Option<String>,
    /// Pre-computed PSK.
    psk: [u8; 32],
    /// Human-readable namespace string.
    namespace_str: String,
}

impl NetworkNamespace {
    /// Create a new network namespace.
    ///
    /// # Arguments
    ///
    /// * `version` - Version string (e.g., "pmetal/0.1.0")
    /// * `cluster` - Optional cluster name for additional isolation
    pub fn new(version: &str, cluster: Option<&str>) -> Self {
        // Check for environment override
        let namespace_override = env::var(NAMESPACE_ENV_VAR).ok();

        let namespace_str = match &namespace_override {
            Some(override_ns) => override_ns.clone(),
            None => match cluster {
                Some(c) => format!("{}/{}", version, c),
                None => version.to_string(),
            },
        };

        let psk = Self::compute_psk(&namespace_str);

        if namespace_override.is_some() {
            info!(
                "Using namespace override from {}: {}",
                NAMESPACE_ENV_VAR, namespace_str
            );
        } else {
            info!("Network namespace: {}", namespace_str);
        }

        Self {
            version: version.to_string(),
            cluster: cluster.map(|s| s.to_string()),
            psk,
            namespace_str,
        }
    }

    /// Create a namespace with the default version.
    pub fn default_version(cluster: Option<&str>) -> Self {
        Self::new(&format!("pmetal/{}", DEFAULT_VERSION), cluster)
    }

    /// Compute the PSK from the namespace string.
    fn compute_psk(namespace: &str) -> [u8; 32] {
        let mut hasher = Sha3_256::new();
        hasher.update(namespace.as_bytes());
        let result = hasher.finalize();

        let mut psk = [0u8; 32];
        psk.copy_from_slice(&result);
        psk
    }

    /// A hash of the namespace string. Anyone who knows the version and cluster
    /// name can compute it, so it identifies a namespace and proves nothing;
    /// authentication is the [`ClusterSecret`](crate::secret::ClusterSecret)'s job.
    pub fn psk(&self) -> &[u8; 32] {
        &self.psk
    }

    /// Get the namespace string.
    pub fn namespace_str(&self) -> &str {
        &self.namespace_str
    }

    /// Get the version.
    pub fn version(&self) -> &str {
        &self.version
    }

    /// Get the cluster name.
    pub fn cluster(&self) -> Option<&str> {
        self.cluster.as_deref()
    }

    /// Check if another namespace is compatible.
    pub fn is_compatible(&self, other: &NetworkNamespace) -> bool {
        self.psk == other.psk
    }

    /// Verify a received PSK matches ours.
    pub fn verify_psk(&self, received: &[u8; 32]) -> bool {
        // Constant-time comparison
        let mut result = 0u8;
        for (a, b) in self.psk.iter().zip(received.iter()) {
            result |= a ^ b;
        }
        result == 0
    }

    /// Create a gossipsub topic for this namespace.
    pub fn gossipsub_topic(&self, suffix: &str) -> String {
        format!("{}/{}", self.namespace_str, suffix)
    }

    /// Create the protocol ID for libp2p.
    pub fn protocol_id(&self) -> String {
        format!("/{}", self.namespace_str.replace('/', "-"))
    }
}

impl Default for NetworkNamespace {
    fn default() -> Self {
        Self::default_version(None)
    }
}

/// Validate that a peer belongs to our namespace.
///
/// This should be called during the identify protocol exchange.
pub fn validate_peer_namespace(local: &NetworkNamespace, remote_protocol: &str) -> bool {
    let expected = local.protocol_id();
    remote_protocol == expected
        || remote_protocol
            .strip_prefix(&expected)
            .is_some_and(|suffix| suffix.starts_with('/'))
}

// ────────────────────────────────────────────────────────────────────────────
// Wire-schema & build-ABI compatibility gating (discovery layer)
// ────────────────────────────────────────────────────────────────────────────

/// Why a peer heard in our cluster namespace cannot join collectives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PeerCompatibility {
    /// Same cluster, same wire version, same build/MLX ABI fingerprint.
    Compatible,
    /// Same cluster, different wire schema version.
    IncompatibleWire { remote_version: u16 },
    /// Same cluster and wire version, different pmetal/MLX build ABI.
    IncompatibleBuild,
    /// Different cluster namespace entirely (or non-pmetal traffic).
    OtherCluster,
}

/// Compact 12-byte discovery compatibility tag carried in peer announcements.
///
/// Layout:
/// - `bytes[0..4]`: first 4 bytes of `SHA3-256(cluster_name)`
/// - `bytes[4..6]`: `wire_version` (little-endian `u16`)
/// - `bytes[6..12]`: first 6 bytes of `SHA3-256(build_fingerprint)`
///
/// Prevents nodes running mismatched wire schemas or incompatible MLX/sharding
/// builds from joining collectives and hanging mid-step, while distinguishing
/// "another cluster" from "same cluster on another version" for diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WireCompatibilityTag {
    bytes: [u8; 12],
    wire_version: u16,
    build_fingerprint: String,
}

fn sha3_prefix<const N: usize>(input: &str) -> [u8; N] {
    let digest = Sha3_256::digest(input.as_bytes());
    let mut out = [0u8; N];
    out.copy_from_slice(&digest[..N]);
    out
}

impl WireCompatibilityTag {
    /// Build a compatibility tag for `(cluster_name, wire_version, build_fingerprint)`.
    pub fn new(cluster_name: &str, wire_version: u16, build_fingerprint: &str) -> Self {
        let mut bytes = [0u8; 12];
        bytes[..4].copy_from_slice(&sha3_prefix::<4>(cluster_name));
        bytes[4..6].copy_from_slice(&wire_version.to_le_bytes());
        bytes[6..12].copy_from_slice(&sha3_prefix::<6>(build_fingerprint));
        Self {
            bytes,
            wire_version,
            build_fingerprint: build_fingerprint.to_owned(),
        }
    }

    /// Raw 12-byte wire representation.
    pub const fn as_bytes(&self) -> &[u8; 12] {
        &self.bytes
    }

    /// Wire schema version encoded in this tag.
    pub const fn wire_version(&self) -> u16 {
        self.wire_version
    }

    /// Human-readable build/ABI fingerprint.
    pub fn build_fingerprint(&self) -> &str {
        &self.build_fingerprint
    }

    /// Classify a remote peer's 12-byte discovery tag against ours.
    pub fn classify(&self, remote: &[u8; 12]) -> PeerCompatibility {
        if remote[..4] != self.bytes[..4] {
            return PeerCompatibility::OtherCluster;
        }
        let remote_wire = u16::from_le_bytes([remote[4], remote[5]]);
        if remote_wire != self.wire_version {
            return PeerCompatibility::IncompatibleWire {
                remote_version: remote_wire,
            };
        }
        if remote[6..12] == self.bytes[6..12] {
            PeerCompatibility::Compatible
        } else {
            PeerCompatibility::IncompatibleBuild
        }
    }
}

/// Diagnostic report of a peer heard in our cluster running an incompatible
/// wire schema or build (surfaced in CLI/API health diagnostics).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IncompatiblePeerReport {
    /// Distinct IP addresses on which this peer was observed.
    pub addresses: Vec<IpAddr>,
    /// Why this peer was gated out.
    pub reason: PeerCompatibility,
}

#[derive(Debug, Clone)]
struct ObservedPeer {
    reason: PeerCompatibility,
    /// Last two nonces/hello hashes heard from this address to merge multi-NIC
    /// announcements belonging to one physical Mac.
    hellos: [[u8; 8]; 2],
    last_seen: Instant,
}

/// Bounded, TTL-evicting registry of peers in our cluster running another
/// version or build. Safe against spoofed-source memory growth.
#[derive(Clone, Default)]
pub struct IncompatiblePeerTracker {
    entries: Arc<Mutex<BTreeMap<IpAddr, ObservedPeer>>>,
}

impl IncompatiblePeerTracker {
    /// Record an incompatible discovery Hello heard from `addr`.
    pub fn record(
        &self,
        addr: IpAddr,
        reason: PeerCompatibility,
        hello_nonce: [u8; 8],
        now: Instant,
    ) {
        if matches!(
            reason,
            PeerCompatibility::Compatible | PeerCompatibility::OtherCluster
        ) {
            return;
        }
        let mut map = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        prune_expired(&mut map, now);
        let prev = map.get(&addr).map_or(hello_nonce, |e| e.hellos[0]);
        map.insert(
            addr,
            ObservedPeer {
                reason,
                hellos: [hello_nonce, prev],
                last_seen: now,
            },
        );
        while map.len() > MAX_TRACKED_INCOMPATIBLE_ADDRS {
            if let Some(oldest) = map.iter().min_by_key(|(_, v)| v.last_seen).map(|(k, _)| *k) {
                map.remove(&oldest);
            } else {
                break;
            }
        }
    }

    /// Snapshot currently active incompatible peers, coalescing multiple NICs
    /// that transmitted the same Hello nonce into one report per device.
    pub fn snapshot(&self, now: Instant) -> Vec<IncompatiblePeerReport> {
        let mut map = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        prune_expired(&mut map, now);

        let mut merged: Vec<(BTreeSet<[u8; 8]>, IncompatiblePeerReport)> = Vec::new();
        for (&addr, obs) in map.iter() {
            let set: BTreeSet<[u8; 8]> = obs.hellos.into_iter().collect();
            let (same, mut rest): (Vec<_>, Vec<_>) = merged
                .into_iter()
                .partition(|(seen, rep)| rep.reason == obs.reason && !seen.is_disjoint(&set));
            let mut combined = (
                set,
                IncompatiblePeerReport {
                    addresses: vec![addr],
                    reason: obs.reason,
                },
            );
            for (seen, rep) in same {
                combined.0.extend(seen);
                combined.1.addresses.extend(rep.addresses);
            }
            combined.1.addresses.sort();
            combined.1.addresses.dedup();
            rest.push(combined);
            merged = rest;
        }

        let mut out: Vec<IncompatiblePeerReport> = merged.into_iter().map(|(_, r)| r).collect();
        out.sort_by_key(|r| r.addresses.first().copied());
        out
    }
}

fn prune_expired(map: &mut BTreeMap<IpAddr, ObservedPeer>, now: Instant) {
    map.retain(|_, v| now.saturating_duration_since(v.last_seen) < INCOMPATIBLE_PEER_TTL);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_psk_computation() {
        let ns1 = NetworkNamespace::new("pmetal/0.1.0", None);
        let ns2 = NetworkNamespace::new("pmetal/0.1.0", None);

        assert_eq!(ns1.psk(), ns2.psk());
    }

    #[test]
    fn test_different_versions() {
        let ns1 = NetworkNamespace::new("pmetal/0.1.0", None);
        let ns2 = NetworkNamespace::new("pmetal/0.2.0", None);

        assert_ne!(ns1.psk(), ns2.psk());
        assert!(!ns1.is_compatible(&ns2));
    }

    #[test]
    fn test_cluster_isolation() {
        let ns1 = NetworkNamespace::new("pmetal/0.1.0", Some("cluster-a"));
        let ns2 = NetworkNamespace::new("pmetal/0.1.0", Some("cluster-b"));

        assert_ne!(ns1.psk(), ns2.psk());
        assert!(!ns1.is_compatible(&ns2));
    }

    #[test]
    fn test_psk_verification() {
        let ns = NetworkNamespace::new("test", None);
        let valid_psk = *ns.psk();
        let mut invalid_psk = valid_psk;
        invalid_psk[0] ^= 0xFF;

        assert!(ns.verify_psk(&valid_psk));
        assert!(!ns.verify_psk(&invalid_psk));
    }

    #[test]
    fn test_gossipsub_topic() {
        let ns = NetworkNamespace::new("pmetal/0.1.0", Some("test"));
        let topic = ns.gossipsub_topic("gradients");

        assert_eq!(topic, "pmetal/0.1.0/test/gradients");
    }

    #[test]
    fn test_protocol_id() {
        let ns = NetworkNamespace::new("pmetal/0.1.0", None);
        let protocol = ns.protocol_id();

        assert!(protocol.starts_with("/pmetal-"));
    }

    #[test]
    fn validate_peer_namespace_requires_protocol_boundary() {
        let ns = NetworkNamespace::new("pmetal/0.1.0", Some("cluster-a"));
        let expected = ns.protocol_id();

        assert!(validate_peer_namespace(&ns, &expected));
        assert!(validate_peer_namespace(
            &ns,
            &format!("{expected}/identify")
        ));
        assert!(!validate_peer_namespace(&ns, &format!("{expected}-evil")));
    }

    #[test]
    fn wire_compatibility_distinguishes_cluster_wire_and_build() {
        let ours =
            WireCompatibilityTag::new("studio", CURRENT_WIRE_VERSION, "pmetal-0.7.1-mlx-0.32.5");
        let same =
            WireCompatibilityTag::new("studio", CURRENT_WIRE_VERSION, "pmetal-0.7.1-mlx-0.32.5");
        let diff_build =
            WireCompatibilityTag::new("studio", CURRENT_WIRE_VERSION, "pmetal-0.7.1-mlx-0.32.4");
        let diff_wire = WireCompatibilityTag::new(
            "studio",
            CURRENT_WIRE_VERSION + 1,
            "pmetal-0.7.1-mlx-0.32.5",
        );
        let diff_cluster =
            WireCompatibilityTag::new("lab", CURRENT_WIRE_VERSION, "pmetal-0.7.1-mlx-0.32.5");

        assert_eq!(
            ours.classify(same.as_bytes()),
            PeerCompatibility::Compatible
        );
        assert_eq!(
            ours.classify(diff_build.as_bytes()),
            PeerCompatibility::IncompatibleBuild
        );
        assert_eq!(
            ours.classify(diff_wire.as_bytes()),
            PeerCompatibility::IncompatibleWire {
                remote_version: CURRENT_WIRE_VERSION + 1
            }
        );
        assert_eq!(
            ours.classify(diff_cluster.as_bytes()),
            PeerCompatibility::OtherCluster
        );
    }

    #[test]
    fn incompatible_peer_tracker_coalesces_multi_nic_and_expires() {
        let tracker = IncompatiblePeerTracker::default();
        let t0 = Instant::now();
        let nonce = [7u8; 8];
        let ip1: IpAddr = "192.168.1.10".parse().unwrap();
        let ip2: IpAddr = "169.254.1.10".parse().unwrap();

        tracker.record(ip1, PeerCompatibility::IncompatibleBuild, nonce, t0);
        tracker.record(ip2, PeerCompatibility::IncompatibleBuild, nonce, t0);

        let reports = tracker.snapshot(t0 + Duration::from_secs(1));
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].addresses, vec![ip2, ip1]);
        assert_eq!(reports[0].reason, PeerCompatibility::IncompatibleBuild);

        // Expires cleanly after INCOMPATIBLE_PEER_TTL.
        assert!(
            tracker
                .snapshot(t0 + INCOMPATIBLE_PEER_TTL + Duration::from_secs(1))
                .is_empty()
        );
    }
}
