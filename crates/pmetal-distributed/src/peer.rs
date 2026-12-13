//! PMetal's own peer identity and network address types.
//!
//! These wrap the discovery transport's internal representations so upgrades
//! to the underlying P2P stack never leak into `pmetal-distributed`'s public API.

use crate::error::{DistributedError, DistributedResult};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::str::FromStr;

/// Cryptographic identifier for a cluster node.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PeerId(libp2p::PeerId);

impl PeerId {
    /// Generate a random peer ID (primarily for testing).
    #[must_use]
    pub fn random() -> Self {
        Self(libp2p::PeerId::random())
    }

    /// Decode a peer ID from its raw multihash byte representation.
    pub fn from_bytes(bytes: &[u8]) -> DistributedResult<Self> {
        libp2p::PeerId::from_bytes(bytes)
            .map(Self)
            .map_err(|e| DistributedError::InvalidAddress(format!("invalid peer id bytes: {e}")))
    }

    /// Encode this peer ID as its raw multihash byte representation.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.0.to_bytes()
    }

    /// Format this peer ID as a base58 string.
    #[must_use]
    pub fn to_base58(&self) -> String {
        self.0.to_base58()
    }

    pub(crate) fn from_libp2p(id: libp2p::PeerId) -> Self {
        Self(id)
    }

    pub(crate) fn as_libp2p(self) -> libp2p::PeerId {
        self.0
    }
}

impl fmt::Debug for PeerId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("PeerId").field(&self.to_base58()).finish()
    }
}

impl fmt::Display for PeerId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl FromStr for PeerId {
    type Err = DistributedError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        s.parse::<libp2p::PeerId>()
            .map(Self)
            .map_err(|e| DistributedError::InvalidAddress(format!("invalid peer id '{s}': {e}")))
    }
}

impl Serialize for PeerId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_base58())
    }
}

impl<'de> Deserialize<'de> for PeerId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}

/// Multi-layer network address advertised by a cluster peer.
#[derive(Clone)]
pub struct Multiaddr {
    inner: libp2p::Multiaddr,
    repr: String,
}

impl Multiaddr {
    /// Whether this address has zero protocol components.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Canonical string representation of this address (for example `"/ip4/127.0.0.1/tcp/5000"`).
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.repr
    }

    pub(crate) fn from_libp2p(inner: libp2p::Multiaddr) -> Self {
        let repr = inner.to_string();
        Self { inner, repr }
    }

    pub(crate) fn as_libp2p(&self) -> &libp2p::Multiaddr {
        &self.inner
    }
}

impl PartialEq for Multiaddr {
    fn eq(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
}

impl Eq for Multiaddr {}

impl Hash for Multiaddr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.inner.hash(state);
    }
}

impl fmt::Debug for Multiaddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Multiaddr").field(&self.repr).finish()
    }
}

impl fmt::Display for Multiaddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.repr)
    }
}

impl FromStr for Multiaddr {
    type Err = DistributedError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let inner = s.parse::<libp2p::Multiaddr>().map_err(|e| {
            DistributedError::InvalidAddress(format!("invalid multiaddr '{s}': {e}"))
        })?;
        Ok(Self::from_libp2p(inner))
    }
}

impl Serialize for Multiaddr {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.repr)
    }
}

impl<'de> Deserialize<'de> for Multiaddr {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peer_id_round_trips_bytes_base58_and_serde() {
        let id = PeerId::random();
        let bytes = id.to_bytes();
        assert_eq!(PeerId::from_bytes(&bytes).unwrap(), id);

        let b58 = id.to_base58();
        assert_eq!(b58, id.to_string());
        assert_eq!(b58.parse::<PeerId>().unwrap(), id);

        let json = serde_json::to_string(&id).unwrap();
        let decoded: PeerId = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, id);

        assert!("not-a-valid-peer-id".parse::<PeerId>().is_err());
        assert!(PeerId::from_bytes(&[0xff]).is_err());
    }

    #[test]
    fn multiaddr_round_trips_str_and_serde() {
        let raw = "/ip4/192.168.1.100/tcp/5000";
        let addr: Multiaddr = raw.parse().unwrap();
        assert!(!addr.is_empty());
        assert_eq!(addr.as_str(), raw);
        assert_eq!(addr.to_string(), raw);

        let json = serde_json::to_string(&addr).unwrap();
        let decoded: Multiaddr = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, addr);

        let empty = Multiaddr::from_libp2p(libp2p::Multiaddr::empty());
        assert!(empty.is_empty());

        assert!("not-a-multiaddr".parse::<Multiaddr>().is_err());
    }
}
