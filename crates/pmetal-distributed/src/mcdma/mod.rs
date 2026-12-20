//! Thunderbolt 5 N-link MCDMA bonding backend (`libmcdma.dylib`, 1–8 `rdma_en*` links).
//!
//! Apple Silicon Macs equipped with multiple Thunderbolt 5 ports can bond up to
//! 8 `rdma_en*` RDMA fabrics simultaneously (up to ~640 Gbps aggregate
//! bandwidth). Unlike unauthenticated cleartext RDMA wrappers, PMetal's MCDMA
//! layer enforces:
//!
//! 1. **Graceful host detection ([`McdmaAvailability`])**: dynamically probes
//!    `libmcdma.dylib` via `dlopen`/`dlsym` and local `rdma_en*` devices without
//!    panicking or hard-linking on hosts where MCDMA is unavailable.
//! 2. **Explicit MTU & GID validation**: validates every bonded `rdma_en*`
//!    device's interface name, non-zero IPv6/RoCE GID, and pairwise MTU match
//!    (`1024..=9000` bytes) before bringing links up.
//! 3. **Fabric QoS verification (`MCDMA_FABRIC_QOS`)**: parses and validates
//!    the RDMA service level / traffic class policy from the environment.
//! 4. **Authenticated Noise `NNpsk0` + keyed MAC session bootstrap**: peers
//!    complete a `Noise_NNpsk0_25519_AESGCM_SHA256` handshake keyed by a
//!    domain-separated [`crate::secret::ClusterSecret`] PSK, exchange & validate their link
//!    descriptors inside the encrypted handshake, and protect every striped
//!    chunk with AEAD + constant-time MAC verification.
//! 5. **Resilient 1–8 link striping & failover ([`StripedChunkScheduler`])**:
//!    distributes large tensor transfers across all healthy links and
//!    transparently fails stripes over to surviving links if a cable drops.

mod crypto;
mod fabric;
mod scheduler;

pub use crypto::{
    DecodedStripe, McdmaBootstrapHello, McdmaBootstrapInitiator, McdmaSession,
    accept_mcdma_bootstrap,
};
pub use fabric::{
    McdmaAvailability, McdmaDeviceSpec, McdmaDynamicLibrary, McdmaFabricQos,
    parse_and_validate_gid, validate_bonded_devices, validate_bonded_link_pair,
};
pub use scheduler::{
    FakeMcdmaFabric, FakeMcdmaPort, McdmaEndpoint, McdmaLinkSlot, McdmaLinkTransport,
    McdmaTransferReport, StripeAssignment, StripePlan, StripedChunkScheduler,
};

/// Minimum bonded TB5 RDMA links supported by MCDMA.
pub const MCDMA_MIN_LINKS: usize = 1;

/// Maximum bonded TB5 RDMA links supported by MCDMA.
pub const MCDMA_MAX_LINKS: usize = 8;

/// Minimum supported RDMA link MTU in bytes.
pub const MCDMA_MIN_MTU: u32 = 1024;

/// Default Thunderbolt 5 RDMA MTU in bytes.
pub const MCDMA_DEFAULT_MTU: u32 = 4096;

/// Maximum supported RDMA / jumbo link MTU in bytes.
pub const MCDMA_MAX_MTU: u32 = 9000;

/// Default stripe size (in bytes) per bonded link scheduling slice.
/// Bounded below Noise's 65,535-byte AEAD message limit (`65_535 - 16 = 65_519`).
pub const MCDMA_DEFAULT_STRIPE_BYTES: usize = 32 * 1024;

/// Maximum plaintext bytes in a single AEAD-sealed MCDMA stripe.
pub const MCDMA_MAX_STRIPE_BYTES: usize = 65_519;

/// Environment variable selecting the MCDMA fabric QoS policy / service level.
pub const MCDMA_FABRIC_QOS_ENV: &str = "MCDMA_FABRIC_QOS";

/// Optional environment variable overriding the `libmcdma.dylib` path.
pub const MCDMA_LIB_PATH_ENV: &str = "PMETAL_MCDMA_LIB_PATH";

#[cfg(test)]
mod tests;
