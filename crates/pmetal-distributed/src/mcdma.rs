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
//!    domain-separated [`ClusterSecret`] PSK, exchange & validate their link
//!    descriptors inside the encrypted handshake, and protect every striped
//!    chunk with AEAD + constant-time MAC verification.
//! 5. **Resilient 1–8 link striping & failover ([`StripedChunkScheduler`])**:
//!    distributes large tensor transfers across all healthy links and
//!    transparently fails stripes over to surviving links if a cable drops.

use crate::error::{DistributedError, DistributedResult};
use crate::link_recovery::LinkEpoch;
use crate::rdma::{LocalRdmaCapabilities, is_rdma_interface_name};
use crate::secret::ClusterSecret;
use pmetal_core::sync::locked;
use serde::{Deserialize, Serialize};
use sha3::{Digest, Sha3_256};
use snow::{Builder, HandshakeState, StatelessTransportState};
use std::collections::{BTreeSet, VecDeque};
use std::ffi::{CString, c_char, c_int, c_void};
use std::net::Ipv6Addr;
use std::path::PathBuf;
use std::ptr::NonNull;
use std::str::FromStr;
use std::sync::{Arc, Mutex};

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

const MCDMA_NOISE_PATTERN: &str = "Noise_NNpsk0_25519_AESGCM_SHA256";
const MCDMA_NOISE_PROLOGUE: &[u8] = b"pmetal-distributed/mcdma/v1";
const MCDMA_PSK_DOMAIN: &[u8] = b"pmetal-distributed/mcdma-psk/v1";
const MCDMA_SESSION_KEY_DOMAIN: &[u8] = b"pmetal-distributed/mcdma-session-auth/v1";
const MCDMA_STRIPE_MAGIC: [u8; 4] = *b"PMMC";
const NOISE_TAG_LEN: usize = 16;
const NOISE_MAX_MSG: usize = 65_535;
const STRIPE_HEADER_LEN: usize = 4 + 8 + 8 + 4 + 4 + 4 + 4 + 16 + 32; // 84 bytes

const DEFAULT_LIBMCDMA_SEARCH_PATHS: &[&str] = &[
    "/usr/local/lib/libmcdma.dylib",
    "/opt/homebrew/lib/libmcdma.dylib",
    "libmcdma.dylib",
];

// POSIX dlopen/dlsym/dlclose FFI — avoids pulling `libc` into `pmetal-distributed`.
const RTLD_NOW: c_int = 0x2;
#[cfg(target_os = "macos")]
const RTLD_LOCAL: c_int = 0x4;
#[cfg(not(target_os = "macos"))]
const RTLD_LOCAL: c_int = 0x0;

#[allow(unsafe_code)]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

/// Fabric QoS / RDMA Service Level policy parsed from [`MCDMA_FABRIC_QOS_ENV`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McdmaFabricQos {
    /// Best-effort default service level (`SL = 0`).
    #[default]
    BestEffort,
    /// Low-latency RDMA collectives / decode traffic (`SL = 1`).
    LowLatency,
    /// High-throughput bulk KV / gradient striping (`SL = 2`).
    HighThroughput,
    /// Explicit RDMA service level (`0..=7`).
    ServiceLevel(u8),
}

impl McdmaFabricQos {
    /// Numeric RDMA Service Level (`0..=7`) programmed into QP attributes.
    pub const fn service_level(self) -> u8 {
        match self {
            Self::BestEffort => 0,
            Self::LowLatency => 1,
            Self::HighThroughput => 2,
            Self::ServiceLevel(sl) => sl,
        }
    }

    /// Parse a raw `MCDMA_FABRIC_QOS` value (case-insensitive).
    pub fn parse(raw: &str) -> DistributedResult<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(Self::BestEffort);
        }
        match trimmed.to_ascii_lowercase().as_str() {
            "default" | "best_effort" | "best-effort" | "normal" => Ok(Self::BestEffort),
            "low_latency" | "low-latency" | "rdma" | "interactive" | "rt" => Ok(Self::LowLatency),
            "high_throughput" | "high-throughput" | "bulk" | "bandwidth" => {
                Ok(Self::HighThroughput)
            }
            other => {
                let sl = other.parse::<u8>().map_err(|_| {
                    DistributedError::Config(format!(
                        "invalid {MCDMA_FABRIC_QOS_ENV} value '{trimmed}'; expected \
                         best_effort, low_latency, high_throughput, or service level 0..=7"
                    ))
                })?;
                if sl > 7 {
                    return Err(DistributedError::Config(format!(
                        "invalid {MCDMA_FABRIC_QOS_ENV} service level {sl}; must be in 0..=7"
                    )));
                }
                Ok(Self::ServiceLevel(sl))
            }
        }
    }

    /// Resolve QoS policy from `MCDMA_FABRIC_QOS` (defaults to [`Self::BestEffort`]
    /// when unset).
    pub fn from_env() -> DistributedResult<Self> {
        match std::env::var(MCDMA_FABRIC_QOS_ENV) {
            Ok(val) => Self::parse(&val),
            Err(std::env::VarError::NotPresent) => Ok(Self::BestEffort),
            Err(std::env::VarError::NotUnicode(_)) => Err(DistributedError::Config(format!(
                "{MCDMA_FABRIC_QOS_ENV} contains non-UTF-8 bytes"
            ))),
        }
    }
}

/// Configuration & hardware descriptor of one bonded `rdma_en*` link.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McdmaDeviceSpec {
    /// Local RDMA device interface name (e.g. `"rdma_en2"`).
    pub device_name: String,
    /// RoCE/IBv6 Global Identifier (e.g. `"fe80::1"` or full 128-bit IPv6 GID).
    pub gid: String,
    /// GID table index on the RDMA device.
    pub gid_index: u8,
    /// Active path MTU in bytes (`1024..=9000`).
    pub mtu: u32,
    /// Nominal link speed in Gbps (e.g. `80.0` for TB5 symmetric).
    pub link_speed_gbps: f64,
}

impl McdmaDeviceSpec {
    /// Construct a nominal Thunderbolt 5 `rdma_en*` link spec (`4096`-byte MTU, `80 Gbps`).
    pub fn thunderbolt5(device_name: impl Into<String>, gid: impl Into<String>) -> Self {
        Self {
            device_name: device_name.into(),
            gid: gid.into(),
            gid_index: 0,
            mtu: MCDMA_DEFAULT_MTU,
            link_speed_gbps: 80.0,
        }
    }

    /// Validate interface naming, non-zero IPv6 GID syntax, MTU bounds, and link speed.
    pub fn validate(&self) -> DistributedResult<()> {
        if !is_rdma_interface_name(&self.device_name) {
            return Err(DistributedError::Config(format!(
                "MCDMA device '{}' is not a valid rdma_en* / rdma* interface",
                self.device_name
            )));
        }
        let _ = parse_and_validate_gid(&self.gid)?;
        if !(MCDMA_MIN_MTU..=MCDMA_MAX_MTU).contains(&self.mtu) {
            return Err(DistributedError::Config(format!(
                "MCDMA device '{}' MTU {} out of supported range {}..={}",
                self.device_name, self.mtu, MCDMA_MIN_MTU, MCDMA_MAX_MTU
            )));
        }
        if !self.link_speed_gbps.is_finite() || self.link_speed_gbps <= 0.0 {
            return Err(DistributedError::Config(format!(
                "MCDMA device '{}' has invalid link_speed_gbps {}",
                self.device_name, self.link_speed_gbps
            )));
        }
        Ok(())
    }
}

/// Validate a RoCE/RDMA GID string as a valid, non-unspecified IPv6 address.
pub fn parse_and_validate_gid(gid: &str) -> DistributedResult<Ipv6Addr> {
    let trimmed = gid.trim();
    let addr = Ipv6Addr::from_str(trimmed).map_err(|_| {
        DistributedError::Config(format!(
            "invalid MCDMA GID '{trimmed}': expected IPv6 / RoCE GID (e.g. fe80::1)"
        ))
    })?;
    if addr.is_unspecified() {
        return Err(DistributedError::Config(
            "MCDMA GID cannot be the all-zero unspecified address (::)".into(),
        ));
    }
    Ok(addr)
}

/// Validate a slice of `1..=8` local bonded devices (unique names, unique GIDs, valid MTUs).
pub fn validate_bonded_devices(devices: &[McdmaDeviceSpec]) -> DistributedResult<()> {
    if !(MCDMA_MIN_LINKS..=MCDMA_MAX_LINKS).contains(&devices.len()) {
        return Err(DistributedError::Config(format!(
            "MCDMA requires {}..={} bonded links, got {}",
            MCDMA_MIN_LINKS,
            MCDMA_MAX_LINKS,
            devices.len()
        )));
    }
    let mut seen_names = BTreeSet::new();
    let mut seen_gids = BTreeSet::new();
    for dev in devices {
        dev.validate()?;
        if !seen_names.insert(dev.device_name.as_str()) {
            return Err(DistributedError::Config(format!(
                "duplicate MCDMA device '{}' in bond set",
                dev.device_name
            )));
        }
        let gid = parse_and_validate_gid(&dev.gid)?;
        if !seen_gids.insert(gid) {
            return Err(DistributedError::Config(format!(
                "duplicate MCDMA GID '{}' across bonded devices",
                dev.gid
            )));
        }
    }
    Ok(())
}

/// Validate that a local and remote bonded link set agree on link count,
/// pairwise MTU, and distinct non-zero GIDs.
pub fn validate_bonded_link_pair(
    local: &[McdmaDeviceSpec],
    remote: &[McdmaDeviceSpec],
) -> DistributedResult<()> {
    validate_bonded_devices(local)?;
    validate_bonded_devices(remote)?;
    if local.len() != remote.len() {
        return Err(DistributedError::ClusterMismatch(format!(
            "MCDMA link count mismatch: local has {} links, remote has {}",
            local.len(),
            remote.len()
        )));
    }
    for (idx, (l, r)) in local.iter().zip(remote.iter()).enumerate() {
        if l.mtu != r.mtu {
            return Err(DistributedError::ClusterMismatch(format!(
                "MCDMA link {idx} MTU mismatch: local '{}' has {}, remote '{}' has {}",
                l.device_name, l.mtu, r.device_name, r.mtu
            )));
        }
        let lg = parse_and_validate_gid(&l.gid)?;
        let rg = parse_and_validate_gid(&r.gid)?;
        if lg == rg {
            return Err(DistributedError::Config(format!(
                "MCDMA link {idx} local and remote share identical GID {lg} (loopback miswiring)"
            )));
        }
    }
    Ok(())
}

/// Runtime availability status of the `libmcdma.dylib` TB5 bonding backend.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum McdmaAvailability {
    /// `libmcdma.dylib` loaded with required symbols and `1..=8` RDMA devices exist.
    Available {
        library_path: PathBuf,
        devices: Vec<String>,
        qos: McdmaFabricQos,
    },
    /// `libmcdma.dylib` was not found in any search path on this host.
    LibraryMissing { searched_paths: Vec<PathBuf> },
    /// `libmcdma.dylib` was opened but lacked required ABI symbols.
    IncompatibleLibrary {
        library_path: PathBuf,
        missing_symbol: String,
    },
    /// Library loaded, but no `rdma_en*` devices are active on this host.
    NoRdmaDevices { library_path: PathBuf },
    /// Host platform does not support macOS Thunderbolt 5 MCDMA.
    UnsupportedPlatform,
    /// Invalid `MCDMA_FABRIC_QOS` configuration in environment.
    InvalidQosConfig { reason: String },
}

impl McdmaAvailability {
    /// True when the local host can open a live `libmcdma.dylib` bonding session.
    pub fn is_available(&self) -> bool {
        matches!(self, Self::Available { .. })
    }

    /// Gracefully probe local `libmcdma.dylib` availability, `MCDMA_FABRIC_QOS`,
    /// and local `rdma_en*` devices without panicking or failing hard.
    pub fn probe() -> Self {
        let qos = match McdmaFabricQos::from_env() {
            Ok(q) => q,
            Err(e) => {
                return Self::InvalidQosConfig {
                    reason: e.to_string(),
                };
            }
        };
        let rdma_caps = LocalRdmaCapabilities::probe();
        Self::probe_with_inputs(
            default_library_search_paths(),
            &rdma_caps.rdma_interfaces,
            qos,
        )
    }

    /// Deterministic probe accepting explicit search paths, device names, and QoS
    /// (used for testing and custom library paths).
    pub fn probe_with_inputs(
        search_paths: Vec<PathBuf>,
        rdma_devices: &[String],
        qos: McdmaFabricQos,
    ) -> Self {
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (search_paths, rdma_devices, qos);
            return Self::UnsupportedPlatform;
        }
        #[cfg(target_os = "macos")]
        {
            match McdmaDynamicLibrary::try_open_from(&search_paths) {
                Ok(lib) => {
                    let path = lib.path().to_path_buf();
                    let devices: Vec<String> = rdma_devices
                        .iter()
                        .filter(|d| is_rdma_interface_name(d))
                        .take(MCDMA_MAX_LINKS)
                        .cloned()
                        .collect();
                    if devices.is_empty() {
                        Self::NoRdmaDevices { library_path: path }
                    } else {
                        Self::Available {
                            library_path: path,
                            devices,
                            qos,
                        }
                    }
                }
                Err(McdmaLoadError::NotFound) => Self::LibraryMissing {
                    searched_paths: search_paths,
                },
                Err(McdmaLoadError::MissingSymbol { path, symbol }) => Self::IncompatibleLibrary {
                    library_path: path,
                    missing_symbol: symbol,
                },
            }
        }
    }
}

fn default_library_search_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Ok(override_path) = std::env::var(MCDMA_LIB_PATH_ENV) {
        let trimmed = override_path.trim();
        if !trimmed.is_empty() {
            paths.push(PathBuf::from(trimmed));
        }
    }
    for p in DEFAULT_LIBMCDMA_SEARCH_PATHS {
        paths.push(PathBuf::from(p));
    }
    paths
}

enum McdmaLoadError {
    NotFound,
    MissingSymbol { path: PathBuf, symbol: String },
}

/// Dynamic handle to `libmcdma.dylib` opened via `dlopen`/`dlsym`.
pub struct McdmaDynamicLibrary {
    path: PathBuf,
    handle: NonNull<c_void>,
    /// Resolved `mcdma_abi_version` symbol pointer.
    abi_version_sym: NonNull<c_void>,
}

// SAFETY: `dlopen` handles and resolved read-only function symbols are process-wide
// immutable pointers; `dlclose` runs exclusively once in `Drop` when owned uniquely.
#[allow(unsafe_code)]
unsafe impl Send for McdmaDynamicLibrary {}
// SAFETY: Read-only access to the `dlopen` handle path and function symbols is thread-safe.
#[allow(unsafe_code)]
unsafe impl Sync for McdmaDynamicLibrary {}

impl McdmaDynamicLibrary {
    /// Attempt to dynamically load `libmcdma.dylib` from standard paths.
    pub fn try_open() -> DistributedResult<Self> {
        let paths = default_library_search_paths();
        Self::try_open_from(&paths).map_err(|err| match err {
            McdmaLoadError::NotFound => {
                DistributedError::Config(format!("libmcdma.dylib not found in {:?}", paths))
            }
            McdmaLoadError::MissingSymbol { path, symbol } => DistributedError::Protocol(format!(
                "{} is missing required MCDMA symbol '{symbol}'",
                path.display()
            )),
        })
    }

    fn try_open_from(search_paths: &[PathBuf]) -> Result<Self, McdmaLoadError> {
        const REQUIRED_SYMBOLS: &[&str] = &[
            "mcdma_abi_version",
            "mcdma_link_open",
            "mcdma_link_send",
            "mcdma_link_recv",
            "mcdma_link_close",
        ];

        for path in search_paths {
            let Ok(c_path) = CString::new(path.to_string_lossy().as_bytes()) else {
                continue;
            };
            // SAFETY: `c_path` is a valid NUL-terminated C string; `RTLD_NOW | RTLD_LOCAL`
            // loads the library into a private symbol namespace without executing callers'
            // unsafe pointers. Null return cleanly indicates the library is absent.
            #[allow(unsafe_code)]
            let raw = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            let Some(handle) = NonNull::new(raw) else {
                continue;
            };

            let mut abi_sym: Option<NonNull<c_void>> = None;
            for &sym_name in REQUIRED_SYMBOLS {
                let Ok(c_sym) = CString::new(sym_name) else {
                    continue;
                };
                // SAFETY: `handle` is a live `dlopen` handle and `c_sym` is NUL-terminated.
                #[allow(unsafe_code)]
                let ptr = unsafe { dlsym(handle.as_ptr(), c_sym.as_ptr()) };
                match NonNull::new(ptr) {
                    Some(nn) => {
                        if sym_name == "mcdma_abi_version" {
                            abi_sym = Some(nn);
                        }
                    }
                    None => {
                        // SAFETY: `handle` was just returned by `dlopen` and has not been closed.
                        #[allow(unsafe_code)]
                        unsafe {
                            let _ = dlclose(handle.as_ptr());
                        }
                        return Err(McdmaLoadError::MissingSymbol {
                            path: path.clone(),
                            symbol: sym_name.to_owned(),
                        });
                    }
                }
            }

            if let Some(abi_version_sym) = abi_sym {
                return Ok(Self {
                    path: path.clone(),
                    handle,
                    abi_version_sym,
                });
            }
        }
        Err(McdmaLoadError::NotFound)
    }

    /// Filesystem path from which `libmcdma.dylib` was loaded.
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }

    /// Raw address of the resolved `mcdma_abi_version` symbol (for diagnostics).
    pub fn abi_symbol_addr(&self) -> usize {
        self.abi_version_sym.as_ptr() as usize
    }
}

impl Drop for McdmaDynamicLibrary {
    fn drop(&mut self) {
        // SAFETY: `self.handle` was obtained from a successful `dlopen` and is
        // closed exactly once here when `McdmaDynamicLibrary` is dropped.
        #[allow(unsafe_code)]
        unsafe {
            let _ = dlclose(self.handle.as_ptr());
        }
    }
}

// ─── Authenticated Noise + Keyed MAC Session Bootstrap ──────────────────────

/// Authenticated peer descriptor exchanged inside the Noise `NNpsk0` handshake.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McdmaBootstrapHello {
    /// Local rank in the cluster.
    pub rank: usize,
    /// Cluster world size.
    pub world_size: usize,
    /// Monotonic link epoch.
    pub epoch: LinkEpoch,
    /// Fabric QoS / Service Level.
    pub qos: McdmaFabricQos,
    /// Ordered `1..=8` local `rdma_en*` device descriptors (with GIDs & MTUs).
    pub devices: Vec<McdmaDeviceSpec>,
}

impl McdmaBootstrapHello {
    /// Validate local hello invariants before initiating or responding.
    pub fn validate(&self) -> DistributedResult<()> {
        if self.world_size < 2 || self.rank >= self.world_size {
            return Err(DistributedError::Config(format!(
                "invalid MCDMA hello rank {} for world_size {}",
                self.rank, self.world_size
            )));
        }
        validate_bonded_devices(&self.devices)
    }

    fn encode(&self) -> DistributedResult<Vec<u8>> {
        serde_json::to_vec(self).map_err(|e| {
            DistributedError::Protocol(format!("failed to encode MCDMA bootstrap hello: {e}"))
        })
    }

    fn decode(bytes: &[u8]) -> DistributedResult<Self> {
        serde_json::from_slice(bytes).map_err(|e| {
            DistributedError::Protocol(format!("failed to decode MCDMA bootstrap hello: {e}"))
        })
    }

    fn check_peer(&self, peer: &Self) -> DistributedResult<()> {
        if peer.world_size != self.world_size {
            return Err(DistributedError::ClusterMismatch(format!(
                "MCDMA peer world_size {} != local {}",
                peer.world_size, self.world_size
            )));
        }
        if peer.rank == self.rank {
            return Err(DistributedError::ClusterMismatch(format!(
                "MCDMA peer claims identical rank {}",
                peer.rank
            )));
        }
        if peer.qos != self.qos {
            return Err(DistributedError::ClusterMismatch(format!(
                "MCDMA peer QoS {:?} != local {:?}",
                peer.qos, self.qos
            )));
        }
        validate_bonded_link_pair(&self.devices, &peer.devices)
    }
}

fn derive_mcdma_psk(secret: &ClusterSecret) -> [u8; 32] {
    let mut hasher = Sha3_256::new();
    hasher.update((MCDMA_PSK_DOMAIN.len() as u64).to_le_bytes());
    hasher.update(MCDMA_PSK_DOMAIN);
    hasher.update(secret.ring_psk());
    hasher.finalize().into()
}

fn derive_session_material(psk: &[u8; 32], handshake_hash: &[u8]) -> ([u8; 16], [u8; 32]) {
    let mut h1 = Sha3_256::new();
    h1.update(MCDMA_SESSION_KEY_DOMAIN);
    h1.update(b"/session-id");
    h1.update(psk);
    h1.update(handshake_hash);
    let id_full: [u8; 32] = h1.finalize().into();
    let mut session_id = [0u8; 16];
    session_id.copy_from_slice(&id_full[..16]);

    let mut h2 = Sha3_256::new();
    h2.update(MCDMA_SESSION_KEY_DOMAIN);
    h2.update(b"/mac-key");
    h2.update(psk);
    h2.update(handshake_hash);
    let mac_key: [u8; 32] = h2.finalize().into();
    (session_id, mac_key)
}

fn mcdma_noise_builder(psk: &[u8; 32]) -> DistributedResult<Builder<'_>> {
    let params = MCDMA_NOISE_PATTERN
        .parse()
        .map_err(|e| DistributedError::Protocol(format!("bad MCDMA Noise pattern: {e}")))?;
    Builder::new(params)
        .psk(0, psk)
        .and_then(|b| b.prologue(MCDMA_NOISE_PROLOGUE))
        .map_err(|e| DistributedError::Protocol(format!("MCDMA Noise setup failed: {e}")))
}

fn constant_time_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    a.iter()
        .zip(b.iter())
        .fold(0u8, |acc, (x, y)| acc | (x ^ y))
        == 0
}

fn compute_stripe_mac(mac_key: &[u8; 32], header_prefix: &[u8], ciphertext: &[u8]) -> [u8; 32] {
    let mut hasher = Sha3_256::new();
    hasher.update(b"pmetal-mcdma-stripe-mac/v1");
    hasher.update(mac_key);
    hasher.update((header_prefix.len() as u64).to_le_bytes());
    hasher.update(header_prefix);
    hasher.update((ciphertext.len() as u64).to_le_bytes());
    hasher.update(ciphertext);
    hasher.finalize().into()
}

/// Established Noise `NNpsk0` AEAD + keyed-MAC MCDMA session.
pub struct McdmaSession {
    transport: StatelessTransportState,
    session_id: [u8; 16],
    mac_key: [u8; 32],
    local_hello: McdmaBootstrapHello,
    peer_hello: McdmaBootstrapHello,
}

impl std::fmt::Debug for McdmaSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McdmaSession")
            .field("local_rank", &self.local_hello.rank)
            .field("peer_rank", &self.peer_hello.rank)
            .field("links", &self.local_hello.devices.len())
            .field("qos", &self.local_hello.qos)
            .finish_non_exhaustive()
    }
}

/// Decoded, authenticated metadata + plaintext of a received MCDMA stripe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedStripe {
    pub epoch: u64,
    pub transfer_id: u64,
    pub stripe_idx: u32,
    pub total_stripes: u32,
    pub offset: u32,
    pub payload: Vec<u8>,
}

impl McdmaSession {
    /// Local validated bootstrap hello.
    pub fn local_hello(&self) -> &McdmaBootstrapHello {
        &self.local_hello
    }

    /// Remote validated bootstrap hello.
    pub fn peer_hello(&self) -> &McdmaBootstrapHello {
        &self.peer_hello
    }

    /// 16-byte authenticated session identifier derived from the Noise transcript.
    pub fn session_id(&self) -> &[u8; 16] {
        &self.session_id
    }

    fn stripe_nonce(transfer_id: u64, stripe_idx: u32) -> DistributedResult<u64> {
        if transfer_id >= (1u64 << 40) {
            return Err(DistributedError::Protocol(
                "MCDMA transfer_id exhausted 40-bit Noise nonce namespace".into(),
            ));
        }
        if stripe_idx >= (1u32 << 24) {
            return Err(DistributedError::Protocol(
                "MCDMA stripe_idx exceeds 24-bit per-transfer limit".into(),
            ));
        }
        Ok((transfer_id << 24) | u64::from(stripe_idx))
    }

    /// Seal one striped chunk into an AEAD + MAC authenticated wire frame.
    pub fn seal_stripe(
        &self,
        epoch: u64,
        transfer_id: u64,
        stripe_idx: u32,
        total_stripes: u32,
        offset: u32,
        plain: &[u8],
    ) -> DistributedResult<Vec<u8>> {
        if plain.len() > MCDMA_MAX_STRIPE_BYTES {
            return Err(DistributedError::Protocol(format!(
                "MCDMA stripe plaintext {} bytes exceeds max {}",
                plain.len(),
                MCDMA_MAX_STRIPE_BYTES
            )));
        }
        let nonce = Self::stripe_nonce(transfer_id, stripe_idx)?;
        let mut ct = vec![0u8; plain.len() + NOISE_TAG_LEN];
        let ct_len = self
            .transport
            .write_message(nonce, plain, &mut ct)
            .map_err(|e| DistributedError::Protocol(format!("MCDMA AEAD seal failed: {e}")))?;
        ct.truncate(ct_len);

        let mut header_prefix = [0u8; 52];
        header_prefix[0..4].copy_from_slice(&MCDMA_STRIPE_MAGIC);
        header_prefix[4..12].copy_from_slice(&epoch.to_le_bytes());
        header_prefix[12..20].copy_from_slice(&transfer_id.to_le_bytes());
        header_prefix[20..24].copy_from_slice(&stripe_idx.to_le_bytes());
        header_prefix[24..28].copy_from_slice(&total_stripes.to_le_bytes());
        header_prefix[28..32].copy_from_slice(&offset.to_le_bytes());
        header_prefix[32..36].copy_from_slice(&(plain.len() as u32).to_le_bytes());
        header_prefix[36..52].copy_from_slice(&self.session_id);

        let mac = compute_stripe_mac(&self.mac_key, &header_prefix, &ct);
        let mut frame = Vec::with_capacity(STRIPE_HEADER_LEN + ct.len());
        frame.extend_from_slice(&header_prefix);
        frame.extend_from_slice(&mac);
        frame.extend_from_slice(&ct);
        Ok(frame)
    }

    /// Authenticate and decrypt one received stripe frame, rejecting wrong
    /// session IDs, stale epochs, forged MACs, or tampered ciphertexts.
    pub fn open_stripe(&self, frame: &[u8], min_epoch: u64) -> DistributedResult<DecodedStripe> {
        if frame.len() < STRIPE_HEADER_LEN + NOISE_TAG_LEN {
            return Err(DistributedError::Protocol(format!(
                "MCDMA stripe frame truncated ({} bytes)",
                frame.len()
            )));
        }
        if frame[0..4] != MCDMA_STRIPE_MAGIC {
            return Err(DistributedError::Protocol(
                "MCDMA stripe frame magic mismatch".into(),
            ));
        }
        let header_prefix = &frame[0..52];
        let mut provided_mac = [0u8; 32];
        provided_mac.copy_from_slice(&frame[52..84]);
        let ct = &frame[84..];

        let expected_mac = compute_stripe_mac(&self.mac_key, header_prefix, ct);
        if !constant_time_eq_32(&expected_mac, &provided_mac) {
            return Err(DistributedError::Auth(
                "MCDMA stripe failed MAC authentication (tampered or forged)".into(),
            ));
        }

        if header_prefix[36..52] != self.session_id {
            return Err(DistributedError::Auth(
                "MCDMA stripe session_id mismatch".into(),
            ));
        }

        let epoch = u64::from_le_bytes([
            header_prefix[4],
            header_prefix[5],
            header_prefix[6],
            header_prefix[7],
            header_prefix[8],
            header_prefix[9],
            header_prefix[10],
            header_prefix[11],
        ]);
        if epoch < min_epoch {
            return Err(DistributedError::Protocol(format!(
                "stale MCDMA epoch frame rejected: incoming {epoch} < active {min_epoch}"
            )));
        }
        let transfer_id = u64::from_le_bytes([
            header_prefix[12],
            header_prefix[13],
            header_prefix[14],
            header_prefix[15],
            header_prefix[16],
            header_prefix[17],
            header_prefix[18],
            header_prefix[19],
        ]);
        let stripe_idx = u32::from_le_bytes([
            header_prefix[20],
            header_prefix[21],
            header_prefix[22],
            header_prefix[23],
        ]);
        let total_stripes = u32::from_le_bytes([
            header_prefix[24],
            header_prefix[25],
            header_prefix[26],
            header_prefix[27],
        ]);
        let offset = u32::from_le_bytes([
            header_prefix[28],
            header_prefix[29],
            header_prefix[30],
            header_prefix[31],
        ]);
        let declared_plain_len = u32::from_le_bytes([
            header_prefix[32],
            header_prefix[33],
            header_prefix[34],
            header_prefix[35],
        ]) as usize;

        let nonce = Self::stripe_nonce(transfer_id, stripe_idx)?;
        let mut plain = vec![0u8; ct.len()];
        let n = self
            .transport
            .read_message(nonce, ct, &mut plain)
            .map_err(|_| {
                DistributedError::Auth(
                    "MCDMA stripe failed Noise AEAD decryption (wrong key, replay, or corruption)"
                        .into(),
                )
            })?;
        plain.truncate(n);
        if n != declared_plain_len {
            return Err(DistributedError::Protocol(format!(
                "MCDMA stripe plaintext length mismatch: declared {declared_plain_len}, decrypted {n}"
            )));
        }

        Ok(DecodedStripe {
            epoch,
            transfer_id,
            stripe_idx,
            total_stripes,
            offset,
            payload: plain,
        })
    }
}

/// Initiator state for the 2-message authenticated Noise `NNpsk0` MCDMA bootstrap.
pub struct McdmaBootstrapInitiator {
    state: HandshakeState,
    psk: [u8; 32],
    local_hello: McdmaBootstrapHello,
}

impl McdmaBootstrapInitiator {
    /// Start an authenticated MCDMA bootstrap handshake, returning `(state, msg1)`.
    pub fn start(
        secret: &ClusterSecret,
        local_hello: McdmaBootstrapHello,
    ) -> DistributedResult<(Self, Vec<u8>)> {
        local_hello.validate()?;
        let psk = derive_mcdma_psk(secret);
        let mut state = mcdma_noise_builder(&psk)?
            .build_initiator()
            .map_err(|e| DistributedError::Protocol(format!("MCDMA initiator init failed: {e}")))?;
        let hello_bytes = local_hello.encode()?;
        let mut out = vec![0u8; NOISE_MAX_MSG];
        let n = state
            .write_message(&hello_bytes, &mut out)
            .map_err(|e| DistributedError::Protocol(format!("MCDMA msg1 write failed: {e}")))?;
        out.truncate(n);
        Ok((
            Self {
                state,
                psk,
                local_hello,
            },
            out,
        ))
    }

    /// Process the responder's `msg2`, verify peer MTU/GID/QoS, and produce an
    /// authenticated [`McdmaSession`].
    pub fn finish(mut self, msg2: &[u8]) -> DistributedResult<McdmaSession> {
        let mut payload = vec![0u8; NOISE_MAX_MSG];
        let n = self.state.read_message(msg2, &mut payload).map_err(|_| {
            DistributedError::Auth(
                "MCDMA responder failed Noise NNpsk0 authentication (cluster secrets differ)"
                    .into(),
            )
        })?;
        let peer_hello = McdmaBootstrapHello::decode(&payload[..n])?;
        self.local_hello.check_peer(&peer_hello)?;
        let handshake_hash = self.state.get_handshake_hash().to_vec();
        let (session_id, mac_key) = derive_session_material(&self.psk, &handshake_hash);
        let transport = self
            .state
            .into_stateless_transport_mode()
            .map_err(|e| DistributedError::Protocol(format!("MCDMA transport mode failed: {e}")))?;
        Ok(McdmaSession {
            transport,
            session_id,
            mac_key,
            local_hello: self.local_hello,
            peer_hello,
        })
    }
}

/// Complete the responder side of an authenticated MCDMA Noise `NNpsk0` bootstrap,
/// returning `(msg2, McdmaSession)`.
pub fn accept_mcdma_bootstrap(
    secret: &ClusterSecret,
    local_hello: McdmaBootstrapHello,
    msg1: &[u8],
) -> DistributedResult<(Vec<u8>, McdmaSession)> {
    local_hello.validate()?;
    let psk = derive_mcdma_psk(secret);
    let mut state = mcdma_noise_builder(&psk)?
        .build_responder()
        .map_err(|e| DistributedError::Protocol(format!("MCDMA responder init failed: {e}")))?;
    let mut payload = vec![0u8; NOISE_MAX_MSG];
    let n = state.read_message(msg1, &mut payload).map_err(|_| {
        DistributedError::Auth(
            "MCDMA initiator failed Noise NNpsk0 authentication (wrong cluster secret)".into(),
        )
    })?;
    let peer_hello = McdmaBootstrapHello::decode(&payload[..n])?;
    local_hello.check_peer(&peer_hello)?;

    let hello_bytes = local_hello.encode()?;
    let mut msg2 = vec![0u8; NOISE_MAX_MSG];
    let n = state
        .write_message(&hello_bytes, &mut msg2)
        .map_err(|e| DistributedError::Protocol(format!("MCDMA msg2 write failed: {e}")))?;
    msg2.truncate(n);

    let handshake_hash = state.get_handshake_hash().to_vec();
    let (session_id, mac_key) = derive_session_material(&psk, &handshake_hash);
    let transport = state
        .into_stateless_transport_mode()
        .map_err(|e| DistributedError::Protocol(format!("MCDMA transport mode failed: {e}")))?;
    Ok((
        msg2,
        McdmaSession {
            transport,
            session_id,
            mac_key,
            local_hello,
            peer_hello,
        },
    ))
}

// ─── Striped Chunk Scheduler (1..=8 Links with Failover) ────────────────────

/// Per-link state tracked by [`StripedChunkScheduler`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McdmaLinkSlot {
    /// Zero-based index inside the bonded group (`0..8`).
    pub link_idx: usize,
    /// Validated device descriptor.
    pub device: McdmaDeviceSpec,
    /// Whether this link is currently healthy and eligible for scheduling.
    pub healthy: bool,
    /// Cumulative payload bytes scheduled over this link.
    pub bytes_scheduled: u64,
}

/// Assignment of one contiguous byte slice of a transfer to a specific bonded link.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StripeAssignment {
    /// Zero-based stripe index within the transfer.
    pub stripe_idx: u32,
    /// Target bonded link index.
    pub link_idx: usize,
    /// Starting byte offset in the payload.
    pub offset: usize,
    /// Length of this stripe in bytes.
    pub len: usize,
}

/// Complete striped transfer plan across healthy bonded links.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StripePlan {
    /// Ordered stripe assignments covering `0..total_bytes`.
    pub stripes: Vec<StripeAssignment>,
    /// Total payload bytes covered.
    pub total_bytes: usize,
    /// Number of healthy links participating in this plan.
    pub active_links: usize,
}

/// Round-robin striped chunk scheduler across `1..=8` bonded `rdma_en*` links.
#[derive(Debug, Clone)]
pub struct StripedChunkScheduler {
    slots: Vec<McdmaLinkSlot>,
    next_cursor: usize,
}

impl StripedChunkScheduler {
    /// Construct a scheduler for `1..=8` validated `rdma_en*` devices.
    pub fn new(devices: Vec<McdmaDeviceSpec>) -> DistributedResult<Self> {
        validate_bonded_devices(&devices)?;
        let slots = devices
            .into_iter()
            .enumerate()
            .map(|(link_idx, device)| McdmaLinkSlot {
                link_idx,
                device,
                healthy: true,
                bytes_scheduled: 0,
            })
            .collect();
        Ok(Self {
            slots,
            next_cursor: 0,
        })
    }

    /// Total configured links (`1..=8`).
    pub fn total_links(&self) -> usize {
        self.slots.len()
    }

    /// Number of currently healthy links.
    pub fn healthy_link_count(&self) -> usize {
        self.slots.iter().filter(|s| s.healthy).count()
    }

    /// Inspect link slots and per-link scheduled byte totals.
    pub fn slots(&self) -> &[McdmaLinkSlot] {
        &self.slots
    }

    /// Mark link `link_idx` failed so future stripes and failovers skip it.
    pub fn mark_link_failed(&mut self, link_idx: usize) {
        if let Some(slot) = self.slots.get_mut(link_idx) {
            slot.healthy = false;
        }
    }

    /// Mark a previously failed link healthy again after recovery validation.
    pub fn mark_link_recovered(&mut self, link_idx: usize) {
        if let Some(slot) = self.slots.get_mut(link_idx) {
            slot.healthy = true;
        }
    }

    /// Pick the next healthy link index other than `exclude` (for mid-transfer failover).
    pub fn next_healthy_link(&mut self, exclude: Option<usize>) -> Option<usize> {
        let n = self.slots.len();
        for step in 0..n {
            let idx = (self.next_cursor + step) % n;
            if exclude == Some(idx) {
                continue;
            }
            if self.slots[idx].healthy {
                self.next_cursor = (idx + 1) % n;
                return Some(idx);
            }
        }
        None
    }

    /// Partition `total_bytes` into stripes of up to `stripe_bytes` (clamped to
    /// `1..=MCDMA_MAX_STRIPE_BYTES`) distributed round-robin across healthy links.
    pub fn plan(
        &mut self,
        total_bytes: usize,
        stripe_bytes: usize,
    ) -> DistributedResult<StripePlan> {
        let healthy_indices: Vec<usize> = self
            .slots
            .iter()
            .filter(|s| s.healthy)
            .map(|s| s.link_idx)
            .collect();
        if healthy_indices.is_empty() {
            return Err(DistributedError::Protocol(
                "all MCDMA bonded links are down; cannot schedule stripes".into(),
            ));
        }

        let chunk_sz = stripe_bytes.clamp(1, MCDMA_MAX_STRIPE_BYTES);
        if total_bytes == 0 {
            let link_idx = healthy_indices[self.next_cursor % healthy_indices.len()];
            self.next_cursor = (self.next_cursor + 1) % healthy_indices.len();
            return Ok(StripePlan {
                stripes: vec![StripeAssignment {
                    stripe_idx: 0,
                    link_idx,
                    offset: 0,
                    len: 0,
                }],
                total_bytes: 0,
                active_links: healthy_indices.len(),
            });
        }

        let count = total_bytes.div_ceil(chunk_sz);
        let mut stripes = Vec::with_capacity(count);
        let mut offset = 0usize;
        let mut stripe_idx = 0u32;
        while offset < total_bytes {
            let len = (total_bytes - offset).min(chunk_sz);
            let link_idx = healthy_indices[self.next_cursor % healthy_indices.len()];
            self.next_cursor = (self.next_cursor + 1) % healthy_indices.len();
            self.slots[link_idx].bytes_scheduled = self.slots[link_idx]
                .bytes_scheduled
                .saturating_add(len as u64);
            stripes.push(StripeAssignment {
                stripe_idx,
                link_idx,
                offset,
                len,
            });
            offset += len;
            stripe_idx = stripe_idx
                .checked_add(1)
                .ok_or_else(|| DistributedError::Protocol("MCDMA stripe count overflow".into()))?;
        }

        Ok(StripePlan {
            stripes,
            total_bytes,
            active_links: healthy_indices.len(),
        })
    }
}

/// Low-level multi-link transport abstraction implemented by `libmcdma.dylib`
/// bindings and [`FakeMcdmaFabric`].
pub trait McdmaLinkTransport: Send + Sync {
    /// Transmit an authenticated stripe frame over `link_idx`.
    fn send_stripe(&self, link_idx: usize, frame: &[u8]) -> DistributedResult<()>;

    /// Pop the next received stripe frame from any link (returns `Some((link_idx, frame))`).
    fn recv_any_stripe(&self) -> DistributedResult<Option<(usize, Vec<u8>)>>;

    /// Whether `link_idx` currently reports carrier up.
    fn is_link_up(&self, link_idx: usize) -> bool;
}

/// Telemetry summary of one striped MCDMA transfer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McdmaTransferReport {
    pub transfer_id: u64,
    pub total_bytes: usize,
    pub total_stripes: usize,
    pub failovers: usize,
    pub per_link_stripes: Vec<usize>,
}

/// Authenticated N-link striped MCDMA endpoint with automatic failover.
pub struct McdmaEndpoint<T: McdmaLinkTransport> {
    session: McdmaSession,
    scheduler: StripedChunkScheduler,
    transport: T,
    epoch: LinkEpoch,
    stripe_bytes: usize,
    /// Highest `transfer_id` already sealed by this endpoint; enforced strictly
    /// monotonic so a caller can never accidentally reuse an AES-GCM nonce.
    last_sent_transfer_id: Option<u64>,
}

impl<T: McdmaLinkTransport> McdmaEndpoint<T> {
    /// Wrap an authenticated [`McdmaSession`] and link transport.
    pub fn new(session: McdmaSession, transport: T) -> DistributedResult<Self> {
        let devices = session.local_hello().devices.clone();
        let epoch = session.local_hello().epoch;
        let scheduler = StripedChunkScheduler::new(devices)?;
        Ok(Self {
            session,
            scheduler,
            transport,
            epoch,
            stripe_bytes: MCDMA_DEFAULT_STRIPE_BYTES,
            last_sent_transfer_id: None,
        })
    }

    /// Override the per-stripe chunk size (`1..=MCDMA_MAX_STRIPE_BYTES`).
    #[must_use]
    pub fn with_stripe_bytes(mut self, stripe_bytes: usize) -> Self {
        self.stripe_bytes = stripe_bytes.clamp(1, MCDMA_MAX_STRIPE_BYTES);
        self
    }

    /// Borrow the underlying [`StripedChunkScheduler`].
    pub fn scheduler(&self) -> &StripedChunkScheduler {
        &self.scheduler
    }

    /// Borrow the underlying link transport.
    pub fn transport(&self) -> &T {
        &self.transport
    }

    /// Active monotonic [`LinkEpoch`].
    pub fn epoch(&self) -> LinkEpoch {
        self.epoch
    }

    /// Seal and stripe `payload` across healthy links using an automatically
    /// allocated, strictly monotonic `transfer_id` so AES-GCM nonces never repeat.
    pub fn send_striped_auto(&mut self, payload: &[u8]) -> DistributedResult<McdmaTransferReport> {
        let next_id = self
            .last_sent_transfer_id
            .map_or(1, |prev| prev.saturating_add(1));
        self.send_striped(next_id, payload)
    }

    /// Seal and stripe `payload` across healthy links, failing over any stripe
    /// whose assigned link drops mid-transfer onto a surviving link.
    ///
    /// Enforces strictly increasing `transfer_id` per session to guarantee
    /// Noise AES-256-GCM nonces are never reused across distinct transfers.
    pub fn send_striped(
        &mut self,
        transfer_id: u64,
        payload: &[u8],
    ) -> DistributedResult<McdmaTransferReport> {
        if let Some(prev) = self.last_sent_transfer_id
            && transfer_id <= prev
        {
            return Err(DistributedError::Protocol(format!(
                "MCDMA transfer_id {transfer_id} is not strictly greater than previous {prev} \
                 (refusing to risk AES-GCM nonce reuse)"
            )));
        }
        let plan = self.scheduler.plan(payload.len(), self.stripe_bytes)?;
        let total_stripes = u32::try_from(plan.stripes.len()).map_err(|_| {
            DistributedError::Protocol("MCDMA stripe count exceeds u32::MAX".into())
        })?;
        // Reserve `transfer_id` before sealing any stripe so even a partially
        // failed send can never cause the same transfer_id/nonce to be reused.
        self.last_sent_transfer_id = Some(transfer_id);
        let mut per_link_stripes = vec![0usize; self.scheduler.total_links()];
        let mut failovers = 0usize;

        for assignment in &plan.stripes {
            let offset_u32 = u32::try_from(assignment.offset).map_err(|_| {
                DistributedError::Protocol("MCDMA payload offset exceeds u32::MAX".into())
            })?;
            let slice = &payload[assignment.offset..assignment.offset + assignment.len];
            // Seal once per stripe so failover reuses the exact same ciphertext
            // without ever reusing a Noise AEAD nonce with different plaintext.
            let sealed = self.session.seal_stripe(
                self.epoch.epoch,
                transfer_id,
                assignment.stripe_idx,
                total_stripes,
                offset_u32,
                slice,
            )?;

            let mut target_link = assignment.link_idx;
            loop {
                match self.transport.send_stripe(target_link, &sealed) {
                    Ok(()) => {
                        per_link_stripes[target_link] += 1;
                        break;
                    }
                    Err(_) => {
                        self.scheduler.mark_link_failed(target_link);
                        failovers += 1;
                        match self.scheduler.next_healthy_link(Some(target_link)) {
                            Some(fallback) => target_link = fallback,
                            None => {
                                return Err(DistributedError::Protocol(format!(
                                    "MCDMA transfer {transfer_id} failed: no healthy links remaining after {failovers} failover(s)"
                                )));
                            }
                        }
                    }
                }
            }
        }

        self.epoch.advance_step();
        Ok(McdmaTransferReport {
            transfer_id,
            total_bytes: payload.len(),
            total_stripes: plan.stripes.len(),
            failovers,
            per_link_stripes,
        })
    }

    /// Receive, authenticate, and reassemble all stripes of `expected_transfer_id`
    /// into a contiguous buffer of `expected_len` bytes regardless of link arrival order.
    pub fn recv_striped(
        &mut self,
        expected_transfer_id: u64,
        expected_len: usize,
    ) -> DistributedResult<Vec<u8>> {
        let mut out = vec![0u8; expected_len];
        let mut seen_stripes: Option<Vec<bool>> = None;
        let mut received_count = 0usize;
        let mut received_bytes = 0usize;

        loop {
            let Some((_link_idx, frame)) = self.transport.recv_any_stripe()? else {
                return Err(DistributedError::Protocol(format!(
                    "MCDMA transfer {expected_transfer_id} truncated after {received_count} stripes"
                )));
            };
            let decoded = self.session.open_stripe(&frame, self.epoch.epoch)?;
            if decoded.transfer_id != expected_transfer_id {
                return Err(DistributedError::Protocol(format!(
                    "MCDMA unexpected transfer_id {} (expected {expected_transfer_id})",
                    decoded.transfer_id
                )));
            }
            let total = decoded.total_stripes as usize;
            if total == 0 || total > expected_len.max(1) {
                return Err(DistributedError::Protocol(format!(
                    "MCDMA stripe declared invalid total_stripes {total} for payload of {expected_len} bytes"
                )));
            }
            let idx = decoded.stripe_idx as usize;
            if idx >= total {
                return Err(DistributedError::Protocol(format!(
                    "MCDMA stripe index {idx} out of bounds for {total} stripes"
                )));
            }
            let flags = seen_stripes.get_or_insert_with(|| vec![false; total]);
            if flags.len() != total {
                return Err(DistributedError::Protocol(format!(
                    "MCDMA inconsistent total_stripes {} vs {}",
                    total,
                    flags.len()
                )));
            }
            if flags[idx] {
                return Err(DistributedError::Auth(format!(
                    "duplicate/replayed MCDMA stripe {idx} in transfer {expected_transfer_id}"
                )));
            }
            let start = decoded.offset as usize;
            let end = start
                .checked_add(decoded.payload.len())
                .ok_or_else(|| DistributedError::Protocol("MCDMA stripe offset overflow".into()))?;
            if end > expected_len {
                return Err(DistributedError::Protocol(format!(
                    "MCDMA stripe range {start}..{end} exceeds expected payload {expected_len}"
                )));
            }
            out[start..end].copy_from_slice(&decoded.payload);
            flags[idx] = true;
            received_count += 1;
            received_bytes += decoded.payload.len();
            if received_count == total {
                if received_bytes != expected_len {
                    return Err(DistributedError::Protocol(format!(
                        "MCDMA reassembled {received_bytes} bytes, expected {expected_len}"
                    )));
                }
                self.epoch.advance_step();
                return Ok(out);
            }
        }
    }
}

// ─── FakeMcdmaFabric Test Harness ───────────────────────────────────────────

struct FakeLinkState {
    up: bool,
    corrupt_next: bool,
    tx_bytes: u64,
    tx_stripes: usize,
    a_to_b: VecDeque<Vec<u8>>,
    b_to_a: VecDeque<Vec<u8>>,
}

struct FakeFabricInner {
    links: Vec<FakeLinkState>,
    poll_cursor: usize,
}

/// In-memory multi-link Thunderbolt 5 MCDMA fabric test harness simulating
/// `1..=8` `rdma_en*` links with injectable cable drops, recovery, and
/// corruption.
#[derive(Clone)]
pub struct FakeMcdmaFabric {
    inner: Arc<Mutex<FakeFabricInner>>,
    num_links: usize,
}

/// One peer's directional handle onto a [`FakeMcdmaFabric`].
#[derive(Clone)]
pub struct FakeMcdmaPort {
    inner: Arc<Mutex<FakeFabricInner>>,
    is_a: bool,
}

impl FakeMcdmaFabric {
    /// Create a simulated `num_links`-cable TB5 fabric (`1..=8`).
    pub fn new(num_links: usize) -> DistributedResult<Self> {
        if !(MCDMA_MIN_LINKS..=MCDMA_MAX_LINKS).contains(&num_links) {
            return Err(DistributedError::Config(format!(
                "FakeMcdmaFabric requires {}..={} links, got {num_links}",
                MCDMA_MIN_LINKS, MCDMA_MAX_LINKS
            )));
        }
        let links = (0..num_links)
            .map(|_| FakeLinkState {
                up: true,
                corrupt_next: false,
                tx_bytes: 0,
                tx_stripes: 0,
                a_to_b: VecDeque::new(),
                b_to_a: VecDeque::new(),
            })
            .collect();
        Ok(Self {
            inner: Arc::new(Mutex::new(FakeFabricInner {
                links,
                poll_cursor: 0,
            })),
            num_links,
        })
    }

    /// Generate valid matching local/remote [`McdmaDeviceSpec`] lists for this fabric.
    pub fn device_pair(&self, mtu: u32) -> (Vec<McdmaDeviceSpec>, Vec<McdmaDeviceSpec>) {
        let mut a = Vec::with_capacity(self.num_links);
        let mut b = Vec::with_capacity(self.num_links);
        for i in 0..self.num_links {
            a.push(McdmaDeviceSpec {
                device_name: format!("rdma_en{}", i + 2),
                gid: format!("fe80::a:{:x}", i + 1),
                gid_index: 0,
                mtu,
                link_speed_gbps: 80.0,
            });
            b.push(McdmaDeviceSpec {
                device_name: format!("rdma_en{}", i + 2),
                gid: format!("fe80::b:{:x}", i + 1),
                gid_index: 0,
                mtu,
                link_speed_gbps: 80.0,
            });
        }
        (a, b)
    }

    /// Return the two peer transport ports `(port_a, port_b)`.
    pub fn ports(&self) -> (FakeMcdmaPort, FakeMcdmaPort) {
        (
            FakeMcdmaPort {
                inner: Arc::clone(&self.inner),
                is_a: true,
            },
            FakeMcdmaPort {
                inner: Arc::clone(&self.inner),
                is_a: false,
            },
        )
    }

    /// Bootstrap an authenticated `(endpoint_a, endpoint_b)` pair over this fake
    /// fabric using `secret_a` and `secret_b` (pass mismatched secrets to test
    /// bad-auth rejection!).
    pub fn bootstrap_endpoints(
        &self,
        secret_a: &ClusterSecret,
        secret_b: &ClusterSecret,
        qos: McdmaFabricQos,
        mtu: u32,
    ) -> DistributedResult<(McdmaEndpoint<FakeMcdmaPort>, McdmaEndpoint<FakeMcdmaPort>)> {
        let (devs_a, devs_b) = self.device_pair(mtu);
        let hello_a = McdmaBootstrapHello {
            rank: 0,
            world_size: 2,
            epoch: LinkEpoch::initial(),
            qos,
            devices: devs_a,
        };
        let hello_b = McdmaBootstrapHello {
            rank: 1,
            world_size: 2,
            epoch: LinkEpoch::initial(),
            qos,
            devices: devs_b,
        };
        let (initiator, msg1) = McdmaBootstrapInitiator::start(secret_a, hello_a)?;
        let (msg2, session_b) = accept_mcdma_bootstrap(secret_b, hello_b, &msg1)?;
        let session_a = initiator.finish(&msg2)?;
        let (port_a, port_b) = self.ports();
        Ok((
            McdmaEndpoint::new(session_a, port_a)?,
            McdmaEndpoint::new(session_b, port_b)?,
        ))
    }

    /// Simulate unplugging TB5 cable `link_idx`.
    pub fn drop_link(&self, link_idx: usize) {
        let mut inner = locked(&self.inner);
        if let Some(link) = inner.links.get_mut(link_idx) {
            link.up = false;
        }
    }

    /// Simulate reconnecting TB5 cable `link_idx`.
    pub fn restore_link(&self, link_idx: usize) {
        let mut inner = locked(&self.inner);
        if let Some(link) = inner.links.get_mut(link_idx) {
            link.up = true;
        }
    }

    /// Flip a bit on the next frame transmitted across `link_idx` (tamper test).
    pub fn corrupt_next_stripe(&self, link_idx: usize) {
        let mut inner = locked(&self.inner);
        if let Some(link) = inner.links.get_mut(link_idx) {
            link.corrupt_next = true;
        }
    }

    /// Return `(stripes_sent, bytes_sent)` per link.
    pub fn link_stats(&self) -> Vec<(usize, u64)> {
        let inner = locked(&self.inner);
        inner
            .links
            .iter()
            .map(|l| (l.tx_stripes, l.tx_bytes))
            .collect()
    }
}

impl McdmaLinkTransport for FakeMcdmaPort {
    fn send_stripe(&self, link_idx: usize, frame: &[u8]) -> DistributedResult<()> {
        let mut inner = locked(&self.inner);
        let link = inner.links.get_mut(link_idx).ok_or_else(|| {
            DistributedError::Config(format!("invalid MCDMA link_idx {link_idx}"))
        })?;
        if !link.up {
            return Err(DistributedError::Io(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                format!("MCDMA link {link_idx} carrier down"),
            )));
        }
        let mut wire = frame.to_vec();
        if link.corrupt_next {
            link.corrupt_next = false;
            if let Some(last) = wire.last_mut() {
                *last ^= 0x01;
            }
        }
        link.tx_stripes += 1;
        link.tx_bytes = link.tx_bytes.saturating_add(wire.len() as u64);
        if self.is_a {
            link.a_to_b.push_back(wire);
        } else {
            link.b_to_a.push_back(wire);
        }
        Ok(())
    }

    fn recv_any_stripe(&self) -> DistributedResult<Option<(usize, Vec<u8>)>> {
        let mut inner = locked(&self.inner);
        let n = inner.links.len();
        let start = inner.poll_cursor % n;
        for step in 0..n {
            let idx = (start + step) % n;
            let queue = if self.is_a {
                &mut inner.links[idx].b_to_a
            } else {
                &mut inner.links[idx].a_to_b
            };
            if let Some(frame) = queue.pop_front() {
                inner.poll_cursor = (idx + 1) % n;
                return Ok(Some((idx, frame)));
            }
        }
        Ok(None)
    }

    fn is_link_up(&self, link_idx: usize) -> bool {
        let inner = locked(&self.inner);
        inner.links.get(link_idx).is_some_and(|l| l.up)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graceful_unavailable_detection_when_library_missing() {
        let avail = McdmaAvailability::probe_with_inputs(
            vec![PathBuf::from("/nonexistent/path/libmcdma.dylib")],
            &["rdma_en2".to_owned()],
            McdmaFabricQos::LowLatency,
        );
        assert!(!avail.is_available());
        #[cfg(target_os = "macos")]
        assert!(matches!(avail, McdmaAvailability::LibraryMissing { .. }));
        #[cfg(not(target_os = "macos"))]
        assert!(matches!(avail, McdmaAvailability::UnsupportedPlatform));

        // Direct probe never panics on dev/CI hosts.
        let _ = McdmaAvailability::probe();
    }

    #[test]
    fn qos_env_parsing_validates_modes_and_service_levels() {
        assert_eq!(
            McdmaFabricQos::parse("").unwrap(),
            McdmaFabricQos::BestEffort
        );
        assert_eq!(
            McdmaFabricQos::parse("low_latency").unwrap(),
            McdmaFabricQos::LowLatency
        );
        assert_eq!(McdmaFabricQos::LowLatency.service_level(), 1);
        assert_eq!(
            McdmaFabricQos::parse("high-throughput").unwrap(),
            McdmaFabricQos::HighThroughput
        );
        assert_eq!(McdmaFabricQos::HighThroughput.service_level(), 2);
        assert_eq!(
            McdmaFabricQos::parse("5").unwrap(),
            McdmaFabricQos::ServiceLevel(5)
        );
        assert_eq!(McdmaFabricQos::ServiceLevel(5).service_level(), 5);
        assert!(McdmaFabricQos::parse("8").is_err());
        assert!(McdmaFabricQos::parse("bogus_mode").is_err());
    }

    #[test]
    fn explicit_mtu_and_gid_validation_rejects_bad_configs() {
        let good_a = McdmaDeviceSpec::thunderbolt5("rdma_en2", "fe80::1");
        let good_b = McdmaDeviceSpec::thunderbolt5("rdma_en2", "fe80::2");
        assert!(
            validate_bonded_link_pair(std::slice::from_ref(&good_a), std::slice::from_ref(&good_b))
                .is_ok()
        );

        // Non-RDMA interface rejected.
        let mut bad_name = good_a.clone();
        bad_name.device_name = "en0".into();
        assert!(bad_name.validate().is_err());

        // Unspecified all-zero GID rejected.
        let mut zero_gid = good_a.clone();
        zero_gid.gid = "::".into();
        assert!(zero_gid.validate().is_err());

        // Malformed GID rejected.
        let mut bad_gid = good_a.clone();
        bad_gid.gid = "not-a-gid".into();
        assert!(bad_gid.validate().is_err());

        // Out-of-range MTU rejected.
        let mut tiny_mtu = good_a.clone();
        tiny_mtu.mtu = 512;
        assert!(tiny_mtu.validate().is_err());

        // Mismatched peer MTU rejected.
        let mut diff_mtu = good_b.clone();
        diff_mtu.mtu = 2048;
        let err =
            validate_bonded_link_pair(std::slice::from_ref(&good_a), &[diff_mtu]).unwrap_err();
        assert!(matches!(err, DistributedError::ClusterMismatch(_)), "{err}");

        // Identical local/remote GID (loopback miswiring) rejected.
        assert!(
            validate_bonded_link_pair(std::slice::from_ref(&good_a), std::slice::from_ref(&good_a))
                .is_err()
        );

        // Link count > 8 rejected.
        let nine: Vec<McdmaDeviceSpec> = (0..9)
            .map(|i| {
                McdmaDeviceSpec::thunderbolt5(format!("rdma_en{i}"), format!("fe80::{:x}", i + 1))
            })
            .collect();
        assert!(validate_bonded_devices(&nine).is_err());
    }

    #[test]
    fn fake_mcdma_fabric_multi_link_striping_across_1_to_8_links() {
        let secret = ClusterSecret::generate();
        let payload: Vec<u8> = (0usize..180_000)
            .map(|i| (i.wrapping_mul(37) ^ (i >> 5)) as u8)
            .collect();

        for num_links in [1usize, 4, 8] {
            let fabric = FakeMcdmaFabric::new(num_links).unwrap();
            let (mut ep_a, mut ep_b) = fabric
                .bootstrap_endpoints(&secret, &secret, McdmaFabricQos::HighThroughput, 4096)
                .unwrap();
            ep_a = ep_a.with_stripe_bytes(16 * 1024);

            let report = ep_a.send_striped(1, &payload).unwrap();
            assert_eq!(report.total_bytes, payload.len());
            assert_eq!(report.failovers, 0);
            assert!(
                report.per_link_stripes.iter().all(|&c| c > 0),
                "all {num_links} links must carry stripes: {:?}",
                report.per_link_stripes
            );

            let received = ep_b.recv_striped(1, payload.len()).unwrap();
            assert_eq!(
                received, payload,
                "reassembled payload mismatch for {num_links} links"
            );
        }
    }

    #[test]
    fn fake_mcdma_fabric_failover_when_one_link_drops() {
        let secret = ClusterSecret::generate();
        let fabric = FakeMcdmaFabric::new(4).unwrap();
        let (mut ep_a, mut ep_b) = fabric
            .bootstrap_endpoints(&secret, &secret, McdmaFabricQos::LowLatency, 4096)
            .unwrap();
        ep_a = ep_a.with_stripe_bytes(8 * 1024);

        // Unplug link 1 before sending 96 KiB (12 stripes).
        fabric.drop_link(1);
        let payload: Vec<u8> = (0..96 * 1024).map(|i| (i % 251) as u8).collect();
        let report = ep_a.send_striped(7, &payload).unwrap();

        assert!(
            report.failovers >= 1,
            "expected failover away from dropped link 1"
        );
        assert_eq!(
            report.per_link_stripes[1], 0,
            "dropped link must carry 0 stripes"
        );
        assert_eq!(ep_a.scheduler().healthy_link_count(), 3);
        assert!(report.per_link_stripes[0] > 0);
        assert!(report.per_link_stripes[2] > 0);
        assert!(report.per_link_stripes[3] > 0);

        let received = ep_b.recv_striped(7, payload.len()).unwrap();
        assert_eq!(
            received, payload,
            "payload must arrive intact after 1-link failover"
        );
    }

    #[test]
    fn bad_auth_bootstrap_and_tampered_stripe_are_rejected() {
        let secret_a = ClusterSecret::generate();
        let secret_b = ClusterSecret::generate();
        let fabric = FakeMcdmaFabric::new(2).unwrap();

        let err = fabric
            .bootstrap_endpoints(&secret_a, &secret_b, McdmaFabricQos::BestEffort, 4096)
            .err()
            .expect("mismatched secrets must fail bootstrap");
        assert!(
            matches!(err, DistributedError::Auth(_)),
            "expected Auth error, got {err:?}"
        );

        // Valid bootstrap followed by bit-flip tamper on link 0 -> rejected with Auth error!
        let (mut ep_a, mut ep_b) = fabric
            .bootstrap_endpoints(&secret_a, &secret_a, McdmaFabricQos::BestEffort, 4096)
            .unwrap();
        fabric.corrupt_next_stripe(0);
        let payload = vec![0x5Au8; 4096];
        ep_a.send_striped(3, &payload).unwrap();
        let recv_err = ep_b.recv_striped(3, payload.len()).unwrap_err();
        assert!(
            matches!(recv_err, DistributedError::Auth(_)),
            "tampered MCDMA stripe must fail auth, got {recv_err:?}"
        );

        // Stale-epoch stripe is rejected cleanly when receiver requires min_epoch = 2.
        let sealed = ep_a.session.seal_stripe(1, 9, 0, 1, 0, b"stale").unwrap();
        let stale_err = ep_b.session.open_stripe(&sealed, 2).unwrap_err();
        assert!(stale_err.to_string().contains("stale"), "{stale_err}");

        // Reusing a previously sent transfer_id is refused before sealing to prevent nonce reuse.
        let reuse_err = ep_a.send_striped(3, &payload).unwrap_err();
        assert!(reuse_err.to_string().contains("nonce reuse"), "{reuse_err}");
        // Auto-allocated monotonic transfer_id succeeds cleanly.
        let auto_report = ep_a.send_striped_auto(&payload).unwrap();
        assert_eq!(auto_report.transfer_id, 4);
        assert_eq!(ep_b.recv_striped(4, payload.len()).unwrap(), payload);
    }
}
