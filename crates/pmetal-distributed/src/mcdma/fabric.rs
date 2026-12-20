use crate::error::{DistributedError, DistributedResult};
use crate::rdma::{LocalRdmaCapabilities, is_rdma_interface_name};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::ffi::{CString, c_char, c_int, c_void};
use std::net::Ipv6Addr;
use std::path::PathBuf;
use std::ptr::NonNull;
use std::str::FromStr;

use super::{
    MCDMA_DEFAULT_MTU, MCDMA_FABRIC_QOS_ENV, MCDMA_LIB_PATH_ENV, MCDMA_MAX_LINKS, MCDMA_MAX_MTU,
    MCDMA_MIN_LINKS, MCDMA_MIN_MTU,
};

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
