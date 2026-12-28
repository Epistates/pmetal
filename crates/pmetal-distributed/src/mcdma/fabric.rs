use crate::error::{DistributedError, DistributedResult};
use crate::rdma::{LocalRdmaCapabilities, is_rdma_interface_name};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::ffi::{CString, c_char, c_int, c_void};
use std::net::Ipv6Addr;
use std::path::{Component, Path, PathBuf};
use std::ptr::NonNull;
use std::str::FromStr;

use super::{
    MCDMA_ALLOW_CUSTOM_LIB_ENV, MCDMA_DEFAULT_MTU, MCDMA_FABRIC_QOS_ENV, MCDMA_LIB_PATH_ENV,
    MCDMA_MAX_LINKS, MCDMA_MAX_MTU, MCDMA_MIN_LINKS, MCDMA_MIN_MTU,
};

/// Only absolute, standard system installation paths are searched by default
/// (no relative filenames that could be hijacked via cwd / `DYLD_LIBRARY_PATH`).
const DEFAULT_LIBMCDMA_SEARCH_PATHS: &[&str] = &[
    "/usr/local/lib/libmcdma.dylib",
    "/opt/homebrew/lib/libmcdma.dylib",
];

/// Trusted directory prefixes allowed for `PMETAL_MCDMA_LIB_PATH` without
/// explicit `PMETAL_MCDMA_ALLOW_CUSTOM_LIB=1` opt-in.
const TRUSTED_MCDMA_LIB_PREFIXES: &[&str] = &[
    "/usr/local/lib/",
    "/opt/homebrew/lib/",
    "/Library/Frameworks/",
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
    /// `libmcdma.dylib` loaded, required FFI symbols are bound and invoked for
    /// data-path send/recv, and `1..=8` RDMA devices exist.
    Available {
        library_path: PathBuf,
        devices: Vec<String>,
        qos: McdmaFabricQos,
    },
    /// `libmcdma.dylib` resolved symbols, but PMetal has not yet bound/verified
    /// live `mcdma_link_send`/`mcdma_link_recv` FFI execution on this build.
    /// Reported honestly so `cluster rdma` never misrepresents live bonding.
    UnverifiedSymbols {
        library_path: PathBuf,
        devices: Vec<String>,
        qos: McdmaFabricQos,
        abi_version: Option<u32>,
        reason: String,
    },
    /// Only the in-process simulated MCDMA fabric is available.
    Simulated { reason: String },
    /// `libmcdma.dylib` was not found in any trusted search path on this host.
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
    /// True only when live `libmcdma.dylib` data-path FFI bonding is verified
    /// and ready to execute (returns `false` for `UnverifiedSymbols` and `Simulated`).
    pub fn is_available(&self) -> bool {
        matches!(self, Self::Available { .. })
    }

    /// True when the probe reported a simulated/mock backend rather than live FFI.
    pub fn is_simulated(&self) -> bool {
        matches!(self, Self::Simulated { .. })
    }

    /// True when live multi-link C FFI data-path bonding is active and verified.
    pub fn is_live_bonding_verified(&self) -> bool {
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
            let allow_custom = custom_lib_opt_in();
            let validated: Vec<PathBuf> = search_paths
                .iter()
                .filter_map(|p| validate_mcdma_library_path(p, allow_custom).ok())
                .collect();
            match McdmaDynamicLibrary::try_open_from(&validated) {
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
                        // Data-path C FFI (`mcdma_link_open/send/recv/close`) is
                        // resolved by symbol name only; live bonding execution is
                        // not wired into `StripedChunkScheduler` yet.
                        Self::UnverifiedSymbols {
                            library_path: path,
                            devices,
                            qos,
                            abi_version: Some(lib.abi_version()),
                            reason: "symbols resolved, but live mcdma_link_send/recv FFI data \
                                     path is not yet bound/executed; only simulated striping is \
                                     currently verified"
                                .to_owned(),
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

fn custom_lib_opt_in() -> bool {
    matches!(
        std::env::var(MCDMA_ALLOW_CUSTOM_LIB_ENV)
            .ok()
            .as_deref()
            .map(str::trim),
        Some("1") | Some("true") | Some("TRUE") | Some("yes") | Some("YES")
    )
}

/// Validate that a candidate `libmcdma.dylib` path is safe to pass to `dlopen`.
///
/// Rejects relative paths, `..` traversal components, non-regular files,
/// group/world-writable binaries (on Unix), and paths whose canonical target
/// falls outside trusted system directories unless `allow_custom` is explicitly
/// enabled via [`MCDMA_ALLOW_CUSTOM_LIB_ENV`].
pub fn validate_mcdma_library_path(path: &Path, allow_custom: bool) -> DistributedResult<PathBuf> {
    validate_mcdma_library_path_with_prefixes(path, allow_custom, TRUSTED_MCDMA_LIB_PREFIXES)
}

pub(crate) fn validate_mcdma_library_path_with_prefixes(
    path: &Path,
    allow_custom: bool,
    trusted_prefixes: &[&str],
) -> DistributedResult<PathBuf> {
    if !path.is_absolute() {
        return Err(DistributedError::Config(format!(
            "refusing non-absolute MCDMA library path '{}'",
            path.display()
        )));
    }
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(DistributedError::Config(format!(
            "refusing MCDMA library path '{}' containing '..' traversal",
            path.display()
        )));
    }
    // Canonicalize FIRST so symlinks inside a trusted prefix pointing outside
    // cannot bypass the prefix or permission checks.
    let canonical = std::fs::canonicalize(path).map_err(|e| {
        DistributedError::Config(format!(
            "cannot canonicalize MCDMA library '{}': {e}",
            path.display()
        ))
    })?;
    if !allow_custom {
        let in_trusted_prefix = trusted_prefixes.iter().any(|prefix| {
            let prefix_path = Path::new(prefix);
            let canon_prefix =
                std::fs::canonicalize(prefix_path).unwrap_or_else(|_| prefix_path.to_path_buf());
            canonical.starts_with(&canon_prefix)
        });
        if !in_trusted_prefix {
            return Err(DistributedError::Config(format!(
                "refusing untrusted MCDMA library path '{}' (resolved to '{}'); install under {:?} or set {}=1",
                path.display(),
                canonical.display(),
                trusted_prefixes,
                MCDMA_ALLOW_CUSTOM_LIB_ENV
            )));
        }
    }
    let meta = std::fs::metadata(&canonical).map_err(|e| {
        DistributedError::Config(format!(
            "cannot stat MCDMA library '{}': {e}",
            canonical.display()
        ))
    })?;
    if !meta.is_file() {
        return Err(DistributedError::Config(format!(
            "MCDMA library path '{}' is not a regular file",
            canonical.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = meta.permissions().mode();
        if mode & 0o022 != 0 {
            return Err(DistributedError::Config(format!(
                "refusing group/world-writable MCDMA library '{}' (mode {:o})",
                canonical.display(),
                mode & 0o777
            )));
        }
    }
    Ok(canonical)
}

fn default_library_search_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    let allow_custom = custom_lib_opt_in();
    if let Ok(override_path) = std::env::var(MCDMA_LIB_PATH_ENV) {
        let trimmed = override_path.trim();
        if !trimmed.is_empty() {
            let candidate = PathBuf::from(trimmed);
            if validate_mcdma_library_path(&candidate, allow_custom).is_ok() {
                paths.push(candidate);
            }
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
    /// Cached value returned by `mcdma_abi_version()` at load time.
    abi_version: u32,
}

// SAFETY: `dlopen` handles and resolved read-only function symbols are process-wide
// immutable pointers; `dlclose` runs exclusively once in `Drop` when owned uniquely.
#[allow(unsafe_code)]
unsafe impl Send for McdmaDynamicLibrary {}
// SAFETY: Read-only access to the `dlopen` handle path and function symbols is thread-safe.
#[allow(unsafe_code)]
unsafe impl Sync for McdmaDynamicLibrary {}

impl McdmaDynamicLibrary {
    /// Attempt to dynamically load `libmcdma.dylib` from trusted standard paths.
    pub fn try_open() -> DistributedResult<Self> {
        let paths = default_library_search_paths();
        let allow_custom = custom_lib_opt_in();
        let validated: Vec<PathBuf> = paths
            .iter()
            .filter_map(|p| validate_mcdma_library_path(p, allow_custom).ok())
            .collect();
        Self::try_open_from(&validated).map_err(|err| match err {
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
            // SAFETY: `c_path` is a valid NUL-terminated C string referencing a
            // path validated by `validate_mcdma_library_path`; `RTLD_NOW | RTLD_LOCAL`
            // loads the library into a private symbol namespace. Null return cleanly
            // indicates the library is absent.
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
                // SAFETY: `mcdma_abi_version` was resolved from a live `dlopen` handle
                // matching the validated MCDMA ABI `extern "C" fn() -> u32`.
                #[allow(unsafe_code)]
                let abi_version = unsafe {
                    let f: extern "C" fn() -> u32 = std::mem::transmute::<
                        *mut c_void,
                        extern "C" fn() -> u32,
                    >(abi_version_sym.as_ptr());
                    f()
                };
                return Ok(Self {
                    path: path.clone(),
                    handle,
                    abi_version_sym,
                    abi_version,
                });
            }
        }
        Err(McdmaLoadError::NotFound)
    }

    /// Filesystem path from which `libmcdma.dylib` was loaded.
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }

    /// ABI version reported by `mcdma_abi_version()` at load time.
    pub fn abi_version(&self) -> u32 {
        self.abi_version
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
