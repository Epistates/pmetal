//! Probe local NICs, subnets, Thunderbolt, RDMA, and macOS host memory into a
//! [`LocalFabric`].
//!
//! Data sources:
//!   * `if-addrs::get_if_addrs` — enumerates every IPv4 and IPv6 interface
//!     address **with its real OS netmask** (never assuming `/24`).
//!   * macOS `networksetup -listallhardwareports` — maps BSD interface names
//!     (`en0`, `en2`, `bridge0`, ...) to their true hardware port kind so a
//!     DHCP-failed `169.254/16` Wi-Fi interface is never misclassified as
//!     Thunderbolt.
//!   * macOS `sysctl` (`iogpu.wired_limit_mb`, `vm.page_free_count`,
//!     `hw.pagesize`) — GPU wired memory limit and live free VM pages.
//!   * macOS `system_profiler SPThunderboltDataType -json` (with graceful
//!     timeout/fallback) — Thunderbolt port connection state and link speeds.
//!   * `ibv_devinfo -v` (when installed, graceful fallback otherwise) —
//!     active RDMA / Thunderbolt-RDMA HCAs and speeds.

use super::{InterfaceKind, is_link_local_ipv4};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::Read;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use tracing::debug;

/// One classified local interface and its IP addresses.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct InterfaceInfo {
    /// Interface name (e.g. `en0`, `bridge0`, `awdl0`).
    pub name: String,
    /// IP addresses bound to this interface (IPv4 and IPv6).
    pub addrs: Vec<IpAddr>,
    /// Classified link type.
    pub kind: InterfaceKind,
    /// Reported link speed if known (e.g. `"40 Gb/s"`, `"80 Gb/s"`).
    pub link_speed: Option<String>,
}

/// An IPv4 or IPv6 address paired with its OS-reported subnet mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubnetAddr {
    /// Bound IPv4 or IPv6 address.
    pub ip: IpAddr,
    /// Real subnet mask reported by the OS (`Ifv4Addr::netmask` / `Ifv6Addr::netmask`).
    pub netmask: IpAddr,
}

impl SubnetAddr {
    /// CIDR prefix length implied by `netmask` (e.g. `24` for `255.255.255.0`,
    /// `64` for `ffff:ffff:ffff:ffff::`).
    pub fn prefix_len(&self) -> u8 {
        match self.netmask {
            IpAddr::V4(m) => u32::from(m).leading_ones() as u8,
            IpAddr::V6(m) => u128::from(m).leading_ones() as u8,
        }
    }

    /// True if `peer` falls within the same IPv4 or IPv6 subnet as `self`.
    pub fn contains(&self, peer: &IpAddr) -> bool {
        match (self.ip, self.netmask, *peer) {
            (IpAddr::V4(local), IpAddr::V4(mask), IpAddr::V4(p)) => {
                same_ipv4_subnet_with_mask(local, mask, p)
            }
            (IpAddr::V6(local), IpAddr::V6(mask), IpAddr::V6(p)) => {
                same_ipv6_subnet_with_mask(local, mask, p)
            }
            _ => false,
        }
    }
}

/// Hardware port category reported by macOS `networksetup -listallhardwareports`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HardwarePortKind {
    /// Thunderbolt port or Thunderbolt Bridge.
    Thunderbolt,
    /// Wi-Fi / AirPort wireless interface.
    Wifi,
    /// Wired Ethernet / USB Ethernet interface.
    Ethernet,
    /// Other hardware port type (Bluetooth PAN, FireWire, etc.).
    Other,
}

/// macOS GPU / VM memory telemetry parsed from `sysctl`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostMemoryProbe {
    /// `iogpu.wired_limit_mb` (Apple Silicon GPU wired memory cap in MiB).
    pub iogpu_wired_limit_mb: Option<u64>,
    /// `vm.page_free_count` (currently free VM pages).
    pub vm_page_free_count: Option<u64>,
    /// `hw.pagesize` in bytes (16384 on Apple Silicon, 4096 on x86_64).
    pub page_size_bytes: Option<u64>,
}

impl HostMemoryProbe {
    /// Estimated free host memory in bytes (`vm_page_free_count * page_size_bytes`).
    pub fn free_memory_bytes(&self) -> Option<u64> {
        self.vm_page_free_count?.checked_mul(self.page_size_bytes?)
    }
}

/// Thunderbolt port / peer info parsed from `system_profiler SPThunderboltDataType`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThunderboltPortInfo {
    /// Port or connected device name.
    pub name: String,
    /// Reported link speed string (e.g. `"80 Gb/s"`, `"40 Gb/s"`), if available.
    pub link_speed: Option<String>,
    /// Domain UUID if reported.
    pub domain_uuid: Option<String>,
    /// True when an active peer or link is detected on this port.
    pub connected: bool,
}

/// RDMA device metadata parsed from `ibv_devinfo -v`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RdmaDeviceInfo {
    /// HCA name (e.g. `rdma_en2`, `mlx5_0`).
    pub device_name: String,
    /// Transport description (e.g. `InfiniBand`, `RoCE`, `iWARP`).
    pub transport: Option<String>,
    /// Port state (e.g. `PORT_ACTIVE`, `PORT_DOWN`).
    pub state: Option<String>,
    /// Active link speed if reported.
    pub active_speed: Option<String>,
    /// True if at least one port is `PORT_ACTIVE`.
    pub active: bool,
}

/// Snapshot of the local network fabric and host telemetry. Cheap to clone.
#[derive(Debug, Clone, Default)]
pub struct LocalFabric {
    interfaces: Vec<InterfaceInfo>,
    subnets: BTreeMap<String, Vec<SubnetAddr>>,
    memory: HostMemoryProbe,
    thunderbolt_ports: Vec<ThunderboltPortInfo>,
    rdma_devices: Vec<RdmaDeviceInfo>,
}

impl LocalFabric {
    /// Construct directly from a pre-classified interface list. Test-only
    /// hatch — production code should use [`probe_local_fabric`].
    #[cfg(test)]
    pub(crate) fn from_interfaces(interfaces: Vec<InterfaceInfo>) -> Self {
        let mut subnets = BTreeMap::new();
        for iface in &interfaces {
            let list: Vec<SubnetAddr> = iface
                .addrs
                .iter()
                .map(|&ip| SubnetAddr {
                    ip,
                    netmask: default_fallback_netmask(ip),
                })
                .collect();
            subnets.insert(iface.name.clone(), list);
        }
        Self {
            interfaces,
            subnets,
            memory: HostMemoryProbe::default(),
            thunderbolt_ports: Vec::new(),
            rdma_devices: Vec::new(),
        }
    }

    /// Construct directly from pre-classified interfaces and explicit subnet
    /// masks (for deterministic subnet/IPv6 tests).
    #[cfg(test)]
    pub(crate) fn from_interfaces_with_subnets(
        interfaces: Vec<InterfaceInfo>,
        subnets: BTreeMap<String, Vec<SubnetAddr>>,
    ) -> Self {
        Self {
            interfaces,
            subnets,
            memory: HostMemoryProbe::default(),
            thunderbolt_ports: Vec::new(),
            rdma_devices: Vec::new(),
        }
    }

    /// All interfaces, sorted with the most desirable kind (Thunderbolt) first.
    pub fn interfaces(&self) -> &[InterfaceInfo] {
        &self.interfaces
    }

    /// Real OS-reported `(ip, netmask)` bindings for `iface_name`.
    pub fn subnets_for(&self, iface_name: &str) -> &[SubnetAddr] {
        self.subnets
            .get(iface_name)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// All non-loopback IPv6 addresses, ordered best-fabric-first.
    pub fn ipv6_addrs(&self) -> Vec<(IpAddr, InterfaceKind)> {
        let mut out: Vec<(IpAddr, InterfaceKind)> = self
            .interfaces
            .iter()
            .filter(|i| i.kind != InterfaceKind::Loopback)
            .flat_map(|i| {
                i.addrs
                    .iter()
                    .copied()
                    .filter(|ip| ip.is_ipv6() && !ip.is_loopback())
                    .map(move |ip| (ip, i.kind))
            })
            .collect();
        out.sort_by_key(|(_, k)| std::cmp::Reverse(*k));
        out
    }

    /// Host GPU / VM memory telemetry probed from `sysctl`.
    pub fn memory_probe(&self) -> &HostMemoryProbe {
        &self.memory
    }

    /// Thunderbolt port / peer telemetry from `system_profiler SPThunderboltDataType`.
    pub fn thunderbolt_ports(&self) -> &[ThunderboltPortInfo] {
        &self.thunderbolt_ports
    }

    /// RDMA devices reported by `ibv_devinfo -v`.
    pub fn rdma_devices(&self) -> &[RdmaDeviceInfo] {
        &self.rdma_devices
    }

    /// True if at least one RDMA HCA has a port in `PORT_ACTIVE`.
    pub fn has_active_rdma(&self) -> bool {
        self.rdma_devices.iter().any(|d| d.active)
    }

    /// Classify a remote IP (IPv4 or IPv6) by checking which local interface's
    /// real OS subnet contains `peer`.
    pub fn classify_peer(&self, peer: &IpAddr) -> InterfaceKind {
        if peer.is_loopback() {
            return InterfaceKind::Loopback;
        }

        if is_link_local_ipv4(peer) {
            // Any local interface confirmed as Thunderbolt with a 169.254/16 IP wins.
            for iface in &self.interfaces {
                if iface.kind == InterfaceKind::Thunderbolt
                    && iface.addrs.iter().any(is_link_local_ipv4)
                {
                    return InterfaceKind::Thunderbolt;
                }
            }
            // Otherwise match against whichever local interface actually holds
            // a 169.254/16 subnet (e.g., DHCP-failed Wi-Fi or Ethernet).
            for iface in &self.interfaces {
                if self.interface_contains_peer(iface, peer) {
                    return iface.kind;
                }
            }
            return InterfaceKind::Ethernet;
        }

        // Exact subnet match using real OS netmasks (supports arbitrary IPv4
        // CIDR masks and IPv6 prefixes), ordered best-fabric-first.
        for iface in &self.interfaces {
            if self.interface_contains_peer(iface, peer) {
                return iface.kind;
            }
        }
        InterfaceKind::Unknown
    }

    fn interface_contains_peer(&self, iface: &InterfaceInfo, peer: &IpAddr) -> bool {
        if let Some(list) = self.subnets.get(&iface.name) {
            return list.iter().any(|s| s.contains(peer));
        }
        iface.addrs.iter().any(|&local| {
            SubnetAddr {
                ip: local,
                netmask: default_fallback_netmask(local),
            }
            .contains(peer)
        })
    }

    /// IPv4 addresses on Thunderbolt-classified interfaces, in interface order.
    /// Used by discovery to decide which addresses to advertise to peers.
    pub fn thunderbolt_addrs(&self) -> Vec<IpAddr> {
        self.interfaces
            .iter()
            .filter(|i| i.kind == InterfaceKind::Thunderbolt)
            .flat_map(|i| i.addrs.iter().copied())
            .filter(|ip| ip.is_ipv4())
            .collect()
    }

    /// All routable (non-loopback) IPv4 and IPv6 addresses, ordered
    /// best-fabric-first. The first entry is the one a peer should prefer when
    /// establishing a connection back.
    pub fn advertised_addrs(&self) -> Vec<(IpAddr, InterfaceKind)> {
        let mut out: Vec<(IpAddr, InterfaceKind)> = Vec::new();
        for iface in &self.interfaces {
            if iface.kind == InterfaceKind::Loopback {
                continue;
            }
            for ip in &iface.addrs {
                if ip.is_loopback() {
                    continue;
                }
                out.push((*ip, iface.kind));
            }
        }
        // Higher InterfaceKind first (Thunderbolt > Ethernet > Wifi > Unknown).
        out.sort_by_key(|(_, k)| std::cmp::Reverse(*k));
        out
    }

    /// True if at least one Thunderbolt-classified interface has a link-local IP.
    pub fn has_active_thunderbolt(&self) -> bool {
        self.interfaces
            .iter()
            .any(|i| i.kind == InterfaceKind::Thunderbolt && i.addrs.iter().any(is_link_local_ipv4))
    }
}

/// Probe the local fabric (NICs + real IPv4/IPv6 netmasks, macOS `sysctl`,
/// hardware port map, `SPThunderboltDataType`, and `ibv_devinfo -v` when
/// available). Every external probe uses a strict timeout and falls back
/// gracefully if absent or slow.
pub fn probe_local_fabric() -> LocalFabric {
    let raw = if_addrs::get_if_addrs().unwrap_or_default();

    // Collapse multi-address interfaces while preserving real IPv4 & IPv6 netmasks.
    let mut by_name: BTreeMap<String, Vec<SubnetAddr>> = BTreeMap::new();
    for ifa in raw {
        let subnet = match ifa.addr {
            if_addrs::IfAddr::V4(v4) => SubnetAddr {
                ip: IpAddr::V4(v4.ip),
                netmask: IpAddr::V4(v4.netmask),
            },
            if_addrs::IfAddr::V6(v6) => SubnetAddr {
                ip: IpAddr::V6(v6.ip),
                netmask: IpAddr::V6(v6.netmask),
            },
        };
        by_name.entry(ifa.name).or_default().push(subnet);
    }

    let hardware_ports = probe_hardware_ports();
    let memory = probe_host_memory();
    let thunderbolt_ports = probe_thunderbolt_ports();
    let rdma_devices = probe_rdma_devices();

    let mut interfaces: Vec<InterfaceInfo> = by_name
        .iter()
        .map(|(name, subs)| {
            let addrs: Vec<IpAddr> = subs.iter().map(|s| s.ip).collect();
            let (kind, link_speed) = classify_iface(
                name,
                &addrs,
                &hardware_ports,
                &rdma_devices,
                &thunderbolt_ports,
            );
            InterfaceInfo {
                name: name.clone(),
                addrs,
                kind,
                link_speed,
            }
        })
        .collect();

    // Best fabric first.
    interfaces.sort_by_key(|i| std::cmp::Reverse(i.kind));

    debug!(
        thunderbolt = interfaces
            .iter()
            .filter(|i| i.kind == InterfaceKind::Thunderbolt)
            .count(),
        ethernet = interfaces
            .iter()
            .filter(|i| i.kind == InterfaceKind::Ethernet)
            .count(),
        wifi = interfaces
            .iter()
            .filter(|i| i.kind == InterfaceKind::Wifi)
            .count(),
        rdma_devices = rdma_devices.len(),
        tb_ports = thunderbolt_ports.len(),
        wired_limit_mb = ?memory.iogpu_wired_limit_mb,
        page_free_count = ?memory.vm_page_free_count,
        "local fabric probe complete"
    );

    LocalFabric {
        interfaces,
        subnets: by_name,
        memory,
        thunderbolt_ports,
        rdma_devices,
    }
}

/// Classify a network interface using BSD naming, OS hardware-port mapping,
/// RDMA devices, and Thunderbolt topology — never misclassifying a DHCP-failed
/// `169.254/16` Wi-Fi interface as Thunderbolt.
pub fn classify_iface(
    name: &str,
    addrs: &[IpAddr],
    hardware_ports: &BTreeMap<String, HardwarePortKind>,
    rdma_devices: &[RdmaDeviceInfo],
    tb_ports: &[ThunderboltPortInfo],
) -> (InterfaceKind, Option<String>) {
    let lower = name.to_ascii_lowercase();

    if lower == "lo0" || lower == "lo" {
        return (InterfaceKind::Loopback, None);
    }

    let tb_speed = || {
        tb_ports
            .iter()
            .find(|p| p.connected && p.link_speed.is_some())
            .or_else(|| tb_ports.iter().find(|p| p.link_speed.is_some()))
            .and_then(|p| p.link_speed.clone())
    };

    // macOS Thunderbolt RDMA virtual device (e.g. `rdma_en2`).
    if lower.starts_with("rdma_") {
        let speed = rdma_devices
            .iter()
            .find(|d| d.device_name.eq_ignore_ascii_case(name))
            .and_then(|d| d.active_speed.clone())
            .or_else(tb_speed);
        return (InterfaceKind::Thunderbolt, speed);
    }

    // Wireless-only BSD names are ALWAYS Wi-Fi, even with a 169.254/16 IP.
    if lower.starts_with("awdl")
        || lower.starts_with("llw")
        || lower.starts_with("wl")
        || lower.starts_with("wifi")
    {
        return (InterfaceKind::Wifi, None);
    }

    // Authoritative OS hardware-port mapping from `networksetup -listallhardwareports`:
    // prevents DHCP-failed 169.254/16 Wi-Fi (`en0`) or wired Ethernet from
    // being misclassified as Thunderbolt.
    if let Some(&port_kind) = hardware_ports.get(name) {
        return match port_kind {
            HardwarePortKind::Thunderbolt => (InterfaceKind::Thunderbolt, tb_speed()),
            HardwarePortKind::Wifi => (InterfaceKind::Wifi, None),
            HardwarePortKind::Ethernet => (InterfaceKind::Ethernet, None),
            HardwarePortKind::Other => (InterfaceKind::Unknown, None),
        };
    }

    // `bridgeN` is macOS Thunderbolt Bridge convention when not overridden.
    if lower.starts_with("bridge") {
        return (InterfaceKind::Thunderbolt, tb_speed());
    }

    // Bare `enN` without an explicit hardware-port entry: only promote to
    // Thunderbolt if backed by a matching `rdma_enN` device OR if an active
    // Thunderbolt link is confirmed AND `enN` is not primary `en0` AND it
    // holds a 169.254/16 link-local IP. A DHCP-failed `en0` (built-in Wi-Fi)
    // or unconfirmed `enN` is never promoted to Thunderbolt.
    if lower.starts_with("en") {
        let rdma_name = format!("rdma_{lower}");
        if let Some(rdma) = rdma_devices
            .iter()
            .find(|d| d.device_name.eq_ignore_ascii_case(&rdma_name))
        {
            return (
                InterfaceKind::Thunderbolt,
                rdma.active_speed.clone().or_else(tb_speed),
            );
        }
        let has_connected_tb = tb_ports.iter().any(|p| p.connected);
        if lower != "en0" && has_connected_tb && addrs.iter().any(is_link_local_ipv4) {
            return (InterfaceKind::Thunderbolt, tb_speed());
        }
        return (InterfaceKind::Ethernet, None);
    }

    if lower.starts_with("eth") || lower.starts_with("usb") || lower.starts_with("ax") {
        return (InterfaceKind::Ethernet, None);
    }

    (InterfaceKind::Unknown, None)
}

/// Real IPv4 subnet membership check using an explicit `netmask`.
pub fn same_ipv4_subnet_with_mask(local: Ipv4Addr, netmask: Ipv4Addr, peer: Ipv4Addr) -> bool {
    let mask = u32::from(netmask);
    if mask == 0 {
        return false;
    }
    (u32::from(local) & mask) == (u32::from(peer) & mask)
}

/// Real IPv6 subnet membership check using an explicit `netmask`.
pub fn same_ipv6_subnet_with_mask(local: Ipv6Addr, netmask: Ipv6Addr, peer: Ipv6Addr) -> bool {
    let mask = u128::from(netmask);
    if mask == 0 {
        return false;
    }
    (u128::from(local) & mask) == (u128::from(peer) & mask)
}

fn default_fallback_netmask(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V4(v4) => {
            let octets = v4.octets();
            if octets[0] == 169 && octets[1] == 254 {
                IpAddr::V4(Ipv4Addr::new(255, 255, 0, 0))
            } else {
                IpAddr::V4(Ipv4Addr::new(255, 255, 255, 0))
            }
        }
        IpAddr::V6(_) => IpAddr::V6(Ipv6Addr::new(0xffff, 0xffff, 0xffff, 0xffff, 0, 0, 0, 0)),
    }
}

// ---------------------------------------------------------------------------
// Pure parsers for OS probe outputs (deterministic & unit-testable)
// ---------------------------------------------------------------------------

/// Parse `sysctl` output lines (`key: value` or `key = value`) for
/// `iogpu.wired_limit_mb`, `vm.page_free_count`, and `hw.pagesize`.
pub fn parse_sysctl_output(stdout: &str) -> HostMemoryProbe {
    let mut probe = HostMemoryProbe::default();
    for line in stdout.lines() {
        let trimmed = line.trim();
        let Some((key, val_str)) = trimmed.split_once(':').or_else(|| trimmed.split_once('='))
        else {
            continue;
        };
        let key = key.trim();
        let Ok(val) = val_str.trim().parse::<u64>() else {
            continue;
        };
        match key {
            "iogpu.wired_limit_mb" => probe.iogpu_wired_limit_mb = Some(val),
            "vm.page_free_count" => probe.vm_page_free_count = Some(val),
            "hw.pagesize" => probe.page_size_bytes = Some(val),
            _ => {}
        }
    }
    probe
}

/// Parse `networksetup -listallhardwareports` into a `device -> HardwarePortKind` map.
pub fn parse_hardware_ports(stdout: &str) -> BTreeMap<String, HardwarePortKind> {
    let mut map = BTreeMap::new();
    let mut current_port: Option<HardwarePortKind> = None;

    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            current_port = None;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("Hardware Port:") {
            let port_lower = rest.trim().to_ascii_lowercase();
            current_port = Some(if port_lower.contains("thunderbolt") {
                HardwarePortKind::Thunderbolt
            } else if port_lower.contains("wi-fi")
                || port_lower.contains("wifi")
                || port_lower.contains("airport")
            {
                HardwarePortKind::Wifi
            } else if port_lower.contains("ethernet")
                || port_lower.contains("lan")
                || port_lower.contains("usb")
            {
                HardwarePortKind::Ethernet
            } else {
                HardwarePortKind::Other
            });
        } else if let Some(rest) = trimmed.strip_prefix("Device:") {
            let dev = rest.trim();
            if let (false, Some(kind)) = (dev.is_empty(), current_port) {
                map.insert(dev.to_string(), kind);
            }
        }
    }
    map
}

/// Parse `system_profiler SPThunderboltDataType -json` output into a flat list
/// of Thunderbolt buses and connected peers.
pub fn parse_thunderbolt_profiler_json(json_str: &str) -> Vec<ThunderboltPortInfo> {
    let Ok(root) = serde_json::from_str::<serde_json::Value>(json_str) else {
        return Vec::new();
    };
    let Some(items) = root.get("SPThunderboltDataType").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in items {
        collect_tb_nodes(item, false, &mut out);
    }
    out
}

fn collect_tb_nodes(
    node: &serde_json::Value,
    is_child_device: bool,
    out: &mut Vec<ThunderboltPortInfo>,
) {
    let Some(obj) = node.as_object() else {
        return;
    };
    let name = obj
        .get("device_name_key")
        .or_else(|| obj.get("_name"))
        .and_then(|v| v.as_str())
        .unwrap_or("thunderbolt")
        .to_string();

    let domain_uuid = obj
        .get("domain_uuid_key")
        .and_then(|v| v.as_str())
        .map(ToOwned::to_owned);

    let speed_raw = obj
        .get("current_speed_key")
        .or_else(|| {
            obj.get("receptacle_1_tag")
                .and_then(|r| r.get("current_speed_key"))
        })
        .or_else(|| obj.get("switch_speed_key"))
        .or_else(|| obj.get("link_speed"))
        .and_then(|v| v.as_str());

    let link_speed = speed_raw
        .map(str::trim)
        .filter(|s| {
            let lower = s.to_ascii_lowercase();
            !lower.is_empty()
                && !lower.contains("no device")
                && !lower.contains("no_device")
                && lower != "inactive"
        })
        .map(ToOwned::to_owned);

    let status_connected = obj
        .get("receptacle_1_tag")
        .and_then(|r| r.get("receptacle_status_key"))
        .and_then(|v| v.as_str())
        .is_some_and(|s| {
            let lower = s.to_ascii_lowercase();
            lower.contains("connected")
                && !lower.contains("no_device")
                && !lower.contains("no device")
                && !lower.contains("unconnected")
                && !lower.contains("disconnected")
                && !lower.contains("not_connected")
                && !lower.contains("not connected")
        });

    let child_items = obj.get("_items").and_then(|v| v.as_array());
    let has_children = child_items.is_some_and(|c| !c.is_empty());
    let connected = is_child_device || status_connected || has_children || link_speed.is_some();

    out.push(ThunderboltPortInfo {
        name,
        link_speed,
        domain_uuid,
        connected,
    });

    if let Some(children) = child_items {
        for child in children {
            collect_tb_nodes(child, true, out);
        }
    }
}

/// Parse `ibv_devinfo -v` output into a list of RDMA HCAs.
pub fn parse_ibv_devinfo(stdout: &str) -> Vec<RdmaDeviceInfo> {
    let mut devices: Vec<RdmaDeviceInfo> = Vec::new();
    let mut current: Option<RdmaDeviceInfo> = None;

    for line in stdout.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("hca_id:") {
            if let Some(prev) = current.take() {
                devices.push(prev);
            }
            let dev_name = rest.trim();
            if !dev_name.is_empty() {
                current = Some(RdmaDeviceInfo {
                    device_name: dev_name.to_string(),
                    ..RdmaDeviceInfo::default()
                });
            }
            continue;
        }
        let Some(dev) = current.as_mut() else {
            continue;
        };
        if let Some(rest) = trimmed.strip_prefix("transport:") {
            let val = rest.trim();
            if !val.is_empty() {
                dev.transport = Some(val.to_string());
            }
        } else if let Some(rest) = trimmed.strip_prefix("state:") {
            let val = rest.trim();
            if !val.is_empty() {
                if val.contains("PORT_ACTIVE") {
                    dev.active = true;
                }
                if dev.state.is_none() || val.contains("PORT_ACTIVE") {
                    dev.state = Some(val.to_string());
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("active_speed:") {
            let val = rest.trim();
            if !val.is_empty() && (dev.active_speed.is_none() || dev.active) {
                dev.active_speed = Some(val.to_string());
            }
        }
    }
    if let Some(last) = current {
        devices.push(last);
    }
    devices
}

// ---------------------------------------------------------------------------
// Subprocess probes with bounded timeouts and graceful fallbacks
// ---------------------------------------------------------------------------

fn run_command_with_timeout(
    program: &str,
    args: &[&str],
    timeout: Duration,
    allow_nonzero_with_stdout: bool,
) -> Option<String> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    let mut stdout_pipe = child.stdout.take()?;
    let reader = std::thread::spawn(move || {
        let mut buf = String::new();
        let _ = stdout_pipe.read_to_string(&mut buf);
        buf
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };

    let output = reader.join().unwrap_or_default();
    let status = status?;
    if status.success() || (allow_nonzero_with_stdout && !output.trim().is_empty()) {
        Some(output)
    } else {
        None
    }
}

#[cfg(target_os = "macos")]
fn probe_host_memory() -> HostMemoryProbe {
    run_command_with_timeout(
        "sysctl",
        &["iogpu.wired_limit_mb", "vm.page_free_count", "hw.pagesize"],
        Duration::from_millis(500),
        true,
    )
    .map(|out| parse_sysctl_output(&out))
    .unwrap_or_default()
}

#[cfg(not(target_os = "macos"))]
fn probe_host_memory() -> HostMemoryProbe {
    HostMemoryProbe::default()
}

#[cfg(target_os = "macos")]
fn probe_hardware_ports() -> BTreeMap<String, HardwarePortKind> {
    run_command_with_timeout(
        "networksetup",
        &["-listallhardwareports"],
        Duration::from_millis(500),
        false,
    )
    .map(|out| parse_hardware_ports(&out))
    .unwrap_or_default()
}

#[cfg(not(target_os = "macos"))]
fn probe_hardware_ports() -> BTreeMap<String, HardwarePortKind> {
    BTreeMap::new()
}

#[cfg(target_os = "macos")]
fn probe_thunderbolt_ports() -> Vec<ThunderboltPortInfo> {
    run_command_with_timeout(
        "system_profiler",
        &["SPThunderboltDataType", "-json"],
        Duration::from_secs(2),
        false,
    )
    .map(|out| parse_thunderbolt_profiler_json(&out))
    .unwrap_or_default()
}

#[cfg(not(target_os = "macos"))]
fn probe_thunderbolt_ports() -> Vec<ThunderboltPortInfo> {
    Vec::new()
}

fn probe_rdma_devices() -> Vec<RdmaDeviceInfo> {
    run_command_with_timeout("ibv_devinfo", &["-v"], Duration::from_millis(500), false)
        .map(|out| parse_ibv_devinfo(&out))
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_ports() -> BTreeMap<String, HardwarePortKind> {
        BTreeMap::new()
    }

    #[test]
    fn classify_loopback() {
        assert_eq!(
            classify_iface(
                "lo0",
                &[IpAddr::V4(Ipv4Addr::LOCALHOST)],
                &empty_ports(),
                &[],
                &[]
            )
            .0,
            InterfaceKind::Loopback
        );
    }

    #[test]
    fn classify_bridge_is_thunderbolt() {
        assert_eq!(
            classify_iface(
                "bridge0",
                &[IpAddr::V4(Ipv4Addr::new(169, 254, 1, 5))],
                &empty_ports(),
                &[],
                &[]
            )
            .0,
            InterfaceKind::Thunderbolt
        );
    }

    #[test]
    fn dhcp_failed_wifi_169_254_is_not_misclassified_as_thunderbolt() {
        let link_local = [IpAddr::V4(Ipv4Addr::new(169, 254, 42, 7))];

        // 1. Hardware port explicitly identifies en0 as Wi-Fi -> MUST stay Wifi.
        let ports = parse_hardware_ports(
            "Hardware Port: Wi-Fi\nDevice: en0\nEthernet Address: aa:bb:cc:dd:ee:ff\n\n\
             Hardware Port: Thunderbolt 1\nDevice: en2\nEthernet Address: 11:22:33:44:55:66\n",
        );
        assert_eq!(
            classify_iface("en0", &link_local, &ports, &[], &[]).0,
            InterfaceKind::Wifi
        );
        // Confirmed Thunderbolt port `en2` IS classified as Thunderbolt.
        assert_eq!(
            classify_iface("en2", &link_local, &ports, &[], &[]).0,
            InterfaceKind::Thunderbolt
        );

        // 2. Even without networksetup output, primary `en0` or wireless names
        // with 169.254/16 MUST NEVER be promoted to Thunderbolt.
        assert_ne!(
            classify_iface("en0", &link_local, &empty_ports(), &[], &[]).0,
            InterfaceKind::Thunderbolt
        );
        assert_eq!(
            classify_iface("wlan0", &link_local, &empty_ports(), &[], &[]).0,
            InterfaceKind::Wifi
        );
        assert_eq!(
            classify_iface("awdl0", &link_local, &empty_ports(), &[], &[]).0,
            InterfaceKind::Wifi
        );

        // 3. Unconfirmed `en6` with 169.254/16 and NO active TB link stays Ethernet.
        assert_eq!(
            classify_iface("en6", &link_local, &empty_ports(), &[], &[]).0,
            InterfaceKind::Ethernet
        );

        // 4. `en6` with 169.254/16 + confirmed active TB peer promotes to Thunderbolt
        // and carries the TB link speed.
        let active_tb = vec![ThunderboltPortInfo {
            name: "Thunderbolt Bus 0".to_string(),
            link_speed: Some("80 Gb/s".to_string()),
            domain_uuid: None,
            connected: true,
        }];
        let (kind, speed) = classify_iface("en6", &link_local, &empty_ports(), &[], &active_tb);
        assert_eq!(kind, InterfaceKind::Thunderbolt);
        assert_eq!(speed.as_deref(), Some("80 Gb/s"));
    }

    #[test]
    fn classify_en_with_lan_ip_is_ethernet() {
        assert_eq!(
            classify_iface(
                "en0",
                &[IpAddr::V4(Ipv4Addr::new(192, 168, 1, 5))],
                &empty_ports(),
                &[],
                &[]
            )
            .0,
            InterfaceKind::Ethernet
        );
    }

    #[test]
    fn real_ipv4_and_ipv6_subnet_masks_are_respected() {
        // IPv4 /22 mask (255.255.252.0): 10.20.0.5 and 10.20.3.200 share a subnet,
        // whereas 10.20.4.1 is outside (hardcoded /24 would fail 10.20.3.200!).
        let v4_sub = SubnetAddr {
            ip: IpAddr::V4(Ipv4Addr::new(10, 20, 0, 5)),
            netmask: IpAddr::V4(Ipv4Addr::new(255, 255, 252, 0)),
        };
        assert_eq!(v4_sub.prefix_len(), 22);
        assert!(v4_sub.contains(&IpAddr::V4(Ipv4Addr::new(10, 20, 3, 200))));
        assert!(!v4_sub.contains(&IpAddr::V4(Ipv4Addr::new(10, 20, 4, 1))));

        // IPv4 /26 mask (255.255.255.192): 192.168.1.10 and 192.168.1.100 are in
        // DIFFERENT /26 subnets (hardcoded /24 would falsely match!).
        let v4_narrow = SubnetAddr {
            ip: IpAddr::V4(Ipv4Addr::new(192, 168, 1, 10)),
            netmask: IpAddr::V4(Ipv4Addr::new(255, 255, 255, 192)),
        };
        assert_eq!(v4_narrow.prefix_len(), 26);
        assert!(v4_narrow.contains(&IpAddr::V4(Ipv4Addr::new(192, 168, 1, 62))));
        assert!(!v4_narrow.contains(&IpAddr::V4(Ipv4Addr::new(192, 168, 1, 100))));

        // IPv6 /64 subnet match.
        let v6_local: Ipv6Addr = "fd00:1234:5678:9abc::1".parse().unwrap();
        let v6_mask: Ipv6Addr = "ffff:ffff:ffff:ffff::".parse().unwrap();
        let v6_sub = SubnetAddr {
            ip: IpAddr::V6(v6_local),
            netmask: IpAddr::V6(v6_mask),
        };
        assert_eq!(v6_sub.prefix_len(), 64);
        assert!(v6_sub.contains(&IpAddr::V6("fd00:1234:5678:9abc::beef".parse().unwrap())));
        assert!(!v6_sub.contains(&IpAddr::V6("fd00:1234:5678:9abd::1".parse().unwrap())));

        // End-to-end `LocalFabric::classify_peer` using real IPv4 /22 + IPv6 /64 masks.
        let mut subnets = BTreeMap::new();
        subnets.insert("en1".to_string(), vec![v4_sub, v6_sub]);
        let fabric = LocalFabric::from_interfaces_with_subnets(
            vec![InterfaceInfo {
                name: "en1".to_string(),
                addrs: vec![v4_sub.ip, v6_sub.ip],
                kind: InterfaceKind::Ethernet,
                link_speed: None,
            }],
            subnets,
        );
        assert_eq!(
            fabric.classify_peer(&IpAddr::V4(Ipv4Addr::new(10, 20, 3, 200))),
            InterfaceKind::Ethernet
        );
        assert_eq!(
            fabric.classify_peer(&IpAddr::V4(Ipv4Addr::new(10, 20, 4, 1))),
            InterfaceKind::Unknown
        );
        assert_eq!(
            fabric.classify_peer(&IpAddr::V6("fd00:1234:5678:9abc::42".parse().unwrap())),
            InterfaceKind::Ethernet
        );
        assert_eq!(fabric.ipv6_addrs().len(), 1);
    }

    #[test]
    fn parsers_handle_sysctl_thunderbolt_json_and_ibv_devinfo() {
        let sysctl = "\
            iogpu.wired_limit_mb: 106496\n\
            vm.page_free_count: 524288\n\
            hw.pagesize: 16384\n";
        let mem = parse_sysctl_output(sysctl);
        assert_eq!(mem.iogpu_wired_limit_mb, Some(106_496));
        assert_eq!(mem.vm_page_free_count, Some(524_288));
        assert_eq!(mem.page_size_bytes, Some(16_384));
        assert_eq!(mem.free_memory_bytes(), Some(524_288 * 16_384));

        let tb_json = r#"{
            "SPThunderboltDataType": [
                {
                    "_name": "Thunderbolt Bus 0",
                    "domain_uuid_key": "1111-2222",
                    "receptacle_1_tag": {
                        "receptacle_status_key": "receptacle_connected",
                        "current_speed_key": "80 Gb/s"
                    },
                    "_items": [
                        {
                            "_name": "Mac Studio",
                            "device_name_key": "Mac Studio Peer",
                            "current_speed_key": "80 Gb/s"
                        }
                    ]
                },
                {
                    "_name": "Thunderbolt Bus 1",
                    "receptacle_1_tag": {
                        "receptacle_status_key": "receptacle_no_devices_connected",
                        "current_speed_key": "No device connected"
                    }
                }
            ]
        }"#;
        let tb = parse_thunderbolt_profiler_json(tb_json);
        assert_eq!(tb.len(), 3);
        assert!(tb[0].connected);
        assert_eq!(tb[0].link_speed.as_deref(), Some("80 Gb/s"));
        assert_eq!(tb[1].name, "Mac Studio Peer");
        assert!(tb[1].connected);
        assert!(!tb[2].connected);
        assert_eq!(tb[2].link_speed, None);

        let ibv = "\
hca_id:\trdma_en2
\ttransport:\t\t\tInfiniBand (0)
\tport:\t1
\t\tstate:\t\t\tPORT_ACTIVE (4)
\t\tactive_speed:\t\t80.0 Gbps (16)
hca_id:\trdma_en3
\ttransport:\t\t\tInfiniBand (0)
\tport:\t1
\t\tstate:\t\t\tPORT_DOWN (1)
";
        let devs = parse_ibv_devinfo(ibv);
        assert_eq!(devs.len(), 2);
        assert_eq!(devs[0].device_name, "rdma_en2");
        assert!(devs[0].active);
        assert_eq!(devs[0].active_speed.as_deref(), Some("80.0 Gbps (16)"));
        assert_eq!(devs[1].device_name, "rdma_en3");
        assert!(!devs[1].active);
    }

    #[test]
    fn classify_peer_link_local_with_tb_iface() {
        let fabric = LocalFabric::from_interfaces(vec![InterfaceInfo {
            name: "bridge0".to_string(),
            addrs: vec![IpAddr::V4(Ipv4Addr::new(169, 254, 1, 1))],
            kind: InterfaceKind::Thunderbolt,
            link_speed: None,
        }]);
        let peer = IpAddr::V4(Ipv4Addr::new(169, 254, 1, 5));
        assert_eq!(fabric.classify_peer(&peer), InterfaceKind::Thunderbolt);
    }

    #[test]
    fn classify_peer_same_subnet_ethernet() {
        let fabric = LocalFabric::from_interfaces(vec![InterfaceInfo {
            name: "en0".to_string(),
            addrs: vec![IpAddr::V4(Ipv4Addr::new(192, 168, 1, 10))],
            kind: InterfaceKind::Ethernet,
            link_speed: None,
        }]);
        let peer = IpAddr::V4(Ipv4Addr::new(192, 168, 1, 200));
        assert_eq!(fabric.classify_peer(&peer), InterfaceKind::Ethernet);
    }

    #[test]
    fn advertised_addrs_orders_by_fabric_quality() {
        let fabric = LocalFabric::from_interfaces(vec![
            InterfaceInfo {
                name: "en0".to_string(),
                addrs: vec![IpAddr::V4(Ipv4Addr::new(192, 168, 1, 10))],
                kind: InterfaceKind::Ethernet,
                link_speed: None,
            },
            InterfaceInfo {
                name: "bridge0".to_string(),
                addrs: vec![IpAddr::V4(Ipv4Addr::new(169, 254, 1, 1))],
                kind: InterfaceKind::Thunderbolt,
                link_speed: None,
            },
        ]);
        let advertised = fabric.advertised_addrs();
        assert_eq!(advertised[0].1, InterfaceKind::Thunderbolt);
        assert_eq!(advertised[1].1, InterfaceKind::Ethernet);
    }

    #[test]
    fn probe_runs_without_panicking() {
        let fabric = probe_local_fabric();
        // Loopback is always present.
        assert!(
            fabric
                .interfaces()
                .iter()
                .any(|i| i.kind == InterfaceKind::Loopback)
        );
    }
}
