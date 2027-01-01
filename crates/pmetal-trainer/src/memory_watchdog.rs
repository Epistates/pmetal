//! Background macOS memory-pressure and swap-growth watchdog.
//!
//! Unified memory on Apple Silicon turns memory exhaustion into silent swap
//! thrashing before an allocation fails. A dedicated polling thread observes
//! system swap usage, kernel VM pressure level, and boot-volume free space
//! without touching any tensor or Metal state, setting a shared stop flag when
//! a threshold is breached so training halts cleanly at the next step boundary.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde::{Deserialize, Serialize};

/// Reference unified memory size (16 GiB) used for proportional scaling.
pub const REFERENCE_MEMORY_BYTES: u64 = 16 * (1u64 << 30);

/// Swap growth warning threshold on the 16 GiB reference machine (250 MB).
pub const DEFAULT_SWAP_SPILL_REF_BYTES: u64 = 250_000_000;

/// Boot-volume free-space floor enforced on every Mac (3 GiB).
pub const DEFAULT_BOOT_FREE_FLOOR_BYTES: u64 = 3 * (1u64 << 30);

/// Default polling interval for the background watchdog thread.
pub const DEFAULT_POLL_INTERVAL: Duration = Duration::from_secs(5);

/// `kern.memorystatus_vm_pressure_level` values on macOS.
pub const PRESSURE_NORMAL: u32 = 1;
pub const PRESSURE_WARNING: u32 = 2;
pub const PRESSURE_CRITICAL: u32 = 4;

/// macOS writable data volume path where swap files reside (`/` is sealed).
pub const BOOT_DATA_VOLUME: &str = "/System/Volumes/Data";

/// Configuration for [`MemoryWatchdog`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryWatchdogConfig {
    /// Enable active monitoring and tripping. When `false`, no monitor trips.
    pub enabled: bool,
    /// Interval between system memory probes.
    pub poll_interval: Duration,
    /// Swap growth above which throughput/memory readings are considered spilled.
    pub swap_spill_bytes: u64,
    /// Swap growth above which the watchdog trips (`1/8` physical RAM, 2 GiB on 16 GiB).
    pub swap_stop_bytes: u64,
    /// Minimum free bytes required on the boot data volume (default 3 GiB).
    pub boot_free_floor_bytes: u64,
    /// Trip immediately when `kern.memorystatus_vm_pressure_level >= 4` (critical).
    pub stop_on_critical_pressure: bool,
}

impl MemoryWatchdogConfig {
    /// Derive thresholds scaled to `physical_memory_bytes` (with 16 GiB as the reference).
    pub fn for_physical_memory(physical_memory_bytes: u64) -> Self {
        let mem = physical_memory_bytes.max(1);
        let swap_spill_bytes = scale_share(DEFAULT_SWAP_SPILL_REF_BYTES, mem);
        let swap_stop_bytes = mem / 8;
        Self {
            enabled: true,
            poll_interval: DEFAULT_POLL_INTERVAL,
            swap_spill_bytes,
            swap_stop_bytes,
            boot_free_floor_bytes: DEFAULT_BOOT_FREE_FLOOR_BYTES,
            stop_on_critical_pressure: true,
        }
    }

    /// Detect physical unified memory for the current host, falling back to 16 GiB.
    pub fn for_current_host() -> Self {
        let mem = pmetal_runtime::memory::get_system_memory().unwrap_or(REFERENCE_MEMORY_BYTES);
        Self::for_physical_memory(mem)
    }
}

impl Default for MemoryWatchdogConfig {
    fn default() -> Self {
        Self::for_current_host()
    }
}

fn scale_share(reference_bytes: u64, memory_bytes: u64) -> u64 {
    if memory_bytes == REFERENCE_MEMORY_BYTES {
        return reference_bytes;
    }
    let num = (reference_bytes as u128).saturating_mul(memory_bytes as u128);
    let rounded =
        num.saturating_add((REFERENCE_MEMORY_BYTES as u128) / 2) / (REFERENCE_MEMORY_BYTES as u128);
    u64::try_from(rounded).unwrap_or(u64::MAX)
}

/// Snapshot returned by a single [`SystemMemoryProbe`] poll.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemMemorySample {
    /// Current system swap usage in bytes (`vm.swapusage`).
    pub swap_used_bytes: u64,
    /// Kernel VM pressure level (`1` normal, `2` warning, `4` critical).
    pub pressure_level: u32,
    /// Available bytes on the boot data volume (`statvfs("/System/Volumes/Data")`).
    pub boot_free_bytes: u64,
}

/// Injectable probe trait for deterministic watchdog testing without real swap pressure.
pub trait SystemMemoryProbe: Send + Sync + 'static {
    /// Sample host swap usage, pressure level, and boot disk free bytes.
    fn sample(&self) -> Option<SystemMemorySample>;
}

/// Production macOS probe reading `sysctl` and `statvfs("/System/Volumes/Data")`.
#[derive(Debug, Default, Clone, Copy)]
pub struct MacOsMemoryProbe;

impl MacOsMemoryProbe {
    fn read_sysctl(key: &str) -> Option<String> {
        let output = std::process::Command::new("/usr/sbin/sysctl")
            .args(["-n", key])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        String::from_utf8(output.stdout).ok()
    }

    fn read_boot_free_bytes() -> Option<u64> {
        let primary = Path::new(BOOT_DATA_VOLUME);
        let target = if primary.exists() {
            primary
        } else {
            Path::new("/")
        };
        let stat = rustix::fs::statvfs(target).ok()?;
        Some(stat.f_bavail.saturating_mul(stat.f_frsize))
    }
}

impl SystemMemoryProbe for MacOsMemoryProbe {
    fn sample(&self) -> Option<SystemMemorySample> {
        #[cfg(target_os = "macos")]
        {
            let swap_raw = Self::read_sysctl("vm.swapusage")?;
            let swap_used_bytes = parse_sysctl_swap_used(&swap_raw)?;
            let pressure_level = Self::read_sysctl("kern.memorystatus_vm_pressure_level")
                .and_then(|s| s.trim().parse::<u32>().ok())
                .unwrap_or(PRESSURE_NORMAL);
            let boot_free_bytes = Self::read_boot_free_bytes()?;
            Some(SystemMemorySample {
                swap_used_bytes,
                pressure_level,
                boot_free_bytes,
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            None
        }
    }
}

/// Parse the `used = <value><unit>` field from `sysctl -n vm.swapusage`.
pub fn parse_sysctl_swap_used(output: &str) -> Option<u64> {
    let after_used = output.split("used =").nth(1)?;
    let token = after_used.split_whitespace().next()?;
    let trimmed = token.trim_end_matches(',');
    let (num_str, mult): (&str, f64) = match trimmed.as_bytes().last().copied() {
        Some(b'B' | b'b') => (&trimmed[..trimmed.len() - 1], 1.0),
        Some(b'K' | b'k') => (&trimmed[..trimmed.len() - 1], 1024.0),
        Some(b'M' | b'm') => (&trimmed[..trimmed.len() - 1], 1024.0 * 1024.0),
        Some(b'G' | b'g') => (&trimmed[..trimmed.len() - 1], 1024.0 * 1024.0 * 1024.0),
        Some(b'T' | b't') => (
            &trimmed[..trimmed.len() - 1],
            1024.0 * 1024.0 * 1024.0 * 1024.0,
        ),
        Some(b'0'..=b'9' | b'.') => (trimmed, 1.0),
        _ => return None,
    };
    let val: f64 = num_str.parse().ok()?;
    if !val.is_finite() || val < 0.0 {
        return None;
    }
    let bytes = val * mult;
    if bytes >= u64::MAX as f64 {
        return Some(u64::MAX);
    }
    Some(bytes.round() as u64)
}

/// Diagnostic payload recorded when [`MemoryWatchdog`] trips.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchdogTrip {
    /// Observed swap growth above the baseline recorded when the watchdog started.
    pub swap_delta_bytes: u64,
    /// Kernel VM pressure level observed at trip time.
    pub pressure_level: u32,
    /// Boot data volume free space observed at trip time.
    pub boot_free_bytes: u64,
    /// Human-readable explanation of which guard fired.
    pub reason: String,
}

/// Evaluate a single memory sample against `config` and baseline `swap_start_bytes`.
fn evaluate_sample(
    config: &MemoryWatchdogConfig,
    swap_delta_bytes: u64,
    sample: SystemMemorySample,
) -> Option<WatchdogTrip> {
    if !config.enabled {
        return None;
    }
    if config.stop_on_critical_pressure && sample.pressure_level >= PRESSURE_CRITICAL {
        return Some(WatchdogTrip {
            swap_delta_bytes,
            pressure_level: sample.pressure_level,
            boot_free_bytes: sample.boot_free_bytes,
            reason: format!(
                "critical VM memory pressure (level={})",
                sample.pressure_level
            ),
        });
    }
    if swap_delta_bytes > config.swap_stop_bytes {
        return Some(WatchdogTrip {
            swap_delta_bytes,
            pressure_level: sample.pressure_level,
            boot_free_bytes: sample.boot_free_bytes,
            reason: format!(
                "swap grew by {:.2} GiB (limit {:.2} GiB)",
                swap_delta_bytes as f64 / (1u64 << 30) as f64,
                config.swap_stop_bytes as f64 / (1u64 << 30) as f64
            ),
        });
    }
    if sample.boot_free_bytes < config.boot_free_floor_bytes {
        return Some(WatchdogTrip {
            swap_delta_bytes,
            pressure_level: sample.pressure_level,
            boot_free_bytes: sample.boot_free_bytes,
            reason: format!(
                "boot data volume free space fell to {:.2} GiB (floor {:.2} GiB)",
                sample.boot_free_bytes as f64 / (1u64 << 30) as f64,
                config.boot_free_floor_bytes as f64 / (1u64 << 30) as f64
            ),
        });
    }
    None
}

/// Background polling watchdog that sets a shared atomic stop flag without
/// touching any tensor or GPU state. Stops and joins cleanly on [`Drop`].
pub struct MemoryWatchdog {
    config: MemoryWatchdogConfig,
    stop_flag: Arc<AtomicBool>,
    trip: Arc<Mutex<Option<WatchdogTrip>>>,
    swap_start_bytes: u64,
    swap_peak_bytes: Arc<AtomicU64>,
    shutdown: Arc<(Mutex<bool>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

impl MemoryWatchdog {
    /// Start a watchdog polling the live macOS host via [`MacOsMemoryProbe`].
    pub fn start(config: MemoryWatchdogConfig) -> Self {
        Self::start_with_probe(config, Arc::new(MacOsMemoryProbe))
    }

    /// Start a watchdog backed by an injected [`SystemMemoryProbe`].
    pub fn start_with_probe(
        config: MemoryWatchdogConfig,
        probe: Arc<dyn SystemMemoryProbe>,
    ) -> Self {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let trip = Arc::new(Mutex::new(None));
        let initial_sample = if config.enabled { probe.sample() } else { None };
        let swap_start_bytes = initial_sample.map_or(0, |s| s.swap_used_bytes);
        let swap_peak_bytes = Arc::new(AtomicU64::new(swap_start_bytes));
        let shutdown = Arc::new((Mutex::new(false), Condvar::new()));

        let handle = if config.enabled {
            let cfg = config.clone();
            let flag = Arc::clone(&stop_flag);
            let trip_slot = Arc::clone(&trip);
            let peak = Arc::clone(&swap_peak_bytes);
            let shut = Arc::clone(&shutdown);
            let poll_interval = cfg.poll_interval.max(Duration::from_millis(1));
            thread::Builder::new()
                .name("pmetal-mem-watchdog".to_owned())
                .spawn(move || {
                    if let Some(sample) = initial_sample {
                        if let Some(fired) = evaluate_sample(&cfg, 0, sample) {
                            record_trip(&flag, &trip_slot, fired);
                            return;
                        }
                    }
                    let (lock, cvar) = &*shut;
                    let mut guard = match lock.lock() {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    while !*guard {
                        let (next_guard, _) = match cvar.wait_timeout(guard, poll_interval) {
                            Ok(res) => res,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                        guard = next_guard;
                        if *guard {
                            break;
                        }
                        drop(guard);
                        if let Some(sample) = probe.sample() {
                            let observed_peak = peak
                                .fetch_max(sample.swap_used_bytes, Ordering::Relaxed)
                                .max(sample.swap_used_bytes);
                            let delta = observed_peak.saturating_sub(swap_start_bytes);
                            if let Some(fired) = evaluate_sample(&cfg, delta, sample) {
                                record_trip(&flag, &trip_slot, fired);
                                return;
                            }
                        }
                        guard = match lock.lock() {
                            Ok(g) => g,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                    }
                })
                .ok()
        } else {
            None
        };

        Self {
            config,
            stop_flag,
            trip,
            swap_start_bytes,
            swap_peak_bytes,
            shutdown,
            handle,
        }
    }

    /// Shared atomic flag set to `true` when any threshold is breached.
    pub fn stop_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.stop_flag)
    }

    /// Return whether the watchdog has tripped.
    pub fn is_tripped(&self) -> bool {
        self.stop_flag.load(Ordering::Acquire)
    }

    /// Return the recorded [`WatchdogTrip`] if tripped.
    pub fn trip(&self) -> Option<WatchdogTrip> {
        self.trip.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// Peak swap growth observed since watchdog creation.
    pub fn swap_delta_bytes(&self) -> u64 {
        self.swap_peak_bytes
            .load(Ordering::Relaxed)
            .saturating_sub(self.swap_start_bytes)
    }

    /// True once swap growth reaches `swap_spill_bytes`.
    pub fn is_spilled(&self) -> bool {
        self.swap_delta_bytes() >= self.config.swap_spill_bytes
    }

    /// Active configuration.
    pub fn config(&self) -> &MemoryWatchdogConfig {
        &self.config
    }

    /// Stop the polling thread cleanly and join it.
    pub fn stop(&mut self) {
        if let Some(handle) = self.handle.take() {
            let (lock, cvar) = &*self.shutdown;
            let mut stopped = lock.lock().unwrap_or_else(|p| p.into_inner());
            *stopped = true;
            cvar.notify_all();
            drop(stopped);
            let _ = handle.join();
        }
    }
}

impl Drop for MemoryWatchdog {
    fn drop(&mut self) {
        self.stop();
    }
}

fn record_trip(
    stop_flag: &AtomicBool,
    trip_slot: &Mutex<Option<WatchdogTrip>>,
    fired: WatchdogTrip,
) {
    let mut slot = trip_slot.lock().unwrap_or_else(|p| p.into_inner());
    if slot.is_none() {
        *slot = Some(fired);
    }
    stop_flag.store(true, Ordering::Release);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    struct ScriptedProbe {
        samples: Mutex<VecDeque<SystemMemorySample>>,
        fallback: SystemMemorySample,
    }

    impl ScriptedProbe {
        fn new(samples: Vec<SystemMemorySample>, fallback: SystemMemorySample) -> Self {
            Self {
                samples: Mutex::new(samples.into()),
                fallback,
            }
        }
    }

    impl SystemMemoryProbe for ScriptedProbe {
        fn sample(&self) -> Option<SystemMemorySample> {
            let mut q = self.samples.lock().unwrap();
            Some(q.pop_front().unwrap_or(self.fallback))
        }
    }

    fn healthy(swap: u64) -> SystemMemorySample {
        SystemMemorySample {
            swap_used_bytes: swap,
            pressure_level: PRESSURE_NORMAL,
            boot_free_bytes: 50 * (1u64 << 30),
        }
    }

    fn wait_for_trip(wd: &MemoryWatchdog) -> WatchdogTrip {
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while std::time::Instant::now() < deadline {
            if let Some(t) = wd.trip() {
                return t;
            }
            thread::sleep(Duration::from_millis(5));
        }
        panic!("watchdog did not trip before timeout");
    }

    #[test]
    fn config_scales_from_16gib_reference() {
        let cfg16 = MemoryWatchdogConfig::for_physical_memory(16 * (1u64 << 30));
        assert_eq!(cfg16.swap_spill_bytes, 250_000_000);
        assert_eq!(cfg16.swap_stop_bytes, 2 * (1u64 << 30));
        assert_eq!(cfg16.boot_free_floor_bytes, 3 * (1u64 << 30));
        assert_eq!(cfg16.poll_interval, Duration::from_secs(5));

        let cfg128 = MemoryWatchdogConfig::for_physical_memory(128 * (1u64 << 30));
        assert_eq!(cfg128.swap_spill_bytes, 2_000_000_000);
        assert_eq!(cfg128.swap_stop_bytes, 16 * (1u64 << 30));
        assert_eq!(cfg128.boot_free_floor_bytes, 3 * (1u64 << 30));
    }

    #[test]
    fn parse_swapusage_handles_units() {
        let s_mb = "total = 4096.00M  used = 1024.50M  free = 3071.50M  (encrypted)";
        assert_eq!(
            parse_sysctl_swap_used(s_mb),
            Some((1024.50 * 1024.0 * 1024.0_f64).round() as u64)
        );
        let s_gb = "total = 8.00G  used = 2.00G  free = 6.00G";
        assert_eq!(parse_sysctl_swap_used(s_gb), Some(2 * (1u64 << 30)));
        assert_eq!(parse_sysctl_swap_used("malformed"), None);
    }

    #[test]
    fn trips_on_swap_growth_critical_pressure_and_boot_floor() {
        let fast_cfg = || MemoryWatchdogConfig {
            enabled: true,
            poll_interval: Duration::from_millis(10),
            swap_spill_bytes: 100,
            swap_stop_bytes: 500,
            boot_free_floor_bytes: 1000,
            stop_on_critical_pressure: true,
        };

        // 1. Swap growth trip.
        let p_swap = Arc::new(ScriptedProbe::new(
            vec![healthy(1000), healthy(1200), healthy(1600)],
            healthy(1600),
        ));
        let wd = MemoryWatchdog::start_with_probe(fast_cfg(), p_swap);
        let trip = wait_for_trip(&wd);
        assert!(wd.is_tripped());
        assert!(wd.is_spilled());
        assert_eq!(trip.swap_delta_bytes, 600);
        assert!(trip.reason.contains("swap grew"));
        drop(wd);

        // 2. Critical pressure trip.
        let crit = SystemMemorySample {
            swap_used_bytes: 0,
            pressure_level: PRESSURE_CRITICAL,
            boot_free_bytes: 10_000,
        };
        let p_crit = Arc::new(ScriptedProbe::new(vec![healthy(0), crit], crit));
        let wd = MemoryWatchdog::start_with_probe(fast_cfg(), p_crit);
        let trip = wait_for_trip(&wd);
        assert_eq!(trip.pressure_level, PRESSURE_CRITICAL);
        assert!(trip.reason.contains("critical VM memory pressure"));
        drop(wd);

        // 3. Boot disk floor trip.
        let low_disk = SystemMemorySample {
            swap_used_bytes: 0,
            pressure_level: PRESSURE_NORMAL,
            boot_free_bytes: 500,
        };
        let p_disk = Arc::new(ScriptedProbe::new(vec![healthy(0), low_disk], low_disk));
        let wd = MemoryWatchdog::start_with_probe(fast_cfg(), p_disk);
        let trip = wait_for_trip(&wd);
        assert_eq!(trip.boot_free_bytes, 500);
        assert!(trip.reason.contains("boot data volume"));
        drop(wd);
    }

    #[test]
    fn disabled_watchdog_never_trips_and_drops_cleanly() {
        let cfg = MemoryWatchdogConfig {
            enabled: false,
            poll_interval: Duration::from_millis(5),
            swap_spill_bytes: 1,
            swap_stop_bytes: 1,
            boot_free_floor_bytes: u64::MAX,
            stop_on_critical_pressure: true,
        };
        let bad = SystemMemorySample {
            swap_used_bytes: 10_000,
            pressure_level: PRESSURE_CRITICAL,
            boot_free_bytes: 0,
        };
        let wd = MemoryWatchdog::start_with_probe(cfg, Arc::new(ScriptedProbe::new(vec![], bad)));
        thread::sleep(Duration::from_millis(25));
        assert!(!wd.is_tripped());
        assert!(wd.trip().is_none());
    }
}
