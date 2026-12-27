#![allow(unsafe_code)]

//! Memory figures for Apple Silicon: the allocator's counters, the process's
//! resident size, the installed RAM as the device reports it, and the
//! estimates the trainers use to size a run.
//!
//! The allocator's own counters (`get_active_memory`, `get_peak_memory`,
//! `clear_cache`, ...) are in [`crate::inline_array`]; this module adds what
//! is built on them.

#[cfg(target_os = "macos")]
use std::sync::OnceLock;

use crate::inline_array::{get_active_memory, get_cache_memory, get_peak_memory};

#[cfg(target_os = "macos")]
static SYSTEM_MEMORY_BYTES: OnceLock<Option<u64>> = OnceLock::new();

/// Memory statistics.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct MemoryStats {
    /// Total memory in bytes.
    pub total_bytes: u64,
    /// Used memory in bytes.
    pub used_bytes: u64,
    /// Peak memory usage in bytes.
    pub peak_bytes: u64,
    /// Process physical memory footprint in bytes (`ri_phys_footprint` from
    /// `proc_pid_rusage(RUSAGE_INFO_V4)` on macOS; falls back to `ru_maxrss`).
    pub phys_footprint: u64,
    /// Lifetime peak process physical footprint in bytes
    /// (`ri_lifetime_max_phys_footprint` on macOS; falls back to `ru_maxrss`).
    pub lifetime_max_phys_footprint: u64,
}

impl MemoryStats {
    /// Used memory in gigabytes.
    #[must_use]
    pub fn used_gb(&self) -> f64 {
        self.used_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    /// Total memory in gigabytes.
    #[must_use]
    pub fn total_gb(&self) -> f64 {
        self.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    /// Peak memory in gigabytes.
    #[must_use]
    pub fn peak_gb(&self) -> f64 {
        self.peak_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    /// Available memory in gigabytes.
    #[must_use]
    pub fn available_gb(&self) -> f64 {
        self.total_bytes.saturating_sub(self.used_bytes) as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    /// Current process physical footprint in gigabytes.
    #[must_use]
    pub fn phys_footprint_gb(&self) -> f64 {
        self.phys_footprint as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    /// Lifetime peak process physical footprint in gigabytes.
    #[must_use]
    pub fn lifetime_max_phys_footprint_gb(&self) -> f64 {
        self.lifetime_max_phys_footprint as f64 / (1024.0 * 1024.0 * 1024.0)
    }
}

// ---------------------------------------------------------------------------
// Command buffers
// ---------------------------------------------------------------------------

/// The variable MLX reads, once, for how many megabytes of buffers one Metal
/// command buffer may read before it is committed.
const MAX_MB_PER_BUFFER: &str = "MLX_MAX_MB_PER_BUFFER";

/// What a training run asks of it: a buffer is committed after reading 8 MB
/// (MLX's own is 40 to 50). The command queue then pins about 80 MB, not 500.
/// A lower limit saves the same memory and commits twice as often; 16 and up
/// stopped freeing what a small model's checkpoint frees.
const TRAINING_MB_PER_BUFFER: i32 = 8;

/// Make the GPU command queue pin less memory, for a training run.
///
/// MLX keeps every buffer a command buffer reads alive until the whole command
/// buffer has finished on the GPU, and lets the CPU run ahead of the GPU by up
/// to ten of them, each of which reads 40 to 50 MB or more before it is
/// committed. A training step's forward and backward pass allocate faster than
/// that window releases, so the activations a backward pass recomputes and
/// frees, and the ones gradient checkpointing exists to throw away, are still
/// held when the next ones are made. On Qwen3-0.6B the peak of a step came
/// out a fifth (LoRA) to under a tenth (full fine-tune) above what it needs without
/// this limit, and gradient checkpointing saved a fraction of what it does
/// with it. The cost is more commits: a few percent of step time on a model
/// that small (3 to 10% at a limit of 4 MB), less on one whose ops are large.
///
/// Configures `MLX_MAX_MB_PER_BUFFER` through MLX's thread-safe config API
/// (no runtime `std::env::set_var` mutation). Call before the first MLX GPU
/// operation for best effect; a value already set in the environment is left
/// alone so an operator override wins. On MLX builds without `mlx/config.h`,
/// this is a safe no-op returning `false` (operators should set
/// `MLX_MAX_MB_PER_BUFFER=8` before spawning threads). Not for inference,
/// which wants its small ops batched. Returns whether the limit was applied.
pub fn bound_command_buffer_memory() -> bool {
    if std::env::var_os(MAX_MB_PER_BUFFER).is_some() {
        return false;
    }
    crate::inline_array::set_max_mb_per_buffer(TRAINING_MB_PER_BUFFER)
}

/// Keep at most `bytes` of freed GPU buffers for reuse (MLX's buffer cache).
///
/// With no limit set, the first op sets [`default_buffer_cache_limit`], a
/// tenth of the device's recommended working set, or what the environment's
/// `PMETAL_CACHE_LIMIT_MB` names (megabytes, or `unbounded`): MLX's own default is its
/// whole memory limit, and work whose shapes vary (requests of every length,
/// recordings, batches) fills it with buffers nothing reuses, as a speech
/// fine-tune did to 110 GB. A limit set here always stands; `0` keeps
/// nothing, and `usize::MAX` leaves the cache unbounded, the explicit
/// opt-in. A process that holds several models wants a small cache: beside a
/// Qwen3-TTS model, an unbounded cache held about half a gigabyte more than
/// one of 256 MB. Returns the previous limit.
pub fn set_buffer_cache_limit(bytes: usize) -> usize {
    crate::inline_array::set_cache_limit(bytes)
}

/// The buffer-cache limit in force: the one set with
/// [`set_buffer_cache_limit`], or once an op has run the default.
pub fn buffer_cache_limit() -> usize {
    crate::inline_array::cache_limit()
}

/// The limit the first op sets when none was: a tenth of the device's
/// recommended working set (about 10 GB on a 128 GB Mac, 1.2 GB on a 16 GB
/// one).
pub fn default_buffer_cache_limit() -> usize {
    crate::inline_array::default_cache_limit()
}

// ---------------------------------------------------------------------------
// Diagnostics
// ---------------------------------------------------------------------------

/// Log current MLX memory state at INFO level.
pub fn log_memory_stats() {
    let (phys_footprint, lifetime_max) = get_process_footprint();
    tracing::info!(
        "MLX memory: active={}, cache={}, peak={}, limit={}, recommended working set={}, phys_footprint={}, lifetime_max_phys_footprint={}",
        format_bytes(get_active_memory() as u64),
        format_bytes(get_cache_memory() as u64),
        format_bytes(get_peak_memory() as u64),
        format_bytes(crate::inline_array::get_memory_limit() as u64),
        format_bytes(crate::inline_array::get_max_recommended_size() as u64),
        format_bytes(phys_footprint),
        format_bytes(lifetime_max),
    );
}

// ---------------------------------------------------------------------------
// macOS CLPC / App Nap latency-critical activity guard
// ---------------------------------------------------------------------------

/// Default diagnostic reason passed to `NSProcessInfo.beginActivityWithOptions:reason:`.
const DEFAULT_LATENCY_REASON: &str = "pmetal latency-critical Metal generation";

#[cfg(target_os = "macos")]
mod objc_activity {
    use std::ffi::{c_char, c_void};
    use std::ptr::NonNull;

    /// `NSActivityIdleSystemSleepDisabled` (`1 << 20`).
    const NS_ACTIVITY_IDLE_SYSTEM_SLEEP_DISABLED: u64 = 1 << 20;
    /// `NSActivityUserInitiated` (`0x00FF_FFFF | NSActivityIdleSystemSleepDisabled`).
    const NS_ACTIVITY_USER_INITIATED: u64 = 0x00FF_FFFF | NS_ACTIVITY_IDLE_SYSTEM_SLEEP_DISABLED;
    /// `NSActivityLatencyCritical` (`0xFF_0000_0000`).
    const NS_ACTIVITY_LATENCY_CRITICAL: u64 = 0xFF_0000_0000;
    /// `NSActivityUserInitiated | NSActivityLatencyCritical` (`NSActivityUserInteractive`).
    pub(super) const LATENCY_CRITICAL_OPTIONS: u64 =
        NS_ACTIVITY_USER_INITIATED | NS_ACTIVITY_LATENCY_CRITICAL;
    /// `NSUTF8StringEncoding`.
    const NS_UTF8_STRING_ENCODING: usize = 4;

    unsafe extern "C" {
        fn objc_getClass(name: *const c_char) -> *mut c_void;
        fn sel_registerName(name: *const c_char) -> *mut c_void;
        fn objc_msgSend();
        fn objc_retain(obj: *mut c_void) -> *mut c_void;
        fn objc_release(obj: *mut c_void);
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(pool: *mut c_void);
    }

    struct AutoreleasePool(*mut c_void);

    impl AutoreleasePool {
        fn push() -> Self {
            // SAFETY: `objc_autoreleasePoolPush` returns a thread-local pool
            // token matched by `objc_autoreleasePoolPop` in `Drop`.
            Self(unsafe { objc_autoreleasePoolPush() })
        }
    }

    impl Drop for AutoreleasePool {
        fn drop(&mut self) {
            // SAFETY: `self.0` was returned by `objc_autoreleasePoolPush` on this thread.
            unsafe { objc_autoreleasePoolPop(self.0) };
        }
    }

    pub(super) fn begin(reason: &str) -> Option<NonNull<c_void>> {
        let _pool = AutoreleasePool::push();
        let msg_send: unsafe extern "C" fn() = objc_msgSend;
        // SAFETY: Every transmuted `objc_msgSend` signature matches the exact
        // Objective-C ABI for `NSProcessInfo` / `NSString` selectors; both
        // `libobjc` and `Foundation.framework` are linked by `build.rs`.
        unsafe {
            let send_0 = std::mem::transmute::<
                unsafe extern "C" fn(),
                unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void,
            >(msg_send);
            let send_init_bytes = std::mem::transmute::<
                unsafe extern "C" fn(),
                unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    *const u8,
                    usize,
                    usize,
                ) -> *mut c_void,
            >(msg_send);
            let send_begin = std::mem::transmute::<
                unsafe extern "C" fn(),
                unsafe extern "C" fn(*mut c_void, *mut c_void, u64, *mut c_void) -> *mut c_void,
            >(msg_send);

            let process_cls = objc_getClass(c"NSProcessInfo".as_ptr());
            let str_cls = objc_getClass(c"NSString".as_ptr());
            if process_cls.is_null() || str_cls.is_null() {
                return None;
            }
            let info = send_0(process_cls, sel_registerName(c"processInfo".as_ptr()));
            if info.is_null() {
                return None;
            }
            let raw_str = send_0(str_cls, sel_registerName(c"alloc".as_ptr()));
            if raw_str.is_null() {
                return None;
            }
            let ns_reason = send_init_bytes(
                raw_str,
                sel_registerName(c"initWithBytes:length:encoding:".as_ptr()),
                reason.as_ptr(),
                reason.len(),
                NS_UTF8_STRING_ENCODING,
            );
            if ns_reason.is_null() {
                return None;
            }
            let token = send_begin(
                info,
                sel_registerName(c"beginActivityWithOptions:reason:".as_ptr()),
                LATENCY_CRITICAL_OPTIONS,
                ns_reason,
            );
            objc_release(ns_reason);
            if token.is_null() {
                return None;
            }
            // `beginActivityWithOptions:reason:` returns an autoreleased (+0)
            // object; retain (+1) before `_pool` drains so the token survives.
            NonNull::new(objc_retain(token))
        }
    }

    pub(super) fn end(token: NonNull<c_void>) {
        let _pool = AutoreleasePool::push();
        let msg_send: unsafe extern "C" fn() = objc_msgSend;
        // SAFETY: `token` is a +1 retained activity object obtained from
        // `begin()`; we end it on `NSProcessInfo.processInfo` and release it once.
        unsafe {
            let send_0 = std::mem::transmute::<
                unsafe extern "C" fn(),
                unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void,
            >(msg_send);
            let send_end = std::mem::transmute::<
                unsafe extern "C" fn(),
                unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void),
            >(msg_send);

            let process_cls = objc_getClass(c"NSProcessInfo".as_ptr());
            if !process_cls.is_null() {
                let info = send_0(process_cls, sel_registerName(c"processInfo".as_ptr()));
                if !info.is_null() {
                    send_end(
                        info,
                        sel_registerName(c"endActivity:".as_ptr()),
                        token.as_ptr(),
                    );
                }
            }
            objc_release(token.as_ptr());
        }
    }
}

/// RAII guard holding a macOS `NSProcessInfo` latency-critical activity
/// (`NSActivityLatencyCritical | NSActivityUserInitiated`).
///
/// Prevents macOS App Nap and CLPC power management from throttling GPU/CPU
/// clocks during interactive decode sessions and serving bursts. Dropping the
/// guard calls `endActivity:` and releases the activity token. On non-macOS
/// targets this is a zero-cost no-op.
#[must_use = "the latency-critical activity remains active only while this guard lives"]
pub struct LatencyGuard {
    #[cfg(target_os = "macos")]
    token: Option<std::ptr::NonNull<std::ffi::c_void>>,
    #[cfg(not(target_os = "macos"))]
    _phantom: (),
}

// SAFETY: `NSProcessInfo` activity tokens are thread-safe to retain, pass to
// `endActivity:`, and release from any thread; `&LatencyGuard` performs no
// interior mutation.
unsafe impl Send for LatencyGuard {}
// SAFETY: see above.
unsafe impl Sync for LatencyGuard {}

impl std::fmt::Debug for LatencyGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LatencyGuard")
            .field("active", &self.is_active())
            .finish()
    }
}

impl LatencyGuard {
    /// Acquire a latency-critical activity assertion with the given `reason`.
    /// Empty reasons fall back to a default PMetal description.
    pub fn acquire(reason: &str) -> Self {
        let reason = if reason.is_empty() {
            DEFAULT_LATENCY_REASON
        } else {
            reason
        };
        #[cfg(target_os = "macos")]
        {
            Self {
                token: objc_activity::begin(reason),
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = reason;
            Self { _phantom: () }
        }
    }

    /// Acquire a latency-critical activity assertion for a generation session.
    pub fn for_generation() -> Self {
        Self::acquire(DEFAULT_LATENCY_REASON)
    }

    /// Whether an active macOS `NSProcessInfo` latency assertion is currently held.
    #[must_use]
    pub fn is_active(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.token.is_some()
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }
}

impl Drop for LatencyGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        if let Some(token) = self.token.take() {
            objc_activity::end(token);
        }
    }
}

// ---------------------------------------------------------------------------
// System memory queries (RSS, total RAM)
// ---------------------------------------------------------------------------

#[cfg(unix)]
#[allow(non_camel_case_types, dead_code)]
mod sys {
    #[repr(C)]
    #[derive(Debug, Copy, Clone)]
    pub struct timeval {
        pub tv_sec: i64,
        pub tv_usec: i32,
    }

    #[repr(C)]
    #[derive(Debug, Copy, Clone)]
    pub struct rusage {
        pub ru_utime: timeval,
        pub ru_stime: timeval,
        pub ru_maxrss: i64,
        pub ru_ixrss: i64,
        pub ru_idrss: i64,
        pub ru_isrss: i64,
        pub ru_minflt: i64,
        pub ru_majflt: i64,
        pub ru_nswap: i64,
        pub ru_inblock: i64,
        pub ru_oublock: i64,
        pub ru_msgsnd: i64,
        pub ru_msgrcv: i64,
        pub ru_nsignals: i64,
        pub ru_nvcsw: i64,
        pub ru_nivcsw: i64,
    }

    pub const RUSAGE_SELF: i32 = 0;

    /// Darwin `RUSAGE_INFO_V4` flavor for `proc_pid_rusage`.
    #[cfg(target_os = "macos")]
    pub const RUSAGE_INFO_V4: i32 = 4;

    /// Exact ABI layout of Darwin `struct rusage_info_v4` (`<sys/resource.h>`).
    #[cfg(target_os = "macos")]
    #[repr(C)]
    #[derive(Debug, Copy, Clone)]
    pub struct rusage_info_v4 {
        pub ri_uuid: [u8; 16],
        pub ri_user_time: u64,
        pub ri_system_time: u64,
        pub ri_pkg_idle_wkups: u64,
        pub ri_interrupt_wkups: u64,
        pub ri_pageins: u64,
        pub ri_wired_size: u64,
        pub ri_resident_size: u64,
        pub ri_phys_footprint: u64,
        pub ri_proc_start_abstime: u64,
        pub ri_proc_exit_abstime: u64,
        pub ri_child_user_time: u64,
        pub ri_child_system_time: u64,
        pub ri_child_pkg_idle_wkups: u64,
        pub ri_child_interrupt_wkups: u64,
        pub ri_child_pageins: u64,
        pub ri_child_elapsed_abstime: u64,
        pub ri_diskio_bytesread: u64,
        pub ri_diskio_byteswritten: u64,
        pub ri_cpu_time_qos_default: u64,
        pub ri_cpu_time_qos_maintenance: u64,
        pub ri_cpu_time_qos_background: u64,
        pub ri_cpu_time_qos_utility: u64,
        pub ri_cpu_time_qos_legacy: u64,
        pub ri_cpu_time_qos_user_initiated: u64,
        pub ri_cpu_time_qos_user_interactive: u64,
        pub ri_billed_system_time: u64,
        pub ri_serviced_system_time: u64,
        pub ri_logical_writes: u64,
        pub ri_lifetime_max_phys_footprint: u64,
        pub ri_instructions: u64,
        pub ri_cycles: u64,
        pub ri_billed_energy: u64,
        pub ri_serviced_energy: u64,
        pub ri_interval_max_phys_footprint: u64,
        pub ri_runnable_time: u64,
    }

    #[cfg(target_os = "macos")]
    const _: () = assert!(std::mem::size_of::<rusage_info_v4>() == 296);

    unsafe extern "C" {
        pub fn getrusage(who: i32, usage: *mut rusage) -> i32;
        #[cfg(target_os = "macos")]
        pub fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut std::ffi::c_void) -> i32;
    }
}

/// The process's peak resident set size in bytes (`ru_maxrss`).
#[cfg(unix)]
fn get_rss() -> u64 {
    // SAFETY: getrusage is a POSIX system call; zeroed rusage is valid.
    unsafe {
        let mut usage: sys::rusage = std::mem::zeroed();
        if sys::getrusage(sys::RUSAGE_SELF, &mut usage) == 0 {
            #[cfg(target_os = "macos")]
            return usage.ru_maxrss as u64;

            #[cfg(not(target_os = "macos"))]
            return (usage.ru_maxrss * 1024) as u64;
        }
    }
    0
}

#[cfg(not(unix))]
fn get_rss() -> u64 {
    0
}

/// Query `(phys_footprint, lifetime_max_phys_footprint)` in bytes.
///
/// On macOS this reads Darwin's `proc_pid_rusage(pid, RUSAGE_INFO_V4, ...)`
/// which reports the true Jetsam-charged physical footprint (including Metal
/// GPU buffers) and its lifetime peak, falling back to `getrusage.ru_maxrss`
/// if the syscall fails or on non-macOS platforms.
pub fn get_process_footprint() -> (u64, u64) {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: `rusage_info_v4` matches Darwin `<sys/resource.h>` ABI
        // (296 bytes, 8-byte aligned) and `proc_pid_rusage` writes directly
        // into the caller-supplied struct for `RUSAGE_INFO_V4`.
        let mut info: sys::rusage_info_v4 = unsafe { std::mem::zeroed() };
        let pid = std::process::id() as i32;
        let ret = unsafe {
            sys::proc_pid_rusage(
                pid,
                sys::RUSAGE_INFO_V4,
                (&mut info as *mut sys::rusage_info_v4).cast::<std::ffi::c_void>(),
            )
        };
        if ret == 0 && (info.ri_phys_footprint > 0 || info.ri_lifetime_max_phys_footprint > 0) {
            return (
                info.ri_phys_footprint,
                info.ri_lifetime_max_phys_footprint
                    .max(info.ri_phys_footprint),
            );
        }
    }
    let rss = get_rss();
    (rss, rss)
}

/// Get current memory statistics.
///
/// Reports the allocator's active and peak bytes alongside the OS-level
/// physical memory footprint (`proc_pid_rusage(RUSAGE_INFO_V4)` on macOS,
/// `getrusage.ru_maxrss` fallback). Before anything is allocated in MLX, the
/// physical footprint stands in for `used_bytes`.
pub fn get_memory_stats() -> MemoryStats {
    let total_bytes = get_system_memory().unwrap_or(0);
    let active = get_active_memory() as u64;
    let peak = get_peak_memory() as u64;
    let (phys_footprint, lifetime_max_phys_footprint) = get_process_footprint();

    let used_bytes = if active > 0 { active } else { phys_footprint };
    let peak_bytes = if peak > 0 {
        peak.max(used_bytes)
    } else {
        lifetime_max_phys_footprint.max(used_bytes)
    };

    MemoryStats {
        total_bytes,
        used_bytes,
        peak_bytes,
        phys_footprint,
        lifetime_max_phys_footprint,
    }
}

/// Installed RAM in bytes, as the Metal device reports it (the GPU shares it).
pub fn get_system_memory() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        *SYSTEM_MEMORY_BYTES.get_or_init(|| {
            crate::inline_array::device_info()
                .ok()
                .map(|device| device.memory_size)
        })
    }

    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

// ---------------------------------------------------------------------------
// Estimation and formatting
// ---------------------------------------------------------------------------

/// Estimate memory required for a model with given parameters.
pub fn estimate_model_memory(
    num_params: u64,
    dtype_size: usize,
    include_gradients: bool,
    include_optimizer: bool,
) -> u64 {
    let base = num_params * dtype_size as u64;
    let gradient_factor = if include_gradients { 1 } else { 0 };
    let optimizer_factor = if include_optimizer { 2 } else { 0 };
    base * (1 + gradient_factor + optimizer_factor)
}

/// Format bytes as human-readable string.
pub fn format_bytes(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = KB * 1024;
    const GB: u64 = MB * 1024;

    if bytes >= GB {
        format!("{:.1} GB", bytes as f64 / GB as f64)
    } else if bytes >= MB {
        format!("{:.1} MB", bytes as f64 / MB as f64)
    } else if bytes >= KB {
        format!("{:.1} KB", bytes as f64 / KB as f64)
    } else {
        format!("{} B", bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_bytes() {
        assert_eq!(format_bytes(0), "0 B");
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(1024), "1.0 KB");
        assert_eq!(format_bytes(1536), "1.5 KB");
        assert_eq!(format_bytes(1048576), "1.0 MB");
        assert_eq!(format_bytes(1073741824), "1.0 GB");
    }

    #[test]
    fn test_estimate_model_memory() {
        let num_params = 1_000_000u64;
        let fp16_size = 2;

        let weights_only = estimate_model_memory(num_params, fp16_size, false, false);
        assert_eq!(weights_only, 2_000_000);

        let with_grads = estimate_model_memory(num_params, fp16_size, true, false);
        assert_eq!(with_grads, 4_000_000);

        let with_all = estimate_model_memory(num_params, fp16_size, true, true);
        assert_eq!(with_all, 8_000_000);
    }

    /// The installed RAM is what `sysctl hw.memsize` reports; the device's
    /// figure must agree with the machine's.
    #[test]
    #[cfg(target_os = "macos")]
    fn the_system_memory_is_the_installed_ram() {
        let from_sysctl: u64 = String::from_utf8(
            std::process::Command::new("sysctl")
                .args(["-n", "hw.memsize"])
                .output()
                .unwrap()
                .stdout,
        )
        .unwrap()
        .trim()
        .parse()
        .unwrap();
        assert_eq!(get_system_memory(), Some(from_sysctl));
        assert_eq!(get_system_memory(), get_system_memory(), "cached");
    }

    /// The stats read the allocator's counters: while a 4 MiB array is alive,
    /// both the active and the peak figure cover it. (Other tests allocate
    /// and free concurrently, so only a lower bound is stable.)
    #[test]
    fn the_stats_follow_the_allocator() {
        use crate::compat::{Dtype, ops};
        let x = ops::ones(&[1024, 1024], Dtype::Float32);
        x.eval();
        let stats = get_memory_stats();
        assert!(stats.used_bytes >= 4 << 20, "{stats:?}");
        assert!(stats.peak_bytes >= 4 << 20, "{stats:?}");
        assert!(stats.total_bytes >= stats.used_bytes, "{stats:?}");
        drop(x);
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn memory_stats_reports_nonzero_phys_footprint_on_macos() {
        let stats = get_memory_stats();
        assert!(
            stats.phys_footprint > 0,
            "expected non-zero Darwin phys_footprint: {stats:?}"
        );
        assert!(
            stats.lifetime_max_phys_footprint >= stats.phys_footprint,
            "lifetime max must be >= current phys_footprint: {stats:?}"
        );
        assert!(stats.phys_footprint_gb() > 0.0);
        assert!(stats.lifetime_max_phys_footprint_gb() >= stats.phys_footprint_gb());
    }

    #[test]
    fn latency_guard_acquire_and_drop_raii_lifecycle() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<LatencyGuard>();

        let outer = LatencyGuard::acquire("unit-test outer");
        let inner = LatencyGuard::for_generation();
        let fallback = LatencyGuard::acquire("");
        #[cfg(target_os = "macos")]
        {
            assert!(
                outer.is_active(),
                "expected active macOS NSProcessInfo guard"
            );
            assert!(inner.is_active());
            assert!(fallback.is_active());
            assert_eq!(
                objc_activity::LATENCY_CRITICAL_OPTIONS,
                0x0000_00FF_00FF_FFFF
            );
        }
        drop(fallback);
        drop(inner);
        #[cfg(target_os = "macos")]
        assert!(outer.is_active());
        drop(outer);
    }
}
