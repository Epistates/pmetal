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
const TRAINING_MB_PER_BUFFER: &str = "8";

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
/// MLX reads the variable once, when it first touches the GPU, so this has to
/// run before the first MLX operation of the process, and has no effect after.
/// A value already in the environment is left alone, so a person's setting
/// wins. Not for inference, which wants its small ops batched. Returns whether
/// the limit was set.
pub fn bound_command_buffer_memory() -> bool {
    if std::env::var_os(MAX_MB_PER_BUFFER).is_some() {
        return false;
    }
    // SAFETY: called at the start of a process, before it runs threads that
    // read the environment; MLX itself reads the variable later and once.
    unsafe { std::env::set_var(MAX_MB_PER_BUFFER, TRAINING_MB_PER_BUFFER) };
    true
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
    tracing::info!(
        "MLX memory: active={}, cache={}, peak={}, limit={}, recommended working set={}",
        format_bytes(get_active_memory() as u64),
        format_bytes(get_cache_memory() as u64),
        format_bytes(get_peak_memory() as u64),
        format_bytes(crate::inline_array::get_memory_limit() as u64),
        format_bytes(crate::inline_array::get_max_recommended_size() as u64),
    );
}

// ---------------------------------------------------------------------------
// System memory queries (RSS, total RAM)
// ---------------------------------------------------------------------------

#[cfg(unix)]
#[allow(non_camel_case_types)]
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

    unsafe extern "C" {
        pub fn getrusage(who: i32, usage: *mut rusage) -> i32;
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

/// Get current memory statistics.
///
/// The allocator's active and peak bytes; before anything is allocated, the
/// process's peak resident size stands in for the active figure.
pub fn get_memory_stats() -> MemoryStats {
    let total_bytes = get_system_memory().unwrap_or(0);
    let active = get_active_memory() as u64;
    let peak = get_peak_memory() as u64;

    let used_bytes = if active > 0 { active } else { get_rss() };

    MemoryStats {
        total_bytes,
        used_bytes,
        peak_bytes: peak.max(used_bytes),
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
}
