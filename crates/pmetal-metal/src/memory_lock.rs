#![allow(unsafe_code)]

//! RAII page locking (`mlock` / `munlock`) for dense mmap'd weight regions.
//!
//! Locking dense weight pages during prefill and the first decode step prevents
//! streaming expert reads from evicting dense matrices back to disk. Gracefully degrades to
//! [`LockedStatus::Skipped`] when `RLIMIT_MEMLOCK` or the OS refuses locking,
//! and always unlocks on [`Drop`] (tracking cumulative lock/unlock counts so
//! callers and tests can verify zero leaks).

use std::ffi::{c_int, c_long, c_void};
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};

use tracing::debug;

use crate::buffer::APPLE_PAGE_SIZE;

/// macOS `_SC_PAGESIZE` constant from `<unistd.h>`.
const SC_PAGESIZE: c_int = 29;

unsafe extern "C" {
    fn mlock(addr: *const c_void, len: usize) -> c_int;
    fn munlock(addr: *const c_void, len: usize) -> c_int;
    fn sysconf(name: c_int) -> c_long;
}

static TOTAL_LOCK_CALLS: AtomicU64 = AtomicU64::new(0);
static TOTAL_UNLOCK_CALLS: AtomicU64 = AtomicU64::new(0);
static ACTIVE_LOCKED_RANGES: AtomicU64 = AtomicU64::new(0);

/// Outcome of attempting to lock a page-aligned memory region.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LockedStatus {
    /// Pages `[addr, addr + len)` are pinned in resident RAM and will be
    /// unlocked automatically when [`PinnedPageRange`] drops.
    Locked {
        /// Page-aligned base virtual address.
        addr: usize,
        /// Page-aligned byte length.
        len: usize,
    },
    /// Locking was skipped or refused by the OS (for example `RLIMIT_MEMLOCK`);
    /// execution proceeds normally without hard failure.
    Skipped {
        /// Human-readable reason locking was skipped.
        reason: String,
    },
}

/// Cumulative count of successful `mlock` calls across the process.
#[inline]
#[must_use]
pub fn total_lock_calls() -> u64 {
    TOTAL_LOCK_CALLS.load(Ordering::Relaxed)
}

/// Cumulative count of successful `munlock` calls across the process.
#[inline]
#[must_use]
pub fn total_unlock_calls() -> u64 {
    TOTAL_UNLOCK_CALLS.load(Ordering::Relaxed)
}

/// Current number of live [`PinnedPageRange`] guards holding locked pages.
#[inline]
#[must_use]
pub fn active_locked_ranges() -> u64 {
    ACTIVE_LOCKED_RANGES.load(Ordering::Relaxed)
}

/// Query the OS page size, falling back to [`APPLE_PAGE_SIZE`] (16 KiB).
#[must_use]
pub fn os_page_size() -> usize {
    // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions.
    let ps = unsafe { sysconf(SC_PAGESIZE) };
    if ps > 0 { ps as usize } else { APPLE_PAGE_SIZE }
}

/// Expand `[addr, addr + len)` outward to page boundaries for `page_size`.
///
/// Returns `None` if `len == 0`, `page_size == 0`, `page_size` is not a power
/// of two, or address arithmetic overflows.
#[must_use]
pub const fn align_range_to_pages(
    addr: usize,
    len: usize,
    page_size: usize,
) -> Option<(usize, usize)> {
    if len == 0 || page_size == 0 || !page_size.is_power_of_two() {
        return None;
    }
    let mask = page_size - 1;
    let start = addr & !mask;
    let Some(end) = addr.checked_add(len) else {
        return None;
    };
    let Some(end_plus) = end.checked_add(mask) else {
        return None;
    };
    let aligned_end = end_plus & !mask;
    Some((start, aligned_end - start))
}

/// RAII guard pinning a page-aligned memory region via `mlock` and releasing it
/// via `munlock` on [`Drop`].
pub struct PinnedPageRange {
    aligned_addr: usize,
    aligned_len: usize,
    status: LockedStatus,
}

impl PinnedPageRange {
    /// Attempt to lock the pages covering `[ptr, ptr + len)`.
    ///
    /// Gracefully returns [`LockedStatus::Skipped`] if `ptr` is null, `len == 0`,
    /// address alignment overflows, or `mlock` fails (e.g., `RLIMIT_MEMLOCK`).
    ///
    /// # Safety
    /// If locking succeeds, the caller must keep `[ptr, ptr + len)` mapped until
    /// this [`PinnedPageRange`] is unlocked or dropped.
    pub unsafe fn lock_region(ptr: *const u8, len: usize) -> Self {
        if ptr.is_null() {
            return Self::skipped("null pointer");
        }
        let page_size = os_page_size();
        let Some((aligned_addr, aligned_len)) = align_range_to_pages(ptr as usize, len, page_size)
        else {
            return Self::skipped("empty or overflowing byte range");
        };
        // SAFETY: caller guarantees `[ptr, ptr + len)` is mapped; `mlock` locks
        // the enclosing page-aligned range and reports errors via return code.
        let rc = unsafe { mlock(aligned_addr as *const c_void, aligned_len) };
        if rc == 0 {
            TOTAL_LOCK_CALLS.fetch_add(1, Ordering::Relaxed);
            ACTIVE_LOCKED_RANGES.fetch_add(1, Ordering::Relaxed);
            debug!(
                addr = aligned_addr,
                len = aligned_len,
                "Pinned dense weight pages via mlock"
            );
            Self {
                aligned_addr,
                aligned_len,
                status: LockedStatus::Locked {
                    addr: aligned_addr,
                    len: aligned_len,
                },
            }
        } else {
            let err = io::Error::last_os_error();
            let reason = format!("mlock({aligned_addr:#x}, {aligned_len}) refused: {err}");
            debug!(%reason, "Skipping dense weight page pinning");
            Self::skipped(reason)
        }
    }

    /// Build an unlocked guard representing a skipped lock request.
    #[must_use]
    pub fn skipped(reason: impl Into<String>) -> Self {
        Self {
            aligned_addr: 0,
            aligned_len: 0,
            status: LockedStatus::Skipped {
                reason: reason.into(),
            },
        }
    }

    /// Status recorded when this guard was constructed.
    #[inline]
    #[must_use]
    pub fn status(&self) -> &LockedStatus {
        &self.status
    }

    /// Whether this guard currently holds an active `mlock`.
    #[inline]
    #[must_use]
    pub fn is_locked(&self) -> bool {
        self.aligned_len > 0
    }

    /// Number of page-aligned bytes currently held locked (`0` if skipped or unlocked).
    #[inline]
    #[must_use]
    pub fn locked_bytes(&self) -> usize {
        self.aligned_len
    }

    /// Explicitly unlock held pages before [`Drop`]. Idempotent.
    pub fn unlock_now(&mut self) -> io::Result<()> {
        if self.aligned_len == 0 {
            return Ok(());
        }
        let addr = self.aligned_addr;
        let len = self.aligned_len;
        self.aligned_addr = 0;
        self.aligned_len = 0;
        // SAFETY: `[addr, addr + len)` was successfully locked by `lock_region`
        // and is cleared above so `munlock` runs at most once.
        let rc = unsafe { munlock(addr as *const c_void, len) };
        if rc == 0 {
            TOTAL_UNLOCK_CALLS.fetch_add(1, Ordering::Relaxed);
            ACTIVE_LOCKED_RANGES.fetch_sub(1, Ordering::Relaxed);
            Ok(())
        } else {
            let err = io::Error::last_os_error();
            ACTIVE_LOCKED_RANGES.fetch_sub(1, Ordering::Relaxed);
            Err(err)
        }
    }
}

impl Drop for PinnedPageRange {
    fn drop(&mut self) {
        let _ = self.unlock_now();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_range_rounds_outward_and_rejects_invalid_inputs() {
        assert_eq!(align_range_to_pages(0, 0, 16384), None);
        assert_eq!(align_range_to_pages(16384, 100, 0), None);
        assert_eq!(align_range_to_pages(16384, 100, 12345), None);
        assert_eq!(align_range_to_pages(usize::MAX - 10, 64, 16384), None);
        assert_eq!(
            align_range_to_pages(16384 + 17, 32, 16384),
            Some((16384, 16384))
        );
        assert_eq!(align_range_to_pages(16384 - 4, 16, 16384), Some((0, 32768)));
    }

    #[test]
    fn pinned_page_range_locks_unlocks_and_degrades_gracefully() {
        // Null and overflow cases always degrade to Skipped without panicking.
        let null_pin = unsafe { PinnedPageRange::lock_region(std::ptr::null(), 4096) };
        assert!(matches!(null_pin.status(), LockedStatus::Skipped { .. }));
        assert!(!null_pin.is_locked());

        let page_size = os_page_size();
        assert!(page_size >= 4096 && page_size.is_power_of_two());
        let buf = vec![0xA5u8; page_size * 2];

        let before_locks = total_lock_calls();
        let before_unlocks = total_unlock_calls();
        let before_active = active_locked_ranges();

        {
            let mut pin = unsafe { PinnedPageRange::lock_region(buf.as_ptr(), buf.len()) };
            match pin.status() {
                LockedStatus::Locked { len, .. } => {
                    assert!(*len >= buf.len() && len % page_size == 0);
                    assert!(pin.is_locked());
                    assert_eq!(pin.locked_bytes(), *len);
                    assert_eq!(total_lock_calls() - before_locks, 1);
                    assert_eq!(active_locked_ranges() - before_active, 1);
                    // Explicit unlock is idempotent and releases immediately.
                    pin.unlock_now().expect("munlock succeeds");
                    assert!(!pin.is_locked());
                    assert_eq!(pin.locked_bytes(), 0);
                    pin.unlock_now().expect("second unlock is no-op");
                }
                LockedStatus::Skipped { reason } => {
                    assert!(!reason.is_empty());
                    assert!(!pin.is_locked());
                }
            }
        }
        // Drop must never leak or double-unlock.
        assert_eq!(
            total_lock_calls() - before_locks,
            total_unlock_calls() - before_unlocks
        );
        assert_eq!(active_locked_ranges(), before_active);

        // Excessively large request is safely refused and returned as Skipped.
        let huge = unsafe { PinnedPageRange::lock_region(buf.as_ptr(), 1usize << 50) };
        assert!(matches!(huge.status(), LockedStatus::Skipped { .. }));
        assert!(!huge.is_locked());
    }
}
