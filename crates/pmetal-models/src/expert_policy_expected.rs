//! Expected-reuse MoE expert eviction policy and Unix page-residency helpers.
//!
//! - [`ExpectedReusePolicy`] tracks per-`(layer, expert)` exponentially decayed
//!   reuse scores, halving all scores every [`EXPECTED_REUSE_HALVING_INTERVAL`]
//!   (16) decode steps so eviction favors experts unlikely to be reused soon.
//! - [`mincore_pages_resident`] probes whether a virtual memory range is
//!   currently resident in physical RAM via `libc::mincore` (Unix/macOS).
//! - [`madvise_willneed`] / [`madvise_willneed_slice`] issue non-blocking
//!   `madvise(MADV_WILLNEED)` readahead hints on page-aligned ranges.

use std::collections::HashMap;

/// Decode-step interval at which [`ExpectedReusePolicy`] halves all reuse scores.
pub const EXPECTED_REUSE_HALVING_INTERVAL: u64 = 16;

/// Exponentially decayed expected-reuse eviction tracker for MoE experts.
#[derive(Debug, Clone, Default)]
pub struct ExpectedReusePolicy {
    scores: HashMap<(usize, usize), f64>,
    decode_steps: u64,
    halvings: u64,
}

impl ExpectedReusePolicy {
    /// Construct an empty policy tracker.
    pub fn new() -> Self {
        Self::default()
    }

    /// Current accumulated reuse score for `(layer, expert)`.
    pub fn score(&self, layer: usize, expert: usize) -> f64 {
        self.scores.get(&(layer, expert)).copied().unwrap_or(0.0)
    }

    /// Total decode steps recorded so far.
    pub fn decode_steps(&self) -> u64 {
        self.decode_steps
    }

    /// Number of halving sweeps performed so far.
    pub fn halvings(&self) -> u64 {
        self.halvings
    }

    /// Number of experts with positive tracked scores.
    pub fn tracked_len(&self) -> usize {
        self.scores.len()
    }

    /// Bump the expected reuse score for `(layer, expert)` by `weight`.
    pub fn record_access(&mut self, layer: usize, expert: usize, weight: f64) {
        if !(weight > 0.0 && weight.is_finite()) {
            return;
        }
        let entry = self.scores.entry((layer, expert)).or_insert(0.0);
        *entry += weight;
    }

    /// Advance the decode step clock, halving all scores every 16 steps.
    pub fn record_decode_step(&mut self) {
        self.decode_steps = self.decode_steps.saturating_add(1);
        if self
            .decode_steps
            .is_multiple_of(EXPECTED_REUSE_HALVING_INTERVAL)
        {
            self.halve_scores();
        }
    }

    /// Immediately halve all tracked reuse scores and drop negligible entries.
    pub fn halve_scores(&mut self) {
        self.halvings = self.halvings.saturating_add(1);
        self.scores.retain(|_, score| {
            *score *= 0.5;
            *score >= 1e-6
        });
    }

    /// Forget tracking state for `(layer, expert)`.
    pub fn remove(&mut self, layer: usize, expert: usize) {
        self.scores.remove(&(layer, expert));
    }

    /// Pick the candidate with the lowest expected reuse score (deterministic
    /// tie-break by smaller `(layer, expert)` key).
    pub fn pick_victim<I>(&self, candidates: I) -> Option<(usize, usize)>
    where
        I: IntoIterator<Item = (usize, usize)>,
    {
        let mut best: Option<((usize, usize), f64)> = None;
        for key in candidates {
            let s = self.score(key.0, key.1);
            let better = match best {
                None => true,
                Some((best_key, best_score)) => {
                    s < best_score || (s == best_score && key < best_key)
                }
            };
            if better {
                best = Some((key, s));
            }
        }
        best.map(|(key, _)| key)
    }
}

#[cfg(unix)]
fn page_aligned_range(ptr: *const u8, len: usize) -> Option<(*mut libc::c_void, usize, usize)> {
    if ptr.is_null() || len == 0 {
        return None;
    }
    // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions.
    #[allow(unsafe_code)]
    let raw_ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if raw_ps <= 0 {
        return None;
    }
    let page_size = raw_ps as usize;
    let addr = ptr as usize;
    let end = addr.checked_add(len)?;
    let aligned_start = addr & !(page_size - 1);
    let aligned_end = end.checked_add(page_size - 1)? & !(page_size - 1);
    let aligned_len = aligned_end.checked_sub(aligned_start)?;
    let pages = aligned_len / page_size;
    Some((aligned_start as *mut libc::c_void, aligned_len, pages))
}

/// Probe whether every virtual memory page covering `[ptr, ptr + len)` is
/// currently resident in physical RAM using `libc::mincore`.
///
/// Returns `Some(true)` if all pages report resident, `Some(false)` if any page
/// is not resident, or `None` on null/empty ranges, OS errors, or non-Unix targets.
pub fn mincore_pages_resident(ptr: *const u8, len: usize) -> Option<bool> {
    #[cfg(unix)]
    {
        let (aligned_ptr, aligned_len, pages) = page_aligned_range(ptr, len)?;
        if pages == 0 {
            return None;
        }
        #[cfg(target_vendor = "apple")]
        let mut vec: Vec<libc::c_char> = vec![0; pages];
        #[cfg(not(target_vendor = "apple"))]
        let mut vec: Vec<u8> = vec![0; pages];
        // SAFETY: `aligned_ptr` covers `aligned_len` page-aligned bytes, and
        // `vec` has length `(aligned_len + page_size - 1) / page_size`.
        #[allow(unsafe_code)]
        let rc = unsafe { libc::mincore(aligned_ptr, aligned_len, vec.as_mut_ptr()) };
        if rc != 0 {
            return None;
        }
        Some(vec.iter().all(|&entry| (entry & 1) != 0))
    }
    #[cfg(not(unix))]
    {
        let _ = (ptr, len);
        None
    }
}

/// Hint the OS kernel that pages covering `[ptr, ptr + len)` will be needed soon
/// via `madvise(MADV_WILLNEED)`. Returns `true` if the advisory call succeeded.
pub fn madvise_willneed(ptr: *const u8, len: usize) -> bool {
    #[cfg(unix)]
    {
        let Some((aligned_ptr, aligned_len, _)) = page_aligned_range(ptr, len) else {
            return false;
        };
        // SAFETY: `aligned_ptr` / `aligned_len` span the page-aligned range of
        // the caller-provided buffer; `MADV_WILLNEED` is a non-destructive hint.
        #[allow(unsafe_code)]
        let rc = unsafe { libc::madvise(aligned_ptr, aligned_len, libc::MADV_WILLNEED) };
        rc == 0
    }
    #[cfg(not(unix))]
    {
        let _ = (ptr, len);
        false
    }
}

/// Safe slice wrapper around [`madvise_willneed`].
pub fn madvise_willneed_slice(slice: &[u8]) -> bool {
    madvise_willneed(slice.as_ptr(), slice.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expected_reuse_halves_every_16_decode_steps_and_picks_lowest() {
        let mut policy = ExpectedReusePolicy::new();
        policy.record_access(0, 1, 8.0);
        policy.record_access(0, 2, 2.0);
        for _ in 0..15 {
            policy.record_decode_step();
            assert_eq!(policy.halvings(), 0);
        }
        assert!((policy.score(0, 1) - 8.0).abs() < 1e-12);
        policy.record_decode_step();
        assert_eq!(policy.halvings(), 1);
        assert!((policy.score(0, 1) - 4.0).abs() < 1e-12);
        assert!((policy.score(0, 2) - 1.0).abs() < 1e-12);
        assert_eq!(policy.pick_victim([(0, 1), (0, 2)]), Some((0, 2)));

        // After 16 more steps, a fresh access dominates the decayed entry.
        for _ in 0..16 {
            policy.record_decode_step();
        }
        assert_eq!(policy.halvings(), 2);
        policy.record_access(0, 2, 3.0);
        assert!((policy.score(0, 1) - 2.0).abs() < 1e-12);
        assert!((policy.score(0, 2) - 3.5).abs() < 1e-12);
        assert_eq!(policy.pick_victim([(0, 1), (0, 2)]), Some((0, 1)));
    }

    #[cfg(unix)]
    #[test]
    fn mincore_and_madvise_willneed_work_on_touched_pages() {
        let buf = vec![0x5Au8; 64 * 1024];
        assert!(madvise_willneed_slice(&buf));
        assert_eq!(mincore_pages_resident(buf.as_ptr(), buf.len()), Some(true));
        assert_eq!(mincore_pages_resident(std::ptr::null(), 4096), None);
        assert_eq!(mincore_pages_resident(buf.as_ptr(), 0), None);
        assert!(!madvise_willneed(std::ptr::null(), 4096));
    }
}
