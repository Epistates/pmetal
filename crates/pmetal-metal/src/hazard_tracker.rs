//! Intra-encoder RAW/WAR/WAW byte-range hazard tracking.
//!
//! Used by both [`crate::metal4_encoder::Metal4ComputeEncoder`] and
//! [`crate::arena::DirectMetalCommandBuffer`] / [`crate::arena::DispatchTable`]
//! to emit dispatch barriers only when actual buffer byte ranges overlap.

use objc2::runtime::ProtocolObject;
use objc2_metal::MTLBuffer;

/// Coalescing sorted set of half-open `[start, end)` `u64` intervals used for
/// intra-encoder RAW/WAR/WAW hazard tracking and sparse heap free-page maps
/// (zero external dependencies).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ByteRangeSet {
    /// Sorted, non-overlapping, non-adjacent half-open `(start, end)` intervals
    /// with `start < end`.
    ranges: Vec<(u64, u64)>,
}

impl ByteRangeSet {
    /// Create an empty interval set.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self { ranges: Vec::new() }
    }

    /// Clear all intervals while retaining allocated capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.ranges.clear();
    }

    /// Whether the set contains no intervals.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// Number of coalesced intervals currently stored.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.ranges.len()
    }

    /// Return the first coalesced interval, if any.
    #[inline]
    #[must_use]
    pub fn first(&self) -> Option<(u64, u64)> {
        self.ranges.first().copied()
    }

    /// Iterate over coalesced `(start, end)` intervals in ascending order.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.ranges.iter().copied()
    }

    /// Return `true` if `[start, end)` overlaps any stored interval.
    /// Empty intervals (`start >= end`) never overlap.
    #[inline]
    #[must_use]
    pub fn overlaps(&self, start: u64, end: u64) -> bool {
        if start >= end || self.ranges.is_empty() {
            return false;
        }
        // First interval whose `end > start`.
        let idx = self.ranges.partition_point(|&(_, r_end)| r_end <= start);
        if let Some(&(r_start, _)) = self.ranges.get(idx) {
            r_start < end
        } else {
            false
        }
    }

    /// Insert `[start, end)` and coalesce overlapping or adjacent intervals.
    pub fn insert(&mut self, mut start: u64, mut end: u64) {
        if start >= end {
            return;
        }
        // Find first interval with `r_end >= start` (adjacent or overlapping).
        let lo = self.ranges.partition_point(|&(_, r_end)| r_end < start);
        let mut hi = lo;
        while hi < self.ranges.len() && self.ranges[hi].0 <= end {
            start = start.min(self.ranges[hi].0);
            end = end.max(self.ranges[hi].1);
            hi += 1;
        }
        if lo == hi {
            self.ranges.insert(lo, (start, end));
        } else {
            self.ranges[lo] = (start, end);
            if hi > lo + 1 {
                self.ranges.drain((lo + 1)..hi);
            }
        }
    }

    /// Remove `[start, end)`, splitting any covering interval cleanly.
    pub fn remove(&mut self, start: u64, end: u64) {
        if start >= end || self.ranges.is_empty() {
            return;
        }
        let lo = self.ranges.partition_point(|&(_, r_end)| r_end <= start);
        let mut hi = lo;
        while hi < self.ranges.len() && self.ranges[hi].0 < end {
            hi += 1;
        }
        if lo == hi {
            return;
        }
        let first = self.ranges[lo];
        let last = self.ranges[hi - 1];
        let mut replacement = [(0u64, 0u64); 2];
        let mut count = 0usize;
        if first.0 < start {
            replacement[count] = (first.0, start);
            count += 1;
        }
        if last.1 > end {
            replacement[count] = (end, last.1);
            count += 1;
        }
        self.ranges
            .splice(lo..hi, replacement[..count].iter().copied());
    }
}

/// GPU virtual byte-range access descriptor for automatic intra-encoder
/// RAW/WAR/WAW hazard tracking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferAccess {
    /// Inclusive GPU virtual address or buffer-keyed byte start.
    pub start: u64,
    /// Exclusive GPU virtual address or buffer-keyed byte end.
    pub end: u64,
    /// `true` if the dispatch writes to `[start, end)`; `false` for read-only.
    pub write: bool,
}

impl BufferAccess {
    /// Create a read-only access covering `offset..offset+len` in `buffer`.
    #[inline]
    pub fn read_buffer(buffer: &ProtocolObject<dyn MTLBuffer>, offset: usize, len: usize) -> Self {
        let base = buffer.gpuAddress().wrapping_add(offset as u64);
        Self {
            start: base,
            end: base.saturating_add(len as u64),
            write: false,
        }
    }

    /// Create a write access covering `offset..offset+len` in `buffer`.
    #[inline]
    pub fn write_buffer(buffer: &ProtocolObject<dyn MTLBuffer>, offset: usize, len: usize) -> Self {
        let base = buffer.gpuAddress().wrapping_add(offset as u64);
        Self {
            start: base,
            end: base.saturating_add(len as u64),
            write: true,
        }
    }
}

/// Intra-encoder RAW/WAR/WAW byte-range hazard tracker.
#[derive(Debug, Clone, Default)]
pub struct HazardTracker {
    reads: ByteRangeSet,
    writes: ByteRangeSet,
    write_rows: Option<(u64, u64)>,
    barriers_emitted: usize,
}

impl HazardTracker {
    /// Create an empty hazard tracker.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Total barriers emitted since creation or last [`reset`](Self::reset).
    #[inline]
    #[must_use]
    pub fn barriers_emitted(&self) -> usize {
        self.barriers_emitted
    }

    /// Reset tracked read/write sets (does not reset `barriers_emitted`).
    #[inline]
    pub fn clear_ranges(&mut self) {
        self.reads.clear();
        self.writes.clear();
    }

    /// Full reset including barrier counter.
    #[inline]
    pub fn reset(&mut self) {
        self.reads.clear();
        self.writes.clear();
        self.write_rows = None;
        self.barriers_emitted = 0;
    }

    /// Scope strided row writes `(row_bytes, stride)` for partial-row hazard tracking.
    pub fn set_write_rows(&mut self, rows: Option<(u64, u64)>) {
        self.write_rows = rows;
    }

    /// Evaluate `accesses` against prior reads/writes. Returns `true` if a
    /// dispatch barrier is required (RAW, WAR, or WAW overlap detected), clears
    /// prior sets when triggered, and records the new accesses.
    pub fn record(&mut self, accesses: &[BufferAccess]) -> bool {
        let expanded: Vec<(u64, u64, bool)> = if let Some((row_bytes, stride)) = self.write_rows
            && stride > 0
            && row_bytes > 0
        {
            let mut v = Vec::with_capacity(accesses.len());
            for access in accesses {
                if access.write && access.end > access.start {
                    let mut cursor = access.start;
                    while cursor < access.end {
                        let r_end = cursor.saturating_add(row_bytes).min(access.end);
                        v.push((cursor, r_end, true));
                        match cursor.checked_add(stride) {
                            Some(next) if next > cursor => cursor = next,
                            _ => break,
                        }
                    }
                } else {
                    let end = access.end.max(access.start.saturating_add(1));
                    v.push((access.start, end, access.write));
                }
            }
            v
        } else {
            accesses
                .iter()
                .map(|a| (a.start, a.end.max(a.start.saturating_add(1)), a.write))
                .collect()
        };

        let needs_barrier = expanded.iter().any(|&(start, end, is_write)| {
            self.writes.overlaps(start, end) || (is_write && self.reads.overlaps(start, end))
        });
        if needs_barrier {
            self.reads.clear();
            self.writes.clear();
            self.barriers_emitted += 1;
        }
        for (start, end, is_write) in expanded {
            if is_write {
                self.writes.insert(start, end);
            } else {
                self.reads.insert(start, end);
            }
        }
        needs_barrier
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_range_set_coalesces_splits_and_detects_overlaps() {
        let mut s = ByteRangeSet::new();
        assert!(s.is_empty());
        assert!(!s.overlaps(0, 100));

        s.insert(10, 20);
        s.insert(20, 30); // adjacent -> merges into [10, 30)
        assert_eq!(s.len(), 1);
        assert_eq!(s.first(), Some((10, 30)));
        assert!(s.overlaps(5, 11));
        assert!(s.overlaps(29, 40));
        assert!(!s.overlaps(0, 10));
        assert!(!s.overlaps(30, 50));

        s.remove(15, 25); // splits into [10, 15) and [25, 30)
        assert_eq!(s.len(), 2);
        assert!(!s.overlaps(15, 25));
        assert!(s.overlaps(14, 16));
        assert!(s.overlaps(24, 26));
    }

    #[test]
    fn hazard_tracker_catches_raw_war_waw_and_skips_disjoint() {
        let mut t = HazardTracker::new();
        // Dispatch 1 writes [0, 64), reads [100, 164).
        assert!(!t.record(&[
            BufferAccess {
                start: 0,
                end: 64,
                write: true,
            },
            BufferAccess {
                start: 100,
                end: 164,
                write: false,
            },
        ]));
        // Dispatch 2 reads [100, 164) and writes [200, 264) -> RAR + disjoint: NO barrier.
        assert!(!t.record(&[
            BufferAccess {
                start: 100,
                end: 164,
                write: false,
            },
            BufferAccess {
                start: 200,
                end: 264,
                write: true,
            },
        ]));
        // Dispatch 3 reads [32, 48) -> RAW overlap with [0, 64): BARRIER.
        assert!(t.record(&[BufferAccess {
            start: 32,
            end: 48,
            write: false,
        }]));
        // Dispatch 4 writes [32, 48) -> WAR overlap with Dispatch 3 read: BARRIER.
        assert!(t.record(&[BufferAccess {
            start: 32,
            end: 48,
            write: true,
        }]));
        // Dispatch 5 writes [40, 80) -> WAW overlap with Dispatch 4 write: BARRIER.
        assert!(t.record(&[BufferAccess {
            start: 40,
            end: 80,
            write: true,
        }]));
        assert_eq!(t.barriers_emitted(), 3);
    }

    #[test]
    fn hazard_tracker_row_stride_avoids_false_positive_on_disjoint_rows() {
        let mut t = HazardTracker::new();
        t.set_write_rows(Some((16, 64)));
        assert!(!t.record(&[BufferAccess {
            start: 0,
            end: 128,
            write: true,
        }]));
        // Reading gap bytes [16, 64) does not overlap written rows [0, 16) or [64, 80).
        assert!(!t.record(&[BufferAccess {
            start: 16,
            end: 64,
            write: false,
        }]));
        // Reading [64, 72) overlaps second written row -> barrier.
        assert!(t.record(&[BufferAccess {
            start: 64,
            end: 72,
            write: false,
        }]));
    }
}
