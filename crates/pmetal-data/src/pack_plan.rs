//! Pure-`std` sequence packing planner and cumulative offset helpers.
//!
//! Operates strictly on sequence lengths so callers can plan packed rows and
//! compute `cu_seqlens` without depending on runtime or tensor crates.

use std::collections::BTreeSet;
use std::fmt;

/// Bin-packing algorithm for grouping sequences into packed rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PackPlanAlgorithm {
    /// Keep the input order; start a new row when the next sequence does not fit.
    Greedy,
    /// First-Fit Decreasing: longest first, each into the first row with room.
    #[default]
    FirstFitDecreasing,
    /// Best-Fit Decreasing: longest first, each into the tightest row with room.
    BestFitDecreasing,
}

/// One planned packed row: indices into the original sequence list and their
/// combined (capped) token count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedBin {
    /// Indices of the assigned sequences, in row layout order.
    pub items: Vec<u32>,
    /// Total tokens across `items` after capping each sequence to `cap`.
    pub total_tokens: usize,
}

/// Output of [`plan_bins`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackPlan {
    /// Planned packed rows (ordinary rows followed by any overflow rows).
    pub bins: Vec<PackedBin>,
    /// Number of input sequences longer than `cap` (truncated to `cap`).
    pub truncated: usize,
    /// Number of input sequences shorter than `min_length` (dropped).
    pub dropped: usize,
}

/// Errors produced by pure sequence packing planning and offset computation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackPlanError {
    /// Width/max_length was zero or exceeded `u32::MAX`.
    InvalidMaxLength(usize),
    /// Number of sequences exceeded `u32::MAX`.
    TooManySamples(usize),
    /// Sequence cap (`max_seq_length`) was zero.
    InvalidMaxSeqLength,
    /// Cumulative sequence offset exceeded `u32::MAX`.
    OffsetOverflow,
}

impl fmt::Display for PackPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMaxLength(value) => write!(
                f,
                "packing max_length must be between 1 and {}, got {value}",
                u32::MAX
            ),
            Self::TooManySamples(count) => write!(f, "cannot pack {count} samples at once"),
            Self::InvalidMaxSeqLength => write!(f, "packing max_seq_length must be >= 1"),
            Self::OffsetOverflow => {
                write!(
                    f,
                    "Packed batch total tokens exceed u32::MAX ({})",
                    u32::MAX
                )
            }
        }
    }
}

impl std::error::Error for PackPlanError {}

/// Leftmost-fit search over the free space of an open-ended list of rows.
///
/// A segment tree of free capacity, grown by doubling, so placing one sample
/// is `O(log rows)` instead of a scan of every row opened so far.
struct FirstFitTree {
    capacity: u32,
    /// Leaves in the tree, a power of two.
    leaves: usize,
    /// `tree[1]` is the maximum free space; leaves start at `tree[leaves]`.
    tree: Vec<u32>,
}

impl FirstFitTree {
    fn new(capacity: u32) -> Self {
        let mut tree = Self {
            capacity,
            leaves: 0,
            tree: Vec::new(),
        };
        tree.grow(64);
        tree
    }

    /// Resize to `leaves` leaves, keeping the free space already recorded.
    /// Every new leaf is an unopened, empty row.
    fn grow(&mut self, leaves: usize) {
        let old = std::mem::take(&mut self.tree);
        let old_leaves = self.leaves;
        self.leaves = leaves;
        self.tree = vec![self.capacity; 2 * leaves];
        if old_leaves > 0 {
            self.tree[leaves..leaves + old_leaves].copy_from_slice(&old[old_leaves..]);
        }
        for node in (1..leaves).rev() {
            self.tree[node] = self.tree[2 * node].max(self.tree[2 * node + 1]);
        }
    }

    /// Place `len` tokens in the first row with room, opening one if none has.
    /// Returns its index.
    fn place(&mut self, len: u32) -> usize {
        if self.tree[1] < len {
            self.grow(self.leaves * 2);
        }
        let mut node = 1;
        while node < self.leaves {
            node = if self.tree[2 * node] >= len {
                2 * node
            } else {
                2 * node + 1
            };
        }
        self.tree[node] -= len;
        let row = node - self.leaves;
        while node > 1 {
            node /= 2;
            self.tree[node] = self.tree[2 * node].max(self.tree[2 * node + 1]);
        }
        row
    }
}

/// Order-preserving next-fit: start a new row whenever the next item overflows.
pub(crate) fn plan_greedy(lens: &[(u32, usize)], capacity: usize) -> Vec<Vec<u32>> {
    let mut rows: Vec<Vec<u32>> = Vec::new();
    let mut used = 0;
    for &(index, len) in lens {
        match rows.last_mut() {
            Some(row) if used + len <= capacity => {
                row.push(index);
                used += len;
            }
            _ => {
                rows.push(vec![index]);
                used = len;
            }
        }
    }
    rows
}

/// First-fit over `lens` in the given order using a segment tree (`O(n log r)`).
pub(crate) fn plan_first_fit(lens: &[(u32, usize)], capacity: usize) -> Vec<Vec<u32>> {
    let mut tree = FirstFitTree::new(capacity as u32);
    let mut rows: Vec<Vec<u32>> = Vec::new();
    for &(index, len) in lens {
        let row = tree.place(len as u32);
        if row == rows.len() {
            rows.push(Vec::new());
        }
        rows[row].push(index);
    }
    rows
}

/// Best-fit over `lens` in the given order: pick the row with the least free
/// space that still holds the item, breaking ties by lowest row index.
pub(crate) fn plan_best_fit(lens: &[(u32, usize)], capacity: usize) -> Vec<Vec<u32>> {
    let mut rows: Vec<Vec<u32>> = Vec::new();
    // (free space, row) of every row with any left.
    let mut free: BTreeSet<(usize, usize)> = BTreeSet::new();
    for &(index, len) in lens {
        let fit = free.range((len, 0)..).next().copied();
        let (left, row) = match fit {
            Some((room, row)) => {
                free.remove(&(room, row));
                rows[row].push(index);
                (room - len, row)
            }
            None => {
                rows.push(vec![index]);
                (capacity - len, rows.len() - 1)
            }
        };
        if left > 0 {
            free.insert((left, row));
        }
    }
    rows
}

/// Plan packed bins from raw sequence lengths.
///
/// Sequences shorter than `min_length.max(1)` are dropped and sequences longer
/// than `cap` are counted as truncated and capped to `cap`. Sequences whose
/// capped length fits within `width` are bin-packed into rows of capacity
/// `width`; overflow sequences longer than `width` (up to `cap`) are bin-packed
/// together into rows of capacity `cap` rather than emitted as singletons.
pub fn plan_bins(
    lengths: &[usize],
    width: usize,
    cap: usize,
    min_length: usize,
    algorithm: PackPlanAlgorithm,
) -> Result<PackPlan, PackPlanError> {
    let RowPlan {
        rows,
        truncated,
        dropped,
    } = plan_rows(lengths.iter().copied(), width, cap, min_length, algorithm)?;
    let bins = rows
        .into_iter()
        .map(|items| {
            let total_tokens = items.iter().map(|&i| lengths[i as usize].min(cap)).sum();
            PackedBin {
                items,
                total_tokens,
            }
        })
        .collect();

    Ok(PackPlan {
        bins,
        truncated,
        dropped,
    })
}

pub(crate) struct RowPlan {
    pub(crate) rows: Vec<Vec<u32>>,
    pub(crate) truncated: usize,
    pub(crate) dropped: usize,
}

/// Training consumes row membership directly. Avoid materializing a length
/// array, computing totals and converting every row to a PackedBin and back.
pub(crate) fn plan_rows(
    lengths: impl ExactSizeIterator<Item = usize>,
    width: usize,
    cap: usize,
    min_length: usize,
    algorithm: PackPlanAlgorithm,
) -> Result<RowPlan, PackPlanError> {
    if width == 0 || width > u32::MAX as usize {
        return Err(PackPlanError::InvalidMaxLength(width));
    }
    if lengths.len() > u32::MAX as usize {
        return Err(PackPlanError::TooManySamples(lengths.len()));
    }
    if cap == 0 || cap > u32::MAX as usize {
        return Err(PackPlanError::InvalidMaxSeqLength);
    }

    let min_length = min_length.max(1);
    let (mut truncated, mut dropped) = (0, 0);
    let mut overflow_lens: Vec<(u32, usize)> = Vec::new();
    let mut lens: Vec<(u32, usize)> = Vec::with_capacity(lengths.len());
    for (index, len) in lengths.enumerate() {
        if len < min_length {
            dropped += 1;
            continue;
        }
        if len > cap {
            truncated += 1;
        }
        let capped = len.min(cap);
        if capped > width {
            overflow_lens.push((index as u32, capped));
        } else {
            lens.push((index as u32, capped));
        }
    }

    // Break ties by input index to preserve order without allocating sort scratch.
    let longest_first = |items: &mut Vec<(u32, usize)>| {
        items.sort_unstable_by_key(|&(index, len)| (std::cmp::Reverse(len), index));
    };
    let pack_with_algo = |mut items: Vec<(u32, usize)>, limit: usize| match algorithm {
        PackPlanAlgorithm::Greedy => plan_greedy(&items, limit),
        PackPlanAlgorithm::FirstFitDecreasing => {
            longest_first(&mut items);
            plan_first_fit(&items, limit)
        }
        PackPlanAlgorithm::BestFitDecreasing => {
            longest_first(&mut items);
            plan_best_fit(&items, limit)
        }
    };

    let mut rows = pack_with_algo(lens, width);
    if !overflow_lens.is_empty() {
        // Bin-pack overflow sequences together up to `cap` instead of
        // emitting singleton rows for every sequence longer than `width`.
        rows.extend(pack_with_algo(overflow_lens, cap));
    }

    Ok(RowPlan {
        rows,
        truncated,
        dropped,
    })
}

/// Build cumulative block lengths (`cu_seqlens[0] = 0`,
/// `cu_seqlens[i + 1] = cu_seqlens[i] + lengths[i]`), appending an optional
/// trailing padding block when `padding > 0`.
pub fn cu_seqlens(lengths: &[usize], padding: usize) -> Result<Vec<u32>, PackPlanError> {
    let extra = usize::from(padding > 0);
    let mut offsets = Vec::with_capacity(lengths.len() + 1 + extra);
    offsets.push(0u32);
    let mut running = 0u64;
    for &len in lengths {
        running = running
            .checked_add(len as u64)
            .ok_or(PackPlanError::OffsetOverflow)?;
        let val = u32::try_from(running).map_err(|_| PackPlanError::OffsetOverflow)?;
        offsets.push(val);
    }
    if padding > 0 {
        running = running
            .checked_add(padding as u64)
            .ok_or(PackPlanError::OffsetOverflow)?;
        let val = u32::try_from(running).map_err(|_| PackPlanError::OffsetOverflow)?;
        offsets.push(val);
    }
    Ok(offsets)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random_lengths(count: usize, max: usize, mut state: u64) -> Vec<usize> {
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                1 + ((state >> 33) as usize % max)
            })
            .collect()
    }

    #[test]
    fn first_fit_segment_tree_matches_linear_scan() {
        for (count, max, cap, seed) in [(500, 30, 64, 1), (2000, 100, 128, 2), (300, 7, 8, 3)] {
            let lens: Vec<(u32, usize)> = random_lengths(count, max, seed)
                .into_iter()
                .enumerate()
                .map(|(i, l)| (i as u32, l.min(cap)))
                .collect();
            let mut scanned: Vec<(usize, Vec<u32>)> = Vec::new();
            for &(index, len) in &lens {
                match scanned.iter_mut().find(|(used, _)| used + len <= cap) {
                    Some((used, row)) => {
                        *used += len;
                        row.push(index);
                    }
                    None => scanned.push((len, vec![index])),
                }
            }
            let scanned: Vec<Vec<u32>> = scanned.into_iter().map(|(_, row)| row).collect();
            assert_eq!(plan_first_fit(&lens, cap), scanned);
        }
    }

    #[test]
    fn plan_bins_handles_greedy_ffd_bfd_and_truncation() {
        let lengths = [8, 3, 7, 2, 5, 5];
        let ffd = plan_bins(&lengths, 10, 10, 1, PackPlanAlgorithm::FirstFitDecreasing).unwrap();
        let bfd = plan_bins(&lengths, 10, 10, 1, PackPlanAlgorithm::BestFitDecreasing).unwrap();
        let greedy = plan_bins(&lengths, 10, 10, 1, PackPlanAlgorithm::Greedy).unwrap();
        assert_eq!(ffd.bins.len(), 3);
        assert_eq!(bfd.bins.len(), 3);
        assert_eq!(greedy.bins.len(), 4);
        assert!(ffd.bins.iter().all(|b| b.total_tokens == 10));
        assert_eq!(greedy.bins[0].items, vec![0]);

        let over = plan_bins(
            &[15, 0, 5, 3],
            10,
            10,
            1,
            PackPlanAlgorithm::FirstFitDecreasing,
        )
        .unwrap();
        assert_eq!(over.truncated, 1);
        assert_eq!(over.dropped, 1);
        assert_eq!(over.bins.iter().map(|b| b.total_tokens).sum::<usize>(), 18);
    }

    #[test]
    fn plan_bins_packs_overflow_rows_up_to_cap() {
        let lengths = [100, 100, 100, 100, 1800, 1800, 1800, 1800];
        let plan = plan_bins(
            &lengths,
            256,
            4096,
            1,
            PackPlanAlgorithm::FirstFitDecreasing,
        )
        .unwrap();
        assert_eq!(plan.truncated, 0);
        assert_eq!(plan.dropped, 0);
        assert_eq!(plan.bins.len(), 4);
        assert!(plan.bins.iter().all(|b| b.total_tokens <= 4096));
        assert_eq!(plan.bins[0].total_tokens, 200);
        assert_eq!(plan.bins[1].total_tokens, 200);
        assert_eq!(plan.bins[2].total_tokens, 3600);
        assert_eq!(plan.bins[3].total_tokens, 3600);
    }

    #[test]
    fn cu_seqlens_builds_offsets_and_detects_overflow() {
        assert_eq!(cu_seqlens(&[3, 1], 4).unwrap(), vec![0, 3, 4, 8]);
        assert_eq!(cu_seqlens(&[2, 1, 3], 0).unwrap(), vec![0, 2, 3, 6]);
        assert_eq!(
            cu_seqlens(&[u32::MAX as usize, 1], 0),
            Err(PackPlanError::OffsetOverflow)
        );
    }

    #[test]
    fn plan_bins_validates_bounds() {
        assert_eq!(
            plan_bins(&[1], 0, 10, 1, PackPlanAlgorithm::Greedy),
            Err(PackPlanError::InvalidMaxLength(0))
        );
        assert_eq!(
            plan_bins(&[1], 10, 0, 1, PackPlanAlgorithm::Greedy),
            Err(PackPlanError::InvalidMaxSeqLength)
        );
    }
}
