//! Pure-`std` sequence packing planner and cumulative offset helpers.
//!
//! Operates strictly on sequence lengths so callers can plan packed rows and
//! compute `cu_seqlens` without depending on runtime or tensor crates.

use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap};
use std::fmt;

/// Policy for input sequences whose length exceeds the target row `width`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OverlongPolicy {
    /// Bin-pack sequences with `width < len <= cap` into overflow rows of
    /// capacity `cap`, truncating only sequences longer than `cap`.
    #[default]
    Overflow,
    /// Truncate every sequence longer than `width` down to `width` so no row
    /// exceeds `width`.
    Truncate,
    /// Drop every sequence longer than `width` instead of truncating or
    /// emitting overflow rows.
    Drop,
}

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

const FF_BLOCK: usize = 32;
const FF_STACK_BLOCKS: usize = 64; // covers up to 2,048 bins without heap spill
const BF_BITSET_WORDS: usize = 64; // covers free space 0..4096 on the stack
const BF_BITSET_MAX_CAP: usize = BF_BITSET_WORDS * 64;

trait RemScalar: Copy + Ord + Default {
    const ZERO: Self;
    const MAX_USIZE: usize;
    fn from_usize(v: usize) -> Self;
    fn to_usize(self) -> usize;
}

impl RemScalar for u8 {
    const ZERO: Self = 0;
    const MAX_USIZE: usize = u8::MAX as usize;
    #[inline]
    fn from_usize(v: usize) -> Self {
        v as u8
    }
    #[inline]
    fn to_usize(self) -> usize {
        usize::from(self)
    }
}

impl RemScalar for u16 {
    const ZERO: Self = 0;
    const MAX_USIZE: usize = u16::MAX as usize;
    #[inline]
    fn from_usize(v: usize) -> Self {
        v as u16
    }
    #[inline]
    fn to_usize(self) -> usize {
        usize::from(self)
    }
}

impl RemScalar for u32 {
    const ZERO: Self = 0;
    const MAX_USIZE: usize = u32::MAX as usize;
    #[inline]
    fn from_usize(v: usize) -> Self {
        v as u32
    }
    #[inline]
    fn to_usize(self) -> usize {
        self as usize
    }
}

/// Compact first-fit tracker storing one remaining-capacity value per bin plus
/// a per-32-bin block maximum kept on the stack for up to 2,048 bins.
struct CompactFirstFit<T: RemScalar> {
    cap: usize,
    rem: Vec<T>,
    stack_max: [T; FF_STACK_BLOCKS],
    spill_max: Vec<T>,
}

impl<T: RemScalar> CompactFirstFit<T> {
    fn new(cap: usize, est_bins: usize) -> Self {
        Self {
            cap,
            rem: Vec::with_capacity(est_bins),
            stack_max: [T::ZERO; FF_STACK_BLOCKS],
            spill_max: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.rem.clear();
        self.stack_max.fill(T::ZERO);
        self.spill_max.clear();
    }

    #[inline]
    fn num_blocks(&self) -> usize {
        self.rem.len().div_ceil(FF_BLOCK)
    }

    #[inline]
    fn get_block_max(&self, b: usize) -> T {
        if b < FF_STACK_BLOCKS {
            self.stack_max[b]
        } else {
            self.spill_max[b - FF_STACK_BLOCKS]
        }
    }

    #[inline]
    fn set_block_max(&mut self, b: usize, val: T) {
        if b < FF_STACK_BLOCKS {
            self.stack_max[b] = val;
        } else {
            let idx = b - FF_STACK_BLOCKS;
            if idx == self.spill_max.len() {
                self.spill_max.push(val);
            } else {
                self.spill_max[idx] = val;
            }
        }
    }

    fn place(&mut self, len: usize) -> usize {
        // When `cap == T::MAX + 1` (only selected when all items are non-zero),
        // a full-capacity item would wrap to 0 in `T`, and no open bin has full room.
        if len > T::MAX_USIZE {
            let row = self.rem.len();
            self.rem.push(T::ZERO);
            if row.is_multiple_of(FF_BLOCK) {
                self.set_block_max(row / FF_BLOCK, T::ZERO);
            }
            return row;
        }
        let len_t = T::from_usize(len);
        let blocks = self.num_blocks();
        let mut found_block = None;
        for b in 0..blocks {
            if self.get_block_max(b) >= len_t {
                found_block = Some(b);
                break;
            }
        }
        if let Some(b) = found_block {
            let start = b * FF_BLOCK;
            let end = (start + FF_BLOCK).min(self.rem.len());
            let mut row = start;
            for (offset, &v) in self.rem[start..end].iter().enumerate() {
                if v >= len_t {
                    row = start + offset;
                    break;
                }
            }
            let new_rem = T::from_usize(self.rem[row].to_usize() - len);
            self.rem[row] = new_rem;
            let mut bmax = T::ZERO;
            for &v in &self.rem[start..end] {
                if v > bmax {
                    bmax = v;
                }
            }
            self.set_block_max(b, bmax);
            row
        } else {
            let row = self.rem.len();
            let left = T::from_usize(self.cap - len);
            self.rem.push(left);
            let b = row / FF_BLOCK;
            if row.is_multiple_of(FF_BLOCK) || left > self.get_block_max(b) {
                self.set_block_max(b, left);
            }
            row
        }
    }
}

/// Compact best-fit tracker for capacities up to 4,096 with non-zero item
/// lengths: a 4,096-bit stack occupancy bitmap plus `O(1)` per-bucket freelist
/// heads (`BF16_EMPTY` = empty, unflagged = single row index, `BF16_MULTI_TAG`
/// = index into a min-heap pool for colliding buckets). Preserves exact
/// lowest-row-index tie breaking without any `O(N^2)` linear scan, using
/// `u16` heads by default and promoting to `u32` only past 32,767 rows.
const BF_EMPTY: u32 = u32::MAX;
const BF_MULTI_TAG: u32 = 1 << 31;

struct CompactBestFit<T: RemScalar> {
    cap: usize,
    words: usize,
    next_row: u32,
    /// Single-occupant row index per remaining-capacity bucket, or `BF_EMPTY`,
    /// or `BF_MULTI_TAG | slot` pointing into `multi`.
    heads: Vec<u16>,
    /// Overflow min-heaps for buckets that hold two or more rows.
    multi: Vec<BinaryHeap<Reverse<u32>>>,
    /// Fallback `u32` head table only if a caller creates `>= 32_767` rows.
    heads_wide: Vec<u32>,
    bits: [u64; BF_BITSET_WORDS],
    _marker: std::marker::PhantomData<T>,
}

const BF16_EMPTY: u16 = u16::MAX;
const BF16_MULTI_TAG: u16 = 1 << 15;

impl<T: RemScalar> CompactBestFit<T> {
    fn new(cap: usize, _est_bins: usize) -> Self {
        Self {
            cap,
            words: cap.div_ceil(64).min(BF_BITSET_WORDS),
            next_row: 0,
            heads: vec![BF16_EMPTY; cap],
            multi: Vec::new(),
            heads_wide: Vec::new(),
            bits: [0u64; BF_BITSET_WORDS],
            _marker: std::marker::PhantomData,
        }
    }

    fn reset(&mut self) {
        self.next_row = 0;
        if self.heads_wide.is_empty() {
            self.heads.fill(BF16_EMPTY);
        } else {
            self.heads_wide.fill(BF_EMPTY);
        }
        for heap in &mut self.multi {
            heap.clear();
        }
        self.bits[..self.words].fill(0);
    }

    fn promote_to_wide(&mut self) {
        let mut wide = Vec::with_capacity(self.cap);
        for &h in &self.heads {
            if h == BF16_EMPTY {
                wide.push(BF_EMPTY);
            } else if (h & BF16_MULTI_TAG) == 0 {
                wide.push(u32::from(h));
            } else {
                wide.push(BF_MULTI_TAG | u32::from(h & !BF16_MULTI_TAG));
            }
        }
        self.heads = Vec::new();
        self.heads_wide = wide;
    }

    #[inline]
    fn find_room(&self, len: usize) -> Option<usize> {
        let mut w = len / 64;
        if w >= self.words {
            return None;
        }
        let mut mask = self.bits[w] & (!0u64 << (len & 63));
        loop {
            if mask != 0 {
                return Some(w * 64 + mask.trailing_zeros() as usize);
            }
            w += 1;
            if w >= self.words {
                return None;
            }
            mask = self.bits[w];
        }
    }

    #[inline]
    fn push_multi(&mut self, first: u32, second: u32) -> usize {
        if let Some(idx) = self.multi.iter().position(BinaryHeap::is_empty) {
            let heap = &mut self.multi[idx];
            heap.push(Reverse(first));
            heap.push(Reverse(second));
            idx
        } else {
            let mut heap = BinaryHeap::new();
            heap.push(Reverse(first));
            heap.push(Reverse(second));
            let idx = self.multi.len();
            self.multi.push(heap);
            idx
        }
    }

    #[inline]
    fn push_bucket(&mut self, room: usize, row: u32) {
        if self.heads_wide.is_empty() && row >= u32::from(BF16_MULTI_TAG) {
            self.promote_to_wide();
        }
        if self.heads_wide.is_empty() {
            let head = self.heads[room];
            if head == BF16_EMPTY {
                self.heads[room] = row as u16;
                self.bits[room / 64] |= 1u64 << (room & 63);
            } else if (head & BF16_MULTI_TAG) == 0 {
                let slot = self.push_multi(u32::from(head), row);
                if slot >= usize::from(BF16_MULTI_TAG) {
                    self.promote_to_wide();
                    self.heads_wide[room] = BF_MULTI_TAG | (slot as u32);
                } else {
                    self.heads[room] = BF16_MULTI_TAG | (slot as u16);
                }
            } else {
                let slot = usize::from(head & !BF16_MULTI_TAG);
                self.multi[slot].push(Reverse(row));
            }
        } else {
            let head = self.heads_wide[room];
            if head == BF_EMPTY {
                self.heads_wide[room] = row;
                self.bits[room / 64] |= 1u64 << (room & 63);
            } else if (head & BF_MULTI_TAG) == 0 {
                let slot = self.push_multi(head, row);
                self.heads_wide[room] = BF_MULTI_TAG | (slot as u32);
            } else {
                let slot = (head & !BF_MULTI_TAG) as usize;
                self.multi[slot].push(Reverse(row));
            }
        }
    }

    #[inline]
    fn pop_bucket(&mut self, room: usize) -> u32 {
        if self.heads_wide.is_empty() {
            let head = self.heads[room];
            if (head & BF16_MULTI_TAG) == 0 {
                self.heads[room] = BF16_EMPTY;
                self.bits[room / 64] &= !(1u64 << (room & 63));
                u32::from(head)
            } else {
                let slot = usize::from(head & !BF16_MULTI_TAG);
                let row = self.multi[slot].pop().map_or(BF_EMPTY, |Reverse(r)| r);
                if self.multi[slot].len() == 1 {
                    if let Some(Reverse(last)) = self.multi[slot].pop() {
                        if last < u32::from(BF16_MULTI_TAG) {
                            self.heads[room] = last as u16;
                        } else {
                            self.promote_to_wide();
                            self.heads_wide[room] = last;
                        }
                    }
                } else if self.multi[slot].is_empty() {
                    self.heads[room] = BF16_EMPTY;
                    self.bits[room / 64] &= !(1u64 << (room & 63));
                }
                row
            }
        } else {
            let head = self.heads_wide[room];
            if (head & BF_MULTI_TAG) == 0 {
                self.heads_wide[room] = BF_EMPTY;
                self.bits[room / 64] &= !(1u64 << (room & 63));
                head
            } else {
                let slot = (head & !BF_MULTI_TAG) as usize;
                let row = self.multi[slot].pop().map_or(BF_EMPTY, |Reverse(r)| r);
                if self.multi[slot].len() == 1 {
                    if let Some(Reverse(last)) = self.multi[slot].pop() {
                        self.heads_wide[room] = last;
                    }
                } else if self.multi[slot].is_empty() {
                    self.heads_wide[room] = BF_EMPTY;
                    self.bits[room / 64] &= !(1u64 << (room & 63));
                }
                row
            }
        }
    }

    fn place(&mut self, len: usize) -> usize {
        if let Some(room) = self.find_room(len) {
            let row = self.pop_bucket(room);
            let left = room - len;
            if left > 0 {
                self.push_bucket(left, row);
            }
            row as usize
        } else {
            let row = self.next_row;
            self.next_row += 1;
            let left = self.cap - len;
            if left > 0 {
                self.push_bucket(left, row);
            }
            row as usize
        }
    }
}

/// Exact lower bound on bin count: `max(ceil(total / cap), count(len > cap / 2))`.
fn estimate_bins(total_tokens: u128, gt_half: usize, capacity: usize, item_count: usize) -> usize {
    if item_count == 0 {
        return 0;
    }
    let cap = u128::from(capacity.max(1) as u64);
    let area_lb = total_tokens.div_ceil(cap).min(item_count as u128) as usize;
    area_lb.max(gt_half).max(1)
}

#[inline]
fn count_hint(est: usize, item_count: usize) -> usize {
    (est + est / 8).min(item_count).max(est)
}

/// Count how many rows next-fit needs on `(index, len)` items.
fn count_greedy_rows(lens: &[(u32, usize)], capacity: usize) -> usize {
    let mut rows = 0usize;
    let mut used = 0usize;
    let mut has_row = false;
    for &(_, len) in lens {
        if has_row && used + len <= capacity {
            used += len;
        } else {
            rows += 1;
            used = len;
            has_row = true;
        }
    }
    rows
}

/// Order-preserving next-fit: start a new row whenever the next item overflows.
pub(crate) fn plan_greedy(lens: &[(u32, usize)], capacity: usize) -> Vec<Vec<u32>> {
    let row_count = count_greedy_rows(lens, capacity);
    let mut rows: Vec<Vec<u32>> = Vec::with_capacity(row_count);
    let mut start = 0usize;
    while start < lens.len() {
        let mut used = lens[start].1;
        let mut end = start + 1;
        while end < lens.len() && used + lens[end].1 <= capacity {
            used += lens[end].1;
            end += 1;
        }
        let mut row = Vec::with_capacity(end - start);
        for &(index, _) in &lens[start..end] {
            row.push(index);
        }
        rows.push(row);
        start = end;
    }
    rows
}

/// Pack compact `(len, index)` keys sorted descending by `len`, ascending by `index`.
#[inline]
fn pack_sort_key(index: u32, len: u32) -> u64 {
    (u64::from(u32::MAX - len) << 32) | u64::from(index)
}

#[inline]
fn unpack_sort_key(key: u64) -> (u32, u32) {
    let len = u32::MAX - (key >> 32) as u32;
    let index = key as u32;
    (index, len)
}

/// Two-pass first-fit over `(index, len)` items using `CompactFirstFit<T>`.
fn first_fit_rows<T: RemScalar>(
    lens: &[(u32, usize)],
    capacity: usize,
    est: usize,
) -> Vec<Vec<u32>> {
    let hint = count_hint(est, lens.len());
    let mut tracker = CompactFirstFit::<T>::new(capacity, hint);
    if lens.len() <= usize::from(u16::MAX) {
        let mut counts: Vec<u16> = Vec::with_capacity(hint);
        for &(_, len) in lens {
            let row = tracker.place(len);
            if row == counts.len() {
                counts.push(1);
            } else {
                counts[row] += 1;
            }
        }
        let mut rows: Vec<Vec<u32>> = Vec::with_capacity(counts.len());
        for &c in &counts {
            rows.push(Vec::with_capacity(usize::from(c)));
        }
        drop(counts);
        tracker.reset();
        for &(index, len) in lens {
            let row = tracker.place(len);
            rows[row].push(index);
        }
        rows
    } else {
        let mut counts: Vec<u32> = Vec::with_capacity(hint);
        for &(_, len) in lens {
            let row = tracker.place(len);
            if row == counts.len() {
                counts.push(1);
            } else {
                counts[row] += 1;
            }
        }
        let mut rows: Vec<Vec<u32>> = Vec::with_capacity(counts.len());
        for &c in &counts {
            rows.push(Vec::with_capacity(c as usize));
        }
        drop(counts);
        tracker.reset();
        for &(index, len) in lens {
            let row = tracker.place(len);
            rows[row].push(index);
        }
        rows
    }
}

/// Two-pass best-fit over `(index, len)` items using `CompactBestFit<T>`.
fn best_fit_rows<T: RemScalar>(
    lens: &[(u32, usize)],
    capacity: usize,
    est: usize,
) -> Vec<Vec<u32>> {
    let hint = count_hint(est, lens.len());
    let mut tracker = CompactBestFit::<T>::new(capacity, hint);
    if lens.len() <= usize::from(u16::MAX) {
        let mut counts: Vec<u16> = Vec::with_capacity(hint);
        for &(_, len) in lens {
            let row = tracker.place(len);
            if row == counts.len() {
                counts.push(1);
            } else {
                counts[row] += 1;
            }
        }
        let mut rows: Vec<Vec<u32>> = Vec::with_capacity(counts.len());
        for &c in &counts {
            rows.push(Vec::with_capacity(usize::from(c)));
        }
        drop(counts);
        tracker.reset();
        for &(index, len) in lens {
            let row = tracker.place(len);
            rows[row].push(index);
        }
        rows
    } else {
        let mut counts: Vec<u32> = Vec::with_capacity(hint);
        for &(_, len) in lens {
            let row = tracker.place(len);
            if row == counts.len() {
                counts.push(1);
            } else {
                counts[row] += 1;
            }
        }
        let mut rows: Vec<Vec<u32>> = Vec::with_capacity(counts.len());
        for &c in &counts {
            rows.push(Vec::with_capacity(c as usize));
        }
        drop(counts);
        tracker.reset();
        for &(index, len) in lens {
            let row = tracker.place(len);
            rows[row].push(index);
        }
        rows
    }
}

/// First-fit over `lens` in the given order using a compact block-max tracker.
pub(crate) fn plan_first_fit(lens: &[(u32, usize)], capacity: usize) -> Vec<Vec<u32>> {
    if lens.is_empty() {
        return Vec::new();
    }
    let half = capacity / 2;
    let mut total = 0u128;
    let mut gt_half = 0usize;
    let mut all_nonzero = true;
    for &(_, l) in lens {
        total += l as u128;
        if l > half {
            gt_half += 1;
        }
        if l == 0 {
            all_nonzero = false;
        }
    }
    let est = estimate_bins(total, gt_half, capacity, lens.len());
    if capacity <= usize::from(u8::MAX) || (capacity == usize::from(u8::MAX) + 1 && all_nonzero) {
        first_fit_rows::<u8>(lens, capacity, est)
    } else if capacity <= usize::from(u16::MAX)
        || (capacity == usize::from(u16::MAX) + 1 && all_nonzero)
    {
        first_fit_rows::<u16>(lens, capacity, est)
    } else {
        first_fit_rows::<u32>(lens, capacity, est)
    }
}

/// Best-fit over `lens` in the given order: pick the row with the least free
/// space that still holds the item, breaking ties by lowest row index.
pub(crate) fn plan_best_fit(lens: &[(u32, usize)], capacity: usize) -> Vec<Vec<u32>> {
    if lens.is_empty() {
        return Vec::new();
    }
    let half = capacity / 2;
    let mut total = 0u128;
    let mut gt_half = 0usize;
    let mut all_nonzero = true;
    for &(_, l) in lens {
        total += l as u128;
        if l > half {
            gt_half += 1;
        }
        if l == 0 {
            all_nonzero = false;
        }
    }
    let est = estimate_bins(total, gt_half, capacity, lens.len());
    if all_nonzero && capacity <= BF_BITSET_MAX_CAP {
        return if capacity <= usize::from(u8::MAX) + 1 {
            best_fit_rows::<u8>(lens, capacity, est)
        } else {
            best_fit_rows::<u16>(lens, capacity, est)
        };
    }

    if capacity <= u32::MAX as usize && lens.len() <= u32::MAX as usize {
        let cap32 = capacity as u32;
        let mut free: BTreeSet<u64> = BTreeSet::new();
        let hint = count_hint(est, lens.len());
        let mut assigned = Vec::with_capacity(lens.len());
        let mut counts: Vec<u32> = Vec::with_capacity(hint);
        for &(_, len) in lens {
            let len32 = len as u32;
            let fit = free.range((u64::from(len32) << 32)..).next().copied();
            let (left, row) = match fit {
                Some(entry) => {
                    free.remove(&entry);
                    let room = (entry >> 32) as u32;
                    let row = entry as u32;
                    counts[row as usize] += 1;
                    (room - len32, row)
                }
                None => {
                    let row = counts.len() as u32;
                    counts.push(1);
                    (cap32 - len32, row)
                }
            };
            assigned.push(row);
            if left > 0 {
                free.insert((u64::from(left) << 32) | u64::from(row));
            }
        }
        let mut rows: Vec<Vec<u32>> = Vec::with_capacity(counts.len());
        for &c in &counts {
            rows.push(Vec::with_capacity(c as usize));
        }
        for (&(index, _), row) in lens.iter().zip(assigned) {
            rows[row as usize].push(index);
        }
        return rows;
    }

    let mut rows: Vec<Vec<u32>> = Vec::new();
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

/// Count per-bin item counts for a sorted `u16` index slice using a compact tracker.
fn count_sorted_indices_ff<T: RemScalar>(
    indices: &[u16],
    lengths: &[usize],
    cap: usize,
    limit: usize,
    est: usize,
) -> (CompactFirstFit<T>, Vec<u16>) {
    let hint = count_hint(est, indices.len());
    let mut tracker = CompactFirstFit::<T>::new(limit, hint);
    let mut counts: Vec<u16> = Vec::with_capacity(hint);
    for &idx in indices {
        let len = lengths[usize::from(idx)].min(cap);
        let row = tracker.place(len);
        if row == counts.len() {
            counts.push(1);
        } else {
            counts[row] += 1;
        }
    }
    (tracker, counts)
}

fn fill_sorted_indices_ff<T: RemScalar>(
    indices: &[u16],
    lengths: &[usize],
    cap: usize,
    tracker: &mut CompactFirstFit<T>,
    bins: &mut [PackedBin],
) {
    tracker.reset();
    for &idx in indices {
        let len = lengths[usize::from(idx)].min(cap);
        let row = tracker.place(len);
        bins[row].items.push(u32::from(idx));
        bins[row].total_tokens += len;
    }
}

fn count_sorted_indices_bf<T: RemScalar>(
    indices: &[u16],
    lengths: &[usize],
    cap: usize,
    limit: usize,
    est: usize,
) -> (CompactBestFit<T>, Vec<u16>) {
    let hint = count_hint(est, indices.len());
    let mut tracker = CompactBestFit::<T>::new(limit, hint);
    let mut counts: Vec<u16> = Vec::with_capacity(hint);
    for &idx in indices {
        let len = lengths[usize::from(idx)].min(cap);
        let row = tracker.place(len);
        if row == counts.len() {
            counts.push(1);
        } else {
            counts[row] += 1;
        }
    }
    (tracker, counts)
}

fn fill_sorted_indices_bf<T: RemScalar>(
    indices: &[u16],
    lengths: &[usize],
    cap: usize,
    tracker: &mut CompactBestFit<T>,
    bins: &mut [PackedBin],
) {
    tracker.reset();
    for &idx in indices {
        let len = lengths[usize::from(idx)].min(cap);
        let row = tracker.place(len);
        bins[row].items.push(u32::from(idx));
        bins[row].total_tokens += len;
    }
}

enum GroupTracker {
    Empty,
    FfU8(CompactFirstFit<u8>),
    FfU16(CompactFirstFit<u16>),
    FfU32(CompactFirstFit<u32>),
    BfU8(CompactBestFit<u8>),
    BfU16(CompactBestFit<u16>),
}

impl GroupTracker {
    fn count(
        indices: &[u16],
        lengths: &[usize],
        cap: usize,
        limit: usize,
        est: usize,
        algorithm: PackPlanAlgorithm,
    ) -> (Self, Vec<u16>) {
        if indices.is_empty() {
            return (Self::Empty, Vec::new());
        }
        match algorithm {
            PackPlanAlgorithm::FirstFitDecreasing => {
                if limit <= usize::from(u8::MAX) + 1 {
                    let (t, c) = count_sorted_indices_ff::<u8>(indices, lengths, cap, limit, est);
                    (Self::FfU8(t), c)
                } else if limit <= usize::from(u16::MAX) + 1 {
                    let (t, c) = count_sorted_indices_ff::<u16>(indices, lengths, cap, limit, est);
                    (Self::FfU16(t), c)
                } else {
                    let (t, c) = count_sorted_indices_ff::<u32>(indices, lengths, cap, limit, est);
                    (Self::FfU32(t), c)
                }
            }
            PackPlanAlgorithm::BestFitDecreasing => {
                if limit <= usize::from(u8::MAX) + 1 {
                    let (t, c) = count_sorted_indices_bf::<u8>(indices, lengths, cap, limit, est);
                    (Self::BfU8(t), c)
                } else {
                    let (t, c) = count_sorted_indices_bf::<u16>(indices, lengths, cap, limit, est);
                    (Self::BfU16(t), c)
                }
            }
            PackPlanAlgorithm::Greedy => unreachable!("greedy uses slice fast path"),
        }
    }

    fn fill(&mut self, indices: &[u16], lengths: &[usize], cap: usize, bins: &mut [PackedBin]) {
        match self {
            Self::Empty => {}
            Self::FfU8(t) => fill_sorted_indices_ff(indices, lengths, cap, t, bins),
            Self::FfU16(t) => fill_sorted_indices_ff(indices, lengths, cap, t, bins),
            Self::FfU32(t) => fill_sorted_indices_ff(indices, lengths, cap, t, bins),
            Self::BfU8(t) => fill_sorted_indices_bf(indices, lengths, cap, t, bins),
            Self::BfU16(t) => fill_sorted_indices_bf(indices, lengths, cap, t, bins),
        }
    }
}

/// Assign sorted `u64` keys in place (fallback for `lengths.len() > u16::MAX`
/// or `BestFitDecreasing` with `limit > BF_BITSET_MAX_CAP`).
fn assign_keys_in_place(
    keys: &mut [u64],
    total_tokens: u128,
    gt_half: usize,
    limit: u32,
    algorithm: PackPlanAlgorithm,
) -> Vec<u32> {
    if keys.is_empty() {
        return Vec::new();
    }
    let est = estimate_bins(total_tokens, gt_half, limit as usize, keys.len());
    let mut counts: Vec<u32> = Vec::with_capacity(count_hint(est, keys.len()));
    match algorithm {
        PackPlanAlgorithm::FirstFitDecreasing => {
            let mut tree = CompactFirstFit::<u32>::new(limit as usize, count_hint(est, keys.len()));
            for slot in keys.iter_mut() {
                let (index, len) = unpack_sort_key(*slot);
                let row = tree.place(len as usize);
                if row == counts.len() {
                    counts.push(1);
                } else {
                    counts[row] += 1;
                }
                *slot = (u64::from(row as u32) << 32) | u64::from(index);
            }
        }
        PackPlanAlgorithm::BestFitDecreasing => {
            let mut free: BTreeSet<u64> = BTreeSet::new();
            for slot in keys.iter_mut() {
                let (index, len) = unpack_sort_key(*slot);
                let key_lo = u64::from(len) << 32;
                let fit = free.range(key_lo..).next().copied();
                let (left, row) = match fit {
                    Some(entry) => {
                        free.remove(&entry);
                        let room = (entry >> 32) as u32;
                        let row = entry as u32;
                        counts[row as usize] += 1;
                        (room - len, row)
                    }
                    None => {
                        let row = counts.len() as u32;
                        counts.push(1);
                        (limit - len, row)
                    }
                };
                if left > 0 {
                    free.insert((u64::from(left) << 32) | u64::from(row));
                }
                *slot = (u64::from(row) << 32) | u64::from(index);
            }
        }
        PackPlanAlgorithm::Greedy => unreachable!("greedy uses slice fast path"),
    }
    counts
}

/// Count greedy bins over a filtered slice without allocating item buffers.
fn count_greedy_slice(
    lengths: &[usize],
    min_length: usize,
    width: usize,
    cap: usize,
    overflow: bool,
) -> usize {
    let mut rows = 0usize;
    let mut used = 0usize;
    let mut has_row = false;
    let limit = if overflow { cap } else { width };
    for &len in lengths {
        if len < min_length {
            continue;
        }
        let capped = len.min(cap);
        if (capped > width) != overflow {
            continue;
        }
        if has_row && used + capped <= limit {
            used += capped;
        } else {
            rows += 1;
            used = capped;
            has_row = true;
        }
    }
    rows
}

/// Emit exact-sized greedy `PackedBin`s directly from `lengths`.
fn emit_greedy_slice(
    lengths: &[usize],
    min_length: usize,
    width: usize,
    cap: usize,
    overflow: bool,
    out: &mut Vec<PackedBin>,
) {
    let limit = if overflow { cap } else { width };
    let mut start = 0usize;
    while start < lengths.len() {
        let len = lengths[start];
        if len < min_length || (len.min(cap) > width) != overflow {
            start += 1;
            continue;
        }
        let mut used = len.min(cap);
        let mut count = 1usize;
        let mut end = start + 1;
        while end < lengths.len() {
            let next = lengths[end];
            if next >= min_length {
                let capped = next.min(cap);
                if (capped > width) == overflow {
                    if used + capped > limit {
                        break;
                    }
                    used += capped;
                    count += 1;
                }
            }
            end += 1;
        }
        let mut items = Vec::with_capacity(count);
        for (idx, &raw) in lengths[start..end].iter().enumerate() {
            if raw >= min_length && (raw.min(cap) > width) == overflow {
                items.push((start + idx) as u32);
            }
        }
        out.push(PackedBin {
            items,
            total_tokens: used,
        });
        start = end;
    }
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
    plan_bins_with_policy(
        lengths,
        width,
        cap,
        min_length,
        algorithm,
        OverlongPolicy::Overflow,
    )
}

/// Plan packed bins from raw sequence lengths with an explicit
/// [`OverlongPolicy`] governing sequences longer than `width`.
pub fn plan_bins_with_policy(
    lengths: &[usize],
    width: usize,
    cap: usize,
    min_length: usize,
    algorithm: PackPlanAlgorithm,
    overlong_policy: OverlongPolicy,
) -> Result<PackPlan, PackPlanError> {
    if width == 0 || width > u32::MAX as usize {
        return Err(PackPlanError::InvalidMaxLength(width));
    }
    if lengths.len() > u32::MAX as usize {
        return Err(PackPlanError::TooManySamples(lengths.len()));
    }
    if cap == 0 || cap > u32::MAX as usize {
        return Err(PackPlanError::InvalidMaxSeqLength);
    }

    let cap = match overlong_policy {
        OverlongPolicy::Overflow => cap,
        OverlongPolicy::Truncate => cap.min(width),
        OverlongPolicy::Drop => cap,
    };
    let drop_overlong = overlong_policy == OverlongPolicy::Drop;
    let min_length = min_length.max(1);
    let half_w = width / 2;
    let half_c = cap / 2;
    let mut truncated = 0usize;
    let mut dropped = 0usize;
    let mut normal_count = 0usize;
    let mut overflow_count = 0usize;
    let mut normal_tokens = 0u128;
    let mut overflow_tokens = 0u128;
    let mut normal_gt_half = 0usize;
    let mut overflow_gt_half = 0usize;

    for &len in lengths {
        if len < min_length || (drop_overlong && len > width) {
            dropped += 1;
            continue;
        }
        if len > cap {
            truncated += 1;
        }
        let capped = len.min(cap);
        if capped > width {
            overflow_count += 1;
            overflow_tokens += capped as u128;
            if capped > half_c {
                overflow_gt_half += 1;
            }
        } else {
            normal_count += 1;
            normal_tokens += capped as u128;
            if capped > half_w {
                normal_gt_half += 1;
            }
        }
    }

    let bins = if algorithm == PackPlanAlgorithm::Greedy {
        let n_rows = if normal_count > 0 {
            count_greedy_slice(lengths, min_length, width, cap, false)
        } else {
            0
        };
        let o_rows = if overflow_count > 0 && !drop_overlong {
            count_greedy_slice(lengths, min_length, width, cap, true)
        } else {
            0
        };
        let mut bins = Vec::with_capacity(n_rows + o_rows);
        if normal_count > 0 {
            emit_greedy_slice(lengths, min_length, width, cap, false, &mut bins);
        }
        if overflow_count > 0 && !drop_overlong {
            emit_greedy_slice(lengths, min_length, width, cap, true, &mut bins);
        }
        bins
    } else if lengths.len() <= usize::from(u16::MAX)
        && (algorithm == PackPlanAlgorithm::FirstFitDecreasing || cap <= BF_BITSET_MAX_CAP)
    {
        let mut normal_idx: Vec<u16> = Vec::with_capacity(normal_count);
        let mut overflow_idx: Vec<u16> = Vec::with_capacity(overflow_count);
        for (index, &len) in lengths.iter().enumerate() {
            if len < min_length || (drop_overlong && len > width) {
                continue;
            }
            let capped = len.min(cap);
            if capped > width {
                overflow_idx.push(index as u16);
            } else {
                normal_idx.push(index as u16);
            }
        }
        normal_idx.sort_unstable_by(|&a, &b| {
            lengths[usize::from(b)]
                .min(cap)
                .cmp(&lengths[usize::from(a)].min(cap))
                .then_with(|| a.cmp(&b))
        });
        overflow_idx.sort_unstable_by(|&a, &b| {
            lengths[usize::from(b)]
                .min(cap)
                .cmp(&lengths[usize::from(a)].min(cap))
                .then_with(|| a.cmp(&b))
        });

        let normal_est = estimate_bins(normal_tokens, normal_gt_half, width, normal_count);
        let overflow_est = estimate_bins(overflow_tokens, overflow_gt_half, cap, overflow_count);

        let (mut normal_tracker, normal_counts) =
            GroupTracker::count(&normal_idx, lengths, cap, width, normal_est, algorithm);
        let (mut overflow_tracker, overflow_counts) =
            GroupTracker::count(&overflow_idx, lengths, cap, cap, overflow_est, algorithm);

        let mut bins = Vec::with_capacity(normal_counts.len() + overflow_counts.len());
        for &c in &normal_counts {
            bins.push(PackedBin {
                items: Vec::with_capacity(usize::from(c)),
                total_tokens: 0,
            });
        }
        let overflow_base = normal_counts.len();
        for &c in &overflow_counts {
            bins.push(PackedBin {
                items: Vec::with_capacity(usize::from(c)),
                total_tokens: 0,
            });
        }
        drop(normal_counts);
        drop(overflow_counts);

        normal_tracker.fill(&normal_idx, lengths, cap, &mut bins[..overflow_base]);
        overflow_tracker.fill(&overflow_idx, lengths, cap, &mut bins[overflow_base..]);
        bins
    } else {
        let mut normal_keys = Vec::with_capacity(normal_count);
        let mut overflow_keys = Vec::with_capacity(overflow_count);
        for (index, &len) in lengths.iter().enumerate() {
            if len < min_length || (drop_overlong && len > width) {
                continue;
            }
            let capped = len.min(cap) as u32;
            let key = pack_sort_key(index as u32, capped);
            if capped as usize > width {
                overflow_keys.push(key);
            } else {
                normal_keys.push(key);
            }
        }
        normal_keys.sort_unstable();
        overflow_keys.sort_unstable();

        let normal_counts = assign_keys_in_place(
            &mut normal_keys,
            normal_tokens,
            normal_gt_half,
            width as u32,
            algorithm,
        );
        let overflow_counts = assign_keys_in_place(
            &mut overflow_keys,
            overflow_tokens,
            overflow_gt_half,
            cap as u32,
            algorithm,
        );

        let mut bins = Vec::with_capacity(normal_counts.len() + overflow_counts.len());
        for &c in &normal_counts {
            bins.push(PackedBin {
                items: Vec::with_capacity(c as usize),
                total_tokens: 0,
            });
        }
        let overflow_base = bins.len();
        for &c in &overflow_counts {
            bins.push(PackedBin {
                items: Vec::with_capacity(c as usize),
                total_tokens: 0,
            });
        }
        for assigned in normal_keys {
            let row = (assigned >> 32) as usize;
            let index = assigned as u32;
            let bin = &mut bins[row];
            bin.items.push(index);
            bin.total_tokens += lengths[index as usize].min(cap);
        }
        for assigned in overflow_keys {
            let row = overflow_base + (assigned >> 32) as usize;
            let index = assigned as u32;
            let bin = &mut bins[row];
            bin.items.push(index);
            bin.total_tokens += lengths[index as usize].min(cap);
        }
        bins
    };

    Ok(PackPlan {
        bins,
        truncated,
        dropped,
    })
}

#[cfg_attr(not(all(feature = "runtime", feature = "datasets")), allow(dead_code))]
pub(crate) struct RowPlan {
    pub(crate) rows: Vec<Vec<u32>>,
    pub(crate) truncated: usize,
    pub(crate) dropped: usize,
}

/// Training consumes row membership directly. Avoid materializing a length
/// array, computing totals and converting every row to a PackedBin and back.
#[allow(dead_code)]
pub(crate) fn plan_rows(
    lengths: impl ExactSizeIterator<Item = usize>,
    width: usize,
    cap: usize,
    min_length: usize,
    algorithm: PackPlanAlgorithm,
) -> Result<RowPlan, PackPlanError> {
    plan_rows_with_policy(
        lengths,
        width,
        cap,
        min_length,
        algorithm,
        OverlongPolicy::Overflow,
    )
}

pub(crate) fn plan_rows_with_policy(
    lengths: impl ExactSizeIterator<Item = usize>,
    width: usize,
    cap: usize,
    min_length: usize,
    algorithm: PackPlanAlgorithm,
    overlong_policy: OverlongPolicy,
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

    let cap = match overlong_policy {
        OverlongPolicy::Overflow => cap,
        OverlongPolicy::Truncate => cap.min(width),
        OverlongPolicy::Drop => cap,
    };
    let drop_overlong = overlong_policy == OverlongPolicy::Drop;
    let min_length = min_length.max(1);
    let (mut truncated, mut dropped) = (0, 0);
    let mut overflow_lens: Vec<(u32, usize)> = Vec::new();
    let mut lens: Vec<(u32, usize)> = Vec::with_capacity(lengths.len());
    for (index, len) in lengths.enumerate() {
        if len < min_length || (drop_overlong && len > width) {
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
    fn best_fit_bucket_freelist_matches_oracle_including_ties() {
        for (count, max, cap, seed) in [(500, 30, 64, 11), (1500, 100, 128, 22), (400, 15, 16, 33)]
        {
            let mut lens: Vec<(u32, usize)> = random_lengths(count, max, seed)
                .into_iter()
                .enumerate()
                .map(|(i, l)| (i as u32, l.min(cap)))
                .collect();
            lens.sort_unstable_by_key(|&(i, l)| (std::cmp::Reverse(l), i));
            let mut oracle: Vec<(usize, Vec<u32>)> = Vec::new();
            for &(idx, len) in &lens {
                let mut best: Option<(usize, usize)> = None;
                for (r, (used, _)) in oracle.iter().enumerate() {
                    if *used + len <= cap {
                        let rem = cap - (*used + len);
                        if best.is_none_or(|(best_rem, _)| rem < best_rem) {
                            best = Some((rem, r));
                        }
                    }
                }
                if let Some((_, r)) = best {
                    oracle[r].0 += len;
                    oracle[r].1.push(idx);
                } else {
                    oracle.push((len, vec![idx]));
                }
            }
            let expected: Vec<Vec<u32>> = oracle.into_iter().map(|(_, row)| row).collect();
            assert_eq!(plan_best_fit(&lens, cap), expected);
        }
    }

    #[test]
    fn plan_bins_overlong_policies_overflow_truncate_and_drop() {
        let lengths = [100, 400, 500, 100];
        let overflow = plan_bins_with_policy(
            &lengths,
            256,
            1024,
            1,
            PackPlanAlgorithm::FirstFitDecreasing,
            OverlongPolicy::Overflow,
        )
        .unwrap();
        assert_eq!(overflow.truncated, 0);
        assert_eq!(overflow.dropped, 0);
        assert_eq!(overflow.bins.len(), 2);
        assert_eq!(overflow.bins[1].total_tokens, 900);

        let truncate = plan_bins_with_policy(
            &lengths,
            256,
            1024,
            1,
            PackPlanAlgorithm::FirstFitDecreasing,
            OverlongPolicy::Truncate,
        )
        .unwrap();
        assert_eq!(truncate.truncated, 2);
        assert_eq!(truncate.dropped, 0);
        assert!(truncate.bins.iter().all(|b| b.total_tokens <= 256));

        let drop = plan_bins_with_policy(
            &lengths,
            256,
            1024,
            1,
            PackPlanAlgorithm::FirstFitDecreasing,
            OverlongPolicy::Drop,
        )
        .unwrap();
        assert_eq!(drop.truncated, 0);
        assert_eq!(drop.dropped, 2);
        assert_eq!(drop.bins.len(), 1);
        assert_eq!(drop.bins[0].total_tokens, 200);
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
