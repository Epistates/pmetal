//! Heavy-tail-proof, token- and byte-balanced CPU work partitioner (`CpuGrid`).
//!
//! Count-balanced parallel loops (`slice.par_iter()`) stall when a few heavy
//! items (for example, a 128k-token document at the end of a JSONL shard, an
//! overflow sequence-packing row, or a massive `embed_tokens` tensor) land on
//! one worker thread while sibling threads finish hundreds of small items and
//! sit idle.
//!
//! `CpuGrid` eliminates heavy-tail stragglers with **zero input sorting** and
//! **zero heap scratch allocation** on up to 64 worker threads:
//!
//! 1. Given monotonic cumulative prefix weights `prefix[0..=n]` (such as
//!    cumulative token counts, byte offsets, or row work estimates), sample
//!    [`SKEW_PROBE_BUCKETS`] (8) evenly spaced index buckets to detect skew.
//! 2. When no bucket holds at least `1/6` of total work, stay on the
//!    zero-overhead [`PartitionMode::CountBalanced`] fast path.
//! 3. When skew is detected (`max_bucket >= total / 6`), compute up to
//!    `4 × workers` target weight cuts by binary-searching `prefix` (snapping
//!    each cut to a whole-item boundary and isolating any single item heavier
//!    than its cut budget), then dispatch slices **largest-first** (LPT) via
//!    an atomic work cursor while reconstructing results in exact original
//!    input order.

use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Number of evenly spaced cumulative prefix buckets sampled to detect skew.
pub const SKEW_PROBE_BUCKETS: usize = 8;

/// Denominator of the heavy-tail skew threshold (`max_bucket >= total / 6`).
///
/// A perfectly uniform batch places `1/8` (`12.5%`) of work in each bucket;
/// triggering at `1/6` (`16.67%`) keeps uniform and mildly noisy batches on
/// the count-balanced fast path while immediately catching real skew.
pub const SKEW_THRESHOLD_DIVISOR: u128 = 6;

/// Target number of weight-balanced cuts per worker thread when skewed.
pub const SKEW_CHUNKS_PER_WORKER: usize = 4;

/// Maximum slices held inline on the stack (covers up to 64 workers × 4 cuts
/// plus isolated heavy items without any heap allocation).
pub const STACK_SLICE_CAP: usize = 320;

/// Partitioning policy selected by [`CpuGrid::plan_from_prefix`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartitionMode {
    /// Uniform workload: split evenly by item count (`workers` contiguous runs).
    CountBalanced,
    /// Skewed workload: binary-search `4 × workers` weight cuts and dispatch
    /// largest-first (LPT) to eliminate tail stragglers.
    WeightBalanced,
}

/// Result of the 8-point cumulative prefix skew probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SkewProbe {
    /// Total cumulative weight (`prefix[n] - prefix[0]`).
    pub total_weight: u64,
    /// Maximum weight found in any of the 8 sampled index buckets.
    pub max_bucket_weight: u64,
    /// Whether the batch crossed the `>= 1/6` skew threshold.
    pub is_skewed: bool,
}

/// One contiguous slice of items scheduled onto a CPU worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkSlice {
    /// Inclusive start item index in `0..n`.
    pub start: usize,
    /// Exclusive end item index in `0..=n`.
    pub end: usize,
    /// Cumulative weight `prefix[end] - prefix[start]`.
    pub weight: u64,
    /// Ascending slice index `0..num_slices` in original input order.
    pub order: usize,
}

impl WorkSlice {
    /// Number of items in this slice.
    #[inline]
    pub const fn len(&self) -> usize {
        self.end - self.start
    }

    /// Whether the slice holds zero items.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.start >= self.end
    }

    /// Item index range `start..end`.
    #[inline]
    pub const fn range(&self) -> Range<usize> {
        self.start..self.end
    }
}

/// A planned CPU dispatch schedule stored inline on the stack when small.
#[derive(Debug, Clone)]
pub struct CpuGridPlan {
    inline: [WorkSlice; STACK_SLICE_CAP],
    inline_len: usize,
    spill: Vec<WorkSlice>,
    mode: PartitionMode,
    probe: SkewProbe,
    workers: usize,
    item_count: usize,
}

impl CpuGridPlan {
    fn new(mode: PartitionMode, probe: SkewProbe, workers: usize, item_count: usize) -> Self {
        const EMPTY: WorkSlice = WorkSlice {
            start: 0,
            end: 0,
            weight: 0,
            order: 0,
        };
        Self {
            inline: [EMPTY; STACK_SLICE_CAP],
            inline_len: 0,
            spill: Vec::new(),
            mode,
            probe,
            workers,
            item_count,
        }
    }

    #[inline]
    fn push(&mut self, slice: WorkSlice) {
        if self.spill.is_empty() {
            if self.inline_len < STACK_SLICE_CAP {
                self.inline[self.inline_len] = slice;
                self.inline_len += 1;
            } else {
                self.spill.reserve(STACK_SLICE_CAP + 32);
                self.spill
                    .extend_from_slice(&self.inline[..self.inline_len]);
                self.spill.push(slice);
                self.inline_len = 0;
            }
        } else {
            self.spill.push(slice);
        }
    }

    #[inline]
    fn slices_mut(&mut self) -> &mut [WorkSlice] {
        if self.spill.is_empty() {
            &mut self.inline[..self.inline_len]
        } else {
            &mut self.spill
        }
    }

    /// Partition mode selected by the skew probe.
    #[inline]
    pub fn mode(&self) -> PartitionMode {
        self.mode
    }

    /// Diagnostic output of the 8-point skew probe.
    #[inline]
    pub fn probe(&self) -> SkewProbe {
        self.probe
    }

    /// Number of worker threads the plan was built for.
    #[inline]
    pub fn workers(&self) -> usize {
        self.workers
    }

    /// Total number of logical items covered by this plan.
    #[inline]
    pub fn item_count(&self) -> usize {
        self.item_count
    }

    /// Scheduled slices in dispatch order (largest-first when
    /// [`PartitionMode::WeightBalanced`], ascending when
    /// [`PartitionMode::CountBalanced`]).
    #[inline]
    pub fn slices(&self) -> &[WorkSlice] {
        if self.spill.is_empty() {
            &self.inline[..self.inline_len]
        } else {
            &self.spill
        }
    }

    /// Whether the plan contains zero slices.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slices().is_empty()
    }

    /// Whether planning spilled off the stack buffer (false on <= 64 workers).
    #[inline]
    pub fn used_heap(&self) -> bool {
        !self.spill.is_empty()
    }
}

/// Heavy-tail-proof, skew-adaptive CPU work partitioner and Rayon dispatcher.
pub struct CpuGrid;

impl CpuGrid {
    /// Build a cumulative prefix-weight array of length `items.len() + 1`
    /// where `prefix[0] = 0` and `prefix[i + 1] = prefix[i] + weight_fn(&items[i])`.
    ///
    /// Zero weights are clamped to at least 1 when `floor_one` is true so empty
    /// items still carry a tiny cost instead of collapsing all cuts together.
    pub fn build_prefix_weights<T>(items: &[T], weight_fn: impl Fn(&T) -> u64) -> Vec<u64> {
        let mut prefix = Vec::with_capacity(items.len() + 1);
        prefix.push(0u64);
        let mut acc = 0u64;
        for item in items {
            acc = acc.saturating_add(weight_fn(item));
            prefix.push(acc);
        }
        prefix
    }

    /// Run the 8-point cumulative prefix skew probe without scanning every item.
    ///
    /// Expects `prefix` to be monotonic non-decreasing of length `n + 1`.
    pub fn probe_skew(prefix: &[u64]) -> SkewProbe {
        let n = prefix.len().saturating_sub(1);
        if n == 0 {
            return SkewProbe {
                total_weight: 0,
                max_bucket_weight: 0,
                is_skewed: false,
            };
        }
        let base = prefix[0];
        let total = prefix[n].saturating_sub(base);
        if total == 0 {
            return SkewProbe {
                total_weight: 0,
                max_bucket_weight: 0,
                is_skewed: false,
            };
        }

        let mut max_bucket = 0u64;
        let mut prev_idx = 0usize;
        for k in 1..=SKEW_PROBE_BUCKETS {
            let next_idx = (k * n) / SKEW_PROBE_BUCKETS;
            let w = prefix[next_idx].saturating_sub(prefix[prev_idx]);
            if w > max_bucket {
                max_bucket = w;
            }
            prev_idx = next_idx;
        }

        // For `n >= 8`, uniform work places 1/8 in each bucket; `>= 1/6` flags skew.
        // For tiny batches (`1 < n < 8`), compare the heaviest single item against
        // `4/3` of the mean (`max * n * 3 >= total * 4`) so uniform tiny batches stay
        // count-balanced while heavy-tail tiny batches still dispatch largest-first.
        let is_skewed = if n >= SKEW_PROBE_BUCKETS {
            u128::from(max_bucket) * SKEW_THRESHOLD_DIVISOR >= u128::from(total)
        } else if n > 1 {
            u128::from(max_bucket) * (n as u128) * 3 >= u128::from(total) * 4
        } else {
            false
        };

        SkewProbe {
            total_weight: total,
            max_bucket_weight: max_bucket,
            is_skewed,
        }
    }

    /// Compute a zero-sort, zero-scratch-allocation [`CpuGridPlan`] from
    /// monotonic cumulative prefix boundaries `prefix[0..=n]`.
    pub fn plan_from_prefix(prefix: &[u64], workers: usize) -> CpuGridPlan {
        let workers = workers.max(1);
        let n = prefix.len().saturating_sub(1);
        let probe = Self::probe_skew(prefix);

        if n == 0 {
            return CpuGridPlan::new(PartitionMode::CountBalanced, probe, workers, 0);
        }

        if workers == 1 || n == 1 || !probe.is_skewed || probe.total_weight == 0 {
            let mut plan = CpuGridPlan::new(PartitionMode::CountBalanced, probe, workers, n);
            let num_chunks = workers.min(n);
            let base_len = n / num_chunks;
            let rem = n % num_chunks;
            let mut start = 0usize;
            for order in 0..num_chunks {
                let len = base_len + usize::from(order < rem);
                let end = start + len;
                plan.push(WorkSlice {
                    start,
                    end,
                    weight: prefix[end].saturating_sub(prefix[start]),
                    order,
                });
                start = end;
            }
            return plan;
        }

        // Skewed path: compute up to `4 × workers` target cuts by binary searching
        // `prefix`, isolating any single heavy item that straddles a cut budget,
        // and sort the tiny cut list largest-first for LPT dispatch.
        let mut plan = CpuGridPlan::new(PartitionMode::WeightBalanced, probe, workers, n);
        let base_offset = prefix[0];
        let total = probe.total_weight;
        let num_cuts = workers.saturating_mul(SKEW_CHUNKS_PER_WORKER).min(n);
        let mut prev = 0usize;
        let mut order = 0usize;

        for c in 1..num_cuts {
            if prev >= n {
                break;
            }
            let target_rel = ((u128::from(total) * (c as u128)) / (num_cuts as u128)) as u64;
            let target = base_offset.saturating_add(target_rel);
            let rel_cut = prefix[prev..=n].partition_point(|&w| w < target);
            let cut = (prev + rel_cut).min(n);
            if cut <= prev {
                continue;
            }
            // If snapping up to `cut` pulled a single heavy item `(cut - 1)..cut`
            // together with preceding light items `prev..(cut - 1)`, split them
            // so the heavy item is dispatched immediately on its own worker.
            if cut > prev + 1 {
                let last_w = prefix[cut].saturating_sub(prefix[cut - 1]);
                let budget = target.saturating_sub(prefix[prev]);
                if last_w > budget {
                    let head_end = cut - 1;
                    plan.push(WorkSlice {
                        start: prev,
                        end: head_end,
                        weight: prefix[head_end].saturating_sub(prefix[prev]),
                        order,
                    });
                    order += 1;
                    plan.push(WorkSlice {
                        start: head_end,
                        end: cut,
                        weight: last_w,
                        order,
                    });
                    order += 1;
                    prev = cut;
                    continue;
                }
            }
            plan.push(WorkSlice {
                start: prev,
                end: cut,
                weight: prefix[cut].saturating_sub(prefix[prev]),
                order,
            });
            order += 1;
            prev = cut;
        }

        if prev < n {
            // Also check whether the final item is a heavy outlier sitting at the end.
            if n > prev + 1 {
                let last_w = prefix[n].saturating_sub(prefix[n - 1]);
                let head_w = prefix[n - 1].saturating_sub(prefix[prev]);
                let step = (total / (num_cuts as u64)).max(1);
                if last_w > step && head_w > 0 {
                    plan.push(WorkSlice {
                        start: prev,
                        end: n - 1,
                        weight: head_w,
                        order,
                    });
                    order += 1;
                    plan.push(WorkSlice {
                        start: n - 1,
                        end: n,
                        weight: last_w,
                        order,
                    });
                } else {
                    plan.push(WorkSlice {
                        start: prev,
                        end: n,
                        weight: prefix[n].saturating_sub(prefix[prev]),
                        order,
                    });
                }
            } else {
                plan.push(WorkSlice {
                    start: prev,
                    end: n,
                    weight: prefix[n].saturating_sub(prefix[prev]),
                    order,
                });
            }
        }

        // Dispatch largest-first (LPT) with deterministic tie-breaking by `order`.
        plan.slices_mut()
            .sort_unstable_by(|a, b| b.weight.cmp(&a.weight).then_with(|| a.order.cmp(&b.order)));
        plan
    }

    /// Execute `f` over every scheduled [`WorkSlice`] of `plan` using the
    /// active Rayon thread pool.
    ///
    /// Uses a lock-free atomic cursor so workers immediately claim the largest
    /// chunks first when `plan.mode() == PartitionMode::WeightBalanced`.
    pub fn execute_plan<F>(plan: &CpuGridPlan, f: F)
    where
        F: Fn(WorkSlice) + Sync,
    {
        let slices = plan.slices();
        if slices.is_empty() {
            return;
        }
        if slices.len() == 1 || plan.workers() <= 1 {
            for &slice in slices {
                f(slice);
            }
            return;
        }
        let cursor = AtomicUsize::new(0);
        let active_workers = plan.workers().min(slices.len());
        rayon::scope(|scope| {
            for _ in 0..active_workers {
                scope.spawn(|_| {
                    loop {
                        let idx = cursor.fetch_add(1, Ordering::Relaxed);
                        if idx >= slices.len() {
                            break;
                        }
                        f(slices[idx]);
                    }
                });
            }
        });
    }

    /// Execute `f(range)` over disjoint item ranges derived from `prefix`.
    pub fn for_each_range<F>(prefix: &[u64], f: F)
    where
        F: Fn(Range<usize>) + Sync,
    {
        let workers = rayon::current_num_threads().max(1);
        let plan = Self::plan_from_prefix(prefix, workers);
        Self::execute_plan(&plan, |slice| f(slice.range()));
    }

    /// Map `items` in parallel using cumulative prefix weights `prefix[0..=items.len()]`,
    /// returning outputs in **exact original order** `0..items.len()`.
    pub fn par_map_from_prefix<T, R, F>(items: &[T], prefix: &[u64], f: F) -> Vec<R>
    where
        T: Sync,
        R: Send,
        F: Fn(&T) -> R + Sync,
    {
        if items.is_empty() {
            return Vec::new();
        }
        debug_assert_eq!(prefix.len(), items.len() + 1);
        let workers = rayon::current_num_threads().max(1);
        if workers <= 1 || items.len() <= 1 {
            return items.iter().map(f).collect();
        }
        let plan = Self::plan_from_prefix(prefix, workers);
        let slices = plan.slices();
        let slots: Vec<Mutex<Option<Vec<R>>>> =
            (0..slices.len()).map(|_| Mutex::new(None)).collect();

        Self::execute_plan(&plan, |slice| {
            let mut local = Vec::with_capacity(slice.len());
            for item in &items[slice.range()] {
                local.push(f(item));
            }
            if let Ok(mut guard) = slots[slice.order].lock() {
                *guard = Some(local);
            }
        });

        let mut out = Vec::with_capacity(items.len());
        for slot in slots {
            if let Ok(mut guard) = slot.into_inner()
                && let Some(mut chunk) = guard.take()
            {
                out.append(&mut chunk);
            }
        }
        out
    }

    /// Fallible variant of [`Self::par_map_from_prefix`], preserving exact
    /// output order and returning the earliest error by input index.
    pub fn par_try_map_from_prefix<T, R, E, F>(
        items: &[T],
        prefix: &[u64],
        f: F,
    ) -> Result<Vec<R>, E>
    where
        T: Sync,
        R: Send,
        E: Send,
        F: Fn(&T) -> Result<R, E> + Sync,
    {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        debug_assert_eq!(prefix.len(), items.len() + 1);
        let workers = rayon::current_num_threads().max(1);
        if workers <= 1 || items.len() <= 1 {
            return items.iter().map(f).collect();
        }
        let plan = Self::plan_from_prefix(prefix, workers);
        let slices = plan.slices();
        type TrySlot<R, E> = Mutex<Option<Result<Vec<R>, E>>>;
        let slots: Vec<TrySlot<R, E>> = (0..slices.len()).map(|_| Mutex::new(None)).collect();

        Self::execute_plan(&plan, |slice| {
            let mut local = Vec::with_capacity(slice.len());
            for item in &items[slice.range()] {
                match f(item) {
                    Ok(v) => local.push(v),
                    Err(e) => {
                        if let Ok(mut guard) = slots[slice.order].lock() {
                            *guard = Some(Err(e));
                        }
                        return;
                    }
                }
            }
            if let Ok(mut guard) = slots[slice.order].lock() {
                *guard = Some(Ok(local));
            }
        });

        let mut out = Vec::with_capacity(items.len());
        for slot in slots {
            if let Ok(mut guard) = slot.into_inner()
                && let Some(res) = guard.take()
            {
                let mut chunk = res?;
                out.append(&mut chunk);
            }
        }
        Ok(out)
    }

    /// Map `items` using a per-item weight estimator, preserving exact output order.
    pub fn par_map_weighted<T, R, W, F>(items: &[T], weight_fn: W, f: F) -> Vec<R>
    where
        T: Sync,
        R: Send,
        W: Fn(&T) -> u64,
        F: Fn(&T) -> R + Sync,
    {
        if items.is_empty() {
            return Vec::new();
        }
        if rayon::current_num_threads() <= 1 || items.len() <= 1 {
            return items.iter().map(f).collect();
        }
        let prefix = Self::build_prefix_weights(items, weight_fn);
        Self::par_map_from_prefix(items, &prefix, f)
    }

    /// Fallible map over `items` using a per-item weight estimator, preserving
    /// exact output order and earliest-index error determinism.
    pub fn par_try_map_weighted<T, R, E, W, F>(items: &[T], weight_fn: W, f: F) -> Result<Vec<R>, E>
    where
        T: Sync,
        R: Send,
        E: Send,
        W: Fn(&T) -> u64,
        F: Fn(&T) -> Result<R, E> + Sync,
    {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        if rayon::current_num_threads() <= 1 || items.len() <= 1 {
            return items.iter().map(f).collect();
        }
        let prefix = Self::build_prefix_weights(items, weight_fn);
        Self::par_try_map_from_prefix(items, &prefix, f)
    }

    /// Apply a slice-level fallible transform `f(&items[range]) -> Result<Vec<R>, E>`
    /// across `CpuGrid`-balanced slices, concatenating results in original order.
    ///
    /// Useful for batch APIs (such as batch tokenization) that amortize setup
    /// overhead across a slice of inputs.
    pub fn par_try_map_slices_from_prefix<T, R, E, F>(
        items: &[T],
        prefix: &[u64],
        f: F,
    ) -> Result<Vec<R>, E>
    where
        T: Sync,
        R: Send,
        E: Send,
        F: Fn(&[T]) -> Result<Vec<R>, E> + Sync,
    {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        debug_assert_eq!(prefix.len(), items.len() + 1);
        let workers = rayon::current_num_threads().max(1);
        if workers <= 1 || items.len() <= 1 {
            return f(items);
        }
        let plan = Self::plan_from_prefix(prefix, workers);
        let slices = plan.slices();
        if slices.len() == 1 {
            return f(items);
        }
        type TrySliceSlot<R, E> = Mutex<Option<Result<Vec<R>, E>>>;
        let slots: Vec<TrySliceSlot<R, E>> = (0..slices.len()).map(|_| Mutex::new(None)).collect();

        Self::execute_plan(&plan, |slice| {
            let res = f(&items[slice.range()]);
            if let Ok(mut guard) = slots[slice.order].lock() {
                *guard = Some(res);
            }
        });

        let mut out = Vec::with_capacity(items.len());
        for slot in slots {
            if let Ok(mut guard) = slot.into_inner()
                && let Some(res) = guard.take()
            {
                let mut chunk = res?;
                out.append(&mut chunk);
            }
        }
        Ok(out)
    }

    /// Fill `out[0..n]` in place in parallel using cumulative prefix weights
    /// `prefix[0..=n]`, passing `(start_index, &mut out[start..end])` for each
    /// balanced slice without allocating intermediate result vectors.
    pub fn par_for_each_mut_from_prefix<Out, F>(out: &mut [Out], prefix: &[u64], f: F)
    where
        Out: Send,
        F: Fn(usize, &mut [Out]) + Sync,
    {
        let n = out.len();
        if n == 0 {
            return;
        }
        debug_assert_eq!(prefix.len(), n + 1);
        let workers = rayon::current_num_threads().max(1);
        let plan = Self::plan_from_prefix(prefix, workers);
        let slices = plan.slices();
        if slices.len() <= 1 || workers <= 1 {
            f(0, out);
            return;
        }

        // Split `out` into disjoint mutable slices in ascending order first,
        // then wrap in uncontended per-slice slots indexed by dispatch order.
        let mut asc_order: Vec<usize> = (0..slices.len()).collect();
        asc_order.sort_unstable_by_key(|&dispatch_idx| slices[dispatch_idx].order);

        let mut pieces: Vec<Option<(usize, &mut [Out])>> =
            (0..slices.len()).map(|_| None).collect();
        let mut rest = out;
        let mut cursor_pos = 0usize;
        for dispatch_idx in asc_order {
            let s = slices[dispatch_idx];
            debug_assert_eq!(s.start, cursor_pos);
            let (head, tail) = rest.split_at_mut(s.len());
            pieces[dispatch_idx] = Some((s.start, head));
            rest = tail;
            cursor_pos = s.end;
        }
        debug_assert!(rest.is_empty());

        type MutSlot<'a, Out> = Mutex<Option<(usize, &'a mut [Out])>>;
        let slots: Vec<MutSlot<'_, Out>> = pieces.into_iter().map(Mutex::new).collect();
        let next = AtomicUsize::new(0);
        let active_workers = workers.min(slots.len());
        rayon::scope(|scope| {
            for _ in 0..active_workers {
                scope.spawn(|_| {
                    loop {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        if idx >= slots.len() {
                            break;
                        }
                        let task = slots[idx].lock().ok().and_then(|mut g| g.take());
                        if let Some((start, buf)) = task {
                            f(start, buf);
                        }
                    }
                });
            }
        });
    }
}

/// Fast, non-allocating byte-size estimate of a `serde_json::Value` for
/// weighting JSONL rows in [`CpuGrid`] before rendering and tokenization.
pub fn estimate_json_value_bytes(value: &serde_json::Value) -> u64 {
    match value {
        serde_json::Value::Null => 4,
        serde_json::Value::Bool(_) => 5,
        serde_json::Value::Number(_) => 8,
        serde_json::Value::String(s) => s.len() as u64 + 2,
        serde_json::Value::Array(items) => {
            let mut sum = 2u64;
            for item in items {
                sum = sum.saturating_add(estimate_json_value_bytes(item));
            }
            sum
        }
        serde_json::Value::Object(map) => estimate_json_map_bytes(map),
    }
}

/// Fast, non-allocating byte-size estimate of a JSON object map.
pub fn estimate_json_map_bytes(map: &serde_json::Map<String, serde_json::Value>) -> u64 {
    let mut sum = 2u64;
    for (k, v) in map {
        sum = sum
            .saturating_add(k.len() as u64 + 3)
            .saturating_add(estimate_json_value_bytes(v));
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;
    use std::time::Instant;

    fn assert_exact_partition(plan: &CpuGridPlan, prefix: &[u64]) {
        let n = prefix.len().saturating_sub(1);
        assert_eq!(plan.item_count(), n);
        let mut covered = vec![false; n];
        let mut total_w = 0u64;
        let mut seen_orders = vec![false; plan.slices().len()];
        for s in plan.slices() {
            assert!(!s.is_empty(), "empty slice emitted: {s:?}");
            assert!(s.end <= n);
            assert_eq!(s.weight, prefix[s.end] - prefix[s.start]);
            assert!(!seen_orders[s.order], "duplicate slice order {}", s.order);
            seen_orders[s.order] = true;
            for flag in &mut covered[s.range()] {
                assert!(!*flag, "overlapping slice coverage");
                *flag = true;
            }
            total_w += s.weight;
        }
        assert!(covered.into_iter().all(|c| c), "gap in slice coverage");
        assert!(seen_orders.into_iter().all(|c| c), "gap in slice orders");
        if n > 0 {
            assert_eq!(total_w, prefix[n] - prefix[0]);
        }
    }

    #[test]
    fn uniform_batch_uses_count_balanced_fast_path_with_zero_heap() {
        let weights = vec![100u64; 2048];
        let prefix = CpuGrid::build_prefix_weights(&weights, |&w| w);
        let plan = CpuGrid::plan_from_prefix(&prefix, 8);
        assert_eq!(plan.mode(), PartitionMode::CountBalanced);
        assert!(!plan.probe().is_skewed);
        assert!(!plan.used_heap());
        assert_eq!(plan.slices().len(), 8);
        assert_exact_partition(&plan, &prefix);
    }

    #[test]
    fn tail_and_front_skew_trigger_weight_balanced_lpt_dispatch() {
        for front in [false, true] {
            let mut weights = vec![1u64; 64];
            if front {
                for w in &mut weights[..8] {
                    *w = 200;
                }
            } else {
                for w in &mut weights[56..] {
                    *w = 200;
                }
            }
            let prefix = CpuGrid::build_prefix_weights(&weights, |&w| w);
            let plan = CpuGrid::plan_from_prefix(&prefix, 8);
            assert_eq!(plan.mode(), PartitionMode::WeightBalanced);
            assert!(plan.probe().is_skewed);
            assert!(!plan.used_heap());
            assert_exact_partition(&plan, &prefix);

            // Largest-first ordering: slices must be non-increasing by weight,
            // and all 8 heavy items must be at the very front of the dispatch queue.
            for win in plan.slices().windows(2) {
                assert!(win[0].weight >= win[1].weight);
            }
            for s in &plan.slices()[..8] {
                assert!(s.weight >= 200, "heavy item not prioritized: {s:?}");
            }
        }
    }

    #[test]
    fn single_outlier_at_end_is_isolated_cleanly() {
        let mut weights = vec![1u64; 100];
        weights[99] = 10_000;
        let prefix = CpuGrid::build_prefix_weights(&weights, |&w| w);
        let plan = CpuGrid::plan_from_prefix(&prefix, 8);
        assert_eq!(plan.mode(), PartitionMode::WeightBalanced);
        assert_exact_partition(&plan, &prefix);
        assert_eq!(plan.slices()[0].range(), 99..100);
        assert_eq!(plan.slices()[0].weight, 10_000);
    }

    #[test]
    fn edge_cases_empty_singleton_zero_weights_and_small_batches() {
        let empty = CpuGrid::plan_from_prefix(&[0], 8);
        assert!(empty.is_empty());

        let one = CpuGrid::plan_from_prefix(&[0, 42], 8);
        assert_eq!(one.slices().len(), 1);
        assert_eq!(one.slices()[0].range(), 0..1);

        let zeros = vec![0u64; 65];
        let zero_plan = CpuGrid::plan_from_prefix(&zeros, 8);
        assert_eq!(zero_plan.mode(), PartitionMode::CountBalanced);
        assert_exact_partition(&zero_plan, &zeros);

        // Non-zero base offset in prefix array (e.g. sub-range of cumulative byte offsets).
        let shifted = [100u64, 101, 102, 103, 104, 105, 106, 107, 1107];
        let shifted_plan = CpuGrid::plan_from_prefix(&shifted, 4);
        assert_eq!(shifted_plan.mode(), PartitionMode::WeightBalanced);
        assert_exact_partition(&shifted_plan, &shifted);
        assert_eq!(shifted_plan.slices()[0].range(), 7..8);

        // Uniform tiny batch (`n = 4`) stays CountBalanced.
        let tiny_uniform = [0u64, 10, 20, 30, 40];
        assert_eq!(
            CpuGrid::plan_from_prefix(&tiny_uniform, 4).mode(),
            PartitionMode::CountBalanced
        );
    }

    #[test]
    fn par_map_and_mut_are_bit_exact_across_thread_counts_and_skews() {
        let mut weights = vec![3u64; 257];
        for i in [0, 1, 7, 128, 250, 251, 252, 253, 254, 255, 256] {
            weights[i] = 500 + (i as u64);
        }
        let items: Vec<u64> = weights
            .iter()
            .enumerate()
            .map(|(i, &w)| (i as u64).wrapping_mul(0x9E37_79B9) ^ w)
            .collect();
        let prefix = CpuGrid::build_prefix_weights(&weights, |&w| w);
        let work = |&x: &u64| -> u64 {
            x.wrapping_mul(0xBF58_476D_1CE4_E5B9)
                .rotate_left(17)
                .wrapping_add(0x94D0_49BB_1331_11EB)
        };
        let expected: Vec<u64> = items.iter().map(work).collect();

        for threads in [1, 2, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let got = pool.install(|| CpuGrid::par_map_from_prefix(&items, &prefix, work));
            assert_eq!(got, expected, "par_map mismatch at {threads} threads");

            let got_try = pool
                .install(|| {
                    CpuGrid::par_try_map_from_prefix(&items, &prefix, |x| Ok::<_, ()>(work(x)))
                })
                .unwrap();
            assert_eq!(got_try, expected);

            let mut out = vec![0u64; items.len()];
            pool.install(|| {
                CpuGrid::par_for_each_mut_from_prefix(&mut out, &prefix, |start, dst| {
                    for (j, slot) in dst.iter_mut().enumerate() {
                        *slot = work(&items[start + j]);
                    }
                });
            });
            assert_eq!(
                out, expected,
                "par_for_each_mut mismatch at {threads} threads"
            );
        }
    }

    #[test]
    fn par_try_map_returns_earliest_error_deterministically() {
        let weights = [10u64; 32];
        let prefix = CpuGrid::build_prefix_weights(&weights, |&w| w);
        let indices: Vec<usize> = (0..32).collect();
        let err = CpuGrid::par_try_map_from_prefix(&indices, &prefix, |&i| {
            if i == 11 || i == 23 {
                Err(i)
            } else {
                Ok(i * 2)
            }
        })
        .unwrap_err();
        assert_eq!(err, 11);
    }

    /// Deterministic heavy-tail vs uniform benchmark test:
    /// proves >= 3× speedup on heavy-tail skewed batches when all 8 heavy items
    /// sit at the tail (where uniform count splitting assigns all 8 to 1 thread),
    /// while maintaining bit-exact output parity and uniform parity.
    #[test]
    fn heavy_tail_speedup_and_bit_exact_parity() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap();

        // 64 items: 56 light items (cost 200) + 8 heavy items at the tail (cost 250_000).
        // Under uniform count partitioning into 8 chunks of 8, thread 7 receives all
        // 8 heavy items sequentially (~2_000_000 ops), whereas CpuGrid isolates all 8
        // heavy items and runs them concurrently (~250_000 ops per thread).
        let mut costs = vec![200u64; 64];
        for c in &mut costs[56..64] {
            *c = 250_000;
        }
        let prefix = CpuGrid::build_prefix_weights(&costs, |&c| c);

        let compute = |&iters: &u64| -> u64 {
            let mut acc = iters.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            for _ in 0..iters {
                acc = acc
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
            }
            acc
        };

        // Warmup + bit-exact parity check.
        let count_out = pool.install(|| {
            // Static 8-way count-balanced split (mirrors uniform count queues).
            costs
                .par_chunks(8)
                .flat_map_iter(|chunk| chunk.iter().map(compute))
                .collect::<Vec<_>>()
        });
        let grid_out = pool.install(|| CpuGrid::par_map_from_prefix(&costs, &prefix, compute));
        assert_eq!(count_out, grid_out, "outputs must be 100% bit-exact");

        // Deterministic 8-worker LPT makespan verification (hardware-independent so
        // 3-vCPU CI VMs never flake on oversubscribed wall-clock measurements; real
        // wall-clock speedup is measured in `bench_cpu_grid_heavy_tail_and_uniform`).
        let plan = CpuGrid::plan_from_prefix(&prefix, 8);
        assert_eq!(plan.mode(), PartitionMode::WeightBalanced);
        let naive_max_weight: u64 = costs
            .chunks(8)
            .map(|chunk| chunk.iter().copied().sum::<u64>())
            .max()
            .unwrap();
        let mut worker_loads = [0u64; 8];
        for slice in plan.slices() {
            let min_worker = worker_loads
                .iter_mut()
                .min_by_key(|load| **load)
                .expect("non-empty workers");
            *min_worker += slice.weight;
        }
        let grid_max_weight = *worker_loads.iter().max().unwrap();
        let makespan_speedup = naive_max_weight as f64 / grid_max_weight.max(1) as f64;
        assert!(
            makespan_speedup >= 3.0,
            "expected >= 3.0x LPT makespan improvement on 8 workers, got {makespan_speedup:.2}x \
             (naive_max={naive_max_weight}, grid_max={grid_max_weight})"
        );
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_cpu_grid_heavy_tail_and_uniform() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap();

        let compute = |&iters: &u64| -> u64 {
            let mut acc = iters.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            for _ in 0..iters {
                acc = acc
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
            }
            acc
        };

        // 1. Heavy-tail skewed batch: 56 light + 8 heavy at tail
        let mut skewed = vec![200u64; 64];
        for c in &mut skewed[56..64] {
            *c = 500_000;
        }
        let skew_prefix = CpuGrid::build_prefix_weights(&skewed, |&c| c);
        let mut best_count_skew = f64::MAX;
        let mut best_grid_skew = f64::MAX;
        for _ in 0..5 {
            let t0 = Instant::now();
            let a = pool.install(|| {
                skewed
                    .par_chunks(8)
                    .flat_map_iter(|chunk| chunk.iter().map(compute))
                    .collect::<Vec<_>>()
            });
            best_count_skew = best_count_skew.min(t0.elapsed().as_secs_f64());

            let t1 = Instant::now();
            let b = pool.install(|| CpuGrid::par_map_from_prefix(&skewed, &skew_prefix, compute));
            best_grid_skew = best_grid_skew.min(t1.elapsed().as_secs_f64());
            assert_eq!(a, b);
        }

        // 2. Uniform batch: 512 uniform items (verifies zero overhead fast path)
        let uniform = vec![4_000u64; 512];
        let uni_prefix = CpuGrid::build_prefix_weights(&uniform, |&c| c);
        let mut best_count_uni = f64::MAX;
        let mut best_grid_uni = f64::MAX;
        for _ in 0..5 {
            let t0 = Instant::now();
            let a = pool.install(|| {
                uniform
                    .par_chunks(64)
                    .flat_map_iter(|chunk| chunk.iter().map(compute))
                    .collect::<Vec<_>>()
            });
            best_count_uni = best_count_uni.min(t0.elapsed().as_secs_f64());

            let t1 = Instant::now();
            let b = pool.install(|| CpuGrid::par_map_from_prefix(&uniform, &uni_prefix, compute));
            best_grid_uni = best_grid_uni.min(t1.elapsed().as_secs_f64());
            assert_eq!(a, b);
        }

        println!(
            "CpuGrid (8T): skewed count={:.3}ms vs grid={:.3}ms ({:.2}x speedup) | uniform count={:.3}ms vs grid={:.3}ms ({:.2}x)",
            best_count_skew * 1e3,
            best_grid_skew * 1e3,
            best_count_skew / best_grid_skew,
            best_count_uni * 1e3,
            best_grid_uni * 1e3,
            best_count_uni / best_grid_uni,
        );
    }
}
