//! Heavy-tail-proof, work-balanced CPU partitioner (`CpuGrid`) for GGUF
//! quantization and multi-tensor scheduling.
//!
//! Model tensors span 4+ orders of magnitude in element count and compute cost
//! (from 4,096-element `RMSNorm` vectors in F32/F16 to 600M-element
//! `embed_tokens` / `lm_head` / stacked MoE expert matrices in Q4_K or
//! IQ2_XXS). Uniform count-based `par_iter()` routinely hands the heaviest
//! tensors at the start or end of a model to a single worker while sibling
//! cores finish tiny norm vectors and idle.
//!
//! `CpuGrid` probes 8 evenly spaced cumulative-work buckets with zero input
//! sorting and zero heap allocation (up to 64 workers). When any bucket holds
//! `>= 1/6` of total work, it binary-searches up to `4 × workers` balanced cuts
//! and dispatches slices **largest-first** (LPT) via a lock-free atomic cursor.

use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::types::GgmlType;

/// Number of evenly spaced cumulative prefix buckets sampled for skew detection.
pub const SKEW_PROBE_BUCKETS: usize = 8;

/// Heavy-tail skew threshold denominator (`max_bucket >= total / 6`).
pub const SKEW_THRESHOLD_DIVISOR: u128 = 6;

/// Target number of weight-balanced slices per worker when skewed.
pub const SKEW_CHUNKS_PER_WORKER: usize = 4;

/// Maximum slices held inline on the stack with zero heap allocation.
pub const STACK_SLICE_CAP: usize = 320;

/// Relative per-element CPU compute weight for quantizing into `dtype`.
///
/// Used when scheduling heterogeneous multi-tensor GGUF quantization batches
/// so an IQ2/IQ3 tensor is weighted proportionally to its real CPU cost
/// against an F16/Q8_0/RMSNorm tensor.
#[inline]
pub const fn dtype_quant_work_factor(dtype: GgmlType) -> u64 {
    match dtype {
        GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 => 1,
        GgmlType::Q8_0 | GgmlType::Q8_1 | GgmlType::Q8K => 2,
        GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 | GgmlType::Q1_0 => 3,
        GgmlType::Tq1_0 | GgmlType::Tq2_0 | GgmlType::Mxfp4 | GgmlType::Nvfp4 => 4,
        GgmlType::Q2K | GgmlType::Q3K | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K => 16,
        GgmlType::Iq4Nl | GgmlType::Iq4Xs => 24,
        GgmlType::Iq1S
        | GgmlType::Iq1M
        | GgmlType::Iq2Xxs
        | GgmlType::Iq2Xs
        | GgmlType::Iq2S
        | GgmlType::Iq3Xxs
        | GgmlType::Iq3S => 160,
        _ => 4,
    }
}

/// Partitioning mode selected by [`CpuGrid::plan_from_prefix`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartitionMode {
    /// Uniform workload: split evenly by item count.
    CountBalanced,
    /// Skewed workload: binary-search `4 × workers` cuts, dispatched largest-first.
    WeightBalanced,
}

/// Output of the 8-point cumulative prefix skew probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SkewProbe {
    /// Total cumulative weight across all items.
    pub total_weight: u64,
    /// Maximum weight observed in any of the 8 buckets.
    pub max_bucket_weight: u64,
    /// True when the workload triggered weight-balanced LPT scheduling.
    pub is_skewed: bool,
}

/// Contiguous slice of items assigned to one CPU work unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkSlice {
    /// Inclusive start index.
    pub start: usize,
    /// Exclusive end index.
    pub end: usize,
    /// Total work weight inside `start..end`.
    pub weight: u64,
    /// Ascending slice index `0..num_slices` for deterministic order recovery.
    pub order: usize,
}

impl WorkSlice {
    /// Number of items covered by this slice.
    #[inline]
    pub const fn len(&self) -> usize {
        self.end - self.start
    }

    /// Whether the slice contains zero items.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.start >= self.end
    }

    /// Item range `start..end`.
    #[inline]
    pub const fn range(&self) -> Range<usize> {
        self.start..self.end
    }
}

/// Planned CPU dispatch schedule stored inline on the stack when small.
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

    /// Partition mode chosen for this batch.
    #[inline]
    pub fn mode(&self) -> PartitionMode {
        self.mode
    }

    /// Skew probe diagnostics.
    #[inline]
    pub fn probe(&self) -> SkewProbe {
        self.probe
    }

    /// Number of worker threads planned for.
    #[inline]
    pub fn workers(&self) -> usize {
        self.workers
    }

    /// Total number of logical items covered.
    #[inline]
    pub fn item_count(&self) -> usize {
        self.item_count
    }

    /// Scheduled slices in dispatch order (largest-first when skewed).
    #[inline]
    pub fn slices(&self) -> &[WorkSlice] {
        if self.spill.is_empty() {
            &self.inline[..self.inline_len]
        } else {
            &self.spill
        }
    }

    /// Whether the plan has zero slices.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slices().is_empty()
    }
}

/// Heavy-tail-proof work partitioner and Rayon dispatcher for GGUF workloads.
pub struct CpuGrid;

impl CpuGrid {
    /// Build cumulative prefix weights `prefix[0..=items.len()]`.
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

    /// Run the 8-point cumulative prefix skew probe.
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

    /// Compute a zero-sort, stack-backed [`CpuGridPlan`] from monotonic
    /// cumulative prefix weights `prefix[0..=n]`.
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

        plan.slices_mut()
            .sort_unstable_by(|a, b| b.weight.cmp(&a.weight).then_with(|| a.order.cmp(&b.order)));
        plan
    }

    /// Execute `f` over every slice in `plan` using lock-free LPT dispatch.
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

    /// Fallible map over `items` weighted by `weight_fn`, preserving exact
    /// original output order and earliest-index error determinism.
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
        let workers = rayon::current_num_threads().max(1);
        if workers <= 1 || items.len() <= 1 {
            return items.iter().map(f).collect();
        }
        let prefix = Self::build_prefix_weights(items, weight_fn);
        let plan = Self::plan_from_prefix(&prefix, workers);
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
}
