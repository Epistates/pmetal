//! Pure-`std` striped chunk scheduler for bonded Thunderbolt 5 MCDMA links.
//!
//! Keeps the link-slot state, stripe assignments, round-robin planner and
//! failover cursor independent of `serde`, Noise crypto and async transports
//! so the offline `dist-mcdma-scheduler` challenge can compile this file
//! standalone.

use std::fmt;

/// Minimum bonded TB5 RDMA links supported by MCDMA.
pub const MCDMA_MIN_LINKS: usize = 1;

/// Maximum bonded TB5 RDMA links supported by MCDMA.
pub const MCDMA_MAX_LINKS: usize = 8;

/// Default stripe size (in bytes) per bonded link scheduling slice.
/// Bounded below Noise's 65,535-byte AEAD message limit (`65_535 - 16 = 65_519`).
pub const MCDMA_DEFAULT_STRIPE_BYTES: usize = 32 * 1024;

/// Maximum plaintext bytes in a single AEAD-sealed MCDMA stripe.
pub const MCDMA_MAX_STRIPE_BYTES: usize = 65_519;

/// Estimated fixed per-stripe dispatch overhead in microseconds (AEAD seal/open
/// framing plus RDMA doorbell and completion latency).
const PER_STRIPE_OVERHEAD_US: f64 = 1.5;

/// Scheduling errors produced by [`StripedChunkScheduler::plan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StripePlanError {
    /// Every configured link is currently marked unhealthy.
    AllLinksDown,
    /// The transfer requires more than `u32::MAX` stripes.
    StripeCountOverflow,
}

impl fmt::Display for StripePlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AllLinksDown => {
                f.write_str("all MCDMA bonded links are down; cannot schedule stripes")
            }
            Self::StripeCountOverflow => f.write_str("MCDMA stripe count overflow"),
        }
    }
}

impl std::error::Error for StripePlanError {}

/// Per-link scheduling state tracked by [`StripedChunkScheduler`].
#[derive(Debug, Clone, PartialEq)]
pub struct McdmaLinkSlot {
    /// Zero-based index inside the bonded group (`0..8`).
    pub link_idx: usize,
    /// Active path MTU in bytes (`1024..=9000`).
    pub mtu: u32,
    /// Nominal link speed in Gbps (e.g. `80.0` for TB5 symmetric).
    pub link_speed_gbps: f64,
    /// Whether this link is currently healthy and eligible for scheduling.
    pub healthy: bool,
    /// Cumulative payload bytes scheduled over this link.
    pub bytes_scheduled: u64,
}

/// Assignment of one contiguous byte slice of a transfer to a specific bonded link.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StripeAssignment {
    /// Zero-based stripe index within the transfer.
    pub stripe_idx: u32,
    /// Target bonded link index.
    pub link_idx: usize,
    /// Starting byte offset in the payload.
    pub offset: usize,
    /// Length of this stripe in bytes.
    pub len: usize,
}

/// Complete striped transfer plan across healthy bonded links.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StripePlan {
    /// Ordered stripe assignments covering `0..total_bytes`.
    pub stripes: Vec<StripeAssignment>,
    /// Total payload bytes covered.
    pub total_bytes: usize,
    /// Number of healthy links participating in this plan.
    pub active_links: usize,
}

/// Round-robin striped chunk scheduler across `1..=8` bonded `rdma_en*` links.
#[derive(Debug, Clone)]
pub struct StripedChunkScheduler {
    slots: Vec<McdmaLinkSlot>,
    next_cursor: usize,
}

impl StripedChunkScheduler {
    /// Construct a scheduler from already-validated per-link descriptors.
    pub fn new(slots: Vec<McdmaLinkSlot>) -> Self {
        Self {
            slots,
            next_cursor: 0,
        }
    }

    /// Total configured links (`1..=8`).
    pub fn total_links(&self) -> usize {
        self.slots.len()
    }

    /// Number of currently healthy links.
    pub fn healthy_link_count(&self) -> usize {
        self.slots.iter().filter(|s| s.healthy).count()
    }

    /// Inspect link slots and per-link scheduled byte totals.
    pub fn slots(&self) -> &[McdmaLinkSlot] {
        &self.slots
    }

    /// Mark link `link_idx` failed so future stripes and failovers skip it.
    pub fn mark_link_failed(&mut self, link_idx: usize) {
        if let Some(slot) = self.slots.get_mut(link_idx) {
            slot.healthy = false;
        }
    }

    /// Mark a previously failed link healthy again after recovery validation.
    pub fn mark_link_recovered(&mut self, link_idx: usize) {
        if let Some(slot) = self.slots.get_mut(link_idx) {
            slot.healthy = true;
        }
    }

    /// Pick the next healthy link index other than `exclude` (for mid-transfer failover).
    pub fn next_healthy_link(&mut self, exclude: Option<usize>) -> Option<usize> {
        let n = self.slots.len();
        for step in 0..n {
            let idx = (self.next_cursor + step) % n;
            if exclude == Some(idx) {
                continue;
            }
            if self.slots[idx].healthy {
                self.next_cursor = (idx + 1) % n;
                return Some(idx);
            }
        }
        None
    }

    /// Partition `total_bytes` into contiguous stripes of up to `stripe_bytes`
    /// (clamped to `1..=MCDMA_MAX_STRIPE_BYTES`) scheduled across healthy links
    /// by earliest finish time using link speed and per-stripe dispatch overhead.
    pub fn plan(
        &mut self,
        total_bytes: usize,
        stripe_bytes: usize,
    ) -> Result<StripePlan, StripePlanError> {
        let n_slots = self.slots.len();
        let mut healthy_links = [0usize; MCDMA_MAX_LINKS];
        let mut active_links = 0usize;
        let mut start_pos = 0usize;
        let mut found_start = false;

        if n_slots <= MCDMA_MAX_LINKS {
            for i in 0..n_slots {
                let idx = (self.next_cursor + i) % n_slots;
                if self.slots[idx].healthy {
                    if !found_start {
                        start_pos = active_links;
                        found_start = true;
                    }
                    healthy_links[active_links] = self.slots[idx].link_idx;
                    active_links += 1;
                }
            }
        } else {
            active_links = self.slots.iter().filter(|s| s.healthy).count();
        }

        if active_links == 0 {
            return Err(StripePlanError::AllLinksDown);
        }

        let chunk_sz = stripe_bytes.clamp(1, MCDMA_MAX_STRIPE_BYTES);
        if total_bytes == 0 {
            let link_idx = if n_slots <= MCDMA_MAX_LINKS {
                let l = healthy_links[start_pos];
                self.next_cursor = (l + 1) % n_slots;
                l
            } else {
                self.next_healthy_link(None)
                    .ok_or(StripePlanError::AllLinksDown)?
            };
            return Ok(StripePlan {
                stripes: vec![StripeAssignment {
                    stripe_idx: 0,
                    link_idx,
                    offset: 0,
                    len: 0,
                }],
                total_bytes: 0,
                active_links,
            });
        }

        let count = total_bytes.div_ceil(chunk_sz);
        if u32::try_from(count).is_err() {
            return Err(StripePlanError::StripeCountOverflow);
        }

        let mut stripes = Vec::with_capacity(count);

        if n_slots <= MCDMA_MAX_LINKS {
            let full_count = count - 1;
            let rem = total_bytes - full_count * chunk_sz;

            if active_links == 1 {
                let link_idx = healthy_links[0];
                let mut offset = 0usize;
                for stripe_idx in 0..count as u32 {
                    let len = (total_bytes - offset).min(chunk_sz);
                    stripes.push(StripeAssignment {
                        stripe_idx,
                        link_idx,
                        offset,
                        len,
                    });
                    offset += len;
                }
                self.slots[link_idx].bytes_scheduled = self.slots[link_idx]
                    .bytes_scheduled
                    .saturating_add(total_bytes as u64);
                self.next_cursor = (link_idx + 1) % n_slots;
            } else {
                let mut inv_bytes_per_us = [0.0f64; MCDMA_MAX_LINKS];
                let mut full_stripe_us = [0.0f64; MCDMA_MAX_LINKS];
                let mut finish_us = [0.0f64; MCDMA_MAX_LINKS];
                let mut assigned = [0usize; MCDMA_MAX_LINKS];

                for ((&link_idx, inv_slot), full_slot) in healthy_links[..active_links]
                    .iter()
                    .zip(&mut inv_bytes_per_us[..active_links])
                    .zip(&mut full_stripe_us[..active_links])
                {
                    let speed_gbps = self.slots[link_idx].link_speed_gbps;
                    let bytes_per_us = if speed_gbps.is_finite() && speed_gbps > 0.0 {
                        speed_gbps * 125.0
                    } else {
                        1e-6
                    };
                    let inv = 1.0 / bytes_per_us;
                    *inv_slot = inv;
                    *full_slot = (chunk_sz as f64) * inv + PER_STRIPE_OVERHEAD_US;
                }

                // Earliest-finish-time assignment is optimal for identical full stripes
                // across heterogeneous parallel links with affine dispatch cost.
                for _ in 0..full_count {
                    let mut best_k = 0usize;
                    let mut best_t = finish_us[0] + full_stripe_us[0];
                    for (k, (&fin, &full)) in finish_us[..active_links]
                        .iter()
                        .zip(&full_stripe_us[..active_links])
                        .enumerate()
                        .skip(1)
                    {
                        let t = fin + full;
                        if t < best_t {
                            best_t = t;
                            best_k = k;
                        }
                    }
                    finish_us[best_k] = best_t;
                    assigned[best_k] += 1;
                }

                // Place the final (possibly partial) stripe last (LPT ordering).
                let mut rem_k = 0usize;
                let mut best_rem_t = f64::INFINITY;
                for (k, (&fin, &inv)) in finish_us[..active_links]
                    .iter()
                    .zip(&inv_bytes_per_us[..active_links])
                    .enumerate()
                {
                    let t = fin + (rem as f64) * inv + PER_STRIPE_OVERHEAD_US;
                    if t < best_rem_t {
                        best_rem_t = t;
                        rem_k = k;
                    }
                }
                finish_us[rem_k] = best_rem_t;

                // One-step local improvement: check if moving one full stripe off
                // the remainder's link reduces overall makespan.
                if assigned[rem_k] > 0 {
                    let cur_max = finish_us[..active_links]
                        .iter()
                        .copied()
                        .fold(0.0f64, f64::max);
                    let mut best_swap = None;
                    let mut best_max = cur_max;
                    let rem_after = finish_us[rem_k] - full_stripe_us[rem_k];
                    for (k, (&fin, &full)) in finish_us[..active_links]
                        .iter()
                        .zip(&full_stripe_us[..active_links])
                        .enumerate()
                    {
                        if k == rem_k {
                            continue;
                        }
                        let dst_after = fin + full;
                        let mut cand_max = rem_after.max(dst_after);
                        for (j, &other_fin) in finish_us[..active_links].iter().enumerate() {
                            if j != rem_k && j != k && other_fin > cand_max {
                                cand_max = other_fin;
                            }
                        }
                        if cand_max < best_max {
                            best_max = cand_max;
                            best_swap = Some(k);
                        }
                    }
                    if let Some(dst_k) = best_swap {
                        assigned[rem_k] -= 1;
                        assigned[dst_k] += 1;
                    }
                }

                // Update per-link byte totals and cursor.
                for (k, (&link_idx, &n_full)) in healthy_links[..active_links]
                    .iter()
                    .zip(&assigned[..active_links])
                    .enumerate()
                {
                    let bytes = (n_full as u64) * (chunk_sz as u64)
                        + if k == rem_k { rem as u64 } else { 0 };
                    self.slots[link_idx].bytes_scheduled =
                        self.slots[link_idx].bytes_scheduled.saturating_add(bytes);
                }
                self.next_cursor = (healthy_links[rem_k] + 1) % n_slots;

                // Emit full stripes interleaved across participating links, then the tail.
                let mut offset = 0usize;
                let mut rr = 0usize;
                for stripe_idx in 0..full_count as u32 {
                    while assigned[rr] == 0 {
                        rr = (rr + 1) % active_links;
                    }
                    let link_idx = healthy_links[rr];
                    assigned[rr] -= 1;
                    rr = (rr + 1) % active_links;
                    stripes.push(StripeAssignment {
                        stripe_idx,
                        link_idx,
                        offset,
                        len: chunk_sz,
                    });
                    offset += chunk_sz;
                }
                stripes.push(StripeAssignment {
                    stripe_idx: full_count as u32,
                    link_idx: healthy_links[rem_k],
                    offset,
                    len: rem,
                });
            }
        } else {
            // Fallback for > MCDMA_MAX_LINKS slots without allocating a healthy index Vec.
            let mut offset = 0usize;
            for stripe_idx in 0..count as u32 {
                let len = (total_bytes - offset).min(chunk_sz);
                let link_idx = self
                    .next_healthy_link(None)
                    .ok_or(StripePlanError::AllLinksDown)?;
                self.slots[link_idx].bytes_scheduled = self.slots[link_idx]
                    .bytes_scheduled
                    .saturating_add(len as u64);
                stripes.push(StripeAssignment {
                    stripe_idx,
                    link_idx,
                    offset,
                    len,
                });
                offset += len;
            }
        }

        Ok(StripePlan {
            stripes,
            total_bytes,
            active_links,
        })
    }
}
