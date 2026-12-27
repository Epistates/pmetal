//! Pre-allocated scratch memory pool for backward pass CPU operations.
//!
//! Eliminates per-step Vec allocations in `backward_layer()`. All buffers
//! are allocated once as a single contiguous block and carved into named
//! regions via [`ScratchId`] handles.
//!
//! For a 20-layer model this saves ~260 malloc+free cycles per training step.

/// Handle to a named scratch region. Zero-cost index wrapper.
#[derive(Clone, Copy, Debug)]
pub struct ScratchId(u32);

/// Inline storage capacity for region boundaries (covers all 13 standard
/// `BackwardScratchIds` regions plus small custom pools without heap alloc).
const INLINE_REGIONS_CAP: usize = 16;

/// Contiguous region offsets: `offsets[i]..offsets[i + 1]`.
enum RegionTable {
    Inline {
        offsets: [usize; INLINE_REGIONS_CAP + 1],
    },
    Heap(Box<[usize]>),
}

impl RegionTable {
    #[inline]
    fn get(&self, idx: usize) -> (usize, usize) {
        let slice: &[usize] = match self {
            Self::Inline { offsets } => offsets.as_slice(),
            Self::Heap(offsets) => offsets.as_ref(),
        };
        let off = slice[idx];
        (off, slice[idx + 1] - off)
    }
}

/// Pre-allocated f32 scratch memory for backward pass CPU operations.
///
/// All buffers live in a single contiguous `Vec<f32>`, improving cache
/// locality compared to separate heap allocations. Buffers are fully
/// overwritten before use — no zeroing needed between steps.
pub struct BackwardScratch {
    storage: Vec<f32>,
    regions: RegionTable,
}

impl BackwardScratch {
    /// Plan and allocate the pool from a list of `(name, element_count)` entries.
    pub fn build(entries: &[(&'static str, usize)]) -> Self {
        let total: usize = entries.iter().map(|(_, len)| len).sum();
        let storage = vec![0.0f32; total];
        let regions = if entries.len() <= INLINE_REGIONS_CAP {
            let mut offsets = [0usize; INLINE_REGIONS_CAP + 1];
            let mut offset = 0usize;
            for (i, &(_, len)) in entries.iter().enumerate() {
                offsets[i] = offset;
                offset += len;
            }
            offsets[entries.len()] = offset;
            RegionTable::Inline { offsets }
        } else {
            let mut offsets = Vec::with_capacity(entries.len() + 1);
            let mut offset = 0usize;
            offsets.push(0);
            for &(_, len) in entries {
                offset += len;
                offsets.push(offset);
            }
            RegionTable::Heap(offsets.into_boxed_slice())
        };
        Self { storage, regions }
    }

    /// Look up the `ScratchId` for a named entry.
    ///
    /// Panics if `name` is not found. Use at init time, not in hot loops.
    pub fn id_of(entries: &[(&'static str, usize)], name: &str) -> ScratchId {
        let idx = entries
            .iter()
            .position(|(n, _)| *n == name)
            .unwrap_or_else(|| panic!("unknown scratch region: {name}"));
        ScratchId(idx as u32)
    }

    /// Get a mutable slice for a scratch region.
    ///
    /// Callers must fully overwrite before reading — contents are stale
    /// from the previous step.
    #[inline]
    pub fn get_mut(&mut self, id: ScratchId) -> &mut [f32] {
        let (offset, len) = self.regions.get(id.0 as usize);
        &mut self.storage[offset..offset + len]
    }

    /// Get an immutable slice for a scratch region.
    #[inline]
    pub fn get(&self, id: ScratchId) -> &[f32] {
        let (offset, len) = self.regions.get(id.0 as usize);
        &self.storage[offset..offset + len]
    }

    /// Borrow one scratch region immutably and a distinct region mutably with
    /// zero heap allocation (panics if `read == write`).
    #[inline]
    pub fn get_and_mut(&mut self, read: ScratchId, write: ScratchId) -> (&[f32], &mut [f32]) {
        assert_ne!(
            read.0, write.0,
            "scratch read/write regions must be distinct"
        );
        let (r_off, r_len) = self.regions.get(read.0 as usize);
        let (w_off, w_len) = self.regions.get(write.0 as usize);
        if r_off < w_off {
            let (left, right) = self.storage.split_at_mut(w_off);
            (&left[r_off..r_off + r_len], &mut right[..w_len])
        } else {
            let (left, right) = self.storage.split_at_mut(r_off);
            (&right[..r_len], &mut left[w_off..w_off + w_len])
        }
    }

    /// Borrow two distinct scratch regions immutably and a third distinct
    /// region mutably with zero heap allocation.
    #[inline]
    pub fn get2_and_mut(
        &mut self,
        r1: ScratchId,
        r2: ScratchId,
        write: ScratchId,
    ) -> (&[f32], &[f32], &mut [f32]) {
        assert_ne!(r1.0, write.0, "scratch r1/write regions must be distinct");
        assert_ne!(r2.0, write.0, "scratch r2/write regions must be distinct");
        let (r1_off, r1_len) = self.regions.get(r1.0 as usize);
        let (r2_off, r2_len) = self.regions.get(r2.0 as usize);
        let (w_off, w_len) = self.regions.get(write.0 as usize);
        let w_end = w_off + w_len;
        // Partition storage into `[..w_off]`, `[w_off..w_end]`, `[w_end..]`.
        let (before_w, from_w) = self.storage.split_at_mut(w_off);
        let (w_slice, after_w) = from_w.split_at_mut(w_len);
        let pick = |off: usize, len: usize| -> &[f32] {
            if off < w_off {
                &before_w[off..off + len]
            } else {
                let rel = off - w_end;
                &after_w[rel..rel + len]
            }
        };
        (pick(r1_off, r1_len), pick(r2_off, r2_len), w_slice)
    }

    /// Total allocated bytes.
    pub fn size_bytes(&self) -> usize {
        self.storage.len() * std::mem::size_of::<f32>()
    }
}

/// Scratch region IDs for `backward_layer()`.
///
/// Built once at `compile_kernels()` time, stored on the trainer.
/// Each field maps to a pre-allocated region in [`BackwardScratch`].
#[allow(missing_docs)]
pub struct BackwardScratchIds {
    pub dsilu_raw: ScratchId,
    pub dh1: ScratchId,
    pub dh3: ScratchId,
    pub dx_ffn: ScratchId,
    pub dx_ffn_norm: ScratchId,
    pub dv: ScratchId,
    pub dq: ScratchId,
    pub dk: ScratchId,
    pub dxq: ScratchId,
    pub dxk: ScratchId,
    pub dxv: ScratchId,
    pub dx_attn: ScratchId,
    pub dx_attn_norm: ScratchId,
}

/// Build the backward scratch entries list for a given model geometry.
pub fn backward_scratch_entries(
    dim: usize,
    hidden: usize,
    seq: usize,
    q_dim: usize,
    kv_dim: usize,
) -> Vec<(&'static str, usize)> {
    debug_assert!(seq > 0 && dim > 0);
    vec![
        ("dsilu_raw", hidden * seq),
        ("dh1", hidden * seq),
        ("dh3", hidden * seq),
        ("dx_ffn", dim * seq),
        ("dx_ffn_norm", dim * seq),
        ("dv", kv_dim * seq),
        ("dq", q_dim * seq),
        ("dk", kv_dim * seq),
        ("dxq", dim * seq),
        ("dxk", dim * seq),
        ("dxv", dim * seq),
        ("dx_attn", dim * seq),
        ("dx_attn_norm", dim * seq),
    ]
}

/// Build `BackwardScratchIds` from entries.
pub fn backward_scratch_ids(entries: &[(&'static str, usize)]) -> BackwardScratchIds {
    BackwardScratchIds {
        dsilu_raw: BackwardScratch::id_of(entries, "dsilu_raw"),
        dh1: BackwardScratch::id_of(entries, "dh1"),
        dh3: BackwardScratch::id_of(entries, "dh3"),
        dx_ffn: BackwardScratch::id_of(entries, "dx_ffn"),
        dx_ffn_norm: BackwardScratch::id_of(entries, "dx_ffn_norm"),
        dv: BackwardScratch::id_of(entries, "dv"),
        dq: BackwardScratch::id_of(entries, "dq"),
        dk: BackwardScratch::id_of(entries, "dk"),
        dxq: BackwardScratch::id_of(entries, "dxq"),
        dxk: BackwardScratch::id_of(entries, "dxk"),
        dxv: BackwardScratch::id_of(entries, "dxv"),
        dx_attn: BackwardScratch::id_of(entries, "dx_attn"),
        dx_attn_norm: BackwardScratch::id_of(entries, "dx_attn_norm"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_pool_basic() {
        let entries: &[(&str, usize)] = &[("a", 100), ("b", 200), ("c", 50)];
        let mut pool = BackwardScratch::build(entries);

        let a = BackwardScratch::id_of(entries, "a");
        let b = BackwardScratch::id_of(entries, "b");
        let c = BackwardScratch::id_of(entries, "c");

        assert_eq!(pool.get_mut(a).len(), 100);
        assert_eq!(pool.get_mut(b).len(), 200);
        assert_eq!(pool.get_mut(c).len(), 50);
        assert_eq!(pool.size_bytes(), (100 + 200 + 50) * 4);
    }

    #[test]
    fn scratch_pool_contiguous() {
        let entries: &[(&str, usize)] = &[("x", 10), ("y", 20)];
        let pool = BackwardScratch::build(entries);

        // Single contiguous allocation
        assert_eq!(pool.size_bytes() / std::mem::size_of::<f32>(), 30);
    }
}
