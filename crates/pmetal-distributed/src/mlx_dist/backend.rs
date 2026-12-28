//! MLX-native distributed backend implementing [`DistributedBackend`].
//!
//! Bridges the existing `DistributedBackend` trait (which operates on raw
//! byte buffers) to MLX's native collective operations (which operate on
//! `pmetal_runtime::compat::Array`). This enables using JACCL/RDMA over
//! Thunderbolt 5 for gradient synchronization in the training loop.

use super::group::DistributedGroup;
use super::ops;
use crate::collective::chunk_range;
use crate::{DistributedBackend, ReduceOp};
use anyhow::Result;
use async_trait::async_trait;
use pmetal_runtime::compat::Array;
use std::ops::Range;
use tracing::debug;

/// Distributed backend using MLX native collectives (JACCL/Ring).
///
/// This backend leverages Apple's JACCL library for RDMA-based
/// communication over Thunderbolt 5 when available, falling back
/// to TCP ring when JACCL is not configured.
///
/// # Performance
///
/// - **JACCL/RDMA**: ~3µs latency, ~45 GB/s throughput
/// - **Ring/TCP**: ~150µs latency, ~3.8 GB/s throughput
///
/// # Usage
///
/// ```rust,no_run
/// use pmetal_distributed::{DistributedContext, ReduceOp};
/// use pmetal_distributed::mlx_dist::{DistributedGroup, MlxDistributedBackend};
///
/// # async fn step(gradient_buffer: &mut [f32]) -> anyhow::Result<()> {
/// let group = DistributedGroup::init(true).expect("init");
/// let backend = MlxDistributedBackend::new(group);
/// let ctx = DistributedContext::new(Box::new(backend));
/// ctx.all_reduce_f32(gradient_buffer, ReduceOp::Mean).await?;
/// # Ok(())
/// # }
/// ```
/// Active MLX distributed transport backend driving [`MlxDistributedBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MlxDistBackendKind {
    /// Apple JACCL (RDMA over Thunderbolt 5). Supports native `sum_scatter`.
    Jaccl,
    /// OpenMPI / MPICH. Supports native `sum_scatter`.
    Mpi,
    /// NVIDIA NCCL. Supports native `sum_scatter`.
    Nccl,
    /// MLX TCP ring backend. Lacks native `sum_scatter`; falls back to `all_reduce`.
    Ring,
    /// Single-rank group (`world_size <= 1`).
    SingleRank,
}

impl MlxDistBackendKind {
    /// Whether this MLX backend supports native `ops::sum_scatter`.
    pub const fn supports_sum_scatter(self) -> bool {
        matches!(self, Self::Jaccl | Self::Mpi | Self::Nccl)
    }

    /// Parse a backend name string (`"jaccl"`, `"mpi"`, `"nccl"`, `"ring"`).
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "jaccl" | "rdma" => Some(Self::Jaccl),
            "mpi" | "openmpi" | "mpich" => Some(Self::Mpi),
            "nccl" => Some(Self::Nccl),
            "ring" | "tcp" => Some(Self::Ring),
            _ => None,
        }
    }
}

/// Detect the active MLX distributed backend from process environment variables
/// and `world_size`.
pub fn detect_backend_kind_from_env(
    world_size: usize,
    env: impl Fn(&str) -> Option<String>,
) -> MlxDistBackendKind {
    if world_size <= 1 {
        return MlxDistBackendKind::SingleRank;
    }
    let non_empty = |key: &str| env(key).filter(|v| !v.trim().is_empty());

    if let Some(explicit) = non_empty("MLX_DIST_BACKEND")
        .or_else(|| non_empty("PMETAL_DIST_BACKEND"))
        .and_then(|v| MlxDistBackendKind::parse(&v))
    {
        return explicit;
    }

    if non_empty("MLX_IBV_DEVICES").is_some() || non_empty("MLX_JACCL_COORDINATOR").is_some() {
        return MlxDistBackendKind::Jaccl;
    }

    // MLX's `distributed::init("any")` initializes TCP ring when `MLX_HOSTFILE`
    // is configured, before probing MPI.
    if non_empty("MLX_HOSTFILE").is_some() {
        return MlxDistBackendKind::Ring;
    }

    if non_empty("NCCL_COMM_ID").is_some()
        || non_empty("NCCL_HOST_IP").is_some()
        || non_empty("NCCL_SOCKET_IFNAME").is_some()
    {
        return MlxDistBackendKind::Nccl;
    }

    if non_empty("OMPI_COMM_WORLD_SIZE").is_some()
        || non_empty("PMI_SIZE").is_some()
        || non_empty("PMIX_RANK").is_some()
        || non_empty("MV2_COMM_WORLD_SIZE").is_some()
    {
        return MlxDistBackendKind::Mpi;
    }

    // Conservative default: Ring fallback via `all_reduce_f32` works on every backend.
    MlxDistBackendKind::Ring
}

pub struct MlxDistributedBackend {
    group: DistributedGroup,
    backend_kind: MlxDistBackendKind,
}

impl MlxDistributedBackend {
    /// Create a new MLX distributed backend from an initialized group,
    /// detecting the underlying transport from MLX environment variables.
    pub fn new(group: DistributedGroup) -> Self {
        let backend_kind =
            detect_backend_kind_from_env(group.size() as usize, |k| std::env::var(k).ok());
        Self::with_backend_kind(group, backend_kind)
    }

    /// Create a new MLX distributed backend with an explicit [`MlxDistBackendKind`].
    pub fn with_backend_kind(group: DistributedGroup, backend_kind: MlxDistBackendKind) -> Self {
        debug!(
            "MlxDistributedBackend created: rank={}, size={}, backend={:?}",
            group.rank(),
            group.size(),
            backend_kind
        );
        Self {
            group,
            backend_kind,
        }
    }

    /// Try to create a backend, returning None if distributed is unavailable.
    pub fn try_new(strict: bool) -> Option<Self> {
        DistributedGroup::init(strict).map(Self::new)
    }

    /// Get a reference to the underlying group.
    pub fn group(&self) -> &DistributedGroup {
        &self.group
    }

    /// Detected or configured MLX transport backend.
    pub fn backend_kind(&self) -> MlxDistBackendKind {
        self.backend_kind
    }
}

#[async_trait]
impl DistributedBackend for MlxDistributedBackend {
    fn rank(&self) -> usize {
        self.group.rank() as usize
    }

    fn world_size(&self) -> usize {
        self.group.size() as usize
    }

    async fn all_reduce_f32(&self, data: &mut [f32], op: ReduceOp) -> Result<()> {
        // MLX array shapes are `i32`, so a buffer past 2^31 elements goes in
        // pieces (each rank cuts at the same places: lengths agree).
        const MAX_ELEMS: usize = 1 << 30;
        let size = self.group.size() as f32;
        blocking(|| {
            for part in data.chunks_mut(MAX_ELEMS) {
                let arr = Array::from_f32_slice(part, &[part.len() as i32]);
                let reduced = ops::all_sum(&arr, Some(&self.group))
                    .map_err(|e| anyhow::anyhow!("mlx all_sum failed: {e}"))?;
                let mut result = match op {
                    ReduceOp::Sum => reduced,
                    ReduceOp::Mean => reduced.divide(&Array::from_f32_slice(&[size], &[1])),
                };
                result
                    .try_eval()
                    .map_err(|e| anyhow::anyhow!("mlx all_reduce failed: {e}"))?;
                let values = result
                    .to_f32_vec(part.len())
                    .ok_or_else(|| anyhow::anyhow!("mlx all_reduce: could not read the result"))?;
                part.copy_from_slice(&values);
            }
            Ok(())
        })
    }

    async fn reduce_scatter_f32(&self, data: &mut [f32], op: ReduceOp) -> Result<Range<usize>> {
        let (n, rank) = (self.world_size(), self.rank());
        let owned = chunk_range(data.len(), n, rank);
        if n <= 1 || data.is_empty() {
            return Ok(owned);
        }

        // Only MLX's TCP `ring` backend lacks native `sum_scatter`.
        if !self.backend_kind.supports_sum_scatter() {
            self.all_reduce_f32(data, op).await?;
            return Ok(owned);
        }

        // Native reduce-scatter via `ops::sum_scatter` on JACCL / MPI / NCCL.
        // `sum_scatter` splits axis 0 into `n` equal chunks of length `L / n`,
        // halving wire traffic relative to `all_reduce_f32`.
        const MAX_ELEMS: usize = 1 << 30;
        let longest = chunk_range(data.len(), n, 0).len();
        if longest == 0 {
            return Ok(owned);
        }
        let size = n as f32;
        let owned_clone = owned.clone();
        blocking(|| {
            if data.len().is_multiple_of(n) && data.len() <= MAX_ELEMS {
                let arr = Array::from_f32_slice(data, &[data.len() as i32]);
                let scattered = ops::sum_scatter(&arr, Some(&self.group))
                    .map_err(|e| anyhow::anyhow!("mlx sum_scatter failed: {e}"))?;
                let mut result = match op {
                    ReduceOp::Sum => scattered,
                    ReduceOp::Mean => scattered.divide(&Array::from_f32_slice(&[size], &[1])),
                };
                result
                    .try_eval()
                    .map_err(|e| anyhow::anyhow!("mlx reduce_scatter failed: {e}"))?;
                let values = result
                    .to_f32_vec(longest)
                    .ok_or_else(|| anyhow::anyhow!("mlx reduce_scatter: could not read result"))?;
                data[owned_clone.clone()].copy_from_slice(&values[..owned_clone.len()]);
                return Ok(());
            }

            // General path: uneven lengths (`data.len() % n != 0`) or buffers
            // exceeding `MAX_ELEMS`. Pack equal-width per-rank blocks padded
            // with trailing zeros, scatter-sum each piece, and copy back only
            // this rank's owned slice.
            let max_per_rank = (MAX_ELEMS / n).max(1);
            let mut off = 0usize;
            while off < longest {
                let piece = (longest - off).min(max_per_rank);
                let mut packed = vec![0.0f32; n * piece];
                for r in 0..n {
                    let r_range = chunk_range(data.len(), n, r);
                    if off < r_range.len() {
                        let avail = (r_range.len() - off).min(piece);
                        packed[r * piece..r * piece + avail].copy_from_slice(
                            &data[r_range.start + off..r_range.start + off + avail],
                        );
                    }
                }
                let arr = Array::from_f32_slice(&packed, &[(n * piece) as i32]);
                let scattered = ops::sum_scatter(&arr, Some(&self.group))
                    .map_err(|e| anyhow::anyhow!("mlx sum_scatter failed: {e}"))?;
                let mut result = match op {
                    ReduceOp::Sum => scattered,
                    ReduceOp::Mean => scattered.divide(&Array::from_f32_slice(&[size], &[1])),
                };
                result
                    .try_eval()
                    .map_err(|e| anyhow::anyhow!("mlx reduce_scatter failed: {e}"))?;
                let values = result
                    .to_f32_vec(piece)
                    .ok_or_else(|| anyhow::anyhow!("mlx reduce_scatter: could not read result"))?;
                if off < owned_clone.len() {
                    let take = (owned_clone.len() - off).min(piece);
                    data[owned_clone.start + off..owned_clone.start + off + take]
                        .copy_from_slice(&values[..take]);
                }
                off += piece;
            }
            Ok(())
        })?;
        Ok(owned)
    }

    async fn all_gather_f32_in_place(&self, data: &mut [f32]) -> Result<()> {
        let (n, rank) = (self.world_size(), self.rank());
        // `all_gather` joins equal-shaped arrays, and chunks differ by one
        // element, so every chunk is padded to the longest.
        let longest = chunk_range(data.len(), n, 0).len();
        if longest == 0 {
            return Ok(());
        }
        blocking(|| {
            let mut mine = data[chunk_range(data.len(), n, rank)].to_vec();
            mine.resize(longest, 0.0);
            let gathered = ops::all_gather(
                &Array::from_f32_slice(&mine, &[longest as i32]),
                Some(&self.group),
            )
            .map_err(|e| anyhow::anyhow!("mlx all_gather failed: {e}"))?;
            let mut gathered = gathered;
            gathered
                .try_eval()
                .map_err(|e| anyhow::anyhow!("mlx all_gather failed: {e}"))?;
            let all = gathered
                .to_f32_vec(n * longest)
                .ok_or_else(|| anyhow::anyhow!("mlx all_gather: could not read the result"))?;
            for r in 0..n {
                let range = chunk_range(data.len(), n, r);
                data[range.clone()].copy_from_slice(&all[r * longest..r * longest + range.len()]);
            }
            Ok(())
        })
    }

    async fn all_gather_bytes(&self, local: &[u8]) -> Result<Vec<Vec<u8>>> {
        let n = self.world_size();
        blocking(|| {
            // Lengths first (as i32, exact at any size MLX can address).
            let lengths = self.gather_i32(&[i32::try_from(local.len())?])?;
            let longest = lengths.iter().copied().max().unwrap_or(0) as usize;
            if longest == 0 {
                return Ok(vec![Vec::new(); n]);
            }
            // The bytes travel as u32 words, padded to the longest.
            let words = longest.div_ceil(4);
            let mut mine = vec![0u32; words];
            for (word, chunk) in mine.iter_mut().zip(local.chunks(4)) {
                let mut le = [0u8; 4];
                le[..chunk.len()].copy_from_slice(chunk);
                *word = u32::from_le_bytes(le);
            }
            let gathered = ops::all_gather(
                &Array::from_slice(&mine, &[words as i32]),
                Some(&self.group),
            )
            .map_err(|e| anyhow::anyhow!("mlx all_gather failed: {e}"))?;
            gathered
                .try_eval()
                .map_err(|e| anyhow::anyhow!("mlx all_gather failed: {e}"))?;
            let all = gathered.as_slice::<u32>();
            Ok((0..n)
                .map(|r| {
                    let block = &all[r * words..(r + 1) * words];
                    let mut bytes: Vec<u8> = block.iter().flat_map(|w| w.to_le_bytes()).collect();
                    bytes.truncate(lengths[r] as usize);
                    bytes
                })
                .collect())
        })
    }

    async fn broadcast(&self, buffer: &mut [u8], root: usize) -> Result<()> {
        if root >= self.world_size() {
            anyhow::bail!(
                "broadcast root {root} outside a world of {}",
                self.world_size()
            );
        }
        if buffer.is_empty() {
            return Ok(());
        }
        blocking(|| {
            // The root contributes its words and every other rank zeros, so a
            // sum is the root's data exactly.
            let words = buffer.len().div_ceil(4);
            let mut mine = vec![0u32; words];
            if self.rank() == root {
                for (word, chunk) in mine.iter_mut().zip(buffer.chunks(4)) {
                    let mut le = [0u8; 4];
                    le[..chunk.len()].copy_from_slice(chunk);
                    *word = u32::from_le_bytes(le);
                }
            }
            let summed = ops::all_sum(
                &Array::from_slice(&mine, &[words as i32]),
                Some(&self.group),
            )
            .map_err(|e| anyhow::anyhow!("mlx all_sum failed: {e}"))?;
            summed
                .try_eval()
                .map_err(|e| anyhow::anyhow!("mlx broadcast failed: {e}"))?;
            let bytes: Vec<u8> = summed
                .as_slice::<u32>()
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            buffer.copy_from_slice(&bytes[..buffer.len()]);
            Ok(())
        })
    }

    async fn barrier(&self) -> Result<()> {
        // MLX has no explicit barrier; an all_sum of a scalar needs every rank.
        blocking(|| {
            let zero = Array::from_f32_slice(&[0.0f32], &[1]);
            let result = ops::all_sum(&zero, Some(&self.group))
                .map_err(|e| anyhow::anyhow!("mlx barrier (all_sum) failed: {e}"))?;
            result
                .try_eval()
                .map_err(|e| anyhow::anyhow!("mlx barrier failed: {e}"))?;
            Ok(())
        })
    }

    /// Zero-copy GPU-resident `all_reduce` keeping tensors on Metal/MLX
    /// unified memory without GPU->CPU->GPU host copies.
    async fn all_reduce_array(
        &self,
        array: &pmetal_runtime::InlineArray,
        op: ReduceOp,
    ) -> Result<pmetal_runtime::InlineArray> {
        let size = self.group.size() as f32;
        if self.world_size() <= 1 || array.size() == 0 {
            return Ok(array.clone());
        }
        blocking(|| {
            let reduced = ops::all_sum(array, Some(&self.group))
                .map_err(|e| anyhow::anyhow!("mlx all_reduce_array failed: {e}"))?;
            let result = match op {
                ReduceOp::Sum => reduced,
                ReduceOp::Mean => reduced.divide(&Array::from_f32_slice(&[size], &[1])),
            };
            result
                .try_eval()
                .map_err(|e| anyhow::anyhow!("mlx all_reduce_array eval failed: {e}"))?;
            Ok(result)
        })
    }

    /// Zero-copy GPU-resident `reduce_scatter` via native MLX `sum_scatter` on
    /// JACCL/MPI/NCCL (falls back to GPU-resident `all_sum` + local slice on
    /// Ring so no host copy occurs).
    async fn reduce_scatter_array(
        &self,
        array: &pmetal_runtime::InlineArray,
        op: ReduceOp,
    ) -> Result<pmetal_runtime::InlineArray> {
        let (n, rank) = (self.world_size(), self.rank());
        let len = array.size();
        if n <= 1 || len == 0 {
            return Ok(array.clone());
        }
        let size = n as f32;
        let use_native = self.backend_kind.supports_sum_scatter() && len.is_multiple_of(n);
        blocking(|| {
            let scattered = if use_native {
                ops::sum_scatter(array, Some(&self.group))
                    .map_err(|e| anyhow::anyhow!("mlx reduce_scatter_array failed: {e}"))?
            } else {
                let reduced = ops::all_sum(array, Some(&self.group))
                    .map_err(|e| anyhow::anyhow!("mlx reduce_scatter_array all_sum failed: {e}"))?;
                let range = chunk_range(len, n, rank);
                let flat = reduced.reshape(&[len as i32]);
                flat.slice(&[range.start as i32], &[range.end as i32])
            };
            let result = match op {
                ReduceOp::Sum => scattered,
                ReduceOp::Mean => scattered.divide(&Array::from_f32_slice(&[size], &[1])),
            };
            result
                .try_eval()
                .map_err(|e| anyhow::anyhow!("mlx reduce_scatter_array eval failed: {e}"))?;
            Ok(result)
        })
    }

    /// Zero-copy GPU-resident `all_gather` via native MLX `all_gather`.
    async fn all_gather_array(
        &self,
        array: &pmetal_runtime::InlineArray,
    ) -> Result<pmetal_runtime::InlineArray> {
        if self.world_size() <= 1 || array.size() == 0 {
            return Ok(array.clone());
        }
        blocking(|| {
            let gathered = ops::all_gather(array, Some(&self.group))
                .map_err(|e| anyhow::anyhow!("mlx all_gather_array failed: {e}"))?;
            gathered
                .try_eval()
                .map_err(|e| anyhow::anyhow!("mlx all_gather_array eval failed: {e}"))?;
            Ok(gathered)
        })
    }
}

impl MlxDistributedBackend {
    /// Every rank's `values` (all the same length), concatenated.
    fn gather_i32(&self, values: &[i32]) -> Result<Vec<i32>> {
        let gathered = ops::all_gather(
            &Array::from_slice(values, &[values.len() as i32]),
            Some(&self.group),
        )
        .map_err(|e| anyhow::anyhow!("mlx all_gather failed: {e}"))?;
        gathered
            .try_eval()
            .map_err(|e| anyhow::anyhow!("mlx all_gather failed: {e}"))?;
        Ok(gathered.as_slice::<i32>().to_vec())
    }
}

/// Run a blocking MLX collective without stalling the async executor's
/// other tasks: on a multi-threaded runtime the worker is handed off, on a
/// single-threaded one there is nothing to hand off to.
fn blocking<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    use tokio::runtime::{Handle, RuntimeFlavor};
    match Handle::try_current().map(|h| h.runtime_flavor()) {
        Ok(RuntimeFlavor::MultiThread) => tokio::task::block_in_place(f),
        _ => f(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn try_new_matches_availability_and_reports_lone_rank() {
        let backend = MlxDistributedBackend::try_new(false);
        assert_eq!(backend.is_some(), DistributedGroup::is_available());
        if let Some(b) = backend {
            assert_eq!(b.rank(), 0);
            assert_eq!(b.world_size(), 1);
            assert_eq!(b.backend_kind(), MlxDistBackendKind::SingleRank);
        }
    }

    #[test]
    fn detect_backend_kind_dispatches_jaccl_mpi_nccl_and_ring() {
        let env_from = |pairs: &'static [(&'static str, &'static str)]| {
            move |key: &str| {
                pairs
                    .iter()
                    .find(|(k, _)| *k == key)
                    .map(|(_, v)| (*v).to_string())
            }
        };

        assert_eq!(
            detect_backend_kind_from_env(1, env_from(&[("MLX_IBV_DEVICES", "rdma_en2")])),
            MlxDistBackendKind::SingleRank
        );

        let jaccl =
            detect_backend_kind_from_env(4, env_from(&[("MLX_IBV_DEVICES", "devices.json")]));
        assert_eq!(jaccl, MlxDistBackendKind::Jaccl);
        assert!(jaccl.supports_sum_scatter());

        let jaccl_coord = detect_backend_kind_from_env(
            2,
            env_from(&[("MLX_JACCL_COORDINATOR", "10.0.0.1:29500")]),
        );
        assert_eq!(jaccl_coord, MlxDistBackendKind::Jaccl);
        assert!(jaccl_coord.supports_sum_scatter());

        let mpi = detect_backend_kind_from_env(4, env_from(&[("OMPI_COMM_WORLD_SIZE", "4")]));
        assert_eq!(mpi, MlxDistBackendKind::Mpi);
        assert!(mpi.supports_sum_scatter());

        let nccl = detect_backend_kind_from_env(8, env_from(&[("NCCL_COMM_ID", "10.0.0.1:9999")]));
        assert_eq!(nccl, MlxDistBackendKind::Nccl);
        assert!(nccl.supports_sum_scatter());

        let ring = detect_backend_kind_from_env(4, env_from(&[("MLX_HOSTFILE", "hosts.json")]));
        assert_eq!(ring, MlxDistBackendKind::Ring);
        assert!(!ring.supports_sum_scatter());

        let explicit = detect_backend_kind_from_env(
            4,
            env_from(&[
                ("MLX_HOSTFILE", "hosts.json"),
                ("MLX_DIST_BACKEND", "jaccl"),
            ]),
        );
        assert_eq!(explicit, MlxDistBackendKind::Jaccl);
        assert!(explicit.supports_sum_scatter());

        let fallback = detect_backend_kind_from_env(4, env_from(&[]));
        assert_eq!(fallback, MlxDistBackendKind::Ring);
        assert!(!fallback.supports_sum_scatter());
    }

    #[tokio::test]
    async fn reduce_scatter_single_rank_returns_full_range_unchanged() {
        let Some(backend) = MlxDistributedBackend::try_new(false) else {
            return;
        };
        let mut buf = vec![1.5f32, -2.25, 3.0, 4.5, 5.0];
        let range = backend
            .reduce_scatter_f32(&mut buf, ReduceOp::Mean)
            .await
            .expect("single-rank reduce_scatter");
        assert_eq!(range, 0..5);
        assert_eq!(buf, vec![1.5, -2.25, 3.0, 4.5, 5.0]);
    }

    #[tokio::test]
    async fn gpu_resident_array_collectives_single_rank_roundtrip() {
        let Some(backend) = MlxDistributedBackend::try_new(false) else {
            return;
        };
        let input = Array::from_f32_slice(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2]);
        let mut ar = backend
            .all_reduce_array(&input, ReduceOp::Mean)
            .await
            .expect("all_reduce_array");
        assert_eq!(ar.shape(), &[2, 2]);
        assert_eq!(ar.to_f32_vec(4).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);

        let mut rs = backend
            .reduce_scatter_array(&input, ReduceOp::Sum)
            .await
            .expect("reduce_scatter_array");
        assert_eq!(rs.to_f32_vec(4).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);

        let mut ag = backend
            .all_gather_array(&input)
            .await
            .expect("all_gather_array");
        assert_eq!(ag.to_f32_vec(4).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    }
}
