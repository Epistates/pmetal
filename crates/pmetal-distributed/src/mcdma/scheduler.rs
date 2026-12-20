use crate::error::{DistributedError, DistributedResult};
use crate::link_recovery::LinkEpoch;
use crate::secret::ClusterSecret;
use pmetal_core::sync::locked;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use super::crypto::{
    McdmaBootstrapHello, McdmaBootstrapInitiator, McdmaSession, accept_mcdma_bootstrap,
};
use super::fabric::{McdmaDeviceSpec, McdmaFabricQos, validate_bonded_devices};
use super::{MCDMA_DEFAULT_STRIPE_BYTES, MCDMA_MAX_LINKS, MCDMA_MAX_STRIPE_BYTES, MCDMA_MIN_LINKS};

/// Per-link state tracked by [`StripedChunkScheduler`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McdmaLinkSlot {
    /// Zero-based index inside the bonded group (`0..8`).
    pub link_idx: usize,
    /// Validated device descriptor.
    pub device: McdmaDeviceSpec,
    /// Whether this link is currently healthy and eligible for scheduling.
    pub healthy: bool,
    /// Cumulative payload bytes scheduled over this link.
    pub bytes_scheduled: u64,
}

/// Assignment of one contiguous byte slice of a transfer to a specific bonded link.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
    /// Construct a scheduler for `1..=8` validated `rdma_en*` devices.
    pub fn new(devices: Vec<McdmaDeviceSpec>) -> DistributedResult<Self> {
        validate_bonded_devices(&devices)?;
        let slots = devices
            .into_iter()
            .enumerate()
            .map(|(link_idx, device)| McdmaLinkSlot {
                link_idx,
                device,
                healthy: true,
                bytes_scheduled: 0,
            })
            .collect();
        Ok(Self {
            slots,
            next_cursor: 0,
        })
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

    /// Partition `total_bytes` into stripes of up to `stripe_bytes` (clamped to
    /// `1..=MCDMA_MAX_STRIPE_BYTES`) distributed round-robin across healthy links.
    pub fn plan(
        &mut self,
        total_bytes: usize,
        stripe_bytes: usize,
    ) -> DistributedResult<StripePlan> {
        let healthy_indices: Vec<usize> = self
            .slots
            .iter()
            .filter(|s| s.healthy)
            .map(|s| s.link_idx)
            .collect();
        if healthy_indices.is_empty() {
            return Err(DistributedError::Protocol(
                "all MCDMA bonded links are down; cannot schedule stripes".into(),
            ));
        }

        let chunk_sz = stripe_bytes.clamp(1, MCDMA_MAX_STRIPE_BYTES);
        if total_bytes == 0 {
            let link_idx = healthy_indices[self.next_cursor % healthy_indices.len()];
            self.next_cursor = (self.next_cursor + 1) % healthy_indices.len();
            return Ok(StripePlan {
                stripes: vec![StripeAssignment {
                    stripe_idx: 0,
                    link_idx,
                    offset: 0,
                    len: 0,
                }],
                total_bytes: 0,
                active_links: healthy_indices.len(),
            });
        }

        let count = total_bytes.div_ceil(chunk_sz);
        let mut stripes = Vec::with_capacity(count);
        let mut offset = 0usize;
        let mut stripe_idx = 0u32;
        while offset < total_bytes {
            let len = (total_bytes - offset).min(chunk_sz);
            let link_idx = healthy_indices[self.next_cursor % healthy_indices.len()];
            self.next_cursor = (self.next_cursor + 1) % healthy_indices.len();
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
            stripe_idx = stripe_idx
                .checked_add(1)
                .ok_or_else(|| DistributedError::Protocol("MCDMA stripe count overflow".into()))?;
        }

        Ok(StripePlan {
            stripes,
            total_bytes,
            active_links: healthy_indices.len(),
        })
    }
}

/// Low-level multi-link transport abstraction implemented by `libmcdma.dylib`
/// bindings and [`FakeMcdmaFabric`].
pub trait McdmaLinkTransport: Send + Sync {
    /// Transmit an authenticated stripe frame over `link_idx`.
    fn send_stripe(&self, link_idx: usize, frame: &[u8]) -> DistributedResult<()>;

    /// Pop the next received stripe frame from any link (returns `Some((link_idx, frame))`).
    fn recv_any_stripe(&self) -> DistributedResult<Option<(usize, Vec<u8>)>>;

    /// Whether `link_idx` currently reports carrier up.
    fn is_link_up(&self, link_idx: usize) -> bool;
}

/// Telemetry summary of one striped MCDMA transfer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McdmaTransferReport {
    pub transfer_id: u64,
    pub total_bytes: usize,
    pub total_stripes: usize,
    pub failovers: usize,
    pub per_link_stripes: Vec<usize>,
}

/// Authenticated N-link striped MCDMA endpoint with automatic failover.
pub struct McdmaEndpoint<T: McdmaLinkTransport> {
    pub(super) session: McdmaSession,
    scheduler: StripedChunkScheduler,
    transport: T,
    epoch: LinkEpoch,
    stripe_bytes: usize,
    /// Highest `transfer_id` already sealed by this endpoint; enforced strictly
    /// monotonic so a caller can never accidentally reuse an AES-GCM nonce.
    last_sent_transfer_id: Option<u64>,
}

impl<T: McdmaLinkTransport> McdmaEndpoint<T> {
    /// Wrap an authenticated [`McdmaSession`] and link transport.
    pub fn new(session: McdmaSession, transport: T) -> DistributedResult<Self> {
        let devices = session.local_hello().devices.clone();
        let epoch = session.local_hello().epoch;
        let scheduler = StripedChunkScheduler::new(devices)?;
        Ok(Self {
            session,
            scheduler,
            transport,
            epoch,
            stripe_bytes: MCDMA_DEFAULT_STRIPE_BYTES,
            last_sent_transfer_id: None,
        })
    }

    /// Override the per-stripe chunk size (`1..=MCDMA_MAX_STRIPE_BYTES`).
    #[must_use]
    pub fn with_stripe_bytes(mut self, stripe_bytes: usize) -> Self {
        self.stripe_bytes = stripe_bytes.clamp(1, MCDMA_MAX_STRIPE_BYTES);
        self
    }

    /// Borrow the underlying [`StripedChunkScheduler`].
    pub fn scheduler(&self) -> &StripedChunkScheduler {
        &self.scheduler
    }

    /// Borrow the underlying link transport.
    pub fn transport(&self) -> &T {
        &self.transport
    }

    /// Active monotonic [`LinkEpoch`].
    pub fn epoch(&self) -> LinkEpoch {
        self.epoch
    }

    /// Seal and stripe `payload` across healthy links using an automatically
    /// allocated, strictly monotonic `transfer_id` so AES-GCM nonces never repeat.
    pub fn send_striped_auto(&mut self, payload: &[u8]) -> DistributedResult<McdmaTransferReport> {
        let next_id = self
            .last_sent_transfer_id
            .map_or(1, |prev| prev.saturating_add(1));
        self.send_striped(next_id, payload)
    }

    /// Seal and stripe `payload` across healthy links, failing over any stripe
    /// whose assigned link drops mid-transfer onto a surviving link.
    ///
    /// Enforces strictly increasing `transfer_id` per session to guarantee
    /// Noise AES-256-GCM nonces are never reused across distinct transfers.
    pub fn send_striped(
        &mut self,
        transfer_id: u64,
        payload: &[u8],
    ) -> DistributedResult<McdmaTransferReport> {
        if let Some(prev) = self.last_sent_transfer_id
            && transfer_id <= prev
        {
            return Err(DistributedError::Protocol(format!(
                "MCDMA transfer_id {transfer_id} is not strictly greater than previous {prev} \
                 (refusing to risk AES-GCM nonce reuse)"
            )));
        }
        let plan = self.scheduler.plan(payload.len(), self.stripe_bytes)?;
        let total_stripes = u32::try_from(plan.stripes.len()).map_err(|_| {
            DistributedError::Protocol("MCDMA stripe count exceeds u32::MAX".into())
        })?;
        // Reserve `transfer_id` before sealing any stripe so even a partially
        // failed send can never cause the same transfer_id/nonce to be reused.
        self.last_sent_transfer_id = Some(transfer_id);
        let mut per_link_stripes = vec![0usize; self.scheduler.total_links()];
        let mut failovers = 0usize;

        for assignment in &plan.stripes {
            let offset_u32 = u32::try_from(assignment.offset).map_err(|_| {
                DistributedError::Protocol("MCDMA payload offset exceeds u32::MAX".into())
            })?;
            let slice = &payload[assignment.offset..assignment.offset + assignment.len];
            // Seal once per stripe so failover reuses the exact same ciphertext
            // without ever reusing a Noise AEAD nonce with different plaintext.
            let sealed = self.session.seal_stripe(
                self.epoch.epoch,
                transfer_id,
                assignment.stripe_idx,
                total_stripes,
                offset_u32,
                slice,
            )?;

            let mut target_link = assignment.link_idx;
            loop {
                match self.transport.send_stripe(target_link, &sealed) {
                    Ok(()) => {
                        per_link_stripes[target_link] += 1;
                        break;
                    }
                    Err(_) => {
                        self.scheduler.mark_link_failed(target_link);
                        failovers += 1;
                        match self.scheduler.next_healthy_link(Some(target_link)) {
                            Some(fallback) => target_link = fallback,
                            None => {
                                return Err(DistributedError::Protocol(format!(
                                    "MCDMA transfer {transfer_id} failed: no healthy links remaining after {failovers} failover(s)"
                                )));
                            }
                        }
                    }
                }
            }
        }

        self.epoch.advance_step();
        Ok(McdmaTransferReport {
            transfer_id,
            total_bytes: payload.len(),
            total_stripes: plan.stripes.len(),
            failovers,
            per_link_stripes,
        })
    }

    /// Receive, authenticate, and reassemble all stripes of `expected_transfer_id`
    /// into a contiguous buffer of `expected_len` bytes regardless of link arrival order.
    pub fn recv_striped(
        &mut self,
        expected_transfer_id: u64,
        expected_len: usize,
    ) -> DistributedResult<Vec<u8>> {
        let mut out = vec![0u8; expected_len];
        let mut seen_stripes: Option<Vec<bool>> = None;
        let mut received_count = 0usize;
        let mut received_bytes = 0usize;

        loop {
            let Some((_link_idx, frame)) = self.transport.recv_any_stripe()? else {
                return Err(DistributedError::Protocol(format!(
                    "MCDMA transfer {expected_transfer_id} truncated after {received_count} stripes"
                )));
            };
            let decoded = self.session.open_stripe(&frame, self.epoch.epoch)?;
            if decoded.transfer_id != expected_transfer_id {
                return Err(DistributedError::Protocol(format!(
                    "MCDMA unexpected transfer_id {} (expected {expected_transfer_id})",
                    decoded.transfer_id
                )));
            }
            let total = decoded.total_stripes as usize;
            if total == 0 || total > expected_len.max(1) {
                return Err(DistributedError::Protocol(format!(
                    "MCDMA stripe declared invalid total_stripes {total} for payload of {expected_len} bytes"
                )));
            }
            let idx = decoded.stripe_idx as usize;
            if idx >= total {
                return Err(DistributedError::Protocol(format!(
                    "MCDMA stripe index {idx} out of bounds for {total} stripes"
                )));
            }
            let flags = seen_stripes.get_or_insert_with(|| vec![false; total]);
            if flags.len() != total {
                return Err(DistributedError::Protocol(format!(
                    "MCDMA inconsistent total_stripes {} vs {}",
                    total,
                    flags.len()
                )));
            }
            if flags[idx] {
                return Err(DistributedError::Auth(format!(
                    "duplicate/replayed MCDMA stripe {idx} in transfer {expected_transfer_id}"
                )));
            }
            let start = decoded.offset as usize;
            let end = start
                .checked_add(decoded.payload.len())
                .ok_or_else(|| DistributedError::Protocol("MCDMA stripe offset overflow".into()))?;
            if end > expected_len {
                return Err(DistributedError::Protocol(format!(
                    "MCDMA stripe range {start}..{end} exceeds expected payload {expected_len}"
                )));
            }
            out[start..end].copy_from_slice(&decoded.payload);
            flags[idx] = true;
            received_count += 1;
            received_bytes += decoded.payload.len();
            if received_count == total {
                if received_bytes != expected_len {
                    return Err(DistributedError::Protocol(format!(
                        "MCDMA reassembled {received_bytes} bytes, expected {expected_len}"
                    )));
                }
                self.epoch.advance_step();
                return Ok(out);
            }
        }
    }
}

// ─── FakeMcdmaFabric Test Harness ───────────────────────────────────────────

struct FakeLinkState {
    up: bool,
    corrupt_next: bool,
    tx_bytes: u64,
    tx_stripes: usize,
    a_to_b: VecDeque<Vec<u8>>,
    b_to_a: VecDeque<Vec<u8>>,
}

struct FakeFabricInner {
    links: Vec<FakeLinkState>,
    poll_cursor: usize,
}

/// In-memory multi-link Thunderbolt 5 MCDMA fabric test harness simulating
/// `1..=8` `rdma_en*` links with injectable cable drops, recovery, and
/// corruption.
#[derive(Clone)]
pub struct FakeMcdmaFabric {
    inner: Arc<Mutex<FakeFabricInner>>,
    num_links: usize,
}

/// One peer's directional handle onto a [`FakeMcdmaFabric`].
#[derive(Clone)]
pub struct FakeMcdmaPort {
    inner: Arc<Mutex<FakeFabricInner>>,
    is_a: bool,
}

impl FakeMcdmaFabric {
    /// Create a simulated `num_links`-cable TB5 fabric (`1..=8`).
    pub fn new(num_links: usize) -> DistributedResult<Self> {
        if !(MCDMA_MIN_LINKS..=MCDMA_MAX_LINKS).contains(&num_links) {
            return Err(DistributedError::Config(format!(
                "FakeMcdmaFabric requires {}..={} links, got {num_links}",
                MCDMA_MIN_LINKS, MCDMA_MAX_LINKS
            )));
        }
        let links = (0..num_links)
            .map(|_| FakeLinkState {
                up: true,
                corrupt_next: false,
                tx_bytes: 0,
                tx_stripes: 0,
                a_to_b: VecDeque::new(),
                b_to_a: VecDeque::new(),
            })
            .collect();
        Ok(Self {
            inner: Arc::new(Mutex::new(FakeFabricInner {
                links,
                poll_cursor: 0,
            })),
            num_links,
        })
    }

    /// Generate valid matching local/remote [`McdmaDeviceSpec`] lists for this fabric.
    pub fn device_pair(&self, mtu: u32) -> (Vec<McdmaDeviceSpec>, Vec<McdmaDeviceSpec>) {
        let mut a = Vec::with_capacity(self.num_links);
        let mut b = Vec::with_capacity(self.num_links);
        for i in 0..self.num_links {
            a.push(McdmaDeviceSpec {
                device_name: format!("rdma_en{}", i + 2),
                gid: format!("fe80::a:{:x}", i + 1),
                gid_index: 0,
                mtu,
                link_speed_gbps: 80.0,
            });
            b.push(McdmaDeviceSpec {
                device_name: format!("rdma_en{}", i + 2),
                gid: format!("fe80::b:{:x}", i + 1),
                gid_index: 0,
                mtu,
                link_speed_gbps: 80.0,
            });
        }
        (a, b)
    }

    /// Return the two peer transport ports `(port_a, port_b)`.
    pub fn ports(&self) -> (FakeMcdmaPort, FakeMcdmaPort) {
        (
            FakeMcdmaPort {
                inner: Arc::clone(&self.inner),
                is_a: true,
            },
            FakeMcdmaPort {
                inner: Arc::clone(&self.inner),
                is_a: false,
            },
        )
    }

    /// Bootstrap an authenticated `(endpoint_a, endpoint_b)` pair over this fake
    /// fabric using `secret_a` and `secret_b` (pass mismatched secrets to test
    /// bad-auth rejection!).
    pub fn bootstrap_endpoints(
        &self,
        secret_a: &ClusterSecret,
        secret_b: &ClusterSecret,
        qos: McdmaFabricQos,
        mtu: u32,
    ) -> DistributedResult<(McdmaEndpoint<FakeMcdmaPort>, McdmaEndpoint<FakeMcdmaPort>)> {
        let (devs_a, devs_b) = self.device_pair(mtu);
        let hello_a = McdmaBootstrapHello {
            rank: 0,
            world_size: 2,
            epoch: LinkEpoch::initial(),
            qos,
            devices: devs_a,
        };
        let hello_b = McdmaBootstrapHello {
            rank: 1,
            world_size: 2,
            epoch: LinkEpoch::initial(),
            qos,
            devices: devs_b,
        };
        let (initiator, msg1) = McdmaBootstrapInitiator::start(secret_a, hello_a)?;
        let (msg2, session_b) = accept_mcdma_bootstrap(secret_b, hello_b, &msg1)?;
        let session_a = initiator.finish(&msg2)?;
        let (port_a, port_b) = self.ports();
        Ok((
            McdmaEndpoint::new(session_a, port_a)?,
            McdmaEndpoint::new(session_b, port_b)?,
        ))
    }

    /// Simulate unplugging TB5 cable `link_idx`.
    pub fn drop_link(&self, link_idx: usize) {
        let mut inner = locked(&self.inner);
        if let Some(link) = inner.links.get_mut(link_idx) {
            link.up = false;
        }
    }

    /// Simulate reconnecting TB5 cable `link_idx`.
    pub fn restore_link(&self, link_idx: usize) {
        let mut inner = locked(&self.inner);
        if let Some(link) = inner.links.get_mut(link_idx) {
            link.up = true;
        }
    }

    /// Flip a bit on the next frame transmitted across `link_idx` (tamper test).
    pub fn corrupt_next_stripe(&self, link_idx: usize) {
        let mut inner = locked(&self.inner);
        if let Some(link) = inner.links.get_mut(link_idx) {
            link.corrupt_next = true;
        }
    }

    /// Return `(stripes_sent, bytes_sent)` per link.
    pub fn link_stats(&self) -> Vec<(usize, u64)> {
        let inner = locked(&self.inner);
        inner
            .links
            .iter()
            .map(|l| (l.tx_stripes, l.tx_bytes))
            .collect()
    }
}

impl McdmaLinkTransport for FakeMcdmaPort {
    fn send_stripe(&self, link_idx: usize, frame: &[u8]) -> DistributedResult<()> {
        let mut inner = locked(&self.inner);
        let link = inner.links.get_mut(link_idx).ok_or_else(|| {
            DistributedError::Config(format!("invalid MCDMA link_idx {link_idx}"))
        })?;
        if !link.up {
            return Err(DistributedError::Io(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                format!("MCDMA link {link_idx} carrier down"),
            )));
        }
        let mut wire = frame.to_vec();
        if link.corrupt_next {
            link.corrupt_next = false;
            if let Some(last) = wire.last_mut() {
                *last ^= 0x01;
            }
        }
        link.tx_stripes += 1;
        link.tx_bytes = link.tx_bytes.saturating_add(wire.len() as u64);
        if self.is_a {
            link.a_to_b.push_back(wire);
        } else {
            link.b_to_a.push_back(wire);
        }
        Ok(())
    }

    fn recv_any_stripe(&self) -> DistributedResult<Option<(usize, Vec<u8>)>> {
        let mut inner = locked(&self.inner);
        let n = inner.links.len();
        let start = inner.poll_cursor % n;
        for step in 0..n {
            let idx = (start + step) % n;
            let queue = if self.is_a {
                &mut inner.links[idx].b_to_a
            } else {
                &mut inner.links[idx].a_to_b
            };
            if let Some(frame) = queue.pop_front() {
                inner.poll_cursor = (idx + 1) % n;
                return Ok(Some((idx, frame)));
            }
        }
        Ok(None)
    }

    fn is_link_up(&self, link_idx: usize) -> bool {
        let inner = locked(&self.inner);
        inner.links.get(link_idx).is_some_and(|l| l.up)
    }
}
