//! Ring collectives over a pair of transport halves.
//!
//! One implementation of the ring algorithms serves every backend that owns a
//! ring (the manual-peer [`RingBackend`](crate::ring::RingBackend) and the
//! auto-discovery backend), so a fix lands in both.
//!
//! # Semantics
//!
//! All collectives work on `f32` (gradients are summed in single precision,
//! as every rank holds them) or on raw bytes. For a buffer of `len` elements
//! on `N` ranks the buffer is cut into `N` chunks ([`chunk_range`]: the first
//! `len % N` chunks hold one extra element) and:
//!
//! - [`reduce_scatter`](RingCollective::reduce_scatter) leaves rank `r` with
//!   the reduced chunk `r` and nothing meaningful elsewhere;
//! - [`all_gather_in_place`](RingCollective::all_gather_in_place) takes each
//!   rank's chunk `r` to every rank;
//! - [`all_reduce`](RingCollective::all_reduce) is the two in sequence, moving
//!   `2 (N - 1) / N` of the buffer per rank, which is bandwidth-optimal.
//!
//! # Determinism
//!
//! The order in which contributions to chunk `c` are added is fixed by the
//! ring: `((x[c+1] + x[c+2]) + ...) + x[c]` over ranks, whatever the timing,
//! so repeated runs give the same bits. All-gather copies the finished chunk,
//! so every rank ends with the same bits too. Chunks are summed in different
//! rank orders from one another; that is inherent to a ring and deterministic.
//!
//! # Failure & Recovery
//!
//! Every collective starts with a small header naming the operation, its
//! monotonic [`LinkEpoch`], its sequence
//! number and its size. Ranks that disagree (different lengths, stale epoch,
//! one rank in a barrier while another reduces) fail loudly and permanently
//! poison the ring (`DistributedError::ChannelPoisoned`). A future dropped
//! mid-flight also poisons the ring because its stream position is unknown.
//!
//! Transient transport drops (peer EOF, TCP reset, idle timeout) transition the
//! ring into a recoverable *degraded* state tracked by
//! [`PeerHealthTracker`] (exponential
//! backoff + flap-storm quarantine) instead of permanently poisoning it, so
//! callers can re-validate peers and call [`RingCollective::recover_links`] on
//! a higher monotonic epoch.

use crate::ReduceOp;
use crate::error::{DistributedError, DistributedResult};
use crate::link_recovery::{
    LinkEpoch, PeerHealthTracker, PeerIdentityCheck, PeerRevalidator, PeerStatus, RecoveryDecision,
    RecoveryPolicy, is_transient_link_error,
};
use crate::transport::{TransportReceiver, TransportSender};
use anyhow::Result;
use pmetal_core::sync::locked;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::Mutex;
use zerocopy::{FromBytes, IntoBytes};

#[cfg(not(target_endian = "little"))]
compile_error!("the ring moves f32 in native byte order and assumes a little-endian host");

/// Elements per wire message inside a ring step (8 MiB of `f32`). A step is
/// sent as a run of these so the receiver can reduce one while the next is in
/// flight, and so no message approaches any size limit.
pub const SEGMENT_ELEMS: usize = 2 << 20;

/// Maximum bytes a single rank may announce in [`RingCollective::all_gather_bytes`].
/// Prevents a compromised peer from triggering an unbounded allocation via an
/// inflated length prefix.
pub const MAX_ALL_GATHER_BYTES_PER_RANK: u64 = 256 << 20;

/// Maximum aggregate bytes allocated across all ranks in one
/// [`RingCollective::all_gather_bytes`] call.
pub const MAX_ALL_GATHER_TOTAL_BYTES: u64 = 1 << 30;

/// Handle for a cancellable background heartbeat monitor spawned by
/// [`RingCollective::spawn_heartbeat_monitor`]. Dropping the handle signals
/// shutdown automatically.
pub struct HeartbeatMonitorHandle {
    shutdown: tokio::sync::watch::Sender<bool>,
    task: Option<tokio::task::JoinHandle<()>>,
}

impl HeartbeatMonitorHandle {
    /// Signal the monitor task to stop promptly.
    pub fn cancel(&self) {
        let _ = self.shutdown.send(true);
    }

    /// Cancel the monitor and wait for its task to exit cleanly.
    pub async fn shutdown(mut self) {
        self.cancel();
        if let Some(task) = self.task.take() {
            let _ = task.await;
        }
    }
}

impl Drop for HeartbeatMonitorHandle {
    fn drop(&mut self) {
        self.cancel();
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

/// The `idx`-th of `parts` contiguous chunks of `len` elements; the first
/// `len % parts` chunks are one element longer.
pub fn chunk_range(len: usize, parts: usize, idx: usize) -> Range<usize> {
    let base = len / parts;
    let extra = len % parts;
    let start = idx * base + idx.min(extra);
    start..start + base + usize::from(idx < extra)
}

/// What a collective is, as announced to the next rank at its start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OpHeader {
    kind: OpKind,
    /// Monotonic link epoch; rejects stale-epoch headers after reconnect.
    epoch: u64,
    seq: u64,
    /// Elements (or bytes) this rank contributes.
    len: u64,
    /// The reduction, or the broadcast root.
    arg: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum OpKind {
    AllReduce = 1,
    ReduceScatter = 2,
    AllGather = 3,
    AllGatherBytes = 4,
    Broadcast = 5,
    Barrier = 6,
}

impl OpKind {
    fn name(self) -> &'static str {
        match self {
            Self::AllReduce => "all_reduce",
            Self::ReduceScatter => "reduce_scatter",
            Self::AllGather => "all_gather",
            Self::AllGatherBytes => "all_gather_bytes",
            Self::Broadcast => "broadcast",
            Self::Barrier => "barrier",
        }
    }

    fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            1 => Self::AllReduce,
            2 => Self::ReduceScatter,
            3 => Self::AllGather,
            4 => Self::AllGatherBytes,
            5 => Self::Broadcast,
            6 => Self::Barrier,
            _ => return None,
        })
    }
}

impl OpHeader {
    const LEN: usize = 1 + 8 + 8 + 8 + 4;

    fn encode(&self) -> [u8; Self::LEN] {
        let mut out = [0u8; Self::LEN];
        out[0] = self.kind as u8;
        out[1..9].copy_from_slice(&self.epoch.to_le_bytes());
        out[9..17].copy_from_slice(&self.seq.to_le_bytes());
        out[17..25].copy_from_slice(&self.len.to_le_bytes());
        out[25..29].copy_from_slice(&self.arg.to_le_bytes());
        out
    }

    fn decode(b: &[u8; Self::LEN]) -> Result<Self, DistributedError> {
        let kind = OpKind::from_u8(b[0]).ok_or_else(|| {
            DistributedError::Protocol(format!("unknown collective kind {} from peer", b[0]))
        })?;
        Ok(Self {
            kind,
            epoch: u64::from_le_bytes([b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8]]),
            seq: u64::from_le_bytes([b[9], b[10], b[11], b[12], b[13], b[14], b[15], b[16]]),
            len: u64::from_le_bytes([b[17], b[18], b[19], b[20], b[21], b[22], b[23], b[24]]),
            arg: u32::from_le_bytes([b[25], b[26], b[27], b[28]]),
        })
    }
}

struct RingLink {
    next: TransportSender,
    prev: TransportReceiver,
    /// Monotonic link incarnation counter; incremented on each recovery.
    epoch: u64,
    /// Collectives started so far in this epoch; every rank counts alike.
    seq: u64,
}

/// A ring of ranks and the collectives that run on it.
pub struct RingCollective {
    rank: usize,
    world_size: usize,
    link: Mutex<RingLink>,
    poisoned: AtomicBool,
    degraded: AtomicBool,
    health: std::sync::Mutex<PeerHealthTracker>,
    sent: Arc<AtomicU64>,
    received: Arc<AtomicU64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpOutcome {
    InFlight,
    Succeeded,
    TransientFailure,
    PermanentFailure,
}

/// Tracks the outcome of an in-flight collective.
///
/// - A dropped future (`InFlight`) leaves the stream mid-frame and permanently
///   poisons the ring.
/// - Unrecoverable protocol/auth errors or exhausted retry budgets permanently
///   poison the ring.
/// - Transient transport drops mark the ring *degraded* so callers can back off
///   and call [`RingCollective::recover_links`].
struct OpGuard<'a> {
    poisoned: &'a AtomicBool,
    degraded: &'a AtomicBool,
    health: &'a std::sync::Mutex<PeerHealthTracker>,
    outcome: OpOutcome,
}

impl OpGuard<'_> {
    fn succeed(mut self) {
        self.outcome = OpOutcome::Succeeded;
        locked(self.health).record_step_complete(Instant::now());
    }

    fn fail(mut self, err: &anyhow::Error) {
        let now = Instant::now();
        let is_transient = err
            .downcast_ref::<DistributedError>()
            .is_some_and(is_transient_link_error);
        if is_transient {
            let decision = locked(self.health).record_transient_drop(err.to_string(), now);
            match decision {
                RecoveryDecision::RetryAfter { .. } | RecoveryDecision::Quarantined { .. } => {
                    self.degraded.store(true, Ordering::SeqCst);
                    self.outcome = OpOutcome::TransientFailure;
                }
                RecoveryDecision::Exhausted { .. } => {
                    self.poisoned.store(true, Ordering::SeqCst);
                    self.outcome = OpOutcome::PermanentFailure;
                }
            }
        } else {
            locked(self.health).record_unrecoverable_failure(err.to_string());
            self.poisoned.store(true, Ordering::SeqCst);
            self.outcome = OpOutcome::PermanentFailure;
        }
    }
}

impl Drop for OpGuard<'_> {
    fn drop(&mut self) {
        if self.outcome == OpOutcome::InFlight {
            locked(self.health)
                .record_unrecoverable_failure("collective future cancelled mid-flight");
            self.poisoned.store(true, Ordering::SeqCst);
        }
    }
}

/// Split one slice into an immutable view of `send` and a mutable view of
/// `recv`. The ranges must be disjoint.
fn disjoint(data: &mut [f32], send: Range<usize>, recv: Range<usize>) -> (&[f32], &mut [f32]) {
    debug_assert!(send.end <= recv.start || recv.end <= send.start);
    if send.start <= recv.start {
        let (head, tail) = data.split_at_mut(recv.start);
        (&head[send], &mut tail[..recv.end - recv.start])
    } else {
        let (head, tail) = data.split_at_mut(send.start);
        (&tail[..send.end - send.start], &mut head[recv])
    }
}

impl RingCollective {
    /// Wrap the two halves of a formed ring: `next` sends to rank
    /// `(rank + 1) % world_size`, `prev` receives from rank
    /// `(rank - 1) % world_size`.
    pub fn new(
        rank: usize,
        world_size: usize,
        next: TransportSender,
        prev: TransportReceiver,
    ) -> Self {
        Self::with_recovery_policy(rank, world_size, next, prev, RecoveryPolicy::default())
    }

    /// Wrap the two halves of a formed ring with an explicit [`RecoveryPolicy`].
    pub fn with_recovery_policy(
        rank: usize,
        world_size: usize,
        next: TransportSender,
        prev: TransportReceiver,
        policy: RecoveryPolicy,
    ) -> Self {
        Self::with_recovery_policy_and_epoch(rank, world_size, next, prev, policy, 0)
    }

    /// Wrap the two halves of a formed ring starting at `initial_epoch` (used
    /// after reconnect max-epoch negotiation).
    pub fn with_recovery_policy_and_epoch(
        rank: usize,
        world_size: usize,
        next: TransportSender,
        prev: TransportReceiver,
        policy: RecoveryPolicy,
        initial_epoch: u64,
    ) -> Self {
        assert!(
            world_size >= 1 && rank < world_size,
            "rank {rank} outside a world of {world_size}"
        );
        let (sent, received) = (next.byte_counter(), prev.byte_counter());
        let next_rank = (rank + 1) % world_size;
        Self {
            rank,
            world_size,
            link: Mutex::new(RingLink {
                next,
                prev,
                epoch: initial_epoch,
                seq: 0,
            }),
            poisoned: AtomicBool::new(false),
            degraded: AtomicBool::new(false),
            health: std::sync::Mutex::new(PeerHealthTracker::with_epoch(
                next_rank,
                policy,
                LinkEpoch::new(initial_epoch, 0),
                Instant::now(),
            )),
            sent,
            received,
        }
    }

    /// Payload bytes this rank has sent and received over the ring so far
    /// (not counting framing or encryption overhead).
    pub fn traffic(&self) -> (u64, u64) {
        (
            self.sent.load(Ordering::Relaxed),
            self.received.load(Ordering::Relaxed),
        )
    }

    /// This rank.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Number of ranks.
    pub fn world_size(&self) -> usize {
        self.world_size
    }

    /// Whether an unrecoverable failure (or exhausted retries) has permanently
    /// poisoned this ring.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::SeqCst)
    }

    /// Whether a transient link drop placed this ring in a recoverable degraded
    /// state awaiting [`recover_links`](Self::recover_links).
    pub fn is_degraded(&self) -> bool {
        self.degraded.load(Ordering::SeqCst) && !self.is_poisoned()
    }

    /// Active monotonic [`LinkEpoch`] of this ring.
    pub fn current_epoch(&self) -> LinkEpoch {
        locked(&self.health).epoch()
    }

    /// Snapshot the next-peer health, recent flap count, quarantine remaining,
    /// and 5 s idle heartbeat poll status (`peer_status` helper).
    pub fn peer_status(&self) -> PeerStatus {
        locked(&self.health).peer_status(Instant::now())
    }

    /// True if the 5 s idle health poll interval has elapsed and a heartbeat
    /// check is due.
    pub fn needs_health_poll(&self) -> bool {
        locked(&self.health).should_poll_health(Instant::now())
    }

    /// Record a received heartbeat acknowledgement (pong), rejecting stale epochs.
    pub fn record_heartbeat_ack(
        &self,
        incoming_epoch: LinkEpoch,
        rtt: Duration,
    ) -> DistributedResult<()> {
        locked(&self.health).record_heartbeat_ack(incoming_epoch, rtt, Instant::now())
    }

    /// Swap in freshly authenticated transport halves after a transient link
    /// drop, executing `validator` (identity + MTU re-validation) and advancing
    /// the monotonic [`LinkEpoch`].
    ///
    /// Refuses recovery if the ring is permanently poisoned or currently inside
    /// a flap-storm quarantine cooldown window.
    pub async fn recover_links(
        &self,
        next: TransportSender,
        prev: TransportReceiver,
        peer: &PeerIdentityCheck,
        validator: &dyn PeerRevalidator,
    ) -> DistributedResult<LinkEpoch> {
        let next_epoch = self.current_epoch().epoch.saturating_add(1);
        self.recover_links_at_epoch(next, prev, next_epoch, peer, validator)
            .await
    }

    /// Like [`Self::recover_links`], adopting at least `negotiated_epoch` so
    /// reconnecting and restarted ranks converge on one shared monotonic epoch.
    pub async fn recover_links_at_epoch(
        &self,
        mut next: TransportSender,
        mut prev: TransportReceiver,
        negotiated_epoch: u64,
        peer: &PeerIdentityCheck,
        validator: &dyn PeerRevalidator,
    ) -> DistributedResult<LinkEpoch> {
        if self.is_poisoned() {
            return Err(DistributedError::ChannelPoisoned);
        }
        let mut link = self.link.lock().await;
        if self.is_poisoned() {
            return Err(DistributedError::ChannelPoisoned);
        }
        let now = Instant::now();
        let new_epoch = {
            let mut health = locked(&self.health);
            match health.record_reconnected_at_epoch(peer, validator, negotiated_epoch, now) {
                Ok(epoch) => epoch,
                Err(err) => {
                    if health.state().is_poisoned() {
                        self.poisoned.store(true, Ordering::SeqCst);
                    }
                    return Err(err);
                }
            }
        };
        next.share_byte_counter(Arc::clone(&self.sent));
        prev.share_byte_counter(Arc::clone(&self.received));
        link.next = next;
        link.prev = prev;
        link.epoch = new_epoch.epoch;
        link.seq = new_epoch.step;
        self.degraded.store(false, Ordering::SeqCst);
        Ok(new_epoch)
    }

    /// Spawn a cancellable background heartbeat monitor that wakes every
    /// `tick_interval`, checks [`Self::needs_health_poll`], and invokes
    /// `on_poll` with the live [`PeerStatus`] snapshot whenever the idle health
    /// poll window has elapsed.
    ///
    /// Holds only a `Weak` reference so dropping the ring stops the task cleanly.
    pub fn spawn_heartbeat_monitor<F>(
        self: &Arc<Self>,
        tick_interval: Duration,
        on_poll: F,
    ) -> HeartbeatMonitorHandle
    where
        F: Fn(PeerStatus) + Send + Sync + 'static,
    {
        let (shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);
        let weak = Arc::downgrade(self);
        let tick = tick_interval.max(Duration::from_millis(10));
        let task = tokio::spawn(async move {
            let mut interval = tokio::time::interval(tick);
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                tokio::select! {
                    changed = shutdown_rx.changed() => {
                        if changed.is_err() || *shutdown_rx.borrow() {
                            break;
                        }
                    }
                    _ = interval.tick() => {
                        let Some(ring) = weak.upgrade() else {
                            break;
                        };
                        if ring.is_poisoned() {
                            break;
                        }
                        if ring.needs_health_poll() {
                            let status = ring.peer_status();
                            on_poll(status);
                        }
                    }
                }
            }
        });
        HeartbeatMonitorHandle {
            shutdown: shutdown_tx,
            task: Some(task),
        }
    }

    /// Helper used by Kani proofs to verify `OpHeader` encode/decode roundtrip.
    #[cfg(kani)]
    pub(crate) fn kani_op_header_roundtrip(
        kind_raw: u8,
        epoch: u64,
        seq: u64,
        len: u64,
        arg: u32,
    ) -> bool {
        let Some(kind) = OpKind::from_u8(kind_raw) else {
            let mut bytes = [0u8; OpHeader::LEN];
            bytes[0] = kind_raw;
            return OpHeader::decode(&bytes).is_err();
        };
        let hdr = OpHeader {
            kind,
            epoch,
            seq,
            len,
            arg,
        };
        let enc = hdr.encode();
        matches!(OpHeader::decode(&enc), Ok(decoded) if decoded == hdr)
    }

    /// Lock the link, start a collective of `kind`, and exchange its header
    /// with the neighbours. The returned guard tracks success vs transient
    /// degradation vs permanent poisoning.
    async fn begin(
        &self,
        kind: OpKind,
        len: usize,
        arg: u32,
    ) -> Result<(tokio::sync::MutexGuard<'_, RingLink>, OpGuard<'_>)> {
        if self.is_poisoned() {
            return Err(DistributedError::ChannelPoisoned.into());
        }
        if self.is_degraded() {
            return Err(DistributedError::TopologyChanged.into());
        }
        let mut link = self.link.lock().await;
        if self.is_poisoned() {
            return Err(DistributedError::ChannelPoisoned.into());
        }
        if self.is_degraded() {
            return Err(DistributedError::TopologyChanged.into());
        }
        let guard = OpGuard {
            poisoned: &self.poisoned,
            degraded: &self.degraded,
            health: &self.health,
            outcome: OpOutcome::InFlight,
        };
        let mine = OpHeader {
            kind,
            epoch: link.epoch,
            seq: link.seq,
            len: len as u64,
            arg,
        };
        link.seq += 1;
        if self.world_size > 1 {
            let outgoing = mine.encode();
            let mut theirs = [0u8; OpHeader::LEN];
            let header_exchange: Result<()> = async {
                let RingLink { next, prev, .. } = &mut *link;
                tokio::try_join!(next.send(&outgoing), prev.recv(&mut theirs))?;
                let theirs = OpHeader::decode(&theirs)?;
                check_header(&mine, &theirs, self.world_size)?;
                Ok(())
            }
            .await;
            if let Err(err) = header_exchange {
                guard.fail(&err);
                return Err(err);
            }
        }
        Ok((link, guard))
    }

    /// Reduce `data` across the ring so that this rank holds the reduced
    /// chunk `rank` ([`chunk_range`]); the rest of `data` is left holding
    /// partial sums and must not be read. Returns the owned range.
    pub async fn reduce_scatter(&self, data: &mut [f32], op: ReduceOp) -> Result<Range<usize>> {
        let (mut link, guard) = self
            .begin(OpKind::ReduceScatter, data.len(), op_code(op))
            .await?;
        match self.reduce_scatter_inner(&mut link, data, op).await {
            Ok(owned) => {
                guard.succeed();
                Ok(owned)
            }
            Err(err) => {
                guard.fail(&err);
                Err(err)
            }
        }
    }

    async fn reduce_scatter_inner(
        &self,
        link: &mut RingLink,
        data: &mut [f32],
        op: ReduceOp,
    ) -> Result<Range<usize>> {
        let (n, rank, len) = (self.world_size, self.rank, data.len());
        let owned = chunk_range(len, n, rank);
        if n > 1 {
            let largest = chunk_range(len, n, 0).len().min(SEGMENT_ELEMS);
            let mut scratch = vec![0f32; largest];
            for step in 0..n - 1 {
                // The chunk this rank forwards was reduced by its
                // predecessor one step ago; the one it receives is the
                // predecessor's, which it adds its own contribution to.
                let send = chunk_range(len, n, (rank + 2 * n - step - 1) % n);
                let recv = chunk_range(len, n, (rank + 2 * n - step - 2) % n);
                let (send, recv) = disjoint(data, send, recv);
                let RingLink { next, prev, .. } = &mut *link;
                tokio::try_join!(send_f32(next, send), recv_add_f32(prev, recv, &mut scratch))?;
            }
        }
        if op == ReduceOp::Mean {
            let divisor = n as f32;
            for x in &mut data[owned.clone()] {
                *x /= divisor;
            }
        }
        Ok(owned)
    }

    /// Complete `data` on every rank, given that each rank's chunk `rank`
    /// ([`chunk_range`]) is final.
    pub async fn all_gather_in_place(&self, data: &mut [f32]) -> Result<()> {
        let (mut link, guard) = self.begin(OpKind::AllGather, data.len(), 0).await?;
        match self.all_gather_inner(&mut link, data).await {
            Ok(()) => {
                guard.succeed();
                Ok(())
            }
            Err(err) => {
                guard.fail(&err);
                Err(err)
            }
        }
    }

    async fn all_gather_inner(&self, link: &mut RingLink, data: &mut [f32]) -> Result<()> {
        let (n, rank, len) = (self.world_size, self.rank, data.len());
        for step in 0..n.saturating_sub(1) {
            let send = chunk_range(len, n, (rank + n - step) % n);
            let recv = chunk_range(len, n, (rank + 2 * n - step - 1) % n);
            let (send, recv) = disjoint(data, send, recv);
            let RingLink { next, prev, .. } = &mut *link;
            tokio::try_join!(send_f32(next, send), recv_f32(prev, recv))?;
        }
        Ok(())
    }

    /// Sum (or average) `data` across the ring; every rank ends with the
    /// same result.
    pub async fn all_reduce(&self, data: &mut [f32], op: ReduceOp) -> Result<()> {
        let (mut link, guard) = self
            .begin(OpKind::AllReduce, data.len(), op_code(op))
            .await?;
        let outcome = async {
            self.reduce_scatter_inner(&mut link, data, op).await?;
            self.all_gather_inner(&mut link, data).await
        }
        .await;
        match outcome {
            Ok(()) => {
                guard.succeed();
                Ok(())
            }
            Err(err) => {
                guard.fail(&err);
                Err(err)
            }
        }
    }

    /// Collect every rank's `local` bytes, which may differ in length:
    /// element `r` of the result is rank `r`'s contribution.
    pub async fn all_gather_bytes(&self, local: &[u8]) -> Result<Vec<Vec<u8>>> {
        let (mut link, guard) = self.begin(OpKind::AllGatherBytes, local.len(), 0).await?;
        match self.all_gather_bytes_inner(&mut link, local).await {
            Ok(blocks) => {
                guard.succeed();
                Ok(blocks)
            }
            Err(err) => {
                guard.fail(&err);
                Err(err)
            }
        }
    }

    async fn all_gather_bytes_inner(
        &self,
        link: &mut RingLink,
        local: &[u8],
    ) -> Result<Vec<Vec<u8>>> {
        let (n, rank) = (self.world_size, self.rank);

        // Round 1: everyone learns every length.
        let mut lengths = vec![0u64; n];
        lengths[rank] = local.len() as u64;
        for step in 0..n - 1 {
            let send = (rank + n - step) % n;
            let recv = (rank + 2 * n - step - 1) % n;
            let outgoing = lengths[send].to_le_bytes();
            let mut incoming = [0u8; 8];
            let RingLink { next, prev, .. } = &mut *link;
            tokio::try_join!(next.send(&outgoing), prev.recv(&mut incoming))?;
            lengths[recv] = u64::from_le_bytes(incoming);
        }

        // Round 2: validate announced sizes against per-rank and total caps,
        // and use fallible reservations before allocating peer blocks.
        let mut total_bytes: u64 = 0;
        let mut blocks: Vec<Vec<u8>> = Vec::with_capacity(n);
        for (r, &len) in lengths.iter().enumerate() {
            if len > MAX_ALL_GATHER_BYTES_PER_RANK {
                return Err(DistributedError::Protocol(format!(
                    "rank {r} announced {len} bytes exceeding per-rank limit \
                     {MAX_ALL_GATHER_BYTES_PER_RANK}"
                ))
                .into());
            }
            total_bytes = total_bytes.checked_add(len).ok_or_else(|| {
                DistributedError::Protocol(format!(
                    "all_gather_bytes total size overflow at rank {r}"
                ))
            })?;
            if total_bytes > MAX_ALL_GATHER_TOTAL_BYTES {
                return Err(DistributedError::Protocol(format!(
                    "all_gather_bytes aggregate size {total_bytes} exceeds limit \
                     {MAX_ALL_GATHER_TOTAL_BYTES}"
                ))
                .into());
            }
            if r == rank {
                blocks.push(local.to_vec());
            } else {
                let len_usize = usize::try_from(len).map_err(|_| {
                    DistributedError::Protocol(format!("rank {r} announced {len} bytes"))
                })?;
                let mut buf = Vec::new();
                buf.try_reserve_exact(len_usize).map_err(|_| {
                    DistributedError::Protocol(format!(
                        "out of memory allocating {len_usize} bytes for rank {r}"
                    ))
                })?;
                buf.resize(len_usize, 0u8);
                blocks.push(buf);
            }
        }
        for step in 0..n - 1 {
            let send = (rank + n - step) % n;
            let recv = (rank + 2 * n - step - 1) % n;
            let outgoing = std::mem::take(&mut blocks[send]);
            let RingLink { next, prev, .. } = &mut *link;
            let result = tokio::try_join!(next.send(&outgoing), prev.recv(&mut blocks[recv]));
            blocks[send] = outgoing;
            result?;
        }
        Ok(blocks)
    }

    /// Copy `data` from rank `root` to every rank. All ranks pass a buffer
    /// of the same length.
    pub async fn broadcast(&self, data: &mut [u8], root: usize) -> Result<()> {
        if root >= self.world_size {
            return Err(DistributedError::Config(format!(
                "broadcast root {root} outside a world of {}",
                self.world_size
            ))
            .into());
        }
        let (mut link, guard) = self
            .begin(OpKind::Broadcast, data.len(), root as u32)
            .await?;
        match self.broadcast_inner(&mut link, data, root).await {
            Ok(()) => {
                guard.succeed();
                Ok(())
            }
            Err(err) => {
                guard.fail(&err);
                Err(err)
            }
        }
    }

    async fn broadcast_inner(
        &self,
        link: &mut RingLink,
        data: &mut [u8],
        root: usize,
    ) -> Result<()> {
        let n = self.world_size;
        if n > 1 {
            let is_root = self.rank == root;
            // The rank just before the root is the end of the chain.
            let is_last = (self.rank + 1) % n == root;
            let RingLink { next, prev, .. } = &mut *link;
            for segment in data.chunks_mut(SEGMENT_ELEMS * 4) {
                if !is_root {
                    prev.recv(segment).await?;
                }
                if !is_last {
                    next.send(segment).await?;
                }
            }
        }
        Ok(())
    }

    /// Return once every rank has called it.
    pub async fn barrier(&self) -> Result<()> {
        // The header exchange in `begin` is round zero: receiving it proves
        // the predecessor has entered. A rank sends round `k` only after it
        // has received round `k - 1`, so round `k` arriving proves the `k + 1`
        // ranks behind it have entered; `n - 2` further rounds cover the
        // other `n - 1` ranks.
        let (mut link, guard) = self.begin(OpKind::Barrier, 0, 0).await?;
        match self.barrier_inner(&mut link).await {
            Ok(()) => {
                guard.succeed();
                Ok(())
            }
            Err(err) => {
                guard.fail(&err);
                Err(err)
            }
        }
    }

    async fn barrier_inner(&self, link: &mut RingLink) -> Result<()> {
        let n = self.world_size;
        for round in 0..n.saturating_sub(2) {
            let outgoing = (round as u64).to_le_bytes();
            let mut incoming = [0u8; 8];
            let RingLink { next, prev, .. } = &mut *link;
            tokio::try_join!(next.send(&outgoing), prev.recv(&mut incoming))?;
            if u64::from_le_bytes(incoming) != round as u64 {
                return Err(DistributedError::Protocol(format!(
                    "barrier round mismatch: expected {round}, got {}",
                    u64::from_le_bytes(incoming)
                ))
                .into());
            }
        }
        Ok(())
    }
}

fn op_code(op: ReduceOp) -> u32 {
    match op {
        ReduceOp::Sum => 0,
        ReduceOp::Mean => 1,
    }
}

fn check_header(
    mine: &OpHeader,
    theirs: &OpHeader,
    world_size: usize,
) -> Result<(), DistributedError> {
    let mismatch = |what: String| {
        Err(DistributedError::Protocol(format!(
            "ranks disagree about the collective in progress: {what}"
        )))
    };
    if theirs.epoch < mine.epoch {
        return Err(DistributedError::Protocol(format!(
            "stale epoch frame rejected in {}: incoming epoch {} < active epoch {}",
            mine.kind.name(),
            theirs.epoch,
            mine.epoch
        )));
    }
    if theirs.epoch != mine.epoch {
        return mismatch(format!(
            "this rank is in {} epoch {} but its predecessor is in epoch {}",
            mine.kind.name(),
            mine.epoch,
            theirs.epoch
        ));
    }
    if theirs.kind != mine.kind || theirs.seq != mine.seq {
        return mismatch(format!(
            "this rank is in {} #{} but its predecessor is in {} #{}",
            mine.kind.name(),
            mine.seq,
            theirs.kind.name(),
            theirs.seq
        ));
    }
    if theirs.arg != mine.arg {
        return mismatch(format!(
            "{} argument differs ({} here, {} on the predecessor)",
            mine.kind.name(),
            mine.arg,
            theirs.arg
        ));
    }
    let size_must_match = !matches!(mine.kind, OpKind::AllGatherBytes);
    if size_must_match && theirs.len != mine.len {
        return mismatch(format!(
            "{} of {} elements here but {} on the predecessor ({world_size} ranks)",
            mine.kind.name(),
            mine.len,
            theirs.len
        ));
    }
    Ok(())
}

async fn send_f32(next: &mut TransportSender, data: &[f32]) -> Result<()> {
    for segment in data.chunks(SEGMENT_ELEMS) {
        next.send(segment.as_bytes()).await?;
    }
    Ok(())
}

async fn recv_f32(prev: &mut TransportReceiver, into: &mut [f32]) -> Result<()> {
    for segment in into.chunks_mut(SEGMENT_ELEMS) {
        prev.recv(segment.as_mut_bytes()).await?;
    }
    Ok(())
}

/// Receive a chunk a segment at a time and add each segment into `into` as it
/// lands, so the addition overlaps the next segment's transfer.
async fn recv_add_f32(
    prev: &mut TransportReceiver,
    into: &mut [f32],
    scratch: &mut [f32],
) -> Result<()> {
    for segment in into.chunks_mut(SEGMENT_ELEMS) {
        let incoming = &mut scratch[..segment.len()];
        prev.recv(incoming.as_mut_bytes()).await?;
        for (x, y) in segment.iter_mut().zip(incoming.iter()) {
            *x += *y;
        }
    }
    Ok(())
}

/// View a byte buffer as `f32`s when it is aligned and sized for it.
pub(crate) fn bytes_as_f32_mut(buffer: &mut [u8]) -> Option<&mut [f32]> {
    <[f32]>::mut_from_bytes(buffer).ok()
}

#[cfg(test)]
#[path = "collective_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "traffic_tests.rs"]
mod traffic_tests;

#[cfg(test)]
mod recovery_tests {
    use super::*;
    use crate::link_recovery::StandardPeerRevalidator;
    use crate::testing::{fresh_security, tcp_link_pair, tcp_ring};

    #[test]
    fn op_header_rejects_stale_epoch_frames() {
        let mine = OpHeader {
            kind: OpKind::AllReduce,
            epoch: 2,
            seq: 0,
            len: 16,
            arg: 0,
        };
        let stale = OpHeader {
            kind: OpKind::AllReduce,
            epoch: 1,
            seq: 5,
            len: 16,
            arg: 0,
        };
        let err = check_header(&mine, &stale, 2).unwrap_err();
        assert!(err.to_string().contains("stale epoch"), "{err}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn transient_link_drop_recovers_on_next_epoch_without_poisoning() {
        let security = fresh_security();
        let (l01, l10) = tcp_link_pair(security.clone()).await;
        let (l10_back, l01_back) = tcp_link_pair(security.clone()).await;
        // Rank 0 sends on l01.sender, receives on l01_back.receiver.
        // Rank 1 sends on l10_back.sender, receives on l10.receiver.
        let r0 = RingCollective::new(0, 2, l01.sender, l01_back.receiver);
        let r1 = RingCollective::new(1, 2, l10_back.sender, l10.receiver);

        // Drop rank 1's handles to simulate a transient link drop on rank 0.
        drop(r1);
        let mut data = vec![1.0f32; 8];
        let err = r0
            .all_reduce(&mut data, ReduceOp::Sum)
            .await
            .expect_err("dropped peer fails");
        assert!(
            !r0.is_poisoned(),
            "transient drop must not permanently poison ({err})"
        );
        assert!(
            r0.is_degraded(),
            "transient drop must enter recoverable degraded state"
        );

        // Re-form fresh links for both ranks on epoch 1 and recover rank 0.
        let (f01, f10) = tcp_link_pair(security.clone()).await;
        let (f10_back, f01_back) = tcp_link_pair(security).await;
        let digest = [0x42; 32];
        let validator0 = StandardPeerRevalidator::new(1, digest).with_min_mtu(1500);
        let peer_check0 = PeerIdentityCheck {
            rank: 1,
            membership_digest: digest,
            peer_id: None,
            mtu: Some(4096),
        };
        let epoch0 = r0
            .recover_links(f01.sender, f01_back.receiver, &peer_check0, &validator0)
            .await
            .expect("rank 0 recovers");
        assert_eq!(epoch0, LinkEpoch::new(1, 0));
        assert!(!r0.is_degraded());

        // Rank 1 starts freshly and advances to epoch 1 via recover_links as well.
        let (dummy_tx, dummy_rx) = crate::transport::in_memory_channel(1);
        let r1_fresh = RingCollective::new(1, 2, dummy_tx, dummy_rx);
        let validator1 = StandardPeerRevalidator::new(0, digest).with_min_mtu(1500);
        let peer_check1 = PeerIdentityCheck {
            rank: 0,
            membership_digest: digest,
            peer_id: None,
            mtu: Some(4096),
        };
        let epoch1 = r1_fresh
            .recover_links(f10_back.sender, f10.receiver, &peer_check1, &validator1)
            .await
            .expect("rank 1 recovers");
        assert_eq!(epoch1, LinkEpoch::new(1, 0));

        // Now run a full all_reduce over the recovered epoch-1 ring!
        let mut a = vec![2.0f32, 4.0, 6.0, 8.0];
        let mut b = vec![10.0f32, 20.0, 30.0, 40.0];
        let (ra, rb) = tokio::join!(
            r0.all_reduce(&mut a, ReduceOp::Mean),
            r1_fresh.all_reduce(&mut b, ReduceOp::Mean)
        );
        ra.expect("recovered rank 0 all_reduce");
        rb.expect("recovered rank 1 all_reduce");
        assert_eq!(a, vec![6.0, 12.0, 18.0, 24.0]);
        assert_eq!(a, b);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn unrecoverable_protocol_mismatch_poisons_and_refuses_recovery() {
        let mut rings = tcp_ring(2, fresh_security()).await;
        let r0 = rings.remove(0);
        let r1 = rings.remove(0);
        let mut buf0 = [1.0f32; 4];
        let mut buf1 = [1.0f32; 5];
        let (e0, e1) = tokio::join!(
            r0.all_reduce(&mut buf0, ReduceOp::Sum),
            r1.all_reduce(&mut buf1, ReduceOp::Sum)
        );
        assert!(e0.is_err());
        assert!(e1.is_err());
        assert!(r0.is_poisoned());

        let (tx, rx) = crate::transport::in_memory_channel(1);
        let digest = [0u8; 32];
        let validator = StandardPeerRevalidator::new(1, digest);
        let check = PeerIdentityCheck {
            rank: 1,
            membership_digest: digest,
            peer_id: None,
            mtu: None,
        };
        let err = r0
            .recover_links(tx, rx, &check, &validator)
            .await
            .unwrap_err();
        assert!(matches!(err, DistributedError::ChannelPoisoned), "{err}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn all_gather_bytes_rejects_oversized_peer_announcement() {
        use crate::transport::in_memory_channel;
        let (tx01, rx01) = in_memory_channel(4);
        let (mut tx10, rx10) = in_memory_channel(4);
        let r0 = RingCollective::new(0, 2, tx01, rx10);

        let header = OpHeader {
            kind: OpKind::AllGatherBytes,
            epoch: 0,
            seq: 0,
            len: 4,
            arg: 0,
        };
        let attacker = tokio::spawn(async move {
            tx10.send(&header.encode()).await.unwrap();
            let oversized = (MAX_ALL_GATHER_BYTES_PER_RANK + 1).to_le_bytes();
            let _ = tx10.send(&oversized).await;
            let _ = rx01;
        });

        let err = r0.all_gather_bytes(b"test").await.unwrap_err();
        assert!(
            err.to_string().contains("exceeding per-rank limit"),
            "unexpected error: {err}"
        );
        attacker.await.unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn heartbeat_monitor_fires_on_needs_health_poll_and_cancels() {
        use std::sync::atomic::AtomicUsize;
        let (tx01, _rx01) = crate::transport::in_memory_channel(2);
        let (_tx10, rx10) = crate::transport::in_memory_channel(2);
        let mut policy = RecoveryPolicy::default().without_jitter();
        policy.health_poll_interval = Duration::from_millis(40);
        let ring = Arc::new(RingCollective::with_recovery_policy(
            0, 2, tx01, rx10, policy,
        ));
        let polls = Arc::new(AtomicUsize::new(0));
        let polls_cb = Arc::clone(&polls);
        let handle = ring.spawn_heartbeat_monitor(Duration::from_millis(20), move |status| {
            if status.needs_health_poll {
                polls_cb.fetch_add(1, Ordering::SeqCst);
            }
        });

        tokio::time::sleep(Duration::from_millis(120)).await;
        assert!(
            polls.load(Ordering::SeqCst) >= 1,
            "expected heartbeat monitor to observe needs_health_poll"
        );
        handle.shutdown().await;
    }
}
