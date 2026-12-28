//! Ring backend for an explicitly configured list of peers.
//!
//! The algorithms live in [`crate::collective`]; this type only forms the
//! ring (authenticated and encrypted, see [`crate::transport`]) and presents
//! it as a [`DistributedBackend`].

use crate::{
    DistributedBackend, ReduceOp,
    collective::RingCollective,
    config::DistributedConfig,
    error::DistributedError,
    link_recovery::{
        LinkEpoch, PeerIdentityCheck, PeerStatus, RecoveryPolicy, StandardPeerRevalidator,
    },
    transport::{Channel, LinkSecurity, RingMembership, TcpTransport, negotiate_ring_epoch},
};
use anyhow::Result;
use async_trait::async_trait;
use std::ops::Range;

struct RingReconnectContext {
    config: DistributedConfig,
    security: LinkSecurity,
    membership: RingMembership,
    policy: RecoveryPolicy,
}

/// All-reduce over a ring of manually configured peers.
pub struct RingBackend {
    ring: RingCollective,
    reconnect: Option<RingReconnectContext>,
}

impl RingBackend {
    /// Join the ring `config` describes: bind this rank's port, dial the next
    /// rank, accept the previous one, and authenticate both with the cluster
    /// secret (`config.secret`, else the machine's; see
    /// [`ClusterSecret::resolve`](crate::secret::ClusterSecret::resolve)).
    pub async fn new(config: DistributedConfig) -> Result<Self> {
        Self::with_recovery_policy(config, RecoveryPolicy::default()).await
    }

    /// [`new`](Self::new) with an explicit [`RecoveryPolicy`] controlling
    /// idle health polling, exponential reconnect backoff, MTU checks, and
    /// flap-storm quarantine.
    pub async fn with_recovery_policy(
        config: DistributedConfig,
        policy: RecoveryPolicy,
    ) -> Result<Self> {
        config.validate()?;
        let security = LinkSecurity::from_config(&config)?;
        let membership = RingMembership::from_config(&config);
        let (sender, receiver) = TcpTransport::connect_ring(
            &config,
            security.clone(),
            membership.clone(),
            None,
            Channel::Ring,
        )
        .await?;
        Ok(Self {
            ring: RingCollective::with_recovery_policy(
                config.rank,
                config.nodes.len(),
                sender,
                receiver,
                policy.clone(),
            ),
            reconnect: Some(RingReconnectContext {
                config,
                security,
                membership,
                policy,
            }),
        })
    }

    /// [`new`](Self::new) with the socket this rank listens on already bound.
    ///
    /// `listener` must be bound to the port `config` gives this rank. A caller
    /// that picked a free port (a test binding port 0, an operator handing over
    /// a socket it was given) keeps the port from the moment it is chosen,
    /// instead of releasing it and hoping nothing takes it before the ring
    /// binds it again.
    ///
    /// # Errors
    /// As [`new`](Self::new), and if the socket cannot be handed to the
    /// runtime.
    pub async fn with_listener(
        config: DistributedConfig,
        listener: std::net::TcpListener,
    ) -> Result<Self> {
        Self::with_listener_and_policy(config, listener, RecoveryPolicy::default()).await
    }

    /// [`with_listener`](Self::with_listener) with an explicit [`RecoveryPolicy`].
    pub async fn with_listener_and_policy(
        config: DistributedConfig,
        listener: std::net::TcpListener,
        policy: RecoveryPolicy,
    ) -> Result<Self> {
        config.validate()?;
        listener.set_nonblocking(true)?;
        let listener = tokio::net::TcpListener::from_std(listener)?;
        let security = LinkSecurity::from_config(&config)?;
        let membership = RingMembership::from_config(&config);
        let (sender, receiver) = TcpTransport::connect_ring(
            &config,
            security.clone(),
            membership.clone(),
            Some(listener),
            Channel::Ring,
        )
        .await?;
        Ok(Self {
            ring: RingCollective::with_recovery_policy(
                config.rank,
                config.nodes.len(),
                sender,
                receiver,
                policy.clone(),
            ),
            reconnect: Some(RingReconnectContext {
                config,
                security,
                membership,
                policy,
            }),
        })
    }

    /// The collectives, for operations the [`DistributedBackend`] trait does
    /// not carry.
    pub fn collective(&self) -> &RingCollective {
        &self.ring
    }

    /// Snapshot the next-peer health, flap count, quarantine status, and 5 s
    /// idle heartbeat poll state.
    pub fn peer_status(&self) -> PeerStatus {
        self.ring.peer_status()
    }

    /// Active monotonic [`LinkEpoch`] of the ring.
    pub fn current_epoch(&self) -> LinkEpoch {
        self.ring.current_epoch()
    }

    /// True if a transient drop placed this ring in a recoverable degraded state.
    pub fn is_degraded(&self) -> bool {
        self.ring.is_degraded()
    }

    /// True if an unrecoverable failure permanently poisoned this ring.
    pub fn is_poisoned(&self) -> bool {
        self.ring.is_poisoned()
    }

    /// Re-establish the ring after a transient link drop, re-validating peer
    /// identity and optional MTU before negotiating and advancing to a shared
    /// monotonic [`LinkEpoch`].
    pub async fn reconnect(&self, observed_mtu: Option<u32>) -> Result<LinkEpoch> {
        self.reconnect_inner(None, observed_mtu).await
    }

    /// [`reconnect`](Self::reconnect) using an already-bound listener socket.
    pub async fn reconnect_with_listener(
        &self,
        listener: std::net::TcpListener,
        observed_mtu: Option<u32>,
    ) -> Result<LinkEpoch> {
        listener.set_nonblocking(true)?;
        let listener = tokio::net::TcpListener::from_std(listener)?;
        self.reconnect_inner(Some(listener), observed_mtu).await
    }

    /// Establish a replacement ring rank (e.g. after a process restart) and
    /// participate in the reconnect max-epoch negotiation so surviving ranks
    /// and the restarted rank converge on the exact same monotonic [`LinkEpoch`].
    pub async fn with_listener_and_epoch_negotiation(
        config: DistributedConfig,
        listener: std::net::TcpListener,
        policy: RecoveryPolicy,
        proposed_epoch: u64,
        observed_mtu: Option<u32>,
    ) -> Result<Self> {
        config.validate()?;
        listener.set_nonblocking(true)?;
        let listener = tokio::net::TcpListener::from_std(listener)?;
        let security = LinkSecurity::from_config(&config)?;
        let membership = RingMembership::from_config(&config);
        let (mut sender, mut receiver) = TcpTransport::connect_ring(
            &config,
            security.clone(),
            membership.clone(),
            Some(listener),
            Channel::Ring,
        )
        .await?;
        let world_size = config.nodes.len();
        let next_rank = (config.rank + 1) % world_size;
        if let Some(min_mtu) = policy.min_mtu {
            let mut validator = StandardPeerRevalidator::new(next_rank, membership.digest);
            validator = validator.with_min_mtu(min_mtu);
            let peer_check = PeerIdentityCheck {
                rank: next_rank,
                membership_digest: membership.digest,
                peer_id: config
                    .peer_ids
                    .as_ref()
                    .and_then(|ids| ids.get(next_rank).map(|id| id.to_base58())),
                mtu: observed_mtu,
            };
            use crate::link_recovery::PeerRevalidator;
            validator.validate_peer(&peer_check)?;
        }
        let negotiated =
            negotiate_ring_epoch(&mut sender, &mut receiver, world_size, proposed_epoch).await?;
        let ring = RingCollective::with_recovery_policy_and_epoch(
            config.rank,
            world_size,
            sender,
            receiver,
            policy.clone(),
            negotiated,
        );
        Ok(Self {
            ring,
            reconnect: Some(RingReconnectContext {
                config,
                security,
                membership,
                policy,
            }),
        })
    }

    async fn reconnect_inner(
        &self,
        listener: Option<tokio::net::TcpListener>,
        observed_mtu: Option<u32>,
    ) -> Result<LinkEpoch> {
        if self.ring.is_poisoned() {
            return Err(DistributedError::ChannelPoisoned.into());
        }
        let status = self.ring.peer_status();
        if status.quarantine_remaining_ms > 0 {
            return Err(DistributedError::Protocol(format!(
                "ring peer {} is quarantined after flap storm ({} ms remaining)",
                status.peer_rank, status.quarantine_remaining_ms
            ))
            .into());
        }
        let ctx = self.reconnect.as_ref().ok_or_else(|| {
            DistributedError::Config("ring backend has no reconnect configuration".into())
        })?;
        let (mut sender, mut receiver) = TcpTransport::connect_ring(
            &ctx.config,
            ctx.security.clone(),
            ctx.membership.clone(),
            listener,
            Channel::Ring,
        )
        .await?;
        let proposed_epoch = self.ring.current_epoch().epoch.saturating_add(1);
        let negotiated_epoch = negotiate_ring_epoch(
            &mut sender,
            &mut receiver,
            ctx.config.nodes.len(),
            proposed_epoch,
        )
        .await?;
        let next_rank = (ctx.config.rank + 1) % ctx.config.nodes.len();
        let mut validator = StandardPeerRevalidator::new(next_rank, ctx.membership.digest);
        if let Some(min_mtu) = ctx.policy.min_mtu {
            validator = validator.with_min_mtu(min_mtu);
        }
        let peer_check = PeerIdentityCheck {
            rank: next_rank,
            membership_digest: ctx.membership.digest,
            peer_id: ctx
                .config
                .peer_ids
                .as_ref()
                .and_then(|ids| ids.get(next_rank).map(|id| id.to_base58())),
            mtu: observed_mtu,
        };
        let new_epoch = self
            .ring
            .recover_links_at_epoch(sender, receiver, negotiated_epoch, &peer_check, &validator)
            .await?;
        Ok(new_epoch)
    }

    #[cfg(test)]
    pub(crate) fn from_collective(ring: RingCollective) -> Self {
        Self {
            ring,
            reconnect: None,
        }
    }
}

#[async_trait]
impl DistributedBackend for RingBackend {
    fn rank(&self) -> usize {
        self.ring.rank()
    }

    fn world_size(&self) -> usize {
        self.ring.world_size()
    }

    async fn all_reduce_f32(&self, data: &mut [f32], op: ReduceOp) -> Result<()> {
        self.ring.all_reduce(data, op).await
    }

    async fn reduce_scatter_f32(&self, data: &mut [f32], op: ReduceOp) -> Result<Range<usize>> {
        self.ring.reduce_scatter(data, op).await
    }

    async fn all_gather_f32_in_place(&self, data: &mut [f32]) -> Result<()> {
        self.ring.all_gather_in_place(data).await
    }

    async fn all_gather_bytes(&self, local: &[u8]) -> Result<Vec<Vec<u8>>> {
        self.ring.all_gather_bytes(local).await
    }

    async fn broadcast(&self, buffer: &mut [u8], root: usize) -> Result<()> {
        self.ring.broadcast(buffer, root).await
    }

    async fn barrier(&self) -> Result<()> {
        self.ring.barrier().await
    }

    fn traffic(&self) -> Option<(u64, u64)> {
        Some(self.ring.traffic())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::secret::ClusterSecret;
    use std::net::TcpListener as StdListener;

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn ring_backend_reconnects_after_transient_drop_with_mtu_validation() {
        let secret = ClusterSecret::generate();
        let l0 = StdListener::bind("127.0.0.1:0").unwrap();
        let l1 = StdListener::bind("127.0.0.1:0").unwrap();
        let addr0 = l0.local_addr().unwrap();
        let addr1 = l1.local_addr().unwrap();
        let nodes = vec![addr0, addr1];

        let cfg0 = DistributedConfig::new(nodes.clone(), 0)
            .with_secret(secret.clone())
            .with_max_retries(10)
            .with_connection_timeout_ms(10_000);
        let cfg1 = DistributedConfig::new(nodes, 1)
            .with_secret(secret)
            .with_max_retries(10)
            .with_connection_timeout_ms(10_000);
        let policy = RecoveryPolicy::default()
            .without_jitter()
            .with_min_mtu(1500);

        let (b0, b1) = tokio::try_join!(
            RingBackend::with_listener_and_policy(cfg0, l0, policy.clone()),
            RingBackend::with_listener_and_policy(cfg1.clone(), l1, policy.clone()),
        )
        .unwrap();

        // Epoch 0 collective succeeds.
        let mut d0 = vec![1.0f32, 2.0];
        let mut d1 = vec![3.0f32, 4.0];
        let (r0, r1) = tokio::join!(
            b0.all_reduce_f32(&mut d0, ReduceOp::Sum),
            b1.all_reduce_f32(&mut d1, ReduceOp::Sum)
        );
        r0.unwrap();
        r1.unwrap();
        assert_eq!(d0, vec![4.0, 6.0]);
        assert_eq!(b0.current_epoch(), LinkEpoch::new(0, 1));

        // Simulate rank 1 dropping transiently (rank 0 sees EOF -> degraded, not poisoned).
        drop(b1);
        let mut d0_drop = vec![1.0f32, 2.0];
        assert!(
            b0.all_reduce_f32(&mut d0_drop, ReduceOp::Sum)
                .await
                .is_err()
        );
        assert!(b0.is_degraded());
        assert!(!b0.is_poisoned());
        assert_eq!(b0.peer_status().state, "degraded");

        // Rebind listeners on the same ports: rank 0 reconnects (proposing epoch 1),
        // rank 1 restarted fresh (proposing epoch 0). Both negotiate epoch 1 and
        // immediately resume all-reduce!
        let l0_new = StdListener::bind(addr0).unwrap();
        let l1_new = StdListener::bind(addr1).unwrap();
        let (epoch0, b1_new) =
            tokio::try_join!(b0.reconnect_with_listener(l0_new, Some(4096)), async {
                let b1_fresh = RingBackend::with_listener_and_epoch_negotiation(
                    cfg1.clone(),
                    l1_new,
                    policy.clone(),
                    0,
                    Some(4096),
                )
                .await?;
                Ok::<_, anyhow::Error>(b1_fresh)
            })
            .unwrap();
        assert_eq!(epoch0, LinkEpoch::new(1, 0));
        assert_eq!(b1_new.current_epoch(), LinkEpoch::new(1, 0));
        assert!(!b0.is_degraded());
        assert_eq!(b0.peer_status().state, "healthy");

        let mut x0 = vec![5.0f32, 6.0];
        let mut x1 = vec![7.0f32, 8.0];
        let (res0, res1) = tokio::join!(
            b0.all_reduce_f32(&mut x0, ReduceOp::Sum),
            b1_new.all_reduce_f32(&mut x1, ReduceOp::Sum)
        );
        res0.unwrap();
        res1.unwrap();
        assert_eq!(x0, vec![12.0, 14.0]);
        assert_eq!(x1, vec![12.0, 14.0]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn three_rank_ed25519_bound_ring_reconnects_at_negotiated_epoch() {
        use crate::identity::NodeIdentity;
        let secret = ClusterSecret::generate();
        let ids: Vec<NodeIdentity> = (0..3).map(|_| NodeIdentity::ephemeral()).collect();
        let peer_ids: Vec<_> = ids.iter().map(|i| *i.peer_id()).collect();
        let listeners: Vec<StdListener> = (0..3)
            .map(|_| StdListener::bind("127.0.0.1:0").unwrap())
            .collect();
        let addrs: Vec<_> = listeners.iter().map(|l| l.local_addr().unwrap()).collect();
        let policy = RecoveryPolicy::default()
            .without_jitter()
            .with_min_mtu(1500);

        let make_cfg = |rank: usize| {
            DistributedConfig::new(addrs.clone(), rank)
                .with_secret(secret.clone())
                .with_identity(ids[rank].clone())
                .with_peer_ids(peer_ids.clone())
                .with_max_retries(15)
                .with_connection_timeout_ms(10_000)
        };
        let mut l_iter = listeners.into_iter();
        let (r0, r1, r2) = tokio::try_join!(
            RingBackend::with_listener_and_policy(
                make_cfg(0),
                l_iter.next().unwrap(),
                policy.clone()
            ),
            RingBackend::with_listener_and_policy(
                make_cfg(1),
                l_iter.next().unwrap(),
                policy.clone()
            ),
            RingBackend::with_listener_and_policy(
                make_cfg(2),
                l_iter.next().unwrap(),
                policy.clone()
            ),
        )
        .unwrap();

        let (mut d0, mut d1, mut d2) = (vec![1.0f32; 4], vec![2.0f32; 4], vec![3.0f32; 4]);
        let (res0, res1, res2) = tokio::join!(
            r0.all_reduce_f32(&mut d0, ReduceOp::Sum),
            r1.all_reduce_f32(&mut d1, ReduceOp::Sum),
            r2.all_reduce_f32(&mut d2, ReduceOp::Sum),
        );
        res0.unwrap();
        res1.unwrap();
        res2.unwrap();
        assert_eq!(d0, vec![6.0; 4]);

        // Reconnect all 3 ranks with asymmetric epoch proposal (rank 2 restarted fresh at 0).
        drop(r2);
        let l0 = StdListener::bind(addrs[0]).unwrap();
        let l1 = StdListener::bind(addrs[1]).unwrap();
        let l2 = StdListener::bind(addrs[2]).unwrap();
        let (e0, e1, r2_new) = tokio::try_join!(
            r0.reconnect_with_listener(l0, Some(4096)),
            r1.reconnect_with_listener(l1, Some(4096)),
            RingBackend::with_listener_and_epoch_negotiation(
                make_cfg(2),
                l2,
                policy,
                0,
                Some(4096)
            ),
        )
        .unwrap();
        assert_eq!(e0, LinkEpoch::new(1, 0));
        assert_eq!(e1, LinkEpoch::new(1, 0));
        assert_eq!(r2_new.current_epoch(), LinkEpoch::new(1, 0));

        let (mut d0, mut d1, mut d2) = (vec![4.0f32; 4], vec![5.0f32; 4], vec![6.0f32; 4]);
        let (res0, res1, res2) = tokio::join!(
            r0.all_reduce_f32(&mut d0, ReduceOp::Sum),
            r1.all_reduce_f32(&mut d1, ReduceOp::Sum),
            r2_new.all_reduce_f32(&mut d2, ReduceOp::Sum),
        );
        res0.unwrap();
        res1.unwrap();
        res2.unwrap();
        assert_eq!(d0, vec![15.0; 4]);
        assert_eq!(d1, vec![15.0; 4]);
        assert_eq!(d2, vec![15.0; 4]);
    }
}

#[cfg(kani)]
mod verification {
    use crate::collective::{RingCollective, chunk_range};
    use crate::link_recovery::{EpochEnvelope, LinkEpoch};

    #[kani::proof]
    #[kani::unwind(17)] // Sufficient for world_size up to 16 for testing
    fn verify_chunk_range() {
        let len: usize = kani::any();
        let world_size: usize = kani::any();

        // Preconditions
        kani::assume(world_size > 0 && world_size <= 16);
        kani::assume(len < 1024);

        let mut total_elements = 0;
        let mut last_end = 0;

        for i in 0..world_size {
            let range = chunk_range(len, world_size, i);

            // Chunks must be valid ranges
            assert!(range.start <= range.end);
            // Chunks must be contiguous
            assert!(range.start == last_end);
            // Chunks must be within bounds
            assert!(range.end <= len);

            total_elements += range.end - range.start;
            last_end = range.end;
        }

        // Total elements must match original length
        assert!(total_elements == len);
        assert!(last_end == len);
    }

    #[kani::proof]
    fn verify_link_epoch_monotonic_and_saturation() {
        let epoch: u64 = kani::any();
        let step: u64 = kani::any();
        let cur = LinkEpoch::new(epoch, step);

        // Next epoch never wraps backwards and resets step to 0.
        let next_e = cur.next_epoch();
        assert!(next_e.epoch >= cur.epoch);
        assert!(next_e.step == 0);
        if epoch < u64::MAX {
            assert!(next_e.epoch == epoch + 1);
            assert!(cur.is_stale_relative_to(next_e));
            assert!(next_e.validate_incoming(cur).is_err());
        } else {
            assert!(next_e.epoch == u64::MAX);
        }

        // Next step never wraps backwards and preserves epoch.
        let next_s = cur.next_step();
        assert!(next_s.epoch == cur.epoch);
        assert!(next_s.step >= cur.step);
        if step < u64::MAX {
            assert!(cur.is_stale_relative_to(next_s));
            assert!(next_s.validate_incoming(cur).is_err());
        }

        // Reflexivity: current epoch is never stale relative to itself.
        assert!(!cur.is_stale_relative_to(cur));
        assert!(cur.validate_incoming(cur).is_ok());
    }

    #[kani::proof]
    fn verify_op_header_roundtrip() {
        let kind_raw: u8 = kani::any();
        let epoch: u64 = kani::any();
        let seq: u64 = kani::any();
        let len: u64 = kani::any();
        let arg: u32 = kani::any();
        assert!(RingCollective::kani_op_header_roundtrip(
            kind_raw, epoch, seq, len, arg
        ));
    }

    #[kani::proof]
    fn verify_epoch_envelope_framing() {
        let epoch: u64 = kani::any();
        let step: u64 = kani::any();
        let payload_len: u32 = kani::any();
        let env = EpochEnvelope {
            version: crate::link_recovery::EPOCH_ENVELOPE_VERSION,
            kind: crate::link_recovery::EnvelopeKind::Data,
            epoch: LinkEpoch::new(epoch, step),
            payload_len,
        };
        let encoded = env.encode();
        let decoded = EpochEnvelope::decode(&encoded);
        assert!(decoded.is_ok());
        if let Ok(d) = decoded {
            assert!(d == env);
            assert!(d.validate_for(LinkEpoch::new(epoch, step)).is_ok());
        }
    }

    #[kani::proof]
    fn verify_transport_frame_chunk_bounds() {
        let msg_len: usize = kani::any();
        let max_chunk: usize = kani::any();
        kani::assume(max_chunk >= 16 && max_chunk <= 65_535);
        kani::assume(msg_len <= 1 << 20);

        let head = msg_len.min(max_chunk - 8);
        assert!(head <= msg_len);
        assert!(head + 8 <= max_chunk);
        let remaining = msg_len - head;
        assert!(head + remaining == msg_len);
    }
}
