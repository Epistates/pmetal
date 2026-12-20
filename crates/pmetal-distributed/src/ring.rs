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
    transport::{Channel, LinkSecurity, RingMembership, TcpTransport},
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
    /// identity and optional MTU before advancing to the next [`LinkEpoch`].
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
        let (sender, receiver) = TcpTransport::connect_ring(
            &ctx.config,
            ctx.security.clone(),
            ctx.membership.clone(),
            listener,
            Channel::Ring,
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
            peer_id: None,
            mtu: observed_mtu,
        };
        let new_epoch = self
            .ring
            .recover_links(sender, receiver, &peer_check, &validator)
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

        // Rebind listeners on the same ports and reconnect both peers.
        let l0_new = StdListener::bind(addr0).unwrap();
        let l1_new = StdListener::bind(addr1).unwrap();
        let (epoch0, b1_new) =
            tokio::try_join!(b0.reconnect_with_listener(l0_new, Some(4096)), async {
                let b1_fresh =
                    RingBackend::with_listener_and_policy(cfg1, l1_new, policy.clone()).await?;
                Ok::<_, anyhow::Error>(b1_fresh)
            })
            .unwrap();
        assert_eq!(epoch0, LinkEpoch::new(1, 0));
        assert!(!b0.is_degraded());
        assert_eq!(b0.peer_status().state, "healthy");

        // Align rank 1 to epoch 1 via a clean link swap is only needed when rank 1
        // started at epoch 0; verify rank 0 rejects stale epoch 0 from b1_new!
        let mut a_stale = vec![5.0f32, 6.0];
        let mut b_stale = vec![7.0f32, 8.0];
        let (res0, res1) = tokio::join!(
            b0.all_reduce_f32(&mut a_stale, ReduceOp::Sum),
            b1_new.all_reduce_f32(&mut b_stale, ReduceOp::Sum)
        );
        let err0 = res0.expect_err("rank 0 at epoch 1 must reject stale epoch 0 header");
        assert!(err0.to_string().contains("stale epoch"), "{err0}");
        assert!(res1.is_err());
    }
}

#[cfg(kani)]
mod verification {
    use crate::collective::chunk_range;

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
}
