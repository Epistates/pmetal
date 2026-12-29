use crate::error::{DistributedError, DistributedResult};
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

use super::epoch::{EpochEnvelope, LinkEpoch};
use super::policy::{FlapQuarantine, PeerIdentityCheck, PeerRevalidator, RecoveryPolicy};

/// Live health state of a peer link.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PeerHealthState {
    /// Link is up and passing authenticated traffic.
    Healthy {
        epoch: LinkEpoch,
        last_seen: Instant,
        rtt_us: Option<u64>,
    },
    /// Transient link drop observed; waiting to reconnect with backoff.
    Degraded {
        epoch: LinkEpoch,
        attempt: u32,
        next_retry_at: Instant,
        last_error: String,
    },
    /// Flap-storm circuit breaker tripped; reconnects paused until `until`.
    Quarantined {
        epoch: LinkEpoch,
        until: Instant,
        flap_count: usize,
        reason: String,
    },
    /// Unrecoverable auth/protocol failure or exhausted retries.
    Poisoned { reason: String },
}

impl PeerHealthState {
    /// Short human/metric label for this state.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Healthy { .. } => "healthy",
            Self::Degraded { .. } => "degraded",
            Self::Quarantined { .. } => "quarantined",
            Self::Poisoned { .. } => "poisoned",
        }
    }

    /// True if the link is permanently poisoned.
    pub fn is_poisoned(&self) -> bool {
        matches!(self, Self::Poisoned { .. })
    }

    /// True if the link is currently healthy.
    pub fn is_healthy(&self) -> bool {
        matches!(self, Self::Healthy { .. })
    }
}

/// Serializable status snapshot returned by [`PeerHealthTracker::peer_status`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerStatus {
    /// Peer rank in the cluster.
    pub peer_rank: usize,
    /// Current state label (`"healthy"`, `"degraded"`, `"quarantined"`, `"poisoned"`).
    pub state: String,
    /// Active monotonic link epoch.
    pub epoch: LinkEpoch,
    /// Last measured heartbeat RTT in microseconds, if any.
    pub last_rtt_us: Option<u64>,
    /// Number of flaps within the active sliding window.
    pub recent_flaps: usize,
    /// Remaining quarantine cooldown in milliseconds (0 if not quarantined).
    pub quarantine_remaining_ms: u64,
    /// Whether the 5 s idle health poll interval has elapsed and a heartbeat
    /// probe should be sent.
    pub needs_health_poll: bool,
    /// True if permanently poisoned.
    pub poisoned: bool,
}

/// Decision emitted when a transient link drop is recorded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecoveryDecision {
    /// Wait `delay` before reconnect attempt `attempt` (which will advance to `next_epoch`).
    RetryAfter {
        delay: Duration,
        attempt: u32,
        next_epoch: LinkEpoch,
    },
    /// Flap-storm quarantine triggered; wait `cooldown` before retrying.
    Quarantined {
        cooldown: Duration,
        flap_count: usize,
    },
    /// Retry budget exhausted (or already poisoned); channel must be poisoned.
    Exhausted { attempts: u32, reason: String },
}

/// Per-peer health state machine coordinating monotonic epochs, 5 s idle
/// heartbeats, exponential reconnect backoff, flap quarantine, and reconnect
/// identity/MTU re-validation.
#[derive(Debug, Clone)]
pub struct PeerHealthTracker {
    peer_rank: usize,
    policy: RecoveryPolicy,
    epoch: LinkEpoch,
    state: PeerHealthState,
    quarantine: FlapQuarantine,
    consecutive_attempts: u32,
    last_activity: Instant,
}

impl PeerHealthTracker {
    /// Create a tracker starting in [`PeerHealthState::Healthy`] at `epoch (0, 0)`.
    pub fn new(peer_rank: usize, policy: RecoveryPolicy, now: Instant) -> Self {
        Self::with_epoch(peer_rank, policy, LinkEpoch::initial(), now)
    }

    /// Create a tracker starting in [`PeerHealthState::Healthy`] at `initial_epoch`.
    pub fn with_epoch(
        peer_rank: usize,
        policy: RecoveryPolicy,
        initial_epoch: LinkEpoch,
        now: Instant,
    ) -> Self {
        let quarantine = FlapQuarantine::from_policy(&policy);
        Self {
            peer_rank,
            policy,
            epoch: initial_epoch,
            state: PeerHealthState::Healthy {
                epoch: initial_epoch,
                last_seen: now,
                rtt_us: None,
            },
            quarantine,
            consecutive_attempts: 0,
            last_activity: now,
        }
    }

    /// Active monotonic [`LinkEpoch`].
    pub fn epoch(&self) -> LinkEpoch {
        self.epoch
    }

    /// Current [`PeerHealthState`].
    pub fn state(&self) -> &PeerHealthState {
        &self.state
    }

    /// Recovery policy governing this tracker.
    pub fn policy(&self) -> &RecoveryPolicy {
        &self.policy
    }

    /// Advance the in-epoch step counter and record healthy activity.
    pub fn record_step_complete(&mut self, now: Instant) {
        if self.state.is_poisoned() {
            return;
        }
        self.epoch.advance_step();
        self.last_activity = now;
        if let PeerHealthState::Healthy {
            epoch, last_seen, ..
        } = &mut self.state
        {
            *epoch = self.epoch;
            *last_seen = now;
        }
    }

    /// True if the link is healthy and idle for at least `policy.health_poll_interval` (5 s).
    pub fn should_poll_health(&self, now: Instant) -> bool {
        self.state.is_healthy()
            && now.saturating_duration_since(self.last_activity) >= self.policy.health_poll_interval
    }

    /// Build a heartbeat ping envelope for the active epoch.
    pub fn build_heartbeat_ping(&self) -> EpochEnvelope {
        EpochEnvelope::heartbeat_ping(self.epoch)
    }

    /// Record a received heartbeat acknowledgement (pong), rejecting stale
    /// epoch replies and updating RTT + idle timer.
    pub fn record_heartbeat_ack(
        &mut self,
        incoming_epoch: LinkEpoch,
        rtt: Duration,
        now: Instant,
    ) -> DistributedResult<()> {
        if self.state.is_poisoned() {
            return Err(DistributedError::ChannelPoisoned);
        }
        self.epoch.validate_incoming(incoming_epoch)?;
        let rtt_us = u64::try_from(rtt.as_micros()).unwrap_or(u64::MAX);
        self.last_activity = now;
        self.state = PeerHealthState::Healthy {
            epoch: self.epoch,
            last_seen: now,
            rtt_us: Some(rtt_us),
        };
        Ok(())
    }

    /// Snapshot the current peer health & heartbeat poll status (`peer_status` helper).
    pub fn peer_status(&mut self, now: Instant) -> PeerStatus {
        let recent_flaps = self.quarantine.flap_count(now);
        let quarantine_remaining_ms = self
            .quarantine
            .remaining_cooldown(now)
            .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
            .unwrap_or(0);
        let last_rtt_us = match self.state {
            PeerHealthState::Healthy { rtt_us, .. } => rtt_us,
            _ => None,
        };
        PeerStatus {
            peer_rank: self.peer_rank,
            state: self.state.label().to_owned(),
            epoch: self.epoch,
            last_rtt_us,
            recent_flaps,
            quarantine_remaining_ms,
            needs_health_poll: self.should_poll_health(now),
            poisoned: self.state.is_poisoned(),
        }
    }

    /// Record a transient link drop (EOF, reset, broken pipe, idle timeout).
    ///
    /// Returns a [`RecoveryDecision`] telling the caller whether to back off
    /// and retry, pause under flap-storm quarantine, or poison the channel due
    /// to exhausted retries.
    pub fn record_transient_drop(
        &mut self,
        reason: impl Into<String>,
        now: Instant,
    ) -> RecoveryDecision {
        let reason = reason.into();
        if self.state.is_poisoned() {
            return RecoveryDecision::Exhausted {
                attempts: self.consecutive_attempts,
                reason,
            };
        }

        let quarantined = self.quarantine.record_flap(now);
        let flap_count = self.quarantine.flap_count(now);
        if quarantined {
            let cooldown = self
                .quarantine
                .remaining_cooldown(now)
                .unwrap_or(self.policy.quarantine_cooldown);
            self.state = PeerHealthState::Quarantined {
                epoch: self.epoch,
                until: now + cooldown,
                flap_count,
                reason,
            };
            return RecoveryDecision::Quarantined {
                cooldown,
                flap_count,
            };
        }

        let attempt = self.consecutive_attempts;
        if attempt >= self.policy.max_reconnect_attempts {
            self.state = PeerHealthState::Poisoned {
                reason: format!(
                    "reconnect attempts exhausted ({attempt}/{}): {reason}",
                    self.policy.max_reconnect_attempts
                ),
            };
            return RecoveryDecision::Exhausted {
                attempts: attempt,
                reason,
            };
        }

        let delay = self.policy.backoff_delay(attempt);
        self.consecutive_attempts = attempt.saturating_add(1);
        let next_epoch = self.epoch.next_epoch();
        self.state = PeerHealthState::Degraded {
            epoch: self.epoch,
            attempt: self.consecutive_attempts,
            next_retry_at: now + delay,
            last_error: reason,
        };
        RecoveryDecision::RetryAfter {
            delay,
            attempt: self.consecutive_attempts,
            next_epoch,
        }
    }

    /// Permanently poison the link after an unrecoverable auth/protocol error.
    pub fn record_unrecoverable_failure(&mut self, reason: impl Into<String>) {
        self.state = PeerHealthState::Poisoned {
            reason: reason.into(),
        };
    }

    /// Validate a reconnected peer via `validator` (identity + MTU check) and,
    /// if valid and not poisoned/quarantined, advance the monotonic epoch and
    /// promote the link back to [`PeerHealthState::Healthy`].
    pub fn record_reconnected(
        &mut self,
        peer: &PeerIdentityCheck,
        validator: &dyn PeerRevalidator,
        now: Instant,
    ) -> DistributedResult<LinkEpoch> {
        self.record_reconnected_at_epoch(peer, validator, self.epoch.epoch.saturating_add(1), now)
    }

    /// Like [`Self::record_reconnected`], but advances to at least
    /// `negotiated_epoch` (never backwards: strictly greater than `self.epoch.epoch`
    /// unless already at `u64::MAX`).
    pub fn record_reconnected_at_epoch(
        &mut self,
        peer: &PeerIdentityCheck,
        validator: &dyn PeerRevalidator,
        negotiated_epoch: u64,
        now: Instant,
    ) -> DistributedResult<LinkEpoch> {
        if self.state.is_poisoned() {
            return Err(DistributedError::ChannelPoisoned);
        }
        if let Some(remaining) = self.quarantine.remaining_cooldown(now) {
            return Err(DistributedError::Protocol(format!(
                "peer {} is quarantined after flap storm ({} ms remaining)",
                self.peer_rank,
                remaining.as_millis()
            )));
        }
        if let Err(err) = validator.validate_peer(peer) {
            if is_unrecoverable_error(&err) {
                self.record_unrecoverable_failure(err.to_string());
            }
            return Err(err);
        }
        let target = negotiated_epoch.max(self.epoch.epoch.saturating_add(1));
        self.epoch = LinkEpoch::new(target, 0);
        self.consecutive_attempts = 0;
        self.last_activity = now;
        self.state = PeerHealthState::Healthy {
            epoch: self.epoch,
            last_seen: now,
            rtt_us: None,
        };
        Ok(self.epoch)
    }
}

/// True if `err` represents a transient network/link drop that may recover via
/// reconnect rather than permanent channel poisoning.
pub fn is_transient_link_error(err: &DistributedError) -> bool {
    match err {
        DistributedError::Io(io_err) => matches!(
            io_err.kind(),
            std::io::ErrorKind::ConnectionReset
                | std::io::ErrorKind::ConnectionAborted
                | std::io::ErrorKind::ConnectionRefused
                | std::io::ErrorKind::BrokenPipe
                | std::io::ErrorKind::UnexpectedEof
                | std::io::ErrorKind::TimedOut
                | std::io::ErrorKind::NotConnected
                | std::io::ErrorKind::Interrupted
                | std::io::ErrorKind::WouldBlock
        ),
        DistributedError::ConnectionFailed { .. }
        | DistributedError::ConnectionTimeout(_, _)
        | DistributedError::ConnectionRefused(_)
        | DistributedError::PeerLost(_)
        | DistributedError::PeerUnreachable(_)
        | DistributedError::PeerTimeout { .. }
        | DistributedError::TopologyChanged => true,
        DistributedError::Protocol(msg) => {
            let lower = msg.to_ascii_lowercase();
            lower.contains("peer closed the connection")
                || lower.contains("peer presumed dead")
                || lower.contains("timed out")
                || lower.contains("timeout waiting for")
                || lower.contains("in-memory channel closed")
        }
        _ => false,
    }
}

/// True if `err` is an unrecoverable protocol, authentication, or membership
/// error that must permanently poison the channel.
pub fn is_unrecoverable_error(err: &DistributedError) -> bool {
    match err {
        DistributedError::Auth(_)
        | DistributedError::ClusterMismatch(_)
        | DistributedError::VersionMismatch { .. }
        | DistributedError::NamespaceMismatch { .. }
        | DistributedError::ChannelPoisoned
        | DistributedError::ShuttingDown
        | DistributedError::Cancelled => true,
        DistributedError::Protocol(_) => !is_transient_link_error(err),
        _ => false,
    }
}
