use crate::error::{DistributedError, DistributedResult};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

use super::{
    DEFAULT_FLAP_THRESHOLD, DEFAULT_FLAP_WINDOW, DEFAULT_HEALTH_POLL_INTERVAL,
    DEFAULT_INITIAL_BACKOFF, DEFAULT_MAX_BACKOFF, DEFAULT_MAX_RECONNECT_ATTEMPTS,
    DEFAULT_QUARANTINE_COOLDOWN,
};

/// Policy governing idle health polling, exponential reconnect backoff, jitter,
/// and flap-storm quarantine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecoveryPolicy {
    /// Idle interval between link health polls / heartbeats (default: 5 s).
    pub health_poll_interval: Duration,
    /// Initial reconnect backoff delay (default: 100 ms).
    pub initial_backoff: Duration,
    /// Maximum reconnect backoff delay (default: 30 s).
    pub max_backoff: Duration,
    /// Maximum consecutive reconnect attempts before poisoning the link.
    pub max_reconnect_attempts: u32,
    /// Flap count within `flap_window` that trips quarantine (default: 5).
    pub flap_threshold: usize,
    /// Sliding window over which flaps are counted (default: 60 s).
    pub flap_window: Duration,
    /// Quarantine cooldown duration after a flap storm (default: 60 s).
    pub quarantine_cooldown: Duration,
    /// Symmetric jitter fraction in `0.0..=0.5` (default: `0.2` = ±20%).
    pub jitter_ratio: f64,
    /// Deterministic jitter seed. When `Some(seed)`, backoff jitter is fully
    /// reproducible across runs and tests.
    pub deterministic_jitter_seed: Option<u64>,
    /// Minimum required MTU during peer re-validation (`None` skips MTU gate).
    pub min_mtu: Option<u32>,
}

impl Default for RecoveryPolicy {
    fn default() -> Self {
        Self {
            health_poll_interval: DEFAULT_HEALTH_POLL_INTERVAL,
            initial_backoff: DEFAULT_INITIAL_BACKOFF,
            max_backoff: DEFAULT_MAX_BACKOFF,
            max_reconnect_attempts: DEFAULT_MAX_RECONNECT_ATTEMPTS,
            flap_threshold: DEFAULT_FLAP_THRESHOLD,
            flap_window: DEFAULT_FLAP_WINDOW,
            quarantine_cooldown: DEFAULT_QUARANTINE_COOLDOWN,
            jitter_ratio: 0.2,
            deterministic_jitter_seed: None,
            min_mtu: None,
        }
    }
}

impl RecoveryPolicy {
    /// Configure deterministic jitter for reproducible reconnect schedules.
    #[must_use]
    pub fn with_deterministic_jitter(mut self, seed: u64, jitter_ratio: f64) -> Self {
        self.deterministic_jitter_seed = Some(seed);
        self.jitter_ratio = jitter_ratio.clamp(0.0, 0.5);
        self
    }

    /// Disable jitter (pure `initial_backoff * 2^attempt` clamped to `max_backoff`).
    #[must_use]
    pub fn without_jitter(mut self) -> Self {
        self.jitter_ratio = 0.0;
        self.deterministic_jitter_seed = Some(0);
        self
    }

    /// Set the minimum acceptable link MTU enforced on reconnect re-validation.
    #[must_use]
    pub fn with_min_mtu(mut self, min_mtu: u32) -> Self {
        self.min_mtu = Some(min_mtu);
        self
    }

    /// Pure exponential backoff without jitter for zero-indexed `attempt`:
    /// `min(initial_backoff * 2^attempt, max_backoff)`.
    pub fn base_backoff(&self, attempt: u32) -> Duration {
        let initial_ms = self.initial_backoff.as_millis().max(1);
        let max_ms = self.max_backoff.as_millis().max(initial_ms);
        let shift = attempt.min(30);
        let factor = 1u128 << shift;
        let delay_ms = initial_ms.saturating_mul(factor).min(max_ms);
        Duration::from_millis(delay_ms.min(u128::from(u64::MAX)) as u64)
    }

    /// Compute the backoff delay for `attempt` using an explicit deterministic
    /// `seed`, bounded within `[initial_backoff, max_backoff]`.
    pub fn backoff_delay_with_seed(&self, attempt: u32, seed: u64) -> Duration {
        let base = self.base_backoff(attempt);
        let ratio = if self.jitter_ratio.is_finite() {
            self.jitter_ratio.clamp(0.0, 0.5)
        } else {
            0.0
        };
        if ratio == 0.0 {
            return base;
        }
        // SplitMix64 mixing of `(seed, attempt)` -> uniform float in [-1.0, 1.0].
        let mut z = seed
            .wrapping_add(u64::from(attempt).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // Map top 53 bits to [-1.0, 1.0].
        let unit = ((z >> 11) as f64) / ((1u64 << 53) as f64); // [0.0, 1.0)
        let signed = unit * 2.0 - 1.0; // [-1.0, 1.0)

        let base_ms = base.as_secs_f64() * 1000.0;
        let jittered_ms = base_ms * (1.0 + signed * ratio);
        let min_ms = self.initial_backoff.as_secs_f64() * 1000.0;
        let max_ms = self
            .max_backoff
            .as_secs_f64()
            .max(self.initial_backoff.as_secs_f64())
            * 1000.0;
        let clamped_ms = jittered_ms.clamp(min_ms, max_ms).round().max(1.0);
        Duration::from_millis(clamped_ms as u64)
    }

    /// Compute the backoff delay for `attempt`. Uses `deterministic_jitter_seed`
    /// when configured, otherwise derives a reproducible per-attempt seed from a
    /// fixed salt so reconnect spacing stays deterministic unless randomized.
    pub fn backoff_delay(&self, attempt: u32) -> Duration {
        let seed = self
            .deterministic_jitter_seed
            .unwrap_or(0x504D_4554_414C_5245); // "PMETALRE"
        self.backoff_delay_with_seed(attempt, seed)
    }
}

/// Sliding-window flap-storm quarantine circuit breaker.
///
/// If a link drops `>= threshold` times inside `window` (default: 5 flaps in
/// 60 s), the breaker opens for `cooldown` (default: 60 s) to prevent infinite
/// reconnect thrashing across the fabric.
#[derive(Debug, Clone)]
pub struct FlapQuarantine {
    flaps: VecDeque<Instant>,
    threshold: usize,
    window: Duration,
    cooldown: Duration,
    quarantined_until: Option<Instant>,
}

impl FlapQuarantine {
    /// Construct a quarantine breaker with explicit threshold, window, and cooldown.
    pub fn new(threshold: usize, window: Duration, cooldown: Duration) -> Self {
        Self {
            flaps: VecDeque::with_capacity(threshold.max(1)),
            threshold: threshold.max(1),
            window,
            cooldown,
            quarantined_until: None,
        }
    }

    /// Construct a quarantine breaker from a [`RecoveryPolicy`].
    pub fn from_policy(policy: &RecoveryPolicy) -> Self {
        Self::new(
            policy.flap_threshold,
            policy.flap_window,
            policy.quarantine_cooldown,
        )
    }

    fn prune(&mut self, now: Instant) {
        while let Some(&oldest) = self.flaps.front() {
            if now.saturating_duration_since(oldest) >= self.window {
                self.flaps.pop_front();
            } else {
                break;
            }
        }
        if let Some(until) = self.quarantined_until
            && now >= until
        {
            self.quarantined_until = None;
        }
    }

    /// Record a link flap at `now`. Returns `true` if the link is now quarantined.
    pub fn record_flap(&mut self, now: Instant) -> bool {
        self.prune(now);
        self.flaps.push_back(now);
        if self.flaps.len() >= self.threshold {
            let until = now + self.cooldown;
            self.quarantined_until = Some(match self.quarantined_until {
                Some(existing) if existing > until => existing,
                _ => until,
            });
            true
        } else {
            self.is_quarantined(now)
        }
    }

    /// True if the link is currently inside a quarantine cooldown window at `now`.
    pub fn is_quarantined(&self, now: Instant) -> bool {
        self.quarantined_until.is_some_and(|until| now < until)
    }

    /// Remaining cooldown duration if currently quarantined at `now`.
    pub fn remaining_cooldown(&self, now: Instant) -> Option<Duration> {
        self.quarantined_until
            .and_then(|until| until.checked_duration_since(now))
            .filter(|d| !d.is_zero())
    }

    /// Number of flaps recorded within the active sliding window at `now`.
    pub fn flap_count(&mut self, now: Instant) -> usize {
        self.prune(now);
        self.flaps.len()
    }

    /// Clear recorded flaps and any active quarantine.
    pub fn reset(&mut self) {
        self.flaps.clear();
        self.quarantined_until = None;
    }
}

impl Default for FlapQuarantine {
    fn default() -> Self {
        Self::new(
            DEFAULT_FLAP_THRESHOLD,
            DEFAULT_FLAP_WINDOW,
            DEFAULT_QUARANTINE_COOLDOWN,
        )
    }
}

/// Peer attributes checked by [`PeerRevalidator`] before a reconnected link
/// may resume traffic.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerIdentityCheck {
    /// Peer rank in the ring.
    pub rank: usize,
    /// SHA3-256 ring membership digest verified during the handshake.
    pub membership_digest: [u8; 32],
    /// Optional stable peer identifier (e.g. Ed25519 PeerId string).
    pub peer_id: Option<String>,
    /// Observed path/interface MTU in bytes, if probed.
    pub mtu: Option<u32>,
}

/// Identity and MTU re-validation hook executed before promoting a reconnected
/// link back to [`super::PeerHealthState::Healthy`].
pub trait PeerRevalidator: Send + Sync {
    /// Verify that the reconnected peer still matches expected identity,
    /// membership, and link MTU constraints.
    fn validate_peer(&self, peer: &PeerIdentityCheck) -> DistributedResult<()>;
}

/// Standard identity + membership + minimum-MTU re-validator for ring peers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StandardPeerRevalidator {
    /// Expected remote rank.
    pub expected_rank: usize,
    /// Expected 32-byte ring membership digest.
    pub expected_membership: [u8; 32],
    /// Optional expected stable peer identifier.
    pub expected_peer_id: Option<String>,
    /// Optional minimum acceptable MTU in bytes (e.g. `1500` or `4096`).
    pub min_mtu: Option<u32>,
}

impl StandardPeerRevalidator {
    /// Build a re-validator for a ring neighbour.
    pub fn new(expected_rank: usize, expected_membership: [u8; 32]) -> Self {
        Self {
            expected_rank,
            expected_membership,
            expected_peer_id: None,
            min_mtu: None,
        }
    }

    /// Require an exact peer identifier on reconnect.
    #[must_use]
    pub fn with_peer_id(mut self, peer_id: impl Into<String>) -> Self {
        self.expected_peer_id = Some(peer_id.into());
        self
    }

    /// Require a minimum MTU on reconnect.
    #[must_use]
    pub fn with_min_mtu(mut self, min_mtu: u32) -> Self {
        self.min_mtu = Some(min_mtu);
        self
    }
}

impl PeerRevalidator for StandardPeerRevalidator {
    fn validate_peer(&self, peer: &PeerIdentityCheck) -> DistributedResult<()> {
        if peer.rank != self.expected_rank {
            return Err(DistributedError::ClusterMismatch(format!(
                "reconnected peer rank mismatch: expected {}, got {}",
                self.expected_rank, peer.rank
            )));
        }
        if peer.membership_digest != self.expected_membership {
            return Err(DistributedError::ClusterMismatch(
                "reconnected peer membership digest differs from local ring".into(),
            ));
        }
        if let Some(ref want_id) = self.expected_peer_id {
            match peer.peer_id.as_deref() {
                Some(got_id) if got_id == want_id => {}
                Some(got_id) => {
                    return Err(DistributedError::Auth(format!(
                        "reconnected peer identity mismatch: expected {want_id}, got {got_id}"
                    )));
                }
                None => {
                    return Err(DistributedError::Auth(format!(
                        "reconnected peer omitted required identity (expected {want_id})"
                    )));
                }
            }
        }
        if let Some(min_mtu) = self.min_mtu {
            match peer.mtu {
                Some(actual) if actual >= min_mtu => {}
                Some(actual) => {
                    return Err(DistributedError::Config(format!(
                        "reconnected peer MTU {actual} is below required minimum {min_mtu}"
                    )));
                }
                None => {
                    return Err(DistributedError::Config(format!(
                        "reconnected peer MTU unavailable (minimum {min_mtu} required)"
                    )));
                }
            }
        }
        Ok(())
    }
}
