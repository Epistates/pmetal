//! Resilient link recovery, monotonic epoch framing, and flap-storm quarantine.
//!
//! Transient network hiccups (Thunderbolt cable jiggles, Wi-Fi roams, temporary
//! peer restarts) should enter an exponential-backoff recovery path rather than
//! permanently poisoning a ring channel. Conversely, unrecoverable protocol or
//! authentication failures (`Auth`, `ClusterMismatch`, `VersionMismatch`, frame
//! length/header corruption) must still poison the channel immediately.
//!
//! # Key primitives
//!
//! - [`LinkEpoch`] & [`EpochEnvelope`]: monotonic `(epoch, step)` wire headers
//!   that reject stale-epoch frames cleanly after a reconnect.
//! - [`RecoveryPolicy`]: 5 s idle health poll interval, `100 ms..=30 s`
//!   exponential backoff reconnect schedule with optional deterministic jitter,
//!   and retry budget.
//! - [`FlapQuarantine`]: sliding-window circuit breaker (default: `>= 5` flaps
//!   within `60 s` quarantines the link for a cooldown window instead of
//!   thrashing infinitely).
//! - [`PeerHealthState`] & [`PeerHealthTracker`]: tracks per-peer health,
//!   `peer_status` heartbeat snapshots, and enforces an identity + MTU
//!   re-validation hook ([`PeerRevalidator`]) before promoting a reconnected
//!   link back to healthy.

use crate::error::{DistributedError, DistributedResult};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// Default idle interval between link health polls / heartbeats (5 seconds).
pub const DEFAULT_HEALTH_POLL_INTERVAL: Duration = Duration::from_secs(5);

/// Default initial exponential backoff delay for link reconnects (100 ms).
pub const DEFAULT_INITIAL_BACKOFF: Duration = Duration::from_millis(100);

/// Default maximum exponential backoff delay for link reconnects (30 seconds).
pub const DEFAULT_MAX_BACKOFF: Duration = Duration::from_secs(30);

/// Default maximum consecutive reconnect attempts before exhausting retries.
pub const DEFAULT_MAX_RECONNECT_ATTEMPTS: u32 = 12;

/// Default number of link flaps within [`DEFAULT_FLAP_WINDOW`] that trips the
/// flap-storm quarantine circuit breaker.
pub const DEFAULT_FLAP_THRESHOLD: usize = 5;

/// Default sliding window for counting link flaps (60 seconds).
pub const DEFAULT_FLAP_WINDOW: Duration = Duration::from_secs(60);

/// Default quarantine cooldown duration after a flap storm (60 seconds).
pub const DEFAULT_QUARANTINE_COOLDOWN: Duration = Duration::from_secs(60);

/// Magic bytes prefixing an [`EpochEnvelope`] wire header.
pub const EPOCH_ENVELOPE_MAGIC: [u8; 4] = *b"PMEP";

/// Current wire version for [`EpochEnvelope`].
pub const EPOCH_ENVELOPE_VERSION: u16 = 1;

/// Monotonic `(epoch, step)` tuple attached to frames on a recoverable link.
///
/// Every successful link reconnect increments `epoch` and resets `step` to `0`.
/// Within an epoch, `step` advances monotonically with each message/collective.
/// Any incoming frame whose `(epoch, step)` is strictly less than the local
/// active epoch is rejected as stale.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct LinkEpoch {
    /// Connection incarnation counter; increments on every reconnect.
    pub epoch: u64,
    /// Monotonic step/sequence counter within `epoch`.
    pub step: u64,
}

impl LinkEpoch {
    /// Create a [`LinkEpoch`] with explicit `(epoch, step)`.
    pub const fn new(epoch: u64, step: u64) -> Self {
        Self { epoch, step }
    }

    /// Initial epoch `(0, 0)`.
    pub const fn initial() -> Self {
        Self { epoch: 0, step: 0 }
    }

    /// Return the next epoch `(self.epoch + 1, 0)` (saturating on overflow).
    pub const fn next_epoch(self) -> Self {
        Self {
            epoch: self.epoch.saturating_add(1),
            step: 0,
        }
    }

    /// Return the next step within the current epoch `(self.epoch, self.step + 1)`.
    pub const fn next_step(self) -> Self {
        Self {
            epoch: self.epoch,
            step: self.step.saturating_add(1),
        }
    }

    /// Advance to the next epoch in place, resetting `step` to `0`.
    pub fn advance_epoch(&mut self) {
        *self = self.next_epoch();
    }

    /// Advance `step` by one within the current epoch.
    pub fn advance_step(&mut self) {
        *self = self.next_step();
    }

    /// True if `self` is strictly older than `current`.
    pub const fn is_stale_relative_to(self, current: LinkEpoch) -> bool {
        self.epoch < current.epoch || (self.epoch == current.epoch && self.step < current.step)
    }

    /// Validate an `incoming` epoch against this endpoint's expected minimum
    /// epoch (`self`), rejecting stale-epoch or stale-step frames cleanly.
    pub fn validate_incoming(self, incoming: LinkEpoch) -> DistributedResult<()> {
        if incoming.epoch < self.epoch {
            return Err(DistributedError::Protocol(format!(
                "stale epoch frame rejected: incoming epoch {} < active epoch {}",
                incoming.epoch, self.epoch
            )));
        }
        if incoming.epoch == self.epoch && incoming.step < self.step {
            return Err(DistributedError::Protocol(format!(
                "stale step frame rejected in epoch {}: incoming step {} < expected step {}",
                incoming.epoch, incoming.step, self.step
            )));
        }
        Ok(())
    }
}

/// Logical frame kind carried inside an [`EpochEnvelope`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u16)]
pub enum EnvelopeKind {
    /// Application / collective payload.
    Data = 1,
    /// Idle health-poll ping (heartbeat request).
    HeartbeatPing = 2,
    /// Idle health-poll pong (heartbeat acknowledgement).
    HeartbeatPong = 3,
    /// Explicit epoch reset marker emitted after reconnect validation.
    EpochReset = 4,
}

impl EnvelopeKind {
    fn from_u16(raw: u16) -> Option<Self> {
        Some(match raw {
            1 => Self::Data,
            2 => Self::HeartbeatPing,
            3 => Self::HeartbeatPong,
            4 => Self::EpochReset,
            _ => return None,
        })
    }
}

/// Fixed 28-byte little-endian envelope header binding every message to a
/// monotonic [`LinkEpoch`] and payload length.
///
/// Layout (28 bytes):
/// - `[0..4]`: magic (`b"PMEP"`)
/// - `[4..6]`: version (`u16` LE, currently `1`)
/// - `[6..8]`: kind (`u16` LE, [`EnvelopeKind`])
/// - `[8..16]`: `epoch` (`u64` LE)
/// - `[16..24]`: `step` (`u64` LE)
/// - `[24..28]`: `payload_len` (`u32` LE)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpochEnvelope {
    /// Wire format version.
    pub version: u16,
    /// Frame kind.
    pub kind: EnvelopeKind,
    /// Monotonic `(epoch, step)` under which the frame was sent.
    pub epoch: LinkEpoch,
    /// Payload byte length following the 28-byte header.
    pub payload_len: u32,
}

impl EpochEnvelope {
    /// Wire length of an encoded envelope header in bytes.
    pub const LEN: usize = 4 + 2 + 2 + 8 + 8 + 4;

    /// Construct a new data envelope.
    pub fn data(epoch: LinkEpoch, payload_len: usize) -> DistributedResult<Self> {
        let len = u32::try_from(payload_len).map_err(|_| {
            DistributedError::Protocol(format!(
                "epoch envelope payload length {payload_len} exceeds u32::MAX"
            ))
        })?;
        Ok(Self {
            version: EPOCH_ENVELOPE_VERSION,
            kind: EnvelopeKind::Data,
            epoch,
            payload_len: len,
        })
    }

    /// Construct an idle health-poll heartbeat ping envelope.
    pub const fn heartbeat_ping(epoch: LinkEpoch) -> Self {
        Self {
            version: EPOCH_ENVELOPE_VERSION,
            kind: EnvelopeKind::HeartbeatPing,
            epoch,
            payload_len: 0,
        }
    }

    /// Construct an idle health-poll heartbeat pong envelope.
    pub const fn heartbeat_pong(epoch: LinkEpoch) -> Self {
        Self {
            version: EPOCH_ENVELOPE_VERSION,
            kind: EnvelopeKind::HeartbeatPong,
            epoch,
            payload_len: 0,
        }
    }

    /// Construct an epoch reset marker emitted after a successful reconnect.
    pub const fn epoch_reset(epoch: LinkEpoch) -> Self {
        Self {
            version: EPOCH_ENVELOPE_VERSION,
            kind: EnvelopeKind::EpochReset,
            epoch,
            payload_len: 0,
        }
    }

    /// Encode the fixed header to 28 little-endian bytes.
    pub fn encode(&self) -> [u8; Self::LEN] {
        let mut out = [0u8; Self::LEN];
        out[0..4].copy_from_slice(&EPOCH_ENVELOPE_MAGIC);
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6..8].copy_from_slice(&(self.kind as u16).to_le_bytes());
        out[8..16].copy_from_slice(&self.epoch.epoch.to_le_bytes());
        out[16..24].copy_from_slice(&self.epoch.step.to_le_bytes());
        out[24..28].copy_from_slice(&self.payload_len.to_le_bytes());
        out
    }

    /// Decode a 28-byte envelope header, validating magic, version, and kind.
    pub fn decode(bytes: &[u8]) -> DistributedResult<Self> {
        if bytes.len() < Self::LEN {
            return Err(DistributedError::Protocol(format!(
                "epoch envelope truncated: {} bytes, expected at least {}",
                bytes.len(),
                Self::LEN
            )));
        }
        if bytes[0..4] != EPOCH_ENVELOPE_MAGIC {
            return Err(DistributedError::Protocol(
                "epoch envelope magic mismatch".into(),
            ));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != EPOCH_ENVELOPE_VERSION {
            return Err(DistributedError::VersionMismatch {
                local: EPOCH_ENVELOPE_VERSION.to_string(),
                remote: version.to_string(),
            });
        }
        let kind_raw = u16::from_le_bytes([bytes[6], bytes[7]]);
        let kind = EnvelopeKind::from_u16(kind_raw).ok_or_else(|| {
            DistributedError::Protocol(format!("unknown epoch envelope kind {kind_raw}"))
        })?;
        let epoch = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let step = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        let payload_len = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        Ok(Self {
            version,
            kind,
            epoch: LinkEpoch::new(epoch, step),
            payload_len,
        })
    }

    /// Reject this envelope if its [`LinkEpoch`] is stale relative to `expected`.
    pub fn validate_for(&self, expected: LinkEpoch) -> DistributedResult<()> {
        expected.validate_incoming(self.epoch)
    }

    /// Encode header + `payload` into a contiguous wire buffer.
    pub fn frame_bytes(&self, payload: &[u8]) -> DistributedResult<Vec<u8>> {
        if payload.len() != self.payload_len as usize {
            return Err(DistributedError::Protocol(format!(
                "epoch envelope payload_len {} does not match buffer length {}",
                self.payload_len,
                payload.len()
            )));
        }
        let mut out = Vec::with_capacity(Self::LEN + payload.len());
        out.extend_from_slice(&self.encode());
        out.extend_from_slice(payload);
        Ok(out)
    }

    /// Decode an envelope + payload slice from `frame` and reject stale epochs.
    pub fn unframe_bytes(frame: &[u8], expected: LinkEpoch) -> DistributedResult<(Self, &[u8])> {
        let env = Self::decode(frame)?;
        env.validate_for(expected)?;
        let expected_total = Self::LEN
            .checked_add(env.payload_len as usize)
            .ok_or_else(|| DistributedError::Protocol("epoch envelope length overflow".into()))?;
        if frame.len() != expected_total {
            return Err(DistributedError::Protocol(format!(
                "epoch envelope length mismatch: declared {} bytes, got {}",
                expected_total,
                frame.len()
            )));
        }
        Ok((env, &frame[Self::LEN..]))
    }
}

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
/// link back to [`PeerHealthState::Healthy`].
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
        let quarantine = FlapQuarantine::from_policy(&policy);
        let epoch = LinkEpoch::initial();
        Self {
            peer_rank,
            policy,
            epoch,
            state: PeerHealthState::Healthy {
                epoch,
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
        self.epoch.advance_epoch();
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stale_epoch_and_stale_step_frames_are_rejected_cleanly() {
        let current = LinkEpoch::new(3, 10);

        // Older epoch rejected even if step is higher.
        let older_epoch = LinkEpoch::new(2, 999);
        assert!(older_epoch.is_stale_relative_to(current));
        let err = current.validate_incoming(older_epoch).unwrap_err();
        assert!(err.to_string().contains("stale epoch"), "{err}");

        // Same epoch, older step rejected.
        let older_step = LinkEpoch::new(3, 9);
        assert!(older_step.is_stale_relative_to(current));
        let err = current.validate_incoming(older_step).unwrap_err();
        assert!(err.to_string().contains("stale step"), "{err}");

        // Current and newer epochs accepted.
        assert!(current.validate_incoming(LinkEpoch::new(3, 10)).is_ok());
        assert!(current.validate_incoming(LinkEpoch::new(3, 11)).is_ok());
        assert!(current.validate_incoming(LinkEpoch::new(4, 0)).is_ok());

        // Envelope roundtrip and stale rejection.
        let env = EpochEnvelope::data(LinkEpoch::new(2, 5), 4).unwrap();
        let framed = env.frame_bytes(b"ping").unwrap();
        assert!(EpochEnvelope::unframe_bytes(&framed, current).is_err());

        let fresh_env = EpochEnvelope::data(LinkEpoch::new(3, 10), 4).unwrap();
        let fresh_framed = fresh_env.frame_bytes(b"pong").unwrap();
        let (decoded, payload) = EpochEnvelope::unframe_bytes(&fresh_framed, current).unwrap();
        assert_eq!(decoded, fresh_env);
        assert_eq!(payload, b"pong");

        // Corrupt magic rejected cleanly.
        let mut corrupt = fresh_framed;
        corrupt[0] ^= 0xFF;
        assert!(EpochEnvelope::decode(&corrupt).is_err());
    }

    #[test]
    fn exponential_backoff_curve_and_deterministic_jitter_bounds() {
        let policy = RecoveryPolicy::default().without_jitter();
        assert_eq!(policy.backoff_delay(0), Duration::from_millis(100));
        assert_eq!(policy.backoff_delay(1), Duration::from_millis(200));
        assert_eq!(policy.backoff_delay(2), Duration::from_millis(400));
        assert_eq!(policy.backoff_delay(3), Duration::from_millis(800));
        assert_eq!(policy.backoff_delay(4), Duration::from_millis(1600));
        assert_eq!(policy.backoff_delay(8), Duration::from_millis(25_600));
        // Clamped at 30s ceiling.
        assert_eq!(policy.backoff_delay(9), Duration::from_secs(30));
        assert_eq!(policy.backoff_delay(20), Duration::from_secs(30));

        // Deterministic jitter is reproducible and stays within ±20% and [100ms, 30s].
        let jittered = RecoveryPolicy::default().with_deterministic_jitter(42, 0.2);
        for attempt in 0..12 {
            let d1 = jittered.backoff_delay(attempt);
            let d2 = jittered.backoff_delay(attempt);
            assert_eq!(d1, d2, "deterministic jitter must be reproducible");
            let base_ms = jittered.base_backoff(attempt).as_millis() as f64;
            let got_ms = d1.as_millis() as f64;
            assert!(
                got_ms >= (base_ms * 0.8 - 1.0).max(100.0),
                "attempt {attempt}: {got_ms}ms below lower jitter bound (base {base_ms}ms)"
            );
            assert!(
                got_ms <= (base_ms * 1.2 + 1.0).min(30_000.0),
                "attempt {attempt}: {got_ms}ms above upper jitter bound (base {base_ms}ms)"
            );
        }
    }

    #[test]
    fn flap_storm_quarantine_trips_at_threshold_and_recovers_after_cooldown() {
        let t0 = Instant::now();
        let mut q = FlapQuarantine::new(5, Duration::from_secs(60), Duration::from_secs(60));

        // 4 flaps inside 60s do not trip quarantine.
        for i in 0..4 {
            let now = t0 + Duration::from_secs(i * 10);
            assert!(!q.record_flap(now));
            assert!(!q.is_quarantined(now));
        }
        assert_eq!(q.flap_count(t0 + Duration::from_secs(35)), 4);

        // 5th flap within 60s trips quarantine for 60s cooldown.
        let t_trip = t0 + Duration::from_secs(40);
        assert!(q.record_flap(t_trip));
        assert!(q.is_quarantined(t_trip));
        assert_eq!(
            q.remaining_cooldown(t_trip + Duration::from_secs(15)),
            Some(Duration::from_secs(45))
        );

        // After cooldown expires, quarantine lifts and old flaps outside the window are pruned.
        let t_after = t_trip + Duration::from_secs(61);
        assert!(!q.is_quarantined(t_after));
        assert_eq!(q.remaining_cooldown(t_after), None);
        assert_eq!(q.flap_count(t_after), 0);
    }

    #[test]
    fn health_tracker_idle_poll_reconnect_validation_and_recovery() {
        let t0 = Instant::now();
        let policy = RecoveryPolicy::default()
            .without_jitter()
            .with_min_mtu(4096);
        let digest = [0xAB; 32];
        let validator = StandardPeerRevalidator::new(1, digest)
            .with_peer_id("peer-1")
            .with_min_mtu(4096);

        let mut tracker = PeerHealthTracker::new(1, policy, t0);
        assert!(!tracker.should_poll_health(t0 + Duration::from_secs(4)));
        assert!(tracker.should_poll_health(t0 + Duration::from_secs(5)));

        let status = tracker.peer_status(t0 + Duration::from_secs(5));
        assert!(status.needs_health_poll);
        assert_eq!(status.state, "healthy");

        // Heartbeat ACK updates RTT and resets the 5s idle poll timer.
        let t_hb = t0 + Duration::from_secs(5);
        tracker
            .record_heartbeat_ack(LinkEpoch::new(0, 0), Duration::from_micros(320), t_hb)
            .unwrap();
        let status = tracker.peer_status(t_hb + Duration::from_secs(1));
        assert!(!status.needs_health_poll);
        assert_eq!(status.last_rtt_us, Some(320));

        // Transient drop enters Degraded backoff instead of poisoning.
        let t_drop = t_hb + Duration::from_secs(2);
        let decision = tracker.record_transient_drop("connection reset by peer", t_drop);
        assert_eq!(
            decision,
            RecoveryDecision::RetryAfter {
                delay: Duration::from_millis(100),
                attempt: 1,
                next_epoch: LinkEpoch::new(1, 0),
            }
        );
        assert!(!tracker.state().is_poisoned());

        // Reconnect with degraded MTU is rejected before promoting to Healthy.
        let bad_mtu_peer = PeerIdentityCheck {
            rank: 1,
            membership_digest: digest,
            peer_id: Some("peer-1".into()),
            mtu: Some(1500),
        };
        assert!(
            tracker
                .record_reconnected(
                    &bad_mtu_peer,
                    &validator,
                    t_drop + Duration::from_millis(100)
                )
                .is_err()
        );
        assert!(!tracker.state().is_healthy());
        assert!(
            !tracker.state().is_poisoned(),
            "degraded MTU on reconnect should remain recoverable rather than permanently poisoning"
        );

        // Valid peer reconnect succeeds and advances monotonic epoch to (1, 0).
        let good_peer = PeerIdentityCheck {
            rank: 1,
            membership_digest: digest,
            peer_id: Some("peer-1".into()),
            mtu: Some(4096),
        };
        let new_epoch = tracker
            .record_reconnected(&good_peer, &validator, t_drop + Duration::from_millis(200))
            .unwrap();
        assert_eq!(new_epoch, LinkEpoch::new(1, 0));
        assert!(tracker.state().is_healthy());

        // Old epoch 0 heartbeat is now rejected as stale.
        assert!(
            tracker
                .record_heartbeat_ack(
                    LinkEpoch::new(0, 99),
                    Duration::from_micros(100),
                    t_drop + Duration::from_secs(1)
                )
                .is_err()
        );

        // Wrong peer identity on reconnect is unrecoverable -> poisons channel.
        let wrong_id_peer = PeerIdentityCheck {
            rank: 1,
            membership_digest: digest,
            peer_id: Some("impostor".into()),
            mtu: Some(4096),
        };
        let err = tracker
            .record_reconnected(&wrong_id_peer, &validator, t_drop + Duration::from_secs(2))
            .unwrap_err();
        assert!(matches!(err, DistributedError::Auth(_)), "{err}");
        assert!(tracker.state().is_poisoned());
    }

    #[test]
    fn transient_vs_unrecoverable_error_classification() {
        let reset = DistributedError::Io(std::io::Error::new(
            std::io::ErrorKind::ConnectionReset,
            "reset",
        ));
        assert!(is_transient_link_error(&reset));
        assert!(!is_unrecoverable_error(&reset));

        let eof_proto = DistributedError::Protocol(
            "peer closed the connection (it exited, crashed, or was cut off)".into(),
        );
        assert!(is_transient_link_error(&eof_proto));
        assert!(!is_unrecoverable_error(&eof_proto));

        let auth_err = DistributedError::Auth("bad tag".into());
        assert!(!is_transient_link_error(&auth_err));
        assert!(is_unrecoverable_error(&auth_err));

        let mismatch = DistributedError::Protocol("Expected 10 bytes, got 100".into());
        assert!(!is_transient_link_error(&mismatch));
        assert!(is_unrecoverable_error(&mismatch));
    }

    #[test]
    fn exhausted_retries_poison_and_quarantine_blocks_reconnect_until_cooldown() {
        let t0 = Instant::now();
        let mut policy = RecoveryPolicy::default().without_jitter();
        policy.max_reconnect_attempts = 2;
        policy.flap_threshold = 10; // let retry exhaustion trigger first
        let mut tracker = PeerHealthTracker::new(2, policy, t0);

        assert!(matches!(
            tracker.record_transient_drop("drop 1", t0 + Duration::from_secs(1)),
            RecoveryDecision::RetryAfter { attempt: 1, .. }
        ));
        assert!(matches!(
            tracker.record_transient_drop("drop 2", t0 + Duration::from_secs(2)),
            RecoveryDecision::RetryAfter { attempt: 2, .. }
        ));
        assert!(matches!(
            tracker.record_transient_drop("drop 3", t0 + Duration::from_secs(3)),
            RecoveryDecision::Exhausted { attempts: 2, .. }
        ));
        assert!(tracker.state().is_poisoned());

        // Quarantine case: 5 flaps inside 60s blocks reconnect during cooldown.
        let mut q_policy = RecoveryPolicy::default().without_jitter();
        q_policy.max_reconnect_attempts = 20;
        let mut q_tracker = PeerHealthTracker::new(3, q_policy, t0);
        for i in 0..4 {
            assert!(matches!(
                q_tracker.record_transient_drop("jiggle", t0 + Duration::from_secs(i)),
                RecoveryDecision::RetryAfter { .. }
            ));
        }
        assert!(matches!(
            q_tracker.record_transient_drop("jiggle 5", t0 + Duration::from_secs(5)),
            RecoveryDecision::Quarantined { flap_count: 5, .. }
        ));
        let digest = [0x11; 32];
        let validator = StandardPeerRevalidator::new(3, digest);
        let peer = PeerIdentityCheck {
            rank: 3,
            membership_digest: digest,
            peer_id: None,
            mtu: None,
        };
        // Rejected while quarantined.
        assert!(
            q_tracker
                .record_reconnected(&peer, &validator, t0 + Duration::from_secs(10))
                .is_err()
        );
        // Succeeds once cooldown (60s) has elapsed.
        let epoch = q_tracker
            .record_reconnected(&peer, &validator, t0 + Duration::from_secs(66))
            .unwrap();
        assert_eq!(epoch, LinkEpoch::new(1, 0));
    }
}
