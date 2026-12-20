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

mod epoch;
mod policy;
mod tracker;

pub use epoch::{EnvelopeKind, EpochEnvelope, LinkEpoch};
pub use policy::{
    FlapQuarantine, PeerIdentityCheck, PeerRevalidator, RecoveryPolicy, StandardPeerRevalidator,
};
pub use tracker::{
    PeerHealthState, PeerHealthTracker, PeerStatus, RecoveryDecision, is_transient_link_error,
    is_unrecoverable_error,
};

use std::time::Duration;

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

#[cfg(test)]
mod tests;
