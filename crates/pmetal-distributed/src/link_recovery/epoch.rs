use crate::error::{DistributedError, DistributedResult};
use serde::{Deserialize, Serialize};

use super::{EPOCH_ENVELOPE_MAGIC, EPOCH_ENVELOPE_VERSION};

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
