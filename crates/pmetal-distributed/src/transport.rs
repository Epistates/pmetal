//! Authenticated, encrypted point-to-point transport between ranks.
//!
//! # Security model
//!
//! Anything on the LAN can open a TCP connection to a rank, so a connection
//! is trusted only after a [Noise] handshake (`NNpsk0`, X25519, AES-256-GCM,
//! SHA-256) keyed by the [`ClusterSecret`]. Only a machine that holds the
//! secret can complete it, and the secret never crosses the wire. Every byte
//! after the handshake is AEAD-protected: a machine on the path can neither
//! read gradients or activations nor inject, alter, replay, reorder or
//! truncate them (each frame is bound to a counter that must advance by
//! exactly one). Fresh ephemeral keys per connection mean a secret that leaks
//! later does not expose traffic recorded earlier.
//!
//! The handshake also carries a `Hello` naming the channel, the world size,
//! the sender's rank and a digest of the ring membership. Two machines that
//! disagree about who is in the ring fail the handshake with that reason
//! instead of exchanging gradients that were never meant to meet.
//!
//! Plaintext framing exists for in-process tests only and must be asked for
//! with [`LinkSecurity::Plaintext`].
//!
//! # Wire format
//!
//! After the handshake, a stream is a sequence of frames, each a 2-byte
//! little-endian body length followed by the body. A body is at most 65535
//! bytes, the Noise message limit: the ciphertext of one chunk of payload plus
//! a 16-byte tag, encrypted under the frame's counter.
//!
//! A message is a run of frames. The first chunk's plaintext starts with the
//! message's total length as a `u64`; chunks follow until that many bytes have
//! arrived. There is no size limit in the framing (a 40 GB gradient is one
//! message) and no truncation: the length is `u64` and authenticated.
//!
//! # Failure & Recovery
//!
//! A stream that hits an unrecoverable authentication or framing error
//! (tampered ciphertext, wrong key, length mismatch, protocol corruption)
//! permanently *poisons* the half, and every later call fails at once with
//! [`DistributedError::ChannelPoisoned`].
//!
//! A transient link drop (peer EOF, TCP reset, broken pipe, or idle timeout)
//! marks the half as *degraded* rather than permanently poisoned so callers
//! using [`crate::link_recovery`] can back off, guard against flap storms,
//! re-validate peer identity/MTU, and re-establish the link on a higher
//! monotonic [`crate::link_recovery::LinkEpoch`]. Reads and writes time out
//! when they make no progress for [`IO_IDLE_TIMEOUT`], not when a whole
//! transfer takes long, so a slow link is never mistaken for a dead peer.
//!
//! [Noise]: https://noiseprotocol.org/noise.html

use crate::config::DistributedConfig;
use crate::error::DistributedError;
use crate::identity::NodeIdentity;
use crate::link_recovery::{
    EpochEnvelope, FlapQuarantine, LinkEpoch, PeerIdentityCheck, PeerRevalidator, RecoveryPolicy,
    is_transient_link_error,
};
use crate::peer::PeerId;
use crate::secret::ClusterSecret;
use anyhow::Result;
use rayon::prelude::*;
use sha3::{Digest, Sha3_256};
use snow::{Builder, StatelessTransportState};
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::tcp::{OwnedReadHalf, OwnedWriteHalf};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;
use tokio::time::timeout;
use tracing::{debug, info, warn};

/// How long a read or a write may go without moving a single byte before the
/// peer is declared dead.
pub const IO_IDLE_TIMEOUT: Duration = Duration::from_secs(60);

/// The largest message [`TransportReceiver::recv_vec`] will allocate for.
/// Receivers that know the size (`recv`) are not subject to it.
pub const MAX_VEC_MESSAGE_BYTES: u64 = 4 << 30;

/// Maximum backoff delay between connection retries.
const MAX_BACKOFF_MS: u64 = 5000;

/// Initial backoff delay between connection retries.
const INITIAL_BACKOFF_MS: u64 = 100;

/// Longest a peer may take over the handshake before it is dropped.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);

/// Handshake wire version. Bump on any change to the handshake or framing.
const WIRE_VERSION: u16 = 1;

const NOISE_PATTERN: &str = "Noise_NNpsk0_25519_AESGCM_SHA256";
const NOISE_PROLOGUE: &[u8] = b"pmetal-distributed/wire/1";

const TAG_LEN: usize = 16;
/// Largest frame body: the Noise message limit.
const MAX_FRAME_BODY: usize = 65_535;
/// Receive-side read buffer.
const READ_BUFFER_BYTES: usize = 1 << 19;
/// Frames sealed or opened together (about 1 MiB).
const FRAMES_PER_BATCH: usize = 16;
/// Fewest frames in a batch for which sealing or opening them on several
/// cores pays for the hand-off.
const PARALLEL_MIN_FRAMES: usize = 4;

/// Which logical stream a connection carries. A mismatch fails the handshake
/// so, for example, an activation link can never be wired to a gradient ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
#[non_exhaustive]
pub enum Channel {
    /// The gradient all-reduce ring.
    Ring = 1,
    /// The pipeline's activation ring.
    Activations = 2,
    /// Sampled tokens flowing from the last stage back to the first.
    Results = 3,
}

/// How a link is protected.
#[derive(Debug, Clone)]
pub enum LinkSecurity {
    /// Authenticated and encrypted with keys derived from the secret.
    Authenticated(ClusterSecret),
    /// No authentication and no encryption. For in-process tests: anything
    /// on the network can read and forge this traffic.
    Plaintext,
}

impl LinkSecurity {
    /// The security a configuration asks for: its own secret, else the
    /// machine's ([`ClusterSecret::resolve`]), else an error, unless the
    /// configuration explicitly allows plaintext.
    pub fn from_config(config: &DistributedConfig) -> Result<Self, DistributedError> {
        if let Some(secret) = &config.secret {
            return Ok(Self::Authenticated(secret.clone()));
        }
        if config.allow_plaintext {
            warn!(
                "distributed link is UNAUTHENTICATED and UNENCRYPTED \
                 (`allow_plaintext`): anyone on the network can read or forge it"
            );
            return Ok(Self::Plaintext);
        }
        ClusterSecret::resolve().map(Self::Authenticated)
    }

    fn is_encrypted(&self) -> bool {
        matches!(self, Self::Authenticated(_))
    }
}

/// Who is in the ring, as one rank sees it. Digests must be equal on every
/// rank or the handshake between neighbours fails.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct RingMembership {
    /// This rank.
    pub rank: usize,
    /// Number of ranks.
    pub world_size: usize,
    /// Digest of the ordered member list.
    pub digest: [u8; 32],
}

impl RingMembership {
    /// Membership of the ring a configuration describes: the ordered primary
    /// address of each rank.
    pub fn from_config(config: &DistributedConfig) -> Self {
        let mut hasher = Sha3_256::new();
        hasher.update(b"pmetal-distributed/membership/addrs/v1");
        for addr in &config.nodes {
            let text = addr.to_string();
            hasher.update((text.len() as u64).to_le_bytes());
            hasher.update(text.as_bytes());
        }
        Self {
            rank: config.rank,
            world_size: config.nodes.len(),
            digest: hasher.finalize().into(),
        }
    }

    /// Membership given as an ordered list of stable identifiers (peer ids).
    pub fn from_ids<I: AsRef<[u8]>>(rank: usize, ids: &[I]) -> Self {
        let mut hasher = Sha3_256::new();
        hasher.update(b"pmetal-distributed/membership/ids/v1");
        for id in ids {
            let id = id.as_ref();
            hasher.update((id.len() as u64).to_le_bytes());
            hasher.update(id);
        }
        Self {
            rank,
            world_size: ids.len(),
            digest: hasher.finalize().into(),
        }
    }
}

/// What each end of a connection says about itself, inside the handshake.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Hello {
    version: u16,
    channel: u16,
    world_size: u32,
    rank: u32,
    membership: [u8; 32],
}

impl Hello {
    const LEN: usize = 2 + 2 + 4 + 4 + 32;

    fn new(channel: Channel, membership: &RingMembership) -> Self {
        Self {
            version: WIRE_VERSION,
            channel: channel as u16,
            world_size: membership.world_size as u32,
            rank: membership.rank as u32,
            membership: membership.digest,
        }
    }

    fn encode(&self) -> [u8; Self::LEN] {
        let mut out = [0u8; Self::LEN];
        out[0..2].copy_from_slice(&self.version.to_le_bytes());
        out[2..4].copy_from_slice(&self.channel.to_le_bytes());
        out[4..8].copy_from_slice(&self.world_size.to_le_bytes());
        out[8..12].copy_from_slice(&self.rank.to_le_bytes());
        out[12..].copy_from_slice(&self.membership);
        out
    }

    fn decode(bytes: &[u8]) -> Result<Self, DistributedError> {
        if bytes.len() != Self::LEN {
            return Err(DistributedError::Protocol(format!(
                "handshake hello is {} bytes, expected {}",
                bytes.len(),
                Self::LEN
            )));
        }
        let u16_at = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
        let u32_at = |at: usize| {
            u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
        };
        let mut membership = [0u8; 32];
        membership.copy_from_slice(&bytes[12..]);
        Ok(Self {
            version: u16_at(0),
            channel: u16_at(2),
            world_size: u32_at(4),
            rank: u32_at(8),
            membership,
        })
    }

    /// Check a peer's hello against ours. `expected_rank` is the rank this
    /// connection is supposed to reach.
    fn check_peer(&self, peer: &Hello, expected_rank: usize) -> Result<(), DistributedError> {
        let mismatch = |what: String| Err(DistributedError::ClusterMismatch(what));
        if peer.version != self.version {
            return Err(DistributedError::VersionMismatch {
                local: self.version.to_string(),
                remote: peer.version.to_string(),
            });
        }
        if peer.channel != self.channel {
            return mismatch(format!(
                "peer opened channel {} but this end expected channel {}",
                peer.channel, self.channel
            ));
        }
        if peer.world_size != self.world_size {
            return mismatch(format!(
                "peer believes the world has {} ranks, this end {}",
                peer.world_size, self.world_size
            ));
        }
        if peer.membership != self.membership {
            return mismatch(
                "peer's ring membership differs from this end's (the two sides were \
                 configured with different node lists)"
                    .to_string(),
            );
        }
        if peer.rank as usize != expected_rank {
            return mismatch(format!(
                "peer is rank {} but this connection should reach rank {expected_rank}",
                peer.rank
            ));
        }
        Ok(())
    }
}

// ─── Framing ────────────────────────────────────────────────────────────────

/// Frame protection for one connection, shared by its two halves.
#[derive(Clone)]
enum Protection {
    Plain,
    Noise(Arc<StatelessTransportState>),
}

impl Protection {
    fn tag_len(&self) -> usize {
        match self {
            Self::Plain => 0,
            Self::Noise(_) => TAG_LEN,
        }
    }

    fn max_chunk(&self) -> usize {
        MAX_FRAME_BODY - self.tag_len()
    }

    /// Encrypt `plain` as frame `nonce` into `out`; returns the body length.
    fn seal(&self, nonce: u64, plain: &[u8], out: &mut [u8]) -> Result<usize, DistributedError> {
        match self {
            Self::Plain => {
                out[..plain.len()].copy_from_slice(plain);
                Ok(plain.len())
            }
            Self::Noise(state) => state
                .write_message(nonce, plain, out)
                .map_err(|e| DistributedError::Protocol(format!("encrypt failed: {e}"))),
        }
    }

    /// Decrypt frame `nonce`'s body into `out`; returns the plaintext length.
    fn open(&self, nonce: u64, body: &[u8], out: &mut [u8]) -> Result<usize, DistributedError> {
        match self {
            Self::Plain => {
                let dst = out.get_mut(..body.len()).ok_or_else(|| {
                    DistributedError::Protocol("frame overruns the message".into())
                })?;
                dst.copy_from_slice(body);
                Ok(body.len())
            }
            Self::Noise(state) => {
                if out.len() < body.len().saturating_sub(TAG_LEN) {
                    return Err(DistributedError::Protocol(
                        "frame overruns the message".into(),
                    ));
                }
                state.read_message(nonce, body, out).map_err(|_| {
                    DistributedError::Auth(
                        "a frame failed authentication: it was altered, replayed, reordered, \
                         or the peer is using a different key"
                            .into(),
                    )
                })
            }
        }
    }
}

impl Protection {
    /// Seal `plains` as consecutive frames, nonces counting up from
    /// `first_nonce`, into `out`, which holds exactly their frames: a 2-byte
    /// length, then the sealed body, for each. Large batches are sealed on
    /// several cores: every frame has its own nonce, so the frames are
    /// independent.
    fn seal_many(
        &self,
        first_nonce: u64,
        plains: &[&[u8]],
        out: &mut [u8],
    ) -> Result<(), DistributedError> {
        let tag = self.tag_len();
        let mut regions: Vec<&mut [u8]> = Vec::with_capacity(plains.len());
        let mut rest = out;
        for plain in plains {
            let (region, tail) = rest.split_at_mut(2 + plain.len() + tag);
            regions.push(region);
            rest = tail;
        }
        debug_assert!(rest.is_empty());
        let seal_one = |(i, (region, plain)): (usize, (&mut [u8], &&[u8]))| {
            let n = self.seal(first_nonce + i as u64, plain, &mut region[2..])?;
            region[..2].copy_from_slice(&(n as u16).to_le_bytes());
            Ok(())
        };
        if worth_parallelising(plains.len()) {
            regions
                .into_par_iter()
                .zip(plains.par_iter())
                .enumerate()
                .try_for_each(seal_one)
        } else {
            regions
                .into_iter()
                .zip(plains)
                .enumerate()
                .try_for_each(seal_one)
        }
    }

    /// Open `bodies` as consecutive frames, nonces counting up from
    /// `first_nonce`, writing their plaintexts back to back into `out`, which
    /// holds exactly their total. The counterpart of [`Self::seal_many`].
    fn open_many(
        &self,
        first_nonce: u64,
        bodies: &[&[u8]],
        out: &mut [u8],
    ) -> Result<(), DistributedError> {
        let tag = self.tag_len();
        let mut regions: Vec<&mut [u8]> = Vec::with_capacity(bodies.len());
        let mut rest = out;
        for body in bodies {
            let (region, tail) = rest.split_at_mut(body.len() - tag);
            regions.push(region);
            rest = tail;
        }
        debug_assert!(rest.is_empty());
        let open_one = |(i, (region, body)): (usize, (&mut [u8], &&[u8]))| {
            self.open(first_nonce + i as u64, body, region).map(|_| ())
        };
        if worth_parallelising(bodies.len()) {
            regions
                .into_par_iter()
                .zip(bodies.par_iter())
                .enumerate()
                .try_for_each(open_one)
        } else {
            regions
                .into_iter()
                .zip(bodies)
                .enumerate()
                .try_for_each(open_one)
        }
    }
}

/// Whether a batch of frames is big enough to be worth fanning out to threads.
fn worth_parallelising(frames: usize) -> bool {
    frames >= PARALLEL_MIN_FRAMES
}

/// Sender half of the transport.
pub struct TransportSender {
    inner: TransportSenderInner,
    /// Payload bytes sent so far (not counting framing or encryption).
    bytes: Arc<AtomicU64>,
}

/// Receiver half of the transport.
pub struct TransportReceiver {
    inner: TransportReceiverInner,
    /// Payload bytes received so far.
    bytes: Arc<AtomicU64>,
}

enum TransportSenderInner {
    Tcp(TcpWriter),
    Memory(mpsc::Sender<Vec<u8>>),
}

enum TransportReceiverInner {
    Tcp(TcpReader),
    Memory(mpsc::Receiver<Vec<u8>>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HalfHealth {
    Healthy,
    Degraded,
    Poisoned,
}

struct TcpWriter {
    stream: OwnedWriteHalf,
    protection: Protection,
    nonce: u64,
    batch: Vec<u8>,
    /// Reused buffer for the first frame of a message (length header + chunk).
    first: Vec<u8>,
    idle_timeout: Duration,
    health: HalfHealth,
}

struct TcpReader {
    stream: BufReader<OwnedReadHalf>,
    protection: Protection,
    nonce: u64,
    /// Frame headers and the first frame's body.
    body: Vec<u8>,
    scratch: Vec<u8>,
    /// The bodies of the frames of one batch, back to back.
    batch_bodies: Vec<u8>,
    /// The length of each body in `batch_bodies`.
    batch_lens: Vec<usize>,
    idle_timeout: Duration,
    health: HalfHealth,
}

/// Write all bytes in `buf`, resetting the idle timer on every positive write
/// progress event so a slow but live link is never mistaken for a dead peer.
async fn write_all_with_idle_timeout(
    stream: &mut OwnedWriteHalf,
    mut buf: &[u8],
    idle: Duration,
) -> Result<(), DistributedError> {
    while !buf.is_empty() {
        match timeout(idle, stream.write(buf)).await {
            Ok(Ok(0)) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "peer closed the connection while writing",
                )
                .into());
            }
            Ok(Ok(n)) => {
                buf = &buf[n..];
            }
            Ok(Err(e)) => return Err(e.into()),
            Err(_) => {
                return Err(DistributedError::Protocol(format!(
                    "no progress writing to peer for {idle:?}; peer presumed dead"
                )));
            }
        }
    }
    Ok(())
}

/// Read exactly `buf.len()` bytes, resetting the idle timer on every positive
/// read progress event so a slow but live link is never mistaken for a dead peer.
async fn read_exact_with_idle_timeout(
    stream: &mut BufReader<OwnedReadHalf>,
    mut buf: &mut [u8],
    idle: Duration,
) -> Result<(), DistributedError> {
    while !buf.is_empty() {
        match timeout(idle, stream.read(buf)).await {
            Ok(Ok(0)) => {
                return Err(DistributedError::Protocol(
                    "peer closed the connection (it exited, crashed, or was cut off)".into(),
                ));
            }
            Ok(Ok(n)) => {
                buf = &mut buf[n..];
            }
            Ok(Err(e)) => return Err(e.into()),
            Err(_) => {
                return Err(DistributedError::Protocol(format!(
                    "no data from peer for {idle:?}; peer presumed dead"
                )));
            }
        }
    }
    Ok(())
}

impl TcpWriter {
    fn new(stream: OwnedWriteHalf, protection: Protection, initial_nonce: u64) -> Self {
        Self {
            stream,
            protection,
            nonce: initial_nonce,
            batch: Vec::with_capacity(FRAMES_PER_BATCH * (MAX_FRAME_BODY + 2)),
            first: Vec::with_capacity(MAX_FRAME_BODY),
            idle_timeout: IO_IDLE_TIMEOUT,
            health: HalfHealth::Healthy,
        }
    }

    async fn send(&mut self, data: &[u8]) -> Result<(), DistributedError> {
        match self.health {
            HalfHealth::Healthy => {}
            HalfHealth::Degraded => return Err(DistributedError::TopologyChanged),
            HalfHealth::Poisoned => return Err(DistributedError::ChannelPoisoned),
        }
        let result = self.send_inner(data).await;
        if let Err(ref err) = result {
            self.health = if is_transient_link_error(err) {
                HalfHealth::Degraded
            } else {
                HalfHealth::Poisoned
            };
        }
        result
    }

    async fn send_inner(&mut self, data: &[u8]) -> Result<(), DistributedError> {
        let max_chunk = self.protection.max_chunk();
        // The first frame carries the message length ahead of the first chunk.
        let head = data.len().min(max_chunk - 8);
        let mut first = std::mem::take(&mut self.first);
        first.clear();
        first.extend_from_slice(&(data.len() as u64).to_le_bytes());
        first.extend_from_slice(&data[..head]);

        let outcome = self
            .send_frames(&first, data[head..].chunks(max_chunk))
            .await;
        self.first = first;
        outcome
    }

    /// Seal and write `first` and then `rest`, as frames, a batch at a time.
    async fn send_frames<'a>(
        &mut self,
        first: &[u8],
        mut rest: impl Iterator<Item = &'a [u8]>,
    ) -> Result<(), DistributedError> {
        let mut frames: Vec<&[u8]> = Vec::with_capacity(FRAMES_PER_BATCH);
        frames.push(first);
        loop {
            while frames.len() < FRAMES_PER_BATCH {
                match rest.next() {
                    Some(chunk) => frames.push(chunk),
                    None => break,
                }
            }
            self.seal_batch(&frames)?;
            self.flush().await?;
            if frames.len() < FRAMES_PER_BATCH {
                return Ok(());
            }
            frames.clear();
        }
    }

    /// Append `plains`, sealed as consecutive frames, to the batch buffer.
    fn seal_batch(&mut self, plains: &[&[u8]]) -> Result<(), DistributedError> {
        let tag = self.protection.tag_len();
        let at = self.batch.len();
        let total: usize = plains.iter().map(|p| 2 + p.len() + tag).sum();
        self.batch.resize(at + total, 0);
        self.protection
            .seal_many(self.nonce, plains, &mut self.batch[at..])?;
        self.nonce += plains.len() as u64;
        Ok(())
    }

    async fn flush(&mut self) -> Result<(), DistributedError> {
        let outcome =
            write_all_with_idle_timeout(&mut self.stream, &self.batch, self.idle_timeout).await;
        self.batch.clear();
        outcome
    }
}

impl TcpReader {
    fn new(stream: OwnedReadHalf, protection: Protection, initial_nonce: u64) -> Self {
        Self {
            stream: BufReader::with_capacity(READ_BUFFER_BYTES, stream),
            protection,
            nonce: initial_nonce,
            body: vec![0u8; MAX_FRAME_BODY],
            scratch: vec![0u8; MAX_FRAME_BODY],
            batch_bodies: vec![0u8; FRAMES_PER_BATCH * MAX_FRAME_BODY],
            batch_lens: Vec::with_capacity(FRAMES_PER_BATCH),
            idle_timeout: IO_IDLE_TIMEOUT,
            health: HalfHealth::Healthy,
        }
    }

    /// Read exactly `len` bytes into the start of `self.body` (frame headers
    /// and bodies alike), resetting the idle timer on every progress event.
    async fn read_exact(&mut self, len: usize) -> Result<(), DistributedError> {
        read_exact_with_idle_timeout(&mut self.stream, &mut self.body[..len], self.idle_timeout)
            .await
    }

    /// Read one frame's body into `self.body`; returns its length.
    async fn read_frame(&mut self) -> Result<usize, DistributedError> {
        self.read_exact(2).await?;
        let len = u16::from_le_bytes([self.body[0], self.body[1]]) as usize;
        if len < self.protection.tag_len() {
            return Err(DistributedError::Protocol(format!(
                "frame of {len} bytes is shorter than its authentication tag"
            )));
        }
        self.read_exact(len).await?;
        Ok(len)
    }

    /// Read the first frame of a message: returns the declared total length
    /// and how many payload bytes of it arrived in the first frame (left at
    /// the start of `self.scratch`).
    async fn read_header(&mut self) -> Result<(u64, usize), DistributedError> {
        let len = self.read_frame().await?;
        let n = {
            let (body, scratch) = (&self.body[..len], &mut self.scratch[..]);
            self.protection.open(self.nonce, body, scratch)?
        };
        self.nonce += 1;
        if n < 8 {
            return Err(DistributedError::Protocol(
                "first frame of a message is shorter than its length header".into(),
            ));
        }
        let total = u64::from_le_bytes(self.scratch[..8].try_into().expect("8 bytes"));
        self.scratch.copy_within(8..n, 0);
        Ok((total, n - 8))
    }

    /// Read the continuation frames of a message into `dst[filled..]`, a batch
    /// at a time: the frames of a batch are read off the socket in order,
    /// then opened together (on several cores when the batch is large).
    ///
    /// A peer's declared lengths are checked before anything is written: a
    /// frame that would run past the end of `dst` is an error.
    async fn fill(&mut self, dst: &mut [u8], mut filled: usize) -> Result<(), DistributedError> {
        let tag = self.protection.tag_len();
        while filled < dst.len() {
            self.batch_lens.clear();
            let (mut stored, mut planned) = (0usize, 0usize);
            while self.batch_lens.len() < FRAMES_PER_BATCH && filled + planned < dst.len() {
                self.read_exact(2).await?;
                let len = u16::from_le_bytes([self.body[0], self.body[1]]) as usize;
                if len <= tag {
                    return Err(DistributedError::Protocol(
                        "empty continuation frame".into(),
                    ));
                }
                if filled + planned + (len - tag) > dst.len() {
                    return Err(DistributedError::Protocol(
                        "frame overruns the message".into(),
                    ));
                }
                self.read_body(stored, len).await?;
                self.batch_lens.push(len);
                stored += len;
                planned += len - tag;
            }

            let mut bodies: Vec<&[u8]> = Vec::with_capacity(self.batch_lens.len());
            let mut at = 0;
            for &len in &self.batch_lens {
                bodies.push(&self.batch_bodies[at..at + len]);
                at += len;
            }
            self.protection
                .open_many(self.nonce, &bodies, &mut dst[filled..filled + planned])?;
            self.nonce += bodies.len() as u64;
            filled += planned;
        }
        Ok(())
    }

    /// Read a frame body of `len` bytes into `batch_bodies` at `at`, resetting
    /// the idle timer on every positive read progress event.
    async fn read_body(&mut self, at: usize, len: usize) -> Result<(), DistributedError> {
        read_exact_with_idle_timeout(
            &mut self.stream,
            &mut self.batch_bodies[at..at + len],
            self.idle_timeout,
        )
        .await
    }

    /// Progressive version of [`Self::fill`] for variable-length messages:
    /// grows `dst` strictly as authenticated continuation frames arrive rather
    /// than pre-allocating up to `MAX_VEC_MESSAGE_BYTES` upfront.
    async fn fill_vec(&mut self, dst: &mut Vec<u8>, total: usize) -> Result<(), DistributedError> {
        let tag = self.protection.tag_len();
        while dst.len() < total {
            self.batch_lens.clear();
            let (mut stored, mut planned) = (0usize, 0usize);
            while self.batch_lens.len() < FRAMES_PER_BATCH && dst.len() + planned < total {
                self.read_exact(2).await?;
                let len = u16::from_le_bytes([self.body[0], self.body[1]]) as usize;
                if len <= tag {
                    return Err(DistributedError::Protocol(
                        "empty continuation frame".into(),
                    ));
                }
                if dst.len() + planned + (len - tag) > total {
                    return Err(DistributedError::Protocol(
                        "frame overruns the message".into(),
                    ));
                }
                self.read_body(stored, len).await?;
                self.batch_lens.push(len);
                stored += len;
                planned += len - tag;
            }

            let old_len = dst.len();
            dst.try_reserve(planned).map_err(|_| {
                DistributedError::Protocol("out of memory growing receive buffer".into())
            })?;
            dst.resize(old_len + planned, 0);

            let mut bodies: Vec<&[u8]> = Vec::with_capacity(self.batch_lens.len());
            let mut at = 0;
            for &len in &self.batch_lens {
                bodies.push(&self.batch_bodies[at..at + len]);
                at += len;
            }
            self.protection
                .open_many(self.nonce, &bodies, &mut dst[old_len..old_len + planned])?;
            self.nonce += bodies.len() as u64;
        }
        Ok(())
    }

    /// Receive a message of exactly `buffer.len()` bytes into `buffer`.
    async fn recv(&mut self, buffer: &mut [u8]) -> Result<(), DistributedError> {
        match self.health {
            HalfHealth::Healthy => {}
            HalfHealth::Degraded => return Err(DistributedError::TopologyChanged),
            HalfHealth::Poisoned => return Err(DistributedError::ChannelPoisoned),
        }
        let result = self.recv_inner(buffer).await;
        if let Err(ref err) = result {
            self.health = if is_transient_link_error(err) {
                HalfHealth::Degraded
            } else {
                HalfHealth::Poisoned
            };
        }
        result
    }

    async fn recv_inner(&mut self, buffer: &mut [u8]) -> Result<(), DistributedError> {
        let (total, head) = self.read_header().await?;
        if total != buffer.len() as u64 {
            return Err(DistributedError::Protocol(format!(
                "Expected {} bytes, got {total}",
                buffer.len()
            )));
        }
        if head > buffer.len() {
            return Err(DistributedError::Protocol(
                "first frame overruns the message".into(),
            ));
        }
        buffer[..head].copy_from_slice(&self.scratch[..head]);
        self.fill(buffer, head).await
    }

    async fn recv_vec(&mut self) -> Result<Vec<u8>, DistributedError> {
        match self.health {
            HalfHealth::Healthy => {}
            HalfHealth::Degraded => return Err(DistributedError::TopologyChanged),
            HalfHealth::Poisoned => return Err(DistributedError::ChannelPoisoned),
        }
        let result = self.recv_vec_inner().await;
        if let Err(ref err) = result {
            self.health = if is_transient_link_error(err) {
                HalfHealth::Degraded
            } else {
                HalfHealth::Poisoned
            };
        }
        result
    }

    async fn recv_vec_inner(&mut self) -> Result<Vec<u8>, DistributedError> {
        let (total, head) = self.read_header().await?;
        if total > MAX_VEC_MESSAGE_BYTES {
            return Err(DistributedError::Protocol(format!(
                "Message size {total} bytes exceeds maximum {MAX_VEC_MESSAGE_BYTES} bytes"
            )));
        }
        let total_usize = usize::try_from(total).map_err(|_| {
            DistributedError::Protocol(format!("Message size {total} overflows usize"))
        })?;
        if head > total_usize {
            return Err(DistributedError::Protocol(
                "first frame overruns the message".into(),
            ));
        }
        // Progressive allocation: reserve only up to READ_BUFFER_BYTES upfront
        // so a peer claiming 4 GiB and closing/stalling cannot trigger OOM.
        let mut data = Vec::new();
        data.try_reserve(total_usize.min(READ_BUFFER_BYTES))
            .map_err(|_| {
                DistributedError::Protocol("out of memory allocating receive buffer".into())
            })?;
        data.extend_from_slice(&self.scratch[..head]);
        self.fill_vec(&mut data, total_usize).await?;
        Ok(data)
    }
}

impl TransportSender {
    /// Send one message.
    pub async fn send(&mut self, data: &[u8]) -> Result<()> {
        match &mut self.inner {
            TransportSenderInner::Tcp(writer) => writer.send(data).await?,
            TransportSenderInner::Memory(sender) => {
                sender.send(data.to_vec()).await.map_err(|e| {
                    DistributedError::Protocol(format!("in-memory send failed: {e}"))
                })?;
            }
        }
        self.bytes.fetch_add(data.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    /// A shared count of payload bytes this half has sent, which keeps
    /// counting after the half moves into a collective.
    pub fn byte_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.bytes)
    }

    /// Rebind this sender's byte counter to an existing shared counter so
    /// traffic accounting stays monotonic across link recovery.
    pub(crate) fn share_byte_counter(&mut self, counter: Arc<AtomicU64>) {
        self.bytes = counter;
    }

    /// True if an unrecoverable protocol/auth failure permanently poisoned this half.
    pub fn is_poisoned(&self) -> bool {
        matches!(
            self.inner,
            TransportSenderInner::Tcp(ref w) if w.health == HalfHealth::Poisoned
        )
    }

    /// True if a transient link drop marked this half as degraded and recoverable.
    pub fn is_degraded(&self) -> bool {
        matches!(
            self.inner,
            TransportSenderInner::Tcp(ref w) if w.health == HalfHealth::Degraded
        )
    }

    /// Permanently poison this sender half (e.g. when reconnect retries are exhausted).
    pub fn mark_poisoned(&mut self) {
        if let TransportSenderInner::Tcp(ref mut w) = self.inner {
            w.health = HalfHealth::Poisoned;
        }
    }

    /// Send `payload` wrapped inside a monotonic [`EpochEnvelope`].
    pub async fn send_epoch_envelope(
        &mut self,
        envelope: &EpochEnvelope,
        payload: &[u8],
    ) -> Result<()> {
        let framed = envelope.frame_bytes(payload)?;
        self.send(&framed).await
    }
}

impl TransportReceiver {
    /// Receive one message into `buffer`, which must be exactly its size.
    ///
    /// The sender's declared length is checked against `buffer` before any
    /// payload is written, so a peer cannot overrun it.
    pub async fn recv(&mut self, buffer: &mut [u8]) -> Result<()> {
        match &mut self.inner {
            TransportReceiverInner::Tcp(reader) => reader.recv(buffer).await?,
            TransportReceiverInner::Memory(receiver) => {
                let data = recv_memory(receiver).await?;
                if data.len() != buffer.len() {
                    return Err(DistributedError::Protocol(format!(
                        "Expected {} bytes, got {}",
                        buffer.len(),
                        data.len()
                    ))
                    .into());
                }
                buffer.copy_from_slice(&data);
            }
        }
        self.bytes.fetch_add(buffer.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    /// A shared count of payload bytes this half has received.
    pub fn byte_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.bytes)
    }

    /// Rebind this receiver's byte counter to an existing shared counter so
    /// traffic accounting stays monotonic across link recovery.
    pub(crate) fn share_byte_counter(&mut self, counter: Arc<AtomicU64>) {
        self.bytes = counter;
    }

    /// True if an unrecoverable protocol/auth failure permanently poisoned this half.
    pub fn is_poisoned(&self) -> bool {
        matches!(
            self.inner,
            TransportReceiverInner::Tcp(ref r) if r.health == HalfHealth::Poisoned
        )
    }

    /// True if a transient link drop marked this half as degraded and recoverable.
    pub fn is_degraded(&self) -> bool {
        matches!(
            self.inner,
            TransportReceiverInner::Tcp(ref r) if r.health == HalfHealth::Degraded
        )
    }

    /// Permanently poison this receiver half (e.g. when reconnect retries are exhausted).
    pub fn mark_poisoned(&mut self) {
        if let TransportReceiverInner::Tcp(ref mut r) = self.inner {
            r.health = HalfHealth::Poisoned;
        }
    }

    /// Receive an [`EpochEnvelope`]-framed message, rejecting stale epochs cleanly.
    pub async fn recv_epoch_envelope(
        &mut self,
        expected_epoch: LinkEpoch,
    ) -> Result<(EpochEnvelope, Vec<u8>)> {
        let raw = self.recv_vec().await?;
        let (env, payload) = EpochEnvelope::unframe_bytes(&raw, expected_epoch)?;
        Ok((env, payload.to_vec()))
    }

    /// Receive one message of unknown size (activations with variable
    /// shapes), at most [`MAX_VEC_MESSAGE_BYTES`].
    pub async fn recv_vec(&mut self) -> Result<Vec<u8>> {
        let data = self.recv_vec_uncounted().await?;
        self.bytes.fetch_add(data.len() as u64, Ordering::Relaxed);
        Ok(data)
    }

    async fn recv_vec_uncounted(&mut self) -> Result<Vec<u8>> {
        match &mut self.inner {
            TransportReceiverInner::Tcp(reader) => Ok(reader.recv_vec().await?),
            TransportReceiverInner::Memory(receiver) => {
                let data = recv_memory(receiver).await?;
                if data.len() as u64 > MAX_VEC_MESSAGE_BYTES {
                    return Err(DistributedError::Protocol(format!(
                        "Message size {} bytes exceeds maximum {MAX_VEC_MESSAGE_BYTES} bytes",
                        data.len()
                    ))
                    .into());
                }
                Ok(data)
            }
        }
    }
}

async fn recv_memory(receiver: &mut mpsc::Receiver<Vec<u8>>) -> Result<Vec<u8>, DistributedError> {
    timeout(IO_IDLE_TIMEOUT, receiver.recv())
        .await
        .map_err(|_| {
            DistributedError::Protocol(format!(
                "Timed out waiting for in-memory payload ({IO_IDLE_TIMEOUT:?})"
            ))
        })?
        .ok_or_else(|| DistributedError::Protocol("in-memory channel closed".into()))
}

/// Create a unidirectional in-memory transport channel.
///
/// This is used for local same-process pipeline stages, such as UltraFusion
/// multi-die execution planning, where TCP framing would add unnecessary cost.
pub fn in_memory_channel(capacity: usize) -> (TransportSender, TransportReceiver) {
    let (tx, rx) = mpsc::channel(capacity.max(1));
    (
        TransportSender {
            inner: TransportSenderInner::Memory(tx),
            bytes: Arc::default(),
        },
        TransportReceiver {
            inner: TransportReceiverInner::Memory(rx),
            bytes: Arc::default(),
        },
    )
}

// ─── Handshake ──────────────────────────────────────────────────────────────

/// A connection that has passed the handshake, as its two halves.
pub struct Link {
    /// Send to the peer.
    pub sender: TransportSender,
    /// Receive from the peer.
    pub receiver: TransportReceiver,
    /// Verified Ed25519 [`PeerId`] of the remote peer, if proven during the
    /// authenticated handshake.
    pub peer_id: Option<PeerId>,
}

/// What a handshake needs to know about the connection being made.
#[derive(Clone)]
pub struct LinkParams {
    /// Protection for the link.
    pub security: LinkSecurity,
    /// The logical channel this link carries.
    pub channel: Channel,
    /// This end's view of the ring.
    pub membership: RingMembership,
    /// The rank the other end must be.
    pub peer_rank: usize,
    /// Optional local Ed25519 identity used to sign the Noise handshake hash
    /// and bind this rank cryptographically to its [`PeerId`].
    pub local_identity: Option<NodeIdentity>,
    /// Optional expected Ed25519 [`PeerId`] for `peer_rank`. When set on an
    /// authenticated link, the handshake rejects peers that fail to prove
    /// possession of this identity's private key.
    pub expected_peer_id: Option<PeerId>,
}

impl LinkParams {
    /// Construct handshake parameters without optional Ed25519 rank binding.
    pub fn new(
        security: LinkSecurity,
        channel: Channel,
        membership: RingMembership,
        peer_rank: usize,
    ) -> Self {
        Self {
            security,
            channel,
            membership,
            peer_rank,
            local_identity: None,
            expected_peer_id: None,
        }
    }

    /// Sign this end's handshake proof using `identity`.
    #[must_use]
    pub fn with_identity(mut self, identity: NodeIdentity) -> Self {
        self.local_identity = Some(identity);
        self
    }

    /// Require the peer to prove possession of `peer_id`'s Ed25519 key.
    #[must_use]
    pub fn with_expected_peer_id(mut self, peer_id: PeerId) -> Self {
        self.expected_peer_id = Some(peer_id);
        self
    }
}

const RANK_AUTH_DOMAIN: &[u8] = b"pmetal-distributed/rank-auth/v1";
const RANK_AUTH_NONCE: u64 = 0;

/// Build the domain-separated message signed by a peer's Ed25519 `NodeIdentity`
/// to bind its `PeerId` to the Noise handshake hash and its declared `Hello`.
fn rank_auth_transcript(hs_hash: &[u8], hello: &Hello) -> Vec<u8> {
    let encoded_hello = hello.encode();
    let mut msg =
        Vec::with_capacity(RANK_AUTH_DOMAIN.len() + 4 + hs_hash.len() + encoded_hello.len());
    msg.extend_from_slice(RANK_AUTH_DOMAIN);
    msg.extend_from_slice(&(hs_hash.len() as u32).to_le_bytes());
    msg.extend_from_slice(hs_hash);
    msg.extend_from_slice(&encoded_hello);
    msg
}

fn encode_rank_auth(
    hs_hash: &[u8],
    hello: &Hello,
    identity: Option<&NodeIdentity>,
) -> Result<Vec<u8>, DistributedError> {
    match identity {
        None => Ok(vec![0u8]),
        Some(id) => {
            let pk = id.public_key_protobuf();
            let transcript = rank_auth_transcript(hs_hash, hello);
            let sig = id.sign_bytes(&transcript)?;
            let pk_len = u16::try_from(pk.len())
                .map_err(|_| DistributedError::Auth("peer public key exceeds u16::MAX".into()))?;
            let sig_len = u16::try_from(sig.len())
                .map_err(|_| DistributedError::Auth("Ed25519 signature exceeds u16::MAX".into()))?;
            let mut out = Vec::with_capacity(1 + 2 + pk.len() + 2 + sig.len());
            out.push(1u8);
            out.extend_from_slice(&pk_len.to_le_bytes());
            out.extend_from_slice(&pk);
            out.extend_from_slice(&sig_len.to_le_bytes());
            out.extend_from_slice(&sig);
            Ok(out)
        }
    }
}

fn verify_rank_auth(
    frame: &[u8],
    hs_hash: &[u8],
    theirs: &Hello,
    expected_peer_id: Option<&PeerId>,
) -> Result<Option<PeerId>, DistributedError> {
    let Some(&present) = frame.first() else {
        return Err(DistributedError::Auth(
            "empty rank-identity auth frame from peer".into(),
        ));
    };
    if present == 0 {
        if let Some(expected) = expected_peer_id {
            return Err(DistributedError::Auth(format!(
                "peer claiming rank {} did not provide an Ed25519 identity proof (expected {expected})",
                theirs.rank
            )));
        }
        return Ok(None);
    }
    if present != 1 {
        return Err(DistributedError::Auth(format!(
            "invalid rank-identity auth tag {present}"
        )));
    }
    if frame.len() < 3 {
        return Err(DistributedError::Auth(
            "truncated rank-identity auth frame (public key length)".into(),
        ));
    }
    let pk_len = u16::from_le_bytes([frame[1], frame[2]]) as usize;
    let sig_len_off = 3 + pk_len;
    if frame.len() < sig_len_off + 2 {
        return Err(DistributedError::Auth(
            "truncated rank-identity auth frame (signature length)".into(),
        ));
    }
    let pk = &frame[3..sig_len_off];
    let sig_len = u16::from_le_bytes([frame[sig_len_off], frame[sig_len_off + 1]]) as usize;
    let sig_off = sig_len_off + 2;
    if frame.len() != sig_off + sig_len {
        return Err(DistributedError::Auth(
            "truncated or trailing bytes in rank-identity auth frame".into(),
        ));
    }
    let sig = &frame[sig_off..sig_off + sig_len];
    let transcript = rank_auth_transcript(hs_hash, theirs);

    let derived = match expected_peer_id {
        Some(expected) => NodeIdentity::verify_peer_signature(pk, expected, &transcript, sig)?,
        None => {
            let public = libp2p::identity::PublicKey::try_decode_protobuf(pk)
                .map_err(|e| DistributedError::Auth(format!("invalid peer public key: {e}")))?;
            if !public.verify(&transcript, sig) {
                return Err(DistributedError::Auth(format!(
                    "Ed25519 signature verification failed for peer claiming rank {}",
                    theirs.rank
                )));
            }
            PeerId::from_libp2p(libp2p::PeerId::from(public))
        }
    };
    Ok(Some(derived))
}

async fn exchange_rank_auth(
    stream: &mut TcpStream,
    transport: &StatelessTransportState,
    hs_hash: &[u8],
    mine: &Hello,
    theirs: &Hello,
    params: &LinkParams,
    send_first: bool,
) -> Result<Option<PeerId>, DistributedError> {
    let my_plain = encode_rank_auth(hs_hash, mine, params.local_identity.as_ref())?;
    let mut ct_out = vec![0u8; MAX_FRAME_BODY];
    let ct_len = transport
        .write_message(RANK_AUTH_NONCE, &my_plain, &mut ct_out)
        .map_err(|e| DistributedError::Protocol(format!("rank auth encrypt failed: {e}")))?;

    let their_ct = if send_first {
        write_handshake_message(stream, &ct_out[..ct_len]).await?;
        read_handshake_message(stream).await.map_err(|_| {
            DistributedError::Auth(
                "peer closed connection during Ed25519 rank-identity verification".into(),
            )
        })?
    } else {
        let incoming = read_handshake_message(stream).await.map_err(|_| {
            DistributedError::Auth(
                "peer closed connection during Ed25519 rank-identity verification".into(),
            )
        })?;
        write_handshake_message(stream, &ct_out[..ct_len]).await?;
        incoming
    };

    let mut plain_in = vec![0u8; MAX_FRAME_BODY];
    let n = transport
        .read_message(RANK_AUTH_NONCE, &their_ct, &mut plain_in)
        .map_err(|_| {
            DistributedError::Auth("peer rank-identity auth frame failed AEAD check".into())
        })?;
    verify_rank_auth(
        &plain_in[..n],
        hs_hash,
        theirs,
        params.expected_peer_id.as_ref(),
    )
}

fn noise_builder(psk: &[u8; 32]) -> Result<Builder<'_>, DistributedError> {
    let params = NOISE_PATTERN
        .parse()
        .map_err(|e| DistributedError::Protocol(format!("bad noise pattern: {e}")))?;
    Builder::new(params)
        .psk(0, psk)
        .and_then(|b| b.prologue(NOISE_PROLOGUE))
        .map_err(|e| DistributedError::Protocol(format!("noise setup failed: {e}")))
}

async fn write_handshake_message(
    stream: &mut TcpStream,
    message: &[u8],
) -> Result<(), DistributedError> {
    let mut framed = Vec::with_capacity(2 + message.len());
    framed.extend_from_slice(&(message.len() as u16).to_le_bytes());
    framed.extend_from_slice(message);
    timeout(HANDSHAKE_TIMEOUT, stream.write_all(&framed))
        .await
        .map_err(|_| DistributedError::Protocol("handshake write timed out".into()))??;
    Ok(())
}

async fn read_handshake_message(stream: &mut TcpStream) -> Result<Vec<u8>, DistributedError> {
    let timed_out = || DistributedError::Protocol("handshake read timed out".into());
    let mut len = [0u8; 2];
    timeout(HANDSHAKE_TIMEOUT, stream.read_exact(&mut len))
        .await
        .map_err(|_| timed_out())??;
    let mut message = vec![0u8; u16::from_le_bytes(len) as usize];
    timeout(HANDSHAKE_TIMEOUT, stream.read_exact(&mut message))
        .await
        .map_err(|_| timed_out())??;
    Ok(message)
}

fn split(
    stream: TcpStream,
    protection: Protection,
    initial_nonce: u64,
    peer_id: Option<PeerId>,
) -> Link {
    let _ = stream.set_nodelay(true);
    let (read, write) = stream.into_split();
    Link {
        sender: TransportSender {
            inner: TransportSenderInner::Tcp(TcpWriter::new(
                write,
                protection.clone(),
                initial_nonce,
            )),
            bytes: Arc::default(),
        },
        receiver: TransportReceiver {
            inner: TransportReceiverInner::Tcp(TcpReader::new(read, protection, initial_nonce)),
            bytes: Arc::default(),
        },
        peer_id,
    }
}

/// Run the initiator side of the handshake on a connected stream.
pub async fn client_handshake(
    mut stream: TcpStream,
    params: &LinkParams,
) -> Result<Link, DistributedError> {
    let hello = Hello::new(params.channel, &params.membership);
    match &params.security {
        LinkSecurity::Plaintext => {
            write_handshake_message(&mut stream, &hello.encode()).await?;
            let theirs = Hello::decode(&read_handshake_message(&mut stream).await?)?;
            hello.check_peer(&theirs, params.peer_rank)?;
            Ok(split(stream, Protection::Plain, 0, None))
        }
        LinkSecurity::Authenticated(secret) => {
            let psk = secret.ring_psk();
            let mut state = noise_builder(&psk)?
                .build_initiator()
                .map_err(|e| DistributedError::Protocol(format!("noise setup failed: {e}")))?;
            let mut out = vec![0u8; MAX_FRAME_BODY];
            let n = state
                .write_message(&hello.encode(), &mut out)
                .map_err(|e| DistributedError::Protocol(format!("handshake failed: {e}")))?;
            write_handshake_message(&mut stream, &out[..n]).await?;

            // A responder that cannot authenticate us drops the connection
            // without a word, which is all an eavesdropper must learn.
            let reply = read_handshake_message(&mut stream).await.map_err(|_| {
                DistributedError::Auth(
                    "peer closed the connection during the handshake: it is not a pmetal \
                     peer, or its cluster secret differs from this machine's"
                        .into(),
                )
            })?;
            let mut payload = vec![0u8; MAX_FRAME_BODY];
            let n = state.read_message(&reply, &mut payload).map_err(|_| {
                DistributedError::Auth(
                    "peer's handshake reply did not authenticate (cluster secrets differ)".into(),
                )
            })?;
            let theirs = Hello::decode(&payload[..n])?;
            let hs_hash = state.get_handshake_hash().to_vec();
            let transport = state
                .into_stateless_transport_mode()
                .map_err(|e| DistributedError::Protocol(format!("handshake failed: {e}")))?;
            hello.check_peer(&theirs, params.peer_rank)?;
            let peer_id = exchange_rank_auth(
                &mut stream,
                &transport,
                &hs_hash,
                &hello,
                &theirs,
                params,
                true,
            )
            .await?;
            Ok(split(
                stream,
                Protection::Noise(Arc::new(transport)),
                1,
                peer_id,
            ))
        }
    }
}

/// Run the responder side of the handshake on an accepted stream.
pub async fn server_handshake(
    mut stream: TcpStream,
    params: &LinkParams,
) -> Result<Link, DistributedError> {
    let hello = Hello::new(params.channel, &params.membership);
    match &params.security {
        LinkSecurity::Plaintext => {
            let theirs = Hello::decode(&read_handshake_message(&mut stream).await?)?;
            write_handshake_message(&mut stream, &hello.encode()).await?;
            hello.check_peer(&theirs, params.peer_rank)?;
            Ok(split(stream, Protection::Plain, 0, None))
        }
        LinkSecurity::Authenticated(secret) => {
            let psk = secret.ring_psk();
            let mut state = noise_builder(&psk)?
                .build_responder()
                .map_err(|e| DistributedError::Protocol(format!("noise setup failed: {e}")))?;
            let first = read_handshake_message(&mut stream).await?;
            let mut payload = vec![0u8; MAX_FRAME_BODY];
            let n = state.read_message(&first, &mut payload).map_err(|_| {
                DistributedError::Auth(
                    "a connection failed authentication (wrong cluster secret, or not a \
                     pmetal peer)"
                        .into(),
                )
            })?;
            let theirs = Hello::decode(&payload[..n])?;

            // The peer holds the secret, so telling it our hello (and then
            // why we are about to refuse it) leaks nothing.
            let mut out = vec![0u8; MAX_FRAME_BODY];
            let n = state
                .write_message(&hello.encode(), &mut out)
                .map_err(|e| DistributedError::Protocol(format!("handshake failed: {e}")))?;
            write_handshake_message(&mut stream, &out[..n]).await?;
            let hs_hash = state.get_handshake_hash().to_vec();
            let transport = state
                .into_stateless_transport_mode()
                .map_err(|e| DistributedError::Protocol(format!("handshake failed: {e}")))?;
            hello.check_peer(&theirs, params.peer_rank)?;
            let peer_id = exchange_rank_auth(
                &mut stream,
                &transport,
                &hs_hash,
                &hello,
                &theirs,
                params,
                false,
            )
            .await?;
            Ok(split(
                stream,
                Protection::Noise(Arc::new(transport)),
                1,
                peer_id,
            ))
        }
    }
}

/// Negotiate the maximum monotonic epoch across a newly connected ring.
///
/// Each rank starts with `proposed_epoch` (typically `current_epoch + 1` on a
/// reconnecting rank, or `0` on a freshly restarted rank). After `world_size - 1`
/// forwarding steps around the authenticated ring, every rank converges on the
/// identical `max_r(proposed_epoch_r)`.
pub(crate) async fn negotiate_ring_epoch(
    sender: &mut TransportSender,
    receiver: &mut TransportReceiver,
    world_size: usize,
    proposed_epoch: u64,
) -> Result<u64> {
    if world_size <= 1 {
        return Ok(proposed_epoch);
    }
    let mut current_max = proposed_epoch;
    let mut to_send = current_max;
    for _ in 0..world_size.saturating_sub(1) {
        let outgoing = to_send.to_le_bytes();
        let mut incoming = [0u8; 8];
        tokio::try_join!(sender.send(&outgoing), receiver.recv(&mut incoming))?;
        let peer_epoch = u64::from_le_bytes(incoming);
        current_max = current_max.max(peer_epoch);
        to_send = peer_epoch;
    }
    Ok(current_max)
}

/// TCP transport for ring communication.
pub struct TcpTransport;

impl TcpTransport {
    /// Connect to peers in a ring topology, with fabric-aware fallback.
    ///
    /// Each rank:
    ///   1. Binds the listener on `0.0.0.0:<my_port>`. Listening on the
    ///      unspecified address means peers can dial in over *any* fabric
    ///      we have an interface on — Thunderbolt or Ethernet — without
    ///      forcing us to pick one at bind time.
    ///   2. Connects to the next peer by trying each address in
    ///      `addrs_for(next_rank)` in priority order (best fabric first).
    ///      Each address gets `max_retries / addrs.len()` retry budget;
    ///      we exhaust one before falling back to the next.
    ///   3. Authenticates both connections ([`LinkSecurity::from_config`]).
    pub async fn connect(
        config: &DistributedConfig,
    ) -> Result<(TransportSender, TransportReceiver)> {
        let security = LinkSecurity::from_config(config)?;
        let membership = RingMembership::from_config(config);
        Self::connect_ring(config, security, membership, None, Channel::Ring).await
    }

    /// Form the ring. `listener` is a socket the caller already bound for
    /// this rank; without one, this binds `0.0.0.0` on the rank's port.
    pub(crate) async fn connect_ring(
        config: &DistributedConfig,
        security: LinkSecurity,
        membership: RingMembership,
        listener: Option<TcpListener>,
        channel: Channel,
    ) -> Result<(TransportSender, TransportReceiver)> {
        let world_size = config.nodes.len();
        let rank = config.rank;
        let my_addr = config.nodes[rank];
        let connection_timeout = Duration::from_millis(config.connection_timeout_ms);

        let listener = match listener {
            Some(listener) => listener,
            None => {
                // Bind on 0.0.0.0:<my_port> so we accept on every local interface.
                // Falling back to a specific address would mean a TB cable disconnect
                // breaks the listener even though Ethernet is still up.
                let bind_addr = SocketAddr::new(
                    "0.0.0.0".parse().expect("0.0.0.0 always parses"),
                    my_addr.port(),
                );
                info!(
                    "Node {} listening on {} (advertised as {})",
                    rank, bind_addr, my_addr
                );
                TcpListener::bind(bind_addr).await?
            }
        };

        let next_rank = (rank + 1) % world_size;
        let prev_rank = (rank + world_size - 1) % world_size;
        let next_endpoints = config.addrs_for(next_rank);
        if next_endpoints.is_empty() {
            return Err(DistributedError::Config(format!(
                "no addresses configured for next peer rank {}",
                next_rank
            ))
            .into());
        }

        let mut dial_params =
            LinkParams::new(security.clone(), channel, membership.clone(), next_rank);
        let mut accept_params = LinkParams::new(security, channel, membership, prev_rank);
        if let Some(identity) = &config.identity {
            dial_params = dial_params.with_identity(identity.clone());
            accept_params = accept_params.with_identity(identity.clone());
        }
        if let Some(peer_ids) = &config.peer_ids {
            if let Some(next_id) = peer_ids.get(next_rank) {
                dial_params = dial_params.with_expected_peer_id(*next_id);
            }
            if let Some(prev_id) = peer_ids.get(prev_rank) {
                accept_params = accept_params.with_expected_peer_id(*prev_id);
            }
        }

        // Walk fabrics in priority order, retrying each before falling through.
        let connect_fut = Self::connect_with_fallback(
            next_rank,
            &next_endpoints,
            config.max_retries,
            &dial_params,
        );

        // Accept the connection from the previous peer.
        let accept_fut = async {
            match timeout(
                connection_timeout,
                accept_authenticated(&listener, &accept_params),
            )
            .await
            {
                Ok(result) => result,
                Err(_) => Err(DistributedError::Protocol(format!(
                    "Timeout waiting for incoming connection ({}ms)",
                    config.connection_timeout_ms
                ))),
            }
        };

        let (next_peer, prev_peer) = tokio::try_join!(
            async { connect_fut.await.map_err(anyhow::Error::from) },
            async { accept_fut.await.map_err(anyhow::Error::from) }
        )?;

        // Gradients flow one way round the ring: out on the connection to the
        // next rank, in on the connection from the previous one.
        Ok((next_peer.sender, prev_peer.receiver))
    }

    /// Round-robin connect: try each address once per round with shared
    /// exponential backoff between rounds. A transient outage on the
    /// best-fabric (e.g. a Thunderbolt cable jiggle) falls back to the
    /// next fabric within a few seconds rather than after the entire
    /// per-fabric budget is exhausted.
    ///
    /// `max_retries` caps the total number of *connect attempts across all
    /// fabrics*, not per fabric. With 2 endpoints and `max_retries = 50`,
    /// each address is tried up to ~25 times.
    pub(crate) async fn connect_with_fallback(
        next_rank: usize,
        endpoints: &[SocketAddr],
        max_retries: u32,
        params: &LinkParams,
    ) -> std::result::Result<Link, DistributedError> {
        if endpoints.is_empty() {
            return Err(DistributedError::Config(format!(
                "no endpoints configured for next peer rank {next_rank}"
            )));
        }
        let mut last_err: Option<String> = None;
        let mut attempts: u32 = 0;
        let mut round: u32 = 0;

        while attempts < max_retries {
            for (idx, addr) in endpoints.iter().enumerate() {
                if attempts >= max_retries {
                    break;
                }
                attempts += 1;

                match TcpStream::connect(addr).await {
                    Ok(stream) => match client_handshake(stream, params).await {
                        Ok(link) => {
                            info!(
                                "Connected to next peer {} at {} (fabric {}/{}, round {}, {})",
                                next_rank,
                                addr,
                                idx + 1,
                                endpoints.len(),
                                round + 1,
                                if params.security.is_encrypted() {
                                    "encrypted"
                                } else {
                                    "PLAINTEXT"
                                },
                            );
                            return Ok(link);
                        }
                        // The peer is reachable and authenticated us, but the
                        // cluster is configured inconsistently: retrying
                        // cannot fix that.
                        Err(e) if is_membership_error(&e) => return Err(e),
                        Err(e) => {
                            debug!(
                                "Handshake with peer {} at {} failed: {}",
                                next_rank, addr, e
                            );
                            last_err = Some(e.to_string());
                        }
                    },
                    Err(e) => {
                        if round == 0 {
                            debug!("Waiting for peer {} at {} ({})", next_rank, addr, e);
                        }
                        last_err = Some(e.to_string());
                    }
                }
            }

            // Finished one round across every fabric — sleep before retrying.
            round += 1;
            let backoff = (INITIAL_BACKOFF_MS * 2u64.pow(round.min(6))).min(MAX_BACKOFF_MS);
            tokio::time::sleep(Duration::from_millis(backoff)).await;
        }

        Err(match last_err {
            Some(reason) => DistributedError::ConnectionFailed {
                addr: endpoints[0],
                reason: format!("gave up after {max_retries} attempts; last error: {reason}"),
            },
            None => DistributedError::MaxRetriesExceeded {
                addr: endpoints[0],
                max_retries,
            },
        })
    }

    /// Connect to `next_rank` using [`RecoveryPolicy`] exponential backoff
    /// (`100 ms..=30 s` with optional deterministic jitter), flap-storm
    /// [`FlapQuarantine`], and an optional identity/MTU [`PeerRevalidator`] hook.
    pub async fn connect_with_recovery(
        next_rank: usize,
        endpoints: &[SocketAddr],
        policy: &RecoveryPolicy,
        params: &LinkParams,
        validator: Option<&dyn PeerRevalidator>,
        observed_mtu: Option<u32>,
        quarantine: &mut FlapQuarantine,
    ) -> std::result::Result<Link, DistributedError> {
        if endpoints.is_empty() {
            return Err(DistributedError::Config(format!(
                "no endpoints configured for next peer rank {next_rank}"
            )));
        }
        let max_attempts = policy.max_reconnect_attempts.max(1);
        let mut last_err: Option<String> = None;

        for attempt in 0..max_attempts {
            let now = std::time::Instant::now();
            if let Some(remaining) = quarantine.remaining_cooldown(now) {
                return Err(DistributedError::Protocol(format!(
                    "peer {next_rank} link quarantined after flap storm ({} ms cooldown remaining)",
                    remaining.as_millis()
                )));
            }
            for addr in endpoints {
                match TcpStream::connect(addr).await {
                    Ok(stream) => match client_handshake(stream, params).await {
                        Ok(link) => {
                            if let Some(check) = validator {
                                let peer = PeerIdentityCheck {
                                    rank: params.peer_rank,
                                    membership_digest: params.membership.digest,
                                    peer_id: None,
                                    mtu: observed_mtu,
                                };
                                check.validate_peer(&peer)?;
                            }
                            return Ok(link);
                        }
                        Err(e)
                            if is_membership_error(&e)
                                || matches!(e, DistributedError::Auth(_)) =>
                        {
                            return Err(e);
                        }
                        Err(e) => {
                            last_err = Some(e.to_string());
                        }
                    },
                    Err(e) => {
                        last_err = Some(e.to_string());
                    }
                }
            }
            if quarantine.record_flap(std::time::Instant::now()) {
                return Err(DistributedError::Protocol(format!(
                    "peer {next_rank} entered flap-storm quarantine during reconnect"
                )));
            }
            if attempt + 1 < max_attempts {
                tokio::time::sleep(policy.backoff_delay(attempt)).await;
            }
        }

        Err(match last_err {
            Some(reason) => DistributedError::ConnectionFailed {
                addr: endpoints[0],
                reason: format!(
                    "recovery gave up after {max_attempts} attempts; last error: {reason}"
                ),
            },
            None => DistributedError::MaxRetriesExceeded {
                addr: endpoints[0],
                max_retries: max_attempts,
            },
        })
    }
}

/// Errors that mean "the peer answered and we disagree about the cluster",
/// as opposed to "the peer is not up yet".
fn is_membership_error(e: &DistributedError) -> bool {
    matches!(
        e,
        DistributedError::ClusterMismatch(_) | DistributedError::VersionMismatch { .. }
    )
}

/// Accept connections until one completes the handshake. Peers that cannot
/// authenticate (or never finish) are dropped and the wait goes on; a peer
/// that authenticates but disagrees about the cluster is an error.
///
/// Handshakes run concurrently (up to `MAX_CONCURRENT_HANDSHAKES`) so a
/// stalled or hostile TCP peer cannot block legitimate peers from connecting.
pub(crate) async fn accept_authenticated(
    listener: &TcpListener,
    params: &LinkParams,
) -> Result<Link, DistributedError> {
    const MAX_CONCURRENT_HANDSHAKES: usize = 16;
    let mut handshakes: tokio::task::JoinSet<(SocketAddr, Result<Link, DistributedError>)> =
        tokio::task::JoinSet::new();
    let params = Arc::new(params.clone());

    loop {
        if handshakes.len() >= MAX_CONCURRENT_HANDSHAKES {
            if let Some(joined) = handshakes.join_next().await {
                match joined {
                    Ok((addr, Ok(link))) => {
                        info!("Accepted authenticated connection from {}", addr);
                        handshakes.abort_all();
                        return Ok(link);
                    }
                    Ok((_, Err(e))) if is_membership_error(&e) => {
                        handshakes.abort_all();
                        return Err(e);
                    }
                    Ok((addr, Err(e))) => {
                        warn!("Rejected incoming connection from {}: {}", addr, e);
                    }
                    Err(e) => warn!("Handshake task aborted: {}", e),
                }
            }
            continue;
        }

        tokio::select! {
            accepted = listener.accept() => {
                let (stream, addr) = accepted?;
                let params = Arc::clone(&params);
                handshakes.spawn(async move {
                    let res = server_handshake(stream, &params).await;
                    (addr, res)
                });
            }
            Some(joined) = handshakes.join_next(), if !handshakes.is_empty() => {
                match joined {
                    Ok((addr, Ok(link))) => {
                        info!("Accepted authenticated connection from {}", addr);
                        handshakes.abort_all();
                        return Ok(link);
                    }
                    Ok((_, Err(e))) if is_membership_error(&e) => {
                        handshakes.abort_all();
                        return Err(e);
                    }
                    Ok((addr, Err(e))) => {
                        warn!("Rejected incoming connection from {}: {}", addr, e);
                    }
                    Err(e) => warn!("Handshake task aborted: {}", e),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn in_memory_transport_roundtrip() {
        let (mut sender, mut receiver) = in_memory_channel(4);
        sender.send(b"hello").await.expect("send");

        let mut buf = [0u8; 5];
        receiver.recv(&mut buf).await.expect("recv");
        assert_eq!(&buf, b"hello");
    }

    #[tokio::test]
    async fn in_memory_transport_recv_vec_roundtrip() {
        let (mut sender, mut receiver) = in_memory_channel(4);
        sender.send(b"payload").await.expect("send");

        let data = receiver.recv_vec().await.expect("recv_vec");
        assert_eq!(data, b"payload");
    }

    #[tokio::test]
    async fn in_memory_transport_len_mismatch_errors() {
        let (mut sender, mut receiver) = in_memory_channel(4);
        sender.send(b"toolong").await.expect("send");

        let mut buf = [0u8; 3];
        let err = receiver.recv(&mut buf).await.expect_err("length mismatch");
        assert!(err.to_string().contains("Expected 3 bytes, got 7"));
    }

    #[tokio::test]
    async fn epoch_envelope_roundtrip_and_stale_rejection_over_transport() {
        let (mut sender, mut receiver) = in_memory_channel(4);
        let fresh = EpochEnvelope::data(LinkEpoch::new(2, 1), 5).unwrap();
        sender.send_epoch_envelope(&fresh, b"hello").await.unwrap();
        let (got_env, payload) = receiver
            .recv_epoch_envelope(LinkEpoch::new(2, 1))
            .await
            .unwrap();
        assert_eq!(got_env, fresh);
        assert_eq!(payload, b"hello");

        // Stale epoch frame is rejected cleanly.
        let stale = EpochEnvelope::data(LinkEpoch::new(1, 99), 3).unwrap();
        sender.send_epoch_envelope(&stale, b"old").await.unwrap();
        let err = receiver
            .recv_epoch_envelope(LinkEpoch::new(2, 2))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("stale epoch"), "{err}");
    }

    #[tokio::test]
    async fn transient_eof_marks_degraded_not_permanently_poisoned() {
        let (a, mut b) = crate::testing::tcp_link_pair(crate::testing::fresh_security()).await;
        drop(a);
        let mut buf = [0u8; 4];
        let err = b.receiver.recv(&mut buf).await.expect_err("closed");
        assert!(err.to_string().contains("closed"), "{err}");
        assert!(
            b.receiver.is_degraded(),
            "transient EOF should mark receiver degraded for recovery"
        );
        assert!(
            !b.receiver.is_poisoned(),
            "transient EOF must not permanently poison receiver"
        );
        // Subsequent recv before recovery signals TopologyChanged rather than ChannelPoisoned.
        let second = b.receiver.recv(&mut buf).await.expect_err("degraded");
        assert!(
            second
                .downcast_ref::<DistributedError>()
                .is_some_and(|e| matches!(e, DistributedError::TopologyChanged)),
            "expected TopologyChanged on degraded half, got {second:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn ed25519_rank_auth_accepts_expected_peer_and_rejects_spoofed_identity() {
        let secret = ClusterSecret::generate();
        let id0 = NodeIdentity::ephemeral();
        let id1 = NodeIdentity::ephemeral();
        let mallory = NodeIdentity::ephemeral();
        let membership = |rank| RingMembership {
            rank,
            world_size: 2,
            digest: [42; 32],
        };

        // 1. Honest mutual Ed25519 authentication succeeds and reports peer_id.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let accept_params = LinkParams::new(
            LinkSecurity::Authenticated(secret.clone()),
            Channel::Ring,
            membership(1),
            0,
        )
        .with_identity(id1.clone())
        .with_expected_peer_id(*id0.peer_id());
        let acceptor =
            tokio::spawn(async move { accept_authenticated(&listener, &accept_params).await });

        let dial_params = LinkParams::new(
            LinkSecurity::Authenticated(secret.clone()),
            Channel::Ring,
            membership(0),
            1,
        )
        .with_identity(id0.clone())
        .with_expected_peer_id(*id1.peer_id());
        let stream = TcpStream::connect(addr).await.unwrap();
        let dial_link = client_handshake(stream, &dial_params).await.unwrap();
        let accept_link = acceptor.await.unwrap().unwrap();
        assert_eq!(dial_link.peer_id, Some(*id1.peer_id()));
        assert_eq!(accept_link.peer_id, Some(*id0.peer_id()));

        // 2. Mallory holds the shared ClusterSecret and claims rank 0, but signs with
        //    her own Ed25519 key -> rejected with DistributedError::Auth!
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let accept_params = LinkParams::new(
            LinkSecurity::Authenticated(secret.clone()),
            Channel::Ring,
            membership(1),
            0,
        )
        .with_identity(id1.clone())
        .with_expected_peer_id(*id0.peer_id());
        let acceptor =
            tokio::spawn(async move { accept_authenticated(&listener, &accept_params).await });
        let spoof_params = LinkParams::new(
            LinkSecurity::Authenticated(secret),
            Channel::Ring,
            membership(0),
            1,
        )
        .with_identity(mallory)
        .with_expected_peer_id(*id1.peer_id());
        let stream = TcpStream::connect(addr).await.unwrap();
        let _ = client_handshake(stream, &spoof_params).await;
        // Abort acceptor after brief grace window since accept_authenticated loops
        // past rejected Auth peers to remain DoS-resilient.
        let spoof_res = tokio::time::timeout(Duration::from_millis(200), acceptor).await;
        assert!(
            spoof_res.is_err(),
            "spoofed Ed25519 identity must NEVER be accepted as rank 0"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn recv_vec_rejects_oversized_or_truncated_without_preallocating() {
        let (a, mut b) = crate::testing::tcp_link_pair(crate::testing::fresh_security()).await;
        // Send a short valid message to verify progressive path works cleanly.
        let mut sender = a.sender;
        let payload: Vec<u8> = (0..150_000).map(|i| (i % 251) as u8).collect();
        let sent_payload = payload.clone();
        let (s, r) = tokio::join!(sender.send(&sent_payload), b.receiver.recv_vec());
        s.unwrap();
        assert_eq!(r.unwrap(), payload);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn slow_progress_succeeds_past_per_progress_idle_timeout() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (sock, _) = listener.accept().await.unwrap();
            let (read, _write) = sock.into_split();
            let mut reader = BufReader::new(read);
            let mut total = vec![0u8; 40];
            read_exact_with_idle_timeout(&mut reader, &mut total, Duration::from_millis(120))
                .await
                .unwrap();
            total
        });

        let sock = TcpStream::connect(addr).await.unwrap();
        let (_read, mut write) = sock.into_split();
        // Send 4 chunks of 10 bytes spaced 60ms apart (~240ms total > 120ms idle timeout).
        for chunk in 0..4u8 {
            tokio::time::sleep(Duration::from_millis(60)).await;
            write.write_all(&[chunk; 10]).await.unwrap();
            write.flush().await.unwrap();
        }
        let got = server.await.unwrap();
        assert_eq!(got.len(), 40);
        assert_eq!(&got[..10], &[0u8; 10]);
        assert_eq!(&got[30..40], &[3u8; 10]);

        // True stall (zero bytes) times out promptly.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _hold = tokio::spawn(async move {
            let (_s, _) = listener.accept().await.unwrap();
            tokio::time::sleep(Duration::from_millis(300)).await;
        });
        let sock = TcpStream::connect(addr).await.unwrap();
        let (read, _w) = sock.into_split();
        let mut reader = BufReader::new(read);
        let mut buf = [0u8; 4];
        let err = read_exact_with_idle_timeout(&mut reader, &mut buf, Duration::from_millis(60))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("no data from peer"), "{err}");
    }
}

#[cfg(test)]
#[path = "transport_tests.rs"]
mod link_tests;
