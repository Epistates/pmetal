use std::collections::{BTreeMap, HashSet};
use std::sync::Mutex;

use crate::error::{DistributedError, DistributedResult};
use crate::link_recovery::LinkEpoch;
use crate::secret::ClusterSecret;
use serde::{Deserialize, Serialize};
use sha3::{Digest, Sha3_256};
use snow::{Builder, HandshakeState, StatelessTransportState};

use super::MCDMA_MAX_STRIPE_BYTES;
use super::fabric::{
    McdmaDeviceSpec, McdmaFabricQos, validate_bonded_devices, validate_bonded_link_pair,
};

const MCDMA_NOISE_PATTERN: &str = "Noise_NNpsk0_25519_AESGCM_SHA256";
const MCDMA_NOISE_PROLOGUE: &[u8] = b"pmetal-distributed/mcdma/v1";
const MCDMA_PSK_DOMAIN: &[u8] = b"pmetal-distributed/mcdma-psk/v1";
const MCDMA_SESSION_KEY_DOMAIN: &[u8] = b"pmetal-distributed/mcdma-session-auth/v1";
const MCDMA_STRIPE_MAGIC: [u8; 4] = *b"PMMC";
const NOISE_TAG_LEN: usize = 16;
const NOISE_MAX_MSG: usize = 65_535;
const STRIPE_HEADER_LEN: usize = 4 + 8 + 8 + 4 + 4 + 4 + 4 + 16 + 32; // 84 bytes
const MAX_SENT_NONCES: usize = 1 << 20;
const MAX_REPLAY_TRANSFERS: u64 = 1024;
const REPLAY_STRIPE_WORDS: usize = 16; // 1024-bit sliding stripe window per transfer
const REPLAY_STRIPE_WINDOW: u32 = (REPLAY_STRIPE_WORDS as u32) * 64;

#[derive(Debug, Clone)]
struct TransferReplayState {
    epoch: u64,
    max_stripe: u32,
    bitmap: [u64; REPLAY_STRIPE_WORDS],
}

impl TransferReplayState {
    fn new(epoch: u64, stripe_idx: u32) -> Self {
        let mut bitmap = [0u64; REPLAY_STRIPE_WORDS];
        bitmap[0] = 1;
        Self {
            epoch,
            max_stripe: stripe_idx,
            bitmap,
        }
    }

    fn shift_left(&mut self, shift: u32) {
        if shift == 0 {
            return;
        }
        if shift >= REPLAY_STRIPE_WINDOW {
            self.bitmap = [0u64; REPLAY_STRIPE_WORDS];
            return;
        }
        let word_shift = (shift / 64) as usize;
        let bit_shift = shift % 64;
        for i in (0..REPLAY_STRIPE_WORDS).rev() {
            if i < word_shift {
                self.bitmap[i] = 0;
            } else {
                let mut val = self.bitmap[i - word_shift] << bit_shift;
                if bit_shift > 0 && i > word_shift {
                    val |= self.bitmap[i - word_shift - 1] >> (64 - bit_shift);
                }
                self.bitmap[i] = val;
            }
        }
    }

    fn check(&self, stripe_idx: u32) -> DistributedResult<()> {
        if stripe_idx > self.max_stripe {
            return Ok(());
        }
        let diff = self.max_stripe - stripe_idx;
        if diff >= REPLAY_STRIPE_WINDOW {
            return Err(DistributedError::Auth(format!(
                "MCDMA stripe {stripe_idx} fell outside replay window (max {})",
                self.max_stripe
            )));
        }
        let word = (diff / 64) as usize;
        let bit = diff % 64;
        if (self.bitmap[word] & (1u64 << bit)) != 0 {
            return Err(DistributedError::Auth(format!(
                "MCDMA stripe replay detected (stripe_idx {stripe_idx})"
            )));
        }
        Ok(())
    }

    fn record(&mut self, epoch: u64, stripe_idx: u32) {
        self.epoch = self.epoch.max(epoch);
        if stripe_idx > self.max_stripe {
            let shift = stripe_idx - self.max_stripe;
            self.shift_left(shift);
            self.max_stripe = stripe_idx;
            self.bitmap[0] |= 1;
        } else {
            let diff = self.max_stripe - stripe_idx;
            if diff < REPLAY_STRIPE_WINDOW {
                self.bitmap[(diff / 64) as usize] |= 1u64 << (diff % 64);
            }
        }
    }
}

#[derive(Debug, Default)]
struct StripeReplayWindow {
    pruned_epoch: u64,
    highest_transfer_id: Option<u64>,
    transfers: BTreeMap<u64, TransferReplayState>,
}

impl StripeReplayWindow {
    fn prune_epoch(&mut self, min_epoch: u64) {
        if min_epoch > self.pruned_epoch {
            self.transfers.retain(|_, state| state.epoch >= min_epoch);
            self.pruned_epoch = min_epoch;
        }
    }

    fn check(
        &mut self,
        min_epoch: u64,
        transfer_id: u64,
        stripe_idx: u32,
    ) -> DistributedResult<()> {
        self.prune_epoch(min_epoch);
        if let Some(hi) = self.highest_transfer_id
            && hi >= MAX_REPLAY_TRANSFERS
            && transfer_id < hi - (MAX_REPLAY_TRANSFERS - 1)
        {
            return Err(DistributedError::Auth(format!(
                "MCDMA transfer {transfer_id} fell outside replay window (highest {hi})"
            )));
        }
        if let Some(state) = self.transfers.get(&transfer_id) {
            state.check(stripe_idx)?;
        }
        Ok(())
    }

    fn record(&mut self, epoch: u64, transfer_id: u64, stripe_idx: u32) {
        if let Some(state) = self.transfers.get_mut(&transfer_id) {
            state.record(epoch, stripe_idx);
        } else {
            self.transfers
                .insert(transfer_id, TransferReplayState::new(epoch, stripe_idx));
        }
        let hi = match self.highest_transfer_id {
            Some(prev) => prev.max(transfer_id),
            None => transfer_id,
        };
        self.highest_transfer_id = Some(hi);
        if hi >= MAX_REPLAY_TRANSFERS {
            let cutoff = hi - (MAX_REPLAY_TRANSFERS - 1);
            while let Some((&oldest, _)) = self.transfers.first_key_value() {
                if oldest < cutoff {
                    self.transfers.pop_first();
                } else {
                    break;
                }
            }
        }
    }
}

/// Authenticated peer descriptor exchanged inside the Noise `NNpsk0` handshake.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McdmaBootstrapHello {
    /// Local rank in the cluster.
    pub rank: usize,
    /// Cluster world size.
    pub world_size: usize,
    /// Monotonic link epoch.
    pub epoch: LinkEpoch,
    /// Fabric QoS / Service Level.
    pub qos: McdmaFabricQos,
    /// Ordered `1..=8` local `rdma_en*` device descriptors (with GIDs & MTUs).
    pub devices: Vec<McdmaDeviceSpec>,
}

impl McdmaBootstrapHello {
    /// Validate local hello invariants before initiating or responding.
    pub fn validate(&self) -> DistributedResult<()> {
        if self.world_size < 2 || self.rank >= self.world_size {
            return Err(DistributedError::Config(format!(
                "invalid MCDMA hello rank {} for world_size {}",
                self.rank, self.world_size
            )));
        }
        validate_bonded_devices(&self.devices)
    }

    fn encode(&self) -> DistributedResult<Vec<u8>> {
        serde_json::to_vec(self).map_err(|e| {
            DistributedError::Protocol(format!("failed to encode MCDMA bootstrap hello: {e}"))
        })
    }

    fn decode(bytes: &[u8]) -> DistributedResult<Self> {
        serde_json::from_slice(bytes).map_err(|e| {
            DistributedError::Protocol(format!("failed to decode MCDMA bootstrap hello: {e}"))
        })
    }

    fn check_peer(&self, peer: &Self) -> DistributedResult<()> {
        if peer.world_size != self.world_size {
            return Err(DistributedError::ClusterMismatch(format!(
                "MCDMA peer world_size {} != local {}",
                peer.world_size, self.world_size
            )));
        }
        if peer.rank == self.rank {
            return Err(DistributedError::ClusterMismatch(format!(
                "MCDMA peer claims identical rank {}",
                peer.rank
            )));
        }
        if peer.qos != self.qos {
            return Err(DistributedError::ClusterMismatch(format!(
                "MCDMA peer QoS {:?} != local {:?}",
                peer.qos, self.qos
            )));
        }
        validate_bonded_link_pair(&self.devices, &peer.devices)
    }
}

fn derive_mcdma_psk(secret: &ClusterSecret) -> [u8; 32] {
    let mut hasher = Sha3_256::new();
    hasher.update((MCDMA_PSK_DOMAIN.len() as u64).to_le_bytes());
    hasher.update(MCDMA_PSK_DOMAIN);
    hasher.update(secret.ring_psk());
    hasher.finalize().into()
}

fn derive_session_material(psk: &[u8; 32], handshake_hash: &[u8]) -> ([u8; 16], [u8; 32]) {
    let mut h1 = Sha3_256::new();
    h1.update(MCDMA_SESSION_KEY_DOMAIN);
    h1.update(b"/session-id");
    h1.update(psk);
    h1.update(handshake_hash);
    let id_full: [u8; 32] = h1.finalize().into();
    let mut session_id = [0u8; 16];
    session_id.copy_from_slice(&id_full[..16]);

    let mut h2 = Sha3_256::new();
    h2.update(MCDMA_SESSION_KEY_DOMAIN);
    h2.update(b"/mac-key");
    h2.update(psk);
    h2.update(handshake_hash);
    let mac_key: [u8; 32] = h2.finalize().into();
    (session_id, mac_key)
}

fn mcdma_noise_builder(psk: &[u8; 32]) -> DistributedResult<Builder<'_>> {
    let params = MCDMA_NOISE_PATTERN
        .parse()
        .map_err(|e| DistributedError::Protocol(format!("bad MCDMA Noise pattern: {e}")))?;
    Builder::new(params)
        .psk(0, psk)
        .and_then(|b| b.prologue(MCDMA_NOISE_PROLOGUE))
        .map_err(|e| DistributedError::Protocol(format!("MCDMA Noise setup failed: {e}")))
}

fn constant_time_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    a.iter()
        .zip(b.iter())
        .fold(0u8, |acc, (x, y)| acc | (x ^ y))
        == 0
}

fn compute_stripe_mac(mac_key: &[u8; 32], header_prefix: &[u8], ciphertext: &[u8]) -> [u8; 32] {
    let mut hasher = Sha3_256::new();
    hasher.update(b"pmetal-mcdma-stripe-mac/v1");
    hasher.update(mac_key);
    hasher.update((header_prefix.len() as u64).to_le_bytes());
    hasher.update(header_prefix);
    hasher.update((ciphertext.len() as u64).to_le_bytes());
    hasher.update(ciphertext);
    hasher.finalize().into()
}

/// Established Noise `NNpsk0` AEAD + keyed-MAC MCDMA session.
pub struct McdmaSession {
    transport: StatelessTransportState,
    session_id: [u8; 16],
    mac_key: [u8; 32],
    local_hello: McdmaBootstrapHello,
    peer_hello: McdmaBootstrapHello,
    sent_nonces: Mutex<HashSet<u64>>,
    replay: Mutex<StripeReplayWindow>,
}

impl std::fmt::Debug for McdmaSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McdmaSession")
            .field("local_rank", &self.local_hello.rank)
            .field("peer_rank", &self.peer_hello.rank)
            .field("links", &self.local_hello.devices.len())
            .field("qos", &self.local_hello.qos)
            .finish_non_exhaustive()
    }
}

/// Decoded, authenticated metadata + plaintext of a received MCDMA stripe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedStripe {
    pub epoch: u64,
    pub transfer_id: u64,
    pub stripe_idx: u32,
    pub total_stripes: u32,
    pub offset: u32,
    pub payload: Vec<u8>,
}

impl McdmaSession {
    /// Local validated bootstrap hello.
    pub fn local_hello(&self) -> &McdmaBootstrapHello {
        &self.local_hello
    }

    /// Remote validated bootstrap hello.
    pub fn peer_hello(&self) -> &McdmaBootstrapHello {
        &self.peer_hello
    }

    /// 16-byte authenticated session identifier derived from the Noise transcript.
    pub fn session_id(&self) -> &[u8; 16] {
        &self.session_id
    }

    fn stripe_nonce(transfer_id: u64, stripe_idx: u32) -> DistributedResult<u64> {
        if transfer_id >= (1u64 << 40) {
            return Err(DistributedError::Protocol(
                "MCDMA transfer_id exhausted 40-bit Noise nonce namespace".into(),
            ));
        }
        if stripe_idx >= (1u32 << 24) {
            return Err(DistributedError::Protocol(
                "MCDMA stripe_idx exceeds 24-bit per-transfer limit".into(),
            ));
        }
        Ok((transfer_id << 24) | u64::from(stripe_idx))
    }

    /// Seal one striped chunk into an AEAD + MAC authenticated wire frame.
    pub fn seal_stripe(
        &self,
        epoch: u64,
        transfer_id: u64,
        stripe_idx: u32,
        total_stripes: u32,
        offset: u32,
        plain: &[u8],
    ) -> DistributedResult<Vec<u8>> {
        if plain.len() > MCDMA_MAX_STRIPE_BYTES {
            return Err(DistributedError::Protocol(format!(
                "MCDMA stripe plaintext {} bytes exceeds max {}",
                plain.len(),
                MCDMA_MAX_STRIPE_BYTES
            )));
        }
        let nonce = Self::stripe_nonce(transfer_id, stripe_idx)?;
        {
            let mut sent = self.sent_nonces.lock().unwrap_or_else(|e| e.into_inner());
            if sent.contains(&nonce) {
                return Err(DistributedError::Protocol(format!(
                    "MCDMA nonce reuse rejected for (transfer_id={transfer_id}, stripe_idx={stripe_idx})"
                )));
            }
            if sent.len() >= MAX_SENT_NONCES {
                return Err(DistributedError::Protocol(
                    "MCDMA session nonce tracking capacity exhausted; re-bootstrap session".into(),
                ));
            }
            sent.insert(nonce);
        }
        let mut ct = vec![0u8; plain.len() + NOISE_TAG_LEN];
        let ct_len = self
            .transport
            .write_message(nonce, plain, &mut ct)
            .map_err(|e| DistributedError::Protocol(format!("MCDMA AEAD seal failed: {e}")))?;
        ct.truncate(ct_len);

        let mut header_prefix = [0u8; 52];
        header_prefix[0..4].copy_from_slice(&MCDMA_STRIPE_MAGIC);
        header_prefix[4..12].copy_from_slice(&epoch.to_le_bytes());
        header_prefix[12..20].copy_from_slice(&transfer_id.to_le_bytes());
        header_prefix[20..24].copy_from_slice(&stripe_idx.to_le_bytes());
        header_prefix[24..28].copy_from_slice(&total_stripes.to_le_bytes());
        header_prefix[28..32].copy_from_slice(&offset.to_le_bytes());
        header_prefix[32..36].copy_from_slice(&(plain.len() as u32).to_le_bytes());
        header_prefix[36..52].copy_from_slice(&self.session_id);

        let mac = compute_stripe_mac(&self.mac_key, &header_prefix, &ct);
        let mut frame = Vec::with_capacity(STRIPE_HEADER_LEN + ct.len());
        frame.extend_from_slice(&header_prefix);
        frame.extend_from_slice(&mac);
        frame.extend_from_slice(&ct);
        Ok(frame)
    }

    /// Authenticate and decrypt one received stripe frame, rejecting wrong
    /// session IDs, stale epochs, forged MACs, or tampered ciphertexts.
    pub fn open_stripe(&self, frame: &[u8], min_epoch: u64) -> DistributedResult<DecodedStripe> {
        if frame.len() < STRIPE_HEADER_LEN + NOISE_TAG_LEN {
            return Err(DistributedError::Protocol(format!(
                "MCDMA stripe frame truncated ({} bytes)",
                frame.len()
            )));
        }
        if frame[0..4] != MCDMA_STRIPE_MAGIC {
            return Err(DistributedError::Protocol(
                "MCDMA stripe frame magic mismatch".into(),
            ));
        }
        let header_prefix = &frame[0..52];
        let mut provided_mac = [0u8; 32];
        provided_mac.copy_from_slice(&frame[52..84]);
        let ct = &frame[84..];

        let expected_mac = compute_stripe_mac(&self.mac_key, header_prefix, ct);
        if !constant_time_eq_32(&expected_mac, &provided_mac) {
            return Err(DistributedError::Auth(
                "MCDMA stripe failed MAC authentication (tampered or forged)".into(),
            ));
        }

        if header_prefix[36..52] != self.session_id {
            return Err(DistributedError::Auth(
                "MCDMA stripe session_id mismatch".into(),
            ));
        }

        let epoch = u64::from_le_bytes([
            header_prefix[4],
            header_prefix[5],
            header_prefix[6],
            header_prefix[7],
            header_prefix[8],
            header_prefix[9],
            header_prefix[10],
            header_prefix[11],
        ]);
        if epoch < min_epoch {
            return Err(DistributedError::Protocol(format!(
                "stale MCDMA epoch frame rejected: incoming {epoch} < active {min_epoch}"
            )));
        }
        let transfer_id = u64::from_le_bytes([
            header_prefix[12],
            header_prefix[13],
            header_prefix[14],
            header_prefix[15],
            header_prefix[16],
            header_prefix[17],
            header_prefix[18],
            header_prefix[19],
        ]);
        let stripe_idx = u32::from_le_bytes([
            header_prefix[20],
            header_prefix[21],
            header_prefix[22],
            header_prefix[23],
        ]);
        let total_stripes = u32::from_le_bytes([
            header_prefix[24],
            header_prefix[25],
            header_prefix[26],
            header_prefix[27],
        ]);
        let offset = u32::from_le_bytes([
            header_prefix[28],
            header_prefix[29],
            header_prefix[30],
            header_prefix[31],
        ]);
        let declared_plain_len = u32::from_le_bytes([
            header_prefix[32],
            header_prefix[33],
            header_prefix[34],
            header_prefix[35],
        ]) as usize;

        let nonce = Self::stripe_nonce(transfer_id, stripe_idx)?;
        {
            let mut replay = self.replay.lock().unwrap_or_else(|e| e.into_inner());
            replay.check(min_epoch, transfer_id, stripe_idx)?;
        }
        let mut plain = vec![0u8; ct.len()];
        let n = self
            .transport
            .read_message(nonce, ct, &mut plain)
            .map_err(|_| {
                DistributedError::Auth(
                    "MCDMA stripe failed Noise AEAD decryption (wrong key, replay, or corruption)"
                        .into(),
                )
            })?;
        plain.truncate(n);
        if n != declared_plain_len {
            return Err(DistributedError::Protocol(format!(
                "MCDMA stripe plaintext length mismatch: declared {declared_plain_len}, decrypted {n}"
            )));
        }
        {
            let mut replay = self.replay.lock().unwrap_or_else(|e| e.into_inner());
            replay.record(epoch, transfer_id, stripe_idx);
        }

        Ok(DecodedStripe {
            epoch,
            transfer_id,
            stripe_idx,
            total_stripes,
            offset,
            payload: plain,
        })
    }
}

/// Initiator state for the 2-message authenticated Noise `NNpsk0` MCDMA bootstrap.
pub struct McdmaBootstrapInitiator {
    state: HandshakeState,
    psk: [u8; 32],
    local_hello: McdmaBootstrapHello,
}

impl McdmaBootstrapInitiator {
    /// Start an authenticated MCDMA bootstrap handshake, returning `(state, msg1)`.
    pub fn start(
        secret: &ClusterSecret,
        local_hello: McdmaBootstrapHello,
    ) -> DistributedResult<(Self, Vec<u8>)> {
        local_hello.validate()?;
        let psk = derive_mcdma_psk(secret);
        let mut state = mcdma_noise_builder(&psk)?
            .build_initiator()
            .map_err(|e| DistributedError::Protocol(format!("MCDMA initiator init failed: {e}")))?;
        let hello_bytes = local_hello.encode()?;
        let mut out = vec![0u8; NOISE_MAX_MSG];
        let n = state
            .write_message(&hello_bytes, &mut out)
            .map_err(|e| DistributedError::Protocol(format!("MCDMA msg1 write failed: {e}")))?;
        out.truncate(n);
        Ok((
            Self {
                state,
                psk,
                local_hello,
            },
            out,
        ))
    }

    /// Process the responder's `msg2`, verify peer MTU/GID/QoS, and produce an
    /// authenticated [`McdmaSession`].
    pub fn finish(mut self, msg2: &[u8]) -> DistributedResult<McdmaSession> {
        let mut payload = vec![0u8; NOISE_MAX_MSG];
        let n = self.state.read_message(msg2, &mut payload).map_err(|_| {
            DistributedError::Auth(
                "MCDMA responder failed Noise NNpsk0 authentication (cluster secrets differ)"
                    .into(),
            )
        })?;
        let peer_hello = McdmaBootstrapHello::decode(&payload[..n])?;
        self.local_hello.check_peer(&peer_hello)?;
        let handshake_hash = self.state.get_handshake_hash().to_vec();
        let (session_id, mac_key) = derive_session_material(&self.psk, &handshake_hash);
        let transport = self
            .state
            .into_stateless_transport_mode()
            .map_err(|e| DistributedError::Protocol(format!("MCDMA transport mode failed: {e}")))?;
        Ok(McdmaSession {
            transport,
            session_id,
            mac_key,
            local_hello: self.local_hello,
            peer_hello,
            sent_nonces: Mutex::new(HashSet::new()),
            replay: Mutex::new(StripeReplayWindow::default()),
        })
    }
}

/// Complete the responder side of an authenticated MCDMA Noise `NNpsk0` bootstrap,
/// returning `(msg2, McdmaSession)`.
pub fn accept_mcdma_bootstrap(
    secret: &ClusterSecret,
    local_hello: McdmaBootstrapHello,
    msg1: &[u8],
) -> DistributedResult<(Vec<u8>, McdmaSession)> {
    local_hello.validate()?;
    let psk = derive_mcdma_psk(secret);
    let mut state = mcdma_noise_builder(&psk)?
        .build_responder()
        .map_err(|e| DistributedError::Protocol(format!("MCDMA responder init failed: {e}")))?;
    let mut payload = vec![0u8; NOISE_MAX_MSG];
    let n = state.read_message(msg1, &mut payload).map_err(|_| {
        DistributedError::Auth(
            "MCDMA initiator failed Noise NNpsk0 authentication (wrong cluster secret)".into(),
        )
    })?;
    let peer_hello = McdmaBootstrapHello::decode(&payload[..n])?;
    local_hello.check_peer(&peer_hello)?;

    let hello_bytes = local_hello.encode()?;
    let mut msg2 = vec![0u8; NOISE_MAX_MSG];
    let n = state
        .write_message(&hello_bytes, &mut msg2)
        .map_err(|e| DistributedError::Protocol(format!("MCDMA msg2 write failed: {e}")))?;
    msg2.truncate(n);

    let handshake_hash = state.get_handshake_hash().to_vec();
    let (session_id, mac_key) = derive_session_material(&psk, &handshake_hash);
    let transport = state
        .into_stateless_transport_mode()
        .map_err(|e| DistributedError::Protocol(format!("MCDMA transport mode failed: {e}")))?;
    Ok((
        msg2,
        McdmaSession {
            transport,
            session_id,
            mac_key,
            local_hello,
            peer_hello,
            sent_nonces: Mutex::new(HashSet::new()),
            replay: Mutex::new(StripeReplayWindow::default()),
        },
    ))
}
