#![no_main]

use libfuzzer_sys::fuzz_target;

// Minimal error shim so the distributed wire-framing module compiles on Linux
// without pulling libp2p/snow/tokio into the fuzz workspace.
mod error {
    #[derive(Debug, thiserror::Error)]
    pub enum DistributedError {
        #[error("{0}")]
        Protocol(String),
        #[error("version mismatch: {local} vs {remote}")]
        VersionMismatch { local: String, remote: String },
    }
    pub type DistributedResult<T> = Result<T, DistributedError>;
}

const EPOCH_ENVELOPE_MAGIC: [u8; 4] = *b"PMEP";
const EPOCH_ENVELOPE_VERSION: u16 = 1;

#[allow(dead_code)]
#[path = "../../crates/pmetal-distributed/src/link_recovery/epoch.rs"]
mod epoch;

fuzz_target!(|data: &[u8]| {
    let expected = epoch::LinkEpoch::new(1, 0);

    // Direct decode of untrusted header bytes.
    if let Ok(env) = epoch::EpochEnvelope::decode(data) {
        let encoded = env.encode();
        let reparsed = epoch::EpochEnvelope::decode(&encoded).expect("valid encoded envelope");
        assert_eq!(env, reparsed);
        let _ = env.validate_for(expected);
    }

    // Full header + payload unframing and epoch-staleness validation.
    if let Ok((env, payload)) = epoch::EpochEnvelope::unframe_bytes(data, expected) {
        let framed = env
            .frame_bytes(payload)
            .expect("unframed payload length must match header");
        assert_eq!(framed, data);
    }
});
