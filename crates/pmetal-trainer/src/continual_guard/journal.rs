//! CRC-32 generation-stamped delta journal (`PMCL`) with torn-tail recovery.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use super::*;

// ---------------------------------------------------------------------------
// CRC-32 Generation-Stamped DeltaJournal (`PMCL`) with Torn-Tail Recovery
// ---------------------------------------------------------------------------

/// One committed generation record stored in [`DeltaJournal`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JournalRecord {
    pub generation: u64,
    pub timestamp_ms: u64,
    pub pre_digest: [u8; 32],
    pub post_digest: [u8; 32],
    pub payload: Vec<u8>,
}

/// JSON payload stored inside each [`JournalRecord`] committed by [`ContinualGuard`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JournalDeltaPayload {
    pub label: String,
    pub delta: AdapterDeltaSummary,
    pub off_subject: OffSubjectReport,
    pub anchor: AnchorReport,
}

/// Outcome of scanning and crash-recovering a [`DeltaJournal`] on open.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JournalRecoveryReport {
    pub recovered_records: usize,
    pub last_generation: u64,
    pub valid_bytes: u64,
    pub truncated_bytes: u64,
    pub corruption_reason: Option<String>,
}

/// Append-only binary journal (`PMCL` magic + generation counter + IEEE CRC-32)
/// with automatic torn-tail truncation back to the last valid record.
pub struct DeltaJournal {
    path: PathBuf,
    file: File,
    valid_bytes: u64,
    last_generation: u64,
    records: Vec<JournalRecord>,
}

impl DeltaJournal {
    /// Open (or create with `0o600` on Unix) the journal at `path`, scanning
    /// every record from byte 0 and truncating any torn or CRC-corrupted tail
    /// cleanly back to the last valid generation.
    pub fn open(
        path: impl AsRef<Path>,
    ) -> Result<(Self, JournalRecoveryReport), ContinualGuardError> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|source| ContinualGuardError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }

        let mut opts = OpenOptions::new();
        opts.read(true).write(true).create(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.mode(0o600);
        }
        let mut file = opts.open(&path).map_err(|source| ContinualGuardError::Io {
            path: path.clone(),
            source,
        })?;

        let file_len = file
            .metadata()
            .map_err(|source| ContinualGuardError::Io {
                path: path.clone(),
                source,
            })?
            .len();

        let mut records = Vec::new();
        let mut offset = 0u64;
        let mut last_generation = 0u64;
        let mut corruption_reason: Option<String> = None;

        file.seek(SeekFrom::Start(0))
            .map_err(|source| ContinualGuardError::Io {
                path: path.clone(),
                source,
            })?;

        while offset < file_len {
            let remaining = file_len - offset;
            if remaining < JOURNAL_MIN_RECORD_BYTES as u64 {
                corruption_reason = Some(format!(
                    "torn record header at offset {offset} ({remaining} trailing bytes)"
                ));
                break;
            }

            let mut header = [0u8; JOURNAL_HEADER_BYTES];
            if let Err(e) = file.read_exact(&mut header) {
                corruption_reason = Some(format!("short header read at offset {offset}: {e}"));
                break;
            }

            if header[0..4] != JOURNAL_MAGIC {
                corruption_reason = Some(format!("invalid PMCL magic at offset {offset}"));
                break;
            }
            let version = u16::from_le_bytes([header[4], header[5]]);
            if version != JOURNAL_VERSION {
                corruption_reason = Some(format!(
                    "unsupported journal version {version} at offset {offset}"
                ));
                break;
            }
            let generation = u64::from_le_bytes(slice_8(&header[8..16]));
            let expected_gen = last_generation.saturating_add(1);
            if generation != expected_gen {
                corruption_reason = Some(format!(
                    "non-contiguous generation {generation} (expected {expected_gen}) at offset {offset}"
                ));
                break;
            }
            let timestamp_ms = u64::from_le_bytes(slice_8(&header[16..24]));
            let mut pre_digest = [0u8; 32];
            pre_digest.copy_from_slice(&header[24..56]);
            let mut post_digest = [0u8; 32];
            post_digest.copy_from_slice(&header[56..88]);
            let payload_len =
                u32::from_le_bytes([header[88], header[89], header[90], header[91]]) as usize;

            if payload_len > MAX_JOURNAL_PAYLOAD_BYTES {
                corruption_reason = Some(format!(
                    "payload_len {payload_len} exceeds cap at offset {offset}"
                ));
                break;
            }

            let record_total = (JOURNAL_MIN_RECORD_BYTES as u64).saturating_add(payload_len as u64);
            if remaining < record_total {
                corruption_reason = Some(format!(
                    "torn payload at offset {offset}: need {record_total} bytes, only {remaining} present"
                ));
                break;
            }

            let mut payload = vec![0u8; payload_len];
            if let Err(e) = file.read_exact(&mut payload) {
                corruption_reason = Some(format!("short payload read at offset {offset}: {e}"));
                break;
            }

            let mut crc_bytes = [0u8; JOURNAL_CRC_BYTES];
            if let Err(e) = file.read_exact(&mut crc_bytes) {
                corruption_reason = Some(format!("short CRC-32 read at offset {offset}: {e}"));
                break;
            }
            let stored_crc = u32::from_le_bytes(crc_bytes);

            let mut digest = IEEE_CRC32.digest();
            digest.update(&header);
            digest.update(&payload);
            let computed_crc = digest.finalize();
            if computed_crc != stored_crc {
                corruption_reason = Some(format!(
                    "CRC-32 mismatch at offset {offset} gen {generation} (stored {stored_crc:#010x}, computed {computed_crc:#010x})"
                ));
                break;
            }

            records.push(JournalRecord {
                generation,
                timestamp_ms,
                pre_digest,
                post_digest,
                payload,
            });
            last_generation = generation;
            offset = offset.saturating_add(record_total);
        }

        let truncated_bytes = file_len.saturating_sub(offset);
        if truncated_bytes > 0 {
            tracing::warn!(
                path = %path.display(),
                valid_bytes = offset,
                truncated_bytes,
                last_generation,
                reason = ?corruption_reason,
                "Truncating torn/corrupt tail in continual LoRA delta journal"
            );
            file.set_len(offset)
                .map_err(|source| ContinualGuardError::Io {
                    path: path.clone(),
                    source,
                })?;
            file.sync_all().map_err(|source| ContinualGuardError::Io {
                path: path.clone(),
                source,
            })?;
        }
        file.seek(SeekFrom::Start(offset))
            .map_err(|source| ContinualGuardError::Io {
                path: path.clone(),
                source,
            })?;

        let report = JournalRecoveryReport {
            recovered_records: records.len(),
            last_generation,
            valid_bytes: offset,
            truncated_bytes,
            corruption_reason,
        };
        Ok((
            Self {
                path,
                file,
                valid_bytes: offset,
                last_generation,
                records,
            },
            report,
        ))
    }

    /// Append a generation-stamped, CRC-32-framed record and `sync_all` to disk.
    pub fn append(&mut self, record: JournalRecord) -> Result<(), ContinualGuardError> {
        let expected_gen = self.last_generation.saturating_add(1);
        if record.generation != expected_gen {
            return Err(ContinualGuardError::JournalGenerationMismatch {
                expected: expected_gen,
                actual: record.generation,
            });
        }
        if record.payload.len() > MAX_JOURNAL_PAYLOAD_BYTES {
            return Err(ContinualGuardError::JournalPayloadTooLarge {
                actual: record.payload.len(),
                max: MAX_JOURNAL_PAYLOAD_BYTES,
            });
        }

        let payload_len = u32::try_from(record.payload.len()).map_err(|_| {
            ContinualGuardError::JournalPayloadTooLarge {
                actual: record.payload.len(),
                max: MAX_JOURNAL_PAYLOAD_BYTES,
            }
        })?;

        let mut header = [0u8; JOURNAL_HEADER_BYTES];
        header[0..4].copy_from_slice(&JOURNAL_MAGIC);
        header[4..6].copy_from_slice(&JOURNAL_VERSION.to_le_bytes());
        header[6..8].copy_from_slice(&0u16.to_le_bytes());
        header[8..16].copy_from_slice(&record.generation.to_le_bytes());
        header[16..24].copy_from_slice(&record.timestamp_ms.to_le_bytes());
        header[24..56].copy_from_slice(&record.pre_digest);
        header[56..88].copy_from_slice(&record.post_digest);
        header[88..92].copy_from_slice(&payload_len.to_le_bytes());

        let mut digest = IEEE_CRC32.digest();
        digest.update(&header);
        digest.update(&record.payload);
        let checksum = digest.finalize();

        let mut frame = Vec::with_capacity(JOURNAL_MIN_RECORD_BYTES + record.payload.len());
        frame.extend_from_slice(&header);
        frame.extend_from_slice(&record.payload);
        frame.extend_from_slice(&checksum.to_le_bytes());

        self.file
            .seek(SeekFrom::Start(self.valid_bytes))
            .map_err(|source| ContinualGuardError::Io {
                path: self.path.clone(),
                source,
            })?;
        self.file
            .write_all(&frame)
            .map_err(|source| ContinualGuardError::Io {
                path: self.path.clone(),
                source,
            })?;
        self.file
            .flush()
            .map_err(|source| ContinualGuardError::Io {
                path: self.path.clone(),
                source,
            })?;
        self.file
            .sync_all()
            .map_err(|source| ContinualGuardError::Io {
                path: self.path.clone(),
                source,
            })?;

        self.valid_bytes = self.valid_bytes.saturating_add(frame.len() as u64);
        self.last_generation = record.generation;
        self.records.push(record);
        Ok(())
    }

    /// Journal file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Highest committed generation (`0` if empty).
    pub fn last_generation(&self) -> u64 {
        self.last_generation
    }

    /// Valid byte length of the journal on disk.
    pub fn valid_bytes(&self) -> u64 {
        self.valid_bytes
    }

    /// All committed records recovered or appended in this session.
    pub fn records(&self) -> &[JournalRecord] {
        &self.records
    }
}

fn slice_8(s: &[u8]) -> [u8; 8] {
    let mut arr = [0u8; 8];
    arr.copy_from_slice(&s[..8]);
    arr
}

pub(super) fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}
