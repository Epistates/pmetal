//! [`RecallStore`] persistence, lookup, update, and binary format helpers.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use super::*;

impl RecallStore {
    /// Create a new empty recall store locked to `tokenizer_hash`.
    pub fn new(tokenizer_hash: [u8; 32], config: RecallConfig) -> Self {
        Self {
            tokenizer_hash,
            config: config.normalized(),
            entries: HashMap::new(),
            payload_bytes: 0,
            tick: 1,
        }
    }

    /// SHA-256 tokenizer identity lock embedded in this store.
    pub fn tokenizer_hash(&self) -> &[u8; 32] {
        &self.tokenizer_hash
    }

    /// Active normalized configuration caps.
    pub fn config(&self) -> &RecallConfig {
        &self.config
    }

    /// Number of distinct n-gram entries currently held.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the store contains no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Exact serialized on-disk byte size of the current store.
    pub fn serialized_bytes(&self) -> usize {
        RECALL_HEADER_BYTES.saturating_add(self.payload_bytes)
    }

    /// Fetch an entry by exact n-gram key without modifying LRU order.
    pub fn get(&self, key: &[u32]) -> Option<&RecallEntry> {
        self.entries.get(key)
    }

    fn next_tick(&mut self) -> u64 {
        let t = self.tick;
        self.tick = self.tick.saturating_add(1);
        t
    }

    /// Record or corroborate a single `(key, continuation)` n-gram entry.
    ///
    /// Returns `false` if `key` violates `[min_ngram, max_ngram]`, `continuation`
    /// is empty, `max_entries == 0`, or the single entry cannot fit in
    /// `max_disk_bytes`.
    pub fn record_ngram(&mut self, key: &[u32], continuation: &[u32]) -> bool {
        if self.config.max_entries == 0
            || !(self.config.min_ngram..=self.config.max_ngram).contains(&key.len())
            || continuation.is_empty()
        {
            return false;
        }
        let cont_len = continuation.len().min(self.config.max_continuation_tokens);
        let cont = &continuation[..cont_len];
        let needed = entry_serialized_bytes(key.len(), cont.len());
        if RECALL_HEADER_BYTES.saturating_add(needed) > self.config.max_disk_bytes {
            return false;
        }

        let tick = self.next_tick();
        if let Some(existing) = self.entries.get_mut(key) {
            let old_len = existing.serialized_len();
            if existing.continuation == cont {
                existing.count = existing.count.saturating_add(1);
                existing.last_tick = tick;
            } else if cont.starts_with(&existing.continuation) {
                existing.continuation = cont.to_vec();
                existing.count = existing.count.saturating_add(1);
                existing.last_tick = tick;
            } else if existing.continuation.starts_with(cont) {
                existing.count = existing.count.saturating_add(1);
                existing.last_tick = tick;
            } else {
                existing.continuation = cont.to_vec();
                existing.count = 1;
                existing.last_tick = tick;
            }
            let new_len = existing.serialized_len();
            self.payload_bytes = self
                .payload_bytes
                .saturating_sub(old_len)
                .saturating_add(new_len);
        } else {
            let entry = RecallEntry {
                key: key.to_vec(),
                continuation: cont.to_vec(),
                count: 1,
                last_tick: tick,
            };
            self.payload_bytes = self.payload_bytes.saturating_add(entry.serialized_len());
            self.entries.insert(key.to_vec(), entry);
        }

        self.evict_to_budget();
        true
    }

    /// Observe a committed token sequence, indexing all n-gram widths in
    /// `min_ngram..=max_ngram` and their verbatim following tokens.
    pub fn observe_tokens(&mut self, tokens: &[u32]) {
        if tokens.len() <= self.config.min_ngram || self.config.max_entries == 0 {
            return;
        }
        let max_w = self.config.max_ngram.min(tokens.len() - 1);
        for width in self.config.min_ngram..=max_w {
            for start in 0..(tokens.len() - width) {
                let key = &tokens[start..start + width];
                let rest = &tokens[start + width..];
                if !rest.is_empty() {
                    let _ = self.record_ngram(key, rest);
                }
            }
        }
    }

    /// Propose up to `budget` continuation tokens for trailing `context` using
    /// longest-key-first matching over entries meeting `min_corroborations`.
    /// Updates the matched entry's LRU tick on hit.
    pub fn draft(&mut self, context: &[u32], budget: usize) -> Vec<u32> {
        if budget == 0 || context.len() < self.config.min_ngram {
            return Vec::new();
        }
        let max_w = self.config.max_ngram.min(context.len());
        let min_corr = self.config.min_corroborations;
        for width in (self.config.min_ngram..=max_w).rev() {
            let suffix = &context[context.len() - width..];
            let matched = self
                .entries
                .get(suffix)
                .is_some_and(|e| e.count >= min_corr && !e.continuation.is_empty());
            if matched {
                let tick = self.next_tick();
                if let Some(entry) = self.entries.get_mut(suffix) {
                    entry.last_tick = tick;
                    let take = entry.continuation.len().min(budget);
                    return entry.continuation[..take].to_vec();
                }
            }
        }
        Vec::new()
    }

    /// Immutable variant of [`Self::draft`] that does not touch LRU timestamps.
    pub fn draft_readonly(&self, context: &[u32], budget: usize) -> Vec<u32> {
        if budget == 0 || context.len() < self.config.min_ngram {
            return Vec::new();
        }
        let max_w = self.config.max_ngram.min(context.len());
        for width in (self.config.min_ngram..=max_w).rev() {
            let suffix = &context[context.len() - width..];
            if let Some(entry) = self.entries.get(suffix)
                && entry.count >= self.config.min_corroborations
                && !entry.continuation.is_empty()
            {
                let take = entry.continuation.len().min(budget);
                return entry.continuation[..take].to_vec();
            }
        }
        Vec::new()
    }

    /// Evict entries until both `max_entries` and `max_disk_bytes` are satisfied.
    ///
    /// Evicts uncorroborated entries (`count < min_corroborations`) oldest-first
    /// before touching corroborated LRU entries, breaking ties deterministically.
    fn evict_to_budget(&mut self) {
        let min_corr = self.config.min_corroborations;
        while self.entries.len() > self.config.max_entries
            || self.serialized_bytes() > self.config.max_disk_bytes
        {
            let victim_key = self
                .entries
                .iter()
                .min_by(|(ka, ea), (kb, eb)| {
                    let a_corr = ea.count >= min_corr;
                    let b_corr = eb.count >= min_corr;
                    a_corr
                        .cmp(&b_corr)
                        .then_with(|| ea.last_tick.cmp(&eb.last_tick))
                        .then_with(|| ea.count.cmp(&eb.count))
                        .then_with(|| ka.cmp(kb))
                })
                .map(|(k, _)| k.clone());

            match victim_key {
                Some(key) => {
                    if let Some(removed) = self.entries.remove(&key) {
                        self.payload_bytes =
                            self.payload_bytes.saturating_sub(removed.serialized_len());
                    }
                }
                None => break,
            }
        }
    }

    /// Serialize the store into its self-verifying `PMRC` binary representation.
    pub fn to_bytes(&self) -> Result<Vec<u8>, RecallError> {
        let mut sorted: Vec<&RecallEntry> = self.entries.values().collect();
        sorted.sort_by(|a, b| a.key.cmp(&b.key));

        let mut payload = Vec::with_capacity(self.payload_bytes);
        for entry in &sorted {
            let key_len = u16::try_from(entry.key.len()).map_err(|_| RecallError::Corrupt {
                path: PathBuf::new(),
                reason: "n-gram key length exceeds u16::MAX".into(),
            })?;
            let cont_len =
                u16::try_from(entry.continuation.len()).map_err(|_| RecallError::Corrupt {
                    path: PathBuf::new(),
                    reason: "continuation length exceeds u16::MAX".into(),
                })?;
            payload.extend_from_slice(&key_len.to_le_bytes());
            payload.extend_from_slice(&cont_len.to_le_bytes());
            payload.extend_from_slice(&entry.count.to_le_bytes());
            payload.extend_from_slice(&entry.last_tick.to_le_bytes());
            for &tok in &entry.key {
                payload.extend_from_slice(&tok.to_le_bytes());
            }
            for &tok in &entry.continuation {
                payload.extend_from_slice(&tok.to_le_bytes());
            }
        }

        let total_bytes = RECALL_HEADER_BYTES.saturating_add(payload.len());
        if total_bytes > self.config.max_disk_bytes {
            return Err(RecallError::FileTooLarge {
                path: PathBuf::new(),
                actual_bytes: total_bytes as u64,
                max_bytes: self.config.max_disk_bytes as u64,
            });
        }

        let entry_count = u32::try_from(sorted.len()).map_err(|_| RecallError::Corrupt {
            path: PathBuf::new(),
            reason: "entry count exceeds u32::MAX".into(),
        })?;
        let max_ngram = u32::try_from(self.config.max_ngram).unwrap_or(u32::MAX);
        let payload_len = u32::try_from(payload.len()).map_err(|_| RecallError::Corrupt {
            path: PathBuf::new(),
            reason: "payload length exceeds u32::MAX".into(),
        })?;

        let mut header_prefix = Vec::with_capacity(RECALL_HEADER_BYTES - 4);
        header_prefix.extend_from_slice(&RECALL_MAGIC);
        header_prefix.extend_from_slice(&RECALL_FORMAT_VERSION.to_le_bytes());
        header_prefix.extend_from_slice(&self.tokenizer_hash);
        header_prefix.extend_from_slice(&entry_count.to_le_bytes());
        header_prefix.extend_from_slice(&max_ngram.to_le_bytes());
        header_prefix.extend_from_slice(&payload_len.to_le_bytes());

        let checksum = crc32_ieee_chunks(&[&header_prefix, &payload]);

        let mut out = Vec::with_capacity(total_bytes);
        out.extend_from_slice(&header_prefix);
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Atomically persist the store to `path` with mode `0o600`, `sync_all`,
    /// sibling temp file, atomic rename, and parent-directory fsync.
    pub fn save(&self, path: &Path) -> Result<(), RecallError> {
        let bytes = self.to_bytes().map_err(|e| match e {
            RecallError::FileTooLarge {
                actual_bytes,
                max_bytes,
                ..
            } => RecallError::FileTooLarge {
                path: path.to_path_buf(),
                actual_bytes,
                max_bytes,
            },
            RecallError::Corrupt { reason, .. } => RecallError::Corrupt {
                path: path.to_path_buf(),
                reason,
            },
            other => other,
        })?;

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|source| RecallError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }

        let tmp_path = unique_temp_sibling(path);
        let write_result = write_private_temp_file(&tmp_path, &bytes);
        if let Err(source) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(RecallError::Io {
                path: tmp_path,
                source,
            });
        }

        if let Err(source) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(RecallError::Io {
                path: path.to_path_buf(),
                source,
            });
        }

        // Best-effort parent directory fsync for crash durability.
        #[cfg(unix)]
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
            && let Ok(dir) = File::open(parent)
        {
            let _ = dir.sync_all();
        }

        Ok(())
    }

    /// Load and strictly verify a persisted recall store from `path`.
    ///
    /// Fails closed on:
    /// - Symlinks or non-regular files ([`RecallError::NotRegularFile`])
    /// - Non-`0o600` permissive/executable file permissions ([`RecallError::InsecurePermissions`])
    /// - Files exceeding `config.max_disk_bytes` ([`RecallError::FileTooLarge`])
    /// - Truncation, trailing bytes, or bad magic/version ([`RecallError::Corrupt`] / [`RecallError::UnsupportedVersion`])
    /// - Any header or payload bitflip ([`RecallError::ChecksumMismatch`])
    /// - Cross-tokenizer hash mismatch ([`RecallError::TokenizerMismatch`])
    pub fn load(
        path: &Path,
        expected_tokenizer_hash: [u8; 32],
        config: RecallConfig,
    ) -> Result<Self, RecallError> {
        let config = config.normalized();
        verify_file_security_and_size(path, config.max_disk_bytes as u64)?;

        let bytes = fs::read(path).map_err(|source| RecallError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_bytes(path, &bytes, expected_tokenizer_hash, config)
    }

    /// Load if `path` exists, or initialize an empty store locked to
    /// `expected_tokenizer_hash` if `path` does not exist yet.
    ///
    /// Any security, corruption, or tokenizer-mismatch error on an existing
    /// file is returned fail-closed (never silently ignored).
    pub fn load_or_new(
        path: &Path,
        expected_tokenizer_hash: [u8; 32],
        config: RecallConfig,
    ) -> Result<Self, RecallError> {
        match fs::symlink_metadata(path) {
            Ok(_) => Self::load(path, expected_tokenizer_hash, config),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                Ok(Self::new(expected_tokenizer_hash, config))
            }
            Err(source) => Err(RecallError::Io {
                path: path.to_path_buf(),
                source,
            }),
        }
    }

    fn from_bytes(
        path: &Path,
        bytes: &[u8],
        expected_tokenizer_hash: [u8; 32],
        config: RecallConfig,
    ) -> Result<Self, RecallError> {
        if bytes.len() > config.max_disk_bytes {
            return Err(RecallError::FileTooLarge {
                path: path.to_path_buf(),
                actual_bytes: bytes.len() as u64,
                max_bytes: config.max_disk_bytes as u64,
            });
        }
        if bytes.len() < RECALL_HEADER_BYTES {
            return Err(RecallError::Corrupt {
                path: path.to_path_buf(),
                reason: format!(
                    "truncated header: got {} bytes, need at least {RECALL_HEADER_BYTES}",
                    bytes.len()
                ),
            });
        }

        if bytes[0..4] != RECALL_MAGIC {
            return Err(RecallError::Corrupt {
                path: path.to_path_buf(),
                reason: "invalid magic bytes (expected PMRC)".into(),
            });
        }
        let version = read_u32_le(bytes, 4)?;
        if version != RECALL_FORMAT_VERSION {
            return Err(RecallError::UnsupportedVersion(version));
        }

        let mut file_hash = [0u8; 32];
        file_hash.copy_from_slice(&bytes[8..40]);
        let entry_count = read_u32_le(bytes, 40)? as usize;
        let _file_max_ngram = read_u32_le(bytes, 44)?;
        let payload_len = read_u32_le(bytes, 48)? as usize;
        let stored_crc = read_u32_le(bytes, 52)?;

        let expected_total = RECALL_HEADER_BYTES
            .checked_add(payload_len)
            .ok_or_else(|| RecallError::Corrupt {
                path: path.to_path_buf(),
                reason: "payload_len overflow".into(),
            })?;
        if bytes.len() != expected_total {
            return Err(RecallError::Corrupt {
                path: path.to_path_buf(),
                reason: format!(
                    "length mismatch: file has {} bytes, header declares {expected_total}",
                    bytes.len()
                ),
            });
        }

        let payload = &bytes[RECALL_HEADER_BYTES..];
        let computed_crc = crc32_ieee_chunks(&[&bytes[0..52], payload]);
        if computed_crc != stored_crc {
            return Err(RecallError::ChecksumMismatch {
                path: path.to_path_buf(),
                expected: stored_crc,
                actual: computed_crc,
            });
        }

        if !ct_eq_32(&file_hash, &expected_tokenizer_hash) {
            return Err(RecallError::TokenizerMismatch {
                path: path.to_path_buf(),
                expected_hex: encode_hex_32(&expected_tokenizer_hash),
                actual_hex: encode_hex_32(&file_hash),
            });
        }

        let mut store = Self::new(expected_tokenizer_hash, config);
        let mut cursor = 0usize;
        let mut max_tick = 1u64;

        for idx in 0..entry_count {
            if payload.len().saturating_sub(cursor) < ENTRY_HEADER_BYTES {
                return Err(RecallError::Corrupt {
                    path: path.to_path_buf(),
                    reason: format!("truncated entry header at record {idx}"),
                });
            }
            let key_len = usize::from(read_u16_le(payload, cursor)?);
            let cont_len = usize::from(read_u16_le(payload, cursor + 2)?);
            let count = read_u32_le(payload, cursor + 4)?;
            let last_tick = read_u64_le(payload, cursor + 8)?;
            cursor += ENTRY_HEADER_BYTES;

            if key_len == 0 || cont_len == 0 {
                return Err(RecallError::Corrupt {
                    path: path.to_path_buf(),
                    reason: format!("empty key or continuation at record {idx}"),
                });
            }
            let tokens_bytes = key_len
                .checked_add(cont_len)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| RecallError::Corrupt {
                    path: path.to_path_buf(),
                    reason: format!("token length overflow at record {idx}"),
                })?;
            if payload.len().saturating_sub(cursor) < tokens_bytes {
                return Err(RecallError::Corrupt {
                    path: path.to_path_buf(),
                    reason: format!("truncated token payload at record {idx}"),
                });
            }

            let mut key = Vec::with_capacity(key_len);
            for _ in 0..key_len {
                key.push(read_u32_le(payload, cursor)?);
                cursor += 4;
            }
            let mut continuation = Vec::with_capacity(cont_len);
            for _ in 0..cont_len {
                continuation.push(read_u32_le(payload, cursor)?);
                cursor += 4;
            }

            max_tick = max_tick.max(last_tick);

            // Enforce active runtime n-gram / continuation caps cleanly.
            if !(store.config.min_ngram..=store.config.max_ngram).contains(&key.len()) {
                continue;
            }
            if continuation.len() > store.config.max_continuation_tokens {
                continuation.truncate(store.config.max_continuation_tokens);
            }
            let entry = RecallEntry {
                key: key.clone(),
                continuation,
                count: count.max(1),
                last_tick,
            };
            let entry_bytes = entry.serialized_len();
            if let Some(prev) = store.entries.insert(key, entry) {
                store.payload_bytes = store.payload_bytes.saturating_sub(prev.serialized_len());
            }
            store.payload_bytes = store.payload_bytes.saturating_add(entry_bytes);
        }

        if cursor != payload.len() {
            return Err(RecallError::Corrupt {
                path: path.to_path_buf(),
                reason: format!(
                    "trailing unconsumed payload bytes ({} unread)",
                    payload.len().saturating_sub(cursor)
                ),
            });
        }

        store.tick = max_tick.saturating_add(1);
        store.evict_to_budget();
        Ok(store)
    }
}

fn read_u16_le(buf: &[u8], offset: usize) -> Result<u16, RecallError> {
    let slice = buf
        .get(offset..offset + 2)
        .ok_or_else(|| RecallError::Corrupt {
            path: PathBuf::new(),
            reason: "unexpected EOF reading u16".into(),
        })?;
    let mut arr = [0u8; 2];
    arr.copy_from_slice(slice);
    Ok(u16::from_le_bytes(arr))
}

fn read_u32_le(buf: &[u8], offset: usize) -> Result<u32, RecallError> {
    let slice = buf
        .get(offset..offset + 4)
        .ok_or_else(|| RecallError::Corrupt {
            path: PathBuf::new(),
            reason: "unexpected EOF reading u32".into(),
        })?;
    let mut arr = [0u8; 4];
    arr.copy_from_slice(slice);
    Ok(u32::from_le_bytes(arr))
}

fn read_u64_le(buf: &[u8], offset: usize) -> Result<u64, RecallError> {
    let slice = buf
        .get(offset..offset + 8)
        .ok_or_else(|| RecallError::Corrupt {
            path: PathBuf::new(),
            reason: "unexpected EOF reading u64".into(),
        })?;
    let mut arr = [0u8; 8];
    arr.copy_from_slice(slice);
    Ok(u64::from_le_bytes(arr))
}

fn unique_temp_sibling(path: &Path) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("recall.pmrc");
    path.with_file_name(format!(".{name}.tmp.{pid}.{seq}"))
}

fn write_private_temp_file(tmp_path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600);
    }
    let mut file = opts.open(tmp_path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
    }
    file.write_all(bytes)?;
    file.flush()?;
    file.sync_all()?;
    Ok(())
}

fn verify_file_security_and_size(path: &Path, max_disk_bytes: u64) -> Result<(), RecallError> {
    let meta = fs::symlink_metadata(path).map_err(|source| RecallError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if !meta.file_type().is_file() {
        return Err(RecallError::NotRegularFile {
            path: path.to_path_buf(),
        });
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        let mode = meta.mode() & 0o777;
        if (mode & 0o177) != 0 {
            return Err(RecallError::InsecurePermissions {
                path: path.to_path_buf(),
                mode,
            });
        }
    }
    if meta.len() > max_disk_bytes {
        return Err(RecallError::FileTooLarge {
            path: path.to_path_buf(),
            actual_bytes: meta.len(),
            max_bytes: max_disk_bytes,
        });
    }
    Ok(())
}
