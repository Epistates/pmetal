//! Streaming shard reader for pretraining-scale data.
//!
//! # Shard format
//!
//! Each shard file is a sequence of variable-length document records:
//!
//! ```text
//! [ u32 doc_len ][ u32 token_0 ][ u32 token_1 ] ... [ u32 token_(doc_len-1) ]
//! [ u32 doc_len ][ u32 token_0 ] ...
//! ```
//!
//! All integers are little-endian. A `doc_len` of zero is silently skipped.
//!
//! # Packing strategy
//!
//! Documents are concatenated into fixed-length sequences separated by
//! `eos_token_id`. When a doc is larger than the remaining space in a sequence
//! only the first `space` tokens are taken; the cursor is left pointing to the
//! remainder so the next sequence picks it up without re-reading the header.
//!
//! # Resume
//!
//! The iterator yields a [`StreamPosition`] alongside every batch. The position
//! encodes both the cursor byte offset and `tokens_remaining_in_doc`, which
//! together fully describe the reader state at a batch boundary. Resuming with
//! this position reproduces the identical token stream.
//!
//! # Example
//!
//! ```no_run
//! use pmetal_data::streaming::{StreamConfig, StreamingShardReader};
//! use std::path::PathBuf;
//!
//! let cfg = StreamConfig {
//!     shard_paths: vec![PathBuf::from("shard_000.bin")],
//!     seq_len: 2048,
//!     batch_size: 4,
//!     eos_token_id: 2,
//!     resume_from: None,
//! };
//!
//! let mut reader = StreamingShardReader::new(cfg).unwrap();
//! let (batch, pos) = reader.next().unwrap();
//! // batch: Vec<Vec<u32>> with shape [batch_size][seq_len]
//! // pos: StreamPosition for checkpointing
//! ```

use std::fs::File;
use std::io;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::thread::{self, JoinHandle};

use memmap2::Mmap;

/// Default bounded prefetch queue depth for [`PrefetchIter`].
pub const DEFAULT_PREFETCH_DEPTH: usize = 4;

/// Bounded background prefetch iterator backed by `std::sync::mpsc::sync_channel`.
///
/// Overlaps CPU batch preparation, tokenization, and shard decoding with GPU
/// training steps while capping in-flight memory to `capacity` batches (4 by
/// default via [`PrefetchIter::new`]). Dropping the iterator closes the
/// receiver first so a producer blocked on a full channel exits promptly and
/// is joined cleanly without deadlocking.
pub struct PrefetchIter<T> {
    rx: Option<Receiver<T>>,
    worker: Option<JoinHandle<()>>,
}

impl<T: Send + 'static> PrefetchIter<T> {
    /// Spawn a background worker prefetching items from `iter` with the
    /// default bounded channel depth ([`DEFAULT_PREFETCH_DEPTH`] = 4).
    pub fn new<I>(iter: I) -> Self
    where
        I: Iterator<Item = T> + Send + 'static,
    {
        Self::with_capacity(iter, DEFAULT_PREFETCH_DEPTH)
    }

    /// Spawn a background worker prefetching items from `iter` with a bounded
    /// `sync_channel` of `capacity` (clamped to at least 1).
    pub fn with_capacity<I>(iter: I, capacity: usize) -> Self
    where
        I: Iterator<Item = T> + Send + 'static,
    {
        let (tx, rx) = mpsc::sync_channel(capacity.max(1));
        let worker = thread::Builder::new()
            .name("pmetal-prefetch".to_string())
            .spawn(move || {
                for item in iter {
                    if tx.send(item).is_err() {
                        break;
                    }
                }
            });
        match worker {
            Ok(handle) => Self {
                rx: Some(rx),
                worker: Some(handle),
            },
            Err(err) => {
                // If thread spawning fails (e.g. OS thread limit), fall back
                // cleanly by draining inline? Wait: we cannot hold `I` without
                // boxing; log the error and return an empty iterator rather
                // than panicking in production.
                tracing::error!("PrefetchIter failed to spawn worker thread: {err}");
                Self {
                    rx: None,
                    worker: None,
                }
            }
        }
    }
}

impl<T> Iterator for PrefetchIter<T> {
    type Item = T;

    fn next(&mut self) -> Option<Self::Item> {
        let rx = self.rx.as_ref()?;
        match rx.recv() {
            Ok(item) => Some(item),
            Err(_) => {
                self.rx = None;
                if let Some(handle) = self.worker.take() {
                    let _ = handle.join();
                }
                None
            }
        }
    }
}

impl<T> Drop for PrefetchIter<T> {
    fn drop(&mut self) {
        // Drop the receiver BEFORE joining the worker so a producer blocked on
        // a full `sync_channel` wakes immediately with `SendError` and exits.
        self.rx.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

// ─── Public types ─────────────────────────────────────────────────────────────

/// Position within the streaming corpus, used for deterministic resume.
///
/// Capture this from each yielded batch item and persist it to disk.
/// Pass it back as [`StreamConfig::resume_from`] to resume exactly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StreamPosition {
    /// Index of the shard currently being read.
    pub shard_idx: usize,
    /// Byte offset within `shard_idx`.  When `tokens_remaining_in_doc > 0`,
    /// this points to the first byte of the remaining tokens of the
    /// partially-consumed document (the header has already been parsed).
    /// When `tokens_remaining_in_doc == 0`, this points to the next record
    /// header (or EOF).
    pub byte_offset: usize,
    /// Number of tokens left in the currently-open document.  Zero means the
    /// cursor is at a record boundary.
    pub tokens_remaining_in_doc: usize,
}

/// Configuration for the streaming shard reader.
#[derive(Debug, Clone)]
pub struct StreamConfig {
    /// Ordered list of shard file paths.
    pub shard_paths: Vec<PathBuf>,
    /// Target sequence length (tokens) for each packed sequence.
    pub seq_len: usize,
    /// Number of sequences per yielded batch.
    pub batch_size: usize,
    /// Token ID inserted between documents within a packed sequence.
    pub eos_token_id: u32,
    /// Optional resume position.
    pub resume_from: Option<StreamPosition>,
}

// ─── Errors ───────────────────────────────────────────────────────────────────

/// Errors produced by the streaming reader.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum StreamError {
    /// No shard paths were provided.
    #[error("shard_paths must not be empty")]
    NoShards,
    /// Invalid streaming configuration (e.g., zero `seq_len` or `batch_size`).
    #[error("invalid stream config: {0}")]
    InvalidConfig(String),
    /// A shard file could not be opened or memory-mapped.
    #[error("failed to open shard {path}: {source}")]
    ShardOpen {
        /// Path that failed.
        path: PathBuf,
        /// Underlying OS error.
        source: io::Error,
    },
    /// The resume position points beyond the end of the shard.
    #[error("resume byte_offset {offset} exceeds shard size {size} for shard {idx}")]
    ResumeOutOfBounds {
        /// Shard index.
        idx: usize,
        /// Requested byte offset.
        offset: usize,
        /// Actual shard byte length.
        size: usize,
    },
    /// A shard ends inside a record: a tokenization run that was interrupted
    /// or a copy that was cut short. Reading on would silently drop the
    /// tail of the corpus.
    #[error(
        "shard {path} is truncated: the record at byte {offset} claims {claimed} tokens \
         but only {available} bytes remain"
    )]
    TruncatedRecord {
        /// Path of the shard.
        path: PathBuf,
        /// Byte offset of the record's length header.
        offset: usize,
        /// Tokens the header claims.
        claimed: usize,
        /// Bytes left in the file after the header.
        available: usize,
    },
}

/// One row of a packed batch: `seq_len` tokens, and where the documents in it
/// begin and end.
///
/// A row is documents laid end to end, an end-of-sequence token after each
/// document that is followed by another in the row. `doc_lengths` has one
/// entry per document, or per fragment of one at the start of a row (the rest
/// of a document the previous row ended inside) or its end; each counts its
/// own end-of-sequence token, so the entries sum to `tokens.len()`. They are
/// what a block-diagonal attention mask and per-document positions need to
/// keep documents from attending to each other.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct PackedRow {
    /// The row's tokens.
    pub tokens: Vec<u32>,
    /// Length of each document (fragment) in the row, its separator included.
    pub doc_lengths: Vec<usize>,
}

// ─── Internal shard cursor ────────────────────────────────────────────────────

/// Memory-mapped shard with record-level and token-level read state.
///
/// `byte_offset` always points to the next byte to read. When
/// `tokens_in_current_doc > 0`, that byte is the first token of the
/// remaining portion of the open document. When `tokens_in_current_doc == 0`,
/// that byte is the first byte of a `doc_len` record header (or EOF).
struct ShardCursor {
    path: PathBuf,
    mmap: Option<Mmap>,
    byte_offset: usize,
    tokens_in_current_doc: usize,
}

impl ShardCursor {
    fn new(path: PathBuf, byte_offset: usize, tokens_in_current_doc: usize) -> Self {
        Self {
            path,
            mmap: None,
            byte_offset,
            tokens_in_current_doc,
        }
    }

    #[allow(unsafe_code)]
    fn ensure_mapped(&mut self) -> Result<(), StreamError> {
        if self.mmap.is_some() {
            return Ok(());
        }
        let file = File::open(&self.path).map_err(|e| StreamError::ShardOpen {
            path: self.path.clone(),
            source: e,
        })?;
        // SAFETY: read-only mapping; file must not be truncated while live.
        let mmap = unsafe {
            Mmap::map(&file).map_err(|e| StreamError::ShardOpen {
                path: self.path.clone(),
                source: e,
            })?
        };
        self.mmap = Some(mmap);
        Ok(())
    }

    fn mapped_len(&self) -> usize {
        self.mmap.as_ref().map_or(0, |m| m.len())
    }

    fn is_at_eof(&self) -> bool {
        self.mmap
            .as_ref()
            .is_none_or(|m| self.byte_offset >= m.len())
    }

    /// Parse the next non-empty `doc_len` record header.
    ///
    /// On success, `tokens_in_current_doc` is set to the document length and
    /// `byte_offset` points to the first token.  Returns `false` at the end of
    /// the shard.
    ///
    /// # Errors
    /// [`StreamError::TruncatedRecord`] when the shard ends inside a record
    /// (a header cut short, or fewer tokens than it claims).
    fn open_next_doc(&mut self) -> Result<bool, StreamError> {
        let data = match self.mmap.as_ref() {
            Some(m) => m.as_ref(),
            None => return Ok(false),
        };
        loop {
            if self.byte_offset == data.len() {
                return Ok(false);
            }
            let header_at = self.byte_offset;
            let truncated = |claimed: usize, available: usize| StreamError::TruncatedRecord {
                path: self.path.clone(),
                offset: header_at,
                claimed,
                available,
            };
            let Some(header) = data.get(header_at..header_at + 4) else {
                return Err(truncated(0, data.len() - header_at));
            };
            let doc_len = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
            let payload_start = header_at + 4;
            if doc_len == 0 {
                self.byte_offset = payload_start;
                continue; // skip zero-length records
            }
            let available = data.len() - payload_start;
            let needed = doc_len
                .checked_mul(4)
                .ok_or_else(|| truncated(doc_len, available))?;
            if needed > available {
                return Err(truncated(doc_len, available));
            }
            // Advance cursor ONLY after validating the complete record fits, so
            // a fault leaves the reader sitting at `header_at`.
            self.byte_offset = payload_start;
            self.tokens_in_current_doc = doc_len;
            return Ok(true);
        }
    }

    /// Read up to `max_tokens` from the current document into `out`.
    ///
    /// Returns the number actually written (may be less if the doc ends).
    fn read_tokens(&mut self, max_tokens: usize, out: &mut Vec<u32>) -> usize {
        if max_tokens == 0 || self.tokens_in_current_doc == 0 {
            return 0;
        }
        let data = match self.mmap.as_ref() {
            Some(m) => m.as_ref(),
            None => return 0,
        };
        let avail_tokens = data.len().saturating_sub(self.byte_offset) / 4;
        let take = max_tokens.min(self.tokens_in_current_doc).min(avail_tokens);
        if take == 0 {
            self.tokens_in_current_doc = 0;
            return 0;
        }
        let end = self.byte_offset + take * 4;
        out.extend(
            data[self.byte_offset..end]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c)),
        );
        self.byte_offset = end;
        self.tokens_in_current_doc -= take;
        take
    }
}

// ─── Streaming iterator ───────────────────────────────────────────────────────

/// Iterator that yields `(batch, position)` pairs.
///
/// The batch is a `Vec<Vec<u32>>` of shape `[batch_size][seq_len]`.
/// The position is suitable for checkpointing and resume.
///
/// The iterator wraps at epoch boundaries and is effectively infinite unless
/// the corpus is empty, in which case it returns `None` immediately.
pub struct StreamingShardReader {
    config: StreamConfig,
    /// Canonical index into `config.shard_paths`.
    shard_idx: usize,
    /// Ordered canonical shard indices assigned to this rank for the current epoch.
    active_shard_order: Vec<usize>,
    /// Index into `active_shard_order`.
    order_pos: usize,
    /// Distributed shard rank (0-indexed).
    rank: usize,
    /// Total distributed shard world size (>= 1).
    world_size: usize,
    /// Optional base seed for deterministic per-epoch shard shuffling.
    shuffle_seed: Option<u64>,
    /// Current epoch number (increments whenever `active_shard_order` wraps).
    epoch: u64,
    cursor: ShardCursor,
    /// True when we're at the start of a new packed sequence (no EOS before
    /// the first document fragment).
    at_sequence_start: bool,
}

fn shard_order_for_epoch(
    num_shards: usize,
    rank: usize,
    world_size: usize,
    shuffle_seed: Option<u64>,
    epoch: u64,
) -> Vec<usize> {
    let mut base: Vec<usize> = match shuffle_seed {
        Some(seed) => {
            let mixed = seed ^ epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            crate::shuffle::shuffled_indices(num_shards, mixed)
        }
        None => (0..num_shards).collect(),
    };
    if world_size <= 1 {
        return base;
    }
    if num_shards < world_size {
        return vec![base[rank % num_shards]];
    }
    base = base
        .into_iter()
        .enumerate()
        .filter_map(|(i, idx)| (i % world_size == rank).then_some(idx))
        .collect();
    base
}

impl StreamingShardReader {
    /// Create a new reader.  Opens the resume shard for validation if needed.
    pub fn new(config: StreamConfig) -> Result<Self, StreamError> {
        if config.shard_paths.is_empty() {
            return Err(StreamError::NoShards);
        }
        if config.seq_len == 0 || config.batch_size == 0 {
            return Err(StreamError::InvalidConfig(format!(
                "seq_len ({}) and batch_size ({}) must both be >= 1",
                config.seq_len, config.batch_size
            )));
        }

        let (shard_idx, byte_offset, tokens_remaining) = match config.resume_from {
            Some(ref pos) => {
                if pos.shard_idx >= config.shard_paths.len() {
                    return Err(StreamError::ResumeOutOfBounds {
                        idx: pos.shard_idx,
                        offset: pos.byte_offset,
                        size: config.shard_paths.len(),
                    });
                }
                (pos.shard_idx, pos.byte_offset, pos.tokens_remaining_in_doc)
            }
            None => (0, 0, 0),
        };

        let mut cursor = ShardCursor::new(
            config.shard_paths[shard_idx].clone(),
            byte_offset,
            tokens_remaining,
        );

        if byte_offset > 0 || tokens_remaining > 0 {
            cursor.ensure_mapped()?;
            let shard_size = cursor.mapped_len();
            let remaining_bytes = tokens_remaining.checked_mul(4);
            let end_offset = remaining_bytes.and_then(|b| byte_offset.checked_add(b));
            if byte_offset > shard_size || end_offset.is_none_or(|end| end > shard_size) {
                return Err(StreamError::ResumeOutOfBounds {
                    idx: shard_idx,
                    offset: byte_offset,
                    size: shard_size,
                });
            }
        }

        let active_shard_order: Vec<usize> = (0..config.shard_paths.len()).collect();
        let order_pos = shard_idx;

        Ok(Self {
            config,
            shard_idx,
            active_shard_order,
            order_pos,
            rank: 0,
            world_size: 1,
            shuffle_seed: None,
            epoch: 0,
            cursor,
            at_sequence_start: true,
        })
    }

    /// Partition shards across `world_size` distributed ranks so each rank
    /// streams a disjoint subset of shards (wrapping if fewer shards than ranks).
    pub fn with_sharding(mut self, rank: usize, world_size: usize) -> Result<Self, StreamError> {
        if world_size == 0 || rank >= world_size {
            return Err(StreamError::InvalidConfig(format!(
                "rank ({rank}) must be < world_size ({world_size}) with world_size >= 1"
            )));
        }
        self.rank = rank;
        self.world_size = world_size;
        self.rebuild_order();
        Ok(self)
    }

    /// Deterministically shuffle shard order at every epoch boundary using
    /// `seed` and starting at `epoch`.
    pub fn with_epoch_shuffle(mut self, seed: u64, epoch: u64) -> Self {
        self.shuffle_seed = Some(seed);
        self.epoch = epoch;
        self.rebuild_order();
        self
    }

    fn rebuild_order(&mut self) {
        self.active_shard_order = shard_order_for_epoch(
            self.config.shard_paths.len(),
            self.rank,
            self.world_size,
            self.shuffle_seed,
            self.epoch,
        );
        if self.config.resume_from.is_some()
            && let Some(pos) = self
                .active_shard_order
                .iter()
                .position(|&idx| idx == self.shard_idx)
        {
            self.order_pos = pos;
        } else {
            self.order_pos = 0;
            self.shard_idx = self.active_shard_order[0];
            self.cursor = ShardCursor::new(self.config.shard_paths[self.shard_idx].clone(), 0, 0);
        }
    }

    /// Current rank index (0-based).
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Configured world size.
    pub fn world_size(&self) -> usize {
        self.world_size
    }

    /// Current epoch index (incremented on shard wrap-around).
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Advance to the next shard in this rank's active order (reshuffling on
    /// epoch wrap-around when epoch shuffling is enabled).
    fn advance_shard(&mut self) -> Result<(), StreamError> {
        self.order_pos += 1;
        if self.order_pos >= self.active_shard_order.len() {
            self.order_pos = 0;
            self.epoch = self.epoch.wrapping_add(1);
            if self.shuffle_seed.is_some() {
                self.active_shard_order = shard_order_for_epoch(
                    self.config.shard_paths.len(),
                    self.rank,
                    self.world_size,
                    self.shuffle_seed,
                    self.epoch,
                );
            }
        }
        self.shard_idx = self.active_shard_order[self.order_pos];
        self.cursor = ShardCursor::new(self.config.shard_paths[self.shard_idx].clone(), 0, 0);
        self.cursor.ensure_mapped()
    }

    /// Ensure `cursor.tokens_in_current_doc > 0`.
    ///
    /// Opens the next doc header (possibly spanning shard boundaries) until
    /// one is found.  Returns `false` only if this rank's assigned shards are
    /// all empty.
    fn ensure_doc(&mut self) -> Result<bool, StreamError> {
        if self.cursor.tokens_in_current_doc > 0 {
            return Ok(true);
        }

        let max_advances = self.active_shard_order.len();
        let mut advances = 0usize;

        loop {
            self.cursor.ensure_mapped()?;

            if !self.cursor.is_at_eof() && self.cursor.open_next_doc()? {
                return Ok(true);
            }

            if advances >= max_advances {
                return Ok(false);
            }
            // Shard exhausted — move on.
            self.advance_shard()?;
            advances += 1;
        }
    }

    /// Capture the reader state as a [`StreamPosition`].
    pub fn checkpoint(&self) -> StreamPosition {
        StreamPosition {
            shard_idx: self.shard_idx,
            byte_offset: self.cursor.byte_offset,
            tokens_remaining_in_doc: self.cursor.tokens_in_current_doc,
        }
    }

    /// Fill one `seq_len`-length row from the document stream.
    fn fill_sequence(&mut self) -> Result<Option<PackedRow>, StreamError> {
        let seq_len = self.config.seq_len;
        let eos = self.config.eos_token_id;
        let mut seq = Vec::with_capacity(seq_len);
        let mut doc_lengths = Vec::new();
        let mut doc_start = 0;

        while seq.len() < seq_len {
            // Check whether the previous doc was exhausted (tokens == 0)
            // before we try to open the next one.
            let prev_exhausted = self.cursor.tokens_in_current_doc == 0;

            if !self.ensure_doc()? {
                return Ok(None); // empty corpus
            }

            // Insert EOS separator when transitioning from one doc to the
            // next, but not at the very start of a new packed sequence. The
            // separator closes the document before it.
            if prev_exhausted && !self.at_sequence_start && seq.len() < seq_len {
                seq.push(eos);
                doc_lengths.push(seq.len() - doc_start);
                doc_start = seq.len();
            }
            self.at_sequence_start = false;

            let space = seq_len - seq.len();
            self.cursor.read_tokens(space, &mut seq);
            // If tokens_in_current_doc == 0 after the read, the doc was fully
            // consumed; the next loop iteration opens the next one.
        }
        if seq.len() > doc_start {
            doc_lengths.push(seq.len() - doc_start);
        }

        self.at_sequence_start = true;
        Ok(Some(PackedRow {
            tokens: seq,
            doc_lengths,
        }))
    }

    /// The next `batch_size` rows with their document boundaries, and the
    /// position to resume after them. `None` only for an empty corpus: the
    /// stream wraps around at the end of the last shard.
    ///
    /// # Errors
    /// A shard that cannot be opened, or that is truncated mid-record. The
    /// rows of the batch read before the error are lost and the reader sits
    /// at the fault, so it fails again on the next call: a shard in that state
    /// has to be repaired or left out.
    pub fn try_next_rows(&mut self) -> Result<Option<RowsBatch>, StreamError> {
        let mut rows = Vec::with_capacity(self.config.batch_size);
        while rows.len() < self.config.batch_size {
            match self.fill_sequence()? {
                Some(row) => rows.push(row),
                None => return Ok(None),
            }
        }
        Ok(Some((rows, self.checkpoint())))
    }

    /// Like [`try_next_rows`](Self::try_next_rows), without the boundaries:
    /// `batch_size` rows of `seq_len` tokens.
    pub fn try_next_batch(&mut self) -> Result<Option<TokenBatch>, StreamError> {
        Ok(self
            .try_next_rows()?
            .map(|(rows, position)| (rows.into_iter().map(|row| row.tokens).collect(), position)))
    }

    /// Wrap this streaming reader in a bounded background [`PrefetchIter`]
    /// yielding `(tokens, position)` batches.
    pub fn prefetch(self, capacity: usize) -> PrefetchIter<TokenBatch> {
        PrefetchIter::with_capacity(self, capacity)
    }

    /// Wrap this streaming reader in a bounded background [`PrefetchIter`]
    /// yielding `Result<RowsBatch, StreamError>` so callers receive both
    /// document boundaries and explicit shard I/O errors.
    pub fn prefetch_rows(self, capacity: usize) -> PrefetchIter<Result<RowsBatch, StreamError>> {
        PrefetchIter::with_capacity(
            StreamingRowsIter {
                reader: self,
                done: false,
            },
            capacity,
        )
    }
}

struct StreamingRowsIter {
    reader: StreamingShardReader,
    done: bool,
}

impl Iterator for StreamingRowsIter {
    type Item = Result<RowsBatch, StreamError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        match self.reader.try_next_rows() {
            Ok(Some(batch)) => Some(Ok(batch)),
            Ok(None) => {
                self.done = true;
                None
            }
            Err(err) => {
                self.done = true;
                Some(Err(err))
            }
        }
    }
}

/// A batch of `[batch_size][seq_len]` tokens and the position to resume after
/// it.
pub type TokenBatch = (Vec<Vec<u32>>, StreamPosition);

/// A batch of [`PackedRow`]s and the position to resume after it.
pub type RowsBatch = (Vec<PackedRow>, StreamPosition);

impl Iterator for StreamingShardReader {
    type Item = TokenBatch;

    /// A shard error ends the iteration after logging it, which is
    /// indistinguishable from an empty corpus: use
    /// [`try_next_batch`](StreamingShardReader::try_next_batch) to see it.
    fn next(&mut self) -> Option<Self::Item> {
        match self.try_next_batch() {
            Ok(batch) => batch,
            Err(e) => {
                tracing::error!("StreamingShardReader: {e}");
                None
            }
        }
    }
}

// ─── Shard writer helper ──────────────────────────────────────────────────────

/// What [`tokenize_corpus`] wrote.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct CorpusStats {
    /// Documents tokenized into shards.
    pub documents: u64,
    /// Tokens in them.
    pub tokens: u64,
    /// Shard files written.
    pub shards: usize,
    /// Rows left out: unreadable, without the text column, or empty.
    pub skipped: u64,
}

/// Batch encoding without special tokens for pretraining shards.
pub trait CorpusTokenizer {
    /// Return token IDs for each input document in order.
    fn encode_documents(&self, texts: Vec<&str>) -> pmetal_core::Result<Vec<Vec<u32>>>;
}

impl CorpusTokenizer for crate::TokenizerEngine {
    fn encode_documents(&self, texts: Vec<&str>) -> pmetal_core::Result<Vec<Vec<u32>>> {
        self.batch(texts, false)
    }
}

impl CorpusTokenizer for tokenizers_legacy::Tokenizer {
    fn encode_documents(&self, texts: Vec<&str>) -> pmetal_core::Result<Vec<Vec<u32>>> {
        crate::tokenizer::engine::legacy_batch(self, texts, false)
    }
}

/// Tokenize the text column of a dataset into shards a
/// [`StreamingShardReader`] reads.
///
/// `input` is anything [`crate::rows`] reads: JSONL, JSON, Parquet, Arrow,
/// CSV, or a directory of shards. Rows are read and tokenized (in parallel)
/// in bounded chunks and written out `docs_per_shard` documents at a time as
/// `shard_00000.bin`, `shard_00001.bin`, ..., so memory holds a shard's tokens
/// and a chunk of text whatever the corpus size. Tokens are encoded without
/// special tokens: a pretraining loop adds its separators when it packs.
///
/// A row that cannot be read, has no text in `text_column`, or tokenizes to
/// nothing is skipped and counted (a few bad lines are routine in a
/// web-scale corpus); a corpus where every row is bad is an error.
/// `progress` is called with the number of rows read so far after each chunk.
///
/// # Errors
/// An unreadable input, a tokenizer failure, a shard that cannot be written,
/// or a corpus with no usable document.
pub fn tokenize_corpus(
    input: impl AsRef<std::path::Path>,
    output_dir: &std::path::Path,
    tokenizer: &impl CorpusTokenizer,
    text_column: &str,
    docs_per_shard: usize,
    mut progress: impl FnMut(u64),
) -> pmetal_core::Result<CorpusStats> {
    use crate::rows::RowReader;
    use pmetal_core::PMetalError;

    const CHUNK_ROWS: usize = 2048;
    let docs_per_shard = docs_per_shard.max(1);
    std::fs::create_dir_all(output_dir)?;

    let mut reader = RowReader::open(input)?;
    let mut stats = CorpusStats::default();
    let mut shard: Vec<Vec<u32>> = Vec::new();
    let mut rows_read = 0u64;
    let mut warned = 0usize;

    let flush = |shard: &mut Vec<Vec<u32>>, index: usize| -> pmetal_core::Result<()> {
        let docs: Vec<&[u32]> = shard.iter().map(Vec::as_slice).collect();
        let path = output_dir.join(format!("shard_{index:05}.bin"));
        write_shard(&path, &docs)?;
        shard.clear();
        Ok(())
    };

    loop {
        let mut texts: Vec<String> = Vec::with_capacity(CHUNK_ROWS);
        let mut chunk_rows = 0usize;
        for row in reader.by_ref().take(CHUNK_ROWS) {
            chunk_rows += 1;
            match row {
                Ok(row) => match row.get(text_column).and_then(|v| v.as_str()) {
                    Some(text) if !text.is_empty() => texts.push(text.to_owned()),
                    _ => stats.skipped += 1,
                },
                Err(e) => {
                    if warned < 5 {
                        tracing::warn!("Skipping a row: {e}");
                        warned += 1;
                    }
                    stats.skipped += 1;
                }
            }
        }
        if chunk_rows == 0 {
            break;
        }
        rows_read += chunk_rows as u64;

        for ids in tokenizer.encode_documents(texts.iter().map(String::as_str).collect())? {
            if ids.is_empty() {
                stats.skipped += 1;
                continue;
            }
            stats.tokens += ids.len() as u64;
            stats.documents += 1;
            shard.push(ids);
            if shard.len() >= docs_per_shard {
                flush(&mut shard, stats.shards)?;
                stats.shards += 1;
            }
        }
        progress(rows_read);
    }
    if !shard.is_empty() {
        flush(&mut shard, stats.shards)?;
        stats.shards += 1;
    }
    if stats.documents == 0 {
        return Err(PMetalError::InvalidArgument(format!(
            "no document to tokenize: {} row(s) read, none with text in column '{text_column}'",
            rows_read
        )));
    }
    Ok(stats)
}

/// Write a sequence of documents to a shard file.
///
/// Each document is encoded as `[u32 doc_len][u32 token_0 .. u32 token_N-1]`
/// in little-endian byte order.
///
/// The shard appears at `path` complete or not at all: it is written beside
/// it and renamed into place, so a run interrupted mid-write leaves no
/// truncated shard for a reader to trip over.
///
/// # Errors
/// An I/O error, or a document of more than `u32::MAX` tokens (its length
/// would not fit the record header).
pub fn write_shard(path: &std::path::Path, docs: &[&[u32]]) -> io::Result<()> {
    use std::io::Write;
    let mut partial = path.as_os_str().to_owned();
    partial.push(".partial");
    let partial = PathBuf::from(partial);
    let write = || -> io::Result<()> {
        let mut f = std::io::BufWriter::with_capacity(256 * 1024, File::create(&partial)?);
        for doc in docs {
            let len = u32::try_from(doc.len()).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "a document of {} tokens does not fit a shard record",
                        doc.len()
                    ),
                )
            })?;
            f.write_all(&len.to_le_bytes())?;
            for &tok in *doc {
                f.write_all(&tok.to_le_bytes())?;
            }
        }
        f.flush()?;
        f.get_ref().sync_all()
    };
    match write().and_then(|()| std::fs::rename(&partial, path)) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = std::fs::remove_file(&partial);
            Err(e)
        }
    }
}

/// Byte-offset descriptor for a single non-empty document inside a binary shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardDocSpan {
    /// Byte offset of the first `u32` token payload (immediately past the 4-byte header).
    pub payload_offset: usize,
    /// Number of `u32` tokens in this document.
    pub token_count: usize,
}

/// Scan a raw binary pretraining shard buffer and return every non-empty
/// document's payload byte offset and token count, validating record integrity.
pub fn scan_shard_doc_spans(
    data: &[u8],
    path: impl Into<PathBuf>,
) -> Result<Vec<ShardDocSpan>, StreamError> {
    let path = path.into();
    let mut spans = Vec::new();
    let mut offset = 0usize;
    while offset < data.len() {
        let header_at = offset;
        let truncated = |claimed: usize, available: usize| StreamError::TruncatedRecord {
            path: path.clone(),
            offset: header_at,
            claimed,
            available,
        };
        let Some(header) = data.get(header_at..header_at + 4) else {
            return Err(truncated(0, data.len() - header_at));
        };
        let doc_len = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
        let payload_start = header_at + 4;
        if doc_len == 0 {
            offset = payload_start;
            continue;
        }
        let available = data.len() - payload_start;
        let needed = doc_len
            .checked_mul(4)
            .ok_or_else(|| truncated(doc_len, available))?;
        if needed > available {
            return Err(truncated(doc_len, available));
        }
        spans.push(ShardDocSpan {
            payload_offset: payload_start,
            token_count: doc_len,
        });
        offset = payload_start + needed;
    }
    Ok(spans)
}

/// Partition the documents of a binary shard across `workers` CPU threads
/// using token-count-balanced [`crate::cpu_grid::CpuGrid`] scheduling so
/// heavy-tail long documents never stall sibling workers.
pub fn partition_shard_docs(
    data: &[u8],
    path: impl Into<PathBuf>,
    workers: usize,
) -> Result<(Vec<ShardDocSpan>, crate::cpu_grid::CpuGridPlan), StreamError> {
    let spans = scan_shard_doc_spans(data, path)?;
    let prefix = crate::cpu_grid::CpuGrid::build_prefix_weights(&spans, |s| s.token_count as u64);
    let plan = crate::cpu_grid::CpuGrid::plan_from_prefix(&prefix, workers);
    Ok((spans, plan))
}

#[cfg(test)]
mod prefetch_tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    #[test]
    fn prefetch_iter_preserves_order_and_respects_bounded_backpressure() {
        let produced = Arc::new(AtomicUsize::new(0));
        let produced_bg = Arc::clone(&produced);
        let source = (0..20usize).map(move |i| {
            produced_bg.fetch_add(1, Ordering::SeqCst);
            i * 3
        });
        let mut prefetched = PrefetchIter::with_capacity(source, 4);
        // Give the background worker a moment to fill the 4-slot sync_channel
        // (plus at most 1 item currently blocked in `tx.send`).
        std::thread::sleep(Duration::from_millis(20));
        let in_flight = produced.load(Ordering::SeqCst);
        assert!(
            in_flight <= 5,
            "bounded sync_channel(4) should cap lookahead to <= 5 items, got {in_flight}"
        );

        let collected: Vec<usize> = prefetched.by_ref().collect();
        let expected: Vec<usize> = (0..20).map(|i| i * 3).collect();
        assert_eq!(collected, expected);
    }

    #[test]
    fn prefetch_iter_early_drop_terminates_infinite_producer_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let shard = dir.path().join("shard_00000.bin");
        write_shard(&shard, &[&[10, 11, 12, 13, 14, 15]]).unwrap();

        let cfg = StreamConfig {
            shard_paths: vec![shard],
            seq_len: 4,
            batch_size: 2,
            eos_token_id: 2,
            resume_from: None,
        };
        let mut direct = StreamingShardReader::new(cfg.clone()).unwrap();
        let expected: Vec<TokenBatch> = (&mut direct).take(3).collect();

        let reader = StreamingShardReader::new(cfg).unwrap();
        // StreamingShardReader is infinite (wraps epochs); taking 3 items and
        // dropping PrefetchIter must wake and join the blocked worker without hanging.
        let prefetched: Vec<TokenBatch> = reader.prefetch(DEFAULT_PREFETCH_DEPTH).take(3).collect();
        assert_eq!(prefetched, expected);
    }

    #[test]
    fn prefetch_rows_propagates_truncated_shard_error() {
        let dir = tempfile::tempdir().unwrap();
        let shard = dir.path().join("bad.bin");
        // Header claims 100 tokens, file only has 4 payload bytes.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&100u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        std::fs::write(&shard, bytes).unwrap();

        let cfg = StreamConfig {
            shard_paths: vec![shard],
            seq_len: 4,
            batch_size: 1,
            eos_token_id: 2,
            resume_from: None,
        };
        let reader = StreamingShardReader::new(cfg).unwrap();
        let mut iter = reader.prefetch_rows(2);
        let first = iter.next().expect("error item yielded");
        assert!(matches!(first, Err(StreamError::TruncatedRecord { .. })));
        assert!(iter.next().is_none(), "stream stops after error");
    }

    #[test]
    fn streaming_reader_sharding_and_epoch_shuffle_partition_and_advance_epoch() {
        let dir = tempfile::tempdir().unwrap();
        let mut shards = Vec::new();
        for i in 0..4u32 {
            let p = dir.path().join(format!("shard_{i:02}.bin"));
            write_shard(&p, &[&[100 + i, 100 + i, 100 + i, 100 + i]]).unwrap();
            shards.push(p);
        }
        let cfg = StreamConfig {
            shard_paths: shards,
            seq_len: 4,
            batch_size: 1,
            eos_token_id: 2,
            resume_from: None,
        };

        // Invalid rank/world_size rejected.
        assert!(
            StreamingShardReader::new(cfg.clone())
                .unwrap()
                .with_sharding(2, 2)
                .is_err()
        );
        assert!(
            StreamingShardReader::new(cfg.clone())
                .unwrap()
                .with_sharding(0, 0)
                .is_err()
        );

        // Disjoint shards across 2 ranks.
        let mut r0 = StreamingShardReader::new(cfg.clone())
            .unwrap()
            .with_sharding(0, 2)
            .unwrap()
            .with_epoch_shuffle(123, 0);
        let mut r1 = StreamingShardReader::new(cfg.clone())
            .unwrap()
            .with_sharding(1, 2)
            .unwrap()
            .with_epoch_shuffle(123, 0);
        let mut seen = Vec::new();
        for _ in 0..2 {
            seen.push(r0.try_next_batch().unwrap().unwrap().0[0][0]);
            seen.push(r1.try_next_batch().unwrap().unwrap().0[0][0]);
        }
        seen.sort_unstable();
        assert_eq!(seen, vec![100, 101, 102, 103]);

        // Wrapping past the rank's 2 shards increments epoch and reshuffles deterministically.
        assert_eq!(r0.epoch(), 0);
        let _ = r0.try_next_batch().unwrap().unwrap();
        assert_eq!(r0.epoch(), 1);
    }

    #[test]
    fn partition_shard_docs_balances_heavy_tail_documents_by_token_count() {
        let dir = tempfile::tempdir().unwrap();
        let shard = dir.path().join("skewed_shard.bin");
        let short = vec![7u32; 16];
        let long = vec![9u32; 4096];
        let mut doc_refs: Vec<&[u32]> = Vec::new();
        for _ in 0..56 {
            doc_refs.push(&short);
        }
        for _ in 0..8 {
            doc_refs.push(&long);
        }
        write_shard(&shard, &doc_refs).unwrap();
        let raw = std::fs::read(&shard).unwrap();

        let (spans, plan) = partition_shard_docs(&raw, &shard, 8).unwrap();
        assert_eq!(spans.len(), 64);
        assert_eq!(plan.mode(), crate::cpu_grid::PartitionMode::WeightBalanced);
        assert!(plan.probe().is_skewed);
        // All 8 long documents are prioritized at the front of the LPT schedule.
        for s in &plan.slices()[..8] {
            assert!(s.weight >= 4096, "expected long doc first, got {s:?}");
        }
    }
}
