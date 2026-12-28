//! DataLoader for creating training batches.

use pmetal_runtime::compat::{Array, ops as mlx_ops};
use std::sync::Arc;

use super::{IGNORE_INDEX, Sample, TrainingDataset};
use crate::image_processing::FixedSizeImageProcessor;

/// Errors produced while constructing a training batch.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DataLoaderError {
    /// Failed to convert batch contents into MLX arrays.
    #[error("failed to create MLX arrays for batch: {0}")]
    Mlx(#[from] pmetal_runtime::compat::Exception),
    /// Failed to preprocess an image for a multimodal sample.
    #[error("failed to preprocess image for sample {sample_index} at {path}: {source}")]
    ImagePreprocess {
        /// Index of the failing sample within the batch.
        sample_index: usize,
        /// Path of the image that failed preprocessing.
        path: std::path::PathBuf,
        /// Underlying MLX/image-processing failure.
        source: pmetal_runtime::compat::Exception,
    },
    /// Multimodal batches require image data for every sample.
    #[error("sample {sample_index} is missing images in a multimodal batch")]
    MissingImages {
        /// Index of the sample missing image data.
        sample_index: usize,
    },
    /// The fixed-size image path takes one image per sample.
    #[error("sample {sample_index} has {count} images; a batch takes one per sample")]
    TooManyImages {
        /// Index of the sample within the batch.
        sample_index: usize,
        /// How many images it has.
        count: usize,
    },
    /// A sample's labels are not one per token, so padding them would shift
    /// every label after the first missing one onto the wrong token.
    #[error("sample {sample_index} has {labels} labels for {tokens} tokens")]
    LabelLength {
        /// Dataset index of the sample.
        sample_index: usize,
        /// Number of tokens.
        tokens: usize,
        /// Number of labels.
        labels: usize,
    },
    /// A [`LoaderState`] that this loader's epoch cannot be at.
    #[error(
        "cannot resume at sample {position} of an epoch of {epoch_len} in batches of {batch_size}"
    )]
    BadState {
        /// Position the state asked for.
        position: usize,
        /// Samples this rank serves per epoch.
        epoch_len: usize,
        /// Batch size of this loader.
        batch_size: usize,
    },
}

/// Where a loader is in its epoch: enough to resume it exactly.
///
/// Take it with the loader's `state()` whenever a checkpoint is written, and
/// hand it to `restore()` on a loader built over the same data and
/// configuration: the rest of the epoch is the one the first run would have
/// served.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct LoaderState {
    /// The seed the epoch was started with (the order is a function of it).
    pub epoch_seed: u64,
    /// How many of the epoch's items (samples for [`DataLoader`], packed rows
    /// for [`PackedDataLoader`](crate::PackedDataLoader)) were already served.
    pub position: usize,
}

pub use crate::shuffle::shuffled_indices;
pub use crate::streaming::{DEFAULT_PREFETCH_DEPTH, PrefetchIter};

/// Reorder `indices` so that consecutive `batch_size` runs hold items of
/// similar `length`, in megabatches of `megabatch_batches` batches: see
/// [`DataLoader::with_length_grouping`]. A pure function of its inputs and
/// `seed`. A short final batch stays last.
pub(crate) fn group_by_length(
    indices: &mut Vec<usize>,
    length: impl Fn(usize) -> usize,
    batch_size: usize,
    megabatch_batches: usize,
    seed: u64,
) {
    let megabatch_len = batch_size.saturating_mul(megabatch_batches.max(1));
    let mut grouped: Vec<usize> = Vec::with_capacity(indices.len());
    let mut remainder: Vec<usize> = Vec::new();
    // The batch (start offset in `grouped`) holding the longest item so far.
    let mut longest = (0usize, 0usize);
    for (n, chunk) in indices.chunks(megabatch_len).enumerate() {
        let mut chunk = chunk.to_vec();
        // Longest first; ties by position, which keeps the order total.
        chunk.sort_by_key(|&i| std::cmp::Reverse(length(i)));
        let full = chunk.len() / batch_size * batch_size;
        let batches = full / batch_size;
        for b in shuffled_indices(
            batches,
            seed ^ (n as u64 + 1).wrapping_mul(0xA24B_AED4_963E_E407),
        ) {
            let batch = &chunk[b * batch_size..(b + 1) * batch_size];
            let max = batch.iter().map(|&i| length(i)).max().unwrap_or(0);
            if max > longest.1 {
                longest = (grouped.len(), max);
            }
            grouped.extend_from_slice(batch);
        }
        remainder.extend_from_slice(&chunk[full..]);
    }
    // Only the last megabatch can be short; its leftovers close the epoch.
    grouped.extend_from_slice(&remainder);
    // The batch with the longest item leads the epoch.
    if longest.0 + batch_size <= grouped.len() {
        grouped[..longest.0 + batch_size].rotate_right(batch_size);
    }
    *indices = grouped;
}

fn shard_len(n: usize, world_size: usize) -> usize {
    (n / world_size.max(1)).max(usize::from(n != 0))
}

/// The items one rank serves in an epoch, in order.
///
/// The epoch is `0..n` (shuffled by `seed` when `shuffle`), and rank `rank` of
/// `world_size` takes every `world_size`-th item from its own offset. Each
/// rank gets exactly `n / world_size` items: a rank that served one more would
/// wait forever on a collective its peers never join, so the last
/// `n % world_size` items of the epoch's order sit out (a different few each
/// epoch when shuffled). Fewer items than ranks is the exception: the order
/// wraps so no rank is left with nothing.
pub(crate) fn epoch_order(
    n: usize,
    shuffle: bool,
    seed: u64,
    rank: usize,
    world_size: usize,
) -> Vec<usize> {
    let world_size = world_size.max(1);
    let rank = rank % world_size;
    let share = shard_len(n, world_size);
    let positions = (0..n).skip(rank % n.max(1)).step_by(world_size).take(share);
    if !shuffle {
        return positions.collect();
    }
    let order = shuffled_indices(n, seed);
    if world_size == 1 {
        return order;
    }
    positions.map(|i| order[i]).collect()
}

/// A batch of training data ready for the model.
#[derive(Debug)]
pub struct TrainingBatch {
    /// Input token IDs [batch_size, seq_len].
    pub input_ids: Array,
    /// Labels for loss computation [batch_size, seq_len].
    pub labels: Array,
    /// Attention mask [batch_size, seq_len].
    pub attention_mask: Array,
    /// Pixel values for vision models [batch_size, channels, height, width].
    pub pixel_values: Option<Array>,
    /// Number of samples in this batch.
    pub batch_size: usize,
    /// Sequence length.
    pub seq_len: usize,
    /// Original dataset indices for each sample in the batch.
    pub sample_indices: Vec<usize>,
}

/// Configuration for the DataLoader.
#[derive(Debug, Clone, pmetal_core::ConfigBuilder)]
#[non_exhaustive]
pub struct DataLoaderConfig {
    /// Batch size.
    pub batch_size: usize,
    /// Maximum sequence length.
    pub max_seq_len: usize,
    /// Whether to shuffle the data.
    pub shuffle: bool,
    /// Random seed for shuffling.
    pub seed: u64,
    /// Padding token ID.
    pub pad_token_id: u32,
    /// Whether to drop the last incomplete batch.
    pub drop_last: bool,
    /// Distributed data sharding: this node's rank (0-indexed).
    /// When set with `world_size > 1`, each node processes every
    /// `world_size`-th sample starting at offset `rank`.
    pub rank: usize,
    /// Distributed data sharding: total number of nodes.
    pub world_size: usize,
}

impl DataLoaderConfig {
    /// Number of padded batches one rank serves, without materializing the epoch.
    pub fn num_batches(&self, dataset_len: usize) -> usize {
        let n = shard_len(dataset_len, self.world_size);
        let batch_size = self.batch_size.max(1);
        if self.drop_last {
            n / batch_size
        } else {
            n.div_ceil(batch_size)
        }
    }
}

impl Default for DataLoaderConfig {
    fn default() -> Self {
        Self {
            batch_size: 4,
            max_seq_len: 2048,
            shuffle: true,
            seed: 42,
            pad_token_id: 0,
            drop_last: false,
            rank: 0,
            world_size: 1,
        }
    }
}

/// DataLoader that yields batches from a dataset.
///
/// An epoch's order is a function of the seed it was started with
/// ([`new`](Self::new) uses `config.seed`, [`reset`](Self::reset) the seed it
/// is given), so [`state`](Self::state) and [`restore`](Self::restore) resume
/// a run mid-epoch exactly. Under data parallelism (`config.rank` /
/// `config.world_size`) each rank serves an equal, disjoint share of every
/// epoch.
pub struct DataLoader {
    /// The dataset, shared: a loader per epoch (or per evaluation) over one
    /// dataset reads it without copying it.
    dataset: Arc<TrainingDataset>,
    /// Configuration.
    config: DataLoaderConfig,
    /// This rank's samples for the current epoch, in serving order.
    indices: Vec<usize>,
    /// How many of `indices` were already served.
    position: usize,
    /// Seed of the epoch being served.
    epoch_seed: u64,
    /// Megabatch size, in batches, when batching by length.
    length_grouping: Option<usize>,
    /// Optional image processor for multimodal data.
    image_processor: Option<Arc<FixedSizeImageProcessor>>,
}

#[derive(Debug)]
struct BatchComponents {
    input_ids_flat: Vec<i32>,
    labels_flat: Vec<i64>,
    attention_mask_flat: Vec<i32>,
    /// Raw CPU pixel buffers `(nchw_f32_data, [1, 3, H, W])`, staged without
    /// creating MLX `Array`s on background prefetch threads.
    pixel_buffers: Vec<(Vec<f32>, [i32; 4])>,
    batch_size: usize,
    seq_len: usize,
}

#[derive(Debug)]
struct PreparedBatch {
    components: BatchComponents,
    labels_i32: Vec<i32>,
    sample_indices: Vec<usize>,
}

impl PreparedBatch {
    fn from_components(components: BatchComponents, sample_indices: Vec<usize>) -> Self {
        let labels_i32: Vec<i32> = components.labels_flat.iter().map(|&x| x as i32).collect();
        Self {
            components,
            labels_i32,
            sample_indices,
        }
    }

    /// Materialize MLX tensors exclusively on the consumer thread so every
    /// array and lazy op (`reshape`, `concatenate_axis`) binds to the caller's
    /// thread-local MLX stream instead of a background prefetch thread's stream.
    fn into_training_batch(self) -> TrainingBatch {
        let shape = &[
            self.components.batch_size as i32,
            self.components.seq_len as i32,
        ];
        let input_ids = Array::from_i32_slice_shaped(&self.components.input_ids_flat, shape);
        let labels = Array::from_i32_slice_shaped(&self.labels_i32, shape);
        let attention_mask =
            Array::from_i32_slice_shaped(&self.components.attention_mask_flat, shape);

        let pixel_values = if !self.components.pixel_buffers.is_empty() {
            let tensors: Vec<Array> = self
                .components
                .pixel_buffers
                .iter()
                .map(|(data, pshape)| Array::from_f32_slice(data, pshape))
                .collect();
            let refs: Vec<&Array> = tensors.iter().collect();
            Some(mlx_ops::concatenate_axis(&refs, 0))
        } else {
            None
        };

        TrainingBatch {
            input_ids,
            labels,
            attention_mask,
            pixel_values,
            batch_size: self.components.batch_size,
            seq_len: self.components.seq_len,
            sample_indices: self.sample_indices,
        }
    }
}

impl DataLoader {
    /// Create a new DataLoader, its first epoch ordered by `config.seed`.
    ///
    /// `dataset` is a [`TrainingDataset`] or an `Arc` of one; with an `Arc`
    /// (cloned per loader) the samples are not copied.
    pub fn new(
        dataset: impl Into<Arc<TrainingDataset>>,
        config: DataLoaderConfig,
        image_processor: Option<Arc<FixedSizeImageProcessor>>,
    ) -> Self {
        let mut loader = Self {
            dataset: dataset.into(),
            epoch_seed: config.seed,
            length_grouping: None,
            config,
            indices: Vec::new(),
            position: 0,
            image_processor,
        };
        loader.start_epoch(loader.config.seed);
        loader
    }

    /// Order the epoch started by `seed` for this rank and rewind to its
    /// first sample.
    fn start_epoch(&mut self, seed: u64) {
        self.epoch_seed = seed;
        self.position = 0;
        // Every rank derives the same permutation from the same seed, then
        // takes its own share of it.
        self.indices = epoch_order(
            self.dataset.len(),
            self.config.shuffle,
            seed,
            self.config.rank,
            self.config.world_size,
        );
        if let Some(megabatch) = self.length_grouping {
            let max_len = self.config.max_seq_len;
            let samples = self.dataset.samples();
            group_by_length(
                &mut self.indices,
                |i| samples[i].input_ids.len().min(max_len),
                self.config.batch_size.max(1),
                megabatch,
                seed,
            );
        }
    }

    /// Batch samples of similar length together to cut padding.
    ///
    /// Each epoch's order is cut into megabatches of `megabatch_batches`
    /// batches; inside one the samples are sorted by length and dealt into
    /// batches, so a batch pads to nearly its own shortest sample instead of
    /// to the longest of a random draw. The batches of a megabatch are then
    /// shuffled (the sort would otherwise feed them longest to shortest, a
    /// curriculum nobody asked for), except that the batch holding the epoch's
    /// longest sample goes first: a run that is going to run out of memory
    /// does so on step one. 50 is a good size (the longer the megabatch, the
    /// less padding and the less random a batch's composition).
    ///
    /// Takes effect from the next epoch; the loader is rewound to the start
    /// of the current one.
    pub fn with_length_grouping(mut self, megabatch_batches: usize) -> Self {
        self.length_grouping = Some(megabatch_batches.max(1));
        self.start_epoch(self.epoch_seed);
        self
    }

    /// Start a new epoch, ordered by `new_seed` (`config.seed` when `None`).
    ///
    /// The order is a function of the seed alone, not of the epochs served
    /// before: a loader built with `config.seed = s` serves what a loader that
    /// was `reset(Some(s))` serves.
    pub fn reset(&mut self, new_seed: Option<u64>) {
        self.start_epoch(new_seed.unwrap_or(self.config.seed));
    }

    /// Where the loader is in its epoch; see [`LoaderState`].
    pub fn state(&self) -> LoaderState {
        LoaderState {
            epoch_seed: self.epoch_seed,
            position: self.position,
        }
    }

    /// Resume at `state`, taken from a loader over the same dataset and
    /// configuration (the same shard, too: a checkpoint is per rank).
    ///
    /// # Errors
    /// If `state.position` is past the end of the epoch, or not on a batch
    /// boundary of this loader's batch size, which means the dataset or the
    /// configuration is not the one the state was taken from.
    pub fn restore(&mut self, state: LoaderState) -> Result<(), DataLoaderError> {
        let batch_size = self.config.batch_size.max(1);
        // A final partial batch also ends at a valid checkpoint boundary.
        let at_end = !self.config.drop_last && state.position == self.indices.len();
        if state.position > self.indices.len() || (!at_end && state.position % batch_size != 0) {
            return Err(DataLoaderError::BadState {
                position: state.position,
                epoch_len: self.indices.len(),
                batch_size,
            });
        }
        if self.epoch_seed != state.epoch_seed {
            self.start_epoch(state.epoch_seed);
        }
        self.position = state.position;
        Ok(())
    }

    /// Number of batches this loader serves per epoch: this rank's share of
    /// the dataset, in batches.
    pub fn num_batches(&self) -> usize {
        self.config.num_batches(self.dataset.len())
    }

    /// Get the total number of samples.
    pub fn len(&self) -> usize {
        self.dataset.len()
    }

    /// Check if the loader is empty.
    pub fn is_empty(&self) -> bool {
        self.dataset.is_empty()
    }

    /// Get the next batch.
    pub fn next_batch(&mut self) -> Option<TrainingBatch> {
        match self.try_next_batch() {
            Ok(batch) => batch,
            Err(err) => {
                tracing::error!("Dropping invalid batch: {err}");
                None
            }
        }
    }

    /// Get the next batch with explicit error reporting.
    pub fn try_next_batch(&mut self) -> Result<Option<TrainingBatch>, DataLoaderError> {
        Ok(self
            .try_next_prepared_batch()?
            .map(PreparedBatch::into_training_batch))
    }

    fn try_next_prepared_batch(&mut self) -> Result<Option<PreparedBatch>, DataLoaderError> {
        if self.position >= self.indices.len() {
            return Ok(None);
        }

        let batch_end = (self.position + self.config.batch_size.max(1)).min(self.indices.len());
        let batch_indices = &self.indices[self.position..batch_end];

        // Check if we should drop incomplete batch
        if self.config.drop_last && batch_indices.len() < self.config.batch_size {
            return Ok(None);
        }

        let components = self.build_batch_components(batch_indices)?;
        let sample_indices = batch_indices.to_vec();
        self.position = batch_end;

        Ok(Some(PreparedBatch::from_components(
            components,
            sample_indices,
        )))
    }

    /// Create a batch from sample indices.
    fn build_batch_components(
        &self,
        indices: &[usize],
    ) -> Result<BatchComponents, DataLoaderError> {
        let batch_size = indices.len();

        let samples: Vec<&Sample> = indices
            .iter()
            .map(|&i| &self.dataset.samples()[i])
            .collect();
        for (sample, &index) in samples.iter().zip(indices) {
            if let Some(labels) = &sample.labels {
                if labels.len() != sample.input_ids.len() {
                    return Err(DataLoaderError::LabelLength {
                        sample_index: index,
                        tokens: sample.input_ids.len(),
                        labels: labels.len(),
                    });
                }
            }
        }

        // Find max sequence length in this batch
        let max_len = samples
            .iter()
            .map(|s| s.input_ids.len().min(self.config.max_seq_len))
            .max()
            .unwrap_or(1);

        // Create padded arrays
        let mut input_ids_flat = Vec::with_capacity(batch_size * max_len);
        let mut labels_flat = Vec::with_capacity(batch_size * max_len);
        let mut attention_mask_flat = Vec::with_capacity(batch_size * max_len);

        // Image processing (CPU-only raw buffers; MLX Arrays are built on the consumer thread).
        let mut pixel_buffers = Vec::new();

        if let Some(ref processor) = self.image_processor {
            // Check if any sample has images - if so, ALL must have images
            let any_has_images = samples.iter().any(|s| s.images.is_some());
            if any_has_images {
                for (idx, sample) in samples.iter().enumerate() {
                    match &sample.images {
                        Some(images) if !images.is_empty() => {
                            // One image per sample: the batch holds one pixel
                            // tensor per sample, so a second image would be
                            // dropped while its placeholder stayed in the text.
                            if images.len() > 1 {
                                return Err(DataLoaderError::TooManyImages {
                                    sample_index: idx,
                                    count: images.len(),
                                });
                            }
                            let path = &images[0];
                            match processor.preprocess_raw(path) {
                                Ok(raw) => pixel_buffers.push(raw),
                                Err(e) => {
                                    return Err(DataLoaderError::ImagePreprocess {
                                        sample_index: idx,
                                        path: path.clone(),
                                        source: e,
                                    });
                                }
                            }
                        }
                        _ => {
                            return Err(DataLoaderError::MissingImages { sample_index: idx });
                        }
                    }
                }
            }
        }

        for sample in &samples {
            let seq_len = sample.input_ids.len().min(self.config.max_seq_len);

            // Input IDs
            input_ids_flat.extend(sample.input_ids.iter().take(seq_len).map(|&x| x as i32));
            input_ids_flat.extend(std::iter::repeat_n(
                self.config.pad_token_id as i32,
                max_len - seq_len,
            ));

            // Labels
            if let Some(ref labels) = sample.labels {
                labels_flat.extend(labels.iter().take(seq_len).copied());
                labels_flat.extend(std::iter::repeat_n(IGNORE_INDEX, max_len - seq_len));
            } else {
                // No labels: train on every token. The loss does the shifting.
                labels_flat.extend(sample.input_ids.iter().take(seq_len).map(|&x| x as i64));
                labels_flat.extend(std::iter::repeat_n(IGNORE_INDEX, max_len - seq_len));
            }

            // Attention mask
            attention_mask_flat.extend(std::iter::repeat_n(1_i32, seq_len));
            attention_mask_flat.extend(std::iter::repeat_n(0_i32, max_len - seq_len));
        }

        Ok(BatchComponents {
            input_ids_flat,
            labels_flat,
            attention_mask_flat,
            pixel_buffers,
            batch_size,
            seq_len: max_len,
        })
    }

    #[cfg(test)]
    fn create_batch(&self, indices: &[usize]) -> Result<TrainingBatch, DataLoaderError> {
        let components = self.build_batch_components(indices)?;
        Ok(PreparedBatch::from_components(components, indices.to_vec()).into_training_batch())
    }

    /// Wrap this [`DataLoader`] in a bounded background prefetch iterator
    /// (typically with [`DEFAULT_PREFETCH_DEPTH`] = 4) to overlap CPU batch
    /// assembly and image preprocessing with GPU training steps.
    ///
    /// CPU-side padding, label masking, and image decoding run on the
    /// background thread behind [`PrefetchIter`], while MLX tensor
    /// materialization runs on the consumer thread so lazy ops bind to the
    /// caller's thread-local MLX stream.
    pub fn prefetch(self, capacity: usize) -> PrefetchedBatches {
        PrefetchedBatches {
            inner: PrefetchIter::with_capacity(PreparedDataLoaderIter { loader: self }, capacity),
        }
    }

    /// Like [`prefetch`](Self::prefetch), preserving explicit [`DataLoaderError`]
    /// values instead of logging and stopping on invalid batches.
    pub fn prefetch_checked(self, capacity: usize) -> PrefetchedCheckedBatches {
        PrefetchedCheckedBatches {
            inner: PrefetchIter::with_capacity(
                CheckedPreparedDataLoaderIter {
                    loader: self,
                    done: false,
                },
                capacity,
            ),
        }
    }
}

/// Bounded background prefetch iterator for [`DataLoader`] batches.
///
/// CPU batch assembly runs on a background thread behind [`PrefetchIter`]
/// while MLX array construction runs on the consumer thread so lazy ops bind
/// to the consumer's thread-local MLX stream.
pub struct PrefetchedBatches {
    inner: PrefetchIter<PreparedBatch>,
}

impl Iterator for PrefetchedBatches {
    type Item = TrainingBatch;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().map(PreparedBatch::into_training_batch)
    }
}

/// Bounded background prefetch iterator for [`DataLoader`] preserving explicit
/// [`DataLoaderError`] values.
///
/// Like [`PrefetchedBatches`], CPU batch assembly runs on a background thread
/// and MLX tensor materialization runs on the consumer thread.
pub struct PrefetchedCheckedBatches {
    inner: PrefetchIter<Result<PreparedBatch, DataLoaderError>>,
}

impl Iterator for PrefetchedCheckedBatches {
    type Item = Result<TrainingBatch, DataLoaderError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner
            .next()
            .map(|res| res.map(PreparedBatch::into_training_batch))
    }
}

struct PreparedDataLoaderIter {
    loader: DataLoader,
}

impl Iterator for PreparedDataLoaderIter {
    type Item = PreparedBatch;

    fn next(&mut self) -> Option<Self::Item> {
        match self.loader.try_next_prepared_batch() {
            Ok(batch) => batch,
            Err(err) => {
                tracing::error!("Dropping invalid batch: {err}");
                None
            }
        }
    }
}

struct CheckedPreparedDataLoaderIter {
    loader: DataLoader,
    done: bool,
}

impl Iterator for CheckedPreparedDataLoaderIter {
    type Item = Result<PreparedBatch, DataLoaderError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        match self.loader.try_next_prepared_batch() {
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

impl Iterator for DataLoader {
    type Item = TrainingBatch;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_batch()
    }
}

/// Create a simple iterator over (input_ids, labels) tuples for the training loop.
pub fn create_batch_iterator(
    dataset: TrainingDataset,
    batch_size: usize,
    max_seq_len: usize,
    pad_token_id: u32,
    shuffle: bool,
    seed: u64,
) -> impl Iterator<Item = (Array, Array)> {
    let config = DataLoaderConfig {
        batch_size,
        max_seq_len,
        shuffle,
        seed,
        pad_token_id,
        drop_last: false,
        rank: 0,
        world_size: 1,
    };

    DataLoader::new(dataset, config, None).map(|batch| (batch.input_ids, batch.labels))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbered(n: usize) -> TrainingDataset {
        TrainingDataset::from_samples((0..n).map(|i| Sample::new(vec![i as u32 + 1])).collect())
    }

    fn loader(n: usize, config: DataLoaderConfig) -> DataLoader {
        DataLoader::new(numbered(n), config, None)
    }

    /// Every sample the loader serves this epoch, in order.
    fn served(loader: &mut DataLoader) -> Vec<usize> {
        let mut out = Vec::new();
        while let Some(batch) = loader.try_next_batch().unwrap() {
            out.extend(batch.sample_indices);
        }
        out
    }

    /// The same epoch twice from one seed is the same order; different seeds
    /// give different ones; and the order is pinned, because a checkpoint
    /// taken in one build is resumed in another.
    #[test]
    fn an_epoch_order_is_a_pure_function_of_its_seed() {
        assert_eq!(shuffled_indices(10, 42), shuffled_indices(10, 42));
        assert_ne!(shuffled_indices(10, 42), shuffled_indices(10, 43));
        assert_eq!(shuffled_indices(10, 0), [4, 9, 2, 5, 1, 7, 6, 0, 3, 8]);
        let mut sorted = shuffled_indices(1000, 7);
        sorted.sort_unstable();
        assert_eq!(sorted, (0..1000).collect::<Vec<_>>());
        assert!(shuffled_indices(0, 1).is_empty());
        assert_eq!(shuffled_indices(1, 1), [0]);
    }

    /// `reset(Some(s))` lands where a fresh loader seeded `s` starts, whatever
    /// epochs came before.
    #[test]
    fn reset_depends_on_the_seed_alone() {
        let config = |seed| DataLoaderConfig {
            batch_size: 3,
            seed,
            ..Default::default()
        };
        let mut worn = loader(20, config(1));
        served(&mut worn);
        worn.reset(Some(5));
        served(&mut worn);
        worn.reset(Some(9));
        let mut fresh = loader(20, config(9));
        assert_eq!(served(&mut worn), served(&mut fresh));
        worn.reset(None);
        assert_eq!(served(&mut worn), served(&mut loader(20, config(1))));
    }

    /// Ranks serve disjoint shares of equal size: a rank with one more batch
    /// than its peers would wait on a collective they never reach.
    #[test]
    fn ranks_serve_equal_disjoint_shares() {
        for (n, world) in [(10, 3), (11, 4), (12, 4), (7, 7), (100, 8)] {
            let mut union = Vec::new();
            for rank in 0..world {
                let mut l = loader(
                    n,
                    DataLoaderConfig {
                        batch_size: 2,
                        rank,
                        world_size: world,
                        ..Default::default()
                    },
                );
                let share = n / world;
                assert_eq!(l.num_batches(), share.div_ceil(2), "n {n} world {world}");
                let mine = served(&mut l);
                assert_eq!(mine.len(), share, "n {n} world {world} rank {rank}");
                union.extend(mine);
            }
            let count = union.len();
            union.sort_unstable();
            union.dedup();
            assert_eq!(union.len(), count, "a sample went to two ranks");
        }
    }

    /// Without a shuffle the shards partition the dataset, less the remainder.
    #[test]
    fn unshuffled_shards_partition_the_dataset() {
        let mut all = Vec::new();
        for rank in 0..3 {
            let config = DataLoaderConfig {
                shuffle: false,
                rank,
                world_size: 3,
                ..Default::default()
            };
            all.extend(served(&mut loader(9, config)));
        }
        all.sort_unstable();
        assert_eq!(all, (0..9).collect::<Vec<_>>());
    }

    /// Fewer samples than ranks: every rank still gets one.
    #[test]
    fn a_tiny_dataset_still_feeds_every_rank() {
        for rank in 0..4 {
            let config = DataLoaderConfig {
                rank,
                world_size: 4,
                ..Default::default()
            };
            assert_eq!(served(&mut loader(2, config)).len(), 1);
        }
    }

    /// Stop after some batches, save the state, resume in a new loader: the
    /// rest of the epoch is what the first loader would have served.
    #[test]
    fn a_restored_loader_serves_the_rest_of_the_epoch() {
        let config = || DataLoaderConfig {
            batch_size: 4,
            seed: 11,
            rank: 1,
            world_size: 2,
            ..Default::default()
        };
        let mut first = loader(50, config());
        first.reset(Some(12));
        for _ in 0..3 {
            first.try_next_batch().unwrap().unwrap();
        }
        let state = first.state();
        assert_eq!(state.position, 12);
        let rest = served(&mut first);

        let mut resumed = loader(50, config());
        resumed.restore(state).unwrap();
        assert_eq!(served(&mut resumed), rest);

        // The state survives a checkpoint round trip.
        let json = serde_json::to_string(&state).unwrap();
        assert_eq!(serde_json::from_str::<LoaderState>(&json).unwrap(), state);
    }

    #[test]
    fn batch_count_matches_actual_shards_and_partial_batches_resume() {
        for n in 0..10 {
            for world_size in 1..=4 {
                for rank in 0..world_size {
                    for drop_last in [true, false] {
                        let config = DataLoaderConfig {
                            batch_size: 3,
                            world_size,
                            rank,
                            drop_last,
                            ..Default::default()
                        };
                        let mut l = loader(n, config);
                        l.reset(Some(12));
                        let mut count = 0;
                        while l.try_next_prepared_batch().unwrap().is_some() {
                            count += 1;
                        }
                        assert_eq!(count, l.num_batches());
                        let state = l.state();
                        l.reset(None);
                        l.restore(state).unwrap();
                        assert!(l.try_next_prepared_batch().unwrap().is_none());
                        assert!(
                            l.restore(LoaderState {
                                epoch_seed: 18,
                                position: n + 1
                            })
                            .is_err()
                        );
                        assert_eq!(l.state(), state);
                    }
                }
            }
        }
    }

    #[test]
    fn a_state_from_another_epoch_shape_is_refused() {
        let mut l = loader(
            10,
            DataLoaderConfig {
                batch_size: 4,
                ..Default::default()
            },
        );
        let at = |position| LoaderState {
            epoch_seed: 1,
            position,
        };
        assert!(l.restore(at(11)).is_err(), "past the end");
        assert!(l.restore(at(3)).is_err(), "not on a batch boundary");
        assert!(l.restore(at(8)).is_ok());
    }

    /// Loaders over one `Arc` share the samples; none copies them.
    #[test]
    fn loaders_over_an_arc_share_the_dataset() {
        let shared = Arc::new(numbered(10));
        let a = DataLoader::new(Arc::clone(&shared), DataLoaderConfig::default(), None);
        let b = DataLoader::new(Arc::clone(&shared), DataLoaderConfig::default(), None);
        assert_eq!(Arc::strong_count(&shared), 3);
        assert_eq!((a.len(), b.len()), (10, 10));
    }

    fn variable_length_dataset(n: usize) -> TrainingDataset {
        let mut state = 99u64;
        TrainingDataset::from_samples(
            (0..n)
                .map(|i| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let len = 1 + (state >> 33) as usize % 200;
                    Sample::new(vec![i as u32; len])
                })
                .collect(),
        )
    }

    /// Tokens a padded batch holds beyond its samples' own.
    fn padding(dataset: &TrainingDataset, order: &[usize], batch_size: usize) -> usize {
        order
            .chunks(batch_size)
            .map(|batch| {
                let longest = batch.iter().map(|&i| dataset.samples()[i].input_ids.len());
                let longest = longest.max().unwrap();
                batch
                    .iter()
                    .map(|&i| longest - dataset.samples()[i].input_ids.len())
                    .sum::<usize>()
            })
            .sum()
    }

    /// Batching by length serves the same samples, with far less padding, the
    /// longest sample's batch first, and any short batch last.
    #[test]
    fn length_grouping_cuts_padding_without_losing_samples() {
        let dataset = variable_length_dataset(1003);
        let config = || DataLoaderConfig {
            batch_size: 8,
            max_seq_len: 4096,
            seed: 5,
            ..Default::default()
        };
        let mut plain = DataLoader::new(dataset.clone(), config(), None);
        let mut grouped = DataLoader::new(dataset.clone(), config(), None).with_length_grouping(50);
        let plain_order = served(&mut plain);
        let grouped_order = served(&mut grouped);

        let mut sorted = grouped_order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..1003).collect::<Vec<_>>());
        let before = padding(&dataset, &plain_order, 8);
        let after = padding(&dataset, &grouped_order, 8);
        assert!(after * 5 < before, "padding {before} -> {after}");

        let longest = (0..1003)
            .max_by_key(|&i| dataset.samples()[i].input_ids.len())
            .unwrap();
        assert!(grouped_order[..8].contains(&longest), "longest batch first");
        assert_eq!(grouped_order.len() % 8, 1003 % 8);
    }

    /// A grouped epoch is a function of its seed like any other, so it
    /// resumes.
    #[test]
    fn a_length_grouped_epoch_is_deterministic_and_resumable() {
        let dataset = variable_length_dataset(300);
        let make = || {
            DataLoader::new(
                dataset.clone(),
                DataLoaderConfig {
                    batch_size: 4,
                    seed: 8,
                    ..Default::default()
                },
                None,
            )
            .with_length_grouping(10)
        };
        let mut a = make();
        let mut b = make();
        assert_eq!(served(&mut a), served(&mut b));
        a.reset(Some(9));
        for _ in 0..5 {
            a.try_next_batch().unwrap().unwrap();
        }
        let state = a.state();
        let rest = served(&mut a);
        let mut resumed = make();
        resumed.restore(state).unwrap();
        assert_eq!(served(&mut resumed), rest);
    }

    /// A second image would be dropped while its placeholder stayed in the
    /// text; that is an error, not a silent truncation.
    #[test]
    fn a_sample_with_two_images_is_refused_by_the_single_image_loader() {
        use crate::image_processing::{FixedSizeImageProcessor, FixedSizeImageProcessorConfig};
        let sample =
            Sample::with_images(vec![1, 2], vec![1, 2], vec!["a.png".into(), "b.png".into()]);
        let mut l = DataLoader::new(
            TrainingDataset::from_samples(vec![sample]),
            DataLoaderConfig::default(),
            Some(Arc::new(FixedSizeImageProcessor::new(
                FixedSizeImageProcessorConfig::default(),
            ))),
        );
        assert!(matches!(
            l.try_next_batch(),
            Err(DataLoaderError::TooManyImages { count: 2, .. })
        ));
    }

    /// Labels that don't line up with the tokens would shift every label
    /// after the gap; that is an error, not a padded batch.
    #[test]
    fn labels_that_do_not_match_the_tokens_are_an_error() {
        let bad = Sample {
            input_ids: vec![1, 2, 3],
            labels: Some(vec![1, 2]),
            images: None,
        };
        let mut l = DataLoader::new(
            TrainingDataset::from_samples(vec![bad]),
            DataLoaderConfig::default(),
            None,
        );
        assert!(matches!(
            l.try_next_batch(),
            Err(DataLoaderError::LabelLength {
                tokens: 3,
                labels: 2,
                ..
            })
        ));
    }

    #[test]
    fn test_dataloader_basic() {
        let samples: Vec<Sample> = (0..10)
            .map(|i| Sample::new(vec![i as u32, i as u32 + 1, i as u32 + 2]))
            .collect();
        let dataset = TrainingDataset::from_samples(samples);

        let config = DataLoaderConfig {
            batch_size: 3,
            max_seq_len: 10,
            shuffle: false,
            ..Default::default()
        };

        let loader = DataLoader::new(dataset, config, None);

        // Should have 4 batches (10 / 3 = 3 full + 1 partial)
        assert_eq!(loader.num_batches(), 4);
        let batch1 = loader
            .build_batch_components(&loader.indices[0..3])
            .unwrap();
        assert_eq!(batch1.batch_size, 3);
        assert_eq!(batch1.seq_len, 3);

        let batch2 = loader
            .build_batch_components(&loader.indices[3..6])
            .unwrap();
        assert_eq!(batch2.batch_size, 3);

        let batch3 = loader
            .build_batch_components(&loader.indices[6..9])
            .unwrap();
        assert_eq!(batch3.batch_size, 3);

        let batch4 = loader
            .build_batch_components(&loader.indices[9..10])
            .unwrap();
        assert_eq!(batch4.batch_size, 1); // Last incomplete batch
    }

    #[test]
    fn test_dataloader_drop_last() {
        let samples: Vec<Sample> = (0..10).map(|i| Sample::new(vec![i as u32])).collect();
        let dataset = TrainingDataset::from_samples(samples);

        let config = DataLoaderConfig {
            batch_size: 3,
            drop_last: true,
            shuffle: false,
            ..Default::default()
        };

        let loader = DataLoader::new(dataset, config, None);

        // Should only have 3 full batches (drops the last 1 sample)
        assert_eq!(loader.num_batches(), 3);
    }

    #[test]
    fn test_dataloader_iterator() {
        let samples: Vec<Sample> = (0..6)
            .map(|i| Sample::new(vec![i as u32, i as u32 + 10]))
            .collect();
        let dataset = TrainingDataset::from_samples(samples);

        let config = DataLoaderConfig {
            batch_size: 2,
            shuffle: false,
            ..Default::default()
        };

        let loader = DataLoader::new(dataset, config, None);
        assert_eq!(loader.num_batches(), 3);

        let batches: Vec<_> = loader.collect();
        assert_eq!(batches.len(), 3);
        for (idx, batch) in batches.iter().enumerate() {
            assert_eq!(batch.batch_size, 2);
            assert_eq!(batch.seq_len, 2);
            assert_eq!(batch.input_ids.shape(), &[2, 2]);
            let a = (idx * 2) as i32;
            let b = (idx * 2 + 1) as i32;
            assert_eq!(batch.sample_indices, vec![a as usize, b as usize]);
            batch.input_ids.eval();
            assert_eq!(batch.input_ids.as_slice::<i32>(), &[a, a + 10, b, b + 10]);
        }
    }

    #[test]
    fn test_dataloader_padding() {
        let samples = vec![
            Sample::new(vec![1, 2, 3]),
            Sample::new(vec![4, 5]), // Shorter sequence
        ];
        let dataset = TrainingDataset::from_samples(samples);

        let config = DataLoaderConfig {
            batch_size: 2,
            max_seq_len: 10,
            shuffle: false,
            pad_token_id: 0,
            ..Default::default()
        };

        let loader = DataLoader::new(dataset, config, None);
        let batch = loader.build_batch_components(&[0, 1]).unwrap();

        assert_eq!(batch.seq_len, 3); // Max length in batch
        assert_eq!(batch.batch_size, 2);
        assert_eq!(batch.input_ids_flat, vec![1, 2, 3, 4, 5, 0]);
        assert_eq!(batch.attention_mask_flat, vec![1, 1, 1, 1, 1, 0]);
    }

    #[test]
    fn test_batch_preserves_sample_indices() {
        let samples: Vec<Sample> = (0..4).map(|i| Sample::new(vec![i as u32 + 1])).collect();
        let dataset = TrainingDataset::from_samples(samples);

        let loader = DataLoader::new(
            dataset,
            DataLoaderConfig {
                batch_size: 2,
                shuffle: false,
                ..Default::default()
            },
            None,
        );

        let batch = loader.create_batch(&[3, 1]).unwrap();
        assert_eq!(batch.sample_indices, vec![3, 1]);
    }

    #[test]
    fn test_batch_iterator() {
        let samples: Vec<Sample> = (0..8).map(|i| Sample::new(vec![i as u32])).collect();
        let dataset = TrainingDataset::from_samples(samples);

        let loader = DataLoader::new(
            dataset,
            DataLoaderConfig {
                batch_size: 2,
                max_seq_len: 10,
                shuffle: false,
                seed: 42,
                pad_token_id: 0,
                drop_last: false,
                ..Default::default()
            },
            None,
        );

        assert_eq!(loader.num_batches(), 4);

        let batches: Vec<_> = loader.collect();
        assert_eq!(batches.len(), 4);
        for (idx, batch) in batches.iter().enumerate() {
            assert_eq!(batch.batch_size, 2);
            assert_eq!(batch.seq_len, 1);
            assert_eq!(batch.input_ids.shape(), &[2, 1]);
            assert_eq!(batch.attention_mask.shape(), &[2, 1]);
            batch.input_ids.eval();
            batch.attention_mask.eval();
            let a = (idx * 2) as i32;
            let b = (idx * 2 + 1) as i32;
            assert_eq!(batch.input_ids.as_slice::<i32>(), &[a, b]);
            assert_eq!(batch.attention_mask.as_slice::<i32>(), &[1, 1]);
        }
    }

    #[test]
    fn dataloader_prefetch_matches_synchronous_batches_and_handles_early_drop() {
        let samples: Vec<Sample> = (0..18)
            .map(|i| Sample::new(vec![i as u32 + 1, i as u32 + 100]))
            .collect();
        let dataset = Arc::new(TrainingDataset::from_samples(samples));
        let cfg = DataLoaderConfig {
            batch_size: 3,
            max_seq_len: 16,
            shuffle: true,
            seed: 77,
            ..Default::default()
        };

        let expected: Vec<(Vec<usize>, Vec<i32>)> =
            DataLoader::new(Arc::clone(&dataset), cfg.clone(), None)
                .map(|b| {
                    b.input_ids.eval();
                    (b.sample_indices, b.input_ids.as_slice::<i32>().to_vec())
                })
                .collect();

        let prefetched: Vec<TrainingBatch> =
            DataLoader::new(Arc::clone(&dataset), cfg.clone(), None)
                .prefetch(DEFAULT_PREFETCH_DEPTH)
                .collect();
        let got: Vec<(Vec<usize>, Vec<i32>)> = prefetched
            .iter()
            .map(|b| {
                assert_eq!(b.input_ids.shape(), &[3, 2]);
                b.input_ids.eval();
                b.labels.eval();
                b.attention_mask.eval();
                (
                    b.sample_indices.clone(),
                    b.input_ids.as_slice::<i32>().to_vec(),
                )
            })
            .collect();
        assert_eq!(got, expected);
        pmetal_runtime::check_unobserved_error().expect("no bridge op failed");

        // Early drop after 2 batches must join cleanly without hanging.
        let partial: Vec<Vec<usize>> = DataLoader::new(dataset, cfg, None)
            .prefetch_checked(2)
            .take(2)
            .map(|r| {
                let batch = r.expect("valid batch");
                batch.input_ids.eval();
                batch.sample_indices
            })
            .collect();
        let expected_indices: Vec<Vec<usize>> = expected.into_iter().map(|(idx, _)| idx).collect();
        assert_eq!(partial, expected_indices[..2]);
    }

    #[test]
    fn dataloader_prefetch_stages_raw_cpu_pixels_for_multimodal_batches() {
        use crate::image_processing::{FixedSizeImageProcessor, FixedSizeImageProcessorConfig};
        let dir = tempfile::tempdir().unwrap();
        let img_a = dir.path().join("a.png");
        let img_b = dir.path().join("b.png");
        image::RgbImage::from_pixel(4, 4, image::Rgb([10, 20, 30]))
            .save(&img_a)
            .unwrap();
        image::RgbImage::from_pixel(4, 4, image::Rgb([40, 50, 60]))
            .save(&img_b)
            .unwrap();

        let dataset = TrainingDataset::from_samples(vec![
            Sample::with_images(vec![1, 2], vec![1, 2], vec![img_a]),
            Sample::with_images(vec![3, 4], vec![3, 4], vec![img_b]),
        ]);
        let processor = Arc::new(FixedSizeImageProcessor::new(
            FixedSizeImageProcessorConfig {
                size: (4, 4),
                ..Default::default()
            },
        ));
        let cfg = DataLoaderConfig {
            batch_size: 2,
            shuffle: false,
            ..Default::default()
        };
        let mut batches = DataLoader::new(dataset, cfg, Some(processor)).prefetch(2);
        let batch = batches.next().expect("multimodal batch");
        let pixels = batch.pixel_values.expect("pixel_values built on consumer");
        pixels.eval();
        assert_eq!(pixels.shape(), &[2, 3, 4, 4]);
        assert!(batches.next().is_none());
        pmetal_runtime::check_unobserved_error().expect("no bridge op failed");
    }
}
