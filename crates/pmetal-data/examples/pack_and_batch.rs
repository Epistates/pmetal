//! Offline sequence packing and deterministic length-grouped batching with state restore.
//!
//! Run with:
//! `cargo run -p pmetal-data --example pack_and_batch`

use pmetal_data::{
    DataLoader, DataLoaderConfig, PackerConfig, Sample, SequencePacker, TrainingDataset,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let samples: Vec<Sample> = [12usize, 48, 8, 36, 20, 44, 16, 28]
        .into_iter()
        .enumerate()
        .map(|(i, len)| Sample::new(vec![(i as u32) + 10; len]))
        .collect();

    // 1. First-fit / best-fit sequence packing with efficiency statistics.
    let packer = SequencePacker::new(PackerConfig::with_max_length(64).with_padding(8, 0));
    let (packed, stats) = packer.pack_with_stats(&samples)?;
    assert_eq!(packed.len(), stats.num_batches);
    println!(
        "Packed {} sequences into {} rows (efficiency={:.1}%, padding_tokens={})",
        stats.num_sequences,
        stats.num_batches,
        stats.efficiency * 100.0,
        stats.padding_tokens
    );

    // 2. Deterministic DataLoader with length grouping + checkpoint state/restore.
    let dataset = TrainingDataset::from_samples(samples);
    let cfg = DataLoaderConfig::builder()
        .batch_size(2)
        .max_seq_len(64)
        .shuffle(true)
        .seed(7)
        .pad_token_id(0)
        .drop_last(false)
        .rank(0)
        .world_size(1)
        .build();
    let mut loader = DataLoader::new(dataset.clone(), cfg.clone(), None).with_length_grouping(2);

    let first_batch = loader.next_batch().expect("first batch");
    let saved_state = loader.state();
    let second_batch = loader.next_batch().expect("second batch");
    println!(
        "Batch 1 sample indices {:?}; Batch 2 sample indices {:?}",
        first_batch.sample_indices, second_batch.sample_indices
    );

    // Restoring to `saved_state` reproduces the exact same second batch.
    let mut resumed = DataLoader::new(dataset, cfg, None).with_length_grouping(2);
    resumed.restore(saved_state)?;
    let replayed = resumed.next_batch().expect("replayed batch");
    assert_eq!(replayed.sample_indices, second_batch.sample_indices);
    println!(
        "Restored DataLoader reproduced sample indices {:?}.",
        replayed.sample_indices
    );

    Ok(())
}
