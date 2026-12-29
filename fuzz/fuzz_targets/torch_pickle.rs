#![no_main]

use libfuzzer_sys::fuzz_target;

// Fuzz StoredZip directly from memory slices without creating /tmp files.
#[path = "../../crates/pmetal-core/src/torch/zip.rs"]
mod zip;
use pmetal_core::{PMetalError, Result};

fuzz_target!(|data: &[u8]| {
    pmetal_hub::torch::fuzz_unpickle(data);

    // Exercise full ZIP / ZIP64 central-directory, extra-field, and CRC-32 parsing in memory.
    if data.starts_with(b"PK") {
        if let Ok(archive) = zip::StoredZip::parse(data) {
            if let Some((root, pkl)) = archive.find_suffix("data.pkl") {
                pmetal_hub::torch::fuzz_unpickle(pkl);
                let _ = archive.entry(&format!("{root}/byteorder"));
                let _ = archive.entry_range(&format!("{root}/data/0"));
            }
        }
    }
});
