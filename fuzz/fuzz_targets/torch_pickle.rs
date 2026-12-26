#![no_main]

use libfuzzer_sys::fuzz_target;
use std::io::Write;

fuzz_target!(|data: &[u8]| {
    pmetal_hub::torch::fuzz_unpickle(data);

    // Also exercise full ZIP / ZIP64 container parsing via TorchArchive::open.
    if data.starts_with(b"PK") {
        let path =
            std::env::temp_dir().join(format!("pmetal-fuzz-torch-{}.pt", std::process::id()));
        if let Ok(mut f) = std::fs::File::create(&path) {
            let _ = f.write_all(data);
            let _ = pmetal_hub::torch::TorchArchive::open(&path);
        }
        let _ = std::fs::remove_file(&path);
    }
});
