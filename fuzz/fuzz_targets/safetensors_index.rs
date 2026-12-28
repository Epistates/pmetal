#![no_main]

use libfuzzer_sys::fuzz_target;
use pmetal_core::safetensors_index::{ShardIndex, dtype_bits, is_safe_relative_path};

fuzz_target!(|data: &[u8]| {
    if let Ok(s) = std::str::from_utf8(data) {
        let safe = is_safe_relative_path(s);
        if safe {
            assert!(!s.is_empty());
            assert!(!s.contains('\\'));
            assert!(!s.contains('\0'));
        }
        let _ = dtype_bits(s);
    }

    if let Ok(index) = ShardIndex::parse(data) {
        // Every parsed shard path must satisfy the directory-escape guard.
        for shard in index.shards() {
            assert!(
                is_safe_relative_path(shard),
                "parsed unsafe shard path: {shard:?}"
            );
        }
        let serialized = index.to_json();
        let reparsed = ShardIndex::parse(serialized.as_bytes());
        assert!(reparsed.is_ok(), "round-trip ShardIndex::to_json failed");
    }
});
