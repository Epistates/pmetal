#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    pmetal_hub::torch::fuzz_unpickle(data);
});
