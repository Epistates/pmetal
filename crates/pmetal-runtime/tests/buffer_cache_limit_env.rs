#![allow(unsafe_code)]

//! `PMETAL_CACHE_LIMIT_MB` names the buffer-cache limit the first op sets,
//! for commands with no flag of their own. Its own test binary, so the
//! variable is read before any op.

use pmetal_runtime::inline_array::InlineArray;
use pmetal_runtime::memory::set_buffer_cache_limit;

#[test]
fn the_environment_names_the_default_limit() {
    // SAFETY: the only test in this process, before it starts any thread
    // that reads the environment.
    unsafe { std::env::set_var("PMETAL_CACHE_LIMIT_MB", "64") };
    let first = InlineArray::from_f32(1.0);
    first.eval();
    assert_eq!(set_buffer_cache_limit(0), 64 << 20);
}
