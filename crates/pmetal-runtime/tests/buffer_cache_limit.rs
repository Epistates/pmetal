//! MLX's buffer cache is bounded unless unbounded is asked for.
//!
//! MLX keeps freed GPU buffers for reuse up to a limit that starts at its
//! whole memory limit. Work whose shapes vary leaves buffers nothing later
//! fits, so the cache grows toward that limit (a speech fine-tune reached
//! 110 GB). The bridge sets a default at the first op unless a limit was set.
//! This is its own test binary so that nothing has set a limit before it.

use pmetal_runtime::inline_array::{
    InlineArray, clear_cache, get_cache_memory, get_max_recommended_size,
};
use pmetal_runtime::memory::{
    buffer_cache_limit, default_buffer_cache_limit, set_buffer_cache_limit,
};

/// Work whose every array is a little larger than the last, so no freed
/// buffer fits a later request: each is evaluated and dropped before the
/// next. Returns the largest buffer's size in bytes.
fn growing_work(steps: usize) -> usize {
    let mut largest = 0;
    for step in 1..=steps {
        let rows = 4 * step as i32;
        let x = InlineArray::ones(&[rows, 512], pmetal_runtime::compat::Dtype::Float32);
        let y = x.multiply(&x).add(&x);
        y.eval();
        largest = largest.max(rows as usize * 512 * 4);
    }
    largest
}

#[test]
fn the_buffer_cache_is_bounded_unless_unbounded_is_asked_for() {
    // No limit set: the first op sets the default, a tenth of the device's
    // recommended working set.
    let first = InlineArray::from_f32(1.0);
    first.eval();
    let default = default_buffer_cache_limit();
    assert_eq!(default, get_max_recommended_size() / 10);
    assert!(default > 0);

    // A limit set holds under work of many shapes, and later ops leave it.
    // What it replaces is what MLX had after that first op: the default.
    let small = 8 << 20;
    let replaced = set_buffer_cache_limit(small);
    assert_eq!(
        replaced, default,
        "the first op left MLX's own limit in place"
    );
    let largest = growing_work(300);
    assert_eq!(
        buffer_cache_limit(),
        small,
        "an op replaced a limit that was set"
    );
    // A free that finds the cache just under the limit may keep its buffer.
    let held = get_cache_memory();
    assert!(
        held <= small + largest,
        "the cache holds {held} bytes against a limit of {small}"
    );

    // Unbounded, as asked: the same work keeps far more, so the bound above
    // is what held it.
    set_buffer_cache_limit(usize::MAX);
    clear_cache();
    growing_work(300);
    let unbounded = get_cache_memory();
    assert!(
        unbounded > 4 * small,
        "unbounded, the cache held only {unbounded} bytes: the test cannot tell"
    );
    clear_cache();
}
