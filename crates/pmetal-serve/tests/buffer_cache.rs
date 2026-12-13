//! Requests of every length leave the buffer cache bounded.
//!
//! Each request's prompt and answer have their own length, so the buffers one
//! frees rarely fit the next: MLX's cache, unbounded, keeps them all, which
//! a server that runs all day cannot afford. `pmetal serve --cache-limit`
//! bounds it (256 MB by default), and the bridge bounds it when no limit is
//! set. This is its own test binary, so the limits it sets reach nothing else.

mod support;

use axum::http::StatusCode;
use pmetal_runtime::inline_array::{clear_cache, get_active_memory, get_cache_memory};
use pmetal_runtime::memory::set_buffer_cache_limit;
use serde_json::json;
use support::*;

/// Forty chat requests, each prompt and answer a different length.
/// A distinct prefix per request ensures two-segment shared-prefix KV caching
/// does not deduplicate prompts into a single prefix entry, while keeping
/// prompt length below `prefill_step_size` (`2048`) so inter-chunk
/// `clear_cache()` does not reset the unbounded cache measurement.
async fn varied_requests(router: &axum::Router) {
    for n in 0..40usize {
        let prompt = format!("r{n} {}", "the thin hit ".repeat(1 + n * 5));
        let body = json!({
            "model": MODEL_ID,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1 + n % 11,
            "temperature": 0,
        });
        let reply = post(router, "/v1/chat/completions", &body).await;
        assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    }
}

#[tokio::test]
async fn requests_of_every_length_leave_the_buffer_cache_bounded() {
    let (router, _dir) = app(4096);
    // Warm: the model's weights and the server's first allocations.
    varied_requests(&router).await;

    // Unbounded, as asked: the cache keeps what every request freed.
    let limit = 8 << 20;
    set_buffer_cache_limit(usize::MAX);
    clear_cache();
    varied_requests(&router).await;
    let unbounded = get_cache_memory();
    assert!(
        unbounded > 4 * limit,
        "unbounded, the cache held only {unbounded} bytes: the test cannot tell"
    );

    // Bounded, as `pmetal serve --cache-limit 8` sets it: the same requests
    // leave at most the limit (and a buffer a free found just under it).
    set_buffer_cache_limit(limit);
    clear_cache();
    let active = get_active_memory();
    varied_requests(&router).await;
    let held = get_cache_memory();
    assert!(
        held <= limit + (2 << 20),
        "the cache holds {held} bytes against a limit of {limit}"
    );
    // And nothing a request used stays in use after it.
    let after = get_active_memory();
    assert!(
        after <= active + (4 << 20),
        "active memory grew from {active} to {after} bytes over forty requests"
    );
}
