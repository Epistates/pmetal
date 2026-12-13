//! Resident-memory leak test for Metal command-buffer allocation.
//!
//! Kept in its own test binary so `ps -o rss=` observes only this test.

use objc2_metal::MTLCommandBuffer as _;
use pmetal_metal::MetalContext;
use pmetal_metal::context::CommandQueueExt as _;

/// Resident memory of this process, in KiB.
fn resident_kib() -> i64 {
    let out = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output()
        .expect("ps");
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse()
        .expect("ps prints a number")
}

/// Command buffers made through the queue extension do not pile up on a
/// thread with no autorelease pool; made with `queue.commandBuffer()`
/// directly, 10,000 of them held about 18 MiB.
#[test]
fn new_command_buffers_do_not_accumulate() {
    let ctx = MetalContext::new().unwrap();
    let run = || {
        for _ in 0..10_000 {
            let command_buffer = ctx.command_queue().new_command_buffer().unwrap();
            command_buffer.commit();
            command_buffer.waitUntilCompleted();
        }
    };
    run();
    let before = resident_kib();
    run();
    let growth_kib = resident_kib() - before;
    assert!(
        growth_kib < 6 * 1024,
        "10k command buffers grew resident memory by {growth_kib} KiB"
    );
}
