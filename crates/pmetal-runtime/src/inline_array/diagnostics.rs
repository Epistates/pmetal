#![allow(unsafe_code)]

//! Diagnostic and resource-management entry points.
//!
//! These free functions are thin wrappers around global MLX runtime state:
//! graph introspection, Metal GPU capture, memory tracking, stream management,
//! global compile toggles, and buffer-layout verification.

use super::InlineArray;
use super::RawBuf;
use super::ffi::*;
use super::{ARRAY_BUF_ALIGN, ARRAY_BUF_SIZE};

/// Whether MLX has a Metal backend and is currently targeting the GPU.
pub fn metal_available() -> bool {
    // SAFETY: reads MLX device state without borrowing any arrays.
    unsafe { mlx_inline_metal_available() }
}

/// Whether MLX can execute GPU Neural Accelerator (NAX) kernels on this
/// machine (Apple M5+ on macOS 26.2+ with NAX-enabled MLX build).
pub fn is_nax_available() -> bool {
    // SAFETY: reads MLX device/NAX capability state without borrowing arrays.
    unsafe { mlx_inline_is_nax_available() }
}

/// Recommended MLX environment variables for Apple M5+ NAX acceleration.
pub fn recommended_nax_env() -> &'static [(&'static str, &'static str)] {
    &[("MLX_ENABLE_INT8_QMM", "1"), ("MLX_METAL_FAST_SYNCH", "1")]
}

/// Enable recommended Apple M5+ NAX MLX runtime tuning flags
/// (`MLX_ENABLE_INT8_QMM=1`, `MLX_METAL_FAST_SYNCH=1`) through MLX's
/// thread-safe `mlx::core::config::update` API — without mutating process
/// environment variables — for any key not already explicitly set in the
/// environment.
///
/// Call early at process startup (before the first GPU fence is constructed,
/// since MLX caches `MLX_METAL_FAST_SYNCH` per fence). Returns `true` when
/// NAX is available and at least one setting was applied.
pub fn enable_m5_nax_tuning() -> bool {
    if !is_nax_available() {
        return false;
    }
    let mut applied = false;
    for &(key, val) in recommended_nax_env() {
        if std::env::var_os(key).is_none()
            && let Ok(parsed) = val.parse::<i32>()
            && let Ok(c_key) = std::ffi::CString::new(key)
        {
            // SAFETY: `c_key` is a valid NUL-terminated C string for the call.
            if unsafe { mlx_inline_set_config_int(c_key.as_ptr(), parsed) != 0 } {
                applied = true;
            }
        }
    }
    applied
}

// ── Graph / compile helpers ───────────────────────────────────────────────

/// Count the number of unique nodes in the computation graph rooted at this
/// array.  Useful for diagnosing performance — each node becomes a Metal
/// kernel dispatch during eval.
pub fn graph_node_count(arr: &InlineArray) -> usize {
    unsafe { mlx_inline_graph_node_count(&arr.raw) }
}

/// Count unique ArrayDesc nodes (the REAL graph nodes that map to dispatches).
pub fn graph_desc_count(arr: &InlineArray) -> usize {
    unsafe { mlx_inline_graph_desc_count(&arr.raw) }
}

/// Dump the graph topology to stderr: print every node's primitive type and shape.
pub fn graph_dump(arr: &InlineArray) {
    unsafe { mlx_inline_graph_dump(&arr.raw) }
}

/// Start a Metal GPU capture to the given .gputrace path.
/// Must run with MTL_CAPTURE_ENABLED=1 environment variable.
///
/// Diagnostic entry point for Xcode GPU traces — retained for ad-hoc profiling.
pub fn metal_start_capture(path: &str) -> bool {
    let Ok(c_path) = std::ffi::CString::new(path) else {
        return false;
    };
    // SAFETY: `c_path` is a valid NUL-terminated C string for the duration of the call.
    unsafe { mlx_inline_metal_start_capture(c_path.as_ptr()) == 0 }
}

/// Point MLX at a specific `mlx.metallib` (upstream `set_metallib_path`,
/// MLX >= 0.32). Lazy: MLX consults the stored path when the Metal device
/// first loads its kernel library, so call this before the first GPU op.
///
/// The bridge already points MLX at the metallib its own build produced
/// (see [`crate::metallib`]); an application that ships its own copy calls
/// this to use that one instead.
pub fn set_metallib_path(path: &str) {
    let Ok(c_path) = std::ffi::CString::new(path) else {
        return;
    };
    // SAFETY: `c_path` is a valid NUL-terminated C string for the duration of the call.
    unsafe { mlx_inline_set_metallib_path(c_path.as_ptr()) }
}

/// The `mlx.metallib` MLX loads (or loaded) its kernels from, as last given to
/// [`set_metallib_path`] or chosen by the bridge at load. `None` when MLX is
/// left to its own search (next to the binary, then the path compiled into
/// libmlx).
pub fn metallib_path() -> Option<std::path::PathBuf> {
    // SAFETY: returns a pointer into MLX's stored std::string, copied here
    // before anything can set it again.
    let raw = unsafe { mlx_inline_get_metallib_path() };
    if raw.is_null() {
        return None;
    }
    let path = unsafe { std::ffi::CStr::from_ptr(raw) }.to_string_lossy();
    (!path.is_empty()).then(|| std::path::PathBuf::from(path.into_owned()))
}

/// Build MLX's Metal device now, loading the metallib given to
/// [`set_metallib_path`].
///
/// MLX otherwise builds it on the first allocation. If the library can't be
/// loaded, that throws from whichever bridge call allocates first, and several
/// (memory queries, `synchronize`, stream setup) have no error guard, so the
/// process aborts; the guarded ones leave placeholder arrays that a caller
/// that doesn't check each op keeps computing on. Calling this first turns
/// that into one error, reported before any work starts.
///
/// [`validate_metallib`] catches a wrong or truncated file without the GPU;
/// this also catches one whose header is intact but whose contents MLX
/// rejects, such as a metallib format it no longer supports.
pub fn init_device() -> crate::RuntimeResult<()> {
    crate::expect_runtime_errors(|| {
        // SAFETY: C++ catches every exception and reports it via the thread-local error channel.
        unsafe { mlx_inline_init_device() };
        crate::check_last_error()
    })
}

/// Check that `path` looks like a whole Metal library before handing it to
/// [`set_metallib_path`], without touching the GPU.
///
/// MLX builds its Metal device on the first allocation, and a library it
/// can't load makes that throw from whichever bridge call allocates first,
/// often outside any error guard, which aborts the process. Rejecting a bad
/// file here lets the caller fall back or report it instead. The header starts
/// with the magic `MTLB` and records the file's total size as a little-endian
/// u64 at offset 16 (true of MLX's metallib and of Apple's own), so this
/// catches a wrong file, an empty one, and a truncated copy.
pub fn validate_metallib(path: &std::path::Path) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind, Read};

    let invalid = |why: String| Error::new(ErrorKind::InvalidData, why);
    let mut file = std::fs::File::open(path)?;
    let actual = file.metadata()?.len();
    let mut header = [0u8; 24];
    file.read_exact(&mut header)
        .map_err(|_| invalid(format!("{actual} bytes is too short for a Metal library")))?;
    if &header[..4] != b"MTLB" {
        return Err(invalid("not a Metal library (no MTLB header)".into()));
    }
    let declared_bytes: [u8; 8] = header[16..24]
        .try_into()
        .map_err(|_| invalid("MTLB header length field is not 8 bytes".into()))?;
    let declared = u64::from_le_bytes(declared_bytes);
    if declared != actual {
        return Err(invalid(format!(
            "header declares {declared} bytes but the file has {actual}; it is truncated or corrupt"
        )));
    }
    Ok(())
}

/// Stop the Metal GPU capture.
///
/// Diagnostic entry point — retained for ad-hoc profiling.
pub fn metal_stop_capture() {
    unsafe { mlx_inline_metal_stop_capture() }
}

// ── Memory limits ────────────────────────────────────────────────────────

/// Set wired memory limit to maximum recommended — CRITICAL for GPU performance.
/// Without this, Metal buffers may be paged out causing massive overhead.
/// Returns previous limit.
pub fn set_wired_limit_max() -> usize {
    let max_size = unsafe { mlx_inline_get_max_recommended_size() };
    if max_size > 0 {
        unsafe { mlx_inline_set_wired_limit(max_size) }
    } else {
        0
    }
}

/// Set `MLX_MAX_MB_PER_BUFFER` through MLX's thread-safe config API instead
/// of mutating process environment variables at runtime.
pub(crate) fn set_max_mb_per_buffer(mb: i32) -> bool {
    // SAFETY: C++ catches exceptions and guards against unsupported MLX builds.
    unsafe { mlx_inline_set_max_mb_per_buffer(mb) != 0 }
}

struct WiredLimitState {
    depth: usize,
    baseline: usize,
}

static WIRED_LIMIT_STATE: std::sync::Mutex<WiredLimitState> =
    std::sync::Mutex::new(WiredLimitState {
        depth: 0,
        baseline: 0,
    });

/// The wired memory limit at the device's maximum recommended working set
/// size for as long as the value lives, then back to what it was before the
/// first active guard entered.
///
/// Wired buffers stay resident, which keeps Metal from paging a model's
/// weights and KV cache out between decode steps. A generation holds one for
/// its duration. Guards nest and overlap safely (including FIFO drop order);
/// the baseline limit is restored only when the last active guard drops.
#[must_use = "the limit is raised only while this lives"]
pub struct WiredLimit {
    _private: (),
}

impl WiredLimit {
    /// Raise the wired limit to the device's maximum recommended size.
    pub fn max() -> Self {
        let mut state = WIRED_LIMIT_STATE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.depth == 0 {
            state.baseline = set_wired_limit_max();
        }
        state.depth = state
            .depth
            .checked_add(1)
            .expect("WiredLimit refcount overflow");
        Self { _private: () }
    }
}

impl Drop for WiredLimit {
    fn drop(&mut self) {
        let mut state = WIRED_LIMIT_STATE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        debug_assert!(state.depth > 0, "WiredLimit refcount underflow");
        state.depth = state.depth.saturating_sub(1);
        if state.depth == 0 {
            set_wired_limit(state.baseline);
            state.baseline = 0;
        }
    }
}

/// Set the wired memory limit, clamped to what the device allows.
///
/// Returns the previous limit. Asking for more than
/// [`get_max_recommended_size`] is not an error: the bridge clamps, because
/// MLX's own `set_wired_limit` throws on an over-large request and this runs
/// on the decode path where that would terminate the process.
pub fn set_wired_limit(limit: usize) -> usize {
    unsafe { mlx_inline_set_wired_limit(limit) }
}

/// The device's maximum recommended working set size.
///
/// This is the number MLX validates `set_wired_limit` against, read from the
/// device rather than estimated from installed RAM. The ratio to `hw.memsize`
/// is not a constant: 84% on a 128 GB M4 Max, 74% on a 16 GB M4 mini.
pub fn get_max_recommended_size() -> usize {
    unsafe { mlx_inline_get_max_recommended_size() }
}

/// MLX's memory limit in bytes: a guideline for the most the allocator uses
/// during graph evaluation, past which (with no RAM or swap left) an
/// allocation fails. Defaults to 1.5 times [`get_max_recommended_size`] on a
/// Metal device.
pub fn get_memory_limit() -> usize {
    unsafe { mlx_inline_get_memory_limit() }
}

/// Set the memory limit (see [`get_memory_limit`]). Returns the previous one.
pub fn set_memory_limit(limit: usize) -> usize {
    unsafe { mlx_inline_set_memory_limit(limit) }
}

/// Set the buffer-cache limit: past it, free buffers are returned to the
/// system on the next allocation. `0` turns the cache off and `usize::MAX`
/// leaves it unbounded, as MLX has it; a limit set here always stands. With
/// none set, the first op sets [`default_cache_limit`]. Returns the previous
/// limit.
pub fn set_cache_limit(limit: usize) -> usize {
    unsafe { mlx_inline_set_cache_limit(limit) }
}

/// The buffer-cache limit in force: the one set, or once an op has run the
/// default.
pub fn cache_limit() -> usize {
    unsafe { mlx_inline_get_cache_limit() }
}

/// The buffer-cache limit the first op sets when none was: a tenth of the
/// device's recommended working set (about 10 GB on a 128 GB Mac, 1.2 GB on a
/// 16 GB one). MLX's own default is its whole memory limit, which work of
/// varying shapes fills.
pub fn default_cache_limit() -> usize {
    unsafe { mlx_inline_default_cache_limit() }
}

/// What MLX knows about the GPU.
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize)]
#[non_exhaustive]
pub struct DeviceInfo {
    /// Marketing name, e.g. "Apple M4 Max".
    pub device_name: String,
    /// Metal architecture name, e.g. "applegpu_g16s".
    pub architecture: String,
    /// Installed RAM in bytes (the GPU shares it).
    pub memory_size: u64,
    /// The device's `recommendedMaxWorkingSetSize` in bytes: what
    /// [`set_wired_limit`] is checked against.
    pub max_recommended_working_set_size: u64,
    /// The largest single buffer Metal will allocate, in bytes.
    pub max_buffer_length: u64,
    /// Metal's resource limit (`iogpu.rsrc_limit`): the most buffers alive at once.
    pub resource_limit: u64,
}

/// Describe the GPU MLX runs on.
///
/// # Errors
/// When there is no Metal device, or MLX can't build it.
pub fn device_info() -> crate::RuntimeResult<DeviceInfo> {
    let mut buf: Vec<std::ffi::c_char> = vec![0; 1024];
    let len = crate::expect_runtime_errors(|| {
        loop {
            // SAFETY: `buf` is `buf.len()` writable bytes.
            let len = unsafe { mlx_inline_device_info_json(buf.as_mut_ptr(), buf.len()) };
            if len == 0 {
                crate::check_last_error()?;
                return Err(crate::RuntimeError::CxxException(
                    "[device_info] MLX reports no device".into(),
                ));
            }
            if len < buf.len() {
                return Ok(len);
            }
            buf = vec![0; len + 1];
        }
    })?;
    // SAFETY: the callee wrote `len` bytes and a NUL into `buf`.
    let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), len) };
    serde_json::from_slice(bytes).map_err(|e| {
        crate::RuntimeError::CxxException(format!(
            "[device_info] unreadable device description: {e}"
        ))
    })
}

// ── Stream management ────────────────────────────────────────────────────

/// Create this thread's generation stream, once per thread; make it the
/// default with [`set_generation_stream`]. Matches Python's
/// `generation_stream = mx.new_stream(mx.default_device())`. Each thread has
/// its own, since an MLX stream works only on the thread that created it.
pub fn new_generation_stream() {
    unsafe {
        mlx_inline_new_stream();
    }
}

/// Set the generation stream as the default stream for all ops.
pub fn set_generation_stream() {
    unsafe {
        mlx_inline_set_default_stream(0);
    }
}

/// Restore MLX's original default stream (GPU stream on the default device).
///
/// Must be called after generation completes and before returning from the
/// inference function, so that InlineArray drops execute on the main stream
/// instead of the generation stream. Without this, array destructors race
/// with Metal teardown and cause SIGSEGV at program exit.
pub fn reset_default_stream() {
    unsafe {
        mlx_inline_reset_default_stream();
    }
}

/// Synchronize the generation stream (wait for all pending GPU work).
pub fn synchronize() {
    unsafe {
        mlx_inline_synchronize();
    }
}

/// Give back the streams MLX made for this thread.
///
/// MLX makes streams for every thread that runs an op (the default streams)
/// and for every thread that makes a generation stream, and a worker thread
/// for each CPU stream, and keeps them until the thread gives them back. A
/// thread that comes and goes (one per request, on a pool) leaves about
/// 100 KiB of resident memory and an idle OS thread behind for the life of the
/// process unless it calls this before it ends, which [`ThreadStreams`] does.
/// A long-lived thread, like a model thread, needs it once, at the end.
///
/// The thread must be done with its arrays: anything it queued is finished
/// first, but an array it built and evaluates later, on whatever thread, has
/// lost the stream it records. Calling it empties MLX's shared compile cache
/// too, so the next fused op on any thread compiles again; it is not for a
/// hot path.
pub fn release_thread_streams() {
    unsafe { mlx_inline_release_thread_streams() }
}

/// Calls [`release_thread_streams`] when dropped: the first thing a task
/// that runs on a short-lived thread creates.
#[must_use = "the streams go back when this is dropped"]
pub struct ThreadStreams {
    _not_send: std::marker::PhantomData<*const ()>,
}

impl ThreadStreams {
    /// Give back this thread's streams when the value is dropped.
    pub fn release_on_drop() -> Self {
        Self {
            _not_send: std::marker::PhantomData,
        }
    }
}

impl Drop for ThreadStreams {
    fn drop(&mut self) {
        release_thread_streams();
    }
}

thread_local! {
    /// Open [`GenerationStream`]s on this thread.
    static STREAM_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// This thread's generation stream as the default stream, for as long as the
/// value lives.
///
/// [`new_generation_stream`] + [`set_generation_stream`] + [`synchronize`] +
/// [`reset_default_stream`] have to pair up on every path out of a
/// generation, early returns and panics included: a default stream left
/// pointing at the generation stream makes array destructors run on it and
/// race Metal's teardown. This does the pairing. Dropping it waits for the
/// stream's pending work, then restores MLX's own default stream. Guards nest;
/// only the outermost one restores.
///
/// The stream belongs to the thread that made it, so the guard is neither
/// `Send` nor `Sync`.
#[must_use = "the stream is the default only while this lives"]
pub struct GenerationStream {
    _not_send: std::marker::PhantomData<*const ()>,
}

impl GenerationStream {
    /// Make this thread's generation stream (once per thread) the default.
    pub fn enter() -> Self {
        STREAM_DEPTH.with(|depth| {
            if depth.get() == 0 {
                new_generation_stream();
                set_generation_stream();
            }
            depth.set(depth.get() + 1);
        });
        Self {
            _not_send: std::marker::PhantomData,
        }
    }
}

impl Drop for GenerationStream {
    fn drop(&mut self) {
        STREAM_DEPTH.with(|depth| {
            depth.set(depth.get() - 1);
            if depth.get() == 0 {
                synchronize();
                reset_default_stream();
            }
        });
    }
}

// ── Cache / compile toggles ──────────────────────────────────────────────

/// Clear the Metal buffer cache — frees unused GPU memory.
/// Call periodically during generation to prevent memory accumulation.
pub fn clear_cache() {
    unsafe { mlx_inline_clear_cache() }
}

/// Enable MLX global compilation — fuses ops across the entire computation
/// graph.
///
/// Diagnostic toggle — retained for A/B perf experiments; not wired into
/// production paths (compile is managed per-fn via `mlx::core::compile`).
pub fn enable_compile() {
    unsafe { mlx_inline_enable_compile() }
}

/// Disable MLX global compilation.
///
/// Diagnostic toggle — retained for A/B perf experiments.
pub fn disable_compile() {
    unsafe { mlx_inline_disable_compile() }
}

// ── Batched eval ─────────────────────────────────────────────────────────

/// Eval a batch of arrays in a SINGLE GPU submission, then detach each one.
/// This is critical for cache arrays: eval+detach severs the computation
/// graph chain across decode steps without per-array sync barriers.
pub fn eval_and_detach_many(arrays: &mut [&mut InlineArray]) {
    if arrays.is_empty() {
        return;
    }
    let mut ptrs: Vec<*mut RawBuf> = arrays
        .iter_mut()
        .map(|a| &mut a.raw as *mut RawBuf)
        .collect();
    unsafe {
        mlx_inline_eval_many(ptrs.as_mut_ptr(), ptrs.len() as i32);
    }
    for a in arrays.iter_mut() {
        unsafe {
            mlx_inline_detach(&mut a.raw);
        }
    }
}

// ── Memory tracking ──────────────────────────────────────────────────────

/// Metal memory: bytes currently in use by live arrays.
pub fn get_active_memory() -> usize {
    unsafe { mlx_inline_get_active_memory() }
}

/// Metal memory: bytes freed but held in buffer cache for reuse.
pub fn get_cache_memory() -> usize {
    unsafe { mlx_inline_get_cache_memory() }
}

/// Metal memory: high-water mark of active memory.
pub fn get_peak_memory() -> usize {
    unsafe { mlx_inline_get_peak_memory() }
}

/// Reset the peak memory tracker.
pub fn reset_peak_memory() {
    unsafe { mlx_inline_reset_peak_memory() }
}

// ── Buffer-layout verification ───────────────────────────────────────────

/// Panic at runtime if the Rust buffer constants don't match the C++ values.
/// Call once at program startup (or in a test).
pub fn verify_buffer_layout() {
    let sz = unsafe { mlx_inline_array_size() };
    let al = unsafe { mlx_inline_array_align() };
    assert!(
        sz <= ARRAY_BUF_SIZE,
        "mlx::core::array is {sz} bytes but ARRAY_BUF_SIZE={ARRAY_BUF_SIZE}"
    );
    assert!(
        al <= ARRAY_BUF_ALIGN,
        "mlx::core::array alignment is {al} but ARRAY_BUF_ALIGN={ARRAY_BUF_ALIGN}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The metallib this build uses and hands out, which the header check must
    /// accept. build.rs exports its path, since with a reused MLX prefix it is
    /// not under OUT_DIR; it exports none when there is no metallib (no
    /// `metal` feature), and then there is nothing to check.
    #[test]
    fn the_built_metallib_validates() {
        let Some(built) = option_env!("PMETAL_RUNTIME_MLX_METALLIB") else {
            return;
        };
        validate_metallib(std::path::Path::new(built)).expect("MLX's own metallib is valid");
    }

    #[test]
    fn a_wrong_empty_or_truncated_file_is_rejected() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let write = |name: &str, bytes: &[u8]| {
            let p = dir.join(name);
            std::fs::write(&p, bytes).unwrap();
            p
        };
        let header = |size: u64| {
            let mut h = b"MTLB".to_vec();
            h.resize(16, 0);
            h.extend_from_slice(&size.to_le_bytes());
            h
        };

        let mut whole = header(64);
        whole.resize(64, 0);
        assert!(validate_metallib(&write("whole", &whole)).is_ok());

        let mut truncated = header(64);
        truncated.resize(40, 0);
        assert!(validate_metallib(&write("truncated", &truncated)).is_err());
        assert!(validate_metallib(&write("empty", b"")).is_err());
        assert!(validate_metallib(&write("text", b"not a metallib, just some text")).is_err());
        assert!(validate_metallib(&dir.join("missing")).is_err());
    }

    /// ⚠️ The regression this exists for: `get_max_recommended_size` returned
    /// `hw.memsize * 3 / 4` on the theory that Metal recommends 75% of RAM.
    /// The real ratio is not a constant (84% on a 128 GB M4 Max, 74% on a
    /// 16 GB M4 mini), so on the mini the estimate came out 160 MB *above* the
    /// device maximum, `mlx::core::set_wired_limit` threw, and the uncaught
    /// exception terminated the process before a single token was decoded.
    /// Both engines call this on every generate.
    #[test]
    #[serial_test::serial(wired_limit)]
    fn the_recommended_size_is_always_a_legal_wired_limit() {
        let max = get_max_recommended_size();
        assert!(max > 0, "device reported no working set size");

        // Would have aborted the test binary, not failed the assertion.
        let previous = set_wired_limit(max);
        crate::check_unobserved_error().expect("setting the reported maximum is legal");
        set_wired_limit(previous);
    }

    /// Over-asking is clamped rather than thrown, so a caller that does its own
    /// sizing arithmetic cannot take the process down.
    #[test]
    #[serial_test::serial(wired_limit)]
    fn an_oversized_request_is_clamped_not_fatal() {
        let previous = set_wired_limit(usize::MAX);
        crate::check_unobserved_error().expect("an oversized request is clamped");
        set_wired_limit(previous);
    }

    /// The guard raises the limit and gives back exactly the one it found,
    /// nested guards included.
    #[test]
    #[serial_test::serial(wired_limit)]
    fn the_wired_limit_guard_restores_what_it_found() {
        let found = set_wired_limit(1 << 30);
        {
            let _outer = WiredLimit::max();
            let during = set_wired_limit(get_max_recommended_size());
            assert!(during >= 1 << 30, "raised: {during}");
            {
                let _inner = WiredLimit::max();
            }
            // The inner guard restored the outer's raised limit, not the
            // original one.
            assert_eq!(set_wired_limit(get_max_recommended_size()), during);
        }
        let restored = set_wired_limit(found);
        assert_eq!(restored, 1 << 30, "the guard restored the limit it found");
        crate::check_unobserved_error().expect("no bridge op failed");
    }

    /// Overlapping guards dropped in FIFO order keep the limit raised until
    /// the last active guard drops, then restore the saved baseline.
    #[test]
    #[serial_test::serial(wired_limit)]
    fn fifo_dropped_wired_limit_guards_keep_max_until_last_drops() {
        let found = set_wired_limit(1 << 30);
        let first = WiredLimit::max();
        let during = set_wired_limit(get_max_recommended_size());
        assert!(during >= 1 << 30, "raised: {during}");
        let second = WiredLimit::max();

        // Dropping the first guard while the second is still alive must not
        // clobber the raised wired limit.
        drop(first);
        assert_eq!(
            set_wired_limit(get_max_recommended_size()),
            during,
            "FIFO drop of first guard must keep wired limit raised"
        );

        drop(second);
        let restored = set_wired_limit(found);
        assert_eq!(
            restored,
            1 << 30,
            "last guard drop must restore original baseline"
        );
        crate::check_unobserved_error().expect("no bridge op failed");
    }

    #[test]
    fn nax_capability_and_tuning_helpers_are_well_behaved() {
        let env = recommended_nax_env();
        assert!(env.contains(&("MLX_ENABLE_INT8_QMM", "1")));
        assert!(env.contains(&("MLX_METAL_FAST_SYNCH", "1")));

        let nax = is_nax_available();
        let applied = enable_m5_nax_tuning();
        // On non-NAX builds/hardware, tuning must report false cleanly.
        if !nax {
            assert!(!applied);
        }
        crate::check_unobserved_error().expect("NAX helpers must not record bridge errors");
    }
}
