//! Standalone versioned C99 ABI for PMetal.
//!
//! All `extern "C"` entrypoints:
//! - validate pointers via a synchronized handle table rather than dereferencing
//!   unverified opaque pointers,
//! - catch Rust panics via [`std::panic::catch_unwind`] so unwinding never
//!   crosses the C boundary,
//! - write null-terminated UTF-8 errors to caller-supplied buffers and
//!   thread-local storage.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

pub const PMETAL_ABI_VERSION_MAJOR: u32 = 0;
pub const PMETAL_ABI_VERSION_MINOR: u32 = 1;
pub const PMETAL_ABI_VERSION_PATCH: u32 = 0;
pub const PMETAL_ABI_VERSION: u32 =
    (PMETAL_ABI_VERSION_MAJOR << 16) | (PMETAL_ABI_VERSION_MINOR << 8) | PMETAL_ABI_VERSION_PATCH;

#[repr(C)]
pub struct PMetalEngine {
    _private: [u8; 0],
}

#[repr(C)]
pub struct PMetalSession {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PMetalStatus {
    Ok = 0,
    InvalidArg = 1,
    NullHandle = 2,
    NotFound = 3,
    ModelLoad = 4,
    Cancelled = 5,
    BufferTooSmall = 6,
    Unavailable = 7,
    Panic = 8,
    Internal = 9,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PMetalGenerateOptions {
    pub struct_size: u32,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    pub enable_thinking: u8,
    pub reserved: [u8; 7],
}

pub type PMetalTokenCb = Option<
    unsafe extern "C" fn(
        token_utf8: *const c_char,
        token_len: usize,
        user_data: *mut c_void,
    ) -> i32,
>;

#[allow(dead_code)]
struct EngineState {
    model_path: PathBuf,
}

#[allow(dead_code)]
struct SessionState {
    engine_id: u64,
    engine: Arc<EngineState>,
}

struct HandleTable {
    engines: HashMap<u64, Arc<EngineState>>,
    sessions: HashMap<u64, SessionState>,
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);
static HANDLES: OnceLock<Mutex<HandleTable>> = OnceLock::new();

thread_local! {
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

fn table() -> &'static Mutex<HandleTable> {
    HANDLES.get_or_init(|| {
        Mutex::new(HandleTable {
            engines: HashMap::new(),
            sessions: HashMap::new(),
        })
    })
}

fn alloc_id() -> u64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

fn write_c_buf(msg: &str, buf: *mut c_char, cap: usize) -> usize {
    let bytes = msg.as_bytes();
    if buf.is_null() || cap == 0 {
        return bytes.len();
    }
    let copy_len = bytes.len().min(cap - 1);
    // SAFETY: Caller guarantees `buf` is valid for writes of `cap` bytes.
    // We copy at most `cap - 1` bytes and always write a trailing NUL byte.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), buf.cast::<u8>(), copy_len);
        *buf.add(copy_len) = 0;
    }
    bytes.len()
}

fn set_error(msg: impl Into<String>, err_buf: *mut c_char, err_cap: usize) {
    let text = msg.into();
    write_c_buf(&text, err_buf, err_cap);
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = text;
    });
}

fn clear_error(err_buf: *mut c_char, err_cap: usize) {
    if !err_buf.is_null() && err_cap > 0 {
        // SAFETY: Caller guarantees `err_buf` is valid for at least 1 byte when `err_cap > 0`.
        unsafe {
            *err_buf = 0;
        }
    }
    LAST_ERROR.with(|slot| slot.borrow_mut().clear());
}

fn handle_id_from_ptr<T>(p: *const T) -> Option<u64> {
    if p.is_null() {
        return None;
    }
    let id = p.addr() as u64;
    (id != 0).then_some(id)
}

fn read_c_str(ptr: *const c_char, field: &str) -> Result<String, (PMetalStatus, String)> {
    if ptr.is_null() {
        return Err((
            PMetalStatus::InvalidArg,
            format!("{field} must not be null"),
        ));
    }
    // SAFETY: Caller guarantees a non-null C string pointer is NUL-terminated and readable.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    cstr.to_str().map(str::to_owned).map_err(|e| {
        (
            PMetalStatus::InvalidArg,
            format!("{field} is not valid UTF-8: {e}"),
        )
    })
}

fn run_ffi<F>(err_buf: *mut c_char, err_cap: usize, f: F) -> PMetalStatus
where
    F: FnOnce() -> Result<(), (PMetalStatus, String)>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => {
            clear_error(err_buf, err_cap);
            PMetalStatus::Ok
        }
        Ok(Err((status, msg))) => {
            set_error(msg, err_buf, err_cap);
            status
        }
        Err(_) => {
            set_error(
                "internal Rust panic caught at C ABI boundary",
                err_buf,
                err_cap,
            );
            PMetalStatus::Panic
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_abi_version() -> u32 {
    PMETAL_ABI_VERSION
}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_status_str(status: i32) -> *const c_char {
    match status {
        0 => c"ok".as_ptr(),
        1 => c"invalid argument".as_ptr(),
        2 => c"null or invalid handle".as_ptr(),
        3 => c"not found".as_ptr(),
        4 => c"model load failed".as_ptr(),
        5 => c"cancelled".as_ptr(),
        6 => c"buffer too small".as_ptr(),
        7 => c"runtime backend unavailable".as_ptr(),
        8 => c"internal panic".as_ptr(),
        9 => c"internal error".as_ptr(),
        _ => c"unknown status".as_ptr(),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_last_error(buf: *mut c_char, cap: usize) -> usize {
    catch_unwind(AssertUnwindSafe(|| {
        LAST_ERROR.with(|slot| write_c_buf(&slot.borrow(), buf, cap))
    }))
    .unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_generate_options_init(options: *mut PMetalGenerateOptions) {
    if options.is_null() {
        return;
    }
    // SAFETY: Caller guarantees non-null `options` points to writable `PMetalGenerateOptions`.
    unsafe {
        options.write(PMetalGenerateOptions {
            struct_size: std::mem::size_of::<PMetalGenerateOptions>() as u32,
            max_tokens: 256,
            temperature: 0.7,
            top_p: 0.9,
            seed: 0,
            enable_thinking: 1,
            reserved: [0; 7],
        });
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_engine_create(
    model_path_utf8: *const c_char,
    out_engine: *mut *mut PMetalEngine,
    err_buf: *mut c_char,
    err_cap: usize,
) -> PMetalStatus {
    run_ffi(err_buf, err_cap, || {
        if out_engine.is_null() {
            return Err((
                PMetalStatus::InvalidArg,
                "out_engine must not be null".into(),
            ));
        }
        // SAFETY: Checked non-null above; zero out-parameter on failure.
        unsafe {
            *out_engine = ptr::null_mut();
        }

        let model_path = read_c_str(model_path_utf8, "model_path_utf8")?;
        if model_path.trim().is_empty() {
            return Err((
                PMetalStatus::InvalidArg,
                "model_path_utf8 must not be empty".into(),
            ));
        }

        let path = Path::new(&model_path);
        if !path.exists() {
            return Err((
                PMetalStatus::NotFound,
                format!("model path does not exist: {}", path.display()),
            ));
        }
        if !path.is_dir() && !path.is_file() {
            return Err((
                PMetalStatus::ModelLoad,
                format!(
                    "model path is neither file nor directory: {}",
                    path.display()
                ),
            ));
        }

        let id = alloc_id();
        let state = Arc::new(EngineState {
            model_path: path.to_path_buf(),
        });
        let mut guard = table()
            .lock()
            .map_err(|_| (PMetalStatus::Internal, "handle table lock poisoned".into()))?;
        guard.engines.insert(id, state);

        // SAFETY: `id` is a unique non-zero handle token stored in `HANDLES`.
        // It is never dereferenced as memory anywhere in this crate.
        unsafe {
            *out_engine = ptr::without_provenance_mut(id as usize);
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_engine_free(engine: *mut PMetalEngine) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Some(id) = handle_id_from_ptr(engine) {
            if let Ok(mut guard) = table().lock() {
                guard.engines.remove(&id);
            }
        }
    }));
}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_session_create(
    engine: *mut PMetalEngine,
    out_session: *mut *mut PMetalSession,
    err_buf: *mut c_char,
    err_cap: usize,
) -> PMetalStatus {
    run_ffi(err_buf, err_cap, || {
        if out_session.is_null() {
            return Err((
                PMetalStatus::InvalidArg,
                "out_session must not be null".into(),
            ));
        }
        // SAFETY: Checked non-null above; zero out-parameter on failure.
        unsafe {
            *out_session = ptr::null_mut();
        }

        let engine_id = handle_id_from_ptr(engine)
            .ok_or_else(|| (PMetalStatus::NullHandle, "engine handle is null".into()))?;
        let mut guard = table()
            .lock()
            .map_err(|_| (PMetalStatus::Internal, "handle table lock poisoned".into()))?;
        let engine_state = guard.engines.get(&engine_id).cloned().ok_or_else(|| {
            (
                PMetalStatus::NullHandle,
                "engine handle is invalid or already freed".into(),
            )
        })?;

        let session_id = alloc_id();
        guard.sessions.insert(
            session_id,
            SessionState {
                engine_id,
                engine: engine_state,
            },
        );
        // SAFETY: `session_id` is a unique non-zero handle token stored in `HANDLES`.
        unsafe {
            *out_session = ptr::without_provenance_mut(session_id as usize);
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_session_free(session: *mut PMetalSession) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Some(id) = handle_id_from_ptr(session) {
            if let Ok(mut guard) = table().lock() {
                guard.sessions.remove(&id);
            }
        }
    }));
}

fn is_cancelled(cancel_flag: *const i32) -> Result<bool, (PMetalStatus, String)> {
    if cancel_flag.is_null() {
        return Ok(false);
    }
    if !(cancel_flag as usize).is_multiple_of(std::mem::align_of::<AtomicI32>()) {
        return Err((
            PMetalStatus::InvalidArg,
            "cancel_flag pointer must be 4-byte aligned".into(),
        ));
    }
    // SAFETY: Checked non-null and 4-byte aligned; caller guarantees
    // `cancel_flag` remains valid for the duration of generation. Using an
    // acquire load on `AtomicI32` avoids data-race UB across threads.
    let flag = unsafe { AtomicI32::from_ptr(cancel_flag.cast_mut()) };
    Ok(flag.load(Ordering::Acquire) != 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_session_generate(
    session: *mut PMetalSession,
    prompt_utf8: *const c_char,
    options: *const PMetalGenerateOptions,
    cancel_flag: *const i32,
    on_token: PMetalTokenCb,
    _user_data: *mut c_void,
    err_buf: *mut c_char,
    err_cap: usize,
) -> PMetalStatus {
    run_ffi(err_buf, err_cap, || {
        let session_id = handle_id_from_ptr(session)
            .ok_or_else(|| (PMetalStatus::NullHandle, "session handle is null".into()))?;
        let prompt = read_c_str(prompt_utf8, "prompt_utf8")?;
        if on_token.is_none() {
            return Err((
                PMetalStatus::InvalidArg,
                "on_token callback must not be null".into(),
            ));
        }

        if !options.is_null() {
            let min_size = std::mem::size_of::<PMetalGenerateOptions>() as u32;
            // SAFETY: Checked non-null; read `struct_size` alone first so a
            // caller passing a smaller struct never causes an out-of-bounds read.
            let sz = unsafe { ptr::read(options.cast::<u32>()) };
            if sz < min_size {
                return Err((
                    PMetalStatus::InvalidArg,
                    format!("options.struct_size too small: got {sz}, expected at least {min_size}"),
                ));
            }
            // SAFETY: `sz >= size_of::<PMetalGenerateOptions>()`, so reading
            // the known struct prefix is in bounds.
            let opts = unsafe { options.read() };
            if !opts.temperature.is_finite() || opts.temperature < 0.0 {
                return Err((
                    PMetalStatus::InvalidArg,
                    "options.temperature must be finite and >= 0".into(),
                ));
            }
            if !opts.top_p.is_finite() || !(0.0 < opts.top_p && opts.top_p <= 1.0) {
                return Err((
                    PMetalStatus::InvalidArg,
                    "options.top_p must be finite and in (0, 1]".into(),
                ));
            }
        }

        {
            let guard = table()
                .lock()
                .map_err(|_| (PMetalStatus::Internal, "handle table lock poisoned".into()))?;
            if !guard.sessions.contains_key(&session_id) {
                return Err((
                    PMetalStatus::NullHandle,
                    "session handle is invalid or already freed".into(),
                ));
            }
        }

        if is_cancelled(cancel_flag)? {
            return Err((
                PMetalStatus::Cancelled,
                "generation cancelled before start".into(),
            ));
        }

        let _ = prompt;
        Err((
            PMetalStatus::Unavailable,
            "standalone pmetal-ffi built without native MLX runtime backend linked".into(),
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    unsafe extern "C" fn noop_cb(_tok: *const c_char, _len: usize, _ud: *mut c_void) -> i32 {
        0
    }

    #[test]
    fn abi_version_and_status_strings() {
        assert_eq!(pmetal_abi_version(), PMETAL_ABI_VERSION);
        let ok = unsafe { CStr::from_ptr(pmetal_status_str(PMetalStatus::Ok as i32)) };
        assert_eq!(ok.to_str().unwrap(), "ok");
        let unknown_hi = unsafe { CStr::from_ptr(pmetal_status_str(99)) };
        assert_eq!(unknown_hi.to_str().unwrap(), "unknown status");
        let unknown_neg = unsafe { CStr::from_ptr(pmetal_status_str(-1)) };
        assert_eq!(unknown_neg.to_str().unwrap(), "unknown status");
    }

    #[test]
    fn handle_lifecycle_validation_and_cancel() {
        let mut err = [0 as c_char; 256];
        let mut eng: *mut PMetalEngine = ptr::null_mut();

        let missing = CString::new("/definitely/missing/pmetal-model-dir").unwrap();
        assert_eq!(
            pmetal_engine_create(missing.as_ptr(), &mut eng, err.as_mut_ptr(), err.len()),
            PMetalStatus::NotFound
        );
        assert!(eng.is_null());

        let cwd = CString::new(".").unwrap();
        assert_eq!(
            pmetal_engine_create(cwd.as_ptr(), &mut eng, err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );
        assert!(!eng.is_null());

        let mut sess: *mut PMetalSession = ptr::null_mut();
        assert_eq!(
            pmetal_session_create(eng, &mut sess, err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );
        assert!(!sess.is_null());

        let prompt = CString::new("hi").unwrap();
        let mut opts = PMetalGenerateOptions {
            struct_size: 0,
            max_tokens: 0,
            temperature: 0.0,
            top_p: 0.0,
            seed: 0,
            enable_thinking: 0,
            reserved: [0; 7],
        };
        pmetal_generate_options_init(&mut opts);

        // Smaller struct_size is rejected before reading past `struct_size`.
        let small_opts: u32 = 4;
        assert_eq!(
            pmetal_session_generate(
                sess,
                prompt.as_ptr(),
                (&small_opts as *const u32).cast::<PMetalGenerateOptions>(),
                ptr::null(),
                Some(noop_cb),
                ptr::null_mut(),
                err.as_mut_ptr(),
                err.len()
            ),
            PMetalStatus::InvalidArg
        );

        // Unaligned cancel_flag pointer is rejected with InvalidArg.
        let unaligned_buf = [0u8; 8];
        let unaligned_cancel = unsafe { unaligned_buf.as_ptr().add(1) }.cast::<i32>();
        assert_eq!(
            pmetal_session_generate(
                sess,
                prompt.as_ptr(),
                &opts,
                unaligned_cancel,
                Some(noop_cb),
                ptr::null_mut(),
                err.as_mut_ptr(),
                err.len()
            ),
            PMetalStatus::InvalidArg
        );

        // Larger struct_size is accepted for forward compatibility.
        let mut larger_opts = opts;
        larger_opts.struct_size += 16;
        assert_eq!(
            pmetal_session_generate(
                sess,
                prompt.as_ptr(),
                &larger_opts,
                ptr::null(),
                Some(noop_cb),
                ptr::null_mut(),
                err.as_mut_ptr(),
                err.len()
            ),
            PMetalStatus::Unavailable
        );

        let cancelled: i32 = 1;
        assert_eq!(
            pmetal_session_generate(
                sess,
                prompt.as_ptr(),
                &opts,
                &cancelled,
                Some(noop_cb),
                ptr::null_mut(),
                err.as_mut_ptr(),
                err.len()
            ),
            PMetalStatus::Cancelled
        );

        let running: i32 = 0;
        assert_eq!(
            pmetal_session_generate(
                sess,
                prompt.as_ptr(),
                &opts,
                &running,
                Some(noop_cb),
                ptr::null_mut(),
                err.as_mut_ptr(),
                err.len()
            ),
            PMetalStatus::Unavailable
        );

        // Freeing twice is safe and subsequent calls reject the stale handle.
        pmetal_session_free(sess);
        pmetal_session_free(sess);
        assert_eq!(
            pmetal_session_generate(
                sess,
                prompt.as_ptr(),
                &opts,
                &running,
                Some(noop_cb),
                ptr::null_mut(),
                err.as_mut_ptr(),
                err.len()
            ),
            PMetalStatus::NullHandle
        );

        pmetal_engine_free(eng);
        pmetal_engine_free(eng);
    }
}
