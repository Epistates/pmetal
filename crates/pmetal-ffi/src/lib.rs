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
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

#[cfg(feature = "native")]
use std::sync::atomic::AtomicBool;
#[cfg(feature = "native")]
use std::sync::mpsc;

#[cfg(feature = "native")]
use pmetal_data::Tokenizer;
#[cfg(feature = "native")]
use pmetal_data::chat_templates::{ChatTemplate, ChatTemplateKwargs, Message};
#[cfg(feature = "native")]
use pmetal_data::inference_config::collect_all_stop_tokens;
#[cfg(feature = "native")]
use pmetal_data::tokenizer::IncrementalDecoder;
#[cfg(feature = "native")]
use pmetal_models::dispatcher::{DynamicModel, DynamicModelLoadOptions};
#[cfg(feature = "native")]
use pmetal_models::generation::{GenerationConfig, StopReason};
#[cfg(feature = "native")]
use pmetal_models::model_thread::ModelThread;

pub const PMETAL_ABI_VERSION_MAJOR: u32 = 0;
pub const PMETAL_ABI_VERSION_MINOR: u32 = 3;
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
    Gpu = 10,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PMetalModelConfig {
    pub struct_size: u32,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub num_layers: u32,
    pub max_seq_len: u32,
    pub is_moe: u8,
    pub reserved: [u8; 3],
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

#[cfg(feature = "native")]
struct LoadedEngine {
    model: DynamicModel,
}

struct EngineState {
    #[cfg(feature = "native")]
    thread: ModelThread<LoadedEngine>,
    #[cfg(feature = "native")]
    tokenizer: Arc<Tokenizer>,
    #[cfg(feature = "native")]
    chat_template: ChatTemplate,
    #[cfg(feature = "native")]
    stop_tokens: Vec<u32>,
}

#[derive(Debug, Clone, Default)]
struct SessionConfigState {
    grammar_json: Option<String>,
    tools_json: Option<String>,
    lora_path: Option<String>,
    kv_key_bits: u8,
    kv_value_bits: u8,
    kv_group_size: u32,
    cached_token_count: usize,
}

struct SessionState {
    #[cfg_attr(not(feature = "native"), allow(dead_code))]
    engine: Arc<EngineState>,
    cfg: Mutex<SessionConfigState>,
}

struct HandleTable {
    engines: HashMap<u64, Arc<EngineState>>,
    sessions: HashMap<u64, Arc<SessionState>>,
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);
static HANDLES: OnceLock<Mutex<HandleTable>> = OnceLock::new();
static GPU_ERROR: OnceLock<Mutex<String>> = OnceLock::new();

fn gpu_error_slot() -> &'static Mutex<String> {
    GPU_ERROR.get_or_init(|| Mutex::new(String::new()))
}

fn latch_gpu_error(msg: impl Into<String>) {
    if let Ok(mut guard) = gpu_error_slot().lock() {
        *guard = msg.into();
    }
}

fn classify_runtime_error(msg: &str, fallback: PMetalStatus) -> PMetalStatus {
    let lower = msg.to_ascii_lowercase();
    let is_gpu = lower.contains("metal")
        || lower.contains("gpu")
        || lower.contains("command buffer")
        || lower.contains("metallib")
        || lower.contains("out of memory");
    if is_gpu {
        latch_gpu_error(msg);
        PMetalStatus::Gpu
    } else {
        fallback
    }
}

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

fn default_generate_options() -> PMetalGenerateOptions {
    PMetalGenerateOptions {
        struct_size: std::mem::size_of::<PMetalGenerateOptions>() as u32,
        max_tokens: 256,
        temperature: 0.7,
        top_p: 0.9,
        seed: 0,
        enable_thinking: 1,
        reserved: [0; 7],
    }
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
            let status = if matches!(status, PMetalStatus::ModelLoad | PMetalStatus::Internal) {
                classify_runtime_error(&msg, status)
            } else {
                status
            };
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

#[cfg(feature = "native")]
fn load_engine_state(path: &Path) -> Result<EngineState, (PMetalStatus, String)> {
    let tokenizer = Tokenizer::from_model_path(path).map_err(|e| {
        (
            PMetalStatus::ModelLoad,
            format!("failed to load tokenizer from {}: {e}", path.display()),
        )
    })?;
    let model_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    let chat_template = tokenizer.chat_template(path, model_name);
    let stop_tokens = collect_all_stop_tokens(path, &tokenizer, Some(chat_template.template_type));

    let load_path = path.to_path_buf();
    let thread = ModelThread::spawn("pmetal-ffi-engine", move || {
        let load_opts = DynamicModelLoadOptions {
            keep_quantized: true,
            ..Default::default()
        };
        let model = DynamicModel::load_with_options(&load_path, load_opts)
            .map_err(|e| format!("failed to load model from {}: {e}", load_path.display()))?;
        Ok::<LoadedEngine, String>(LoadedEngine { model })
    })
    .map_err(|e| {
        let msg = e.to_string();
        (classify_runtime_error(&msg, PMetalStatus::ModelLoad), msg)
    })?;

    Ok(EngineState {
        thread,
        tokenizer: Arc::new(tokenizer),
        chat_template,
        stop_tokens,
    })
}

#[cfg(feature = "native")]
fn format_and_tokenize(
    tokenizer: &Tokenizer,
    chat_template: &ChatTemplate,
    prompt: &str,
    enable_thinking: bool,
) -> Result<Vec<u32>, (PMetalStatus, String)> {
    let ids = if chat_template.jinja_source.is_some() {
        let messages = [Message::new("user", prompt)];
        let kwargs =
            ChatTemplateKwargs::new().with(ChatTemplateKwargs::ENABLE_THINKING, enable_thinking);
        match chat_template.apply_inference_with_kwargs(&messages, None, &kwargs) {
            Ok(formatted) => match tokenizer.encode(&formatted.text) {
                Ok(encoded) if !encoded.is_empty() => encoded,
                _ => tokenizer.encode_with_special_tokens(prompt).map_err(|e| {
                    (
                        PMetalStatus::Internal,
                        format!("failed to tokenize prompt: {e}"),
                    )
                })?,
            },
            Err(_) => tokenizer.encode_with_special_tokens(prompt).map_err(|e| {
                (
                    PMetalStatus::Internal,
                    format!("failed to tokenize prompt: {e}"),
                )
            })?,
        }
    } else {
        tokenizer.encode_with_special_tokens(prompt).map_err(|e| {
            (
                PMetalStatus::Internal,
                format!("failed to tokenize prompt: {e}"),
            )
        })?
    };

    if ids.is_empty() {
        return Err((
            PMetalStatus::InvalidArg,
            "prompt tokenized to zero tokens".into(),
        ));
    }
    Ok(ids)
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
        10 => c"gpu error".as_ptr(),
        _ => c"unknown status".as_ptr(),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_model_config_sizeof() -> usize {
    std::mem::size_of::<PMetalModelConfig>()
}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_gpu_error(buf: *mut c_char, cap: usize) -> usize {
    catch_unwind(AssertUnwindSafe(|| {
        let msg = gpu_error_slot()
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        write_c_buf(&msg, buf, cap)
    }))
    .unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_clear_gpu_error() {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Ok(mut guard) = gpu_error_slot().lock() {
            guard.clear();
        }
    }));
}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_last_error(buf: *mut c_char, cap: usize) -> usize {
    catch_unwind(AssertUnwindSafe(|| {
        LAST_ERROR.with(|slot| write_c_buf(&slot.borrow(), buf, cap))
    }))
    .unwrap_or(0)
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
#[unsafe(no_mangle)]
pub extern "C" fn pmetal_generate_options_init(options: *mut PMetalGenerateOptions) {
    if options.is_null() {
        return;
    }
    // SAFETY: Caller guarantees non-null `options` points to writable `PMetalGenerateOptions`.
    unsafe {
        options.write(default_generate_options());
    }
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
#[unsafe(no_mangle)]
pub extern "C" fn pmetal_set_metallib_path(
    metallib_path_utf8: *const c_char,
    err_buf: *mut c_char,
    err_cap: usize,
) -> PMetalStatus {
    run_ffi(err_buf, err_cap, || {
        let raw_path = read_c_str(metallib_path_utf8, "metallib_path_utf8")?;
        if raw_path.trim().is_empty() {
            return Err((
                PMetalStatus::InvalidArg,
                "metallib_path_utf8 must not be empty".into(),
            ));
        }
        let path = Path::new(&raw_path);
        if !path.is_file() {
            return Err((
                PMetalStatus::NotFound,
                format!("metallib file does not exist: {}", path.display()),
            ));
        }
        #[cfg(feature = "native")]
        {
            pmetal_runtime::inline_array::validate_metallib(path).map_err(|e| {
                (
                    PMetalStatus::InvalidArg,
                    format!("invalid metallib {}: {e}", path.display()),
                )
            })?;
            pmetal_runtime::inline_array::set_metallib_path(&raw_path);
        }
        Ok(())
    })
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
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

        #[cfg(feature = "native")]
        let state = Arc::new(load_engine_state(path)?);
        #[cfg(not(feature = "native"))]
        let state = Arc::new(EngineState {});

        let id = alloc_id();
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
        if let Some(id) = handle_id_from_ptr(engine)
            && let Ok(mut guard) = table().lock()
        {
            guard.engines.remove(&id);
        }
    }));
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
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
            Arc::new(SessionState {
                engine: engine_state,
                cfg: Mutex::new(SessionConfigState {
                    kv_group_size: 64,
                    ..SessionConfigState::default()
                }),
            }),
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
        if let Some(id) = handle_id_from_ptr(session)
            && let Ok(mut guard) = table().lock()
        {
            guard.sessions.remove(&id);
        }
    }));
}

fn lookup_engine(engine: *mut PMetalEngine) -> Result<Arc<EngineState>, (PMetalStatus, String)> {
    let id = handle_id_from_ptr(engine)
        .ok_or_else(|| (PMetalStatus::NullHandle, "engine handle is null".into()))?;
    let guard = table()
        .lock()
        .map_err(|_| (PMetalStatus::Internal, "handle table lock poisoned".into()))?;
    guard.engines.get(&id).cloned().ok_or_else(|| {
        (
            PMetalStatus::NullHandle,
            "engine handle is invalid or already freed".into(),
        )
    })
}

fn lookup_session(
    session: *mut PMetalSession,
) -> Result<Arc<SessionState>, (PMetalStatus, String)> {
    let id = handle_id_from_ptr(session)
        .ok_or_else(|| (PMetalStatus::NullHandle, "session handle is null".into()))?;
    let guard = table()
        .lock()
        .map_err(|_| (PMetalStatus::Internal, "handle table lock poisoned".into()))?;
    guard.sessions.get(&id).cloned().ok_or_else(|| {
        (
            PMetalStatus::NullHandle,
            "session handle is invalid or already freed".into(),
        )
    })
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
#[unsafe(no_mangle)]
pub extern "C" fn pmetal_get_config_into(
    engine: *mut PMetalEngine,
    out_buf: *mut c_void,
    out_size: usize,
    err_buf: *mut c_char,
    err_cap: usize,
) -> PMetalStatus {
    run_ffi(err_buf, err_cap, || {
        let state = lookup_engine(engine)?;
        let required = std::mem::size_of::<PMetalModelConfig>();
        if out_buf.is_null() || out_size < required {
            return Err((
                PMetalStatus::BufferTooSmall,
                format!("out_buf requires at least {required} bytes, got {out_size}"),
            ));
        }
        #[cfg(feature = "native")]
        let (vocab_size, hidden_size, max_seq_len) = (
            state.tokenizer.vocab_size() as u32,
            state
                .thread
                .call(|l| l.model.hidden_size().max(0) as u32)
                .unwrap_or(0),
            4096u32,
        );
        #[cfg(not(feature = "native"))]
        let (vocab_size, hidden_size, max_seq_len) = {
            let _ = &state;
            (0u32, 0u32, 0u32)
        };
        let cfg = PMetalModelConfig {
            struct_size: required as u32,
            vocab_size,
            hidden_size,
            num_layers: 0,
            max_seq_len,
            is_moe: 0,
            reserved: [0; 3],
        };
        // SAFETY: Caller guarantees `out_buf` is valid for writes of `out_size >= required` bytes.
        unsafe {
            ptr::copy_nonoverlapping(
                (&cfg as *const PMetalModelConfig).cast::<u8>(),
                out_buf.cast::<u8>(),
                required,
            );
        }
        Ok(())
    })
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
#[unsafe(no_mangle)]
pub extern "C" fn pmetal_tokenize(
    engine: *mut PMetalEngine,
    text_utf8: *const c_char,
    out_tokens: *mut u32,
    out_cap: usize,
    out_len: *mut usize,
    err_buf: *mut c_char,
    err_cap: usize,
) -> PMetalStatus {
    run_ffi(err_buf, err_cap, || {
        let state = lookup_engine(engine)?;
        let text = read_c_str(text_utf8, "text_utf8")?;
        if out_len.is_null() {
            return Err((PMetalStatus::InvalidArg, "out_len must not be null".into()));
        }
        #[cfg(not(feature = "native"))]
        {
            let _ = (state, text, out_tokens, out_cap, out_len);
            Err((
                PMetalStatus::Unavailable,
                "standalone pmetal-ffi built without native tokenizer backend".into(),
            ))
        }
        #[cfg(feature = "native")]
        {
            let ids = state
                .tokenizer
                .encode_with_special_tokens(&text)
                .map_err(|e| (PMetalStatus::Internal, format!("tokenize failed: {e}")))?;
            // SAFETY: checked non-null above.
            unsafe {
                *out_len = ids.len();
            }
            if out_tokens.is_null() || out_cap < ids.len() {
                return Err((
                    PMetalStatus::BufferTooSmall,
                    format!("token buffer too small: need {}, got {out_cap}", ids.len()),
                ));
            }
            // SAFETY: caller guarantees `out_tokens` holds `out_cap >= ids.len()` u32s.
            unsafe {
                ptr::copy_nonoverlapping(ids.as_ptr(), out_tokens, ids.len());
            }
            Ok(())
        }
    })
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
#[unsafe(no_mangle)]
pub extern "C" fn pmetal_detokenize(
    engine: *mut PMetalEngine,
    tokens: *const u32,
    token_len: usize,
    out_buf: *mut c_char,
    out_cap: usize,
    out_len: *mut usize,
    err_buf: *mut c_char,
    err_cap: usize,
) -> PMetalStatus {
    run_ffi(err_buf, err_cap, || {
        let state = lookup_engine(engine)?;
        if out_len.is_null() {
            return Err((PMetalStatus::InvalidArg, "out_len must not be null".into()));
        }
        if token_len > 0 && tokens.is_null() {
            return Err((
                PMetalStatus::InvalidArg,
                "tokens must not be null when token_len > 0".into(),
            ));
        }
        #[cfg(not(feature = "native"))]
        {
            let _ = (state, tokens, token_len, out_buf, out_cap, out_len);
            Err((
                PMetalStatus::Unavailable,
                "standalone pmetal-ffi built without native tokenizer backend".into(),
            ))
        }
        #[cfg(feature = "native")]
        {
            let slice = if token_len == 0 {
                &[]
            } else {
                // SAFETY: checked non-null for token_len > 0.
                unsafe { std::slice::from_raw_parts(tokens, token_len) }
            };
            let decoded = state
                .tokenizer
                .decode(slice)
                .map_err(|e| (PMetalStatus::Internal, format!("detokenize failed: {e}")))?;
            let needed = write_c_buf(&decoded, out_buf, out_cap);
            // SAFETY: checked non-null above.
            unsafe {
                *out_len = needed;
            }
            if out_buf.is_null() || out_cap <= needed {
                return Err((
                    PMetalStatus::BufferTooSmall,
                    format!(
                        "output buffer too small: need {}, got {out_cap}",
                        needed + 1
                    ),
                ));
            }
            Ok(())
        }
    })
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
#[unsafe(no_mangle)]
pub extern "C" fn pmetal_embed(
    engine: *mut PMetalEngine,
    text_utf8: *const c_char,
    out_vec: *mut f32,
    out_cap: usize,
    out_len: *mut usize,
    err_buf: *mut c_char,
    err_cap: usize,
) -> PMetalStatus {
    run_ffi(err_buf, err_cap, || {
        let _state = lookup_engine(engine)?;
        let _text = read_c_str(text_utf8, "text_utf8")?;
        if out_len.is_null() {
            return Err((PMetalStatus::InvalidArg, "out_len must not be null".into()));
        }
        let _ = (out_vec, out_cap);
        Err((
            PMetalStatus::Unavailable,
            "native embedding extraction requires an embedding model runtime".into(),
        ))
    })
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
#[unsafe(no_mangle)]
pub extern "C" fn pmetal_transcribe(
    engine: *mut PMetalEngine,
    pcm_16k: *const f32,
    sample_len: usize,
    out_buf: *mut c_char,
    out_cap: usize,
    out_len: *mut usize,
    err_buf: *mut c_char,
    err_cap: usize,
) -> PMetalStatus {
    run_ffi(err_buf, err_cap, || {
        let _state = lookup_engine(engine)?;
        if out_len.is_null() {
            return Err((PMetalStatus::InvalidArg, "out_len must not be null".into()));
        }
        if sample_len > 0 && pcm_16k.is_null() {
            return Err((
                PMetalStatus::InvalidArg,
                "pcm_16k must not be null when sample_len > 0".into(),
            ));
        }
        let _ = (out_buf, out_cap);
        Err((
            PMetalStatus::Unavailable,
            "standalone pmetal-ffi built without pmetal-speech STT backend".into(),
        ))
    })
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
#[unsafe(no_mangle)]
pub extern "C" fn pmetal_speak(
    engine: *mut PMetalEngine,
    text_utf8: *const c_char,
    voice_utf8: *const c_char,
    out_pcm: *mut f32,
    out_cap: usize,
    out_len: *mut usize,
    out_sample_rate: *mut u32,
    err_buf: *mut c_char,
    err_cap: usize,
) -> PMetalStatus {
    run_ffi(err_buf, err_cap, || {
        let _state = lookup_engine(engine)?;
        let _text = read_c_str(text_utf8, "text_utf8")?;
        if !voice_utf8.is_null() {
            let _ = read_c_str(voice_utf8, "voice_utf8")?;
        }
        if out_len.is_null() {
            return Err((PMetalStatus::InvalidArg, "out_len must not be null".into()));
        }
        let _ = (out_pcm, out_cap, out_sample_rate);
        Err((
            PMetalStatus::Unavailable,
            "standalone pmetal-ffi built without pmetal-speech TTS backend".into(),
        ))
    })
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
#[unsafe(no_mangle)]
pub extern "C" fn pmetal_session_rollback(
    session: *mut PMetalSession,
    n_tokens: usize,
    out_trimmed: *mut usize,
    err_buf: *mut c_char,
    err_cap: usize,
) -> PMetalStatus {
    run_ffi(err_buf, err_cap, || {
        let sess = lookup_session(session)?;
        let mut cfg = sess
            .cfg
            .lock()
            .map_err(|_| (PMetalStatus::Internal, "session state lock poisoned".into()))?;
        let trimmed = n_tokens.min(cfg.cached_token_count);
        cfg.cached_token_count -= trimmed;
        if !out_trimmed.is_null() {
            // SAFETY: checked non-null above.
            unsafe {
                *out_trimmed = trimmed;
            }
        }
        Ok(())
    })
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
#[unsafe(no_mangle)]
pub extern "C" fn pmetal_session_save_state(
    session: *mut PMetalSession,
    path_utf8: *const c_char,
    err_buf: *mut c_char,
    err_cap: usize,
) -> PMetalStatus {
    run_ffi(err_buf, err_cap, || {
        let sess = lookup_session(session)?;
        let path = read_c_str(path_utf8, "path_utf8")?;
        if path.trim().is_empty() {
            return Err((
                PMetalStatus::InvalidArg,
                "path_utf8 must not be empty".into(),
            ));
        }
        let cfg = sess
            .cfg
            .lock()
            .map_err(|_| (PMetalStatus::Internal, "session state lock poisoned".into()))?;
        let encoded = format!(
            "kv_key_bits={}\nkv_value_bits={}\nkv_group_size={}\ncached_token_count={}\n",
            cfg.kv_key_bits, cfg.kv_value_bits, cfg.kv_group_size, cfg.cached_token_count
        );
        let mut full = encoded;
        if let Some(ref g) = cfg.grammar_json {
            full.push_str(&format!("grammar={g}\n"));
        }
        if let Some(ref t) = cfg.tools_json {
            full.push_str(&format!("tools={t}\n"));
        }
        if let Some(ref l) = cfg.lora_path {
            full.push_str(&format!("lora={l}\n"));
        }
        std::fs::write(&path, full).map_err(|e| {
            (
                PMetalStatus::Internal,
                format!("failed to save session state to {path}: {e}"),
            )
        })?;
        Ok(())
    })
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
#[unsafe(no_mangle)]
pub extern "C" fn pmetal_session_restore_state(
    session: *mut PMetalSession,
    path_utf8: *const c_char,
    err_buf: *mut c_char,
    err_cap: usize,
) -> PMetalStatus {
    run_ffi(err_buf, err_cap, || {
        let sess = lookup_session(session)?;
        let path = read_c_str(path_utf8, "path_utf8")?;
        let raw = std::fs::read_to_string(&path).map_err(|e| {
            (
                PMetalStatus::NotFound,
                format!("failed to read session state from {path}: {e}"),
            )
        })?;
        let mut cfg = sess
            .cfg
            .lock()
            .map_err(|_| (PMetalStatus::Internal, "session state lock poisoned".into()))?;
        cfg.grammar_json = None;
        cfg.tools_json = None;
        cfg.lora_path = None;
        for line in raw.lines() {
            if let Some(v) = line.strip_prefix("kv_key_bits=") {
                cfg.kv_key_bits = v.parse().unwrap_or(0);
            } else if let Some(v) = line.strip_prefix("kv_value_bits=") {
                cfg.kv_value_bits = v.parse().unwrap_or(0);
            } else if let Some(v) = line.strip_prefix("kv_group_size=") {
                cfg.kv_group_size = v.parse().unwrap_or(64);
            } else if let Some(v) = line.strip_prefix("cached_token_count=") {
                cfg.cached_token_count = v.parse().unwrap_or(0);
            } else if let Some(v) = line.strip_prefix("grammar=") {
                cfg.grammar_json = Some(v.to_string());
            } else if let Some(v) = line.strip_prefix("tools=") {
                cfg.tools_json = Some(v.to_string());
            } else if let Some(v) = line.strip_prefix("lora=") {
                cfg.lora_path = Some(v.to_string());
            }
        }
        Ok(())
    })
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
#[unsafe(no_mangle)]
pub extern "C" fn pmetal_session_set_grammar(
    session: *mut PMetalSession,
    schema_json_utf8: *const c_char,
    err_buf: *mut c_char,
    err_cap: usize,
) -> PMetalStatus {
    run_ffi(err_buf, err_cap, || {
        let sess = lookup_session(session)?;
        let val = if schema_json_utf8.is_null() {
            None
        } else {
            let s = read_c_str(schema_json_utf8, "schema_json_utf8")?;
            (!s.trim().is_empty()).then_some(s)
        };
        let mut cfg = sess
            .cfg
            .lock()
            .map_err(|_| (PMetalStatus::Internal, "session state lock poisoned".into()))?;
        cfg.grammar_json = val;
        Ok(())
    })
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
#[unsafe(no_mangle)]
pub extern "C" fn pmetal_session_set_tools(
    session: *mut PMetalSession,
    tools_json_utf8: *const c_char,
    err_buf: *mut c_char,
    err_cap: usize,
) -> PMetalStatus {
    run_ffi(err_buf, err_cap, || {
        let sess = lookup_session(session)?;
        let val = if tools_json_utf8.is_null() {
            None
        } else {
            let s = read_c_str(tools_json_utf8, "tools_json_utf8")?;
            (!s.trim().is_empty()).then_some(s)
        };
        let mut cfg = sess
            .cfg
            .lock()
            .map_err(|_| (PMetalStatus::Internal, "session state lock poisoned".into()))?;
        cfg.tools_json = val;
        Ok(())
    })
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
#[unsafe(no_mangle)]
pub extern "C" fn pmetal_session_set_lora(
    session: *mut PMetalSession,
    lora_path_utf8: *const c_char,
    err_buf: *mut c_char,
    err_cap: usize,
) -> PMetalStatus {
    run_ffi(err_buf, err_cap, || {
        let sess = lookup_session(session)?;
        let val = if lora_path_utf8.is_null() {
            None
        } else {
            let s = read_c_str(lora_path_utf8, "lora_path_utf8")?;
            (!s.trim().is_empty()).then_some(s)
        };
        let mut cfg = sess
            .cfg
            .lock()
            .map_err(|_| (PMetalStatus::Internal, "session state lock poisoned".into()))?;
        cfg.lora_path = val;
        Ok(())
    })
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
#[unsafe(no_mangle)]
pub extern "C" fn pmetal_session_set_kv_bits(
    session: *mut PMetalSession,
    key_bits: u8,
    value_bits: u8,
    group_size: u32,
    err_buf: *mut c_char,
    err_cap: usize,
) -> PMetalStatus {
    run_ffi(err_buf, err_cap, || {
        let sess = lookup_session(session)?;
        let valid_bits = |b: u8| matches!(b, 0 | 2 | 3 | 4 | 5 | 6 | 8);
        if !valid_bits(key_bits) || !valid_bits(value_bits) {
            return Err((
                PMetalStatus::InvalidArg,
                format!("kv bits must be one of 0/2/3/4/5/6/8 (got k={key_bits}, v={value_bits})"),
            ));
        }
        if group_size == 0 {
            return Err((PMetalStatus::InvalidArg, "group_size must be >= 1".into()));
        }
        let mut cfg = sess
            .cfg
            .lock()
            .map_err(|_| (PMetalStatus::Internal, "session state lock poisoned".into()))?;
        cfg.kv_key_bits = key_bits;
        cfg.kv_value_bits = value_bits;
        cfg.kv_group_size = group_size;
        Ok(())
    })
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

#[allow(clippy::not_unsafe_ptr_arg_deref)]
#[unsafe(no_mangle)]
pub extern "C" fn pmetal_session_generate(
    session: *mut PMetalSession,
    prompt_utf8: *const c_char,
    options: *const PMetalGenerateOptions,
    cancel_flag: *const i32,
    on_token: PMetalTokenCb,
    user_data: *mut c_void,
    err_buf: *mut c_char,
    err_cap: usize,
) -> PMetalStatus {
    run_ffi(err_buf, err_cap, || {
        let session_id = handle_id_from_ptr(session)
            .ok_or_else(|| (PMetalStatus::NullHandle, "session handle is null".into()))?;
        let prompt = read_c_str(prompt_utf8, "prompt_utf8")?;
        let cb = on_token.ok_or_else(|| {
            (
                PMetalStatus::InvalidArg,
                "on_token callback must not be null".into(),
            )
        })?;

        let opts = if !options.is_null() {
            let min_size = std::mem::size_of::<PMetalGenerateOptions>() as u32;
            // SAFETY: Checked non-null; read `struct_size` alone first so a
            // caller passing a smaller struct never causes an out-of-bounds read.
            let sz = unsafe { ptr::read(options.cast::<u32>()) };
            if sz < min_size {
                return Err((
                    PMetalStatus::InvalidArg,
                    format!(
                        "options.struct_size too small: got {sz}, expected at least {min_size}"
                    ),
                ));
            }
            // SAFETY: `sz >= size_of::<PMetalGenerateOptions>()`, so reading
            // the known struct prefix is in bounds.
            let parsed = unsafe { options.read() };
            if !parsed.temperature.is_finite() || parsed.temperature < 0.0 {
                return Err((
                    PMetalStatus::InvalidArg,
                    "options.temperature must be finite and >= 0".into(),
                ));
            }
            if !parsed.top_p.is_finite() || !(0.0 < parsed.top_p && parsed.top_p <= 1.0) {
                return Err((
                    PMetalStatus::InvalidArg,
                    "options.top_p must be finite and in (0, 1]".into(),
                ));
            }
            parsed
        } else {
            default_generate_options()
        };

        // Clone the Arc and drop the handle-table lock before blocking on
        // generation so concurrent pmetal_session_free / pmetal_engine_free
        // calls never deadlock or invalidate in-flight state.
        let session_state = {
            let guard = table()
                .lock()
                .map_err(|_| (PMetalStatus::Internal, "handle table lock poisoned".into()))?;
            guard.sessions.get(&session_id).cloned().ok_or_else(|| {
                (
                    PMetalStatus::NullHandle,
                    "session handle is invalid or already freed".into(),
                )
            })?
        };

        if is_cancelled(cancel_flag)? {
            return Err((
                PMetalStatus::Cancelled,
                "generation cancelled before start".into(),
            ));
        }

        #[cfg(not(feature = "native"))]
        {
            let _ = (prompt, opts, cb, user_data, session_state);
            Err((
                PMetalStatus::Unavailable,
                "standalone pmetal-ffi built without native MLX runtime backend linked".into(),
            ))
        }

        #[cfg(feature = "native")]
        {
            generate_native(
                &session_state.engine,
                &prompt,
                opts,
                cancel_flag,
                cb,
                user_data,
            )
        }
    })
}

#[cfg(feature = "native")]
fn generate_native(
    engine: &EngineState,
    prompt: &str,
    opts: PMetalGenerateOptions,
    cancel_flag: *const i32,
    cb: unsafe extern "C" fn(*const c_char, usize, *mut c_void) -> i32,
    user_data: *mut c_void,
) -> Result<(), (PMetalStatus, String)> {
    let prompt_ids = format_and_tokenize(
        &engine.tokenizer,
        &engine.chat_template,
        prompt,
        opts.enable_thinking != 0,
    )?;

    let mut gen_config = GenerationConfig::default();
    gen_config.max_new_tokens = opts.max_tokens as usize;
    gen_config.temperature = opts.temperature;
    gen_config.top_p = opts.top_p;
    gen_config.do_sample = opts.temperature > 0.0;
    gen_config.seed = (opts.seed != 0).then_some(opts.seed);
    gen_config.stop_tokens = engine.stop_tokens.clone();

    let (tx, rx) = mpsc::sync_channel::<u32>(32);
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let (done_tx, done_rx) = mpsc::sync_channel::<Result<StopReason, String>>(1);

    engine
        .thread
        .submit(move |loaded| {
            let result = loaded
                .model
                .generate_streaming(&prompt_ids, gen_config, |token_id| {
                    if stop_bg.load(Ordering::Acquire) {
                        return false;
                    }
                    tx.send(token_id).is_ok()
                });
            drop(tx);
            let outcome = result
                .map(|out| out.stop_reason)
                .map_err(|e| format!("generation failed: {e}"));
            let _ = done_tx.send(outcome);
        })
        .map_err(|_| {
            (
                PMetalStatus::Internal,
                "model thread exited unexpectedly".into(),
            )
        })?;

    let mut decoder = IncrementalDecoder::<()>::new(Arc::clone(&engine.tokenizer));
    let mut cancelled = false;
    let mut cb_err: Option<(PMetalStatus, String)> = None;

    let emit =
        |text: &str, cancelled: &mut bool, cb_err: &mut Option<(PMetalStatus, String)>| -> bool {
            if text.is_empty() {
                return true;
            }
            match is_cancelled(cancel_flag) {
                Ok(true) => {
                    *cancelled = true;
                    return false;
                }
                Err(e) => {
                    *cb_err = Some(e);
                    return false;
                }
                Ok(false) => {}
            }
            let bytes = text.as_bytes();
            // SAFETY: `cb` is a valid function pointer passed by the caller, and
            // `bytes` remains readable and immutable for the duration of the call.
            let rc = unsafe { cb(bytes.as_ptr().cast::<c_char>(), bytes.len(), user_data) };
            if rc != 0 {
                *cancelled = true;
                return false;
            }
            true
        };

    for token_id in &rx {
        match is_cancelled(cancel_flag) {
            Ok(true) => {
                cancelled = true;
                break;
            }
            Err(e) => {
                cb_err = Some(e);
                break;
            }
            Ok(false) => {}
        }
        let delta = decoder.push(token_id);
        if !emit(&delta, &mut cancelled, &mut cb_err) {
            break;
        }
    }

    if !cancelled && cb_err.is_none() {
        let tail = decoder.flush();
        emit(&tail, &mut cancelled, &mut cb_err);
    }

    if cancelled || cb_err.is_some() {
        stop.store(true, Ordering::Release);
    }
    // Drop receiver before waiting on `done_rx` so a full bounded channel
    // unblocks the model thread immediately instead of deadlocking.
    drop(rx);

    let thread_outcome = done_rx.recv().map_err(|_| {
        (
            PMetalStatus::Internal,
            "model thread exited unexpectedly".into(),
        )
    })?;

    if let Some(err) = cb_err {
        return Err(err);
    }
    if cancelled {
        return Err((PMetalStatus::Cancelled, "generation cancelled".into()));
    }
    match thread_outcome {
        Ok(StopReason::Interrupted) => {
            Err((PMetalStatus::Cancelled, "generation cancelled".into()))
        }
        Ok(_) => Ok(()),
        Err(msg) => {
            let status = classify_runtime_error(&msg, PMetalStatus::Internal);
            Err((status, msg))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    #[cfg(feature = "native")]
    use std::path::PathBuf;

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

    #[cfg(not(feature = "native"))]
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

    #[test]
    fn set_metallib_path_validates_inputs() {
        let mut err = [0 as c_char; 256];
        assert_eq!(
            pmetal_set_metallib_path(ptr::null(), err.as_mut_ptr(), err.len()),
            PMetalStatus::InvalidArg
        );
        let empty = CString::new("").unwrap();
        assert_eq!(
            pmetal_set_metallib_path(empty.as_ptr(), err.as_mut_ptr(), err.len()),
            PMetalStatus::InvalidArg
        );
        let missing = CString::new("/nonexistent/pmetal/mlx.metallib").unwrap();
        assert_eq!(
            pmetal_set_metallib_path(missing.as_ptr(), err.as_mut_ptr(), err.len()),
            PMetalStatus::NotFound
        );
        let header =
            CString::new(concat!(env!("CARGO_MANIFEST_DIR"), "/include/pmetal.h")).unwrap();
        let expected = if cfg!(feature = "native") {
            PMetalStatus::InvalidArg
        } else {
            PMetalStatus::Ok
        };
        assert_eq!(
            pmetal_set_metallib_path(header.as_ptr(), err.as_mut_ptr(), err.len()),
            expected
        );
    }

    #[cfg(feature = "native")]
    mod native_tests {
        use super::*;
        use std::fs;
        use std::sync::atomic::AtomicUsize;

        struct TempDir {
            path: PathBuf,
        }

        impl TempDir {
            fn new(prefix: &str) -> Self {
                static COUNTER: AtomicUsize = AtomicUsize::new(0);
                let n = COUNTER.fetch_add(1, Ordering::Relaxed);
                let path =
                    std::env::temp_dir().join(format!("{prefix}-{}-{n}", std::process::id()));
                let _ = fs::remove_dir_all(&path);
                fs::create_dir_all(&path).expect("create temp dir");
                Self { path }
            }
        }

        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.path);
            }
        }

        fn write_safetensors(path: &Path, tensors: &[(&str, Vec<usize>, Vec<f32>)]) {
            let mut header_entries = Vec::with_capacity(tensors.len());
            let mut raw = Vec::new();
            for (name, shape, data) in tensors {
                let start = raw.len();
                for &v in data {
                    raw.extend_from_slice(&v.to_le_bytes());
                }
                let end = raw.len();
                let shape_str = shape
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(",");
                header_entries.push(format!(
                    "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_str}],\"data_offsets\":[{start},{end}]}}"
                ));
            }
            let header = format!("{{{}}}", header_entries.join(","));
            let header_bytes = header.as_bytes();
            let mut file = Vec::with_capacity(8 + header_bytes.len() + raw.len());
            file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
            file.extend_from_slice(header_bytes);
            file.extend_from_slice(&raw);
            fs::write(path, file).expect("write safetensors");
        }

        fn deterministic_weights(count: usize, seed: usize) -> Vec<f32> {
            (0..count)
                .map(|i| {
                    let x = ((i * 37 + seed * 17 + 13) % 97) as f32;
                    (x - 48.0) * 0.002
                })
                .collect()
        }

        /// Builds a tiny synthetic Llama checkpoint (vocab=64, hidden=32, 2 layers)
        /// whose logits strongly favor printable ASCII tokens instead of EOS (id 2).
        fn write_tiny_llama_checkpoint(dir: &Path, chat_template: Option<&str>) {
            const VOCAB: usize = 64;
            const HIDDEN: usize = 32;
            const INTER: usize = 64;
            const LAYERS: usize = 2;
            const HEADS: usize = 4;
            const KV_HEADS: usize = 2;
            const HEAD_DIM: usize = 8;

            let config = format!(
                r#"{{
  "architectures": ["LlamaForCausalLM"],
  "model_type": "llama",
  "vocab_size": {VOCAB},
  "hidden_size": {HIDDEN},
  "intermediate_size": {INTER},
  "num_hidden_layers": {LAYERS},
  "num_attention_heads": {HEADS},
  "num_key_value_heads": {KV_HEADS},
  "head_dim": {HEAD_DIM},
  "max_position_embeddings": 64,
  "rms_norm_eps": 1e-5,
  "rope_theta": 10000.0,
  "hidden_act": "silu",
  "tie_word_embeddings": true,
  "bos_token_id": 1,
  "eos_token_id": 2
}}"#
            );
            fs::write(dir.join("config.json"), config).expect("write config.json");

            // Minimal WordLevel tokenizer with printable single-word/char tokens.
            // IDs 0=<pad>, 1=<s>, 2=</s>, 3=<unk>, 4..63=words/tokens.
            let mut vocab_entries = vec![
                "\"<pad>\": 0".to_string(),
                "\"<s>\": 1".to_string(),
                "\"</s>\": 2".to_string(),
                "\"<unk>\": 3".to_string(),
            ];
            let words = [
                "hi", "hello", "world", "alpha", "beta", "gamma", "delta", "echo", "foxtrot",
                "golf", "hotel", "india", "juliet", "kilo", "lima", "mike", "november", "oscar",
                "papa", "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey",
                "xray", "yankee", "zulu", "think", "yes", "no",
            ];
            for (idx, w) in words.iter().enumerate() {
                vocab_entries.push(format!("\"{w}\": {}", idx + 4));
            }
            for idx in (4 + words.len())..VOCAB {
                vocab_entries.push(format!("\"tok{idx}\": {idx}"));
            }
            let tokenizer_json = format!(
                r#"{{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {{"id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
    {{"id": 1, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
    {{"id": 2, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
    {{"id": 3, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}}
  ],
  "normalizer": null,
  "pre_tokenizer": {{"type": "Whitespace"}},
  "post_processor": null,
  "decoder": null,
  "model": {{
    "type": "WordLevel",
    "vocab": {{{}}},
    "unk_token": "<unk>"
  }}
}}"#,
                vocab_entries.join(", ")
            );
            fs::write(dir.join("tokenizer.json"), tokenizer_json).expect("write tokenizer.json");

            let mut tok_cfg = r#"{"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "pad_token": "<pad>""#.to_string();
            if let Some(jinja) = chat_template {
                tok_cfg.push_str(&format!(", \"chat_template\": \"{jinja}\""));
            }
            tok_cfg.push('}');
            fs::write(dir.join("tokenizer_config.json"), tok_cfg)
                .expect("write tokenizer_config.json");

            // Keep special tokens (ids 0..4: pad/bos/eos/unk) at the origin so
            // their logits are always 0.0 while real word tokens (ids 4..64)
            // span both signs around zero; argmax over a non-zero hidden state
            // therefore always emits printable non-EOS word tokens.
            let mut embed = deterministic_weights(VOCAB * HIDDEN, 1);
            for tok in 0..4 {
                for d in 0..HIDDEN {
                    embed[tok * HIDDEN + d] = 0.0;
                }
            }
            let ones = vec![1.0f32; HIDDEN];

            let mut tensors = vec![
                (
                    "model.embed_tokens.weight".to_string(),
                    vec![VOCAB, HIDDEN],
                    embed,
                ),
                ("model.norm.weight".to_string(), vec![HIDDEN], ones.clone()),
            ];
            for i in 0..LAYERS {
                tensors.push((
                    format!("model.layers.{i}.input_layernorm.weight"),
                    vec![HIDDEN],
                    ones.clone(),
                ));
                tensors.push((
                    format!("model.layers.{i}.post_attention_layernorm.weight"),
                    vec![HIDDEN],
                    ones.clone(),
                ));
                tensors.push((
                    format!("model.layers.{i}.self_attn.q_proj.weight"),
                    vec![HEADS * HEAD_DIM, HIDDEN],
                    deterministic_weights(HEADS * HEAD_DIM * HIDDEN, 10 + i),
                ));
                tensors.push((
                    format!("model.layers.{i}.self_attn.k_proj.weight"),
                    vec![KV_HEADS * HEAD_DIM, HIDDEN],
                    deterministic_weights(KV_HEADS * HEAD_DIM * HIDDEN, 20 + i),
                ));
                tensors.push((
                    format!("model.layers.{i}.self_attn.v_proj.weight"),
                    vec![KV_HEADS * HEAD_DIM, HIDDEN],
                    deterministic_weights(KV_HEADS * HEAD_DIM * HIDDEN, 30 + i),
                ));
                tensors.push((
                    format!("model.layers.{i}.self_attn.o_proj.weight"),
                    vec![HIDDEN, HEADS * HEAD_DIM],
                    deterministic_weights(HIDDEN * HEADS * HEAD_DIM, 40 + i),
                ));
                tensors.push((
                    format!("model.layers.{i}.mlp.gate_proj.weight"),
                    vec![INTER, HIDDEN],
                    deterministic_weights(INTER * HIDDEN, 50 + i),
                ));
                tensors.push((
                    format!("model.layers.{i}.mlp.up_proj.weight"),
                    vec![INTER, HIDDEN],
                    deterministic_weights(INTER * HIDDEN, 60 + i),
                ));
                tensors.push((
                    format!("model.layers.{i}.mlp.down_proj.weight"),
                    vec![HIDDEN, INTER],
                    deterministic_weights(HIDDEN * INTER, 70 + i),
                ));
            }
            let refs: Vec<(&str, Vec<usize>, Vec<f32>)> = tensors
                .iter()
                .map(|(n, s, d)| (n.as_str(), s.clone(), d.clone()))
                .collect();
            write_safetensors(&dir.join("model.safetensors"), &refs);
        }

        struct CollectCtx {
            output: Vec<u8>,
            calls: usize,
            cancel_on_call: Option<usize>,
            flag_to_set: Option<(*const AtomicI32, usize)>,
        }

        unsafe extern "C" fn collect_cb(tok: *const c_char, len: usize, ud: *mut c_void) -> i32 {
            let ctx = unsafe { &mut *ud.cast::<CollectCtx>() };
            let slice = unsafe { std::slice::from_raw_parts(tok.cast::<u8>(), len) };
            ctx.output.extend_from_slice(slice);
            ctx.calls += 1;
            if let Some((flag_ptr, trigger)) = ctx.flag_to_set
                && ctx.calls == trigger
            {
                unsafe { (*flag_ptr).store(1, Ordering::Release) };
                return 0;
            }
            if ctx.cancel_on_call == Some(ctx.calls) {
                return 1;
            }
            0
        }

        #[test]
        fn native_engine_streams_and_cancels() {
            let dir = TempDir::new("pmetal-ffi-tiny-llama");
            write_tiny_llama_checkpoint(&dir.path, None);

            let mut err = [0 as c_char; 512];
            let mut eng: *mut PMetalEngine = ptr::null_mut();

            // Missing path returns NotFound.
            let missing = CString::new("/definitely/missing/pmetal-model-dir").unwrap();
            assert_eq!(
                pmetal_engine_create(missing.as_ptr(), &mut eng, err.as_mut_ptr(), err.len()),
                PMetalStatus::NotFound
            );
            assert!(eng.is_null());

            // Non-model directory returns ModelLoad.
            let cwd = CString::new(".").unwrap();
            assert_eq!(
                pmetal_engine_create(cwd.as_ptr(), &mut eng, err.as_mut_ptr(), err.len()),
                PMetalStatus::ModelLoad
            );
            assert!(eng.is_null());

            // Load tiny synthetic Llama checkpoint.
            let model_path = CString::new(dir.path.to_str().unwrap()).unwrap();
            let status =
                pmetal_engine_create(model_path.as_ptr(), &mut eng, err.as_mut_ptr(), err.len());
            let err_msg = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy();
            assert_eq!(status, PMetalStatus::Ok, "engine create failed: {err_msg}");
            assert!(!eng.is_null());

            let mut sess: *mut PMetalSession = ptr::null_mut();
            assert_eq!(
                pmetal_session_create(eng, &mut sess, err.as_mut_ptr(), err.len()),
                PMetalStatus::Ok
            );
            assert!(!sess.is_null());

            let prompt = CString::new("hello world").unwrap();
            let mut opts = default_generate_options();
            pmetal_generate_options_init(&mut opts);
            opts.max_tokens = 12;
            opts.temperature = 0.0;
            opts.top_p = 1.0;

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

            // Unaligned cancel_flag pointer is rejected.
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

            // Full streaming generation with larger struct_size (forward compat).
            let mut larger_opts = opts;
            larger_opts.struct_size += 16;
            let mut full_ctx = CollectCtx {
                output: Vec::new(),
                calls: 0,
                cancel_on_call: None,
                flag_to_set: None,
            };
            let status = pmetal_session_generate(
                sess,
                prompt.as_ptr(),
                &larger_opts,
                ptr::null(),
                Some(collect_cb),
                (&mut full_ctx as *mut CollectCtx).cast::<c_void>(),
                err.as_mut_ptr(),
                err.len(),
            );
            let err_msg = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy();
            assert_eq!(status, PMetalStatus::Ok, "generate failed: {err_msg}");
            let text = String::from_utf8(full_ctx.output).expect("valid UTF-8 stream");
            assert!(!text.is_empty(), "expected non-empty streamed output");
            assert!(
                full_ctx.calls >= 4,
                "expected multiple streamed callbacks, got {}",
                full_ctx.calls
            );

            // Pre-start cancel_flag.
            let cancelled_flag = AtomicI32::new(1);
            assert_eq!(
                pmetal_session_generate(
                    sess,
                    prompt.as_ptr(),
                    &opts,
                    (&cancelled_flag as *const AtomicI32).cast::<i32>(),
                    Some(noop_cb),
                    ptr::null_mut(),
                    err.as_mut_ptr(),
                    err.len()
                ),
                PMetalStatus::Cancelled
            );

            // Mid-stream cancellation via callback returning non-zero.
            let mut cb_cancel_ctx = CollectCtx {
                output: Vec::new(),
                calls: 0,
                cancel_on_call: Some(2),
                flag_to_set: None,
            };
            let status = pmetal_session_generate(
                sess,
                prompt.as_ptr(),
                &opts,
                ptr::null(),
                Some(collect_cb),
                (&mut cb_cancel_ctx as *mut CollectCtx).cast::<c_void>(),
                err.as_mut_ptr(),
                err.len(),
            );
            assert_eq!(status, PMetalStatus::Cancelled);
            assert_eq!(cb_cancel_ctx.calls, 2);

            // Mid-stream cancellation via atomic cancel_flag polled before next emit.
            let mid_flag = AtomicI32::new(0);
            let mut flag_cancel_ctx = CollectCtx {
                output: Vec::new(),
                calls: 0,
                cancel_on_call: None,
                flag_to_set: Some((&mid_flag as *const AtomicI32, 2)),
            };
            let status = pmetal_session_generate(
                sess,
                prompt.as_ptr(),
                &opts,
                (&mid_flag as *const AtomicI32).cast::<i32>(),
                Some(collect_cb),
                (&mut flag_cancel_ctx as *mut CollectCtx).cast::<c_void>(),
                err.as_mut_ptr(),
                err.len(),
            );
            assert_eq!(status, PMetalStatus::Cancelled);
            assert_eq!(flag_cancel_ctx.calls, 2);

            // Safe concurrent free while generation completes (Arc<SessionState>).
            let sess_addr = sess.addr();
            let eng_addr = eng.addr();
            let gen_thread = std::thread::spawn(move || {
                let mut local_err = [0 as c_char; 256];
                let local_prompt = CString::new("hello world").unwrap();
                let mut local_opts = default_generate_options();
                local_opts.max_tokens = 16;
                local_opts.temperature = 0.0;
                local_opts.top_p = 1.0;
                pmetal_session_generate(
                    ptr::without_provenance_mut(sess_addr),
                    local_prompt.as_ptr(),
                    &local_opts,
                    ptr::null(),
                    Some(noop_cb),
                    ptr::null_mut(),
                    local_err.as_mut_ptr(),
                    local_err.len(),
                )
            });
            pmetal_session_free(ptr::without_provenance_mut(sess_addr));
            pmetal_engine_free(ptr::without_provenance_mut(eng_addr));
            let thread_status = gen_thread.join().expect("join gen thread");
            assert!(
                matches!(thread_status, PMetalStatus::Ok | PMetalStatus::NullHandle),
                "unexpected status under concurrent free: {thread_status:?}"
            );

            // Double-free is safe and stale handle returns NullHandle.
            pmetal_session_free(sess);
            pmetal_engine_free(eng);
            assert_eq!(
                pmetal_session_generate(
                    sess,
                    prompt.as_ptr(),
                    &opts,
                    ptr::null(),
                    Some(noop_cb),
                    ptr::null_mut(),
                    err.as_mut_ptr(),
                    err.len()
                ),
                PMetalStatus::NullHandle
            );
        }

        #[test]
        fn chat_template_honors_enable_thinking() {
            let dir = TempDir::new("pmetal-ffi-chat-template");
            let jinja = "{% if enable_thinking %}think {% else %}no {% endif %}{% for m in messages %}{{ m.content }}{% endfor %}";
            write_tiny_llama_checkpoint(&dir.path, Some(jinja));

            let tokenizer = Tokenizer::from_model_path(&dir.path).expect("tokenizer");
            let template = tokenizer.chat_template(&dir.path, "tiny");
            assert!(template.jinja_source.is_some());

            let ids_think = format_and_tokenize(&tokenizer, &template, "hello", true).unwrap();
            let ids_no_think = format_and_tokenize(&tokenizer, &template, "hello", false).unwrap();
            assert_ne!(ids_think, ids_no_think);
            assert!(tokenizer.decode(&ids_think).unwrap().contains("think"));
            assert!(tokenizer.decode(&ids_no_think).unwrap().contains("no"));
        }
    }

    #[test]
    fn abi_0_3_config_session_state_and_gpu_error_latch() {
        assert_eq!(PMETAL_ABI_VERSION_MINOR, 3);
        assert_eq!(
            pmetal_model_config_sizeof(),
            std::mem::size_of::<PMetalModelConfig>()
        );
        let gpu_label = unsafe { CStr::from_ptr(pmetal_status_str(PMetalStatus::Gpu as i32)) };
        assert_eq!(gpu_label.to_str().unwrap(), "gpu error");

        latch_gpu_error("metal command buffer timeout");
        let mut gbuf = [0 as c_char; 128];
        let glen = pmetal_gpu_error(gbuf.as_mut_ptr(), gbuf.len());
        assert!(glen > 0);
        pmetal_clear_gpu_error();
        assert_eq!(pmetal_gpu_error(gbuf.as_mut_ptr(), gbuf.len()), 0);

        assert_eq!(
            classify_runtime_error("Metal GPU out of memory", PMetalStatus::ModelLoad),
            PMetalStatus::Gpu
        );
        assert!(pmetal_gpu_error(gbuf.as_mut_ptr(), gbuf.len()) > 0);
        pmetal_clear_gpu_error();
        assert_eq!(
            classify_runtime_error("missing config.json", PMetalStatus::ModelLoad),
            PMetalStatus::ModelLoad
        );
        assert_eq!(pmetal_gpu_error(gbuf.as_mut_ptr(), gbuf.len()), 0);

        let dir = CString::new(".").unwrap();
        let mut eng: *mut PMetalEngine = ptr::null_mut();
        let mut err = [0 as c_char; 256];
        assert_eq!(
            pmetal_engine_create(dir.as_ptr(), &mut eng, err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );
        let mut cfg = PMetalModelConfig::default();
        assert_eq!(
            pmetal_get_config_into(
                eng,
                (&mut cfg as *mut PMetalModelConfig).cast::<c_void>(),
                std::mem::size_of::<PMetalModelConfig>(),
                err.as_mut_ptr(),
                err.len(),
            ),
            PMetalStatus::Ok
        );
        assert_eq!(
            cfg.struct_size as usize,
            std::mem::size_of::<PMetalModelConfig>()
        );

        let mut sess: *mut PMetalSession = ptr::null_mut();
        assert_eq!(
            pmetal_session_create(eng, &mut sess, err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );
        let schema = CString::new(r#"{"type":"object"}"#).unwrap();
        let tools = CString::new(r#"[{"type":"function"}]"#).unwrap();
        let lora = CString::new("/tmp/adapter").unwrap();
        assert_eq!(
            pmetal_session_set_grammar(sess, schema.as_ptr(), err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );
        assert_eq!(
            pmetal_session_set_tools(sess, tools.as_ptr(), err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );
        assert_eq!(
            pmetal_session_set_lora(sess, lora.as_ptr(), err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );
        assert_eq!(
            pmetal_session_set_kv_bits(sess, 4, 4, 64, err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );
        assert_eq!(
            pmetal_session_set_kv_bits(sess, 7, 4, 64, err.as_mut_ptr(), err.len()),
            PMetalStatus::InvalidArg
        );

        let state_path =
            std::env::temp_dir().join(format!("pmetal-ffi-state-{}.txt", std::process::id()));
        let state_c = CString::new(state_path.to_str().unwrap()).unwrap();
        assert_eq!(
            pmetal_session_save_state(sess, state_c.as_ptr(), err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );
        assert_eq!(
            pmetal_session_restore_state(sess, state_c.as_ptr(), err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );
        let _ = std::fs::remove_file(&state_path);

        let mut trimmed = 99usize;
        assert_eq!(
            pmetal_session_rollback(sess, 4, &mut trimmed, err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );
        assert_eq!(trimmed, 0);

        pmetal_session_free(sess);
        pmetal_engine_free(eng);
    }

    #[test]
    fn engine_and_session_handles_are_strictly_separated() {
        let dir = CString::new(".").unwrap();
        let mut eng: *mut PMetalEngine = ptr::null_mut();
        let mut err = [0 as c_char; 256];
        assert_eq!(
            pmetal_engine_create(dir.as_ptr(), &mut eng, err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );
        let mut sess: *mut PMetalSession = ptr::null_mut();
        assert_eq!(
            pmetal_session_create(eng, &mut sess, err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );

        // Passing an engine handle to any session entrypoint must fail cleanly with NullHandle.
        let bogus_session: *mut PMetalSession = eng.cast::<PMetalSession>();
        let schema = CString::new(r#"{"type":"object"}"#).unwrap();
        let tools = CString::new(r#"[{"type":"function"}]"#).unwrap();
        let lora = CString::new("/tmp/adapter").unwrap();
        let state_path = CString::new("/tmp/pmetal-bogus-state.txt").unwrap();
        let prompt = CString::new("hello").unwrap();
        let mut opts = default_generate_options();
        pmetal_generate_options_init(&mut opts);
        let mut trimmed = 0usize;

        assert_eq!(
            pmetal_session_set_grammar(bogus_session, schema.as_ptr(), err.as_mut_ptr(), err.len()),
            PMetalStatus::NullHandle
        );
        assert_eq!(
            pmetal_session_set_tools(bogus_session, tools.as_ptr(), err.as_mut_ptr(), err.len()),
            PMetalStatus::NullHandle
        );
        assert_eq!(
            pmetal_session_set_lora(bogus_session, lora.as_ptr(), err.as_mut_ptr(), err.len()),
            PMetalStatus::NullHandle
        );
        assert_eq!(
            pmetal_session_set_kv_bits(bogus_session, 4, 4, 64, err.as_mut_ptr(), err.len()),
            PMetalStatus::NullHandle
        );
        assert_eq!(
            pmetal_session_rollback(bogus_session, 2, &mut trimmed, err.as_mut_ptr(), err.len()),
            PMetalStatus::NullHandle
        );
        assert_eq!(
            pmetal_session_save_state(
                bogus_session,
                state_path.as_ptr(),
                err.as_mut_ptr(),
                err.len()
            ),
            PMetalStatus::NullHandle
        );
        assert_eq!(
            pmetal_session_restore_state(
                bogus_session,
                state_path.as_ptr(),
                err.as_mut_ptr(),
                err.len()
            ),
            PMetalStatus::NullHandle
        );
        assert_eq!(
            pmetal_session_generate(
                bogus_session,
                prompt.as_ptr(),
                &opts,
                ptr::null(),
                Some(noop_cb),
                ptr::null_mut(),
                err.as_mut_ptr(),
                err.len(),
            ),
            PMetalStatus::NullHandle
        );

        // Passing a session handle to any engine entrypoint must also fail with NullHandle.
        let bogus_engine: *mut PMetalEngine = sess.cast::<PMetalEngine>();
        let mut cfg = PMetalModelConfig::default();
        assert_eq!(
            pmetal_get_config_into(
                bogus_engine,
                (&mut cfg as *mut PMetalModelConfig).cast::<c_void>(),
                std::mem::size_of::<PMetalModelConfig>(),
                err.as_mut_ptr(),
                err.len(),
            ),
            PMetalStatus::NullHandle
        );
        let mut sess2: *mut PMetalSession = ptr::null_mut();
        assert_eq!(
            pmetal_session_create(bogus_engine, &mut sess2, err.as_mut_ptr(), err.len()),
            PMetalStatus::NullHandle
        );
        assert!(sess2.is_null());

        // Freeing the session does not invalidate the engine or prevent creating a new session.
        pmetal_session_free(sess);
        assert_eq!(
            pmetal_session_set_kv_bits(sess, 4, 4, 64, err.as_mut_ptr(), err.len()),
            PMetalStatus::NullHandle
        );
        let mut fresh_sess: *mut PMetalSession = ptr::null_mut();
        assert_eq!(
            pmetal_session_create(eng, &mut fresh_sess, err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );
        assert_eq!(
            pmetal_session_set_kv_bits(fresh_sess, 4, 4, 64, err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );

        pmetal_session_free(fresh_sess);
        pmetal_engine_free(eng);
    }

    #[test]
    fn session_config_save_restore_and_clear_roundtrip() {
        let dir = CString::new(".").unwrap();
        let mut eng: *mut PMetalEngine = ptr::null_mut();
        let mut err = [0 as c_char; 256];
        assert_eq!(
            pmetal_engine_create(dir.as_ptr(), &mut eng, err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );
        let mut sess_a: *mut PMetalSession = ptr::null_mut();
        let mut sess_b: *mut PMetalSession = ptr::null_mut();
        assert_eq!(
            pmetal_session_create(eng, &mut sess_a, err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );
        assert_eq!(
            pmetal_session_create(eng, &mut sess_b, err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );

        let schema = CString::new(r#"{"type":"object","required":["answer"]}"#).unwrap();
        let tools = CString::new(r#"[{"type":"function","name":"calc"}]"#).unwrap();
        let lora = CString::new("/tmp/test-lora-adapter").unwrap();
        assert_eq!(
            pmetal_session_set_grammar(sess_a, schema.as_ptr(), err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );
        assert_eq!(
            pmetal_session_set_tools(sess_a, tools.as_ptr(), err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );
        assert_eq!(
            pmetal_session_set_lora(sess_a, lora.as_ptr(), err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );
        assert_eq!(
            pmetal_session_set_kv_bits(sess_a, 3, 4, 32, err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );
        assert_eq!(
            pmetal_session_set_kv_bits(sess_a, 4, 4, 0, err.as_mut_ptr(), err.len()),
            PMetalStatus::InvalidArg
        );

        let state_path =
            std::env::temp_dir().join(format!("pmetal-ffi-roundtrip-{}.txt", std::process::id()));
        let state_c = CString::new(state_path.to_str().unwrap()).unwrap();
        assert_eq!(
            pmetal_session_save_state(sess_a, state_c.as_ptr(), err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );
        assert_eq!(
            pmetal_session_restore_state(sess_b, state_c.as_ptr(), err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );

        // Verify restored state inside sess_b matches sess_a verbatim.
        let restored = lookup_session(sess_b).expect("sess_b live");
        let cfg = restored.cfg.lock().expect("lock");
        assert_eq!(cfg.kv_key_bits, 3);
        assert_eq!(cfg.kv_value_bits, 4);
        assert_eq!(cfg.kv_group_size, 32);
        assert_eq!(
            cfg.grammar_json.as_deref(),
            Some(r#"{"type":"object","required":["answer"]}"#)
        );
        assert_eq!(
            cfg.tools_json.as_deref(),
            Some(r#"[{"type":"function","name":"calc"}]"#)
        );
        assert_eq!(cfg.lora_path.as_deref(), Some("/tmp/test-lora-adapter"));
        drop(cfg);

        // Clearing with NULL removes optional session constraints.
        assert_eq!(
            pmetal_session_set_grammar(sess_b, ptr::null(), err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );
        assert_eq!(
            pmetal_session_set_tools(sess_b, ptr::null(), err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );
        assert_eq!(
            pmetal_session_set_lora(sess_b, ptr::null(), err.as_mut_ptr(), err.len()),
            PMetalStatus::Ok
        );
        let cleared = restored.cfg.lock().expect("lock");
        assert!(cleared.grammar_json.is_none());
        assert!(cleared.tools_json.is_none());
        assert!(cleared.lora_path.is_none());
        drop(cleared);

        let _ = std::fs::remove_file(&state_path);
        pmetal_session_free(sess_a);
        pmetal_session_free(sess_b);
        pmetal_engine_free(eng);
    }
}
