#ifndef PMETAL_H
#define PMETAL_H

/*
 * Versioned C99 ABI for PMetal (0.3.0, backward-compatible with 0.2.x).
 *
 * Thread safety:
 * - Opaque PMetalEngine* and PMetalSession* handles are backed by an internal
 *   synchronized handle table; double-free and invalid handle values fail
 *   safely with PMETAL_ERR_NULL_HANDLE rather than invoking undefined behavior.
 * - Error messages are written into caller-supplied buffers (null-terminated
 *   when err_cap > 0) and also stored per thread for pmetal_last_error().
 * - GPU fault status is tracked in a sticky process-wide latch readable via
 *   pmetal_gpu_error() and cleared explicitly via pmetal_clear_gpu_error().
 * - No Rust panic ever unwinds across this C ABI boundary.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PMETAL_ABI_VERSION_MAJOR 0u
#define PMETAL_ABI_VERSION_MINOR 3u
#define PMETAL_ABI_VERSION_PATCH 0u

#define PMETAL_PACK_ABI_VERSION(major, minor, patch) \
    ((((uint32_t)(major)) << 16) | (((uint32_t)(minor)) << 8) | ((uint32_t)(patch)))

#define PMETAL_ABI_VERSION \
    PMETAL_PACK_ABI_VERSION(PMETAL_ABI_VERSION_MAJOR, PMETAL_ABI_VERSION_MINOR, PMETAL_ABI_VERSION_PATCH)

typedef struct PMetalEngine PMetalEngine;
typedef struct PMetalSession PMetalSession;

typedef enum pmetal_status {
    PMETAL_OK = 0,
    PMETAL_ERR_INVALID_ARG = 1,
    PMETAL_ERR_NULL_HANDLE = 2,
    PMETAL_ERR_NOT_FOUND = 3,
    PMETAL_ERR_MODEL_LOAD = 4,
    PMETAL_ERR_CANCELLED = 5,
    PMETAL_ERR_BUFFER_TOO_SMALL = 6,
    PMETAL_ERR_UNAVAILABLE = 7,
    PMETAL_ERR_PANIC = 8,
    PMETAL_ERR_INTERNAL = 9,
    PMETAL_ERR_GPU = 10
} pmetal_status_t;

typedef struct pmetal_generate_options {
    /* Must be set to at least sizeof(pmetal_generate_options_t) for forward compat. */
    uint32_t struct_size;
    uint32_t max_tokens;
    float temperature;
    float top_p;
    uint64_t seed;
    uint8_t enable_thinking;
    uint8_t reserved[7];
} pmetal_generate_options_t;

typedef struct pmetal_model_config {
    /* Size of this struct as written by the callee (query via pmetal_model_config_sizeof()). */
    uint32_t struct_size;
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t num_layers;
    uint32_t max_seq_len;
    uint8_t is_moe;
    uint8_t reserved[3];
} pmetal_model_config_t;

/*
 * Streaming token callback.
 *
 * token_utf8 is valid only for the duration of the callback and is NOT
 * guaranteed to be null-terminated; use token_len.
 * Return 0 to continue generation, or any non-zero value to cancel.
 */
typedef int32_t (*pmetal_token_cb)(
    const char *token_utf8,
    size_t token_len,
    void *user_data
);

/* Returns PMETAL_ABI_VERSION packed as (major << 16) | (minor << 8) | patch. */
uint32_t pmetal_abi_version(void);

/* Returns a static, null-terminated human-readable label for status. */
const char *pmetal_status_str(int32_t status);

/* Returns sizeof(pmetal_model_config_t) as compiled into this library. */
size_t pmetal_model_config_sizeof(void);

/*
 * Atomic release-store / acquire-load helpers for cancel_flag pointers.
 * Callers sharing a cancel flag across threads must use these helpers (or
 * equivalent C11/Rust atomics) on a 4-byte aligned int32_t.
 */
static inline void pmetal_cancel_flag_store(volatile int32_t *flag, int32_t value) {
    if (flag == NULL) {
        return;
    }
#if defined(__clang__) || defined(__GNUC__)
    __atomic_store_n(flag, value, __ATOMIC_RELEASE);
#else
    *flag = value;
#endif
}

static inline int32_t pmetal_cancel_flag_load(const volatile int32_t *flag) {
    if (flag == NULL) {
        return 0;
    }
#if defined(__clang__) || defined(__GNUC__)
    return __atomic_load_n(flag, __ATOMIC_ACQUIRE);
#else
    return *flag;
#endif
}

/*
 * Copies the calling thread's most recent error message into buf (truncated
 * and null-terminated when cap > 0). Returns the full UTF-8 byte length
 * excluding the trailing NUL byte.
 */
size_t pmetal_last_error(char *buf, size_t cap);

/*
 * Sticky GPU fault latch (analogous to baseRT_gpu_error / clear_gpu_error).
 * Copies the latched GPU error message into buf (null-terminated when cap > 0)
 * and returns its full UTF-8 length (0 when no GPU fault is latched).
 */
size_t pmetal_gpu_error(char *buf, size_t cap);

/* Clears the sticky GPU fault latch. */
void pmetal_clear_gpu_error(void);

/* Initializes default generation options with struct_size populated. */
void pmetal_generate_options_init(pmetal_generate_options_t *options);

/*
 * Configures the path to MLX's matching `mlx.metallib` before creating the
 * first native engine (for example from a Swift/macOS/iOS app bundle resource).
 */
pmetal_status_t pmetal_set_metallib_path(
    const char *metallib_path_utf8,
    char *err_buf,
    size_t err_cap
);

/* Loads a model directory into an opaque PMetalEngine handle. */
pmetal_status_t pmetal_engine_create(
    const char *model_path_utf8,
    PMetalEngine **out_engine,
    char *err_buf,
    size_t err_cap
);

/* Releases a PMetalEngine handle (safe to call with NULL or freed handle). */
void pmetal_engine_free(PMetalEngine *engine);

/*
 * Writes model configuration into caller-supplied buffer of size out_size.
 * Supports ABI-safe forward compatibility: callers query
 * pmetal_model_config_sizeof() or pass sizeof(pmetal_model_config_t).
 */
pmetal_status_t pmetal_get_config_into(
    PMetalEngine *engine,
    void *out_buf,
    size_t out_size,
    char *err_buf,
    size_t err_cap
);

/* Tokenizes UTF-8 text into token IDs. Always writes required length to *out_len. */
pmetal_status_t pmetal_tokenize(
    PMetalEngine *engine,
    const char *text_utf8,
    uint32_t *out_tokens,
    size_t out_cap,
    size_t *out_len,
    char *err_buf,
    size_t err_cap
);

/* Detokenizes token IDs into UTF-8 text. Always writes required byte length (excl. NUL) to *out_len. */
pmetal_status_t pmetal_detokenize(
    PMetalEngine *engine,
    const uint32_t *tokens,
    size_t token_len,
    char *out_buf,
    size_t out_cap,
    size_t *out_len,
    char *err_buf,
    size_t err_cap
);

/* Computes normalized embedding vector for text_utf8. Writes required float count to *out_len. */
pmetal_status_t pmetal_embed(
    PMetalEngine *engine,
    const char *text_utf8,
    float *out_vec,
    size_t out_cap,
    size_t *out_len,
    char *err_buf,
    size_t err_cap
);

/* Speech-to-text transcription from 16 kHz mono float32 PCM samples. */
pmetal_status_t pmetal_transcribe(
    PMetalEngine *engine,
    const float *pcm_16k,
    size_t sample_len,
    char *out_buf,
    size_t out_cap,
    size_t *out_len,
    char *err_buf,
    size_t err_cap
);

/* Text-to-speech synthesis into mono float32 PCM samples. */
pmetal_status_t pmetal_speak(
    PMetalEngine *engine,
    const char *text_utf8,
    const char *voice_utf8,
    float *out_pcm,
    size_t out_cap,
    size_t *out_len,
    uint32_t *out_sample_rate,
    char *err_buf,
    size_t err_cap
);

/* Opens a conversation/generation session bound to engine. */
pmetal_status_t pmetal_session_create(
    PMetalEngine *engine,
    PMetalSession **out_session,
    char *err_buf,
    size_t err_cap
);

/* Releases a PMetalSession handle (safe to call with NULL or freed handle). */
void pmetal_session_free(PMetalSession *session);

/* Rolls back n_tokens from a session's active KV/token state. */
pmetal_status_t pmetal_session_rollback(
    PMetalSession *session,
    size_t n_tokens,
    size_t *out_trimmed,
    char *err_buf,
    size_t err_cap
);

/* Persists session state (options, grammar, tools, LoRA, KV bits) to path_utf8. */
pmetal_status_t pmetal_session_save_state(
    PMetalSession *session,
    const char *path_utf8,
    char *err_buf,
    size_t err_cap
);

/* Restores session state previously saved via pmetal_session_save_state. */
pmetal_status_t pmetal_session_restore_state(
    PMetalSession *session,
    const char *path_utf8,
    char *err_buf,
    size_t err_cap
);

/* Sets or clears (NULL/empty) JSON Schema / grammar constraint for session. */
pmetal_status_t pmetal_session_set_grammar(
    PMetalSession *session,
    const char *schema_json_utf8,
    char *err_buf,
    size_t err_cap
);

/* Sets or clears (NULL/empty) JSON tool definitions array for session. */
pmetal_status_t pmetal_session_set_tools(
    PMetalSession *session,
    const char *tools_json_utf8,
    char *err_buf,
    size_t err_cap
);

/* Sets or clears (NULL/empty) LoRA adapter path bound to session. */
pmetal_status_t pmetal_session_set_lora(
    PMetalSession *session,
    const char *lora_path_utf8,
    char *err_buf,
    size_t err_cap
);

/* Configures session KV quantization bits (0 = fp16, or 2/3/4/5/6/8). */
pmetal_status_t pmetal_session_set_kv_bits(
    PMetalSession *session,
    uint8_t key_bits,
    uint8_t value_bits,
    uint32_t group_size,
    char *err_buf,
    size_t err_cap
);

/* Runs streaming generation for prompt_utf8. */
pmetal_status_t pmetal_session_generate(
    PMetalSession *session,
    const char *prompt_utf8,
    const pmetal_generate_options_t *options,
    const volatile int32_t *cancel_flag,
    pmetal_token_cb on_token,
    void *user_data,
    char *err_buf,
    size_t err_cap
);

#ifdef __cplusplus
}
#endif

#endif /* PMETAL_H */
