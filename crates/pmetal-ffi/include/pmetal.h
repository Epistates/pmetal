#ifndef PMETAL_H
#define PMETAL_H

/*
 * Versioned C99 ABI for PMetal.
 *
 * Thread safety:
 * - Opaque PMetalEngine* and PMetalSession* handles are backed by an internal
 *   synchronized handle table; double-free and invalid handle values fail
 *   safely with PMETAL_ERR_NULL_HANDLE rather than invoking undefined behavior.
 * - Error messages are written into caller-supplied buffers (null-terminated
 *   when err_cap > 0) and also stored per thread for pmetal_last_error().
 * - No Rust panic ever unwinds across this C ABI boundary.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PMETAL_ABI_VERSION_MAJOR 0u
#define PMETAL_ABI_VERSION_MINOR 2u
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
    PMETAL_ERR_INTERNAL = 9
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

/* Initializes default generation options with struct_size populated. */
void pmetal_generate_options_init(pmetal_generate_options_t *options);

/*
 * Configures the path to MLX's matching `mlx.metallib` before creating the
 * first native engine (for example from a Swift/macOS app bundle resource).
 * Returns PMETAL_ERR_INVALID_ARG for NULL, empty, invalid UTF-8, or corrupt
 * metallib files, and PMETAL_ERR_NOT_FOUND when the path does not exist.
 */
pmetal_status_t pmetal_set_metallib_path(
    const char *metallib_path_utf8,
    char *err_buf,
    size_t err_cap
);

/*
 * Loads a model directory into an opaque PMetalEngine handle.
 * The caller owns the returned handle and must release it with
 * pmetal_engine_free().
 */
pmetal_status_t pmetal_engine_create(
    const char *model_path_utf8,
    PMetalEngine **out_engine,
    char *err_buf,
    size_t err_cap
);

/* Releases a PMetalEngine handle (safe to call with NULL or freed handle). */
void pmetal_engine_free(PMetalEngine *engine);

/*
 * Opens a conversation/generation session bound to engine.
 * The caller must release it with pmetal_session_free() before or after
 * freeing engine.
 */
pmetal_status_t pmetal_session_create(
    PMetalEngine *engine,
    PMetalSession **out_session,
    char *err_buf,
    size_t err_cap
);

/* Releases a PMetalSession handle (safe to call with NULL or freed handle). */
void pmetal_session_free(PMetalSession *session);

/*
 * Runs generation for prompt_utf8, invoking on_token for each decoded chunk.
 * If cancel_flag is non-NULL and becomes non-zero, generation stops with
 * PMETAL_ERR_CANCELLED.
 */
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
