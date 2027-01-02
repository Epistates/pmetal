#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "pmetal.h"

static int32_t on_token_noop(const char *token_utf8, size_t token_len, void *user_data) {
    (void)token_utf8;
    (void)token_len;
    (void)user_data;
    return 0;
}

int main(int argc, char **argv) {
    (void)argc;
    uint32_t abi = pmetal_abi_version();
    assert(abi == PMETAL_ABI_VERSION);
    assert(strcmp(pmetal_status_str(PMETAL_OK), "ok") == 0);

    char err[256];
    assert(pmetal_set_metallib_path(NULL, err, sizeof(err)) == PMETAL_ERR_INVALID_ARG);
    assert(pmetal_set_metallib_path("/nonexistent/pmetal/mlx.metallib", err, sizeof(err)) == PMETAL_ERR_NOT_FOUND);
    assert(pmetal_set_metallib_path(argv[0], err, sizeof(err)) == PMETAL_OK);

    PMetalEngine *engine = NULL;
    pmetal_status_t st = pmetal_engine_create("/nonexistent/pmetal/model", &engine, err, sizeof(err));
    assert(st == PMETAL_ERR_NOT_FOUND);
    assert(engine == NULL);
    assert(strlen(err) > 0);

    char last[256];
    size_t needed = pmetal_last_error(last, sizeof(last));
    assert(needed > 0);
    assert(strcmp(last, err) == 0);

    st = pmetal_engine_create(".", &engine, err, sizeof(err));
    assert(st == PMETAL_OK);
    assert(engine != NULL);

    PMetalSession *session = NULL;
    st = pmetal_session_create(engine, &session, err, sizeof(err));
    assert(st == PMETAL_OK);
    assert(session != NULL);

    /* Engine handle passed to session APIs must fail with PMETAL_ERR_NULL_HANDLE. */
    assert(pmetal_session_set_grammar((PMetalSession *)engine, "{\"type\":\"object\"}", err, sizeof(err))
           == PMETAL_ERR_NULL_HANDLE);
    assert(pmetal_session_set_kv_bits((PMetalSession *)engine, 4, 4, 64, err, sizeof(err))
           == PMETAL_ERR_NULL_HANDLE);

    /* Session configuration APIs succeed on a valid session handle. */
    assert(pmetal_session_set_grammar(session, "{\"type\":\"object\"}", err, sizeof(err)) == PMETAL_OK);
    assert(pmetal_session_set_tools(session, "[{\"type\":\"function\"}]", err, sizeof(err)) == PMETAL_OK);
    assert(pmetal_session_set_lora(session, "/tmp/adapter", err, sizeof(err)) == PMETAL_OK);
    assert(pmetal_session_set_kv_bits(session, 4, 4, 64, err, sizeof(err)) == PMETAL_OK);
    assert(pmetal_session_set_kv_bits(session, 7, 4, 64, err, sizeof(err)) == PMETAL_ERR_INVALID_ARG);
    size_t trimmed = 99;
    assert(pmetal_session_rollback(session, 4, &trimmed, err, sizeof(err)) == PMETAL_OK);
    assert(trimmed == 0);

    pmetal_generate_options_t opts;
    pmetal_generate_options_init(&opts);
    assert(opts.struct_size == sizeof(pmetal_generate_options_t));

    volatile int32_t cancel = 1;
    st = pmetal_session_generate(session, "hello", &opts, &cancel, on_token_noop, NULL, err, sizeof(err));
    assert(st == PMETAL_ERR_CANCELLED);

    cancel = 0;
    st = pmetal_session_generate(session, "hello", &opts, &cancel, on_token_noop, NULL, err, sizeof(err));
    assert(st == PMETAL_ERR_UNAVAILABLE);

    pmetal_session_free(session);
    pmetal_session_free(session); /* double-free must be a safe no-op */
    st = pmetal_session_generate(session, "hello", &opts, &cancel, on_token_noop, NULL, err, sizeof(err));
    assert(st == PMETAL_ERR_NULL_HANDLE);

    pmetal_engine_free(engine);
    pmetal_engine_free(engine);

    printf("pmetal-ffi C99 smoke test OK (ABI 0x%08x)\n", abi);
    return 0;
}
