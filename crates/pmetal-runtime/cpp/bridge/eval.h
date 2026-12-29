// Evaluation, detach, item extraction, layout queries.
// Matches inline_array/eval.rs (with a couple of state-query decls
// from the diagnostics-adjacent region).

#ifndef MLX_INLINE_BRIDGE_EVAL_H
#define MLX_INLINE_BRIDGE_EVAL_H

#include "common.h"

#ifdef __cplusplus
extern "C" {
#endif

// ── Eval ─────────────────────────────────────────────────────────────────
void mlx_inline_eval(mlx_inline_array* a);
void mlx_inline_async_eval(mlx_inline_array* a);
void mlx_inline_eval_2(mlx_inline_array* a, mlx_inline_array* b);
// Eval many arrays in one call (single GPU submission, no per-array sync)
void mlx_inline_eval_many(mlx_inline_array** arrays, int count);
// Async eval for a single borrowed InlineArray
void mlx_inline_async_eval_arr(const mlx_inline_array* a);

// Detach: sever the computation graph, freeing all input references.
// Critical for caches: without this, cache updates chain across steps,
// keeping ALL previous steps' Metal buffers alive (memory leak).
void mlx_inline_detach(mlx_inline_array* a);

// ── Item extraction ──────────────────────────────────────────────────────
// The one element of a size-1 array, converted to the return type like
// `astype` converts (a float to an integer truncates).
float mlx_inline_item_f32(mlx_inline_array* a);
uint32_t mlx_inline_item_u32(mlx_inline_array* a);
int32_t mlx_inline_item_i32(mlx_inline_array* a);

// ── Layout / buffer queries ──────────────────────────────────────────────
size_t mlx_inline_size(const mlx_inline_array* a);
size_t mlx_inline_nbytes(const mlx_inline_array* a);
int mlx_inline_data_ptr(const mlx_inline_array* a, const void** out_ptr);
// Query zero-copy buffer handles for an already-evaluated contiguous array.
// Returns 0 on success, -1 if unevaluated, non-contiguous, or not backed by a buffer.
// `out_mtl_buffer` receives the underlying backend buffer handle (MTL::Buffer* on Metal),
// `out_host_ptr` receives the base unified-memory pointer, `out_offset_bytes` the byte
// offset into that buffer, and `out_nbytes` the logical tensor byte length.
int mlx_inline_metal_buffer_info(
    const mlx_inline_array* a,
    void** out_mtl_buffer,
    void** out_host_ptr,
    size_t* out_offset_bytes,
    size_t* out_nbytes);
// Stable identity for the underlying lazy array desc. Safe on unevaluated
// arrays — returns `uintptr_t(array_desc_.get())` without materialization.
uintptr_t mlx_inline_array_id(const mlx_inline_array* a);

#ifdef __cplusplus
}
#endif

#endif
