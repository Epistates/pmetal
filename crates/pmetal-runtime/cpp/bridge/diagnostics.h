// Graph/node dumps, Metal capture, memory instrumentation, stream
// management, wired-memory limit. Matches inline_array/diagnostics.rs.

#ifndef MLX_INLINE_BRIDGE_DIAGNOSTICS_H
#define MLX_INLINE_BRIDGE_DIAGNOSTICS_H

#include "common.h"

#ifdef __cplusplus
extern "C" {
#endif

// ── Wired memory limit ───────────────────────────────────────────────────
// Critical for GPU performance.
size_t mlx_inline_set_wired_limit(size_t limit);
size_t mlx_inline_get_max_recommended_size(void);

// ── Stream management ────────────────────────────────────────────────────
// Match Python's mx.new_stream + mx.stream context.
int mlx_inline_new_stream(void);  // Returns stream index
void mlx_inline_set_default_stream(int index);
void mlx_inline_reset_default_stream(void);  // Restore original default stream
void mlx_inline_synchronize(void);
// Give back the streams (and the worker thread of each CPU stream) MLX made
// for the calling thread. See `release_thread_streams` in Rust.
void mlx_inline_release_thread_streams(void);

// ── Memory management ────────────────────────────────────────────────────
// Matches Python's mx.metal.clear_cache(), mx.metal.set_cache_limit().
void mlx_inline_clear_cache(void);
// Set MLX_MAX_MB_PER_BUFFER via mlx::core::config::update without mutating
// process environment. Returns 1 when applied, 0 if unsupported or invalid.
int mlx_inline_set_max_mb_per_buffer(int mb);
// Set an arbitrary MLX runtime integer config key via mlx::core::config::update
// without mutating process environment. Returns 1 when applied, 0 if unsupported.
int mlx_inline_set_config_int(const char* name, int val);

// ── Metallib path override ───────────────────────────────────────────────
// Forward to mlx::core::metal::set_metallib_path (upstream API since MLX
// v0.32): the given .metallib is loaded in preference to the automatic
// search when the Metal device initializes. Lazy — safe to call any time
// before the first GPU operation. No-op check is the caller's job.
void mlx_inline_set_metallib_path(const char* path);

// The path MLX will load (or loaded) its Metal library from, "" when it
// searches its default locations. Valid until the next set_metallib_path.
const char* mlx_inline_get_metallib_path(void);
bool mlx_inline_metal_available(void);
bool mlx_inline_is_nax_available(void);

// Build MLX's Metal device now, loading the metallib. A library it can't load
// is reported through the error channel here, instead of throwing from
// whichever later call allocates first (often an unguarded one, which aborts).
void mlx_inline_init_device(void);

// ── Metal capture for profiling ──────────────────────────────────────────
int mlx_inline_metal_start_capture(const char* path);
void mlx_inline_metal_stop_capture(void);

// ── Graph inspection ─────────────────────────────────────────────────────
// Count pending graph nodes for an array (traverses the computation graph).
size_t mlx_inline_graph_node_count(const mlx_inline_array* a);
size_t mlx_inline_graph_desc_count(const mlx_inline_array* a);

// Dump the graph topology: print every node's primitive type, shape, and status.
// This is the key to understanding why Python's graph evaluates 2.8x faster.
void mlx_inline_graph_dump(const mlx_inline_array* a);

// ── Metal memory instrumentation ─────────────────────────────────────────
// Maps directly to MLX's allocator tracking (same values Python sees).
size_t mlx_inline_get_active_memory(void);   // Bytes currently in use by arrays
size_t mlx_inline_get_cache_memory(void);    // Bytes freed but held in buffer cache
size_t mlx_inline_get_peak_memory(void);     // High-water mark of active memory
void   mlx_inline_reset_peak_memory(void);   // Reset peak tracking

// ── Memory limits and the device ─────────────────────────────────────────
size_t mlx_inline_get_memory_limit(void);
size_t mlx_inline_set_memory_limit(size_t limit);  // Returns the previous limit
size_t mlx_inline_set_cache_limit(size_t limit);   // Returns the previous limit
size_t mlx_inline_get_cache_limit(void);           // The limit in force (the default once an op ran)
size_t mlx_inline_default_cache_limit(void);       // The bridge's default: a tenth of the working set
// The GPU's description as a flat JSON object of string and unsigned-integer
// values. Written to `buf` when it fits; returns its length (without the
// NUL), 0 on failure. A length >= `cap` means the buffer was too small.
size_t mlx_inline_device_info_json(char* buf, size_t cap);

#ifdef __cplusplus
}
#endif

#endif
