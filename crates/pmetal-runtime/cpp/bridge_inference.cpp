// Additional inference operations, sampling, and memory instrumentation.
// Extracted from bridge.cpp for maintainability.
//
// All `mlx_inline_*` entry points below wrap their body in BRIDGE_TRY_{DST,VOID}
// so any C++ exception from MLX (shape mismatch, OOM, dtype error, safetensors
// parse failure) reaches Rust via the thread-local error channel rather than
// aborting the process or silently returning zeros.

#include "bridge_internal.h"
#include <cstdint>
#include <cstdio>
#include <unordered_set>
#include <typeinfo>

// The buffer-cache default (see bridge_internal.h), outside the C ABI.
std::atomic<bool> g_cache_limit_settled{false};
// The limit the bridge last gave MLX, which keeps no getter of its own.
static std::atomic<size_t> g_cache_limit{0};

void bridge_settle_cache_limit_slow() {
    // The first caller sets the default; a limit set before it stands.
    if (g_cache_limit_settled.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    try {
        size_t limit = mlx_inline_default_cache_limit();
        // The operator's choice, for commands with no flag of their own:
        // megabytes, or `unbounded` for MLX's own limit.
        if (const char* chosen = std::getenv("PMETAL_CACHE_LIMIT_MB"); chosen && *chosen) {
            if (std::strcmp(chosen, "unbounded") == 0) {
                limit = SIZE_MAX;
            } else {
                char* end = nullptr;
                unsigned long long mb = std::strtoull(chosen, &end, 10);
                if (end && *end == '\0') {
                    limit = mb > SIZE_MAX / (1ull << 20) ? SIZE_MAX : (size_t)(mb << 20);
                } else {
                    std::fprintf(stderr,
                                 "pmetal-runtime: PMETAL_CACHE_LIMIT_MB=%s is neither a number of "
                                 "megabytes nor `unbounded`; keeping the default\n",
                                 chosen);
                }
            }
        }
        mlx::core::set_cache_limit(limit);
        g_cache_limit.store(limit, std::memory_order_release);
    } catch (...) {
        // No allocator to bound (no device): nothing grows either.
    }
}

extern "C" {

void mlx_inline_concatenate_2(mlx_inline_array* dst, const mlx_inline_array* a, const mlx_inline_array* b, int axis) {
    BRIDGE_TRY_DST("concatenate_2", dst,
        new (dst->buf) array(mlx::core::concatenate({as_arr(a), as_arr(b)}, axis)));
}

void mlx_inline_softplus(mlx_inline_array* dst, const mlx_inline_array* a) {
    // softplus(x) = log(1 + exp(x)) = log1p(exp(x))
    BRIDGE_TRY_DST("softplus", dst, {
        auto& x = as_arr(a);
        new (dst->buf) array(mlx::core::log1p(mlx::core::exp(x)));
    });
}

void mlx_inline_where(mlx_inline_array* dst, const mlx_inline_array* condition,
                       const mlx_inline_array* a, const mlx_inline_array* b) {
    BRIDGE_TRY_DST("where", dst,
        new (dst->buf) array(mlx::core::where(as_arr(condition), as_arr(a), as_arr(b))));
}

void mlx_inline_maximum(mlx_inline_array* dst, const mlx_inline_array* a, const mlx_inline_array* b) {
    BRIDGE_TRY_DST("maximum", dst,
        new (dst->buf) array(mlx::core::maximum(as_arr(a), as_arr(b))));
}

void mlx_inline_zeros(mlx_inline_array* dst, const int* shape, int ndim, int dtype) {
    BRIDGE_TRY_DST("zeros", dst,
        new (dst->buf) array(mlx::core::zeros(
            mlx::core::Shape(shape, shape + ndim), dtype_from_int(dtype))));
}

void mlx_inline_ones(mlx_inline_array* dst, const int* shape, int ndim, int dtype) {
    BRIDGE_TRY_DST("ones", dst,
        new (dst->buf) array(mlx::core::ones(
            mlx::core::Shape(shape, shape + ndim), dtype_from_int(dtype))));
}

void mlx_inline_slice(mlx_inline_array* dst, const mlx_inline_array* a,
                       const int* start, const int* stop, int ndim) {
    BRIDGE_TRY_DST("slice", dst,
        new (dst->buf) array(mlx::core::slice(
            as_arr(a),
            mlx::core::Shape(start, start + ndim),
            mlx::core::Shape(stop, stop + ndim))));
}

void mlx_inline_slice_set(mlx_inline_array* dst, const mlx_inline_array* a,
                            const mlx_inline_array* value,
                            const int* start, const int* stop, int ndim) {
    BRIDGE_TRY_DST("slice_set", dst,
        new (dst->buf) array(mlx::core::slice_update(
            as_arr(a), as_arr(value),
            mlx::core::Shape(start, start + ndim),
            mlx::core::Shape(stop, stop + ndim))));
}

void mlx_inline_contiguous(mlx_inline_array* dst, const mlx_inline_array* a) {
    BRIDGE_TRY_DST("contiguous", dst,
        new (dst->buf) array(mlx::core::contiguous(as_arr(a))));
}

void mlx_inline_repeat(mlx_inline_array* dst, const mlx_inline_array* a, int repeats, int axis) {
    BRIDGE_TRY_DST("repeat", dst,
        new (dst->buf) array(mlx::core::repeat(as_arr(a), repeats, axis)));
}

void mlx_inline_squeeze(mlx_inline_array* dst, const mlx_inline_array* a, int axis) {
    BRIDGE_TRY_DST("squeeze", dst,
        new (dst->buf) array(mlx::core::squeeze(as_arr(a), axis)));
}

void mlx_inline_expand_dims(mlx_inline_array* dst, const mlx_inline_array* a, int axis) {
    BRIDGE_TRY_DST("expand_dims", dst,
        new (dst->buf) array(mlx::core::expand_dims(as_arr(a), axis)));
}

void mlx_inline_squeeze_axes(mlx_inline_array* dst, const mlx_inline_array* a,
                             const int* axes, int num_axes) {
    BRIDGE_TRY_DST("squeeze_axes", dst,
        new (dst->buf) array(mlx::core::squeeze(as_arr(a), std::vector<int>(axes, axes + num_axes))));
}

void mlx_inline_expand_dims_axes(mlx_inline_array* dst, const mlx_inline_array* a,
                                 const int* axes, int num_axes) {
    BRIDGE_TRY_DST("expand_dims_axes", dst,
        new (dst->buf) array(mlx::core::expand_dims(as_arr(a), std::vector<int>(axes, axes + num_axes))));
}

void mlx_inline_transpose_axes(mlx_inline_array* dst, const mlx_inline_array* a,
                                 const int* axes, int ndim) {
    BRIDGE_TRY_DST("transpose_axes", dst,
        new (dst->buf) array(mlx::core::transpose(
            as_arr(a), std::vector<int>(axes, axes + ndim))));
}

void mlx_inline_swapaxes(mlx_inline_array* dst, const mlx_inline_array* a, int axis1, int axis2) {
    BRIDGE_TRY_DST("swapaxes", dst,
        new (dst->buf) array(mlx::core::swapaxes(as_arr(a), axis1, axis2)));
}

void mlx_inline_cumsum(mlx_inline_array* dst, const mlx_inline_array* a, int axis) {
    BRIDGE_TRY_DST("cumsum", dst,
        new (dst->buf) array(mlx::core::cumsum(as_arr(a), axis)));
}

void mlx_inline_log(mlx_inline_array* dst, const mlx_inline_array* a) {
    BRIDGE_TRY_DST("log", dst,
        new (dst->buf) array(mlx::core::log(as_arr(a))));
}

void mlx_inline_tril(mlx_inline_array* dst, const mlx_inline_array* a, int k) {
    BRIDGE_TRY_DST("tril", dst,
        new (dst->buf) array(mlx::core::tril(as_arr(a), k)));
}

void mlx_inline_index(mlx_inline_array* dst, const mlx_inline_array* a,
                       const mlx_inline_array* indices) {
    // take(a, indices) — flat gather over all elements (no axis specified)
    BRIDGE_TRY_DST("index", dst,
        new (dst->buf) array(mlx::core::take(as_arr(a), as_arr(indices))));
}

void mlx_inline_softmax_precise(mlx_inline_array* dst, const mlx_inline_array* a, int axis) {
    BRIDGE_TRY_DST("softmax_precise", dst,
        new (dst->buf) array(mlx::core::softmax(as_arr(a), axis, /*precise=*/true)));
}

void mlx_inline_sdpa_with_mask(mlx_inline_array* dst,
                                 const mlx_inline_array* q, const mlx_inline_array* k,
                                 const mlx_inline_array* v, float scale,
                                 const mlx_inline_array* mask) {
    BRIDGE_TRY_DST("sdpa_with_mask", dst, {
        auto mask_opt = mask
            ? std::optional<array>(as_arr(mask))
            : std::optional<array>(std::nullopt);
        new (dst->buf) array(bridge_sdpa(
            as_arr(q), as_arr(k), as_arr(v), scale, /*mask_mode=*/"", mask_opt, std::nullopt));
    });
}

void mlx_inline_sdpa_sinks(mlx_inline_array* dst,
                           const mlx_inline_array* q, const mlx_inline_array* k,
                           const mlx_inline_array* v, float scale, const char* mask_mode,
                           const mlx_inline_array* mask, const mlx_inline_array* sinks) {
    BRIDGE_TRY_DST("sdpa_sinks", dst, {
        std::string mode = mask_mode ? mask_mode : "";
        auto mask_opt = mask
            ? std::optional<array>(as_arr(mask))
            : std::optional<array>(std::nullopt);
        new (dst->buf) array(bridge_sdpa(
            as_arr(q), as_arr(k), as_arr(v), scale, mode, mask_opt,
            std::optional<array>(as_arr(sinks))));
    });
}

void mlx_inline_eval_2(mlx_inline_array* a, mlx_inline_array* b) {
    BRIDGE_TRY_VOID("eval_2", {
        // Marshal inputs into the batch vector outside EvalLock so the lock
        // covers only MLX's actual graph evaluation / GPU submission.
        std::vector<array> arrs;
        arrs.reserve(2);
        arrs.push_back(as_arr(a));
        arrs.push_back(as_arr(b));
        {
            EvalLock lock;
            mlx::core::eval(std::move(arrs));
        }
    });
}

void mlx_inline_eval_many(mlx_inline_array** arrays, int count) {
    BRIDGE_TRY_VOID("eval_many", {
        if (count < 0) {
            throw std::invalid_argument("eval_many count must be non-negative");
        }
        if (count == 0) {
            return;
        }
        std::vector<array> arrs;
        arrs.reserve(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) {
            arrs.push_back(as_arr(arrays[i]));
        }
        {
            EvalLock lock;
            mlx::core::eval(std::move(arrs));
        }
    });
}

void mlx_inline_quantized_matmul(mlx_inline_array* dst,
                                   const mlx_inline_array* x, const mlx_inline_array* w,
                                   const mlx_inline_array* scales, const mlx_inline_array* biases,
                                   bool transpose, int group_size, int bits, int mode) {
    BRIDGE_TRY_DST("quantized_matmul", dst, {
        auto biases_opt = biases
            ? std::optional<array>(as_arr(biases))
            : std::optional<array>(std::nullopt);
        new (dst->buf) array(mlx::core::quantized_matmul(
            as_arr(x), as_arr(w), as_arr(scales), biases_opt,
            transpose, group_size, bits, quant_mode_from_int(mode)));
    });
}

void mlx_inline_gather_qmm(mlx_inline_array* dst,
                              const mlx_inline_array* x, const mlx_inline_array* w,
                              const mlx_inline_array* scales, const mlx_inline_array* biases,
                              const mlx_inline_array* lhs_indices, const mlx_inline_array* rhs_indices,
                              bool transpose, int group_size, int bits, bool sorted, int mode) {
    BRIDGE_TRY_DST("gather_qmm", dst, {
        auto biases_opt = biases
            ? std::optional<array>(as_arr(biases))
            : std::optional<array>(std::nullopt);
        auto lhs_opt = lhs_indices
            ? std::optional<array>(as_arr(lhs_indices))
            : std::optional<array>(std::nullopt);
        auto rhs_opt = rhs_indices
            ? std::optional<array>(as_arr(rhs_indices))
            : std::optional<array>(std::nullopt);
        // `global_scale` sits between the mode and `sorted_indices`. It is for
        // two-level quantization, which no checkpoint we read uses, so it stays
        // nullopt. Named rather than positional because a bool binds silently
        // to the wrong slot if the signature shifts again.
        new (dst->buf) array(mlx::core::gather_qmm(
            as_arr(x), as_arr(w), as_arr(scales), biases_opt,
            lhs_opt, rhs_opt,
            transpose, group_size, bits,
            quant_mode_from_int(mode),
            /* global_scale */ std::nullopt,
            /* sorted_indices */ sorted));
    });
}

void mlx_inline_take_axis(mlx_inline_array* dst, const mlx_inline_array* a,
    const mlx_inline_array* indices, int axis) {
    BRIDGE_TRY_DST("take_axis", dst,
        new (dst->buf) array(mlx::core::take(as_arr(a), as_arr(indices), axis)));
}

void mlx_inline_kv_cache_append(mlx_inline_array* dst,
    const mlx_inline_array* cached, const mlx_inline_array* new_kv, int axis) {
    BRIDGE_TRY_DST("kv_cache_append", dst,
        new (dst->buf) array(mlx::core::concatenate({as_arr(cached), as_arr(new_kv)}, axis)));
}

void mlx_inline_async_eval_arr(const mlx_inline_array* a) {
    BRIDGE_TRY_VOID("async_eval_arr", {
        EvalLock lock;
        mlx::core::async_eval({as_arr(a)});
    });
}

// ── Sampling ops ──

void mlx_inline_argmax(mlx_inline_array* dst, const mlx_inline_array* a, int axis) {
    BRIDGE_TRY_DST("argmax", dst,
        new (dst->buf) array(mlx::core::argmax(as_arr(a), axis)));
}

void mlx_inline_argmin(mlx_inline_array* dst, const mlx_inline_array* a, int axis) {
    BRIDGE_TRY_DST("argmin", dst,
        new (dst->buf) array(mlx::core::argmin(as_arr(a), axis)));
}

void mlx_inline_abs(mlx_inline_array* dst, const mlx_inline_array* a) {
    BRIDGE_TRY_DST("abs", dst,
        new (dst->buf) array(mlx::core::abs(as_arr(a))));
}

void mlx_inline_logsumexp(mlx_inline_array* dst, const mlx_inline_array* a, int axis, bool keepdims) {
    BRIDGE_TRY_DST("logsumexp", dst,
        new (dst->buf) array(mlx::core::logsumexp(as_arr(a), axis, keepdims)));
}

void mlx_inline_categorical(mlx_inline_array* dst, const mlx_inline_array* logits, int axis,
                            const mlx_inline_array* key) {
    BRIDGE_TRY_DST("categorical", dst,
        new (dst->buf) array(mlx::core::random::categorical(
            as_arr(logits), axis,
            key ? std::optional<array>(as_arr(key)) : std::nullopt)));
}

// mlx_inline_gdn_metal_step lives in bridge_native.cpp (uses get_gdn_kernel)

void mlx_inline_arange(mlx_inline_array* dst, int n, int dtype) {
    BRIDGE_TRY_DST("arange", dst,
        new (dst->buf) array(mlx::core::arange(0, n, dtype_from_int(dtype))));
}

// Non-zero return = failure. On caught exception the thread-local error slot
// is also set (read via pmetal_runtime_last_error_*) so Rust can surface the
// underlying reason rather than just "load_safetensors returned non-zero".
int mlx_inline_load_safetensors_key(mlx_inline_array* dst, const char* path, const char* key) {
    try {
        auto [arrays, metadata] = mlx::core::load_safetensors(std::string(path));
        auto it = arrays.find(std::string(key));
        if (it == arrays.end()) {
            pmetal_runtime_set_last_error("load_safetensors_key", "key not found");
            return 1;
        }
        new (dst->buf) array(it->second);
        pmetal_runtime_clear_error_internal();
        return 0;
    } catch (const std::exception& e) {
        pmetal_runtime_set_last_error("load_safetensors_key", e.what());
        return 1;
    } catch (...) {
        pmetal_runtime_set_last_error("load_safetensors_key", "unknown C++ exception");
        return 1;
    }
}

// Load ALL tensors from a safetensors file in a single parse.
// Each entry gets a strdup'd key and a placement-new'd array in the caller buffers.
// Returns the number of entries written, or -1 on error (error slot populated).
int mlx_inline_load_safetensors_all(
        const char* path,
        char** key_buf,
        mlx_inline_array* arr_buf,
        int max_entries) {
    int count = 0;
    auto rollback = [&]() noexcept {
        for (int i = 0; i < count; ++i) {
            std::free(key_buf[i]);
            key_buf[i] = nullptr;
            as_arr(&arr_buf[i]).~array();
        }
        count = 0;
    };
    try {
        if (path == nullptr) {
            throw std::invalid_argument("path must not be null");
        }
        if (max_entries < 0) {
            throw std::invalid_argument("max_entries must be non-negative");
        }
        auto [arrays, metadata] = mlx::core::load_safetensors(std::string(path));
        // Truncating would be indistinguishable from a complete load, since the
        // caller only sees a count. Fail instead and let it fall back.
        if (arrays.size() > static_cast<std::size_t>(max_entries)) {
            pmetal_runtime_set_last_error(
                "load_safetensors_all",
                "buffer smaller than the number of tensors in the shard");
            return -1;
        }
        for (auto& [key, arr] : arrays) {
            char* dup = strdup(key.c_str());
            if (dup == nullptr) {
                throw std::bad_alloc();
            }
            try {
                new (arr_buf[count].buf) array(std::move(arr));
            } catch (...) {
                std::free(dup);
                throw;
            }
            key_buf[count] = dup;
            count++;
        }
        pmetal_runtime_clear_error_internal();
        return count;
    } catch (const std::exception& e) {
        rollback();
        pmetal_runtime_set_last_error("load_safetensors_all", e.what());
        return -1;
    } catch (...) {
        rollback();
        pmetal_runtime_set_last_error("load_safetensors_all", "unknown C++ exception");
        return -1;
    }
}

void mlx_inline_from_i32_slice(mlx_inline_array* dst, const int32_t* data, int len) {
    BRIDGE_TRY_DST("from_i32_slice", dst,
        new (dst->buf) array(data, {len}, mlx::core::int32));
}

void mlx_inline_detach(mlx_inline_array* a) {
    BRIDGE_TRY_VOID("detach", {
        EvalLock lock;
        as_arr(a).detach();
    });
}

int mlx_inline_metal_buffer_info(
    const mlx_inline_array* a,
    void** out_mtl_buffer,
    void** out_host_ptr,
    size_t* out_offset_bytes,
    size_t* out_nbytes) {
    if (!a || !out_mtl_buffer || !out_host_ptr || !out_offset_bytes || !out_nbytes) {
        return -1;
    }
    *out_mtl_buffer = nullptr;
    *out_host_ptr = nullptr;
    *out_offset_bytes = 0;
    *out_nbytes = 0;
    int status = -1;
    BRIDGE_GUARD("metal_buffer_info", {
        const array& arr = as_arr(a);
        if (arr.is_available() && arr.flags().row_contiguous) {
            auto buf = arr.buffer();
            void* raw = buf.raw_ptr();
            if (raw) {
                *out_mtl_buffer = mlx::core::metal::is_available() ? buf.ptr() : nullptr;
                *out_host_ptr = raw;
                *out_offset_bytes = static_cast<size_t>(std::max<int64_t>(0, arr.offset()));
                *out_nbytes = arr.nbytes();
                status = 0;
            }
        }
    });
    return status;
}

// ── Metal memory instrumentation ──

size_t mlx_inline_get_active_memory(void) {
    size_t bytes = 0;
    BRIDGE_GUARD("get_active_memory", bytes = mlx::core::get_active_memory());
    return bytes;
}

size_t mlx_inline_get_cache_memory(void) {
    size_t bytes = 0;
    BRIDGE_GUARD("get_cache_memory", bytes = mlx::core::get_cache_memory());
    return bytes;
}

size_t mlx_inline_get_peak_memory(void) {
    size_t bytes = 0;
    BRIDGE_GUARD("get_peak_memory", bytes = mlx::core::get_peak_memory());
    return bytes;
}

void mlx_inline_reset_peak_memory(void) {
    BRIDGE_GUARD("reset_peak_memory", mlx::core::reset_peak_memory());
}

size_t mlx_inline_get_memory_limit(void) {
    size_t bytes = 0;
    BRIDGE_GUARD("get_memory_limit", bytes = mlx::core::get_memory_limit());
    return bytes;
}

// Returns the previous limit.
size_t mlx_inline_set_memory_limit(size_t limit) {
    size_t previous = 0;
    BRIDGE_GUARD("set_memory_limit", previous = mlx::core::set_memory_limit(limit));
    return previous;
}

// Returns the previous limit.
size_t mlx_inline_default_cache_limit(void) {
    return mlx_inline_get_max_recommended_size() / 10;
}

size_t mlx_inline_set_cache_limit(size_t limit) {
    g_cache_limit_settled.store(true, std::memory_order_release);
    size_t previous = 0;
    BRIDGE_GUARD("set_cache_limit", {
        previous = mlx::core::set_cache_limit(limit);
        g_cache_limit.store(limit, std::memory_order_release);
    });
    return previous;
}

size_t mlx_inline_get_cache_limit(void) {
    bridge_settle_cache_limit();
    return g_cache_limit.load(std::memory_order_acquire);
}

// The GPU's description as a flat JSON object (string and unsigned-integer
// values), written to `buf` when it fits; returns its length without the
// terminating NUL, or 0 on failure. A caller whose buffer was too small sees
// a length >= `cap` and tries again with a larger one.
size_t mlx_inline_device_info_json(char* buf, size_t cap) {
    std::string json;
    BRIDGE_GUARD("device_info", {
        json = "{";
        bool first = true;
        for (const auto& [key, value] : mlx::core::gpu::device_info()) {
            auto quote = [](const std::string& s) {
                std::string out = "\"";
                for (unsigned char c : s) {
                    if (c == '"' || c == '\\') {
                        out += '\\';
                        out += static_cast<char>(c);
                    } else if (c < 0x20) {
                        char esc[8];
                        std::snprintf(esc, sizeof(esc), "\\u%04x", c);
                        out += esc;
                    } else {
                        out += static_cast<char>(c);
                    }
                }
                return out + "\"";
            };
            if (!first) {
                json += ",";
            }
            first = false;
            json += quote(key) + ":";
            if (const auto* s = std::get_if<std::string>(&value)) {
                json += quote(*s);
            } else {
                json += std::to_string(std::get<size_t>(value));
            }
        }
        json += "}";
    });
    if (json.size() < cap && buf != nullptr) {
        std::memcpy(buf, json.c_str(), json.size() + 1);
    }
    return json.size() > 2 ? json.size() : 0;
}

bool mlx_inline_is_nax_available(void) {
#if defined(MLX_USE_METAL) && !MLX_USE_METAL
    return false;
#else
    namespace mx = mlx::core;
    try {
        return mx::metal::is_available() &&
               mx::default_device().type == mx::Device::gpu &&
               mx::metal::is_nax_available();
    } catch (...) {
        return false;
    }
#endif
}

} // extern "C"
