// Training operations, autograd, and model-migration helper ops.
// Extracted from bridge.cpp for maintainability.

#include "bridge_internal.h"
#include "mlx/io/load.h"
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <fcntl.h>
#include <memory>
#include <numeric>
#include <unistd.h>

namespace {

namespace mx = mlx::core;

mx::array codebook_dequant_ops(
    const mx::array& packed,
    const mx::array& absmax,
    const mx::array& table,
    int group_size,
    mx::Dtype dt) {
    const int out = packed.shape(0);
    const int inp = packed.shape(1) * 8;
    const int groups = inp / group_size;
    const int code_groups = inp / 32;
    auto ones = mx::ones({out, code_groups}, mx::bfloat16);
    auto zeros = mx::zeros({out, code_groups}, mx::bfloat16);
    auto codes = mx::dequantize(packed, ones, zeros, 32, 4);
    auto idx = mx::astype(codes, mx::uint32);
    auto gathered = mx::take(mx::astype(table, dt), idx, 0);
    auto scaled = mx::multiply(
        mx::reshape(gathered, {out, groups, group_size}),
        mx::expand_dims(mx::astype(absmax, dt), -1));
    return mx::reshape(scaled, {out, inp});
}

}  // namespace

extern "C" {

// ── Training ops: random ─────────────────────────────────────────────────────

void mlx_inline_random_normal(mlx_inline_array* dst, const int* shape, int ndim, int dtype,
                              const mlx_inline_array* key) {
    BRIDGE_TRY_DST("random_normal", dst,
        new (dst->buf) array(mlx::core::random::normal(
        {shape, shape + ndim}, dtype_from_int(dtype),
        key ? std::optional<array>(as_arr(key)) : std::nullopt)));
}

void mlx_inline_random_uniform(mlx_inline_array* dst, const int* shape, int ndim, int dtype,
                               const mlx_inline_array* key) {
    BRIDGE_TRY_DST("random_uniform", dst,
        new (dst->buf) array(mlx::core::random::uniform(
        {shape, shape + ndim}, dtype_from_int(dtype),
        key ? std::optional<array>(as_arr(key)) : std::nullopt)));
}

void mlx_inline_random_bernoulli(mlx_inline_array* dst, const mlx_inline_array* p, const int* shape, int ndim) {
    BRIDGE_TRY_DST("random_bernoulli", dst,
        new (dst->buf) array(mlx::core::random::bernoulli(
        as_arr(p), {shape, shape + ndim})));
}

void mlx_inline_random_seed(uint64_t seed) {
    BRIDGE_GUARD("random_seed", mlx::core::random::seed(seed));
}

void mlx_inline_random_key(mlx_inline_array* dst, uint64_t seed) {
    BRIDGE_TRY_DST("random_key", dst,
        new (dst->buf) array(mlx::core::random::key(seed)));
}

void mlx_inline_random_randint(mlx_inline_array* dst, int low, int high, const int* shape, int ndim, int dtype,
                               const mlx_inline_array* key) {
    BRIDGE_TRY_DST("random_randint", dst,
        new (dst->buf) array(mlx::core::random::randint(
        low, high, {shape, shape + ndim}, dtype_from_int(dtype),
        key ? std::optional<array>(as_arr(key)) : std::nullopt)));
}

// ── Training ops: math ───────────────────────────────────────────────────────

void mlx_inline_mean_axis(mlx_inline_array* dst, const mlx_inline_array* a, int axis, bool keepdims) {
    BRIDGE_TRY_DST("mean_axis", dst,
        new (dst->buf) array(mlx::core::mean(as_arr(a), axis, keepdims)));
}

void mlx_inline_mean_all(mlx_inline_array* dst, const mlx_inline_array* a) {
    BRIDGE_TRY_DST("mean_all", dst,
        new (dst->buf) array(mlx::core::mean(as_arr(a))));
}

void mlx_inline_pow(mlx_inline_array* dst, const mlx_inline_array* a, const mlx_inline_array* b) {
    BRIDGE_TRY_DST("pow", dst,
        new (dst->buf) array(mlx::core::power(as_arr(a), as_arr(b))));
}

void mlx_inline_reciprocal(mlx_inline_array* dst, const mlx_inline_array* a) {
    BRIDGE_TRY_DST("reciprocal", dst,
        new (dst->buf) array(mlx::core::reciprocal(as_arr(a))));
}

void mlx_inline_sin(mlx_inline_array* dst, const mlx_inline_array* a) {
    BRIDGE_TRY_DST("sin", dst,
        new (dst->buf) array(mlx::core::sin(as_arr(a))));
}

void mlx_inline_cos(mlx_inline_array* dst, const mlx_inline_array* a) {
    BRIDGE_TRY_DST("cos", dst,
        new (dst->buf) array(mlx::core::cos(as_arr(a))));
}

void mlx_inline_clip(mlx_inline_array* dst, const mlx_inline_array* a,
                     const mlx_inline_array* lo, const mlx_inline_array* hi) {
    BRIDGE_TRY_DST("clip", dst, {
        auto low_opt  = lo ? std::optional<array>(as_arr(lo)) : std::nullopt;
        auto high_opt = hi ? std::optional<array>(as_arr(hi)) : std::nullopt;
        new (dst->buf) array(mlx::core::clip(as_arr(a), low_opt, high_opt));
    });
}

void mlx_inline_log_softmax(mlx_inline_array* dst, const mlx_inline_array* a, int axis) {
    // log_softmax(x) = x - logsumexp(x, axis, keepdims=true)
    BRIDGE_TRY_DST("log_softmax", dst, {
        const auto& x = as_arr(a);
        auto lse = mlx::core::logsumexp(x, axis, true);
        new (dst->buf) array(mlx::core::subtract(x, lse));
    });
}

void mlx_inline_cross_entropy(mlx_inline_array* dst, const mlx_inline_array* logits,
                               const mlx_inline_array* targets, int axis) {
    BRIDGE_TRY_DST("cross_entropy", dst, {
        // cross_entropy = -sum(targets * log_softmax(logits), axis=axis)
                const auto& l = as_arr(logits);
                auto lse      = mlx::core::logsumexp(l, axis, true);
                auto log_probs = mlx::core::subtract(l, lse);
                new (dst->buf) array(mlx::core::negative(
                    mlx::core::sum(mlx::core::multiply(as_arr(targets), log_probs), axis, false)));
    });
}

void mlx_inline_cross_entropy_sparse(mlx_inline_array* dst, const mlx_inline_array* logits,
                                      const mlx_inline_array* indices, int axis) {
    BRIDGE_TRY_DST("cross_entropy_sparse", dst, {
        // NLL = logsumexp(logits, axis) - take_along_axis(logits, indices, axis)
        // Output shape == logits.shape with `axis` removed.
        const auto& l = as_arr(logits);
        const auto& idx = as_arr(indices);
        auto idx_exp = mlx::core::expand_dims(idx, axis);
        auto gathered = mlx::core::take_along_axis(l, idx_exp, axis);
        auto score = mlx::core::squeeze(gathered, axis);
        auto lse = mlx::core::logsumexp(l, axis, false);
        new (dst->buf) array(mlx::core::subtract(lse, score));
    });
}

void mlx_inline_square(mlx_inline_array* dst, const mlx_inline_array* a) {
    BRIDGE_TRY_DST("square", dst,
        new (dst->buf) array(mlx::core::square(as_arr(a))));
}

// ── Training ops: creation ───────────────────────────────────────────────────

void mlx_inline_full(mlx_inline_array* dst, const int* shape, int ndim, float val, int dtype) {
    BRIDGE_TRY_DST("full", dst, {
        new (dst->buf) array(mlx::core::full(
                    {shape, shape + ndim}, val, dtype_from_int(dtype)));
    });
}

void mlx_inline_eye(mlx_inline_array* dst, int n, int dtype) {
    BRIDGE_TRY_DST("eye", dst, {
        // eye(n, m=n, k=0, dtype)
                new (dst->buf) array(mlx::core::eye(n, n, 0, dtype_from_int(dtype)));
    });
}

void mlx_inline_tri(mlx_inline_array* dst, int n, int m, int k, int dtype) {
    BRIDGE_TRY_DST("tri", dst,
        new (dst->buf) array(mlx::core::tri(n, m, k, dtype_from_int(dtype))));
}

// ── Training ops: shape ──────────────────────────────────────────────────────

void mlx_inline_broadcast_to(mlx_inline_array* dst, const mlx_inline_array* a,
                              const int* shape, int ndim) {
    BRIDGE_TRY_DST("broadcast_to", dst, {
        new (dst->buf) array(mlx::core::broadcast_to(
                    as_arr(a), {shape, shape + ndim}));
    });
}

void mlx_inline_flatten(mlx_inline_array* dst, const mlx_inline_array* a,
                        int start_axis, int end_axis) {
    BRIDGE_TRY_DST("flatten", dst,
        new (dst->buf) array(mlx::core::flatten(as_arr(a), start_axis, end_axis)));
}

// ── Training ops: sort/reduction ─────────────────────────────────────────────

void mlx_inline_argsort(mlx_inline_array* dst, const mlx_inline_array* a, int axis) {
    BRIDGE_TRY_DST("argsort", dst,
        new (dst->buf) array(mlx::core::argsort(as_arr(a), axis)));
}

void mlx_inline_sum_all(mlx_inline_array* dst, const mlx_inline_array* a) {
    BRIDGE_TRY_DST("sum_all", dst,
        new (dst->buf) array(mlx::core::sum(as_arr(a))));
}

void mlx_inline_max_axis(mlx_inline_array* dst, const mlx_inline_array* a, int axis, bool keepdims) {
    BRIDGE_TRY_DST("max_axis", dst,
        new (dst->buf) array(mlx::core::max(as_arr(a), axis, keepdims)));
}

void mlx_inline_min_axis(mlx_inline_array* dst, const mlx_inline_array* a, int axis, bool keepdims) {
    BRIDGE_TRY_DST("min_axis", dst,
        new (dst->buf) array(mlx::core::min(as_arr(a), axis, keepdims)));
}

void mlx_inline_minimum(mlx_inline_array* dst, const mlx_inline_array* a, const mlx_inline_array* b) {
    BRIDGE_TRY_DST("minimum", dst,
        new (dst->buf) array(mlx::core::minimum(as_arr(a), as_arr(b))));
}

// ── Training ops: activation ─────────────────────────────────────────────────

// `max(x, 0)` with the zero in the input's dtype: an f32 zero would promote a
// bf16 or f16 input to f32.
void mlx_inline_relu(mlx_inline_array* dst, const mlx_inline_array* a) {
    BRIDGE_TRY_DST("relu", dst, {
        const auto& x = as_arr(a);
        new (dst->buf) array(mlx::core::maximum(x, array(0.0f, x.dtype())));
    });
}

// Exact GELU, `x·Φ(x) = 0.5·x·(1 + erf(x/√2))`: MLX's `nn.gelu`, PyTorch's
// `nn.GELU()` and HuggingFace's `ACT2FN["gelu"]`.
void mlx_inline_gelu(mlx_inline_array* dst, const mlx_inline_array* a) {
    BRIDGE_TRY_DST("gelu", dst, {
        using namespace mlx::core;
        new (dst->buf) array(gelu_family(as_arr(a), [](const array& x, auto c) {
            return multiply(
                multiply(c(0.5f), x),
                add(c(1.0f), erf(multiply(x, c(static_cast<float>(M_SQRT1_2))))));
        }));
    });
}

// Tanh approximation, `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`: MLX's
// `nn.gelu_approx`, PyTorch's `GELU(approximate="tanh")`.
void mlx_inline_gelu_tanh(mlx_inline_array* dst, const mlx_inline_array* a) {
    BRIDGE_TRY_DST("gelu_tanh", dst, {
        using namespace mlx::core;
        new (dst->buf) array(gelu_family(as_arr(a), [](const array& x, auto c) {
            const auto x3 = multiply(multiply(x, x), x);
            const auto inner = add(x, multiply(c(0.044715f), x3));
            const auto t = tanh(multiply(c(0.7978846f), inner));
            return multiply(multiply(c(0.5f), x), add(c(1.0f), t));
        }));
    });
}

// Sigmoid approximation, `x·σ(1.702·x)`: MLX's `nn.gelu_fast_approx`,
// HuggingFace's `ACT2FN["quick_gelu"]`.
void mlx_inline_gelu_fast_approx(mlx_inline_array* dst, const mlx_inline_array* a) {
    BRIDGE_TRY_DST("gelu_fast_approx", dst, {
        using namespace mlx::core;
        new (dst->buf) array(gelu_family(as_arr(a), [](const array& x, auto c) {
            return multiply(x, sigmoid(multiply(c(1.702f), x)));
        }));
    });
}

// Gauss error function. The primitive behind *exact* GELU
// (`0.5·x·(1 + erf(x/√2))`), which is what HuggingFace's `ACT2FN["gelu"]`
// computes — see `compat::nn::gelu_erf`.
void mlx_inline_erf(mlx_inline_array* dst, const mlx_inline_array* a) {
    BRIDGE_TRY_DST("erf", dst,
        new (dst->buf) array(mlx::core::erf(as_arr(a))));
}

// ── Training ops: comparison ─────────────────────────────────────────────────

void mlx_inline_equal(mlx_inline_array* dst, const mlx_inline_array* a, const mlx_inline_array* b) {
    BRIDGE_TRY_DST("equal", dst,
        new (dst->buf) array(mlx::core::equal(as_arr(a), as_arr(b))));
}

void mlx_inline_not_equal(mlx_inline_array* dst, const mlx_inline_array* a, const mlx_inline_array* b) {
    BRIDGE_TRY_DST("not_equal", dst,
        new (dst->buf) array(mlx::core::not_equal(as_arr(a), as_arr(b))));
}

void mlx_inline_greater(mlx_inline_array* dst, const mlx_inline_array* a, const mlx_inline_array* b) {
    BRIDGE_TRY_DST("greater", dst,
        new (dst->buf) array(mlx::core::greater(as_arr(a), as_arr(b))));
}

void mlx_inline_less(mlx_inline_array* dst, const mlx_inline_array* a, const mlx_inline_array* b) {
    BRIDGE_TRY_DST("less", dst,
        new (dst->buf) array(mlx::core::less(as_arr(a), as_arr(b))));
}

void mlx_inline_greater_equal(mlx_inline_array* dst, const mlx_inline_array* a, const mlx_inline_array* b) {
    BRIDGE_TRY_DST("greater_equal", dst,
        new (dst->buf) array(mlx::core::greater_equal(as_arr(a), as_arr(b))));
}

void mlx_inline_less_equal(mlx_inline_array* dst, const mlx_inline_array* a, const mlx_inline_array* b) {
    BRIDGE_TRY_DST("less_equal", dst,
        new (dst->buf) array(mlx::core::less_equal(as_arr(a), as_arr(b))));
}

// ── Training ops: serialization ──────────────────────────────────────────────

extern "C++" {
namespace {

// A file writer over a POSIX descriptor, so the bytes can be forced to disk
// before the file is renamed into place. MLX's own `FileWriter` keeps its
// descriptor private.
class SyncedFileWriter : public mlx::core::io::Writer {
public:
    explicit SyncedFileWriter(const std::string& path)
        : label_(path), fd_(::open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644)) {
        if (fd_ < 0) {
            throw std::runtime_error(
                "unable to open " + label_ + " for writing: " + std::strerror(errno));
        }
    }
    ~SyncedFileWriter() override {
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }
    SyncedFileWriter(const SyncedFileWriter&) = delete;
    SyncedFileWriter& operator=(const SyncedFileWriter&) = delete;

    bool is_open() const override { return fd_ >= 0; }
    bool good() const override { return fd_ >= 0; }
    size_t tell() override { return static_cast<size_t>(::lseek(fd_, 0, SEEK_CUR)); }
    void seek(int64_t off, std::ios_base::seekdir way = std::ios_base::beg) override {
        ::lseek(fd_, off, way == std::ios_base::beg ? SEEK_SET : SEEK_CUR);
    }
    void write(const char* data, size_t n) override {
        while (n != 0) {
            const ssize_t m = ::write(fd_, data, std::min(n, static_cast<size_t>(INT32_MAX)));
            if (m < 0 && errno == EINTR) {
                continue;
            }
            if (m <= 0) {
                throw std::runtime_error(
                    "unable to write " + std::to_string(n) + " bytes to " + label_ + ": "
                    + std::strerror(errno));
            }
            data += m;
            n -= static_cast<size_t>(m);
        }
    }
    std::string label() const override { return "file " + label_; }

    // On macOS plain fsync leaves the data in the drive's cache;
    // F_FULLFSYNC is what makes it durable.
    void sync() {
#ifdef F_FULLFSYNC
        if (::fcntl(fd_, F_FULLFSYNC) == 0) {
            return;
        }
#endif
        if (::fsync(fd_) != 0) {
            throw std::runtime_error("unable to sync " + label_ + ": " + std::strerror(errno));
        }
    }

private:
    std::string label_;
    int fd_;
};

}  // namespace
}  // extern "C++"

// Writes to `<path>.partial`, syncs it, and renames it over `path`, so a
// crash or a full disk leaves the previous file intact instead of a torn one.
// `path` is used as given: MLX's own path overload appends ".safetensors" to
// a name without it, which sent `x.tmp` to `x.tmp.safetensors`.
void mlx_inline_save_safetensors(const char* path, const char** keys,
                                  const mlx_inline_array* const* arrays, int count) {
    BRIDGE_TRY_VOID("save_safetensors", {
        std::unordered_map<std::string, array> map;
        map.reserve(count);
        for (int i = 0; i < count; i++) {
            if (!map.emplace(std::string(keys[i]), as_arr(arrays[i])).second) {
                throw std::invalid_argument(
                    std::string("duplicate tensor name: ") + keys[i]);
            }
        }
        static std::atomic<uint64_t> save_seq{0};
        const std::string final_path(path);
        const uint64_t seq = save_seq.fetch_add(1, std::memory_order_relaxed);
        const std::string partial_path = final_path + ".partial."
            + std::to_string(static_cast<unsigned long long>(::getpid())) + "."
            + std::to_string(static_cast<unsigned long long>(seq));
        try {
            {
                auto writer = std::make_shared<SyncedFileWriter>(partial_path);
                mlx::core::save_safetensors(writer, std::move(map));
                writer->sync();
            }
            if (std::rename(partial_path.c_str(), final_path.c_str()) != 0) {
                throw std::runtime_error(
                    "unable to move " + partial_path + " to " + final_path + ": "
                    + std::strerror(errno));
            }
        } catch (...) {
            std::remove(partial_path.c_str());
            throw;
        }
    });
}

// ── Training ops: quantize ───────────────────────────────────────────────────

void mlx_inline_quantize(mlx_inline_array* dst_w, mlx_inline_array* dst_scales,
                          mlx_inline_array* dst_biases,
                          const mlx_inline_array* a, int group_size, int bits) {
    // Multi-output: BRIDGE_TRY_DST targets a single dst, so use manual try/catch
    // and placement-new scalar-zero sentinels into all three slots on failure
    // so Rust drops never call ~array() on uninit memory.
    try {
        auto result = mlx::core::quantize(as_arr(a), group_size, bits);
        new (dst_w->buf)      array(std::move(result[0]));
        new (dst_scales->buf) array(std::move(result[1]));
        new (dst_biases->buf) array(std::move(result[2]));
        pmetal_runtime_clear_error_internal();
    } catch (const std::exception& e) {
        pmetal_runtime_set_last_error("quantize", e.what());
        bridge_placeholders(dst_w, dst_scales, dst_biases);
    } catch (...) {
        pmetal_runtime_set_last_error("quantize", "unknown C++ exception");
        bridge_placeholders(dst_w, dst_scales, dst_biases);
    }
}

void mlx_inline_quantize_mode(mlx_inline_array* dst_w, mlx_inline_array* dst_scales,
                               const mlx_inline_array* a, int group_size, int bits, int mode) {
    // Multi-output op for MLX floating-point quantization modes such as mxfp8.
    try {
        auto result = mlx::core::quantize(as_arr(a), group_size, bits, quant_mode_from_int(mode));
        new (dst_w->buf)      array(std::move(result[0]));
        new (dst_scales->buf) array(std::move(result[1]));
        pmetal_runtime_clear_error_internal();
    } catch (const std::exception& e) {
        pmetal_runtime_set_last_error("quantize_mode", e.what());
        bridge_placeholders(dst_w, dst_scales);
    } catch (...) {
        pmetal_runtime_set_last_error("quantize_mode", "unknown C++ exception");
        bridge_placeholders(dst_w, dst_scales);
    }
}

// ── Training ops: multi-axis sum/mean ────────────────────────────────────────

void mlx_inline_sum_axes(mlx_inline_array* dst, const mlx_inline_array* a,
                          const int* axes, int num_axes, bool keepdims) {
    BRIDGE_TRY_DST("sum_axes", dst,
        new (dst->buf) array(mlx::core::sum(
        as_arr(a), {axes, axes + num_axes}, keepdims)));
}

void mlx_inline_mean_axes(mlx_inline_array* dst, const mlx_inline_array* a,
                           const int* axes, int num_axes, bool keepdims) {
    BRIDGE_TRY_DST("mean_axes", dst,
        new (dst->buf) array(mlx::core::mean(
        as_arr(a), {axes, axes + num_axes}, keepdims)));
}

// ── Training ops: misc ───────────────────────────────────────────────────────

size_t mlx_inline_size(const mlx_inline_array* a) {
    return as_arr(a).size();
}

size_t mlx_inline_nbytes(const mlx_inline_array* a) {
    return as_arr(a).nbytes();
}

// Pointer to `size()` row-major elements of `a`, evaluated. A strided view is
// materialized first (see `make_row_contiguous_for_read`), so the pointer is
// valid for a flat read of the logical array for as long as `a` lives.
// Returns -1 with a null pointer, and the error on the channel, on failure;
// an empty array yields a null pointer and 0. A success leaves the channel
// alone, like `BRIDGE_GUARD`: this is a readback, often issued between an op
// and its error check.
int mlx_inline_data_ptr(const mlx_inline_array* a, const void** out_ptr) {
    *out_ptr = nullptr;
    int rc = -1;
    BRIDGE_GUARD("data_ptr", {
        // MLX arrays are internally mutable: eval and the layout swap act on
        // the shared array desc, not on the handle Rust holds.
        array& x = const_cast<array&>(as_arr(a));
        make_row_contiguous_for_read(x);
        if (x.size() > 0) {
            *out_ptr = x.data<void>();
        }
        rc = 0;
    });
    return rc;
}

uintptr_t mlx_inline_array_id(const mlx_inline_array* a) {
    // array::id() returns `uintptr_t(array_desc_.get())` — stable for the
    // lifetime of the underlying ArrayDesc, valid on lazy (unevaluated)
    // arrays. Used as a cheap identity for change-detection caches.
    return as_arr(a).id();
}

void mlx_inline_stop_gradient(mlx_inline_array* dst, const mlx_inline_array* a) {
    BRIDGE_TRY_DST("stop_gradient", dst,
        new (dst->buf) array(mlx::core::stop_gradient(as_arr(a))));
}

void mlx_inline_tri_inv(mlx_inline_array* dst, const mlx_inline_array* a, bool upper, bool use_cpu) {
    // tri_inv has no VJP in MLX — used in WY factorization as a fixed preconditioner.
    // use_cpu=true routes execution to the CPU device (StreamOrDevice::cpu()).
    BRIDGE_TRY_DST("tri_inv", dst, {
        mlx::core::StreamOrDevice stream = use_cpu
            ? mlx::core::StreamOrDevice{mlx::core::Device(mlx::core::Device::cpu)}
            : mlx::core::StreamOrDevice{};
        new (dst->buf) array(mlx::core::linalg::tri_inv(as_arr(a), upper, stream));
    });
}

void mlx_inline_svd(
    mlx_inline_array* dst_u,
    mlx_inline_array* dst_s,
    mlx_inline_array* dst_vt,
    const mlx_inline_array* a)
{
    // SVD always runs on CPU (GPU SVD not available in MLX).
    // Returns economy / thin SVD: U[m,k], S[k], Vt[k,n] where k=min(m,n).
    // Multi-output: manual try/catch with sentinel-zero on failure.
    try {
        mlx::core::StreamOrDevice cpu_stream{mlx::core::Device(mlx::core::Device::cpu)};
        auto result = mlx::core::linalg::svd(as_arr(a), /* compute_uv */ true, cpu_stream);
        new (dst_u->buf)  array(result[0]);
        new (dst_s->buf)  array(result[1]);
        new (dst_vt->buf) array(result[2]);
        pmetal_runtime_clear_error_internal();
    } catch (const std::exception& e) {
        pmetal_runtime_set_last_error("svd", e.what());
        bridge_placeholders(dst_u, dst_s, dst_vt);
    } catch (...) {
        pmetal_runtime_set_last_error("svd", "unknown C++ exception");
        bridge_placeholders(dst_u, dst_s, dst_vt);
    }
}

void mlx_inline_qr(
    mlx_inline_array* dst_q,
    mlx_inline_array* dst_r,
    const mlx_inline_array* a)
{
    // Reduced QR, always on the CPU stream (no GPU QR in MLX): for `a` of
    // `[m, n]`, Q is `[m, k]` and R `[k, n]` with `k = min(m, n)`.
    try {
        mlx::core::StreamOrDevice cpu_stream{mlx::core::Device(mlx::core::Device::cpu)};
        auto result = mlx::core::linalg::qr(as_arr(a), cpu_stream);
        new (dst_q->buf) array(result.first);
        new (dst_r->buf) array(result.second);
        pmetal_runtime_clear_error_internal();
    } catch (const std::exception& e) {
        pmetal_runtime_set_last_error("qr", e.what());
        bridge_placeholders(dst_q, dst_r);
    } catch (...) {
        pmetal_runtime_set_last_error("qr", "unknown C++ exception");
        bridge_placeholders(dst_q, dst_r);
    }
}

// ── Autograd: value_and_grad ─────────────────────────────────────────────────
//
// Callback-based autograd bridge. The Rust caller provides a function pointer
// that builds the MLX computation graph through InlineArray ops (the forward
// pass). MLX traces this graph and differentiates it w.r.t. the first
// n_params inputs.
//
// forward_fn signature (called from C++):
//   - all_arrays[0..n_params-1]   — parameters being differentiated
//   - all_arrays[n_params..n_total-1] — additional non-differentiated inputs
//   - loss_out                    — write the scalar loss here
//
// Returns: loss → loss_out, gradients → grads_out[0..n_params-1]
// (mlx_rust_forward_fn typedef is declared in bridge.h)

void mlx_inline_value_and_grad(
    mlx_rust_forward_fn forward_fn,
    void* ctx,
    const mlx_inline_array* const* all_arrays,
    int n_params,
    int n_total,
    mlx_inline_array* loss_out,
    mlx_inline_array** grads_out
) {
    // Everything that can throw (bounds checks, vector allocations, MLX trace)
    // lives inside the try block so no C++ exception can unwind into Rust.
    try {
        if (forward_fn == nullptr) {
            throw std::invalid_argument("forward_fn must not be null");
        }
        if (n_params < 0 || n_total < 0 || n_params > n_total) {
            throw std::invalid_argument(
                "invalid value_and_grad counts: require 0 <= n_params <= n_total");
        }

        // Snapshot input arrays (they will be moved into the lambda capture).
        std::vector<array> inputs;
        inputs.reserve(static_cast<size_t>(n_total));
        for (int i = 0; i < n_total; i++) {
            inputs.push_back(as_arr(all_arrays[i]));
        }

        // C++ closure that calls back into Rust to build the forward graph.
        // The lambda takes a std::vector<array> (MLX convention) and returns one.
        auto cpp_forward = [&](std::vector<array> args) -> std::vector<array> {
            // Wrap each array in a temporary InlineArray so Rust can read them.
            CallbackInputs in(args);

            // The callback placement-news the loss on success, so the slot is
            // left uninitialised (an initialised one would leak when overwritten).
            mlx_inline_array loss_buf;
            if (forward_fn(in.data(), in.size(), &loss_buf, ctx) != 0) {
                throw RustCallbackPanicked();
            }
            array result = as_arr(&loss_buf);
            as_arr(&loss_buf).~array();
            return {std::move(result)};
        };

        // argnums: differentiate w.r.t. the first n_params inputs.
        std::vector<int> argnums(static_cast<size_t>(n_params));
        std::iota(argnums.begin(), argnums.end(), 0);

        // The forward and the backward graph are both built inside this call
        // (a checkpoint's recomputed forward included), so attention built in
        // either sees the trace (see `bridge_sdpa`).
        RuntimeGradScope grad_scope;
        auto vg_fn = mlx::core::value_and_grad(
            std::function<std::vector<array>(std::vector<array>)>(cpp_forward),
            argnums);
        auto result = vg_fn(inputs);
        auto& values = result.first;
        auto& grads = result.second;

        new (loss_out->buf) array(std::move(values[0]));
        for (int i = 0; i < n_params; i++) {
            new (grads_out[i]->buf) array(std::move(grads[i]));
        }
        pmetal_runtime_clear_error_internal();
    } catch (const std::exception& e) {
        pmetal_runtime_set_last_error("value_and_grad", e.what());
        // Return scalar NaN loss and placeholder gradients so the training loop detects failure.
        bridge_nan_placeholder(loss_out);
        for (int i = 0; i < n_params; i++) {
            bridge_placeholder(grads_out[i]);
        }
    } catch (...) {
        pmetal_runtime_set_last_error("value_and_grad", "unknown C++ exception");
        bridge_nan_placeholder(loss_out);
        for (int i = 0; i < n_params; i++) {
            bridge_placeholder(grads_out[i]);
        }
    }
}

// ── FFT ops ──────────────────────────────────────────────────────────────────

void mlx_inline_rfft(mlx_inline_array* dst, const mlx_inline_array* a, int n_fft, int axis) {
    BRIDGE_TRY_DST("rfft", dst, {
        const auto& x = as_arr(a);
                if (n_fft < 0) {
                    new (dst->buf) array(mlx::core::fft::rfft(x, axis));
                } else {
                    new (dst->buf) array(mlx::core::fft::rfft(x, n_fft, axis));
                };
    });
}

void mlx_inline_irfft(mlx_inline_array* dst, const mlx_inline_array* a, int n_fft, int axis) {
    BRIDGE_TRY_DST("irfft", dst, {
        const auto& x = as_arr(a);
                if (n_fft < 0) {
                    new (dst->buf) array(mlx::core::fft::irfft(x, axis));
                } else {
                    new (dst->buf) array(mlx::core::fft::irfft(x, n_fft, axis));
                };
    });
}

// ── leaky_relu ────────────────────────────────────────────────────────────────

// `x` where positive, `neg_slope * x` elsewhere, as `torch.nn.LeakyReLU`.
// (`max(x, slope * x)` is that only for a slope of at most 1.) The constants
// take the input's dtype, which the output keeps.
void mlx_inline_leaky_relu(mlx_inline_array* dst, const mlx_inline_array* a, float neg_slope) {
    BRIDGE_TRY_DST("leaky_relu", dst, {
        const auto& x = as_arr(a);
        new (dst->buf) array(mlx::core::where(
            mlx::core::greater(x, array(0.0f, x.dtype())),
            x,
            mlx::core::multiply(x, array(neg_slope, x.dtype()))));
    });
}

// ── squeeze all size-1 axes ────────────────────────────────────────────────────

void mlx_inline_squeeze_all(mlx_inline_array* dst, const mlx_inline_array* a) {
    BRIDGE_TRY_DST("squeeze_all", dst, {
        const auto& x = as_arr(a);
                std::vector<int> axes;
                for (int i = 0; i < (int)x.ndim(); ++i) {
                    if (x.shape(i) == 1) axes.push_back(i);
                }
                if (axes.empty()) {
                    new (dst->buf) array(x);
                } else {
                    new (dst->buf) array(mlx::core::squeeze(x, axes));
                };
    });
}

// ── pad ───────────────────────────────────────────────────────────────────────

void mlx_inline_pad(mlx_inline_array* dst, const mlx_inline_array* a,
                    const int* pad_widths, int ndim, float fill_value,
                    const char* mode) {
    BRIDGE_TRY_DST("pad", dst, {
        const auto& x = as_arr(a);
                std::vector<std::pair<int,int>> pw(ndim);
                for (int i = 0; i < ndim; ++i) {
                    pw[i] = { pad_widths[2*i], pad_widths[2*i+1] };
                }
                new (dst->buf) array(mlx::core::pad(x, pw, array(fill_value), std::string(mode)));
    });
}

// ── Missing ops for pmetal-models migration ───────────────────────────────────

void mlx_inline_rsqrt(mlx_inline_array* dst, const mlx_inline_array* a) {
    BRIDGE_TRY_DST("rsqrt", dst,
        new (dst->buf) array(mlx::core::rsqrt(as_arr(a))));
}

void mlx_inline_zeros_like(mlx_inline_array* dst, const mlx_inline_array* a) {
    BRIDGE_TRY_DST("zeros_like", dst,
        new (dst->buf) array(mlx::core::zeros_like(as_arr(a))));
}

void mlx_inline_ones_like(mlx_inline_array* dst, const mlx_inline_array* a) {
    BRIDGE_TRY_DST("ones_like", dst,
        new (dst->buf) array(mlx::core::ones_like(as_arr(a))));
}

void mlx_inline_tile(mlx_inline_array* dst, const mlx_inline_array* a, const int* reps, int ndim) {
    BRIDGE_TRY_DST("tile", dst, {
        std::vector<int> r(reps, reps + ndim);
                new (dst->buf) array(mlx::core::tile(as_arr(a), r));
    });
}

void mlx_inline_linspace(mlx_inline_array* dst, float start, float stop, int n, int dtype) {
    BRIDGE_TRY_DST("linspace", dst,
        new (dst->buf) array(mlx::core::linspace(start, stop, n, dtype_from_int(dtype))));
}

// Multi-output (writes up to `sections` slots into dst_arr). Uses a manual
// try/catch because BRIDGE_TRY_DST targets a single dst buffer.
void mlx_inline_split_sections(mlx_inline_array* dst_arr, const mlx_inline_array* a,
                                int sections, int axis, int* out_count) {
    try {
        auto parts = mlx::core::split(as_arr(a), sections, axis);
        *out_count = (int)parts.size();
        for (int i = 0; i < (int)parts.size(); i++) {
            new (dst_arr[i].buf) array(parts[i]);
        }
        pmetal_runtime_clear_error_internal();
    } catch (const std::exception& e) {
        pmetal_runtime_set_last_error("split_sections", e.what());
        *out_count = 0;
    } catch (...) {
        pmetal_runtime_set_last_error("split_sections", "unknown C++ exception");
        *out_count = 0;
    }
}

void mlx_inline_scatter_add(mlx_inline_array* dst, const mlx_inline_array* a,
                             const mlx_inline_array* indices, const mlx_inline_array* updates,
                             int axis) {
    BRIDGE_TRY_DST("scatter_add", dst,
        new (dst->buf) array(mlx::core::scatter_add(as_arr(a), as_arr(indices), as_arr(updates), axis)));
}

void mlx_inline_topk(mlx_inline_array* dst, const mlx_inline_array* a, int k, int axis) {
    BRIDGE_TRY_DST("topk", dst,
        new (dst->buf) array(mlx::core::topk(as_arr(a), k, axis)));
}

void mlx_inline_put_along_axis(mlx_inline_array* dst, const mlx_inline_array* a,
                                const mlx_inline_array* indices, const mlx_inline_array* values,
                                int axis) {
    BRIDGE_TRY_DST("put_along_axis", dst,
        new (dst->buf) array(mlx::core::put_along_axis(as_arr(a), as_arr(indices), as_arr(values), axis)));
}

void mlx_inline_layer_norm(mlx_inline_array* dst, const mlx_inline_array* x,
                            const mlx_inline_array* weight, const mlx_inline_array* bias,
                            float eps) {
    BRIDGE_TRY_DST("layer_norm", dst, {
        auto w_opt = weight ? std::optional<array>(as_arr(weight)) : std::nullopt;
                auto b_opt = bias   ? std::optional<array>(as_arr(bias))   : std::nullopt;
                new (dst->buf) array(mlx::core::fast::layer_norm(as_arr(x), w_opt, b_opt, eps));
    });
}

void mlx_inline_addmm(mlx_inline_array* dst, const mlx_inline_array* c,
                       const mlx_inline_array* a, const mlx_inline_array* b) {
    BRIDGE_TRY_DST("addmm", dst,
        new (dst->buf) array(mlx::core::addmm(as_arr(c), as_arr(a), as_arr(b))));
}

void mlx_inline_conv2d(mlx_inline_array* dst, const mlx_inline_array* input,
                       const mlx_inline_array* weight,
                       int stride_h, int stride_w, int pad_h, int pad_w,
                       int dil_h, int dil_w, int groups) {
    BRIDGE_TRY_DST("conv2d", dst, {
        new (dst->buf) array(mlx::core::conv2d(
                    as_arr(input), as_arr(weight),
                    {stride_h, stride_w}, {pad_h, pad_w},
                    {dil_h, dil_w}, groups));
    });
}

void mlx_inline_conv3d(mlx_inline_array* dst, const mlx_inline_array* input,
                       const mlx_inline_array* weight,
                       int stride_t, int stride_h, int stride_w,
                       int pad_t, int pad_h, int pad_w,
                       int dil_t, int dil_h, int dil_w, int groups) {
    BRIDGE_TRY_DST("conv3d", dst, {
        new (dst->buf) array(mlx::core::conv3d(
                    as_arr(input), as_arr(weight),
                    {stride_t, stride_h, stride_w},
                    {pad_t, pad_h, pad_w},
                    {dil_t, dil_h, dil_w}, groups));
    });
}

// ── Gradient checkpointing ───────────────────────────────────────────────────
//
// Wraps a Rust forward function with mlx::core::checkpoint() so that
// intermediate activations are discarded after the forward pass and
// recomputed on-demand during the backward pass.  This reduces peak
// activation memory from O(layers × batch × seq × hidden) to O(1 layer)
// at the cost of one extra forward pass per backward pass.
//
// Signature mirrors mlx_rust_forward_fn but with a vector of outputs:
//
//   forward_fn(all_arrays, n_total, outputs_out, n_outputs_out, ctx)
//
// where `outputs_out` is a caller-allocated array of mlx_inline_array
// with capacity n_outputs_max, and `*n_outputs_out` is set by the callback
// to the actual number of output arrays it produced.
//
// The bridge:
//   1. Snapshots inputs into a std::vector<array>.
//   2. Builds a cpp_forward lambda that invokes forward_fn via InlineArray bufs.
//   3. Wraps that lambda with checkpoint().
//   4. Calls the wrapped function with the inputs.
//   5. Writes outputs via placement-new into dst_outputs[0..n_outputs-1].
//
// n_outputs_max must equal the number of outputs the forward_fn will produce.
//
// LIFETIME.  checkpoint() does not run the forward function once and forget it.
// It installs a custom_vjp whose backward *re-invokes* the same function, and
// that happens whenever the surrounding graph is differentiated, which is after
// this call has returned.  So neither the lambda nor `ctx` may point at anything
// owned by this stack frame: capture is by value, and `ctx` is adopted into a
// shared_ptr whose deleter hands it back to Rust once MLX drops the last copy
// of the closure.  Capturing by reference here reliably faults during backward.

bool mlx_inline_is_tracer(const mlx_inline_array* a) {
    // vjp/jvp mark the primals they differentiate as tracers, and every array
    // computed from a tracer is one too, for as long as the trace is open.
    return as_arr(a).is_tracer();
}

void mlx_inline_checkpoint(
    mlx_rust_checkpoint_fn forward_fn,
    void* ctx,
    mlx_rust_drop_fn drop_fn,
    const mlx_inline_array* const* all_arrays,
    int n_total,
    int n_outputs_max,
    mlx_inline_array* dst_outputs,
    int* n_outputs_written
) {
    // Adopt `ctx` first (before any throwable operation) so the Rust box is
    // always dropped even on invalid arguments or allocation failure.
    std::shared_ptr<void> ctx_guard(ctx, [drop_fn](void* p) {
        if (drop_fn != nullptr && p != nullptr) {
            drop_fn(p);
        }
    });

    try {
        if (forward_fn == nullptr) {
            throw std::invalid_argument("forward_fn must not be null");
        }
        if (n_total < 0 || n_outputs_max < 0) {
            throw std::invalid_argument(
                "invalid checkpoint counts: require n_total >= 0 and n_outputs_max >= 0");
        }

        // Snapshot inputs so the lambda can capture by value.
        std::vector<array> inputs;
        inputs.reserve(static_cast<size_t>(n_total));
        for (int i = 0; i < n_total; i++) {
            inputs.push_back(as_arr(all_arrays[i]));
        }

        // Lambda that calls back into Rust to build the forward graph.
        // Returns a std::vector<array> matching the outputs the callback emits.
        auto cpp_forward = [forward_fn, ctx_guard, n_outputs_max](
                               const std::vector<array>& args) -> std::vector<array> {
            // Wrap each array as a temporary InlineArray for the Rust callback.
            CallbackInputs in(args);

            // Raw storage for the callback to placement-new its outputs into;
            // only the slots it reports are read back and destroyed.
            CallbackOutputs out(n_outputs_max);
            int n_out = 0;
            int status;
            {
                // A checkpointed forward exists to be differentiated; its
                // recomputation runs inside the backward pass.
                RuntimeGradScope grad_scope;
                status = forward_fn(in.data(), in.size(), out.data(), &n_out, ctx_guard.get());
            }
            if (status != 0) {
                throw RustCallbackPanicked();
            }
            if (n_out < 0) {
                n_out = 0;
            }
            if (n_out > out.capacity()) {
                n_out = out.capacity();
            }
            out.adopt(n_out);

            std::vector<array> results;
            results.reserve(static_cast<size_t>(n_out));
            for (int i = 0; i < n_out; i++) {
                results.push_back(out[i]);
            }
            return results;
        };

        // `mlx::core::checkpoint(forward)` in the form that frees memory.
        //
        // MLX evaluates a graph from its far end, nodes furthest from the
        // outputs first, and nothing in `checkpoint` says when a block's
        // recompute is to run: only that it follows the block's forward. So
        // every block's recompute ran as soon as it could, the whole chain of
        // cotangents ahead of the parameter gradients that use each block's
        // recomputed activations, and the interiors of all the blocks were
        // alive at once at the start of the backward pass: a step at or above
        // the memory of one without checkpointing (0.9x measured), the saving
        // the forward pass made given back.
        //
        // Two dependencies order it. The recompute depends on the cotangent it
        // is differentiated against, so it runs when its block's backward is
        // due; and no gradient of the block, including the cotangent that
        // starts the block before it, is available until all of them are
        // computed, so a block's recompute is consumed before the next begins.
        std::function<std::vector<array>(const std::vector<array>&)> forward(cpp_forward);
        auto vjp_fun = [forward](
                           const std::vector<array>& primals,
                           const std::vector<array>& cotangents,
                           const std::vector<array>& outputs) -> std::vector<array> {
            std::vector<array> deps = outputs;
            deps.insert(deps.end(), cotangents.begin(), cotangents.end());
            auto [__, vjps] =
                mlx::core::vjp(forward, mlx::core::depends(primals, deps), cotangents);
            return mlx::core::depends(vjps, vjps);
        };
        auto checkpointed = mlx::core::custom_vjp(forward, vjp_fun);
        auto results = checkpointed(inputs);

        int n = std::min((int)results.size(), n_outputs_max);
        for (int i = 0; i < n; i++) {
            new (dst_outputs[i].buf) array(std::move(results[i]));
        }
        if (n_outputs_written != nullptr) *n_outputs_written = n;
        pmetal_runtime_clear_error_internal();
    } catch (const std::exception& e) {
        pmetal_runtime_set_last_error("checkpoint", e.what());
        if (n_outputs_written != nullptr) *n_outputs_written = 0;
    } catch (...) {
        pmetal_runtime_set_last_error("checkpoint", "unknown C++ exception");
        if (n_outputs_written != nullptr) *n_outputs_written = 0;
    }
}

int mlx_inline_codebook_linear_fused(
    mlx_inline_array* dst,
    const mlx_inline_array* x_ptr,
    const mlx_inline_array* packed_ptr,
    const mlx_inline_array* absmax_ptr,
    const mlx_inline_array* table_ptr,
    int group_size,
    int dtype_raw,
    const char* header,
    const char* gemv_source,
    const char* gemm_source,
    const char* gemm_nt_source) {
    int status = 0;
    try {
        const array& x = as_arr(x_ptr);
        const array& packed = as_arr(packed_ptr);
        const array& absmax = as_arr(absmax_ptr);
        const array& table = as_arr(table_ptr);
        const mx::Dtype dt = dtype_from_int(dtype_raw);

        if (x.ndim() < 1 || x.size() == 0) {
            throw std::invalid_argument("[codebook_linear_fused] x must be non-empty");
        }
        const int rows = packed.shape(0);
        const int inp = packed.shape(1) * 8;
        if (x.shape(-1) != inp) {
            throw std::invalid_argument("[codebook_linear_fused] x last dim mismatch");
        }

        if (!mx::metal::is_available() || mx::default_device().type != mx::Device::gpu) {
            auto w = codebook_dequant_ops(packed, absmax, table, group_size, dt);
            auto y = mx::matmul(mx::astype(x, dt), mx::transpose(w));
            new (dst->buf) array(std::move(y));
            pmetal_runtime_clear_error_internal();
            return 0;
        }

        // Lock-free function-local static kernel handles (C++11 magic statics)
        // avoid a global mutex + 3x std::map lookups on every linear call.
        static mx::fast::CustomKernelFunction* const k_gemv_fn = new mx::fast::CustomKernelFunction(
            mx::fast::metal_kernel(
                "pmetal_codebook_gemv_4bit",
                {"x", "packed", "absmax", "table"},
                {"out"},
                gemv_source,
                header,
                true,
                false));
        static mx::fast::CustomKernelFunction* const k_gemm_fn = new mx::fast::CustomKernelFunction(
            mx::fast::metal_kernel(
                "pmetal_codebook_gemm_4bit",
                {"x", "packed", "absmax", "table"},
                {"out"},
                gemm_source,
                header,
                true,
                false));
        static mx::fast::CustomKernelFunction* const k_gemm_nt_fn = new mx::fast::CustomKernelFunction(
            mx::fast::metal_kernel(
                "pmetal_codebook_gemm_4bit_nt",
                {"dy", "packed", "absmax", "table"},
                {"dx"},
                gemm_nt_source,
                header,
                true,
                false));
        auto* gemv_fn = k_gemv_fn;
        auto* gemm_fn = k_gemm_fn;
        auto* gemm_nt_fn = k_gemm_nt_fn;

        const std::vector<std::pair<std::string, mx::fast::TemplateArg>> tmpl_args = {
            {"T", mx::fast::TemplateArg(dt)},
            {"GROUP_SIZE", mx::fast::TemplateArg(group_size)},
        };

        auto fwd = [packed, absmax, table, dt, rows, inp, gemv_fn, gemm_fn, tmpl_args](
                       const std::vector<array>& primals) -> std::vector<array> {
            const array& xin = primals[0];
            const int m = static_cast<int>(xin.size() / static_cast<size_t>(inp));
            array x2d = (xin.ndim() == 2) ? xin : mx::reshape(xin, {m, inp});
            x2d = (x2d.dtype() == dt) ? x2d : mx::astype(x2d, dt);

            std::vector<array> res;
            if (m <= 8) {
                const int grid_y = ((rows + 3) / 4) * 4;
                res = (*gemv_fn)(
                    {x2d, packed, absmax, table},
                    {mx::Shape{m, rows}},
                    {dt},
                    std::make_tuple(32, grid_y, m),
                    std::make_tuple(32, 4, 1),
                    tmpl_args,
                    std::nullopt,
                    false,
                    mx::StreamOrDevice{});
            } else {
                const int grid_x = ((rows + 15) / 16) * 32;
                const int grid_y = (m + 15) / 16;
                res = (*gemm_fn)(
                    {x2d, packed, absmax, table},
                    {mx::Shape{m, rows}},
                    {dt},
                    std::make_tuple(grid_x, grid_y, 1),
                    std::make_tuple(32, 1, 1),
                    tmpl_args,
                    std::nullopt,
                    false,
                    mx::StreamOrDevice{});
            }
            if (xin.ndim() == 2) {
                return {std::move(res[0])};
            }
            mx::Shape out_shape(xin.shape().begin(), xin.shape().end());
            out_shape.back() = rows;
            return {mx::reshape(res[0], out_shape)};
        };

        auto vjp = [packed, absmax, table, dt, rows, inp, group_size, gemm_nt_fn, tmpl_args](
                       const std::vector<array>& primals,
                       const std::vector<array>& cotangents,
                       const std::vector<array>& /*outputs*/) -> std::vector<array> {
            const array& xin = primals[0];
            const array& dy = cotangents[0];
            if (pmetal_runtime_grad_depth() > 1) {
                auto w = codebook_dequant_ops(packed, absmax, table, group_size, dt);
                return {mx::astype(mx::matmul(mx::astype(dy, dt), w), xin.dtype())};
            }
            const int m = static_cast<int>(dy.size() / static_cast<size_t>(rows));
            array dy2d = (dy.ndim() == 2) ? dy : mx::reshape(dy, {m, rows});
            dy2d = (dy2d.dtype() == dt) ? dy2d : mx::astype(dy2d, dt);

            const int grid_x = ((inp + 15) / 16) * 32;
            const int grid_y = (m + 15) / 16;
            auto res = (*gemm_nt_fn)(
                {dy2d, packed, absmax, table},
                {mx::Shape{m, inp}},
                {dt},
                std::make_tuple(grid_x, grid_y, 1),
                std::make_tuple(32, 1, 1),
                tmpl_args,
                std::nullopt,
                false,
                mx::StreamOrDevice{});
            array dx = (xin.ndim() == 2) ? std::move(res[0]) : mx::reshape(res[0], xin.shape());
            if (dx.dtype() != xin.dtype()) {
                dx = mx::astype(dx, xin.dtype());
            }
            return {std::move(dx)};
        };

        auto outs = mx::custom_vjp(fwd, vjp)({x});
        new (dst->buf) array(std::move(outs[0]));
        pmetal_runtime_clear_error_internal();
    } catch (const std::exception& e) {
        pmetal_runtime_set_last_error("codebook_linear_fused", e.what());
        bridge_placeholder(dst);
        status = 2;
    } catch (...) {
        pmetal_runtime_set_last_error("codebook_linear_fused", "unknown C++ exception");
        bridge_placeholder(dst);
        status = 2;
    }
    return status;
}

void mlx_inline_lora_delta_fused(
    mlx_inline_array* dst,
    const mlx_inline_array* x_ptr,
    const mlx_inline_array* a_ptr,
    const mlx_inline_array* b_ptr,
    float scale) {
    BRIDGE_TRY_DST("lora_delta_fused", dst, {
        const array& x = as_arr(x_ptr);
        const array& a = as_arr(a_ptr);
        const array& b = as_arr(b_ptr);

        if (x.ndim() < 2 || x.size() == 0 || pmetal_runtime_grad_depth() > 1) {
            auto s = array(scale, mx::float32);
            new (dst->buf) array(mx::multiply(
                mx::matmul(mx::matmul(x, mx::transpose(a)), mx::transpose(b)), s));
        } else {
            auto fwd = [scale](const std::vector<array>& ins) -> std::vector<array> {
                const array& xi = ins[0];
                const array& ai = ins[1];
                const array& bi = ins[2];
                const int k = xi.shape(-1);
                const int m = static_cast<int>(xi.size() / static_cast<size_t>(k));
                const int out_dim = bi.shape(0);
                array x2d = (xi.ndim() == 2) ? xi : mx::reshape(xi, {m, k});
                array h = mx::matmul(x2d, mx::transpose(ai));
                array out2d = mx::multiply(mx::matmul(h, mx::transpose(bi)), array(scale, mx::float32));
                if (xi.ndim() == 2) {
                    return {std::move(out2d)};
                }
                mx::Shape out_shape(xi.shape().begin(), xi.shape().end());
                out_shape.back() = out_dim;
                return {mx::reshape(out2d, out_shape)};
            };

            auto vjp = [scale](
                           const std::vector<array>& primals,
                           const std::vector<array>& cotangents,
                           const std::vector<array>& /*outputs*/) -> std::vector<array> {
                const array& xi = primals[0];
                const array& ai = primals[1];
                const array& bi = primals[2];
                const array& ci = cotangents[0];
                if (pmetal_runtime_grad_depth() > 1) {
                    auto f_ops = [scale](const std::vector<array>& ins) -> std::vector<array> {
                        return {mx::multiply(
                            mx::matmul(mx::matmul(ins[0], mx::transpose(ins[1])), mx::transpose(ins[2])),
                            array(scale, mx::float32))};
                    };
                    auto [__, vjps] = mx::vjp(f_ops, primals, cotangents);
                    return vjps;
                }
                const int k = xi.shape(-1);
                const int m = static_cast<int>(xi.size() / static_cast<size_t>(k));
                const int out_dim = bi.shape(0);
                array x2d = (xi.ndim() == 2) ? xi : mx::reshape(xi, {m, k});
                array c2d = (ci.ndim() == 2) ? ci : mx::reshape(ci, {m, out_dim});
                array c_scaled = mx::multiply(c2d, array(scale, mx::float32));

                array h = mx::matmul(x2d, mx::transpose(ai));
                array gb = mx::astype(mx::matmul(mx::transpose(c_scaled), h), bi.dtype());
                array cb = mx::matmul(c_scaled, bi);
                array ga = mx::astype(mx::matmul(mx::transpose(cb), x2d), ai.dtype());
                array gx2d = mx::astype(mx::matmul(cb, ai), xi.dtype());
                array gx = (xi.ndim() == 2) ? std::move(gx2d) : mx::reshape(gx2d, xi.shape());
                return {std::move(gx), std::move(ga), std::move(gb)};
            };

            auto outs = mx::custom_vjp(fwd, vjp)({x, a, b});
            new (dst->buf) array(std::move(outs[0]));
        }
    });
}

} // extern "C"
