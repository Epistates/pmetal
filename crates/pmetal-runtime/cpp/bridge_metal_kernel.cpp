// Generic binding of `mlx::core::fast::metal_kernel`.
//
// A caller supplies the body of a Metal kernel as source text plus its input
// and output names. `pmetal_runtime_metal_kernel_register` builds and caches
// MLX's `CustomKernelFunction` once (returning a process-lifetime, thread-safe
// opaque handle), and `pmetal_runtime_metal_kernel_call` invokes that handle
// directly with zero global mutexes, zero map lookups, and zero shader-source
// comparisons on the hot path. (MLX in turn caches the compiled Metal library
// per template instantiation inside `GeneratedSourceCache`, which has its own
// internal lock.) The kernel runs on the GPU stream like any other op, in the
// same lazy graph, so its inputs and outputs are ordinary arrays.
//
// A custom kernel has no gradient: MLX cannot differentiate through it.

#include "bridge_internal.h"

#include <cstring>
#include <map>
#include <string>
#include <tuple>
#include <variant>

namespace {

namespace mx = mlx::core;

struct CachedKernel {
    std::string source;
    std::string header;
    std::vector<std::string> input_names;
    std::vector<std::string> output_names;
    bool ensure_row_contiguous;
    // Heap-leaked process-lifetime callable: never destroyed at process exit
    // so cross-DSO static destruction order can never race libmlx teardown,
    // and pointer-stable across map mutations.
    mx::fast::CustomKernelFunction* fn;
};

std::mutex& kernel_mutex() {
    static auto* m = new std::mutex;  // leaked: no destructor to order against libmlx's
    return *m;
}

std::map<std::string, CachedKernel>& kernel_cache() {
    static auto* cache = new std::map<std::string, CachedKernel>;
    return *cache;
}

std::vector<std::string> to_strings(const char* const* names, int n, const char* kind) {
    std::vector<std::string> out;
    out.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        if (names == nullptr || names[i] == nullptr) {
            throw std::invalid_argument(std::string("metal_kernel ") + kind + " must not be null");
        }
        out.emplace_back(names[i]);
    }
    return out;
}

const mx::fast::CustomKernelFunction* register_kernel_impl(
    const char* name,
    const char* source,
    const char* header,
    const char* const* in_names,
    int n_in,
    const char* const* out_names,
    int n_out,
    bool ensure_row_contiguous) {
    if (name == nullptr || source == nullptr || header == nullptr) {
        throw std::invalid_argument("metal_kernel name, source, and header must not be null");
    }
    if (n_in < 0 || n_out < 0) {
        throw std::invalid_argument("metal_kernel input and output counts must be non-negative");
    }
    auto in_name_vec = to_strings(in_names, n_in, "input name");
    auto out_name_vec = to_strings(out_names, n_out, "output name");

    std::lock_guard<std::mutex> lock(kernel_mutex());
    auto& cache = kernel_cache();
    auto it = cache.find(name);
    if (it == cache.end()) {
        CachedKernel k;
        k.source = source;
        k.header = header;
        k.input_names = std::move(in_name_vec);
        k.output_names = std::move(out_name_vec);
        k.ensure_row_contiguous = ensure_row_contiguous;
        k.fn = new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
            name, k.input_names, k.output_names, k.source, k.header,
            ensure_row_contiguous, /*atomic_outputs=*/false));
        it = cache.emplace(name, std::move(k)).first;
    } else if (it->second.source != source
               || it->second.header != header
               || it->second.input_names != in_name_vec
               || it->second.output_names != out_name_vec
               || it->second.ensure_row_contiguous != ensure_row_contiguous) {
        throw std::invalid_argument(
            std::string("a different Metal kernel is already registered as `") + name + "`");
    }
    return it->second.fn;
}

void invoke_kernel_impl(
    const mx::fast::CustomKernelFunction* fn,
    mlx_inline_array* outputs,
    int n_out,
    const mlx_inline_array* const* inputs,
    int n_in,
    const int* out_shapes,
    const int* out_ndims,
    const int* out_dtypes,
    const int* grid,
    const int* threadgroup,
    const char* const* tmpl_names,
    const size_t* tmpl_name_lens,
    const int* tmpl_kinds,
    const int* tmpl_vals,
    int n_tmpl,
    int& constructed) {
    if (fn == nullptr) {
        throw std::invalid_argument("metal_kernel handle must not be null");
    }
    if (n_in < 0 || n_out < 0 || n_tmpl < 0) {
        throw std::invalid_argument(
            "metal_kernel input, output, and template counts must be non-negative");
    }
    if (grid == nullptr || threadgroup == nullptr) {
        throw std::invalid_argument("metal_kernel grid and threadgroup must not be null");
    }
    if (n_in > 0 && inputs == nullptr) {
        throw std::invalid_argument("metal_kernel inputs must not be null");
    }
    if (n_out > 0 && (outputs == nullptr || out_ndims == nullptr || out_dtypes == nullptr)) {
        throw std::invalid_argument("metal_kernel output descriptors must not be null");
    }
    if (n_tmpl > 0 && (tmpl_names == nullptr || tmpl_kinds == nullptr || tmpl_vals == nullptr)) {
        throw std::invalid_argument("metal_kernel template arguments must not be null");
    }

    std::vector<array> args;
    args.reserve(static_cast<std::size_t>(n_in));
    for (int i = 0; i < n_in; ++i) {
        if (inputs[i] == nullptr) {
            throw std::invalid_argument("metal_kernel input element must not be null");
        }
        args.push_back(as_arr(inputs[i]));
    }

    std::vector<mx::Shape> shapes;
    std::vector<mx::Dtype> dtypes;
    shapes.reserve(static_cast<std::size_t>(n_out));
    dtypes.reserve(static_cast<std::size_t>(n_out));
    const int* shape_at = out_shapes;
    for (int i = 0; i < n_out; ++i) {
        const int ndim = out_ndims[i];
        if (ndim < 0) {
            throw std::invalid_argument("metal_kernel output ndim must be non-negative");
        }
        if (ndim > 0 && shape_at == nullptr) {
            throw std::invalid_argument("metal_kernel out_shapes must not be null");
        }
        shapes.emplace_back(shape_at, shape_at + ndim);
        shape_at += ndim;
        dtypes.push_back(dtype_from_int(out_dtypes[i]));
    }

    std::vector<std::pair<std::string, mx::fast::TemplateArg>> template_args;
    template_args.reserve(static_cast<std::size_t>(n_tmpl));
    for (int i = 0; i < n_tmpl; ++i) {
        if (tmpl_names[i] == nullptr && (tmpl_name_lens == nullptr || tmpl_name_lens[i] > 0)) {
            throw std::invalid_argument("metal_kernel template name must not be null");
        }
        std::string tname = tmpl_name_lens != nullptr
            ? (tmpl_name_lens[i] == 0
                ? std::string()
                : std::string(tmpl_names[i], tmpl_name_lens[i]))
            : std::string(tmpl_names[i]);
        if (tmpl_kinds[i] == 0) {
            template_args.emplace_back(std::move(tname), tmpl_vals[i]);
        } else {
            template_args.emplace_back(std::move(tname), dtype_from_int(tmpl_vals[i]));
        }
    }

    auto results = (*fn)(
        args, shapes, dtypes,
        std::make_tuple(grid[0], grid[1], grid[2]),
        std::make_tuple(threadgroup[0], threadgroup[1], threadgroup[2]),
        template_args, std::nullopt, false, mx::StreamOrDevice{});
    if (static_cast<int>(results.size()) != n_out) {
        throw std::runtime_error("the Metal kernel returned an unexpected number of outputs");
    }
    for (int i = 0; i < n_out; ++i) {
        new (outputs[i].buf) array(std::move(results[i]));
        constructed = i + 1;
    }
}

}  // namespace

extern "C" {

// Register (or look up and validate) a custom Metal kernel once.
// Returns an opaque, process-lifetime, thread-safe handle to the underlying
// `mlx::core::fast::CustomKernelFunction`, or nullptr on error (with the
// thread-local error channel populated).
const void* pmetal_runtime_metal_kernel_register(
    const char* name,
    const char* source,
    const char* header,
    const char* const* in_names,
    int n_in,
    const char* const* out_names,
    int n_out,
    bool ensure_row_contiguous) {
    try {
        const auto* fn = register_kernel_impl(
            name, source, header, in_names, n_in, out_names, n_out, ensure_row_contiguous);
        pmetal_runtime_clear_error_internal();
        return static_cast<const void*>(fn);
    } catch (const std::exception& e) {
        pmetal_runtime_set_last_error("metal_kernel", e.what());
        return nullptr;
    } catch (...) {
        pmetal_runtime_set_last_error("metal_kernel", "unknown C++ exception");
        return nullptr;
    }
}

// Launch a pre-registered custom Metal kernel directly via its opaque handle.
// Zero global mutexes, zero std::map lookups, and zero shader-source comparisons.
//
// `outputs` points at `n_out` uninitialised slots, all of which are initialised
// on every path (placeholders on failure).
//
// Template names are passed as `(tmpl_names[i], tmpl_name_lens[i])` slices so
// callers need not NUL-terminate or heap-allocate `CString`s on the hot path.
// If `tmpl_name_lens` is nullptr, `tmpl_names[i]` is read as NUL-terminated.
void pmetal_runtime_metal_kernel_call(
    const void* handle,
    mlx_inline_array* outputs,
    int n_out,
    const mlx_inline_array* const* inputs,
    int n_in,
    const int* out_shapes,
    const int* out_ndims,
    const int* out_dtypes,
    const int* grid,
    const int* threadgroup,
    const char* const* tmpl_names,
    const size_t* tmpl_name_lens,
    const int* tmpl_kinds,
    const int* tmpl_vals,
    int n_tmpl) {
    int constructed = 0;
    try {
        const auto* fn = static_cast<const mx::fast::CustomKernelFunction*>(handle);
        invoke_kernel_impl(
            fn, outputs, n_out, inputs, n_in, out_shapes, out_ndims, out_dtypes,
            grid, threadgroup, tmpl_names, tmpl_name_lens, tmpl_kinds, tmpl_vals,
            n_tmpl, constructed);
        bridge_settle_cache_limit();
        pmetal_runtime_clear_error_internal();
    } catch (const std::exception& e) {
        pmetal_runtime_set_last_error("metal_kernel", e.what());
        if (outputs != nullptr) {
            for (int i = constructed; i < n_out; ++i) bridge_placeholder(&outputs[i]);
        }
    } catch (...) {
        pmetal_runtime_set_last_error("metal_kernel", "unknown C++ exception");
        if (outputs != nullptr) {
            for (int i = constructed; i < n_out; ++i) bridge_placeholder(&outputs[i]);
        }
    }
}

// Legacy combined register+call entry point retained for C ABI compatibility.
// `outputs` points at `n_out` uninitialised slots, all of which are initialised
// on every path (placeholders on failure).
//
// Template arguments: `tmpl_kinds[i]` is 0 for an int (`tmpl_vals[i]`) and 1
// for a dtype code.
void pmetal_runtime_metal_kernel(
    mlx_inline_array* outputs,
    int n_out,
    const char* name,
    const char* source,
    const char* header,
    const char* const* in_names,
    int n_in,
    const char* const* out_names,
    const mlx_inline_array* const* inputs,
    const int* out_shapes,
    const int* out_ndims,
    const int* out_dtypes,
    const int* grid,
    const int* threadgroup,
    const char* const* tmpl_names,
    const int* tmpl_kinds,
    const int* tmpl_vals,
    int n_tmpl,
    bool ensure_row_contiguous) {
    int constructed = 0;
    try {
        const auto* fn = register_kernel_impl(
            name, source, header, in_names, n_in, out_names, n_out, ensure_row_contiguous);
        invoke_kernel_impl(
            fn, outputs, n_out, inputs, n_in, out_shapes, out_ndims, out_dtypes,
            grid, threadgroup, tmpl_names, /*tmpl_name_lens=*/nullptr, tmpl_kinds, tmpl_vals,
            n_tmpl, constructed);
        bridge_settle_cache_limit();
        pmetal_runtime_clear_error_internal();
    } catch (const std::exception& e) {
        pmetal_runtime_set_last_error("metal_kernel", e.what());
        if (outputs != nullptr) {
            for (int i = constructed; i < n_out; ++i) bridge_placeholder(&outputs[i]);
        }
    } catch (...) {
        pmetal_runtime_set_last_error("metal_kernel", "unknown C++ exception");
        if (outputs != nullptr) {
            for (int i = constructed; i < n_out; ++i) bridge_placeholder(&outputs[i]);
        }
    }
}

}  // extern "C"
