// Keep mlx-c 0.7's C ABI while passing MLX 0.33's new argument defaults.
// Only the generated ops.cpp and fast.cpp translation units include this.
#pragma once
#include <mlx/fast.h>
#include <mlx/ops.h>
#include <mlx/version.h>

static_assert(MLX_VERSION_MINOR == 33 && MLX_VERSION_MAJOR == 0 && MLX_VERSION_PATCH == 0);

namespace mlx::core {
inline array quantized_matmul(
    const array& x, const array& w, const array& scales,
    const std::optional<array>& biases, bool transpose, std::optional<int> group_size,
    std::optional<int> bits, const std::string& mode, StreamOrDevice stream) {
  return quantized_matmul(x, w, scales, biases, transpose, group_size, bits, mode,
                          std::nullopt, stream);
}

inline array gather_qmm(
    const array& x, const array& w, const array& scales,
    const std::optional<array>& biases, const std::optional<array>& lhs,
    const std::optional<array>& rhs, bool transpose, std::optional<int> group_size,
    std::optional<int> bits, const std::string& mode, bool sorted, StreamOrDevice stream) {
  return gather_qmm(x, w, scales, biases, lhs, rhs, transpose, group_size, bits,
                    mode, std::nullopt, sorted, stream);
}

namespace fast {
inline array scaled_dot_product_attention(
    const array& q, const array& k, const array& v, float scale,
    const std::string& mode, const std::optional<array>& mask,
    const std::optional<array>& sinks, bool force_fused, StreamOrDevice stream) {
  return scaled_dot_product_attention(q, k, v, scale, -1, mode, mask, sinks,
                                      force_fused, stream);
}
} // namespace fast
} // namespace mlx::core
