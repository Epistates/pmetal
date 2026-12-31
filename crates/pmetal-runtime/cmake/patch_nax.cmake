# Unlock MLX 0.33 / 0.34 NAX JIT preamble generation when building on macOS
# SDK >= 26.2 with a lower binary deployment target (e.g. macOS 14.0).
#
# In MLX 0.33, `mlx/backend/metal/CMakeLists.txt` guards `make_jit_source(*_nax)`
# inside `if(MLX_METAL_JIT)` with:
#   if(MLX_METAL_VERSION GREATER_EQUAL 400
#      AND MACOS_SDK_VERSION VERSION_GREATER_EQUAL 26.2
#      AND CMAKE_OSX_DEPLOYMENT_TARGET VERSION_GREATER_EQUAL 26.2)
#
# In MLX 0.34, that guard was refactored out to set `MLX_METAL_HAS_MPP ON` and
# `-DMLX_METAL_HAS_MPP`, which also gates AOT `build_kernel(cholesky_mpp)` in
# `mlx/backend/metal/kernels/CMakeLists.txt` and `#ifdef MLX_METAL_HAS_MPP` in
# `mlx/backend/metal/linalg.cpp`. Leaving the top-level `MLX_METAL_HAS_MPP`
# block untouched keeps AOT `cholesky_mpp` and `linalg.cpp` consistent at
# `CMAKE_OSX_DEPLOYMENT_TARGET=14.0` (so `mlx.metallib` stays Metal 3.1 / macOS
# 14 compatible and `Cholesky::eval_gpu` never requests missing MPP kernels),
# while patching only the `if(MLX_METAL_HAS_MPP)` guard inside `if(MLX_METAL_JIT)`
# unlocks the runtime NAX JIT preambles.
#
# NAX preambles are only preprocessed at build time by
# `make_compiled_preamble.sh` using the host SDK's Metal compiler, then compiled
# on demand at runtime. The dynamic runtime guard in `mlx/backend/metal/device.cpp`
# (`__builtin_available(macOS 26.2, ...)` and GPU architecture generation check
# `>= 17`/`18p`) stays intact and is NOT constant-folded because
# `CMAKE_OSX_DEPLOYMENT_TARGET` stays 14.0.

if(NOT MLX_BUILD_METAL)
  return()
endif()

if(NOT DEFINED MLX_DIR OR "${MLX_DIR}" STREQUAL "")
  message(FATAL_ERROR "patch_nax.cmake requires -DMLX_DIR=<mlx-source-dir>")
endif()

if(MLX_METAL_JIT)
  set(_metal_cmake "${MLX_DIR}/mlx/backend/metal/CMakeLists.txt")
  if(NOT EXISTS "${_metal_cmake}")
    message(WARNING "patch_nax.cmake: ${_metal_cmake} not found; skipping")
  else()
    # MLX 0.33 guard (2-space indent inside `if(MLX_METAL_JIT)`).
    set(_needle_033 "  if(MLX_METAL_VERSION GREATER_EQUAL 400
     AND MACOS_SDK_VERSION VERSION_GREATER_EQUAL 26.2
     AND CMAKE_OSX_DEPLOYMENT_TARGET VERSION_GREATER_EQUAL 26.2)")
    set(_replacement_033 "  if(MACOS_SDK_VERSION VERSION_GREATER_EQUAL 26.2)")

    # MLX 0.34 JIT-only guard inside `if(MLX_METAL_JIT)` (leave top-level
    # `MLX_METAL_HAS_MPP` untouched so `cholesky_mpp` and `linalg.cpp` stay aligned).
    set(_needle_034 "  if(MLX_METAL_HAS_MPP)

    make_jit_source(
      steel/gemm/gemm_nax")
    set(_replacement_034 "  if(MLX_METAL_HAS_MPP OR MACOS_SDK_VERSION VERSION_GREATER_EQUAL 26.2)

    make_jit_source(
      steel/gemm/gemm_nax")

    file(READ "${_metal_cmake}" _content)
    string(FIND "${_content}" "${_needle_033}" _found_033)
    string(FIND "${_content}" "${_needle_034}" _found_034)
    if(NOT _found_033 EQUAL -1)
      string(REPLACE "${_needle_033}" "${_replacement_033}" _patched "${_content}")
      file(WRITE "${_metal_cmake}" "${_patched}")
      message(STATUS "patch_nax.cmake: unlocked MLX 0.33 NAX JIT preambles in ${_metal_cmake}")
    elseif(NOT _found_034 EQUAL -1)
      string(REPLACE "${_needle_034}" "${_replacement_034}" _patched "${_content}")
      file(WRITE "${_metal_cmake}" "${_patched}")
      message(STATUS "patch_nax.cmake: unlocked MLX 0.34 NAX JIT preambles in ${_metal_cmake}")
    else()
      string(FIND "${_content}" "${_replacement_034}" _already_034)
      string(FIND "${_content}" "${_replacement_033}" _already_033)
      if(NOT _already_034 EQUAL -1 OR NOT _already_033 EQUAL -1)
        message(STATUS "patch_nax.cmake: ${_metal_cmake} already patched")
      else()
        message(WARNING "patch_nax.cmake: expected NAX guard not found in ${_metal_cmake}; check MLX version bump")
      endif()
    endif()
  endif()
endif()

# MLX 0.34 introduced 4 Metal 3.2 lambda expressions across `svd.metal` and
# `svd_bidiagonal.metal` while keeping `CMAKE_OSX_DEPLOYMENT_TARGET=14.0`
# (Metal 3.1). Inline those 4 lambdas so `mlx.metallib` compiles cleanly for
# macOS 14.0 with identical GPU SVD semantics.
set(_svd_metal "${MLX_DIR}/mlx/backend/metal/kernels/svd.metal")
if(EXISTS "${_svd_metal}")
  file(READ "${_svd_metal}" _svd_src)
  set(_svd_changed FALSE)

  set(_svd_rot_old [=[  auto rotate = [&](auto x, auto y, uint rows) {
    if (!pending) {
      rotate_columns(x, y, rows, c, s, lane);
      return;
    }
    T sp = conj(s) * T(cross.x), sq = s * T(cross.y);
    for (uint i = lane; i < rows; i += simd_width) {
      T a = x[i], b = y[i];
      x[i] = a - (sp * b + T(loss.x) * a);
      y[i] = b + (sq * a - T(loss.y) * b);
    }
  };
  if (!tiny) {
    rotate(p, q, m);
  }
  if constexpr (UV) {
    rotate(v + col_p * n, v + col_q * n, n);
  }]=])
  set(_svd_rot_new [=[  if (!tiny) {
    if (!pending) {
      rotate_columns(p, q, m, c, s, lane);
    } else {
      T sp = conj(s) * T(cross.x), sq = s * T(cross.y);
      for (uint i = lane; i < m; i += simd_width) {
        T a = p[i], b = q[i];
        p[i] = a - (sp * b + T(loss.x) * a);
        q[i] = b + (sq * a - T(loss.y) * b);
      }
    }
  }
  if constexpr (UV) {
    auto vp = v + col_p * n, vq = v + col_q * n;
    if (!pending) {
      rotate_columns(vp, vq, n, c, s, lane);
    } else {
      T sp = conj(s) * T(cross.x), sq = s * T(cross.y);
      for (uint i = lane; i < n; i += simd_width) {
        T a = vp[i], b = vq[i];
        vp[i] = a - (sp * b + T(loss.x) * a);
        vq[i] = b + (sq * a - T(loss.y) * b);
      }
    }
  }]=])
  string(FIND "${_svd_src}" "${_svd_rot_old}" _idx)
  if(NOT _idx EQUAL -1)
    string(REPLACE "${_svd_rot_old}" "${_svd_rot_new}" _svd_src "${_svd_src}")
    set(_svd_changed TRUE)
  endif()

  set(_svd_nan_old [=[    auto fill_nan = [&](auto out, size_t count) {
      for (size_t i = tid; i < count; i += threads) {
        out[i] = NAN;
      }
    };
    fill_nan(values, n);
    if constexpr (UV) {
      if (!Local && tid == 0) {
        state[b].rank = UINT_MAX;
      }
      fill_nan(left, size_t(m) * m);
      fill_nan(right, size_t(n) * n);
    }]=])
  set(_svd_nan_new [=[    for (size_t i = tid; i < n; i += threads) {
      values[i] = NAN;
    }
    if constexpr (UV) {
      if (!Local && tid == 0) {
        state[b].rank = UINT_MAX;
      }
      for (size_t i = tid; i < size_t(m) * m; i += threads) {
        left[i] = NAN;
      }
      for (size_t i = tid; i < size_t(n) * n; i += threads) {
        right[i] = NAN;
      }
    }]=])
  string(FIND "${_svd_src}" "${_svd_nan_old}" _idx)
  if(NOT _idx EQUAL -1)
    string(REPLACE "${_svd_nan_old}" "${_svd_nan_new}" _svd_src "${_svd_src}")
    set(_svd_changed TRUE)
  endif()

  if(_svd_changed)
    file(WRITE "${_svd_metal}" "${_svd_src}")
    message(STATUS "patch_nax.cmake: inlined Metal 3.2 lambdas in ${_svd_metal}")
  else()
    message(STATUS "patch_nax.cmake: ${_svd_metal} already patched")
  endif()
endif()

set(_svd_bidiag_metal "${MLX_DIR}/mlx/backend/metal/kernels/svd_bidiagonal.metal")
if(EXISTS "${_svd_bidiag_metal}")
  file(READ "${_svd_bidiag_metal}" _svdb_src)
  set(_svdb_changed FALSE)

  set(_svdb_load_def [=[  auto load = [&](uint r) -> T {
    return row ? a[r * stride] : fma(-update[r], right, a[r]);
  };
]=])
  string(FIND "${_svdb_src}" "${_svdb_load_def}" _idx)
  if(NOT _idx EQUAL -1)
    string(REPLACE "${_svdb_load_def}" "" _svdb_src "${_svdb_src}")
    string(REPLACE "T value = load(r);" "T value = row ? a[r * stride] : fma(-update[r], right, a[r]);" _svdb_src "${_svdb_src}")
    string(REPLACE "T old = Reload ? load(r) : x[i];" "T old = Reload ? (row ? a[r * stride] : fma(-update[r], right, a[r])) : x[i];" _svdb_src "${_svdb_src}")
    set(_svdb_changed TRUE)
  endif()

  set(_svdb_store_old [=[    auto store = [&](device const float* x, device float* y,
                     uint pitch, uint dim, bool transpose) {
      x += (gid.y * pitch + j) * pitch;
      y += gid.y * dim * dim;
      float sum = 0;
      for (uint i = lane; i < dim; i += simd_width) {
        sum += x[i] * x[i];
      }
      float scale = precise::rsqrt(simd_sum(sum));
      for (uint i = lane; i < dim; i += simd_width) {
        y[transpose ? pos * dim + i : i * dim + pos] = valid ? x[i] * scale : NAN;
      }
    };
    if (j < cols) {
      store(right, vt, n, cols, !wide);
    }
    store(left, u, m, rows, wide);]=])
  set(_svdb_store_new [=[    if (j < cols) {
      device const float* x = right + (gid.y * n + j) * n;
      device float* y = vt + gid.y * cols * cols;
      float sum = 0;
      for (uint i = lane; i < cols; i += simd_width) {
        sum += x[i] * x[i];
      }
      float scale = precise::rsqrt(simd_sum(sum));
      for (uint i = lane; i < cols; i += simd_width) {
        y[(!wide) ? pos * cols + i : i * cols + pos] = valid ? x[i] * scale : NAN;
      }
    }
    {
      device const float* x = left + (gid.y * m + j) * m;
      device float* y = u + gid.y * rows * rows;
      float sum = 0;
      for (uint i = lane; i < rows; i += simd_width) {
        sum += x[i] * x[i];
      }
      float scale = precise::rsqrt(simd_sum(sum));
      for (uint i = lane; i < rows; i += simd_width) {
        y[wide ? pos * rows + i : i * rows + pos] = valid ? x[i] * scale : NAN;
      }
    }]=])
  string(FIND "${_svdb_src}" "${_svdb_store_old}" _idx)
  if(NOT _idx EQUAL -1)
    string(REPLACE "${_svdb_store_old}" "${_svdb_store_new}" _svdb_src "${_svdb_src}")
    set(_svdb_changed TRUE)
  endif()

  if(_svdb_changed)
    file(WRITE "${_svd_bidiag_metal}" "${_svdb_src}")
    message(STATUS "patch_nax.cmake: inlined Metal 3.2 lambdas in ${_svd_bidiag_metal}")
  else()
    message(STATUS "patch_nax.cmake: ${_svd_bidiag_metal} already patched")
  endif()
endif()
