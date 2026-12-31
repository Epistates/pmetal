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
# `-DMLX_METAL_HAS_MPP` (also gating AOT `build_kernel(cholesky_mpp)` in
# `mlx/backend/metal/kernels/CMakeLists.txt`).
#
# Under MLX_METAL_JIT=ON, `kernels/CMakeLists.txt`'s AOT NAX block does not run
# (keeping `mlx.metallib` Metal 3.1 / macOS 14 compatible), and NAX preambles
# are only preprocessed at build time by `make_compiled_preamble.sh` using the
# host SDK's Metal compiler, then compiled on demand at runtime. The dynamic
# runtime guard in `mlx/backend/metal/device.cpp` (`__builtin_available(macOS
# 26.2, ...)` and GPU architecture generation check `>= 17`/`18p`) stays intact
# and is NOT constant-folded because `CMAKE_OSX_DEPLOYMENT_TARGET` stays 14.0.

if(NOT MLX_BUILD_METAL OR NOT MLX_METAL_JIT)
  return()
endif()

if(NOT DEFINED MLX_DIR OR "${MLX_DIR}" STREQUAL "")
  message(FATAL_ERROR "patch_nax.cmake requires -DMLX_DIR=<mlx-source-dir>")
endif()

set(_metal_cmake "${MLX_DIR}/mlx/backend/metal/CMakeLists.txt")
if(NOT EXISTS "${_metal_cmake}")
  message(WARNING "patch_nax.cmake: ${_metal_cmake} not found; skipping")
  return()
endif()

# MLX 0.33 guard (2-space indent inside `if(MLX_METAL_JIT)`).
set(_needle_033 "  if(MLX_METAL_VERSION GREATER_EQUAL 400
     AND MACOS_SDK_VERSION VERSION_GREATER_EQUAL 26.2
     AND CMAKE_OSX_DEPLOYMENT_TARGET VERSION_GREATER_EQUAL 26.2)")
set(_replacement_033 "  if(MACOS_SDK_VERSION VERSION_GREATER_EQUAL 26.2)")

# MLX 0.34 guard (top-level `MLX_METAL_HAS_MPP` block).
set(_needle_034 "if(MLX_METAL_VERSION GREATER_EQUAL 400
   AND MACOS_SDK_VERSION VERSION_GREATER_EQUAL 26.2
   AND CMAKE_OSX_DEPLOYMENT_TARGET VERSION_GREATER_EQUAL 26.2)")
set(_replacement_034 "if(MACOS_SDK_VERSION VERSION_GREATER_EQUAL 26.2)")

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
  message(STATUS "patch_nax.cmake: unlocked MLX 0.34 MLX_METAL_HAS_MPP JIT preambles in ${_metal_cmake}")
else()
  string(FIND "${_content}" "${_replacement_034}" _already_idx)
  if(NOT _already_idx EQUAL -1)
    message(STATUS "patch_nax.cmake: ${_metal_cmake} already patched")
  else()
    message(WARNING "patch_nax.cmake: expected NAX guard not found in ${_metal_cmake}; check MLX version bump")
  endif()
endif()

# In MLX 0.34, keep AOT `build_kernel(cholesky_mpp)` gated on Metal 4 / >= 26.2
# deployment target so `mlx.metallib` stays Metal 3.1 / macOS 14 compatible.
set(_kernels_cmake "${MLX_DIR}/mlx/backend/metal/kernels/CMakeLists.txt")
if(EXISTS "${_kernels_cmake}")
  set(_chol_needle "if(MLX_METAL_HAS_MPP)\n  build_kernel(cholesky_mpp)\nendif()")
  set(_chol_replacement "if(MLX_METAL_HAS_MPP AND MLX_METAL_VERSION GREATER_EQUAL 400)\n  build_kernel(cholesky_mpp)\nendif()")
  file(READ "${_kernels_cmake}" _kcontent)
  string(FIND "${_kcontent}" "${_chol_needle}" _chol_idx)
  if(NOT _chol_idx EQUAL -1)
    string(REPLACE "${_chol_needle}" "${_chol_replacement}" _kpatched "${_kcontent}")
    file(WRITE "${_kernels_cmake}" "${_kpatched}")
    message(STATUS "patch_nax.cmake: kept AOT cholesky_mpp gated on MLX_METAL_VERSION >= 400")
  endif()
endif()
