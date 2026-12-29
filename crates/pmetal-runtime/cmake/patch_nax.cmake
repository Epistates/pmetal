# Unlock MLX 0.33 NAX JIT preamble generation when building on macOS SDK >= 26.2
# with a lower binary deployment target (e.g. macOS 14.0).
#
# In MLX 0.33, `mlx/backend/metal/CMakeLists.txt` derives `MLX_METAL_VERSION`
# from `CMAKE_OSX_DEPLOYMENT_TARGET` (so deployment target 14.0 yields 310 even
# on SDK 27.2) and guards `make_jit_source(*_nax)` behind:
#   MLX_METAL_VERSION >= 400
#   AND MACOS_SDK_VERSION >= 26.2
#   AND CMAKE_OSX_DEPLOYMENT_TARGET >= 26.2
# Otherwise it defines `-DMLX_METAL_NO_NAX`, permanently disabling NAX even on
# M5+ Macs running macOS 26.2+.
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

set(_needle "  if(MLX_METAL_VERSION GREATER_EQUAL 400
     AND MACOS_SDK_VERSION VERSION_GREATER_EQUAL 26.2
     AND CMAKE_OSX_DEPLOYMENT_TARGET VERSION_GREATER_EQUAL 26.2)")
set(_replacement "  if(MACOS_SDK_VERSION VERSION_GREATER_EQUAL 26.2)")

file(READ "${_metal_cmake}" _content)
string(FIND "${_content}" "${_needle}" _found_idx)
if(NOT _found_idx EQUAL -1)
  string(REPLACE "${_needle}" "${_replacement}" _patched "${_content}")
  file(WRITE "${_metal_cmake}" "${_patched}")
  message(STATUS "patch_nax.cmake: unlocked NAX JIT preambles in ${_metal_cmake}")
else()
  string(FIND "${_content}" "${_replacement}" _already_idx)
  if(NOT _already_idx EQUAL -1)
    message(STATUS "patch_nax.cmake: ${_metal_cmake} already patched")
  else()
    message(WARNING "patch_nax.cmake: expected NAX guard not found in ${_metal_cmake}; check MLX version bump")
  endif()
endif()
