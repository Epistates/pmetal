cmake_minimum_required(VERSION 3.18)
project(pmetal_runtime_mlx LANGUAGES CXX C)
set(CMAKE_CXX_STANDARD 20)

# Avoid DOWNLOAD_EXTRACT_TIMESTAMP warning on CMake >= 3.24
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()

include(FetchContent)

# ── Fetch MLX ──
set(MLX_BUILD_TESTS OFF)
set(MLX_BUILD_EXAMPLES OFF)
set(MLX_BUILD_BENCHMARKS OFF)
set(MLX_BUILD_PYTHON_BINDINGS OFF)

# Declare Apple's Metal-cpp 27.0.1 before MLX requests its default 26
# archive. FetchContent uses the first declaration and still honors
# FETCHCONTENT_SOURCE_DIR_METAL_CPP for disconnected builds.
FetchContent_Declare(
  metal_cpp
  URL https://codeload.github.com/apple/metal-cpp/tar.gz/8cdde68ae36a636c84cbb48ebcbc8f3b60251ea0
  URL_HASH SHA256=c2f3d57088cef7264feb68c9fc552ce46e269979360db9877b16e251af368a08)

# MLX 0.34.0 (main commit dc57a469, awaiting the v0.34.0 release tag). Pin the
# immutable commit and keep it in sync with BUNDLED_MLX_GIT_TAG in build.rs,
# which also keys the shared library cache.
# PATCH_COMMAND unlocks NAX JIT preambles on Metal 4 / SDK >= 26.2 builds
# without raising CMAKE_OSX_DEPLOYMENT_TARGET (leaving device.cpp's runtime
# `__builtin_available(macOS 26.2, ...)` guard intact). CMake skips
# PATCH_COMMAND when FETCHCONTENT_SOURCE_DIR_MLX supplies an external tree.
FetchContent_Declare(
  mlx
  GIT_REPOSITORY "https://github.com/ml-explore/mlx.git"
  GIT_TAG dc57a4699930bb992b7add01b652207a27971dea
  PATCH_COMMAND
    ${CMAKE_COMMAND}
    -DMLX_DIR=<SOURCE_DIR>
    -DMLX_BUILD_METAL=${MLX_BUILD_METAL}
    -DMLX_METAL_JIT=${MLX_METAL_JIT}
    -P ${CMAKE_CURRENT_SOURCE_DIR}/patch_nax.cmake)
FetchContent_MakeAvailable(mlx)

# Metal-cpp 27 provides the same std::hash specialization as MLX 0.34.
# Compile a build-local copy without the duplicate. Leave external source
# trees untouched, including offline builds with older Metal headers.
if(MLX_BUILD_METAL)
  FetchContent_GetProperties(metal_cpp)
  file(READ "${metal_cpp_SOURCE_DIR}/Foundation/NSSharedPtr.hpp" shared_ptr)
  if(shared_ptr MATCHES "struct hash<NS::SharedPtr<T>>")
    set(device "${mlx_SOURCE_DIR}/mlx/backend/metal/device.cpp")
    file(READ "${device}" source)
    string(REPLACE [=[template <typename T>
struct hash<NS::SharedPtr<T>> {
  size_t operator()(const NS::SharedPtr<T>& p) const {
    return std::hash<T*>{}(p.get());
  }
};]=] "" source "${source}")
    set(local_device "${CMAKE_CURRENT_BINARY_DIR}/device.cpp")
    file(CONFIGURE OUTPUT "${local_device}" CONTENT "${source}" @ONLY)
    get_target_property(sources mlx SOURCES)
    list(REMOVE_ITEM sources "${device}")
    set_property(TARGET mlx PROPERTY SOURCES "${sources};${local_device}")
  endif()
endif()

# ── Expose include dir and libmlx.a for the cc::Build step ──
# We build a tiny sentinel library so cmake --install gives us the lib dir.
add_library(pmetal_runtime_sentinel INTERFACE)
target_link_libraries(pmetal_runtime_sentinel INTERFACE mlx)

install(TARGETS pmetal_runtime_sentinel EXPORT PRuntimeTargets)

# Install libmlx.a so build.rs can find it
install(
  TARGETS mlx
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
)
