cmake_minimum_required(VERSION 3.16)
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

# Pinned to the commit of the v0.32.5 release (2026-11). Carries staged
# `affine_qmm_t_nax` split-K (#4682), fast FP4-to-half `fp_qmm_t` (#4709),
# `qmv_mma`/`qmv_nax` for 6-16 rows (#4712), `sdpa_split` mid-row kernels for
# speculative decoding (#4723), M1/M2 head_dim 256/512 SDPA fixes (#4708/#4719),
# distributed ring data-race fix (#4737), `gated_delta_update` f32 `g`/`beta`
# (#4760), softmax/rms_norm grid truncation fix (#4717), and strided_scan OOB
# fix (#4430). A commit, not the tag, so the pin cannot move. `just deps-check`
# reports how far this is behind main and the latest tag. build.rs's
# BUNDLED_MLX_GIT_TAG must name the same commit.
FetchContent_Declare(
  mlx
  GIT_REPOSITORY "https://github.com/ml-explore/mlx.git"
  GIT_TAG cfc675e9e59cb6ee29a647cf8fe87ef844eff879)
FetchContent_MakeAvailable(mlx)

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
