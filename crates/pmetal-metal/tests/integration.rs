//! Consolidated integration test harness.
//!
//! Compiling every integration test module into one binary avoids linking
//! static MLX / Metal libraries dozens of times per crate.

#[cfg(feature = "ane")]
mod ane_extend;
#[cfg(feature = "ane")]
mod ane_lm;
#[cfg(feature = "ane")]
mod ane_training_e2e;
mod device_agreement;
mod dw_gemm_reference;
