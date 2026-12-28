//! Optional external linear-layer acceleration hook (e.g. Metal 4 / custom GEMV).
//!
//! Downstream crates may register an [`ExternalLinearAccelerator`] via
//! [`register_external_linear_accelerator`]. When registered,
//! [`Linear::forward_local`](crate::compat::Linear) consults it **only** for
//! non-traced inference inputs outside training mode, and falls back cleanly to
//! MLX whenever the accelerator returns `None`.

use crate::InlineArray;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};

/// External acceleration backend for dense matmul and affine quantized GEMV.
pub trait ExternalLinearAccelerator: Send + Sync {
    /// Attempt to compute `x @ w^T`. Return `None` to fall back to MLX.
    fn try_matmul(&self, x: &InlineArray, w: &InlineArray) -> Option<InlineArray>;

    /// Attempt to compute affine quantized `x @ dequant(w, scales, biases)^T`.
    /// Return `None` to fall back to MLX.
    fn try_quant_gemv(
        &self,
        x: &InlineArray,
        w: &InlineArray,
        scales: &InlineArray,
        biases: &InlineArray,
        bits: i32,
        group_size: i32,
    ) -> Option<InlineArray>;
}

static REGISTERED: AtomicBool = AtomicBool::new(false);
static ACCELERATOR: RwLock<Option<Arc<dyn ExternalLinearAccelerator>>> = RwLock::new(None);

/// Register (or replace) the process-wide external linear accelerator.
pub fn register_external_linear_accelerator(accelerator: Arc<dyn ExternalLinearAccelerator>) {
    if let Ok(mut guard) = ACCELERATOR.write() {
        *guard = Some(accelerator);
        REGISTERED.store(true, Ordering::Release);
    }
}

/// Remove any registered external linear accelerator.
pub fn clear_external_linear_accelerator() {
    if let Ok(mut guard) = ACCELERATOR.write() {
        *guard = None;
        REGISTERED.store(false, Ordering::Release);
    }
}

/// Attempt dense `x @ w^T` via the registered external accelerator.
#[inline]
pub(crate) fn try_external_matmul(x: &InlineArray, w: &InlineArray) -> Option<InlineArray> {
    if !REGISTERED.load(Ordering::Acquire) {
        return None;
    }
    let accel = ACCELERATOR.read().ok()?.clone()?;
    accel.try_matmul(x, w)
}

/// Attempt affine quantized GEMV via the registered external accelerator.
#[inline]
pub(crate) fn try_external_quant_gemv(
    x: &InlineArray,
    w: &InlineArray,
    scales: &InlineArray,
    biases: &InlineArray,
    bits: i32,
    group_size: i32,
) -> Option<InlineArray> {
    if !REGISTERED.load(Ordering::Acquire) {
        return None;
    }
    let accel = ACCELERATOR.read().ok()?.clone()?;
    accel.try_quant_gemv(x, w, scales, biases, bits, group_size)
}
