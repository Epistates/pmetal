//! Reading and converting PyTorch checkpoints (`pytorch_model.bin`, `.pt`,
//! `.pth`) without running anything.
//!
//! The restricted memory-mapped reader ([`TorchArchive`], [`TorchDtype`],
//! [`TorchTensor`]) lives in `pmetal_core::torch` and is re-exported here for
//! compatibility. [`convert_pytorch_dir`] turns a model directory's pickles
//! into safetensors files next to them.

mod convert;
#[cfg(test)]
mod tests;

pub use convert::{convert_pytorch_dir, write_safetensors};
#[cfg(any(test, feature = "testing"))]
#[doc(hidden)]
pub use pmetal_core::torch::testing;
pub use pmetal_core::torch::{TorchArchive, TorchDtype, TorchTensor, fuzz_unpickle};
