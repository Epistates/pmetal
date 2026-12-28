//! Zero-copy buffer-protocol and DLPack export helper backed by
//! `pmetal_runtime::ExternalBufferView`.
//!
//! `ExternalBuffer` wraps an immutable, evaluated, row-contiguous MLX
//! `InlineArray` and exposes its unified-memory backing buffer without CPU
//! copies through:
//! - Python's read-only buffer protocol (`memoryview(buf)`), and
//! - DLPack (`__dlpack__` / `__dlpack_device__`, CPU device `(1, 0)`).

use std::ffi::{c_char, c_int, c_void};
use std::sync::Arc;

use pmetal_runtime::inline_array::{ExternalBufferView, InlineArray};
use pyo3::exceptions::{PyBufferError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;

const DL_DEVICE_CPU: i32 = 1;
const DL_DTYPE_INT: u8 = 0;
const DL_DTYPE_UINT: u8 = 1;
const DL_DTYPE_FLOAT: u8 = 2;
const DL_DTYPE_BFLOAT: u8 = 4;

#[repr(C)]
struct DLDevice {
    device_type: i32,
    device_id: i32,
}

#[repr(C)]
struct DLDataType {
    code: u8,
    bits: u8,
    lanes: u16,
}

#[repr(C)]
struct DLTensor {
    data: *mut c_void,
    device: DLDevice,
    ndim: i32,
    dtype: DLDataType,
    shape: *mut i64,
    strides: *mut i64,
    byte_offset: u64,
}

#[repr(C)]
struct DLManagedTensor {
    dl_tensor: DLTensor,
    manager_ctx: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

/// Keeps the backing `InlineArray`, shape, and strides alive until the DLPack
/// consumer invokes `deleter`.
struct DlPackOwner {
    _array: Arc<InlineArray>,
    _shape: Box<[i64]>,
    _strides: Box<[i64]>,
}

#[allow(unsafe_code)]
unsafe extern "C" fn dlpack_deleter(managed: *mut DLManagedTensor) {
    if managed.is_null() {
        return;
    }
    // SAFETY: `managed` was allocated via `Box::into_raw` in `__dlpack__`, and
    // `manager_ctx` was allocated via `Box::into_raw(Box::new(DlPackOwner { .. }))`.
    // The DLPack contract guarantees `deleter` is called at most once.
    unsafe {
        let ctx = (*managed).manager_ctx as *mut DlPackOwner;
        if !ctx.is_null() {
            drop(Box::from_raw(ctx));
        }
        drop(Box::from_raw(managed));
    }
}

#[allow(unsafe_code)]
unsafe extern "C" fn dlpack_capsule_destructor(capsule: *mut ffi::PyObject) {
    let name = c"dltensor";
    // SAFETY: `capsule` is the live PyCapsule being destroyed by CPython.
    // `PyCapsule_IsValid` returns 0 without setting an exception when the
    // capsule has already been consumed (renamed to `"used_dltensor"`) or holds
    // a null pointer, preserving any active Python exception.
    unsafe {
        if ffi::PyCapsule_IsValid(capsule, name.as_ptr()) == 0 {
            return;
        }
        let ptr = ffi::PyCapsule_GetPointer(capsule, name.as_ptr());
        if ptr.is_null() {
            return;
        }
        let managed = ptr as *mut DLManagedTensor;
        if let Some(deleter) = (*managed).deleter {
            deleter(managed);
        }
    }
}

fn dtype_metadata(dtype_code: i32) -> PyResult<(&'static str, DLDataType, usize)> {
    match dtype_code {
        1 => Ok((
            "u8",
            DLDataType {
                code: DL_DTYPE_UINT,
                bits: 8,
                lanes: 1,
            },
            1,
        )),
        2 => Ok((
            "u16",
            DLDataType {
                code: DL_DTYPE_UINT,
                bits: 16,
                lanes: 1,
            },
            2,
        )),
        3 => Ok((
            "u32",
            DLDataType {
                code: DL_DTYPE_UINT,
                bits: 32,
                lanes: 1,
            },
            4,
        )),
        4 => Ok((
            "u64",
            DLDataType {
                code: DL_DTYPE_UINT,
                bits: 64,
                lanes: 1,
            },
            8,
        )),
        5 => Ok((
            "i8",
            DLDataType {
                code: DL_DTYPE_INT,
                bits: 8,
                lanes: 1,
            },
            1,
        )),
        6 => Ok((
            "i16",
            DLDataType {
                code: DL_DTYPE_INT,
                bits: 16,
                lanes: 1,
            },
            2,
        )),
        7 => Ok((
            "i32",
            DLDataType {
                code: DL_DTYPE_INT,
                bits: 32,
                lanes: 1,
            },
            4,
        )),
        8 => Ok((
            "i64",
            DLDataType {
                code: DL_DTYPE_INT,
                bits: 64,
                lanes: 1,
            },
            8,
        )),
        9 => Ok((
            "f16",
            DLDataType {
                code: DL_DTYPE_FLOAT,
                bits: 16,
                lanes: 1,
            },
            2,
        )),
        10 => Ok((
            "f32",
            DLDataType {
                code: DL_DTYPE_FLOAT,
                bits: 32,
                lanes: 1,
            },
            4,
        )),
        11 => Ok((
            "bf16",
            DLDataType {
                code: DL_DTYPE_BFLOAT,
                bits: 16,
                lanes: 1,
            },
            2,
        )),
        other => Err(PyValueError::new_err(format!(
            "unsupported dtype code for ExternalBuffer: {other}"
        ))),
    }
}

fn buffer_format_cstr(dtype_name: &str) -> &'static [u8] {
    match dtype_name {
        "u8" => b"B\0",
        "u16" => b"H\0",
        "u32" => b"I\0",
        "u64" => b"Q\0",
        "i8" => b"b\0",
        "i16" => b"h\0",
        "i32" => b"i\0",
        "i64" => b"q\0",
        "f16" => b"e\0",
        "f32" => b"f\0",
        "bf16" => b"H\0",
        _ => b"B\0",
    }
}

fn contiguous_strides_elems(shape: &[i64]) -> Vec<i64> {
    let mut strides = vec![1i64; shape.len()];
    for i in (0..shape.len()).rev().skip(1) {
        strides[i] = strides[i + 1].saturating_mul(shape[i + 1]);
    }
    strides
}

fn contiguous_strides_bytes(shape: &[i64], itemsize: usize) -> Vec<isize> {
    contiguous_strides_elems(shape)
        .into_iter()
        .map(|s| (s as isize).saturating_mul(itemsize as isize))
        .collect()
}

/// An immutable, zero-copy view over an evaluated, row-contiguous unified-memory buffer.
///
/// Implements the read-only Python buffer protocol (`memoryview(buf)`) and
/// DLPack (`__dlpack__`, `__dlpack_device__`) without copying tensor data.
#[pyclass(name = "ExternalBuffer", module = "pmetal", frozen)]
pub struct PyExternalBuffer {
    array: Arc<InlineArray>,
    view: ExternalBufferView,
    shape: Box<[i64]>,
    strides_bytes: Box<[isize]>,
    dtype_name: &'static str,
    dl_dtype: DLDataType,
    itemsize: usize,
}

// SAFETY: `PyExternalBuffer` only holds an evaluated, immutable `Arc<InlineArray>`
// (`InlineArray` is `Send + Sync`) and raw pointers that reference its backing
// immutable unified-memory buffer for as long as `array` is alive.
#[allow(unsafe_code)]
unsafe impl Send for PyExternalBuffer {}
#[allow(unsafe_code)]
unsafe impl Sync for PyExternalBuffer {}

impl PyExternalBuffer {
    /// Wrap an already-evaluated, row-contiguous `InlineArray`.
    pub(crate) fn from_inline_array(array: InlineArray) -> PyResult<Self> {
        let view = array.external_buffer_view().ok_or_else(|| {
            PyValueError::new_err("array must be evaluated, row-contiguous, and buffer-backed")
        })?;
        let (dtype_name, dl_dtype, itemsize) = dtype_metadata(array.dtype_raw())?;
        let shape: Box<[i64]> = array
            .shape()
            .iter()
            .map(|&d| i64::from(d))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let strides_bytes = contiguous_strides_bytes(&shape, itemsize).into_boxed_slice();
        Ok(Self {
            array: Arc::new(array),
            view,
            shape,
            strides_bytes,
            dtype_name,
            dl_dtype,
            itemsize,
        })
    }
}

#[pymethods]
impl PyExternalBuffer {
    /// Create an evaluated contiguous float32 buffer from Python values and shape.
    #[staticmethod]
    fn from_f32(py: Python<'_>, values: Vec<f32>, shape: Vec<i32>) -> PyResult<Self> {
        if shape.iter().any(|&d| d < 0) {
            return Err(PyValueError::new_err(
                "shape dimensions must be non-negative",
            ));
        }
        let expected: usize = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
            .ok_or_else(|| PyValueError::new_err("shape overflows element count"))?;
        if expected != values.len() {
            return Err(PyValueError::new_err(format!(
                "shape {shape:?} expects {expected} elements, got {}",
                values.len()
            )));
        }
        crate::system::init_device(py)?;
        let array = py.detach(|| {
            let arr = InlineArray::from_f32_slice(&values, &shape);
            arr.eval();
            arr
        });
        Self::from_inline_array(array)
    }

    /// Tensor shape.
    #[getter]
    fn shape(&self) -> Vec<i64> {
        self.shape.to_vec()
    }

    /// Element dtype name (e.g. `"f32"`, `"f16"`, `"bf16"`).
    #[getter]
    fn dtype(&self) -> &'static str {
        self.dtype_name
    }

    /// Total logical size in bytes.
    #[getter]
    fn nbytes(&self) -> usize {
        self.view.nbytes
    }

    /// Byte offset inside the backing allocation.
    #[getter]
    fn byte_offset(&self) -> usize {
        self.view.byte_offset
    }

    /// Whether a Metal buffer handle backs this view.
    #[getter]
    fn has_metal_buffer(&self) -> bool {
        !self.view.mtl_buffer.is_null()
    }

    /// Return a copied `bytes` object of the buffer's contents.
    #[allow(unsafe_code)]
    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, pyo3::types::PyBytes> {
        // SAFETY: `self.array` keeps the immutable, evaluated unified-memory
        // buffer alive for the duration of this call.
        let slice = unsafe { self.view.as_bytes() };
        pyo3::types::PyBytes::new(py, slice)
    }

    /// DLPack device tuple `(device_type, device_id)` — `(1, 0)` for unified CPU memory.
    fn __dlpack_device__(&self) -> (i32, i32) {
        (DL_DEVICE_CPU, 0)
    }

    /// Export a zero-copy DLPack `"dltensor"` capsule.
    #[pyo3(signature = (*, stream=None))]
    #[allow(unsafe_code)]
    fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        stream: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _ = stream;
        let shape = self.shape.clone();
        let strides = contiguous_strides_elems(&shape).into_boxed_slice();
        let mut owner = Box::new(DlPackOwner {
            _array: self.array.clone(),
            _shape: shape,
            _strides: strides,
        });
        let shape_ptr = owner._shape.as_mut_ptr();
        let strides_ptr = owner._strides.as_mut_ptr();
        let ndim = i32::try_from(owner._shape.len())
            .map_err(|_| PyValueError::new_err("tensor rank exceeds i32::MAX"))?;
        let manager_ctx = Box::into_raw(owner) as *mut c_void;
        let managed = Box::new(DLManagedTensor {
            dl_tensor: DLTensor {
                data: self.view.data_ptr as *mut c_void,
                device: DLDevice {
                    device_type: DL_DEVICE_CPU,
                    device_id: 0,
                },
                ndim,
                dtype: DLDataType {
                    code: self.dl_dtype.code,
                    bits: self.dl_dtype.bits,
                    lanes: self.dl_dtype.lanes,
                },
                shape: shape_ptr,
                strides: strides_ptr,
                byte_offset: self.view.byte_offset as u64,
            },
            manager_ctx,
            deleter: Some(dlpack_deleter),
        });
        let managed_ptr = Box::into_raw(managed) as *mut c_void;
        // SAFETY: `managed_ptr` is uniquely owned and `dlpack_capsule_destructor`
        // frees it if the capsule is never consumed by a DLPack reader. The
        // capsule stores the name pointer without copying, so it must be `'static`.
        let capsule_ptr = unsafe {
            ffi::PyCapsule_New(
                managed_ptr,
                c"dltensor".as_ptr(),
                Some(dlpack_capsule_destructor),
            )
        };
        if capsule_ptr.is_null() {
            // SAFETY: `PyCapsule_New` failed, so ownership was not transferred.
            unsafe {
                dlpack_deleter(managed_ptr as *mut DLManagedTensor);
            }
            return Err(PyErr::fetch(py));
        }
        // SAFETY: `capsule_ptr` is a newly created owned reference from `PyCapsule_New`.
        Ok(unsafe { Bound::from_owned_ptr(py, capsule_ptr) })
    }

    /// Expose a zero-copy read-only Python buffer view (`memoryview(buf)`).
    #[allow(unsafe_code)]
    unsafe fn __getbuffer__(
        slf: PyRef<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(PyBufferError::new_err("null Py_buffer view"));
        }
        if (flags & ffi::PyBUF_WRITABLE) == ffi::PyBUF_WRITABLE {
            return Err(PyBufferError::new_err("ExternalBuffer is read-only"));
        }
        let buf_ptr = {
            // SAFETY: `slf.array` holds the evaluated immutable backing buffer
            // alive, and `view.obj` retains a strong ref to `slf`.
            unsafe { (slf.view.data_ptr as *const u8).add(slf.view.byte_offset) as *mut c_void }
        };
        let format = buffer_format_cstr(slf.dtype_name).as_ptr() as *mut c_char;
        let use_format = (flags & ffi::PyBUF_FORMAT) == ffi::PyBUF_FORMAT;
        let use_nd = (flags & ffi::PyBUF_ND) == ffi::PyBUF_ND;
        let use_strides = (flags & ffi::PyBUF_STRIDES) == ffi::PyBUF_STRIDES;
        let ndim = c_int::try_from(slf.shape.len())
            .map_err(|_| PyBufferError::new_err("tensor rank exceeds c_int::MAX"))?;

        // SAFETY: `view` is a valid caller-owned `Py_buffer`; `slf` is kept alive
        // by storing a new strong reference in `(*view).obj`. The backing `shape`,
        // `strides_bytes`, and `array` inside `PyExternalBuffer` are immutable (`frozen`).
        unsafe {
            (*view).obj = ffi::Py_NewRef(slf.as_ptr());
            (*view).buf = buf_ptr;
            (*view).len = slf.view.nbytes as isize;
            (*view).readonly = 1;
            (*view).itemsize = if use_format || use_nd {
                slf.itemsize as isize
            } else {
                1
            };
            (*view).format = if use_format {
                format
            } else {
                std::ptr::null_mut()
            };
            (*view).ndim = if use_nd { ndim } else { 0 };
            (*view).shape = if use_nd {
                slf.shape.as_ptr() as *mut ffi::Py_ssize_t
            } else {
                std::ptr::null_mut()
            };
            (*view).strides = if use_strides {
                slf.strides_bytes.as_ptr() as *mut ffi::Py_ssize_t
            } else {
                std::ptr::null_mut()
            };
            (*view).suboffsets = std::ptr::null_mut();
            (*view).internal = std::ptr::null_mut();
        }
        Ok(())
    }

    #[allow(unsafe_code)]
    unsafe fn __releasebuffer__(&self, _view: *mut ffi::Py_buffer) {
        // Backing `array`, `shape`, and `strides_bytes` are immutable and owned
        // by `self`, which CPython keeps alive via `view.obj` until release.
    }

    fn __repr__(&self) -> String {
        format!(
            "ExternalBuffer(shape={:?}, dtype={:?}, nbytes={})",
            self.shape, self.dtype_name, self.view.nbytes
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_buffer_format_matches_two_byte_itemsize() {
        let (name, dl_dtype, itemsize) = dtype_metadata(11).unwrap();
        assert_eq!(name, "bf16");
        assert_eq!(dl_dtype.code, DL_DTYPE_BFLOAT);
        assert_eq!(dl_dtype.bits, 16);
        assert_eq!(itemsize, 2);
        assert_eq!(buffer_format_cstr(name), b"H\0");
    }
}
