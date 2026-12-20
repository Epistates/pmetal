#![allow(unsafe_code)]

//! Custom Metal kernels (`mlx.fast.metal_kernel`).
//!
//! [`MetalKernel`] wraps a kernel *body* written in the Metal Shading
//! Language. MLX generates the function signature from the input and output
//! names, the array shapes the body reads (`x_shape`, `x_strides`, `x_ndim`
//! for an input named `x`, when the body mentions them) and the template
//! arguments, compiles it on first use, and caches it. The kernel runs in the
//! same lazy graph as every other op.
//!
//! A custom kernel has no gradient: MLX cannot differentiate through it, so
//! use one for inference paths and keep an op-based twin for training.

use super::{InlineArray, RawBuf};
use crate::compat::Dtype;
use crate::error::{RuntimeError, RuntimeResult, check_last_error};
use std::ffi::{CString, c_char, c_void};
use std::ptr::NonNull;
use std::sync::{Arc, OnceLock};

bridge_extern! {
    fn pmetal_runtime_metal_kernel_register(
        name: *const c_char,
        source: *const c_char,
        header: *const c_char,
        in_names: *const *const c_char,
        n_in: i32,
        out_names: *const *const c_char,
        n_out: i32,
        ensure_row_contiguous: bool,
    ) -> *const c_void;

    fn pmetal_runtime_metal_kernel_call(
        handle: *const c_void,
        outputs: *mut RawBuf,
        n_out: i32,
        inputs: *const *const RawBuf,
        n_in: i32,
        out_shapes: *const i32,
        out_ndims: *const i32,
        out_dtypes: *const i32,
        grid: *const i32,
        threadgroup: *const i32,
        tmpl_names: *const *const c_char,
        tmpl_name_lens: *const usize,
        tmpl_kinds: *const i32,
        tmpl_vals: *const i32,
        n_tmpl: i32,
    );
}

/// Inline stack capacity for kernel inputs, outputs, and template arguments
/// before falling back to a heap `Vec`.
const STACK_ARG_CAP: usize = 16;
/// Inline stack capacity for flattened output shape dimensions before falling
/// back to a heap `Vec` (covers 16 outputs × 4 dims each with zero heap allocs).
const STACK_SHAPE_CAP: usize = 64;

/// Tiny fixed-stack buffer with seamless heap fallback so `MetalKernel::call`
/// incurs zero intermediate heap allocations for `<= N` elements.
enum SmallBuf<T: Copy, const N: usize> {
    Stack { buf: [T; N], len: usize },
    Heap(Vec<T>),
}

impl<T: Copy, const N: usize> SmallBuf<T, N> {
    #[inline]
    fn new(cap: usize, fill: T) -> Self {
        if cap <= N {
            Self::Stack {
                buf: [fill; N],
                len: 0,
            }
        } else {
            Self::Heap(Vec::with_capacity(cap))
        }
    }

    #[inline]
    fn push(&mut self, value: T) {
        match self {
            Self::Stack { buf, len } if *len < N => {
                buf[*len] = value;
                *len += 1;
            }
            Self::Stack { buf, len } => {
                let mut v = Vec::with_capacity(*len + 1);
                v.extend_from_slice(&buf[..*len]);
                v.push(value);
                *self = Self::Heap(v);
            }
            Self::Heap(v) => v.push(value),
        }
    }

    #[inline]
    fn as_ptr(&self) -> *const T {
        match self {
            Self::Stack { buf, .. } => buf.as_ptr(),
            Self::Heap(v) => v.as_ptr(),
        }
    }
}

/// Process-lifetime, thread-safe opaque pointer to a heap-leaked
/// `mlx::core::fast::CustomKernelFunction`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct KernelHandle(NonNull<c_void>);

// SAFETY: The handle points to an immutable, heap-leaked
// `mlx::core::fast::CustomKernelFunction` whose internal `GeneratedSourceCache`
// is guarded by its own `std::mutex`, so concurrent invocation across threads
// is sound and the pointer remains valid for the lifetime of the process.
unsafe impl Send for KernelHandle {}
// SAFETY: see above.
unsafe impl Sync for KernelHandle {}

/// A template argument of a Metal kernel: an integer constant or a dtype
/// (usable in the body as a type, e.g. `T`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemplateArg {
    /// An `int` template parameter.
    Int(i32),
    /// A dtype, substituted as the corresponding Metal type.
    Dtype(Dtype),
}

/// A Metal kernel defined by the source of its body.
///
/// Kernels are cached process-wide by `name`, so the name must identify the
/// source: reusing a name for different source text is an error.
///
/// Once registered on first launch, the kernel holds a cached opaque handle to
/// MLX's `CustomKernelFunction` (shared across clones) so subsequent calls
/// bypass the global C++ registry mutex, map lookup, and shader-source check.
#[derive(Debug, Clone)]
pub struct MetalKernel {
    name: CString,
    source: CString,
    header: CString,
    input_names: Vec<CString>,
    output_names: Vec<CString>,
    ensure_row_contiguous: bool,
    handle: Arc<OnceLock<KernelHandle>>,
}

fn c_string(what: &str, s: &str) -> RuntimeResult<CString> {
    CString::new(s).map_err(|_| {
        RuntimeError::CxxException(format!("[metal_kernel] {what} contains a NUL byte"))
    })
}

impl MetalKernel {
    /// Define a kernel.
    ///
    /// * `name` - a unique kernel name.
    /// * `input_names` / `output_names` - the names the body refers to its
    ///   buffers by.
    /// * `source` - the kernel body.
    /// * `header` - declarations placed before the generated function (helper
    ///   functions, `#include`s); may be empty.
    pub fn new(
        name: &str,
        input_names: &[&str],
        output_names: &[&str],
        source: &str,
        header: &str,
    ) -> RuntimeResult<Self> {
        Ok(Self {
            name: c_string("kernel name", name)?,
            source: c_string("kernel source", source)?,
            header: c_string("kernel header", header)?,
            input_names: input_names
                .iter()
                .map(|n| c_string("input name", n))
                .collect::<RuntimeResult<_>>()?,
            output_names: output_names
                .iter()
                .map(|n| c_string("output name", n))
                .collect::<RuntimeResult<_>>()?,
            ensure_row_contiguous: true,
            handle: Arc::new(OnceLock::new()),
        })
    }

    /// Allow inputs that are not row-contiguous (the body then reads
    /// `x_strides`). The default makes MLX copy them first.
    pub fn allow_strided_inputs(mut self) -> Self {
        self.ensure_row_contiguous = false;
        self.handle = Arc::new(OnceLock::new());
        self
    }

    /// Register this kernel with the C++ runtime once and cache its opaque
    /// `CustomKernelFunction` handle.
    fn resolve_handle(&self) -> RuntimeResult<KernelHandle> {
        if let Some(&handle) = self.handle.get() {
            return Ok(handle);
        }
        let mut in_names =
            SmallBuf::<*const c_char, STACK_ARG_CAP>::new(self.input_names.len(), std::ptr::null());
        for s in &self.input_names {
            in_names.push(s.as_ptr());
        }
        let mut out_names = SmallBuf::<*const c_char, STACK_ARG_CAP>::new(
            self.output_names.len(),
            std::ptr::null(),
        );
        for s in &self.output_names {
            out_names.push(s.as_ptr());
        }
        // SAFETY: all CString pointers remain valid for the duration of the call;
        // C++ catches all exceptions and reports them on the thread-local channel.
        let raw = crate::expect_runtime_errors(|| unsafe {
            pmetal_runtime_metal_kernel_register(
                self.name.as_ptr(),
                self.source.as_ptr(),
                self.header.as_ptr(),
                in_names.as_ptr(),
                self.input_names.len() as i32,
                out_names.as_ptr(),
                self.output_names.len() as i32,
                self.ensure_row_contiguous,
            )
        });
        check_last_error()?;
        let ptr = NonNull::new(raw.cast_mut()).ok_or_else(|| {
            RuntimeError::CxxException(format!(
                "[metal_kernel] registration for {:?} returned a null handle",
                self.name
            ))
        })?;
        let handle = KernelHandle(ptr);
        // If two threads raced on the first call, C++ returns the exact same
        // process-lifetime pointer to both; ignoring `Err` here is lossless.
        let _ = self.handle.set(handle);
        Ok(handle)
    }

    /// Launch the kernel.
    ///
    /// * `inputs` - one array per input name, in order.
    /// * `outputs` - `(shape, dtype)` of each output, in order.
    /// * `grid` - total thread count per dimension (`dispatchThreads`).
    /// * `threadgroup` - threads per threadgroup.
    /// * `template` - template arguments by name.
    ///
    /// Returns the output arrays, lazily: they are computed when evaluated.
    pub fn call(
        &self,
        inputs: &[&InlineArray],
        outputs: &[(&[i32], Dtype)],
        grid: [i32; 3],
        threadgroup: [i32; 3],
        template: &[(&str, TemplateArg)],
    ) -> RuntimeResult<Vec<InlineArray>> {
        if inputs.len() != self.input_names.len() || outputs.len() != self.output_names.len() {
            return Err(RuntimeError::CxxException(format!(
                "kernel {:?} takes {} inputs and {} outputs, got {} and {}",
                self.name,
                self.input_names.len(),
                self.output_names.len(),
                inputs.len(),
                outputs.len()
            )));
        }

        let handle = self.resolve_handle()?;

        let mut input_ptrs =
            SmallBuf::<*const RawBuf, STACK_ARG_CAP>::new(inputs.len(), std::ptr::null());
        for a in inputs {
            input_ptrs.push(&a.raw as *const RawBuf);
        }

        let total_shape_dims: usize = outputs.iter().map(|(s, _)| s.len()).sum();
        let mut shapes = SmallBuf::<i32, STACK_SHAPE_CAP>::new(total_shape_dims, 0);
        let mut ndims = SmallBuf::<i32, STACK_ARG_CAP>::new(outputs.len(), 0);
        let mut dtypes = SmallBuf::<i32, STACK_ARG_CAP>::new(outputs.len(), 0);
        for (shape, dtype) in outputs {
            for &dim in *shape {
                shapes.push(dim);
            }
            ndims.push(shape.len() as i32);
            dtypes.push(dtype.as_i32());
        }

        let mut tmpl_ptrs =
            SmallBuf::<*const c_char, STACK_ARG_CAP>::new(template.len(), std::ptr::null());
        let mut tmpl_lens = SmallBuf::<usize, STACK_ARG_CAP>::new(template.len(), 0);
        let mut kinds = SmallBuf::<i32, STACK_ARG_CAP>::new(template.len(), 0);
        let mut vals = SmallBuf::<i32, STACK_ARG_CAP>::new(template.len(), 0);
        for (name, arg) in template {
            if name.as_bytes().contains(&0) {
                return Err(RuntimeError::CxxException(
                    "[metal_kernel] template name contains a NUL byte".to_string(),
                ));
            }
            tmpl_ptrs.push(name.as_ptr().cast::<c_char>());
            tmpl_lens.push(name.len());
            let (k, v) = match arg {
                TemplateArg::Int(v) => (0, *v),
                TemplateArg::Dtype(d) => (1, d.as_i32()),
            };
            kinds.push(k);
            vals.push(v);
        }

        let mut arrays: Vec<InlineArray> = Vec::with_capacity(outputs.len());
        // SAFETY: `InlineArray` is `#[repr(transparent)]` over `RawBuf` (checked
        // statically in `inline_array/mod.rs`). `arrays` has capacity for
        // `outputs.len()` elements; all pointers stay valid for the duration of
        // the call; C++ initializes all `outputs.len()` slots on every path
        // (with valid placeholders on exception), so `set_len(outputs.len())`
        // exposes only initialized `InlineArray` values.
        crate::expect_runtime_errors(|| unsafe {
            pmetal_runtime_metal_kernel_call(
                handle.0.as_ptr().cast_const(),
                arrays.as_mut_ptr().cast::<RawBuf>(),
                outputs.len() as i32,
                input_ptrs.as_ptr(),
                inputs.len() as i32,
                shapes.as_ptr(),
                ndims.as_ptr(),
                dtypes.as_ptr(),
                grid.as_ptr(),
                threadgroup.as_ptr(),
                tmpl_ptrs.as_ptr(),
                tmpl_lens.as_ptr(),
                kinds.as_ptr(),
                vals.as_ptr(),
                template.len() as i32,
            );
            arrays.set_len(outputs.len());
        });
        check_last_error()?;
        Ok(arrays)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_buf_uses_stack_within_cap_and_heap_beyond() {
        let mut stack_buf = SmallBuf::<i32, STACK_ARG_CAP>::new(STACK_ARG_CAP, 0);
        for i in 0..STACK_ARG_CAP {
            stack_buf.push(i as i32);
        }
        assert!(matches!(stack_buf, SmallBuf::Stack { len: 16, .. }));

        // Pushing past inline capacity promotes seamlessly to heap.
        stack_buf.push(99);
        assert!(matches!(stack_buf, SmallBuf::Heap(ref v) if v.len() == 17 && v[16] == 99));

        let mut heap_buf = SmallBuf::<i32, STACK_ARG_CAP>::new(20, 0);
        assert!(matches!(heap_buf, SmallBuf::Heap(_)));
        for i in 0..20 {
            heap_buf.push(i);
        }
        assert!(matches!(heap_buf, SmallBuf::Heap(ref v) if v.len() == 20 && v[19] == 19));
    }

    #[test]
    fn cached_handle_fast_path_reuses_handle_across_calls_and_clones() {
        const SRC: &str = r#"
            uint i = thread_position_in_grid.x;
            if (i < x_shape[0]) {
                out[i] = x[i] + static_cast<T>(BIAS);
            }
        "#;
        let kernel = MetalKernel::new("runtime_unit_cached_handle_add", &["x"], &["out"], SRC, "")
            .expect("kernel definition");
        assert!(
            kernel.handle.get().is_none(),
            "handle is populated lazily on first call"
        );
        let cloned = kernel.clone();

        let x = InlineArray::from_f32_slice(&[1.0, 2.0, 3.0, 4.0], &[4]);
        for iter in 0..8 {
            let out = kernel
                .call(
                    &[&x],
                    &[(&[4], Dtype::Float32)],
                    [4, 1, 1],
                    [4, 1, 1],
                    &[
                        ("T", TemplateArg::Dtype(Dtype::Float32)),
                        ("BIAS", TemplateArg::Int(iter)),
                    ],
                )
                .expect("kernel call");
            let got = out[0].as_slice::<f32>();
            let want: Vec<f32> = [1.0, 2.0, 3.0, 4.0]
                .iter()
                .map(|v| v + iter as f32)
                .collect();
            assert_eq!(got, want.as_slice(), "iter {iter}");
        }

        let h1 = *kernel.handle.get().expect("handle cached after calls");
        let h2 = *cloned.handle.get().expect("clone shares cached handle");
        assert_eq!(h1, h2);
        crate::check_unobserved_error().expect("no bridge op failed");
    }

    #[test]
    fn more_than_sixteen_inputs_uses_heap_fallback_cleanly() {
        // 18 inputs (> STACK_ARG_CAP = 16) exercises the heap fallback path
        // for both `in_names` registration and `input_ptrs` dispatch.
        const NAMES: [&str; 18] = [
            "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8", "a9", "a10", "a11", "a12", "a13",
            "a14", "a15", "a16", "a17",
        ];
        const SRC: &str = r#"
            uint i = thread_position_in_grid.x;
            if (i < a0_shape[0]) {
                out[i] = a0[i] + a1[i] + a2[i] + a3[i] + a4[i] + a5[i]
                       + a6[i] + a7[i] + a8[i] + a9[i] + a10[i] + a11[i]
                       + a12[i] + a13[i] + a14[i] + a15[i] + a16[i] + a17[i];
            }
        "#;
        let kernel = MetalKernel::new(
            "runtime_unit_sum18_heap_fallback",
            &NAMES,
            &["out"],
            SRC,
            "",
        )
        .expect("18-input kernel");

        let arrays: Vec<InlineArray> = (1..=18)
            .map(|k| InlineArray::from_f32_slice(&[k as f32, (k * 2) as f32], &[2]))
            .collect();
        let refs: Vec<&InlineArray> = arrays.iter().collect();
        let out = kernel
            .call(&refs, &[(&[2], Dtype::Float32)], [2, 1, 1], [2, 1, 1], &[])
            .expect("18-input call");
        // sum(1..=18) = 171
        assert_eq!(out[0].as_slice::<f32>(), &[171.0, 342.0]);
        crate::check_unobserved_error().expect("no bridge op failed");
    }

    #[test]
    fn allow_strided_inputs_registers_without_self_conflict() {
        const SRC: &str = r#"
            uint i = thread_position_in_grid.x;
            if (i < x_shape[0]) {
                out[i] = x[i * x_strides[0]];
            }
        "#;
        let kernel = MetalKernel::new("runtime_unit_strided_copy", &["x"], &["out"], SRC, "")
            .expect("strided kernel")
            .allow_strided_inputs();

        // `[8, 2]` transposed to `[2, 8]`, taking row 0 gives 8 elements with stride 2.
        let data: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let base = InlineArray::from_f32_slice(&data, &[8, 2]);
        let col = base
            .transpose_axes(&[1, 0])
            .slice(&[0, 0], &[1, 8])
            .squeeze(0);
        let out = kernel
            .call(
                &[&col],
                &[(&[8], Dtype::Float32)],
                [8, 1, 1],
                [8, 1, 1],
                &[],
            )
            .expect("strided call");
        assert_eq!(
            out[0].as_slice::<f32>(),
            &[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]
        );
        crate::check_unobserved_error().expect("no bridge op failed");
    }
}
