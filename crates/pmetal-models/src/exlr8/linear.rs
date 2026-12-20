use pmetal_runtime::compat::{Array, Dtype, Exception};
use pmetal_runtime::exlr8_kernel::{
    EXLR8_TILE_SIZE, Exlr8Version, default_codebook, exlr8_dequant, exlr8_gemv, exlr8_matmul,
    exlr8_quantize_cpu,
};

use super::format::Exlr8Error;

/// Linear projection backed by EXLR8 v2/v4 trellis-quantized weights executing
/// via `pmetal_runtime::exlr8_kernel`'s fused Metal kernels.
#[derive(Debug, Clone)]
pub struct Exlr8Linear {
    pub version: Exlr8Version,
    pub out_features: usize,
    pub in_features: usize,
    pub group_size: usize,
    pub packed: Array,
    pub scales: Array,
    pub codebook: Array,
    pub bias: Option<Array>,
    pub compute_dtype: Dtype,
}

impl Exlr8Linear {
    /// Construct and validate an [`Exlr8Linear`] layer from device arrays.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        version: Exlr8Version,
        out_features: usize,
        in_features: usize,
        group_size: usize,
        packed: Array,
        scales: Array,
        codebook: Array,
        bias: Option<Array>,
        compute_dtype: Dtype,
    ) -> Result<Self, Exlr8Error> {
        if !matches!(
            compute_dtype,
            Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16
        ) {
            return Err(Exlr8Error::InvalidDtype {
                tensor: "compute_dtype".to_string(),
                expected: "Float32 | Float16 | Bfloat16",
                actual: format!("{compute_dtype:?}"),
            });
        }
        if group_size == 0
            || !group_size.is_multiple_of(EXLR8_TILE_SIZE)
            || out_features == 0
            || in_features == 0
            || !in_features.is_multiple_of(group_size)
        {
            return Err(Exlr8Error::InvalidShape {
                tensor: "exlr8_linear".to_string(),
                expected: vec![out_features.max(1), group_size.max(EXLR8_TILE_SIZE)],
                actual: vec![out_features, in_features],
            });
        }
        let words_per_row = version
            .expected_words_per_row(in_features)
            .map_err(|e| Exlr8Error::Runtime(e.to_string()))?;
        let groups_per_row = in_features / group_size;

        if packed.dtype() != Dtype::Uint32 {
            return Err(Exlr8Error::InvalidDtype {
                tensor: "packed".to_string(),
                expected: "Uint32",
                actual: format!("{:?}", packed.dtype()),
            });
        }
        if packed.shape() != [out_features as i32, words_per_row as i32] {
            return Err(Exlr8Error::InvalidShape {
                tensor: "packed".to_string(),
                expected: vec![out_features, words_per_row],
                actual: packed.shape().iter().map(|&d| d.max(0) as usize).collect(),
            });
        }
        if scales.shape() != [out_features as i32, groups_per_row as i32] {
            return Err(Exlr8Error::InvalidShape {
                tensor: "scales".to_string(),
                expected: vec![out_features, groups_per_row],
                actual: scales.shape().iter().map(|&d| d.max(0) as usize).collect(),
            });
        }
        if codebook.shape() != [version.codebook_len() as i32] {
            return Err(Exlr8Error::InvalidShape {
                tensor: "codebook".to_string(),
                expected: vec![version.codebook_len()],
                actual: codebook
                    .shape()
                    .iter()
                    .map(|&d| d.max(0) as usize)
                    .collect(),
            });
        }
        if let Some(ref b) = bias
            && b.shape() != [out_features as i32]
        {
            return Err(Exlr8Error::InvalidShape {
                tensor: "bias".to_string(),
                expected: vec![out_features],
                actual: b.shape().iter().map(|&d| d.max(0) as usize).collect(),
            });
        }

        Ok(Self {
            version,
            out_features,
            in_features,
            group_size,
            packed,
            scales,
            codebook,
            bias,
            compute_dtype,
        })
    }

    /// Quantize a dense FP32 weight matrix `[out_features, in_features]` into an
    /// executable [`Exlr8Linear`] layer.
    #[allow(clippy::too_many_arguments)]
    pub fn from_dense_f32(
        version: Exlr8Version,
        weights: &[f32],
        out_features: usize,
        in_features: usize,
        group_size: usize,
        codebook: Option<&[f32]>,
        bias: Option<&[f32]>,
        compute_dtype: Dtype,
    ) -> Result<Self, Exlr8Error> {
        let cb_owned;
        let cb = match codebook {
            Some(c) => c,
            None => {
                cb_owned = default_codebook(version);
                &cb_owned
            }
        };
        let (packed_vec, scales_vec) =
            exlr8_quantize_cpu(version, weights, out_features, in_features, group_size, cb)
                .map_err(|e| Exlr8Error::Runtime(e.to_string()))?;
        let words_per_row = version
            .expected_words_per_row(in_features)
            .map_err(|e| Exlr8Error::Runtime(e.to_string()))?;
        let groups_per_row = in_features / group_size;

        let packed =
            Array::from_u32_slice(&packed_vec, &[out_features as i32, words_per_row as i32]);
        let scales =
            Array::from_f32_slice(&scales_vec, &[out_features as i32, groups_per_row as i32]);
        let cb_arr = Array::from_f32_slice(cb, &[cb.len() as i32]);
        let bias_arr = match bias {
            Some(b) => {
                if b.len() != out_features {
                    return Err(Exlr8Error::InvalidShape {
                        tensor: "bias".to_string(),
                        expected: vec![out_features],
                        actual: vec![b.len()],
                    });
                }
                if b.iter().any(|v| !v.is_finite()) {
                    return Err(Exlr8Error::NonFinitePayload {
                        tensor: "bias".to_string(),
                    });
                }
                Some(Array::from_f32_slice(b, &[out_features as i32]))
            }
            None => None,
        };

        Self::new(
            version,
            out_features,
            in_features,
            group_size,
            packed,
            scales,
            cb_arr,
            bias_arr,
            compute_dtype,
        )
    }

    /// Materialize the dequantized `[out_features, in_features]` matrix on Metal.
    pub fn dequantize(&self) -> Result<Array, Exception> {
        exlr8_dequant(
            self.version,
            &self.packed,
            &self.scales,
            &self.codebook,
            self.group_size as i32,
            self.compute_dtype,
        )
        .map_err(|e| Exception::custom(e.to_string()))
    }

    /// Execute the linear projection (`x @ W^T + bias`), dispatching fused
    /// register-dequantizing GEMV for decode / small batches and fused dequant +
    /// matmul for large prefill batches.
    pub fn forward(&self, x: &Array) -> Result<Array, Exception> {
        let mut out = exlr8_matmul(
            self.version,
            x,
            &self.packed,
            &self.scales,
            &self.codebook,
            self.group_size as i32,
            self.compute_dtype,
        )
        .map_err(|e| Exception::custom(e.to_string()))?;
        if let Some(ref b) = self.bias {
            let b_cast = if b.dtype() == self.compute_dtype {
                b.clone()
            } else {
                b.as_dtype(self.compute_dtype.as_i32())
            };
            out = out.add(&b_cast);
        }
        Ok(out)
    }

    /// Execute unconditionally through the fused register-dequantizing GEMV kernel.
    pub fn forward_gemv(&self, x: &Array) -> Result<Array, Exception> {
        let mut out = exlr8_gemv(
            self.version,
            x,
            &self.packed,
            &self.scales,
            &self.codebook,
            self.group_size as i32,
            self.compute_dtype,
        )
        .map_err(|e| Exception::custom(e.to_string()))?;
        if let Some(ref b) = self.bias {
            let b_cast = if b.dtype() == self.compute_dtype {
                b.clone()
            } else {
                b.as_dtype(self.compute_dtype.as_i32())
            };
            out = out.add(&b_cast);
        }
        Ok(out)
    }
}
