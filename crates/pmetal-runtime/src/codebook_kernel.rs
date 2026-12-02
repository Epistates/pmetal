//! Fused 4-bit codebook (NF4 / custom 16-level LUT) dequantization kernel:
//! one Metal dispatch per layer instead of 6 MLX ops and 4 full `[out, in]`
//! transient buffers.
//!
//! Each thread unpacks one packed `uint32` word (8 × 4-bit codes, lowest bits
//! first, matching MLX's 4-bit layout), looks up the 16-entry codebook table,
//! multiplies by the group `absmax` scale, and writes 8 coalesced output
//! elements in the layer's compute dtype (`f32`, `f16`, or `bf16`).
//!
//! Because `packed`, `absmax`, and `table` are frozen (non-traced) during both
//! inference and QLoRA fine-tuning, this fused kernel accelerates both NF4
//! inference and NF4 QLoRA training forward/backward passes seamlessly, falling
//! back to the op-based path automatically if any input is traced by autograd.

use crate::compat::Dtype;
use crate::error::RuntimeResult;
use crate::{InlineArray, MetalKernel, TemplateArg};
use std::sync::OnceLock;

const HEADER: &str = r#"
#pragma METAL fp contract(off)
"#;

const SOURCE: &str = r#"
    uint word_col = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint words_per_row = uint(packed_shape[1]);
    uint rows = uint(packed_shape[0]);
    if (word_col >= words_per_row || row >= rows) {
        return;
    }

    uint word_idx = row * words_per_row + word_col;
    uint32_t word = packed[word_idx];
    uint base_col = word_col * 8u;
    uint out_base = word_idx * 8u;
    uint groups_per_row = uint(absmax_shape[1]);
    uint absmax_row_base = row * groups_per_row;

    if ((GROUP_SIZE & 7) == 0) {
        float scale = static_cast<float>(absmax[absmax_row_base + (base_col / uint(GROUP_SIZE))]);
        #pragma unroll
        for (uint j = 0; j < 8u; j++) {
            uint code = (word >> (4u * j)) & 0xFu;
            out[out_base + j] = static_cast<T>(static_cast<float>(table[code]) * scale);
        }
    } else {
        #pragma unroll
        for (uint j = 0; j < 8u; j++) {
            uint code = (word >> (4u * j)) & 0xFu;
            float scale = static_cast<float>(absmax[absmax_row_base + ((base_col + j) / uint(GROUP_SIZE))]);
            out[out_base + j] = static_cast<T>(static_cast<float>(table[code]) * scale);
        }
    }
"#;

fn kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_codebook_dequant_4bit",
            &["packed", "absmax", "table"],
            &["out"],
            SOURCE,
            HEADER,
        )
        .expect("the fused codebook dequant kernel's source has no NUL byte")
    })
}

/// Returns `true` when the fused Metal kernel can dequantize `(packed, absmax,
/// table)` into `dtype` with `group_size`.
///
/// Declines autograd tracers (custom Metal kernels have no VJP), unsupported
/// dtypes, non-2D inputs, or empty tensors so the caller can fall back to the
/// op-based path.
pub(crate) fn can_use(
    packed: &InlineArray,
    absmax: &InlineArray,
    table: &InlineArray,
    group_size: i32,
    dtype: Dtype,
) -> bool {
    if !matches!(dtype, Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16) {
        return false;
    }
    if packed.is_tracer() || absmax.is_tracer() || table.is_tracer() {
        return false;
    }
    if packed.ndim() != 2 || absmax.ndim() != 2 || table.size() != 16 {
        return false;
    }
    if packed.dtype() != Dtype::Uint32 || group_size <= 0 {
        return false;
    }
    let rows = packed.dim(0);
    let words_per_row = packed.dim(1);
    if rows <= 0 || words_per_row <= 0 {
        return false;
    }
    let Some(inp) = words_per_row.checked_mul(8) else {
        return false;
    };
    if inp % group_size != 0 {
        return false;
    }
    absmax.dim(0) == rows && absmax.dim(1) == inp / group_size
}

/// Fused 4-bit codebook dequantization: unpacks `packed` (`uint32 [out, in/8]`),
/// indexes `table` (`T [16]`), and scales by `absmax` (`T [out, in/group_size]`)
/// into dense `T [out, in]` in a single Metal dispatch.
///
/// Caller must verify [`can_use`] and ensure `absmax` and `table` are already
/// cast to `dtype`.
pub(crate) fn dequantize_4bit(
    packed: &InlineArray,
    absmax: &InlineArray,
    table: &InlineArray,
    group_size: i32,
    dtype: Dtype,
) -> RuntimeResult<InlineArray> {
    let rows = packed.dim(0);
    let words_per_row = packed.dim(1);
    let inp = words_per_row * 8;
    let out_shape = [rows, inp];

    let tg_x = 32_i32.min(words_per_row).max(1);
    let tg_y = (256 / tg_x).min(rows).max(1);

    let mut outputs = kernel().call(
        &[packed, absmax, table],
        &[(&out_shape[..], dtype)],
        [words_per_row, rows, 1],
        [tg_x, tg_y, 1],
        &[
            ("T", TemplateArg::Dtype(dtype)),
            ("GROUP_SIZE", TemplateArg::Int(group_size)),
        ],
    )?;
    Ok(outputs.pop().expect("one output"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compat::{
        Array, Dtype, Linear, ModuleParameters, ModuleParametersExt, quant_scheme::NF4_CODEBOOK,
    };
    use crate::inline_array::value_and_grad;

    /// Reference op-based dequantization (identical to the pre-kernel path).
    fn reference_dequant(
        packed: &Array,
        absmax: &Array,
        table: &Array,
        group_size: i32,
        dtype: Dtype,
    ) -> Array {
        let (out, inp) = (packed.dim(0), packed.dim(1) * 8);
        let groups = inp / group_size;
        let code_groups = inp / 32;
        let bf16 = Dtype::Bfloat16;
        let codes = packed.dequantize(
            &crate::compat::ops::ones(&[out, code_groups], bf16),
            &crate::compat::ops::zeros(&[out, code_groups], bf16),
            32,
            4,
        );
        table
            .as_dtype(dtype.as_i32())
            .take_axis(&codes.as_dtype(Dtype::Uint32.as_i32()), 0)
            .reshape(&[out, groups, group_size])
            .multiply(&absmax.as_dtype(dtype.as_i32()).expand_dims(-1))
            .reshape(&[out, inp])
    }

    fn max_abs_diff(a: &Array, b: &Array) -> f32 {
        let diff = a
            .as_dtype(Dtype::Float32.as_i32())
            .subtract(&b.as_dtype(Dtype::Float32.as_i32()))
            .abs()
            .max(None);
        diff.eval();
        diff.item_f32()
    }

    #[test]
    fn fused_codebook_matches_reference_across_dtypes_and_group_sizes() {
        let out_rows = 37_i32;
        let inp_cols = 256_i32;
        let total = (out_rows * inp_cols) as usize;
        let weights_f32: Vec<f32> = (0..total)
            .map(|i| ((i as f32 * 0.137).sin()) * 0.8 + ((i as f32 * 0.031).cos()) * 0.3)
            .collect();

        for &dtype in &[Dtype::Float32, Dtype::Float16, Dtype::Bfloat16] {
            for &group_size in &[32_i32, 64, 128] {
                let w = Array::from_f32_slice(&weights_f32, &[out_rows, inp_cols])
                    .as_dtype(dtype.as_i32());
                let mut linear = Linear {
                    weight: crate::compat::Param::new(w),
                    bias: crate::compat::Param::new(None),
                    adapter: None,
                    quant: None,
                    qat: None,
                };
                linear
                    .quantize_codebook(&NF4_CODEBOOK, group_size, false)
                    .expect("quantize_codebook");

                let quant = linear.quant.as_ref().expect("quant");
                let codebook = quant.codebook.as_ref().expect("codebook");
                let absmax_t = quant.scales.as_dtype(dtype.as_i32());
                let table_t = codebook.values.as_dtype(dtype.as_i32());

                assert!(can_use(
                    &linear.weight.value,
                    &absmax_t,
                    &table_t,
                    group_size,
                    dtype
                ));

                let fused =
                    dequantize_4bit(&linear.weight.value, &absmax_t, &table_t, group_size, dtype)
                        .expect("fused dequant");
                let expected =
                    reference_dequant(&linear.weight.value, &absmax_t, &table_t, group_size, dtype);
                fused.eval();
                expected.eval();

                let diff = max_abs_diff(&fused, &expected);
                assert!(
                    diff <= 1e-6,
                    "dtype={dtype:?} group_size={group_size}: max_abs_diff={diff}"
                );
            }
        }
    }

    #[test]
    fn fused_codebook_double_quant_and_custom_table_match_reference() {
        let custom_lut: [f32; 16] = [
            -1.0, -0.82, -0.66, -0.52, -0.38, -0.25, -0.13, -0.04, 0.0, 0.05, 0.14, 0.27, 0.41,
            0.57, 0.76, 1.0,
        ];
        // 64 * (512/64) = 512 absmax values -> divisible by ABSMAX_GROUP (256)
        let out_rows = 64_i32;
        let inp_cols = 512_i32;
        let weights_f32: Vec<f32> = (0..(out_rows * inp_cols) as usize)
            .map(|i| ((i as f32 * 0.073).sin()) * 1.2)
            .collect();
        let w = Array::from_f32_slice(&weights_f32, &[out_rows, inp_cols])
            .as_dtype(Dtype::Bfloat16.as_i32());
        let mut linear = Linear {
            weight: crate::compat::Param::new(w),
            bias: crate::compat::Param::new(None),
            adapter: None,
            quant: None,
            qat: None,
        };
        linear
            .quantize_codebook(&custom_lut, 64, true)
            .expect("double quant codebook");

        let via_linear = linear.dense_weight();
        via_linear.eval();

        let quant = linear.quant.as_ref().expect("quant");
        let codebook = quant.codebook.as_ref().expect("codebook");
        let (scales, biases) = codebook.absmax_packing.as_ref().expect("double quant");
        let absmax = quant
            .scales
            .dequantize(scales, biases, 64, 8)
            .reshape(&[out_rows, inp_cols / 64]);
        let expected = reference_dequant(
            &linear.weight.value,
            &absmax,
            &codebook.values,
            64,
            Dtype::Bfloat16,
        );
        expected.eval();

        let diff = max_abs_diff(&via_linear, &expected);
        assert!(diff <= 1e-6, "double-quant max_abs_diff={diff}");
    }

    #[test]
    fn qlora_backward_through_fused_codebook_base_matches_unfused_dense() {
        let out_rows = 32_i32;
        let inp_cols = 64_i32;
        let weights_f32: Vec<f32> = (0..(out_rows * inp_cols) as usize)
            .map(|i| ((i as f32 * 0.19).cos()) * 0.5)
            .collect();
        let w = Array::from_f32_slice(&weights_f32, &[out_rows, inp_cols])
            .as_dtype(Dtype::Float32.as_i32());

        let mut qlora = Linear {
            weight: crate::compat::Param::new(w),
            bias: crate::compat::Param::new(None),
            adapter: None,
            quant: None,
            qat: None,
        };
        qlora
            .quantize_codebook(&NF4_CODEBOOK, 64, false)
            .expect("quantize nf4");
        qlora.attach_lora(4, 8.0, false).expect("attach lora");

        // Build an exact dense twin with the same dequantized base + same LoRA adapter.
        let dense_twin = Linear {
            weight: crate::compat::Param::new(qlora.dense_weight()),
            bias: crate::compat::Param::new(None),
            adapter: qlora.adapter.clone(),
            quant: None,
            qat: None,
        };

        let x = Array::from_f32_slice(
            &(0..(2 * inp_cols) as usize)
                .map(|i| ((i as f32 * 0.23).sin()) * 0.7)
                .collect::<Vec<_>>(),
            &[2, inp_cols],
        );

        let eval_grads = |layer: &Linear| -> (f32, Vec<Array>) {
            let adapter = layer.adapter.as_ref().expect("adapter");
            let a_init = adapter.a.clone();
            let b_init = adapter.b.clone();
            let (val, grads) = value_and_grad(
                |args: &[InlineArray]| {
                    let mut l = layer.clone();
                    if let Some(ad) = l.adapter.as_deref_mut() {
                        ad.a = args[0].clone();
                        ad.b = args[1].clone();
                    }
                    let y = l.forward(&args[2]).expect("forward");
                    y.square().mean(None)
                },
                &[a_init, b_init],
                std::slice::from_ref(&x),
            );
            val.eval();
            for g in &grads {
                g.eval();
            }
            (val.item_f32(), grads)
        };

        let (loss_q, grads_q) = eval_grads(&qlora);
        let (loss_d, grads_d) = eval_grads(&dense_twin);

        assert!(
            (loss_q - loss_d).abs() <= 1e-6,
            "loss mismatch: qlora={loss_q} dense={loss_d}"
        );
        assert!(
            max_abs_diff(&grads_q[0], &grads_d[0]) <= 1e-5,
            "grad_a mismatch"
        );
        assert!(
            max_abs_diff(&grads_q[1], &grads_d[1]) <= 1e-5,
            "grad_b mismatch"
        );
        // Sanity check that gradients are non-trivial (adapter B gets nonzero grad even at B=0).
        let norm_b = grads_q[1].abs().sum(None);
        norm_b.eval();
        assert!(norm_b.item_f32() > 1e-4, "expected non-zero grad_b");

        // Ensure ModuleParameters sees only trainable LoRA params (base stays frozen).
        assert_eq!(qlora.flatten_trainable_params().len(), 2);
        assert!(qlora.trainable_parameters().contains_key("lora_a"));
    }
}
