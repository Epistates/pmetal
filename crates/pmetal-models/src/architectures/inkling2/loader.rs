//! Strict checkpoint weight loader for Inkling 2 / Inkling 2 Loop.
//!
//! Loads `model.llm.*` tensors directly from the native Thinking Machines
//! checkpoint (NVFP4 + MXFP8 mixed-precision experts + fp32 attention residuals
//! and cross-pass controllers), skipping only `model.visual.*` / `vision_tower.*`
//! and failing on any leftover or missing parameter.

use std::collections::HashMap;
use std::path::Path;

use pmetal_runtime::compat::ops::concatenate_axis;
use pmetal_runtime::compat::{Array, Dtype, nn, ops};
use pmetal_runtime::native_weight::{LayerWeight, QuantParams};
use pmetal_runtime::{QuantizedMode, check_unobserved_error};

use super::Inkling2ForCausalLM;
use super::layers::{Inkling2Experts, Inkling2KVConv};
use crate::loader::{LoadError, load_weights_filtered_raw};

fn take(weights: &mut HashMap<String, Array>, key: &str) -> Result<Array, LoadError> {
    let arr = weights
        .remove(key)
        .ok_or_else(|| LoadError::MissingWeight(key.to_string()))?;
    // Materialize disk `Load` nodes on CPU immediately so slow storage I/O
    // never runs inside a Metal command buffer and triggers the GPU watchdog.
    arr.eval();
    Ok(arr)
}

fn check_shape(key: &str, arr: &Array, expected: &[i32]) -> Result<(), LoadError> {
    if arr.shape() != expected {
        return Err(LoadError::ShapeMismatch {
            key: key.to_string(),
            expected: expected.to_vec(),
            actual: arr.shape().to_vec(),
        });
    }
    Ok(())
}

fn assign_linear(
    linear: &mut nn::Linear,
    weights: &mut HashMap<String, Array>,
    key: &str,
    as_f32: bool,
) -> Result<(), LoadError> {
    let mut w = take(weights, key)?;
    let (exp_out, exp_in) = linear.shape();
    check_shape(key, &w, &[exp_out, exp_in])?;
    if as_f32 && w.dtype_raw() != Dtype::Float32.as_i32() {
        w = w.as_dtype(Dtype::Float32.as_i32());
    }
    linear.weight.value = w;
    Ok(())
}

/// Deinterleave axis 1 of a fused `[E, 2 * I, cols]` tensor (`gate_0, up_0, gate_1, up_1, ...`)
/// into contiguous `(gate [E, I, cols], up [E, I, cols])`.
pub(crate) fn deinterleave_w13(tensor: &Array) -> Result<(Array, Array), LoadError> {
    if tensor.ndim() != 3 || tensor.dim(1) % 2 != 0 {
        return Err(LoadError::SafeTensors(format!(
            "inkling2 w13 deinterleave expected [E, 2*I, K], got shape {:?}",
            tensor.shape()
        )));
    }
    let e = tensor.dim(0);
    let half = tensor.dim(1) / 2;
    let cols = tensor.dim(2);
    let view4 = tensor.reshape(&[e, half, 2, cols]);
    let even = ops::slice_axis(&view4, 2, 0, 1).reshape(&[e, half, cols]);
    let odd = ops::slice_axis(&view4, 2, 1, 2).reshape(&[e, half, cols]);
    Ok((even, odd))
}

/// Parse an expert tensor triple/quad into `(gate, up, down)` [`LayerWeight`]s.
fn load_layer_experts(
    prefix: &str,
    weights: &mut HashMap<String, Array>,
    compute_dtype: i32,
) -> Result<(LayerWeight, LayerWeight, LayerWeight), LoadError> {
    let w13_key = format!("{prefix}.w13_weight");
    let w2_key = format!("{prefix}.w2_weight");
    let w13 = take(weights, &w13_key)?;
    let w2 = take(weights, &w2_key)?;

    let w13_scale_key = format!("{prefix}.w13_weight_scale");
    let w2_scale_key = format!("{prefix}.w2_weight_scale");
    let w13_amax_key = format!("{prefix}.w13_weight_amax");
    let w2_amax_key = format!("{prefix}.w2_weight_amax");
    let w13_denom_key = format!("{prefix}.w13_weight_outer_scale_denominator");
    let w2_denom_key = format!("{prefix}.w2_weight_outer_scale_denominator");

    let u8_code = Dtype::Uint8.as_i32();
    let u32_code = Dtype::Uint32.as_i32();
    let f32_code = Dtype::Float32.as_i32();

    if let (Some(w13_scale), Some(w2_scale)) = (
        weights.remove(&w13_scale_key),
        weights.remove(&w2_scale_key),
    ) {
        w13_scale.eval();
        w2_scale.eval();
        if let (Some(w13_amax), Some(w2_amax)) =
            (weights.remove(&w13_amax_key), weights.remove(&w2_amax_key))
        {
            // NVFP4: E2M1 packed 2-per-uint8 + E4M3 scale per 16 + fp32 (amax / outer_denom).
            let w13_denom = weights
                .remove(&w13_denom_key)
                .unwrap_or_else(|| Array::from_f32(1.0));
            let w2_denom = weights
                .remove(&w2_denom_key)
                .unwrap_or_else(|| Array::from_f32(1.0));
            w13_amax.eval();
            w2_amax.eval();
            w13_denom.eval();
            w2_denom.eval();
            if w13.dtype_raw() != u8_code || w2.dtype_raw() != u8_code {
                return Err(LoadError::SafeTensors(format!(
                    "{w13_key}: NVFP4 experts must be uint8, got dtypes {} and {}",
                    w13.dtype_raw(),
                    w2.dtype_raw()
                )));
            }
            let w13_tensor_scale = w13_amax
                .as_dtype(f32_code)
                .divide(&w13_denom.as_dtype(f32_code).reshape(&[]));
            let w2_tensor_scale = w2_amax
                .as_dtype(f32_code)
                .divide(&w2_denom.as_dtype(f32_code).reshape(&[]));
            let w13_u32 = w13.view(u32_code);
            let (g_w, u_w) = deinterleave_w13(&w13_u32)?;
            let (g_s, u_s) = deinterleave_w13(&w13_scale)?;
            let params = QuantParams::defaults_for(QuantizedMode::Nvfp4);
            let gate = LayerWeight::Quantized {
                weight: g_w,
                scales: g_s,
                biases: None,
                tensor_scale: Some(w13_tensor_scale.clone()),
                params,
            };
            let up = LayerWeight::Quantized {
                weight: u_w,
                scales: u_s,
                biases: None,
                tensor_scale: Some(w13_tensor_scale),
                params,
            };
            let down = LayerWeight::Quantized {
                weight: w2.view(u32_code),
                scales: w2_scale,
                biases: None,
                tensor_scale: Some(w2_tensor_scale),
                params,
            };
            Ok((gate, up, down))
        } else {
            // MXFP8: E4M3 weights (loaded as uint8) + UE8M0 scale per 32.
            if w13.dtype_raw() != u8_code
                || w2.dtype_raw() != u8_code
                || w13_scale.dtype_raw() != u8_code
                || w2_scale.dtype_raw() != u8_code
            {
                return Err(LoadError::SafeTensors(format!(
                    "{w13_key}: MXFP8 experts must load as uint8 weights and scales"
                )));
            }
            let w13_u32 = w13.view(u32_code);
            let (g_w, u_w) = deinterleave_w13(&w13_u32)?;
            let (g_s, u_s) = deinterleave_w13(&w13_scale)?;
            let params = QuantParams::defaults_for(QuantizedMode::Mxfp8);
            let gate = LayerWeight::Quantized {
                weight: g_w,
                scales: g_s,
                biases: None,
                tensor_scale: None,
                params,
            };
            let up = LayerWeight::Quantized {
                weight: u_w,
                scales: u_s,
                biases: None,
                tensor_scale: None,
                params,
            };
            let down = LayerWeight::Quantized {
                weight: w2.view(u32_code),
                scales: w2_scale,
                biases: None,
                tensor_scale: None,
                params,
            };
            Ok((gate, up, down))
        }
    } else {
        let (g_w, u_w) = deinterleave_w13(&w13)?;
        let g = g_w.as_dtype(compute_dtype).swap_axes(-1, -2);
        let u = u_w.as_dtype(compute_dtype).swap_axes(-1, -2);
        let d = w2.as_dtype(compute_dtype).swap_axes(-1, -2);
        Ok((
            LayerWeight::Dense(g),
            LayerWeight::Dense(u),
            LayerWeight::Dense(d),
        ))
    }
}

/// Strictly load Inkling 2 / Inkling 2 Loop text weights from `model_dir`.
///
/// Filters out `model.visual.*` / `vision_tower.*` (loaded separately by
/// [`super::Inkling2VisionModel`]) and errors if any remaining tensor is
/// unused or any model parameter is missing.
pub fn load_inkling2_weights(
    model: &mut Inkling2ForCausalLM,
    model_dir: impl AsRef<Path>,
) -> Result<(), LoadError> {
    load_inkling2_weights_with_options(model, model_dir, false)
}

/// [`load_inkling2_weights`] with optional routed-expert skip for SSD offload.
pub fn load_inkling2_weights_with_options(
    model: &mut Inkling2ForCausalLM,
    model_dir: impl AsRef<Path>,
    skip_routed_experts: bool,
) -> Result<(), LoadError> {
    let model_dir = model_dir.as_ref();
    let keep = |key: &str| {
        if key.starts_with("model.visual.")
            || key.starts_with("visual.")
            || key.starts_with("vision_tower.")
            || key.starts_with("model.vision_tower.")
        {
            return false;
        }
        if skip_routed_experts && key.contains(".mlp.experts.") {
            return false;
        }
        true
    };
    let mut weights = load_weights_filtered_raw(model_dir, keep)?;
    let f32_code = Dtype::Float32.as_i32();

    // Token embeddings + norm
    let embed_key = "model.llm.embed.weight";
    let embed = take(&mut weights, embed_key)?;
    check_shape(
        embed_key,
        &embed,
        &[model.config.vocab_size, model.config.hidden_size],
    )?;
    let compute_dtype = embed.dtype_raw();
    model.model.embed_tokens.weight.value = embed;

    let embed_norm_key = "model.llm.embed_norm.weight";
    let embed_norm = take(&mut weights, embed_norm_key)?;
    check_shape(embed_norm_key, &embed_norm, &[model.config.hidden_size])?;
    model.model.embed_norm.weight.value = embed_norm;

    let norm_key = "model.llm.norm.weight";
    let norm = take(&mut weights, norm_key)?;
    check_shape(norm_key, &norm, &[model.config.hidden_size])?;
    model.model.norm.weight.value = norm;

    // LM head (`unembed` may be padded to vocab_size on disk -> slice to unpadded_vocab_size)
    let unembed_key = "model.llm.unembed.weight";
    let unembed = take(&mut weights, unembed_key)?;
    let unpadded = model.config.unpadded_vocab_size;
    if unembed.ndim() != 2
        || unembed.dim(0) < unpadded
        || unembed.dim(1) != model.config.hidden_size
    {
        return Err(LoadError::ShapeMismatch {
            key: unembed_key.to_string(),
            expected: vec![unpadded, model.config.hidden_size],
            actual: unembed.shape().to_vec(),
        });
    }
    model.lm_head.weight.value = if unembed.dim(0) == unpadded {
        unembed
    } else {
        ops::slice_axis(&unembed, 0, 0, unpadded)
    };

    // Block attention residual output query
    let out_q_key = "model.llm.attn_res.output_query";
    let out_q = take(&mut weights, out_q_key)?;
    check_shape(out_q_key, &out_q, &[model.config.hidden_size])?;
    model.model.final_input.query.value = out_q
        .as_dtype(f32_code)
        .reshape(&[1, model.config.hidden_size]);

    // Cross-pass loop message queries
    if let Some(msg_res) = model.model.message_input.as_mut() {
        let q_key = "model.llm.middle_cycle_cross_pass_queries";
        let kv_key = "model.llm.middle_cycle_cross_pass_kv_queries";
        let n_loop = msg_res.num_loop_layers as i32;
        let q = take(&mut weights, q_key)?;
        let kv = take(&mut weights, kv_key)?;
        check_shape(q_key, &q, &[2 * n_loop, model.config.hidden_size])?;
        check_shape(kv_key, &kv, &[2 * n_loop, model.config.hidden_size])?;
        let q_3d = q
            .as_dtype(f32_code)
            .reshape(&[n_loop, 2, model.config.hidden_size]);
        let kv_3d = kv
            .as_dtype(f32_code)
            .reshape(&[n_loop, 2, model.config.hidden_size]);
        let merged = concatenate_axis(
            &[
                &ops::slice_axis(&q_3d, 1, 0, 1),
                &kv_3d,
                &ops::slice_axis(&q_3d, 1, 1, 2),
            ],
            1,
        );
        msg_res.query.value = merged;
    }

    // Physical decoder layers
    let num_layers = model.model.layers.len();
    for (idx, layer) in model.model.layers.iter_mut().enumerate() {
        let lp = format!("model.llm.layers.{idx}");

        // attn_res.attn_queries.{idx - 1} -> layer[idx].attention_input
        if let Some(attn_in) = layer.attention_input.as_mut() {
            let aq_key = format!("model.llm.attn_res.attn_queries.{}", idx - 1);
            let aq = take(&mut weights, &aq_key)?.as_dtype(f32_code);
            let reshaped = if aq.ndim() == 1 && attn_in.num_queries == 1 {
                aq.reshape(&[1, model.config.hidden_size])
            } else {
                aq
            };
            check_shape(
                &aq_key,
                &reshaped,
                &[attn_in.num_queries, model.config.hidden_size],
            )?;
            attn_in.query.value = reshaped;
        }

        // attn_res.mlp_queries.{idx} -> layer[idx].mlp_input
        let mq_key = format!("model.llm.attn_res.mlp_queries.{idx}");
        let mq = take(&mut weights, &mq_key)?;
        check_shape(&mq_key, &mq, &[model.config.hidden_size])?;
        layer.mlp_input.query.value = mq
            .as_dtype(f32_code)
            .reshape(&[1, model.config.hidden_size]);

        // Input norms (single on sliding, triple on full)
        if layer.is_sliding {
            let k = format!("{lp}.attn_norm.weight");
            let w = take(&mut weights, &k)?;
            check_shape(&k, &w, &[model.config.hidden_size])?;
            layer.q_input_layernorm.weight.value = w;
        } else {
            for (norm, tag) in [
                (&mut layer.q_input_layernorm, "q_input_norm"),
                (
                    layer
                        .k_input_layernorm
                        .as_mut()
                        .expect("full layer has k_input_layernorm"),
                    "k_input_norm",
                ),
                (
                    layer
                        .v_input_layernorm
                        .as_mut()
                        .expect("full layer has v_input_layernorm"),
                    "v_input_norm",
                ),
            ] {
                let k = format!("{lp}.{tag}.weight");
                let w = take(&mut weights, &k)?;
                check_shape(&k, &w, &[model.config.hidden_size])?;
                norm.weight.value = w;
            }
        }

        // Post-attention norm
        let mlp_norm_key = format!("{lp}.mlp_norm.weight");
        let mlp_norm = take(&mut weights, &mlp_norm_key)?;
        check_shape(&mlp_norm_key, &mlp_norm, &[model.config.hidden_size])?;
        layer.post_attention_layernorm.weight.value = mlp_norm;

        // Post-attention & post-MLP static short convolutions
        for (conv, name) in [
            (&mut layer.post_attention_convolution, "attn_sconv"),
            (&mut layer.post_mlp_convolution, "mlp_sconv"),
        ] {
            let ck = format!("{lp}.{name}.weight");
            let cw = take(&mut weights, &ck)?;
            check_shape(&ck, &cw, &[model.config.hidden_size, 1, conv.kernel_size])?;
            conv.weight.value = cw.squeeze_axes(&[1]).as_dtype(f32_code);
        }

        // Self-attention projections
        let attn = &mut layer.self_attn;
        assign_linear(
            &mut attn.q_proj,
            &mut weights,
            &format!("{lp}.attn.wq_du.weight"),
            false,
        )?;
        assign_linear(
            &mut attn.k_proj,
            &mut weights,
            &format!("{lp}.attn.wk_dv.weight"),
            false,
        )?;
        assign_linear(
            &mut attn.v_proj,
            &mut weights,
            &format!("{lp}.attn.wv_dv.weight"),
            false,
        )?;
        assign_linear(
            &mut attn.o_proj,
            &mut weights,
            &format!("{lp}.attn.wo_ud.weight"),
            false,
        )?;
        assign_linear(
            &mut attn.gate_proj,
            &mut weights,
            &format!("{lp}.attn.gate_attn.weight"),
            false,
        )?;
        assign_linear(
            &mut attn.sink_proj,
            &mut weights,
            &format!("{lp}.attn.attn_sink_proj.weight"),
            false,
        )?;
        assign_linear(
            &mut attn.relative_position_bias.linear,
            &mut weights,
            &format!("{lp}.attn.wr_du.weight"),
            false,
        )?;

        let q_scale_key = format!("{lp}.attn.q_l2_clip.scale");
        let q_scale = take(&mut weights, &q_scale_key)?;
        check_shape(&q_scale_key, &q_scale, &[attn.num_heads, attn.head_dim])?;
        attn.q_scale.value = q_scale;

        let rel_scale_key = format!("{lp}.attn.rel_l2_clip.scale");
        let rel_scale = take(&mut weights, &rel_scale_key)?;
        check_shape(
            &rel_scale_key,
            &rel_scale,
            &[attn.num_heads, attn.relative_position_bias.d_rel],
        )?;
        attn.relative_position_bias.scale.value = rel_scale;

        let rel_proj_key = format!("{lp}.attn.rel_logits_proj.proj");
        let rel_proj = take(&mut weights, &rel_proj_key)?;
        check_shape(
            &rel_proj_key,
            &rel_proj,
            &[
                attn.relative_position_bias.d_rel,
                attn.relative_position_bias.rel_extent,
            ],
        )?;
        attn.relative_position_bias.proj.value = rel_proj;

        // K & V short convolutions (static on sliding, dynamic on full)
        for (kv_conv, name) in [
            (&mut attn.k_sconv, "k_sconv"),
            (&mut attn.v_sconv, "v_sconv"),
        ] {
            let kv_channels = attn.num_kv_heads * attn.head_dim;
            match kv_conv {
                Inkling2KVConv::Static(sc) => {
                    let k = format!("{lp}.attn.{name}.weight");
                    let w = take(&mut weights, &k)?;
                    check_shape(&k, &w, &[kv_channels, 1, sc.kernel_size])?;
                    sc.weight.value = w.squeeze_axes(&[1]).as_dtype(f32_code);
                }
                Inkling2KVConv::Dynamic(dc) => {
                    let sk = format!("{lp}.attn.{name}.static_w");
                    let sw = take(&mut weights, &sk)?;
                    check_shape(&sk, &sw, &[dc.kernel_size, kv_channels])?;
                    dc.static_weight.value = sw.as_dtype(f32_code);
                    // Note: checkpoint stores `{name}.weight_proj` with NO `.weight` suffix.
                    assign_linear(
                        &mut dc.weight_proj,
                        &mut weights,
                        &format!("{lp}.attn.{name}.weight_proj"),
                        false,
                    )?;
                }
            }
        }

        // Loop cross-pass message controllers (layers in [core_start, core_end))
        if let Some(gates) = layer.message_gates.as_mut() {
            for (gate, name) in [
                (&mut gates.q, "attn"),
                (&mut gates.k, "k"),
                (&mut gates.v, "v"),
                (&mut gates.mlp, "mlp"),
            ] {
                assign_linear(
                    &mut gate.down_proj,
                    &mut weights,
                    &format!("{lp}.controllers.{name}.down_weight"),
                    false,
                )?;
                assign_linear(
                    &mut gate.forget_gate_proj,
                    &mut weights,
                    &format!("{lp}.controllers.{name}.forget_weight"),
                    true,
                )?;
                assign_linear(
                    &mut gate.message_gate_proj,
                    &mut weights,
                    &format!("{lp}.controllers.{name}.gain_weight"),
                    true,
                )?;
            }
        }

        // MoE router + experts
        let gate_w_key = format!("{lp}.mlp.gate.weight");
        let gate_w = take(&mut weights, &gate_w_key)?;
        check_shape(
            &gate_w_key,
            &gate_w,
            &[model.config.n_routed_experts, model.config.hidden_size],
        )?;
        layer.mlp.gate.weight.value = gate_w.as_dtype(f32_code);

        let gate_b_key = format!("{lp}.mlp.gate.bias");
        let gate_b = take(&mut weights, &gate_b_key)?;
        check_shape(&gate_b_key, &gate_b, &[model.config.n_routed_experts])?;
        layer.mlp.gate.e_score_correction_bias.value = gate_b.as_dtype(f32_code);

        if skip_routed_experts {
            layer.mlp.set_placeholder(true);
        } else {
            let (gate_w, up_w, down_w) =
                load_layer_experts(&format!("{lp}.mlp.experts"), &mut weights, compute_dtype)?;
            let experts = Inkling2Experts {
                gate: gate_w,
                up: up_w,
                down: down_w,
                gate_softcap: model.config.mlp_gate_softcap,
                up_softcap: model.config.mlp_up_softcap,
            };
            // Materialize each layer's deinterleaved experts immediately so 24 layers'
            // lazy deinterleave graphs do not accumulate into one Metal command buffer.
            experts.eval()?;
            layer.mlp.experts = experts;
            layer.mlp.set_placeholder(false);
        }
    }

    if !weights.is_empty() {
        let mut leftover: Vec<String> = weights.into_keys().collect();
        leftover.sort();
        return Err(LoadError::SafeTensors(format!(
            "Inkling2 weight loading left {} unconsumed checkpoint tensor(s) (physical_layers={num_layers}): {:?}",
            leftover.len(),
            &leftover[..leftover.len().min(10)]
        )));
    }

    check_unobserved_error()
        .map_err(|e| LoadError::SafeTensors(format!("Inkling2 weight loading failed: {e}")))?;
    Ok(())
}
