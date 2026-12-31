//! GGUF <-> HuggingFace tensor-name maps.
//!
//! Pure `std`: the converters between llama.cpp's `blk.N.attn_q.weight`
//! tensor names and the Hugging Face `model.layers.N.self_attn.q_proj.weight`
//! ones, for the generic (Llama-family, Qwen, DeepSeek, MoE) layout and the
//! Gemma 2 / 3 / 4 norm layout.

fn concat4(a: &str, b: &str, c: &str, d: &str) -> String {
    let mut out = String::with_capacity(a.len() + b.len() + c.len() + d.len());
    out.push_str(a);
    out.push_str(b);
    out.push_str(c);
    out.push_str(d);
    out
}

fn gguf_special_weight_to_hf_stem(stem: &str) -> Option<&'static str> {
    match stem {
        "token_embd" => Some("model.embed_tokens"),
        "output_norm" => Some("model.norm"),
        "output" => Some("lm_head"),
        _ => None,
    }
}

fn gguf_block_weight_to_hf_stem(rest_stem: &str) -> Option<&'static str> {
    match rest_stem {
        // Attention
        "attn_norm" => Some("input_layernorm"),
        "attn_q" => Some("self_attn.q_proj"),
        "attn_k" => Some("self_attn.k_proj"),
        "attn_v" => Some("self_attn.v_proj"),
        "attn_output" => Some("self_attn.o_proj"),
        // FFN
        "ffn_norm" => Some("post_attention_layernorm"),
        "ffn_gate" => Some("mlp.gate_proj"),
        "ffn_up" => Some("mlp.up_proj"),
        "ffn_down" => Some("mlp.down_proj"),
        "ffn_gate_inp" => Some("mlp.gate"),
        "ffn_gate_exps" => Some("mlp.experts.gate_proj"),
        "ffn_up_exps" => Some("mlp.experts.up_proj"),
        "ffn_down_exps" => Some("mlp.experts.down_proj"),
        "ffn_gate_shexp" => Some("mlp.shared_expert.gate_proj"),
        "ffn_up_shexp" => Some("mlp.shared_expert.up_proj"),
        "ffn_down_shexp" => Some("mlp.shared_expert.down_proj"),
        "ffn_gate_inp_shexp" => Some("mlp.shared_expert_gate"),
        // Qwen3-specific (Q/K norm) & DeepSeek MLA
        "attn_q_norm" => Some("self_attn.q_norm"),
        "attn_k_norm" => Some("self_attn.k_norm"),
        "attn_q_a" => Some("self_attn.q_a_proj"),
        "attn_q_b" => Some("self_attn.q_b_proj"),
        "attn_q_a_norm" => Some("self_attn.q_a_layernorm"),
        "attn_kv_a_mqa" => Some("self_attn.kv_a_proj_with_mqa"),
        "attn_kv_b" => Some("self_attn.kv_b_proj"),
        "attn_kv_a_norm" => Some("self_attn.kv_a_layernorm"),
        // Post-norm / Qwen3.5 full-attention gate & norms
        "attn_post_norm" | "post_attention_norm" => Some("post_attention_layernorm"),
        _ => None,
    }
}

/// Map GGUF tensor name to HuggingFace format.
///
/// GGUF uses names like `blk.0.attn_q.weight`
/// HuggingFace uses names like `model.layers.0.self_attn.q_proj.weight`
pub fn gguf_to_hf_name(gguf_name: &str) -> String {
    // A bias is named as the weight beside it: `attn_q.bias` is the bias of
    // `attn_q.weight`.
    if let Some(stem) = gguf_name.strip_suffix(".bias") {
        if let Some(hf_stem) = gguf_special_weight_to_hf_stem(stem) {
            let mut out = String::with_capacity(hf_stem.len() + 5);
            out.push_str(hf_stem);
            out.push_str(".bias");
            return out;
        }
        if let Some(after_blk) = gguf_name.strip_prefix("blk.")
            && let Some((block_num, rest)) = after_blk.split_once('.')
        {
            let hf_rest_stem = rest
                .strip_suffix(".bias")
                .and_then(gguf_block_weight_to_hf_stem);
            if let Some(hf_stem) = hf_rest_stem {
                let mut out = String::with_capacity(13 + block_num.len() + 1 + hf_stem.len() + 5);
                out.push_str("model.layers.");
                out.push_str(block_num);
                out.push('.');
                out.push_str(hf_stem);
                out.push_str(".bias");
                return out;
            }
            // Unknown block tensor ending in `.bias`: `blk.N.foo.weight` maps
            // to `model.layers.N.foo.weight` (!= `blk.N.foo.weight`), so its
            // bias maps to `model.layers.N.foo.bias`.
            return concat4("model.layers.", block_num, ".", rest);
        }
        return gguf_name.to_string();
    }

    // Handle special cases first
    if let Some(stem) = gguf_name.strip_suffix(".weight")
        && let Some(hf_stem) = gguf_special_weight_to_hf_stem(stem)
    {
        let mut out = String::with_capacity(hf_stem.len() + 7);
        out.push_str(hf_stem);
        out.push_str(".weight");
        return out;
    }

    // Handle block tensors: blk.N.xxx -> model.layers.N.xxx
    if let Some(after_blk) = gguf_name.strip_prefix("blk.")
        && let Some((block_num, rest)) = after_blk.split_once('.')
    {
        if let Some(rest_stem) = rest.strip_suffix(".weight")
            && let Some(hf_stem) = gguf_block_weight_to_hf_stem(rest_stem)
        {
            let mut out = String::with_capacity(13 + block_num.len() + 1 + hf_stem.len() + 7);
            out.push_str("model.layers.");
            out.push_str(block_num);
            out.push('.');
            out.push_str(hf_stem);
            out.push_str(".weight");
            return out;
        }
        return concat4("model.layers.", block_num, ".", rest);
    }

    // Pass through unknown names
    gguf_name.to_string()
}

/// Map a Gemma 2 / Gemma 3 GGUF tensor name to HuggingFace format.
///
/// Gemma's per-layer norm layout differs from the Llama family, so the
/// generic [`gguf_to_hf_name`] mis-maps it: in Gemma the GGUF
/// `ffn_norm` is the *pre*-feedforward norm (Llama's `ffn_norm` is the
/// post-attention norm), and Gemma carries a separate `post_attention_norm`
/// and `post_ffw_norm`. Names are taken verbatim from the `gguf` Python package's
/// `gguf/constants.py` `TENSOR_NAMES` for the Gemma architectures:
///
/// | GGUF                        | HuggingFace                       |
/// |-----------------------------|-----------------------------------|
/// | `attn_norm`                 | `input_layernorm`                 |
/// | `post_attention_norm`       | `post_attention_layernorm`        |
/// | `attn_q/k/v/output`         | `self_attn.{q,k,v,o}_proj`        |
/// | `attn_q_norm`/`attn_k_norm` | `self_attn.{q,k}_norm`            |
/// | `ffn_norm`                  | `pre_feedforward_layernorm`       |
/// | `post_ffw_norm`             | `post_feedforward_layernorm`      |
/// | `ffn_gate/up/down`          | `mlp.{gate,up,down}_proj`         |
/// | `layer_output_scale`        | `layer_scalar` (Gemma 4)          |
pub fn gguf_to_hf_name_gemma(gguf_name: &str) -> String {
    match gguf_name {
        "token_embd.weight" => return "model.embed_tokens.weight".to_string(),
        "output_norm.weight" => return "model.norm.weight".to_string(),
        "output.weight" => return "lm_head.weight".to_string(),
        _ => {}
    }

    if let Some(after_blk) = gguf_name.strip_prefix("blk.")
        && let Some((block_num, rest)) = after_blk.split_once('.')
    {
        let hf_rest = match rest {
            "attn_norm.weight" => "input_layernorm.weight",
            "post_attention_norm.weight" => "post_attention_layernorm.weight",
            "attn_q.weight" => "self_attn.q_proj.weight",
            "attn_k.weight" => "self_attn.k_proj.weight",
            "attn_v.weight" => "self_attn.v_proj.weight",
            "attn_output.weight" => "self_attn.o_proj.weight",
            "attn_q_norm.weight" => "self_attn.q_norm.weight",
            "attn_k_norm.weight" => "self_attn.k_norm.weight",
            // Gemma: ffn_norm is the PRE-feedforward norm (not
            // post-attention as in Llama).
            "ffn_norm.weight" => "pre_feedforward_layernorm.weight",
            "post_ffw_norm.weight" => "post_feedforward_layernorm.weight",
            "ffn_gate.weight" => "mlp.gate_proj.weight",
            "ffn_up.weight" => "mlp.up_proj.weight",
            "ffn_down.weight" => "mlp.down_proj.weight",
            // Gemma 4's per-layer output multiplier, a buffer of the
            // model and not a weight, named so in the checkpoint.
            "layer_output_scale.weight" => "layer_scalar",
            other => other,
        };
        return concat4("model.layers.", block_num, ".", hf_rest);
    }

    gguf_name.to_string()
}

/// Map an LFM3 GGUF tensor name to HuggingFace / `Lfm3ForCausalLM` format.
///
/// LFM3 uses sandwich RMSNorm (`attn_norm` + `post_attention_norm`,
/// `ffn_norm` + `post_ffw_norm`), gated attention (`attn_gate`), SwiGLU
/// (`w1`, `w3`, `w2`), and gated depthwise short convolutions (`shortconv.*`).
pub fn gguf_to_hf_name_lfm3(gguf_name: &str) -> String {
    match gguf_name {
        "token_embd.weight" => return "model.embed_tokens.weight".to_string(),
        "output_norm.weight" => return "model.embedding_norm.weight".to_string(),
        "output.weight" => return "lm_head.weight".to_string(),
        _ => {}
    }

    if let Some(after_blk) = gguf_name.strip_prefix("blk.")
        && let Some((block_num, rest)) = after_blk.split_once('.')
    {
        let hf_rest = match rest {
            "attn_norm.weight" => "operator_norm.weight",
            "post_attention_norm.weight" | "attn_post_norm.weight" => "post_operator_norm.weight",
            "ffn_norm.weight" => "ffn_norm.weight",
            "post_ffw_norm.weight" | "ffn_post_norm.weight" => "post_ffn_norm.weight",
            "attn_q.weight" => "self_attn.q_proj.weight",
            "attn_k.weight" => "self_attn.k_proj.weight",
            "attn_v.weight" => "self_attn.v_proj.weight",
            "attn_output.weight" => "self_attn.o_proj.weight",
            "attn_q_norm.weight" => "self_attn.q_norm.weight",
            "attn_k_norm.weight" => "self_attn.k_norm.weight",
            "attn_gate.weight" => "self_attn.gate_proj.weight",
            "ffn_gate.weight" => "feed_forward.w1.weight",
            "ffn_up.weight" => "feed_forward.w3.weight",
            "ffn_down.weight" => "feed_forward.w2.weight",
            "shortconv.conv.weight" => "conv.conv.weight",
            "shortconv.in_proj.weight" => "conv.in_proj.weight",
            "shortconv.out_proj.weight" => "conv.out_proj.weight",
            other => other,
        };
        return concat4("model.layers.", block_num, ".", hf_rest);
    }

    gguf_name.to_string()
}

fn hf_special_weight_to_gguf_stem(stem: &str) -> Option<&'static str> {
    match stem {
        "model.embed_tokens" => Some("token_embd"),
        "model.norm" => Some("output_norm"),
        "lm_head" => Some("output"),
        _ => None,
    }
}

fn hf_block_weight_to_gguf_stem(suffix_stem: &str) -> Option<&'static str> {
    match suffix_stem {
        "input_layernorm" => Some("attn_norm"),
        "self_attn.q_proj" => Some("attn_q"),
        "self_attn.k_proj" => Some("attn_k"),
        "self_attn.v_proj" => Some("attn_v"),
        "self_attn.o_proj" => Some("attn_output"),
        "post_attention_layernorm" => Some("ffn_norm"),
        "mlp.gate" | "mlp.router" | "block_sparse_moe.gate" => Some("ffn_gate_inp"),
        "mlp.gate_proj" => Some("ffn_gate"),
        "mlp.up_proj" => Some("ffn_up"),
        "mlp.down_proj" => Some("ffn_down"),
        "mlp.experts.gate_proj" | "mlp.switch_mlp.gate_proj" => Some("ffn_gate_exps"),
        "mlp.experts.up_proj" | "mlp.switch_mlp.up_proj" => Some("ffn_up_exps"),
        "mlp.experts.down_proj" | "mlp.switch_mlp.down_proj" => Some("ffn_down_exps"),
        "mlp.shared_expert.gate_proj" | "mlp.shared_experts.gate_proj" => Some("ffn_gate_shexp"),
        "mlp.shared_expert.up_proj" | "mlp.shared_experts.up_proj" => Some("ffn_up_shexp"),
        "mlp.shared_expert.down_proj" | "mlp.shared_experts.down_proj" => Some("ffn_down_shexp"),
        "mlp.shared_expert_gate" => Some("ffn_gate_inp_shexp"),
        "self_attn.q_norm" => Some("attn_q_norm"),
        "self_attn.k_norm" => Some("attn_k_norm"),
        _ => None,
    }
}

/// Map HuggingFace tensor names to GGUF naming.
///
/// HuggingFace uses names like `model.layers.0.self_attn.q_proj.weight`;
/// GGUF uses names like `blk.0.attn_q.weight`.
pub fn hf_to_gguf_name(hf_name: &str) -> String {
    // A bias is named as the weight beside it.
    if let Some(stem) = hf_name.strip_suffix(".bias") {
        if let Some(gguf_stem) = hf_special_weight_to_gguf_stem(stem) {
            let mut out = String::with_capacity(gguf_stem.len() + 5);
            out.push_str(gguf_stem);
            out.push_str(".bias");
            return out;
        }
        if let Some(rest) = hf_name.strip_prefix("model.layers.")
            && let Some((layer_idx, suffix)) = rest.split_once('.')
            && layer_idx.parse::<usize>().is_ok()
        {
            if let Some(suffix_stem) = suffix.strip_suffix(".bias")
                && let Some(gguf_stem) = hf_block_weight_to_gguf_stem(suffix_stem)
            {
                let mut out = String::with_capacity(4 + layer_idx.len() + 1 + gguf_stem.len() + 5);
                out.push_str("blk.");
                out.push_str(layer_idx);
                out.push('.');
                out.push_str(gguf_stem);
                out.push_str(".bias");
                return out;
            }
            return concat4("blk.", layer_idx, ".", suffix);
        }
        return hf_name.to_string();
    }

    if let Some(stem) = hf_name.strip_suffix(".weight")
        && let Some(gguf_stem) = hf_special_weight_to_gguf_stem(stem)
    {
        let mut out = String::with_capacity(gguf_stem.len() + 7);
        out.push_str(gguf_stem);
        out.push_str(".weight");
        return out;
    }

    let Some(rest) = hf_name.strip_prefix("model.layers.") else {
        return hf_name.to_string();
    };
    let Some((layer_idx, suffix)) = rest.split_once('.') else {
        return hf_name.to_string();
    };
    if layer_idx.parse::<usize>().is_err() {
        return hf_name.to_string();
    }

    if let Some(suffix_stem) = suffix.strip_suffix(".weight")
        && let Some(gguf_stem) = hf_block_weight_to_gguf_stem(suffix_stem)
    {
        let mut out = String::with_capacity(4 + layer_idx.len() + 1 + gguf_stem.len() + 7);
        out.push_str("blk.");
        out.push_str(layer_idx);
        out.push('.');
        out.push_str(gguf_stem);
        out.push_str(".weight");
        return out;
    }

    concat4("blk.", layer_idx, ".", suffix)
}

/// [`hf_to_gguf_name`] for Gemma 2 and Gemma 3, the
/// inverse of [`gguf_to_hf_name_gemma`].
///
/// Their four norms per block are named by what they wrap: the Hugging
/// Face `post_attention_layernorm` is the norm *after* attention
/// (`post_attention_norm`), and the feed-forward block has a pre- and a
/// post-norm of its own (`ffn_norm`, `post_ffw_norm`). Gemma 1 has the
/// Llama layout and uses the generic map.
pub fn hf_to_gguf_name_gemma(hf_name: &str) -> String {
    if let Some(rest) = hf_name.strip_prefix("model.layers.")
        && let Some((layer, suffix)) = rest.split_once('.')
        && layer.parse::<usize>().is_ok()
    {
        let gguf_suffix = match suffix {
            "post_attention_layernorm.weight" => Some("post_attention_norm.weight"),
            "pre_feedforward_layernorm.weight" => Some("ffn_norm.weight"),
            "post_feedforward_layernorm.weight" => Some("post_ffw_norm.weight"),
            "layer_scalar" => Some("layer_output_scale.weight"),
            _ => None,
        };
        if let Some(gguf_suffix) = gguf_suffix {
            return concat4("blk.", layer, ".", gguf_suffix);
        }
    }
    hf_to_gguf_name(hf_name)
}
