//! Model-config metadata of a GGUF export.

use super::{json_bool, json_f64, json_u32};

fn quantize_method_file_type(
    method: crate::cli::quantize::QuantizeMethod,
) -> pmetal_gguf::FileType {
    use pmetal_gguf::FileType;
    match method {
        crate::cli::quantize::QuantizeMethod::Dynamic => FileType::MostlyQ4KM,
        crate::cli::quantize::QuantizeMethod::Q8_0 => FileType::MostlyQ8_0,
        crate::cli::quantize::QuantizeMethod::Q8_1 => FileType::MostlyQ8_0,
        crate::cli::quantize::QuantizeMethod::Q6K => FileType::MostlyQ6K,
        crate::cli::quantize::QuantizeMethod::Q5KM => FileType::MostlyQ5KM,
        crate::cli::quantize::QuantizeMethod::Q5KS => FileType::MostlyQ5KS,
        crate::cli::quantize::QuantizeMethod::Q5_0 => FileType::MostlyQ5_0,
        crate::cli::quantize::QuantizeMethod::Q5_1 => FileType::MostlyQ5_1,
        crate::cli::quantize::QuantizeMethod::Q4KM => FileType::MostlyQ4KM,
        crate::cli::quantize::QuantizeMethod::Q4KS => FileType::MostlyQ4KS,
        crate::cli::quantize::QuantizeMethod::Q4_0 => FileType::MostlyQ4_0,
        crate::cli::quantize::QuantizeMethod::Q4_1 => FileType::MostlyQ4_1,
        crate::cli::quantize::QuantizeMethod::Iq4Nl => FileType::MostlyIq4Nl,
        crate::cli::quantize::QuantizeMethod::Iq4Xs => FileType::MostlyIq4Xs,
        crate::cli::quantize::QuantizeMethod::Iq3S => FileType::MostlyIq3S,
        crate::cli::quantize::QuantizeMethod::Iq3Xxs => FileType::MostlyIq3Xxs,
        crate::cli::quantize::QuantizeMethod::Iq2S => FileType::MostlyIq2S,
        crate::cli::quantize::QuantizeMethod::Iq2Xs => FileType::MostlyIq2Xs,
        crate::cli::quantize::QuantizeMethod::Iq2Xxs => FileType::MostlyIq2Xxs,
        crate::cli::quantize::QuantizeMethod::Iq1M => FileType::MostlyIq1M,
        crate::cli::quantize::QuantizeMethod::Iq1S => FileType::MostlyIq1S,
        crate::cli::quantize::QuantizeMethod::Q3KM => FileType::MostlyQ3KM,
        crate::cli::quantize::QuantizeMethod::Q3KS => FileType::MostlyQ3KS,
        crate::cli::quantize::QuantizeMethod::Q3KL => FileType::MostlyQ3KL,
        crate::cli::quantize::QuantizeMethod::Q2K => FileType::MostlyQ2K,
        crate::cli::quantize::QuantizeMethod::Q1_0 => FileType::MostlyQ1_0,
        crate::cli::quantize::QuantizeMethod::Tq1_0 => FileType::MostlyTq1_0,
        crate::cli::quantize::QuantizeMethod::Tq2_0 => FileType::MostlyTq2_0,
        crate::cli::quantize::QuantizeMethod::Mxfp4 => FileType::MostlyMxfp4Moe,
        crate::cli::quantize::QuantizeMethod::Nvfp4 => FileType::MostlyNvfp4,
        crate::cli::quantize::QuantizeMethod::Bf16 => FileType::MostlyBf16,
        crate::cli::quantize::QuantizeMethod::F16 => FileType::MostlyF16,
        crate::cli::quantize::QuantizeMethod::F32 => FileType::AllF32,
    }
}

fn add_arch_u32(
    builder: &mut pmetal_gguf::GgufBuilder,
    architecture: &str,
    suffix: &str,
    value: u32,
) {
    builder.add_u32(format!("{architecture}.{suffix}"), value);
}

fn add_arch_f32(
    builder: &mut pmetal_gguf::GgufBuilder,
    architecture: &str,
    suffix: &str,
    value: f32,
) {
    builder.add_f32(format!("{architecture}.{suffix}"), value);
}

fn add_arch_bool(
    builder: &mut pmetal_gguf::GgufBuilder,
    architecture: &str,
    suffix: &str,
    value: bool,
) {
    builder.add_bool(format!("{architecture}.{suffix}"), value);
}

pub(crate) fn add_hf_config_metadata(
    builder: &mut pmetal_gguf::GgufBuilder,
    arch: &super::ExportArch,
    config_json: Option<&serde_json::Value>,
    method: crate::cli::quantize::QuantizeMethod,
) {
    let architecture = arch.name;
    builder.add_string("general.type", "model");
    builder.add_u32(
        pmetal_gguf::keys::GENERAL_FILE_TYPE,
        quantize_method_file_type(method) as u32,
    );

    let Some(json) = config_json else {
        return;
    };

    let mut add_u32 = |hf_keys: &[&str], gguf_suffix: &str| {
        for hf_key in hf_keys {
            if let Some(value) = json_u32(json, hf_key) {
                add_arch_u32(builder, architecture, gguf_suffix, value);
                break;
            }
        }
    };

    add_u32(&["hidden_size", "n_embd", "dim"], "embedding_length");
    add_u32(&["num_hidden_layers", "n_layer", "n_layers"], "block_count");
    add_u32(
        &["num_attention_heads", "n_head", "n_heads"],
        "attention.head_count",
    );
    add_u32(
        &["num_key_value_heads", "n_kv_heads"],
        "attention.head_count_kv",
    );
    add_u32(
        &["intermediate_size", "n_inner", "hidden_dim"],
        "feed_forward_length",
    );
    add_u32(
        &[
            "max_position_embeddings",
            "n_ctx",
            "n_positions",
            "max_length",
            "max_sequence_length",
            "model_max_length",
        ],
        "context_length",
    );
    add_u32(&["vocab_size"], "vocab_size");
    add_u32(&["num_local_experts", "num_experts"], "expert_count");
    add_u32(
        &[
            "num_experts_per_tok",
            "num_experts_per_token",
            "top_k_experts",
        ],
        "expert_used_count",
    );
    add_u32(&["n_group"], "expert_group_count");
    add_u32(&["topk_group"], "expert_group_used_count");
    add_u32(&["moe_intermediate_size"], "expert_feed_forward_length");
    add_u32(
        &["shared_expert_intermediate_size"],
        "expert_shared_feed_forward_length",
    );

    if let Some(false) = json_bool(json, "is_causal") {
        add_arch_bool(builder, architecture, "attention.causal", false);
    }

    if let Some(value) = json_u32(json, "sliding_window") {
        add_arch_u32(builder, architecture, "attention.sliding_window", value);
    }

    let head_dim = json_u32(json, "head_dim").or_else(|| {
        let hidden = json_u32(json, "hidden_size")?;
        let heads = json_u32(json, "num_attention_heads")?;
        (heads != 0).then_some(hidden / heads)
    });
    // Transformers 5 moves the rope settings into `rope_parameters`; older
    // configs keep `rope_theta` at the top and any scaling in `rope_scaling`.
    let rope_parameters = json
        .get("rope_scaling")
        .filter(|value| value.is_object())
        .or_else(|| {
            json.get("rope_parameters")
                .filter(|value| value.is_object())
        });
    let rope_number = |key: &str| {
        json_f64(json, key).or_else(|| rope_parameters.and_then(|params| json_f64(params, key)))
    };
    if let Some(value) = head_dim {
        add_arch_u32(builder, architecture, "attention.key_length", value);
        add_arch_u32(builder, architecture, "attention.value_length", value);
        // The channels the rotation spans: the whole head unless the model
        // rotates a fraction of it.
        let rotary = (value as f64 * rope_number("partial_rotary_factor").unwrap_or(1.0)).round();
        add_arch_u32(builder, architecture, "rope.dimension_count", rotary as u32);
    }

    if let Some(value) = rope_number("rope_theta") {
        add_arch_f32(builder, architecture, "rope.freq_base", value as f32);
    }
    // Gemma 3's sliding-window layers rotate with a base of their own.
    if let Some(value) = json_f64(json, "rope_local_base_freq") {
        add_arch_f32(builder, architecture, "rope.freq_base_swa", value as f32);
    }
    for (key, suffix) in [
        ("attn_logit_softcapping", "attn_logit_softcapping"),
        ("final_logit_softcapping", "final_logit_softcapping"),
    ] {
        if let Some(value) = json_f64(json, key) {
            add_arch_f32(builder, architecture, suffix, value as f32);
        }
    }
    if let Some(value) = json_f64(json, "rms_norm_eps") {
        add_arch_f32(
            builder,
            architecture,
            "attention.layer_norm_rms_epsilon",
            value as f32,
        );
    }
    if let Some(value) = json_f64(json, "layer_norm_eps")
        .or_else(|| json_f64(json, "layer_norm_epsilon"))
        .or_else(|| json_f64(json, "norm_epsilon"))
    {
        add_arch_f32(
            builder,
            architecture,
            "attention.layer_norm_epsilon",
            value as f32,
        );
    }

    if arch.is_gemma4() {
        add_gemma4_metadata(builder, architecture, json);
    }

    // Llama 3.x's banded scaling is a tensor of the file (`rope_freqs`): stating
    // it as metadata too would apply it twice.
    let rope_scaling = rope_parameters
        .and_then(|value| value.as_object())
        .filter(|_| !arch.scales_rope_by_tensor());
    if let Some(rope_scaling) = rope_scaling {
        let rope_type = rope_scaling
            .get("rope_type")
            .or_else(|| rope_scaling.get("type"))
            .and_then(|value| value.as_str());
        if let Some(rope_type) = rope_type {
            let gguf_type = match rope_type.to_ascii_lowercase().as_str() {
                "linear" => Some("linear"),
                "yarn" => Some("yarn"),
                "su" | "longrope" => Some("longrope"),
                "none" => Some("none"),
                _ => None,
            };
            if let Some(gguf_type) = gguf_type {
                builder.add_string(format!("{architecture}.rope.scaling.type"), gguf_type);
            }
        }
        if let Some(value) = rope_scaling.get("factor").and_then(|value| value.as_f64()) {
            add_arch_f32(builder, architecture, "rope.scaling.factor", value as f32);
        }
        if let Some(value) = rope_scaling
            .get("original_max_position_embeddings")
            .or_else(|| rope_scaling.get("original_context_length"))
            .and_then(|value| value.as_u64())
            .and_then(|value| u32::try_from(value).ok())
        {
            add_arch_u32(
                builder,
                architecture,
                "rope.scaling.original_context_length",
                value,
            );
        }
        if let Some(value) = rope_scaling
            .get("attention_factor")
            .or_else(|| rope_scaling.get("attn_factor"))
            .and_then(|value| value.as_f64())
        {
            add_arch_f32(
                builder,
                architecture,
                "rope.scaling.yarn_attn_factor",
                value as f32,
            );
        }
        if let Some(value) = rope_scaling
            .get("beta_fast")
            .and_then(|value| value.as_f64())
        {
            add_arch_f32(
                builder,
                architecture,
                "rope.scaling.yarn_beta_fast",
                value as f32,
            );
        }
        if let Some(value) = rope_scaling
            .get("beta_slow")
            .and_then(|value| value.as_f64())
        {
            add_arch_f32(
                builder,
                architecture,
                "rope.scaling.yarn_beta_slow",
                value as f32,
            );
        }
    }
}

/// What a Gemma 4 file states per kind of layer, on top of the keys every
/// architecture has: the sliding-window pattern, the key/value heads of each
/// layer, the head width and the rotation of the two kinds of layer, and the
/// absence of per-layer input embeddings.
///
/// The head width, the rotated width and the rope base of the full-attention
/// layers are `attention.key_length`, `rope.dimension_count` and
/// `rope.freq_base`; the sliding-window layers' are the same keys with a `_swa`
/// suffix. The full-attention layers rotate the whole head: the share of it that
/// is unrotated is the `rope_freqs` tensor's, not a smaller width here.
fn add_gemma4_metadata(
    builder: &mut pmetal_gguf::GgufBuilder,
    architecture: &str,
    json: &serde_json::Value,
) {
    use pmetal_gguf::MetadataValue;
    let layer_types: Vec<bool> = json
        .get("layer_types")
        .and_then(|types| types.as_array())
        .map(|types| {
            types
                .iter()
                .map(|t| t.as_str() == Some("sliding_attention"))
                .collect()
        })
        .unwrap_or_default();
    builder.add_metadata(
        format!("{architecture}.attention.sliding_window_pattern"),
        MetadataValue::Array(
            layer_types
                .iter()
                .map(|s| MetadataValue::Bool(*s))
                .collect(),
        ),
    );

    let heads = json_u32(json, "num_key_value_heads");
    let global_heads = json_u32(json, "num_global_key_value_heads").or(heads);
    let k_eq_v = json_bool(json, "attention_k_eq_v").unwrap_or(false);
    if let Some(heads) = heads {
        let per_layer = layer_types
            .iter()
            .map(|sliding| {
                let count = if *sliding || !k_eq_v {
                    heads
                } else {
                    global_heads.unwrap_or(heads)
                };
                MetadataValue::Uint32(count)
            })
            .collect();
        builder.add_metadata(
            format!("{architecture}.attention.head_count_kv"),
            MetadataValue::Array(per_layer),
        );
    }

    if let Some(head_dim) = json_u32(json, "head_dim") {
        let global = json_u32(json, "global_head_dim").unwrap_or(head_dim);
        for (suffix, value) in [
            ("attention.key_length", global),
            ("attention.value_length", global),
            ("attention.key_length_swa", head_dim),
            ("attention.value_length_swa", head_dim),
            ("rope.dimension_count", global),
            ("rope.dimension_count_swa", head_dim),
        ] {
            add_arch_u32(builder, architecture, suffix, value);
        }
    }

    let rope_base = |kind: &str| {
        json.pointer(&format!("/rope_parameters/{kind}/rope_theta"))
            .and_then(|theta| theta.as_f64())
    };
    if let Some(theta) = rope_base("full_attention") {
        add_arch_f32(builder, architecture, "rope.freq_base", theta as f32);
    }
    if let Some(theta) = rope_base("sliding_attention") {
        add_arch_f32(builder, architecture, "rope.freq_base_swa", theta as f32);
    }

    // Required by the reference loader; zero says the model has none.
    add_arch_u32(
        builder,
        architecture,
        "embedding_length_per_layer_input",
        json_u32(json, "hidden_size_per_layer_input").unwrap_or(0),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_gguf::{GgufBuilder, GgufContent, MetadataValue};
    use std::io::Cursor;

    #[test]
    fn quantize_methods_have_matching_gguf_file_types() {
        use pmetal_gguf::FileType;

        assert_eq!(
            quantize_method_file_type(crate::cli::quantize::QuantizeMethod::Q4_0),
            FileType::MostlyQ4_0
        );
        assert_eq!(
            quantize_method_file_type(crate::cli::quantize::QuantizeMethod::Q5_1),
            FileType::MostlyQ5_1
        );
        assert_eq!(
            quantize_method_file_type(crate::cli::quantize::QuantizeMethod::Q1_0),
            FileType::MostlyQ1_0
        );
        assert_eq!(
            quantize_method_file_type(crate::cli::quantize::QuantizeMethod::Mxfp4),
            FileType::MostlyMxfp4Moe
        );
        assert_eq!(
            quantize_method_file_type(crate::cli::quantize::QuantizeMethod::Nvfp4),
            FileType::MostlyNvfp4
        );
    }

    #[test]
    fn hf_config_metadata_writes_the_standard_head_keys() {
        let config = serde_json::json!({
            "architectures": ["Qwen3ForCausalLM"],
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "intermediate_size": 14336,
            "max_position_embeddings": 32768,
            "vocab_size": 128256,
            "head_dim": 128,
            "rope_theta": 1000000.0,
            "rms_norm_eps": 0.000001
        });
        let mut builder = GgufBuilder::with_model("qwen3", "test");
        let arch = super::super::ExportArch::detect(Some(&config)).unwrap();
        add_hf_config_metadata(
            &mut builder,
            &arch,
            Some(&config),
            crate::cli::quantize::QuantizeMethod::Q4KM,
        );

        let bytes = builder.build_to_bytes().unwrap();
        let content = GgufContent::read(&mut Cursor::new(bytes)).unwrap();
        assert!(matches!(
            content.get_metadata("qwen3.attention.key_length"),
            Some(MetadataValue::Uint32(128))
        ));
        assert!(matches!(
            content.get_metadata("qwen3.attention.value_length"),
            Some(MetadataValue::Uint32(128))
        ));
        assert!(matches!(
            content.get_metadata("qwen3.rope.dimension_count"),
            Some(MetadataValue::Uint32(128))
        ));
        assert!(matches!(
            content.get_metadata("general.file_type"),
            Some(MetadataValue::Uint32(15))
        ));
    }
}
