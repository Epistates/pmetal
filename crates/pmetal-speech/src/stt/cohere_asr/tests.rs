use super::align::{
    forced_align, is_chinese_or_japanese_script, merge_tokens, nfkc_casefold, place_word_boundaries,
};
use super::config::{
    CohereAlignmentHeadConfig, CohereAsrConfig, CohereDecoderConfig, CohereEncoderConfig,
    CohereFeatureConfig, CohereProcessorConfig, subsampling_output_length,
};
use super::features::CohereFeatures;
use super::model::CohereAsrV2Model;
use crate::stt::{AsrModelKind, detect_asr_kind};
use pmetal_runtime::compat::{Array, Dtype};
use std::collections::HashMap;

fn nano_config_json() -> &'static str {
    r#"{
      "architectures": ["CohereAsrV2ForConditionalGeneration"],
      "model_type": "cohere_asr_v2",
      "dtype": "bfloat16",
      "encoder_config": {
        "model_type": "cohere_asr_v2_encoder",
        "hidden_size": 768,
        "num_hidden_layers": 24,
        "num_attention_heads": 8,
        "intermediate_size": 2304,
        "hidden_act": "silu",
        "attention_bias": false,
        "mlp_bias": true,
        "rms_norm_eps": 2.44140625e-10,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "convolution_bias": true,
        "conv_kernel_size": 9,
        "subsampling_factor": 8,
        "subsampling_conv_channels": 256,
        "subsampling_conv_kernel_size": 3,
        "subsampling_conv_stride": 2,
        "num_mel_bins": 128,
        "attention_output_bias": true,
        "feed_forward_residual_scale": 0.5,
        "qk_norm": true,
        "subsampling_act": "silu"
      },
      "decoder_config": {
        "model_type": "cohere_asr_v2_decoder",
        "vocab_size": 16384,
        "hidden_size": 1024,
        "num_hidden_layers": 4,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "intermediate_size": 3072,
        "hidden_act": "silu",
        "rms_norm_eps": 2.44140625e-10,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "attention_bias": false,
        "mlp_bias": false,
        "max_position_embeddings": 4096,
        "pad_token_id": 2,
        "bos_token_id": 4,
        "eos_token_id": 3,
        "encoder_hidden_size": 768
      },
      "vocab_size": 16384,
      "tie_word_embeddings": true,
      "is_encoder_decoder": true,
      "pad_token_id": 2,
      "bos_token_id": 4,
      "eos_token_id": 3,
      "decoder_start_token_id": 13764,
      "alignment_head_config": {
        "model_type": "cohere_asr_v2_alignment_head",
        "word_timestamp_layer": 8,
        "vocab_size": 14965,
        "word_boundary_layer": 18,
        "hidden_size": 256,
        "kernel_size": 5,
        "word_boundary_dilations": [1, 2, 4, 8]
      }
    }"#
}

#[test]
fn parses_nano_and_2b_configs_and_detects_kind() {
    let cfg = CohereAsrConfig::from_json(nano_config_json()).expect("nano config");
    assert_eq!(cfg.encoder_config.hidden_size, 768);
    assert_eq!(cfg.encoder_config.subsampling_stages(), 3);
    assert_eq!(cfg.encoder_config.subsampling_output_length(100), 13);
    assert_eq!(subsampling_output_length(160, 3, 2, 3), 20);
    let head = cfg.alignment_head_config.as_ref().expect("alignment head");
    assert_eq!(head.hidden_act, "gelu");
    assert_eq!(head.word_boundary_layer, 18);

    let big_json = nano_config_json()
        .replace("\"hidden_size\": 768", "\"hidden_size\": 1280")
        .replace(
            "\"encoder_hidden_size\": 768",
            "\"encoder_hidden_size\": 1280",
        )
        .replace("\"num_hidden_layers\": 24", "\"num_hidden_layers\": 48")
        .replace("\"intermediate_size\": 2304", "\"intermediate_size\": 3840")
        .replace("\"num_hidden_layers\": 4,", "\"num_hidden_layers\": 8,")
        .replace("\"word_boundary_layer\": 18", "\"word_boundary_layer\": 24");
    let big = CohereAsrConfig::from_json(&big_json).expect("2b config");
    assert_eq!(big.encoder_config.num_hidden_layers, 48);
    assert_eq!(big.decoder_config.num_hidden_layers, 8);
    assert_eq!(
        big.alignment_head_config
            .as_ref()
            .unwrap()
            .word_boundary_layer,
        24
    );

    let proc_json = r#"{
      "feature_extractor": {
        "feature_size": 128,
        "sampling_rate": 16000,
        "n_fft": 512,
        "win_length": 400,
        "hop_length": 160,
        "preemphasis": 0.97,
        "max_audio_clip_s": 35,
        "overlap_chunk_second": 5
      },
      "subsampling_factor": 8,
      "word_boundary_window_frames": 48,
      "word_boundary_penalty": 0.05,
      "word_boundary_min_duration_frames": 6
    }"#;
    let proc_cfg = CohereProcessorConfig::from_json(proc_json).expect("proc config");
    assert_eq!(proc_cfg.word_boundary_min_duration_frames, 6);

    let tmp = std::env::temp_dir().join(format!("pmetal-cohere-detect-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("tempdir");
    std::fs::write(tmp.join("config.json"), nano_config_json()).unwrap();
    assert_eq!(
        detect_asr_kind(&tmp).expect("detect cohere"),
        AsrModelKind::CohereAsrV2
    );
    std::fs::write(tmp.join("config.json"), r#"{"model_type": "qwen3_asr"}"#).unwrap();
    assert_eq!(
        detect_asr_kind(&tmp).expect("detect qwen3"),
        AsrModelKind::Qwen3Asr
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn feature_extractor_shapes_normalization_and_energy_chunking() {
    let fx = CohereFeatures::new(CohereFeatureConfig::default()).expect("features");
    // 1.5 s at 16 kHz -> 150 frames
    let samples: Vec<f32> = (0..24_000)
        .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin() * 0.25)
        .collect();
    assert_eq!(fx.valid_frames(samples.len()), 150);
    let mel = fx.extract(&samples).expect("extract");
    assert_eq!(mel.shape(), &[1, 150, 128]);
    let data = mel.as_dtype(Dtype::Float32);
    let vals = data.as_slice::<f32>();
    // Each bin across time has near-zero mean and ~unit std.
    let bin0: Vec<f32> = (0..150).map(|t| vals[t * 128]).collect();
    let mean0 = bin0.iter().sum::<f32>() / 150.0;
    assert!(mean0.abs() < 1e-4, "bin0 mean {mean0}");

    // 45 s audio with silence around 32 s -> split near 32 s.
    let mut long = vec![0.3f32; 45 * 16_000];
    for s in &mut long[32 * 16_000..33 * 16_000] {
        *s = 0.0001;
    }
    let chunks = fx.split_audio_chunks(&long);
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].0, 0);
    assert!((32 * 16_000..33 * 16_000).contains(&chunks[0].1));
    assert_eq!(chunks[1], (chunks[0].1, long.len()));
}

#[test]
fn synthetic_nemo_checkpoint_loads_strictly_and_runs_forward() {
    let enc_h = 32;
    let dec_h = 32;
    let mel_bins = 16;
    let sub_ch = 8;
    let wb_h = 16;
    let vocab = 64;
    let ctc_vocab = 32;
    let cfg = CohereAsrConfig {
        model_type: "cohere_asr_v2".to_owned(),
        encoder_config: CohereEncoderConfig {
            hidden_size: enc_h,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            head_dim: Some(8),
            intermediate_size: 48,
            hidden_act: "silu".to_owned(),
            subsampler_hidden_act: "silu".to_owned(),
            attention_bias: false,
            attention_output_bias: true,
            mlp_bias: true,
            convolution_bias: true,
            conv_kernel_size: 5,
            subsampling_factor: 8,
            subsampling_conv_channels: sub_ch,
            subsampling_conv_kernel_size: 3,
            subsampling_conv_stride: 2,
            num_mel_bins: mel_bins,
            rms_norm_eps: 1e-5,
            feed_forward_residual_scale: 0.5,
            qk_norm: true,
            rope_parameters: None,
        },
        decoder_config: CohereDecoderConfig {
            vocab_size: vocab,
            hidden_size: dec_h,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(8),
            intermediate_size: 48,
            encoder_hidden_size: Some(enc_h),
            hidden_act: "silu".to_owned(),
            rms_norm_eps: 1e-5,
            rope_parameters: None,
            attention_bias: false,
            mlp_bias: false,
            max_position_embeddings: 128,
        },
        alignment_head_config: Some(CohereAlignmentHeadConfig {
            word_timestamp_layer: 0,
            vocab_size: ctc_vocab,
            word_boundary_layer: 1,
            hidden_size: wb_h,
            kernel_size: 5,
            word_boundary_dilations: vec![1, 2],
            hidden_act: "gelu".to_owned(),
        }),
        vocab_size: vocab,
        tie_word_embeddings: true,
        pad_token_id: 2,
        bos_token_id: 4,
        eos_token_id: 3,
        decoder_start_token_id: 5,
    };
    cfg.validate().expect("valid synthetic config");

    let mut t: HashMap<String, Array> = HashMap::new();
    let zeros = |shape: &[i32]| Array::zeros(shape, Dtype::Bfloat16);
    let ones = |shape: &[i32]| Array::ones(shape, Dtype::Bfloat16);
    let small = |shape: &[i32]| {
        let len: usize = shape.iter().map(|&d| d as usize).product();
        let data: Vec<f32> = (0..len).map(|i| ((i % 7) as f32 - 3.0) * 0.01).collect();
        Array::from_f32_slice(&data, shape).as_dtype(Dtype::Bfloat16)
    };

    // Unused featurizer buffers (must be safely ignored)
    t.insert(
        "preprocessor.featurizer.fb".into(),
        zeros(&[1, mel_bins, 257]),
    );
    t.insert("preprocessor.featurizer.window".into(), zeros(&[400]));

    // Subsampler (PyTorch Conv2d layout)
    t.insert(
        "encoder.pre_encode.conv.0.weight".into(),
        small(&[sub_ch, 1, 3, 3]),
    );
    t.insert("encoder.pre_encode.conv.0.bias".into(), zeros(&[sub_ch]));
    for s in 0..2 {
        let dw = 3 * s + 2;
        let pw = 3 * s + 3;
        t.insert(
            format!("encoder.pre_encode.conv.{dw}.weight"),
            small(&[sub_ch, 1, 3, 3]),
        );
        t.insert(
            format!("encoder.pre_encode.conv.{dw}.bias"),
            zeros(&[sub_ch]),
        );
        t.insert(
            format!("encoder.pre_encode.conv.{pw}.weight"),
            small(&[sub_ch, sub_ch, 1, 1]),
        );
        t.insert(
            format!("encoder.pre_encode.conv.{pw}.bias"),
            zeros(&[sub_ch]),
        );
    }
    t.insert(
        "encoder.pre_encode.out.weight".into(),
        small(&[enc_h, sub_ch * (mel_bins / 8)]),
    );
    t.insert("encoder.pre_encode.out.bias".into(), zeros(&[enc_h]));
    t.insert("encoder.final_norm.weight".into(), ones(&[enc_h]));

    // 2 Encoder Conformer layers
    for i in 0..2 {
        let p = format!("encoder.layers.{i}");
        for ff in ["feed_forward1", "feed_forward2"] {
            t.insert(format!("{p}.{ff}.gate_proj.weight"), small(&[48, enc_h]));
            t.insert(format!("{p}.{ff}.gate_proj.bias"), zeros(&[48]));
            t.insert(format!("{p}.{ff}.up_proj.weight"), small(&[48, enc_h]));
            t.insert(format!("{p}.{ff}.up_proj.bias"), zeros(&[48]));
            t.insert(format!("{p}.{ff}.down_proj.weight"), small(&[enc_h, 48]));
            t.insert(format!("{p}.{ff}.down_proj.bias"), zeros(&[enc_h]));
        }
        t.insert(format!("{p}.norm_feed_forward1.weight"), ones(&[enc_h]));
        t.insert(format!("{p}.norm_feed_forward2.weight"), ones(&[enc_h]));
        t.insert(format!("{p}.norm_self_att.weight"), ones(&[enc_h]));
        t.insert(format!("{p}.norm_conv.weight"), ones(&[enc_h]));
        t.insert(
            format!("{p}.self_attn.linear_q.weight"),
            small(&[enc_h, enc_h]),
        );
        t.insert(
            format!("{p}.self_attn.linear_k.weight"),
            small(&[enc_h, enc_h]),
        );
        t.insert(
            format!("{p}.self_attn.linear_v.weight"),
            small(&[enc_h, enc_h]),
        );
        t.insert(
            format!("{p}.self_attn.linear_out.weight"),
            small(&[enc_h, enc_h]),
        );
        t.insert(format!("{p}.self_attn.linear_out.bias"), zeros(&[enc_h]));
        t.insert(format!("{p}.self_attn.q_norm.weight"), ones(&[8]));
        t.insert(format!("{p}.self_attn.k_norm.weight"), ones(&[8]));
        // PyTorch Conv1d [O, I, K]
        t.insert(
            format!("{p}.conv.pointwise_conv1.weight"),
            small(&[2 * enc_h, enc_h, 1]),
        );
        t.insert(
            format!("{p}.conv.pointwise_conv1.bias"),
            zeros(&[2 * enc_h]),
        );
        t.insert(
            format!("{p}.conv.depthwise_conv.weight"),
            small(&[enc_h, 1, 5]),
        );
        t.insert(format!("{p}.conv.depthwise_conv.bias"), zeros(&[enc_h]));
        t.insert(
            format!("{p}.conv.pointwise_conv2.weight"),
            small(&[enc_h, enc_h, 1]),
        );
        t.insert(format!("{p}.conv.pointwise_conv2.bias"), zeros(&[enc_h]));
        t.insert(format!("{p}.conv.batch_norm.weight"), ones(&[enc_h]));
        t.insert(format!("{p}.conv.batch_norm.bias"), zeros(&[enc_h]));
        t.insert(format!("{p}.conv.batch_norm.running_mean"), zeros(&[enc_h]));
        t.insert(format!("{p}.conv.batch_norm.running_var"), ones(&[enc_h]));
        t.insert(
            format!("{p}.conv.batch_norm.num_batches_tracked"),
            Array::from_int(1),
        );
    }

    // Decoder
    t.insert(
        "transf_decoder._decoder.embedding.token_embedding.weight".into(),
        small(&[vocab, dec_h]),
    );
    t.insert(
        "transf_decoder._decoder.encoder_bridge.weight".into(),
        small(&[dec_h, enc_h]),
    );
    t.insert(
        "transf_decoder._decoder.final_norm.weight".into(),
        ones(&[dec_h]),
    );
    for i in 0..2 {
        let p = format!("transf_decoder._decoder.layers.{i}");
        t.insert(format!("{p}.self_norm.weight"), ones(&[dec_h]));
        t.insert(
            format!("{p}.self_attention.q_proj.weight"),
            small(&[dec_h, dec_h]),
        );
        t.insert(
            format!("{p}.self_attention.k_proj.weight"),
            small(&[16, dec_h]),
        );
        t.insert(
            format!("{p}.self_attention.v_proj.weight"),
            small(&[16, dec_h]),
        );
        t.insert(
            format!("{p}.self_attention.o_proj.weight"),
            small(&[dec_h, dec_h]),
        );
        t.insert(format!("{p}.self_attention.q_norm.weight"), ones(&[8]));
        t.insert(format!("{p}.self_attention.k_norm.weight"), ones(&[8]));
        t.insert(format!("{p}.cross_norm.weight"), ones(&[dec_h]));
        t.insert(
            format!("{p}.cross_attention.q_proj.weight"),
            small(&[dec_h, dec_h]),
        );
        t.insert(
            format!("{p}.cross_attention.k_proj.weight"),
            small(&[dec_h, dec_h]),
        );
        t.insert(
            format!("{p}.cross_attention.v_proj.weight"),
            small(&[dec_h, dec_h]),
        );
        t.insert(
            format!("{p}.cross_attention.o_proj.weight"),
            small(&[dec_h, dec_h]),
        );
        t.insert(format!("{p}.cross_attention.q_norm.weight"), ones(&[8]));
        t.insert(format!("{p}.cross_attention.k_norm.weight"), ones(&[8]));
        t.insert(format!("{p}.ffn_norm.weight"), ones(&[dec_h]));
        t.insert(format!("{p}.ffn.gate_proj.weight"), small(&[48, dec_h]));
        t.insert(format!("{p}.ffn.up_proj.weight"), small(&[48, dec_h]));
        t.insert(format!("{p}.ffn.down_proj.weight"), small(&[dec_h, 48]));
    }

    // Alignment heads (loaded in BF16, must be promoted to Float32!)
    t.insert(
        "aux_ctc.heads.0.net.1.weight".into(),
        small(&[ctc_vocab, enc_h, 1]),
    );
    t.insert("aux_ctc.heads.0.net.1.bias".into(), zeros(&[ctc_vocab]));
    t.insert(
        "aux_ctc.boundary_head.enc_proj.weight".into(),
        small(&[wb_h, enc_h]),
    );
    t.insert("aux_ctc.boundary_head.enc_proj.bias".into(), zeros(&[wb_h]));
    t.insert("aux_ctc.boundary_head.sub".into(), zeros(&[8, wb_h]));
    t.insert(
        "aux_ctc.boundary_head.mel_proj.weight".into(),
        small(&[wb_h, mel_bins, 5]),
    );
    t.insert("aux_ctc.boundary_head.mel_proj.bias".into(), zeros(&[wb_h]));
    for b in 0..2 {
        t.insert(
            format!("aux_ctc.boundary_head.blocks.{b}.norm.weight"),
            ones(&[wb_h]),
        );
        t.insert(
            format!("aux_ctc.boundary_head.blocks.{b}.norm.bias"),
            zeros(&[wb_h]),
        );
        t.insert(
            format!("aux_ctc.boundary_head.blocks.{b}.conv.weight"),
            small(&[wb_h, wb_h, 5]),
        );
        t.insert(
            format!("aux_ctc.boundary_head.blocks.{b}.conv.bias"),
            zeros(&[wb_h]),
        );
        t.insert(
            format!("aux_ctc.boundary_head.blocks.{b}.pw.weight"),
            small(&[wb_h, wb_h, 1]),
        );
        t.insert(
            format!("aux_ctc.boundary_head.blocks.{b}.pw.bias"),
            zeros(&[wb_h]),
        );
    }
    t.insert(
        "aux_ctc.boundary_head.out.weight".into(),
        small(&[2, wb_h, 1]),
    );
    t.insert("aux_ctc.boundary_head.out.bias".into(), zeros(&[2]));

    let model = CohereAsrV2Model::from_tensors(&cfg, t, None).expect("strict load");
    let mel = Array::zeros(&[1, 40, mel_bins], Dtype::Float32);
    let enc_out = model.encoder.forward(&mel, &[0, 1]);
    assert_eq!(enc_out.last_hidden_state.shape(), &[1, 5, enc_h]);

    let head = model.alignment_head.as_ref().expect("head");
    let ctc_logits = head.ctc.forward(&enc_out.captured[&0]);
    assert_eq!(ctc_logits.dtype(), Dtype::Float32);
    assert_eq!(ctc_logits.shape(), &[1, 5, ctc_vocab]);

    let wb_logits = head.boundary.forward(&enc_out.captured[&1], &mel);
    assert_eq!(wb_logits.dtype(), Dtype::Float32);
    assert_eq!(wb_logits.shape(), &[1, 40, 2]);

    let tokens = model
        .decoder
        .generate(&[5, 6, 7], &enc_out.last_hidden_state, 4, 3)
        .expect("generate");
    assert!(tokens.len() <= 4);
}

#[test]
fn ctc_forced_alignment_handles_adjacent_repeats_and_merging() {
    // Vocab size = 4, blank = 0. Targets = [1, 1, 2] -> must separate the two 1s with blank 0.
    let v = 4usize;
    let blank = 0usize;
    let frames = 6usize;
    let mut lp = vec![-10.0f32; frames * v];
    let prefer = [1, 1, 0, 1, 2, 2];
    for (t, &cls) in prefer.iter().enumerate() {
        lp[t * v + cls] = -0.01;
    }
    let path = forced_align(&lp, frames, v, &[1, 1, 2], blank).expect("valid forced_align");
    let spans = merge_tokens(&path, blank);
    assert_eq!(spans.len(), 3, "path={path:?}");
    assert_eq!(spans[0], (0, 2));
    assert_eq!(spans[1], (3, 4));
    assert_eq!(spans[2], (4, 6));
}

#[test]
fn ctc_forced_alignment_validates_bounds_and_allocation_cap() {
    let lp = vec![-1.0f32; 4 * 3];
    assert!(forced_align(&lp, 4, 3, &[3], 0).is_err());
    assert!(forced_align(&lp, 4, 3, &[1], 3).is_err());
    assert!(forced_align(&[], 4, 3, &[1], 0).is_err());
    assert!(forced_align(&lp, 4, 0, &[0], 0).is_err());
    // Overflowing frame * state product must error instead of panicking or OOMing.
    assert!(forced_align(&lp, usize::MAX, 1, &[0], 0).is_err());
    // Exceeds MAX_ALIGN_CELLS cap.
    let huge_targets = vec![0usize; 2000];
    let short_lp = vec![0.0f32; 20_000];
    assert!(forced_align(&short_lp, 20_000, 1, &huge_targets, 0).is_err());
}

#[test]
fn boundary_dp_respects_ordering_min_duration_and_infeasibility() {
    let start_scores = vec![-2.0, 0.0, -2.0, -2.0, -2.0, -2.0, 0.0, -2.0, -2.0, -2.0];
    let end_scores = vec![-2.0, -2.0, -2.0, -2.0, 0.0, -2.0, -2.0, -2.0, 0.0, -2.0];
    let res = place_word_boundaries(
        &start_scores,
        &end_scores,
        &[(1.0, 4.0), (6.0, 8.0)],
        2.0,
        0.05,
        2,
    )
    .expect("feasible");
    assert_eq!(res, vec![(1, 4), (6, 8)]);

    // Two words in 3 positions with min_duration = 3 is infeasible.
    let infeasible = place_word_boundaries(
        &[0.0; 4],
        &[0.0; 4],
        &[(0.0, 2.0), (2.0, 3.0)],
        4.0,
        0.05,
        3,
    );
    assert!(infeasible.is_none());
}

#[test]
fn unicode_nfkc_casefold_and_cjk_script_detection() {
    assert_eq!(nfkc_casefold("Straße"), "strasse");
    assert_eq!(nfkc_casefold("λόγος"), "λόγοσ");
    assert_eq!(nfkc_casefold("１２３"), "123");
    assert!(is_chinese_or_japanese_script("これは日本語のテストです"));
    assert!(is_chinese_or_japanese_script("今天天气很好"));
    assert!(!is_chinese_or_japanese_script(
        "Hello world, this is English."
    ));
}
