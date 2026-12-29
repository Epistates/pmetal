//! Golden deterministic unit & integration tests for `pmetal-music`.
//!
//! Covers precision/sampler enums, sampling & request validation, prompt/CoT/ABC
//! contract helpers, language detection, streaming timeline math, and seeded
//! sampling primitives (no model weight downloads).

use pmetal_music::contract::{
    COT_RETRY_SEED_STRIDE, MAX_CODE_NEW_TOKENS, MAX_DURATION_SECONDS,
    MIN_AUTOMATIC_DURATION_SECONDS, automatic_code_generation_budget, build_chat_prompt,
    code_generation_budget, completed_abc_prefix, cot_retry_seed, dit_language, extract_cot,
    format_condition, given_plan_prefix, is_instrumental_lyric, parse_cot_metadata,
    prepare_user_prompt, replace_cot_duration, score_metas,
};
use pmetal_music::sampling::{MusicRng, logits_to_probs, penalize_rows, truncate_probs};
use pmetal_music::timeline::{CODEC_TAIL, SAMPLES_PER_FRAME};
use pmetal_music::{
    CHANNELS, CONTEXT, DitCondition, DitSamplerKind, FRAME_RATE, HOP, MUSIC_TOKEN_RATE_HZ,
    MUSIC_TOKEN_VOCAB, MusicPipelineConfig, MusicPrecision, MusicRequest, MusicSamplingConfig,
    MusicTimeline, SAMPLE_RATE, StageSampling, WINDOW_FRAMES,
};
use pmetal_runtime::compat::Array;
use std::collections::BTreeMap;

// --- MusicPrecision ---

#[test]
fn music_precision_parse_bits_and_subdirs() {
    assert_eq!(
        MusicPrecision::parse("4bit").expect("4bit"),
        MusicPrecision::Mlx4Bit
    );
    assert_eq!(
        MusicPrecision::parse("int4").expect("int4"),
        MusicPrecision::Mlx4Bit
    );
    assert_eq!(
        MusicPrecision::parse("8bit").expect("8bit"),
        MusicPrecision::Mlx8Bit
    );
    assert_eq!(
        MusicPrecision::parse("int8").expect("int8"),
        MusicPrecision::Mlx8Bit
    );
    assert_eq!(
        MusicPrecision::parse("bf16").expect("bf16"),
        MusicPrecision::Bf16
    );
    assert_eq!(MusicPrecision::Mlx4Bit.bits(), 4);
    assert_eq!(MusicPrecision::Mlx8Bit.bits(), 8);
    assert_ne!(
        MusicPrecision::Mlx4Bit.lm_subdir(),
        MusicPrecision::Mlx8Bit.lm_subdir()
    );
    assert!(MusicPrecision::parse("fp32").is_err());
    assert!(MusicPrecision::parse("q4").is_err());
}

// --- DitSamplerKind ---

#[test]
fn dit_sampler_parse_steps_and_nfe() {
    let mid = DitSamplerKind::parse("midpoint").expect("midpoint");
    assert_eq!(mid, DitSamplerKind::Midpoint);
    assert_eq!(mid.default_steps(), 16);
    assert_eq!(mid.evaluations(16), 32);

    let ab3 = DitSamplerKind::parse("AB3").expect("ab3");
    assert_eq!(ab3, DitSamplerKind::Ab3);
    assert_eq!(ab3.default_steps(), 15);
    assert_eq!(ab3.evaluations(15), 16);

    for alias in ["euler", "euler50", "euler16"] {
        let e = DitSamplerKind::parse(alias).expect(alias);
        assert_eq!(e, DitSamplerKind::Euler);
        assert_eq!(e.default_steps(), 50);
        assert_eq!(e.evaluations(50), 50);
    }
    assert!(DitSamplerKind::parse("rk4").is_err());
}

// --- StageSampling & MusicSamplingConfig ---

#[test]
fn default_music_sampling_config_is_valid() {
    let cfg = MusicSamplingConfig::default();
    assert!(cfg.validate().is_ok());
}

#[test]
fn stage_sampling_rejects_out_of_range_temperature() {
    let mut s = MusicSamplingConfig::default().plan;
    s.temperature = 0.01;
    assert!(s.validate("plan").is_err());
    s.temperature = 2.5;
    assert!(s.validate("plan").is_err());
    s.temperature = 1.0;
    assert!(s.validate("plan").is_ok());
}

#[test]
fn stage_sampling_rejects_invalid_top_k_top_p_penalty() {
    let base = MusicSamplingConfig::default().music;
    let mut bad_k = base;
    bad_k.top_k = 0;
    assert!(bad_k.validate("music").is_err());

    let mut bad_p = base;
    bad_p.top_p = 1.1;
    assert!(bad_p.validate("music").is_err());

    let mut bad_pen = base;
    bad_pen.penalty = 0.9;
    assert!(bad_pen.validate("music").is_err());
}

#[test]
fn stage_sampling_accepts_boundary_values() {
    let s = StageSampling {
        temperature: 0.05,
        top_k: 1,
        top_p: 0.01,
        penalty: 1.0,
        window: 0,
    };
    assert!(s.validate("abc").is_ok());
}

// --- MusicPipelineConfig & MusicRequest ---

#[test]
fn music_pipeline_config_default_values() {
    let cfg = MusicPipelineConfig::default();
    assert_eq!(cfg.precision, MusicPrecision::Mlx4Bit);
    assert!(cfg.use_drafter);
    assert!(cfg.draft_text_tokens > 0);
    assert!(cfg.draft_music_tokens > 0);
}

#[test]
fn music_request_measures_unicode_characters_instead_of_utf8_bytes() {
    let mut request = MusicRequest::new("界".repeat(4095));
    request.lyrics = "é".into();
    assert!(request.validate().is_ok());
    request.lyrics.push('ü');
    assert!(request.validate().is_err());
}

#[test]
fn music_request_validation_happy_and_error_paths() {
    let req = MusicRequest::new("upbeat synthwave track");
    assert!(req.validate().is_ok());

    let mut empty_caption = req.clone();
    empty_caption.caption = "   ".to_string();
    assert!(empty_caption.validate().is_err());

    let mut bad_dur = req.clone();
    bad_dur.duration = Some(MAX_DURATION_SECONDS + 10.0);
    assert!(bad_dur.validate().is_err());

    let mut tiny_dur = req.clone();
    tiny_dur.duration = Some(0.01);
    assert!(tiny_dur.validate().is_err());

    let mut bad_bpm = req.clone();
    bad_bpm.bpm = Some(400.0);
    assert!(bad_bpm.validate().is_err());
}

// --- Contract constants & prompt builders ---

#[test]
fn contract_constants_are_internally_consistent() {
    assert_eq!(MUSIC_TOKEN_RATE_HZ, 25);
    assert_eq!(MUSIC_TOKEN_VOCAB, 32_768);
    assert_eq!(MAX_CODE_NEW_TOKENS, 600 * 25);
    assert_eq!(FRAME_RATE, 25);
    assert_eq!(SAMPLE_RATE, 48_000);
    assert_eq!(CHANNELS, 2);
    assert_eq!(SAMPLES_PER_FRAME, 1920);
    assert_eq!(CODEC_TAIL, 480);
    assert_eq!(WINDOW_FRAMES, CONTEXT + HOP);
}

#[test]
fn is_instrumental_lyric_recognizes_empty_tags_and_markers() {
    assert!(is_instrumental_lyric(""));
    assert!(is_instrumental_lyric("   \n  "));
    assert!(is_instrumental_lyric("[Instrumental]"));
    assert!(is_instrumental_lyric("[Intro]\n[Verse]\n[Outro]"));
    assert!(!is_instrumental_lyric(
        "[Verse]\nWalking down the quiet street"
    ));
}

#[test]
fn prepare_user_prompt_normalizes_instrumental_and_rejects_empty_caption() {
    assert!(prepare_user_prompt("", "hello").is_err());
    let inst = prepare_user_prompt("ambient piano", "[Intro]").expect("inst");
    assert!(inst.contains("ambient piano"));
    assert!(inst.contains("[Instrumental]"));

    let vocal = prepare_user_prompt("indie rock", "[Verse]\nLights fade out").expect("vocal");
    assert!(vocal.contains("Lights fade out"));
}

#[test]
fn build_chat_prompt_toggles_abc_mode() {
    let without_abc = build_chat_prompt("caption here", false);
    let with_abc = build_chat_prompt("caption here", true);
    assert!(without_abc.contains("caption here"));
    assert!(with_abc.contains("caption here"));
    assert_ne!(without_abc, with_abc);
}

// --- CoT & ABC metadata ---

#[test]
fn extract_cot_handles_closed_and_unclosed_think_blocks() {
    let (body, closed) = extract_cot("<think>\nbpm: 120\n</think>\ntrailing");
    assert!(closed);
    assert!(body.contains("bpm: 120"));

    let (body2, closed2) = extract_cot("<think>\nbpm: 90\n");
    assert!(!closed2);
    assert!(body2.contains("bpm: 90"));
}

#[test]
fn parse_cot_metadata_reads_fields_cleanly() {
    let yaml = "bpm: 128\nduration: 42\nkeyscale: A minor\ntimesignature: 4\nlanguage: en\n";
    let meta = parse_cot_metadata(yaml).expect("parse yaml");
    assert_eq!(meta.bpm, Some(128.0));
    assert_eq!(meta.duration, Some(42.0));
    assert_eq!(meta.keyscale.as_deref(), Some("A minor"));
    assert_eq!(meta.timesignature.as_deref(), Some("4"));
    assert_eq!(meta.language.as_deref(), Some("en"));
}

#[test]
fn replace_cot_duration_updates_duration_field() {
    let cot = "bpm: 120\nduration: 30\nkeyscale: C major\n";
    let updated = replace_cot_duration(cot, 75.0).expect("replace");
    let meta = parse_cot_metadata(&updated).expect("reparse");
    assert_eq!(meta.duration, Some(75.0));
    assert_eq!(meta.bpm, Some(120.0));
}

#[test]
fn given_plan_prefix_injects_user_overrides() {
    let mut given = BTreeMap::new();
    given.insert("bpm", "140".to_string());
    given.insert("keyscale", "D minor".to_string());
    // Injects the first missing/mismatching field in PLAN_FIELDS order.
    let prefix = given_plan_prefix("", &given).expect("prefix");
    assert_eq!(prefix, "bpm: 140\n");
    let prefix2 = given_plan_prefix(&prefix, &given).expect("prefix2");
    assert!(prefix2.contains("bpm: 140"));
    assert!(prefix2.contains("keyscale: D minor"));
    assert!(given_plan_prefix(&prefix2, &given).is_none());
}

#[test]
fn code_generation_budget_and_automatic_floor() {
    assert_eq!(
        code_generation_budget(10.0, MAX_CODE_NEW_TOKENS).expect("10s"),
        250
    );
    assert!(code_generation_budget(10.0, 100).is_err());
    assert!(code_generation_budget(-5.0, 1000).is_err());

    let meta = pmetal_music::PlanMetadata {
        duration: Some(5.0),
        ..Default::default()
    };
    let (budget, resolved) =
        automatic_code_generation_budget(&meta, MAX_CODE_NEW_TOKENS).expect("auto budget");
    assert!(resolved >= MIN_AUTOMATIC_DURATION_SECONDS);
    assert!(budget >= (MIN_AUTOMATIC_DURATION_SECONDS as usize) * MUSIC_TOKEN_RATE_HZ);
}

#[test]
fn completed_abc_prefix_and_score_metas_parse_headers() {
    let abc = "X:1\nM:3/4\nQ:1/4=112\nK:Gmaj\n| G A B | c d e |\n";
    let wrapped = completed_abc_prefix(abc);
    assert!(wrapped.contains("M:3/4"));
    let meta = score_metas(abc);
    assert_eq!(meta.bpm, Some(112.0));
    assert!(meta.timesignature.is_some());
    assert!(meta.keyscale.is_some());
}

// --- Language detection & DiT conditioning ---

#[test]
fn dit_language_handles_instrumental_planned_and_scripts() {
    assert_eq!(dit_language(Some("en"), "[Instrumental]"), "zxx");
    assert_eq!(dit_language(Some("es"), "Hola mundo"), "es");
    assert_eq!(dit_language(None, "你好世界"), "zh");
    assert_eq!(dit_language(None, "こんにちは"), "ja");
    assert_eq!(dit_language(None, "안녕하세요"), "ko");
    assert_eq!(dit_language(None, "Привет мир"), "ru");
    assert_eq!(dit_language(None, "Hello world"), "en");
}

#[test]
fn format_condition_includes_caption_lyrics_and_metadata() {
    let cond = DitCondition {
        caption: "lo-fi hip hop".to_string(),
        lyrics: "[Instrumental]".to_string(),
        duration_seconds: 60.0,
        bpm: Some(85.0),
        timesignature: Some("4".to_string()),
        keyscale: Some("F major".to_string()),
        vocal_language: Some("zxx".to_string()),
    };
    let (prompt_txt, lyrics_txt) = format_condition(&cond);
    assert!(prompt_txt.contains("lo-fi hip hop"));
    assert!(prompt_txt.contains("85"));
    assert!(prompt_txt.contains("F major"));
    assert!(lyrics_txt.contains("[Instrumental]"));
}

#[test]
fn cot_retry_seed_uses_stride() {
    assert_eq!(cot_retry_seed(42, 0), 42);
    assert_eq!(cot_retry_seed(42, 1), 42 + COT_RETRY_SEED_STRIDE);
    assert_eq!(cot_retry_seed(42, 3), 42 + 3 * COT_RETRY_SEED_STRIDE);
}

// --- MusicTimeline ---

#[test]
fn timeline_initial_state_and_empty_window() {
    let tl = MusicTimeline::new(0, 123);
    assert_eq!(tl.total_tokens(), 0);
    assert_eq!(tl.emitted_frames(), 0);
    assert_eq!(tl.emitted_samples(), 0);
    assert!(tl.next_window().is_none());
}

#[test]
fn timeline_streams_first_window_and_tracks_tokens() {
    let mut tl = MusicTimeline::new(0, 99);
    let toks: Vec<i32> = (0..100).collect();
    tl.push_tokens(&toks);
    assert_eq!(tl.total_tokens(), 100);
    assert!(tl.next_window().is_none()); // not finished and < WINDOW_FRAMES

    tl.finish();
    let spec = tl.next_window().expect("final short window available");
    assert_eq!(tl.window_tokens(&spec).len(), 100);
}

#[test]
fn timeline_emits_full_window_once_enough_tokens_arrive() {
    let mut tl = MusicTimeline::new(0, 7);
    let toks: Vec<i32> = (0..WINDOW_FRAMES as i32).collect();
    tl.push_tokens(&toks);
    let spec = tl.next_window().expect("full window ready");
    assert_eq!(tl.window_tokens(&spec).len(), WINDOW_FRAMES);
}

#[test]
fn timeline_fork_preserves_tokens_with_new_seed() {
    let mut tl = MusicTimeline::new(0, 11);
    tl.push_tokens(&[1, 2, 3, 4, 5]);
    let forked = tl.fork(0, 22);
    assert_eq!(forked.total_tokens(), 5);
    assert_ne!(forked.window_seed(), tl.window_seed());
}

#[test]
fn timeline_accept_advances_emitted_frames_and_samples() {
    let mut tl = MusicTimeline::new(0, 42);
    tl.push_tokens(&[0; 20]);
    tl.finish();
    let spec = tl.next_window().expect("window");
    let latent = Array::from_f32_slice(&vec![0.0f32; 20 * 128], &[20, 128]);
    let _audio = tl
        .accept(&spec, &latent, &|lat, _start| {
            let frames = lat.dim(0);
            Ok(Array::from_f32_slice(
                &vec![0.0f32; (frames as usize) * SAMPLES_PER_FRAME * 2],
                &[frames * SAMPLES_PER_FRAME as i32, 2],
            ))
        })
        .expect("accept");
    assert!(tl.take_latent().is_some());
}

// --- Sampling primitives ---

#[test]
fn music_rng_is_deterministic_and_in_unit_interval() {
    let mut a = MusicRng::new(12345);
    let mut b = MusicRng::new(12345);
    for _ in 0..32 {
        let va = a.next_f32();
        let vb = b.next_f32();
        assert_eq!(va.to_bits(), vb.to_bits());
        assert!((0.0..1.0).contains(&va));
    }
}

#[test]
fn music_rng_different_seeds_diverge() {
    let mut a = MusicRng::new(1);
    let mut b = MusicRng::new(2);
    assert_ne!(a.next_f32(), b.next_f32());
}

#[test]
fn logits_to_probs_sums_to_one_and_is_finite() {
    let logits = Array::from_f32_slice(&[1.0, 2.0, 3.0, 0.5], &[1, 4]);
    let sampling = StageSampling {
        temperature: 1.0,
        top_k: 4,
        top_p: 1.0,
        penalty: 1.0,
        window: 0,
    };
    let mut probs = logits_to_probs(&logits, &[], None, &sampling, 0).expect("logits_to_probs");
    let vals = probs.to_f32_vec(4).expect("eval");
    let sum: f32 = vals.iter().sum();
    assert!((sum - 1.0).abs() < 1e-4, "sum={sum}");
    assert!(vals.iter().all(|v| v.is_finite() && *v >= 0.0));
}

#[test]
fn truncate_probs_top_k_one_concentrates_mass_on_argmax() {
    let probs = Array::from_f32_slice(&[0.1, 0.6, 0.2, 0.1], &[1, 4]);
    let mut out = truncate_probs(&probs, 1.0, 1);
    let vals = out.to_f32_vec(4).expect("eval");
    assert!((vals[1] - 1.0).abs() < 1e-4, "{vals:?}");
    assert!(vals[0].abs() < 1e-5 && vals[2].abs() < 1e-5 && vals[3].abs() < 1e-5);
}

#[test]
fn penalize_rows_suppresses_repeated_token_logits() {
    let logits = Array::from_f32_slice(&[2.0, 2.0, 2.0, 2.0], &[1, 4]);
    let history = [1i32];
    let mut penalized = penalize_rows(&logits, &history, None, 2.0, 8, 0).expect("penalize_rows");
    let vals = penalized.to_f32_vec(4).expect("eval");
    assert!(vals[1] < vals[0], "penalized token should drop: {vals:?}");
}

#[test]
fn sample_1d_respects_one_hot_distribution() {
    let probs = Array::from_f32_slice(&[0.0, 0.0, 1.0, 0.0], &[4]);
    let mut rng = MusicRng::new(7);
    assert_eq!(rng.sample_1d(&probs).expect("sample"), 2);
}

#[test]
fn cot_metadata_missing_fields_stay_none() {
    let meta = parse_cot_metadata("bpm: 100\n").expect("parse");
    assert_eq!(meta.bpm, Some(100.0));
    assert!(meta.keyscale.is_none());
    assert!(meta.duration.is_none());
}

#[test]
fn dit_language_falls_back_to_en_for_other_non_cjk_cyrillic_scripts() {
    assert_eq!(dit_language(None, "Γεια σου"), "en");
    assert_eq!(dit_language(None, "مرحبا"), "en");
    assert_eq!(dit_language(None, "שלום"), "en");
    assert_eq!(dit_language(None, "नमस्ते"), "en");
}

#[test]
fn music_sampling_config_serde_round_trip() {
    let cfg = MusicSamplingConfig::default();
    let json = serde_json::to_string(&cfg).expect("ser");
    let back: MusicSamplingConfig = serde_json::from_str(&json).expect("de");
    assert_eq!(back, cfg);
}

#[test]
fn music_report_to_wav_bytes_round_trips_stereo_via_vocoder() {
    let report = pmetal_music::MusicReport {
        plan_text: "bpm: 120\n".to_string(),
        metadata: pmetal_music::PlanMetadata {
            bpm: Some(120.0),
            ..Default::default()
        },
        condition: DitCondition {
            caption: "synthwave".to_string(),
            lyrics: "[Instrumental]".to_string(),
            duration_seconds: 1.0,
            bpm: Some(120.0),
            timesignature: Some("4".to_string()),
            keyscale: Some("A minor".to_string()),
            vocal_language: Some("zxx".to_string()),
        },
        abc_score: None,
        music_tokens: vec![1, 2, 3],
        sample_rate: SAMPLE_RATE,
        channels: CHANNELS,
        pcm_i16: vec![1000, -1000, 4000, -4000, 0, 1234],
        seconds_elapsed: 0.1,
    };
    let wav_bytes = report.to_wav_bytes().expect("stereo wav bytes");
    let decoded = pmetal_vocoder::audio::read_wav(&wav_bytes).expect("read back wav");
    assert_eq!((decoded.sample_rate, decoded.channels), (SAMPLE_RATE, 2));
    assert_eq!(decoded.frames(), 3);
    for (got, want) in decoded.samples.iter().zip(report.pcm_i16) {
        assert!((got - f32::from(want) / 32768.0).abs() < 1e-7);
    }
}

#[test]
fn timeline_accept_latent_skips_decode_for_staged_pipeline() {
    let mut tl = MusicTimeline::new(16, 42);
    tl.push_tokens(&vec![5; 900]);
    tl.finish();
    let mut windows = 0usize;
    while let Some(spec) = tl.next_window() {
        windows += 1;
        let lat = Array::zeros_f32(&[(spec.end - spec.start) as i32, 128]);
        tl.accept_latent(&spec, &lat).expect("accept_latent");
    }
    assert_eq!(windows, 2);
    assert_eq!(tl.emitted_frames(), 900);
    assert_eq!(tl.emitted_samples(), 0);
    let full = tl.take_latent().expect("full latent");
    assert_eq!(full.shape(), &[900, 128]);
}
