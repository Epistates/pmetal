use super::*;

#[test]
fn mel_spectrogram_24k_shape_and_finiteness() {
    // 1 s of 24 kHz sine wave -> 50 mel frames (24000 / 480).
    let wav: Vec<f32> = (0..24_000)
        .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 24_000.0).sin() * 0.3)
        .collect();
    let arr = Array::from_f32_slice(&wav, &[24_000]);
    let mel = mel_spectrogram_24k(&arr).expect("mel 24k");
    mel.eval();
    assert_eq!(mel.shape(), &[1, 50, 80]);
    assert!(mel.as_slice::<f32>().iter().all(|v| v.is_finite()));
}

#[test]
#[ignore = "requires PMETAL_MINICPMO_DIR pointing to a local MiniCPM-o 5.5 snapshot"]
fn real_minicpmo_token2wav_synthesis() {
    let dir = std::env::var("PMETAL_MINICPMO_DIR").expect("set PMETAL_MINICPMO_DIR");
    let root = Path::new(&dir);
    let vocoder_dir = root.join("assets/token2wav_causal_vocoder");
    let t2w = Token2Wav::load(&vocoder_dir).expect("load Token2Wav");
    let prompt = t2w
        .prepare_prompt_file(root.join("assets/ref_audio_en.wav"))
        .expect("prepare prompt");
    eprintln!(
        "Prompt prepared: tokens={:?} feat={:?} emb={:?}",
        prompt.prompt_token.shape(),
        prompt.prompt_feat.shape(),
        prompt.embedding.shape()
    );

    // Reuse 50 real S3 speech tokens from the reference prompt to guarantee valid acoustic tokens.
    prompt.prompt_token.eval();
    let p_toks: Vec<u32> = prompt
        .prompt_token
        .as_slice::<i32>()
        .iter()
        .take(50)
        .map(|&x| x as u32)
        .collect();
    assert!(!p_toks.is_empty());

    let wav_orig = t2w.synthesize(&p_toks, &prompt, 10).expect("synth orig");
    let rms_orig = (wav_orig.iter().map(|v| v * v).sum::<f32>() / wav_orig.len() as f32).sqrt();
    let peak_orig = wav_orig.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    eprintln!(
        "hift_original: len={} ({:.2}s) rms={rms_orig:.4} peak={peak_orig:.4}",
        wav_orig.len(),
        wav_orig.len() as f32 / 24_000.0
    );
    assert!(wav_orig.iter().all(|v| v.is_finite()));
    assert!(rms_orig > 1e-3, "hift_original output silent: {rms_orig}");
    assert!(peak_orig <= 1.0, "hift_original clipped: {peak_orig}");

    let wav_causal = t2w
        .synthesize_causal(&p_toks, &prompt, 10)
        .expect("synth causal");
    let rms_causal =
        (wav_causal.iter().map(|v| v * v).sum::<f32>() / wav_causal.len() as f32).sqrt();
    let peak_causal = wav_causal.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    eprintln!(
        "hift_causal: len={} ({:.2}s) rms={rms_causal:.4} peak={peak_causal:.4}",
        wav_causal.len(),
        wav_causal.len() as f32 / 24_000.0
    );
    assert!(wav_causal.iter().all(|v| v.is_finite()));
    assert!(rms_causal > 1e-3, "hift_causal output silent: {rms_causal}");
    assert!(peak_causal <= 1.0, "hift_causal clipped: {peak_causal}");
}

#[test]
#[ignore = "requires PMETAL_MINICPMO_DIR pointing to a local MiniCPM-o 5.5 snapshot"]
fn bench_minicpmo_token2wav_latency() {
    let dir = std::env::var("PMETAL_MINICPMO_DIR").expect("set PMETAL_MINICPMO_DIR");
    let root = Path::new(&dir);
    let vocoder_dir = root.join("assets/token2wav_causal_vocoder");
    let ref_wav = root.join("assets/ref_audio_en.wav");
    let cache_tmp = tempfile::tempdir().expect("temp cache dir");

    let t2w_bf16 = Token2Wav::load_with_precision(&vocoder_dir, Token2WavPrecision::BFloat16)
        .expect("load bf16 Token2Wav");
    let t_cold = std::time::Instant::now();
    let prompt = t2w_bf16
        .prepare_prompt_file_cached(&ref_wav, cache_tmp.path())
        .expect("cold prompt cache");
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
    let t_warm = std::time::Instant::now();
    let _prompt_hit = t2w_bf16
        .prepare_prompt_file_cached(&ref_wav, cache_tmp.path())
        .expect("warm prompt cache");
    let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;
    eprintln!("Prompt cache: cold={cold_ms:.1} ms, warm={warm_ms:.2} ms");

    prompt.prompt_token.eval();
    let p_toks: Vec<u32> = prompt
        .prompt_token
        .as_slice::<i32>()
        .iter()
        .take(50)
        .map(|&x| x as u32)
        .collect();

    // Warmup + time 5-step Causal DiT (BF16) + hift.pt
    let _ = t2w_bf16
        .synthesize_causal(&p_toks, &prompt, DEFAULT_CAUSAL_FLOW_STEPS)
        .expect("warmup causal bf16");
    let t_c = std::time::Instant::now();
    let wav_c = t2w_bf16
        .synthesize_causal(&p_toks, &prompt, DEFAULT_CAUSAL_FLOW_STEPS)
        .expect("bench causal bf16");
    let ms_c = t_c.elapsed().as_secs_f64() * 1000.0;
    let dur_c = wav_c.len() as f64 / 24_000.0;
    let rms_c = (wav_c.iter().map(|v| v * v).sum::<f32>() / wav_c.len() as f32).sqrt();
    let peak_c = wav_c.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    eprintln!(
        "5-step Causal BF16 + hift.pt: {ms_c:.1} ms for {dur_c:.2}s (RTF={:.3}, rms={rms_c:.4}, peak={peak_c:.4})",
        (ms_c / 1000.0) / dur_c
    );
    assert!(wav_c.iter().all(|v| v.is_finite()) && rms_c > 1e-2 && peak_c <= 1.0);

    // Warmup + time 10-step Simplex DiT (BF16) + hift_original.pt
    let _ = t2w_bf16
        .synthesize(&p_toks, &prompt, DEFAULT_SIMPLEX_FLOW_STEPS)
        .expect("warmup simplex bf16");
    let t_s16 = std::time::Instant::now();
    let wav_s16 = t2w_bf16
        .synthesize(&p_toks, &prompt, DEFAULT_SIMPLEX_FLOW_STEPS)
        .expect("bench simplex bf16");
    let ms_s16 = t_s16.elapsed().as_secs_f64() * 1000.0;
    let dur_s16 = wav_s16.len() as f64 / 24_000.0;
    let rms_s16 = (wav_s16.iter().map(|v| v * v).sum::<f32>() / wav_s16.len() as f32).sqrt();
    let peak_s16 = wav_s16.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    eprintln!(
        "10-step Simplex BF16 + hift_original.pt: {ms_s16:.1} ms for {dur_s16:.2}s (RTF={:.3}, rms={rms_s16:.4}, peak={peak_s16:.4})",
        (ms_s16 / 1000.0) / dur_s16
    );
    assert!(wav_s16.iter().all(|v| v.is_finite()) && rms_s16 > 1e-2 && peak_s16 <= 1.0);
    drop(t2w_bf16);

    // Warmup + time 10-step Simplex DiT (FP32) + hift_original.pt
    let t2w_fp32 = Token2Wav::load_with_precision(&vocoder_dir, Token2WavPrecision::Float32)
        .expect("load fp32 Token2Wav");
    let _ = t2w_fp32
        .synthesize(&p_toks, &prompt, DEFAULT_SIMPLEX_FLOW_STEPS)
        .expect("warmup simplex fp32");
    let t_s32 = std::time::Instant::now();
    let wav_s32 = t2w_fp32
        .synthesize(&p_toks, &prompt, DEFAULT_SIMPLEX_FLOW_STEPS)
        .expect("bench simplex fp32");
    let ms_s32 = t_s32.elapsed().as_secs_f64() * 1000.0;
    let dur_s32 = wav_s32.len() as f64 / 24_000.0;
    let rms_s32 = (wav_s32.iter().map(|v| v * v).sum::<f32>() / wav_s32.len() as f32).sqrt();
    let peak_s32 = wav_s32.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    eprintln!(
        "10-step Simplex FP32 + hift_original.pt: {ms_s32:.1} ms for {dur_s32:.2}s (RTF={:.3}, rms={rms_s32:.4}, peak={peak_s32:.4}, BF16 speedup={:.2}x)",
        (ms_s32 / 1000.0) / dur_s32,
        ms_s32 / ms_s16.max(1e-6)
    );
    assert!(wav_s32.iter().all(|v| v.is_finite()) && rms_s32 > 1e-2 && peak_s32 <= 1.0);
}

#[test]
fn t2w_flush_policy_validation_prefix_and_seam_notch() {
    let policy = T2wFlushPolicy::default();
    assert!(policy.validate(3).is_ok());
    assert_eq!(policy.floor_budget(), 2);

    let mut bad_notch = policy;
    bad_notch.seam_notch_half_ms = 121.0; // > 3 * 40 ms
    assert!(bad_notch.validate(3).is_err());

    let mut bad_min = policy;
    bad_min.first_flush_min = Some(3); // <= pre_lookahead
    assert!(bad_min.validate(3).is_err());

    let fc = T2wFlushPolicy::fc_duplex();
    assert_eq!(fc.first_flush_min, None);
    assert_eq!(fc.short_turn_pad_to, 0);
    assert!(!fc.left_pad_non_final_to_1s);
    assert!(fc.validate(3).is_ok());

    let session = Token2WavStreamSession::new(policy, 3).expect("stream session");
    assert_eq!(session.buffered_tokens(), &[4218, 4218, 4218]);
    assert_eq!(session.prefix_floor_left(), 2);
    assert!(!session.turn_flushed());

    // Center = 2 * 3 * 480 = 2880; half = 30 * 24 = 720 -> window (2160, 3600).
    let mut wav = vec![1.0f32; 4000];
    apply_seam_notch(&mut wav, 0, 3, 30.0);
    assert!(wav[2880].abs() < 1e-6, "center must be zeroed");
    assert!((wav[2160] - 1.0).abs() < 1e-6, "left edge must remain 1.0");
    assert!((wav[3600] - 1.0).abs() < 1e-6, "right edge must remain 1.0");
    assert!((wav[2520] - 0.5).abs() < 1e-5, "halfway must be 0.5");

    // Offset-aligned chunk produces the same notch gain.
    let mut chunk = vec![1.0f32; 200];
    apply_seam_notch(&mut chunk, 2780, 3, 30.0);
    assert!(chunk[100].abs() < 1e-6);
}
