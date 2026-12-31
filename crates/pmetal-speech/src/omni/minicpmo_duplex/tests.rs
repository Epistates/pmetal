use super::*;

use pmetal_cache::kv_cache::KVCacheConfig;
use std::collections::VecDeque;

struct MockDuplexBackend {
    vocab: usize,
    hidden: usize,
    scripted: VecDeque<u32>,
    speak_id: u32,
    listen_id: u32,
    override_decision_prob: VecDeque<f32>,
}

impl DuplexLlmBackend for MockDuplexBackend {
    fn embed_tokens(&mut self, token_ids: &[u32]) -> Result<Array> {
        Ok(ops::zeros(
            &[1, token_ids.len() as i32, self.hidden as i32],
            Dtype::Float32,
        ))
    }

    fn forward_embeddings(
        &mut self,
        embeddings: &Array,
        _positions: &Array,
        kv_cache: &mut KVCache,
        _mamba_cache: &mut MambaCache,
    ) -> Result<(Array, Array)> {
        let l = embeddings.dim(1);
        let k = ops::zeros(&[1, 1, l, 4], Dtype::Float32);
        let v = ops::zeros(&[1, 1, l, 4], Dtype::Float32);
        let _ = kv_cache.update_and_fetch(0, &k, &v)?;
        let mut logits = vec![-5.0f32; self.vocab];
        if let Some(p_speak) = self.override_decision_prob.pop_front() {
            logits[self.listen_id as usize] = 0.0;
            let logit_diff = (p_speak / (1.0 - p_speak).max(1e-6)).ln();
            logits[self.speak_id as usize] = logit_diff;
        } else if let Some(tok) = self.scripted.pop_front() {
            logits[tok as usize] = 10.0;
        }
        let logits_arr = Array::from_f32_slice(&logits, &[1, 1, self.vocab as i32]);
        let h = ops::zeros(&[1, l, self.hidden as i32], Dtype::Float32);
        Ok((h, logits_arr))
    }

    fn create_caches(&self, max_seq_len: usize) -> (KVCache, MambaCache) {
        (
            KVCache::new(KVCacheConfig::new(1, max_seq_len, 1, 4).with_dtype(Dtype::Float32)),
            MambaCache::new(0),
        )
    }

    fn hidden_size(&self) -> usize {
        self.hidden
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn uses_mrope_canvas(&self) -> bool {
        true
    }
}

fn mock_tokens() -> DuplexTokenTable {
    DuplexTokenTable {
        unit_start: 10,
        unit_end: 11,
        image_start: 12,
        image_end: 13,
        slice_start: 14,
        slice_end: 15,
        newline: Some(16),
        listen: 17,
        speak: 18,
        tts_bos: 19,
        tts_eos: 20,
        tts_pad: Some(21),
        chunk_eos: 22,
        chunk_tts_eos: Some(23),
        turn_eos: 24,
        interrupt: Some(25),
        user_video_slot_start: Some(26),
        user_video_slot_end: Some(27),
        user_audio_slot_start: Some(28),
        user_audio_slot_end: Some(29),
        ai_spoken_slot_start: Some(30),
        ai_spoken_slot_end: Some(31),
        ai_non_spoken_slot_start: Some(32),
        ai_non_spoken_slot_end: Some(33),
    }
}

#[test]
fn duplex_tdm_listen_speak_barge_in_and_kv_surgery() {
    let tok =
        pmetal_data::tokenizer::testing::byte_level_bpe(&[], &["<|im_start|>", "<|im_end|>"], None);
    let tokens = mock_tokens();
    let mut llm = MockDuplexBackend {
        vocab: 64,
        hidden: 8,
        scripted: VecDeque::new(),
        speak_id: tokens.speak,
        listen_id: tokens.listen,
        override_decision_prob: VecDeque::new(),
    };
    let cfg = MiniCpmODuplexConfig {
        generate_audio: false,
        greedy: true,
        speak_threshold: 0.3,
        kv_window: Some(KvSlidingWindowConfig {
            max_tokens: 24,
            sink_tokens: None,
            keep_recent: 10,
        }),
        max_kv_capacity: 128,
        ..Default::default()
    };
    let mut session = MiniCpmODuplexSession::new(&llm, tokens.clone(), cfg, 0, None, None)
        .expect("create session");
    let sink = session
        .prepare(&mut llm, &tok, None, Some("Hi"), None)
        .expect("prepare");
    assert!(sink > 0);
    assert_eq!(session.system_sink_len(), sink);

    // Unit 0: p_speak=0.1 <= 0.3 -> Listening.
    llm.override_decision_prob = VecDeque::from([0.0, 0.0, 0.1]); // <unit>, text, <ai_spoken_slot>
    let out0 = session
        .step_unit(
            &mut llm,
            &tok,
            None,
            None,
            None,
            None,
            None,
            DuplexUnitInput {
                text: Some("a"),
                ..Default::default()
            },
        )
        .expect("unit 0");
    assert!(out0.is_listen);
    assert_eq!(out0.state, DuplexState::Listening);
    assert_eq!(out0.ls_decision, LsDecisionKind::BinaryListen);
    assert!(out0.p_speak.expect("p_speak") < 0.3);

    // Unit 1: p_speak=0.8 > 0.3 -> Speaking, emits chunk_eos so turn stays open.
    llm.scripted = VecDeque::from([1, 2, tokens.chunk_eos]);
    let mut probs = vec![0.0f32; 3];
    probs[2] = 0.8;
    llm.override_decision_prob = VecDeque::from(probs);
    let out1 = session
        .step_unit(
            &mut llm,
            &tok,
            None,
            None,
            None,
            None,
            None,
            DuplexUnitInput {
                text: Some("b"),
                ..Default::default()
            },
        )
        .expect("unit 1");
    assert!(!out1.is_listen);
    assert!(!out1.end_of_turn);
    assert_eq!(out1.state, DuplexState::Speaking);
    assert_eq!(out1.ls_decision, LsDecisionKind::BinarySpeak);
    assert_eq!(out1.token_ids, vec![1, 2]);

    // Unit 2: turn still open -> BinaryLockedSpeak even when p_speak=0.05!
    llm.scripted = VecDeque::from([3, tokens.chunk_eos]);
    llm.override_decision_prob = VecDeque::from([0.0, 0.0, 0.05]);
    let out2 = session
        .step_unit(
            &mut llm,
            &tok,
            None,
            None,
            None,
            None,
            None,
            DuplexUnitInput {
                text: Some("c"),
                ..Default::default()
            },
        )
        .expect("unit 2");
    assert_eq!(out2.ls_decision, LsDecisionKind::BinaryLockedSpeak);
    assert_eq!(out2.state, DuplexState::Speaking);

    // Unit 3: barge-in interrupts speaking turn, p_speak=0.05 -> back to Listening!
    llm.scripted = VecDeque::new();
    llm.override_decision_prob = VecDeque::from([0.0, 0.0, 0.05]);
    let out3 = session
        .step_unit(
            &mut llm,
            &tok,
            None,
            None,
            None,
            None,
            None,
            DuplexUnitInput {
                text: Some("d"),
                barge_in: true,
                ..Default::default()
            },
        )
        .expect("unit 3");
    assert!(out3.barge_in_triggered);
    assert!(out3.is_listen);
    assert_eq!(out3.state, DuplexState::Listening);
    assert_eq!(out3.ls_decision, LsDecisionKind::BinaryListen);
    assert!(out3.kv_evicted_tokens > 0 || session.maybe_trim_kv().expect("trim") > 0);
    assert!(session.kv_seq_len() >= sink);
}

#[test]
#[ignore = "requires PMETAL_MINICPMO_DIR pointing to a local MiniCPM-o 5.5 snapshot"]
fn real_minicpmo_duplex_components_smoke() {
    let dir_str = std::env::var("PMETAL_MINICPMO_DIR").expect("set PMETAL_MINICPMO_DIR");
    let dir = std::path::Path::new(&dir_str);
    let tokenizer = Tokenizer::from_model_dir(dir).expect("load tokenizer");
    let table = DuplexTokenTable::from_tokenizer(&tokenizer, true).expect("duplex tokens");
    assert_eq!(table.unit_start, 248_094);
    assert_eq!(table.listen, 248_102);
    assert_eq!(table.speak, 248_103);
    assert_eq!(table.ai_spoken_slot_start, Some(248_159));

    // Streaming audio encoder on 2x1s chunks of real user_audio.wav.
    let audio_enc = MiniCpmOAudioEncoder::load(dir).expect("load audio encoder");
    let wav_bytes = std::fs::read(dir.join("assets/user_audio.wav")).expect("read user_audio.wav");
    let wav = crate::stt::audio::clip_from_bytes(&wav_bytes, 10.0).expect("decode wav");
    let mut mel_proc =
        StreamingMelProcessor::new(80, 1000, Some(1035), 20, Some(30.0), 10.0).expect("mel proc");
    let mut audio_cache = MiniCpmOAudioStreamCache::new(audio_enc.config.encoder_layers);
    let mut c0 = vec![0.0f32; 16_560];
    let copy_n = wav.len().min(16_560);
    c0[16_560 - copy_n..].copy_from_slice(&wav[..copy_n]);
    let mel0 = mel_proc
        .process(&c0, false)
        .expect("mel0")
        .expect("chunk 0 mel");
    let emb0 = audio_enc
        .encode_mel_streaming(
            &mel0,
            &mut audio_cache,
            StreamingAudioEncodeOptions {
                use_extra_context: true,
                prefix_extra_frames: 0,
                suffix_extra_frames: 2,
                cnn_min_length: None,
            },
        )
        .expect("emb0");
    assert_eq!(emb0.dim(2), 2048);

    let c1_end = (copy_n + 16_000).min(wav.len());
    let mut c1 = wav[copy_n.min(wav.len())..c1_end].to_vec();
    c1.resize(16_000, 0.0);
    let mel1 = mel_proc
        .process(&c1, false)
        .expect("mel1")
        .expect("chunk 1 mel");
    let emb1 = audio_enc
        .encode_mel_streaming(
            &mel1,
            &mut audio_cache,
            StreamingAudioEncodeOptions {
                use_extra_context: true,
                prefix_extra_frames: 2,
                suffix_extra_frames: 2,
                cnn_min_length: None,
            },
        )
        .expect("emb1");
    assert_eq!(emb1.dim(2), 2048);
    drop(audio_enc);

    // Two-chunk streaming Token2Wav with 3x4218 silence prefix + 30 ms seam notch + reset_turn.
    let vocoder_dir = dir.join("assets/token2wav_causal_vocoder");
    let t2w = Token2Wav::load(&vocoder_dir).expect("load Token2Wav");
    let prompt = t2w
        .prepare_prompt_file(dir.join("assets/ref_audio_en.wav"))
        .expect("prepare prompt");
    prompt.prompt_token.eval();
    let real_toks: Vec<u32> = prompt
        .prompt_token
        .as_slice::<i32>()
        .iter()
        .take(50)
        .map(|&x| x as u32)
        .collect();
    let mut stream =
        Token2WavStreamSession::new(T2wFlushPolicy::default(), t2w.flow.pre_lookahead_len)
            .expect("stream session");
    assert_eq!(stream.buffered_tokens(), &[4218, 4218, 4218]);
    let half = real_toks.len() / 2;
    let wav_a = stream
        .push_tokens(&t2w, &prompt, &real_toks[..half], false, true)
        .expect("stream chunk a")
        .expect("non-empty chunk a");
    let wav_b = stream
        .push_tokens(&t2w, &prompt, &real_toks[half..], true, false)
        .expect("stream chunk b")
        .expect("non-empty chunk b");
    assert!(wav_a.iter().all(|v| v.is_finite()) && !wav_a.is_empty());
    assert!(wav_b.iter().all(|v| v.is_finite()) && !wav_b.is_empty());
    stream.reset_turn();
    assert_eq!(stream.buffered_tokens(), &[4218, 4218, 4218]);
    assert!(!stream.turn_flushed());
    eprintln!(
        "real_minicpmo_duplex_components_smoke PASSED: emb0={:?} emb1={:?} wav_a={} wav_b={}",
        emb0.shape(),
        emb1.shape(),
        wav_a.len(),
        wav_b.len()
    );
}
