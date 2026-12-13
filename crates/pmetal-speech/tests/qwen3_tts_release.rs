//! A released Qwen3-TTS model against the reference implementation.
//!
//! Skipped unless `QWEN3_TTS_DIR` names a release directory (config, weights,
//! tokenizer, `speech_tokenizer/`) and `QWEN3_TTS_TALKER_REF` the reference's
//! greedy codes for the prompts below (float32, eager attention). Run with
//! `--ignored`.

use pmetal_runtime::compat::{Array, Dtype};
use pmetal_speech::{
    AudioChunking, Qwen3Tts, SpeechRequest, SpeechSampling, SynthesisOptions, TextInput, Voice,
};
use pmetal_vocoder::codec::Qwen3TtsCodecEncoder;
use std::ops::ControlFlow;
use std::path::Path;

fn reference_codes(path: &Path, case: usize) -> (Vec<u32>, usize) {
    let bytes = std::fs::read(path).expect("reference");
    let st = safetensors::SafeTensors::deserialize(&bytes).expect("safetensors");
    let view = st.tensor(&format!("case{case}.codes")).expect("codes");
    let groups = view.shape()[1];
    let codes = view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b) as u32)
        .collect();
    (codes, groups)
}

#[test]
#[ignore = "needs a released model and the reference's codes"]
fn release_generates_the_reference_codes() {
    let dir = std::env::var_os("QWEN3_TTS_DIR")
        .expect("set QWEN3_TTS_DIR and QWEN3_TTS_TALKER_REF to run this #[ignore] test");
    let reference = std::env::var_os("QWEN3_TTS_TALKER_REF")
        .expect("set QWEN3_TTS_DIR and QWEN3_TTS_TALKER_REF to run this #[ignore] test");
    let mut tts = Qwen3Tts::from_dir_as(Path::new(&dir), Dtype::Float32).expect("load");
    let requests = [
        SpeechRequest {
            text: "Hello from pmetal, speaking natively on Apple silicon.",
            voice: Voice::Speaker("ryan"),
            language: "english",
            delivery: None,
        },
        SpeechRequest {
            text: "Quietly now.",
            voice: Voice::Speaker("aiden"),
            language: "auto",
            delivery: Some("quietly, almost a whisper"),
        },
    ];
    for (case, request) in requests.iter().enumerate() {
        let (expected, groups) = reference_codes(Path::new(&reference), case);
        let frames = expected.len() / groups;
        // The reference drew 60 talker tokens: up to 59 complete frames.
        let sampling = SpeechSampling {
            max_frames: 59,
            ..SpeechSampling::greedy()
        };
        let options = SynthesisOptions {
            sampling,
            seed: 0,
            ..SynthesisOptions::default()
        };
        let got = tts
            .generate_codes(request, &options, |_| ControlFlow::Continue(()))
            .expect("generate");
        let got: Vec<u32> = got.concat();
        let first_difference = got
            .chunks(groups)
            .zip(expected.chunks(groups))
            .position(|(a, b)| a != b);
        assert_eq!(
            first_difference, None,
            "case {case}: frames differ from frame {first_difference:?} of {frames}"
        );
        assert_eq!(got.len(), expected.len(), "case {case}: frame count");
        eprintln!("case {case}: {frames} frames identical to the reference");
    }
}

/// In float32, lines of different lengths batched give each line exactly
/// its codes alone. (In bfloat16 a matrix product over several rows rounds
/// differently from one over a single row, so a batch can differ.)
#[test]
#[ignore = "needs a released model"]
fn a_batch_in_float32_gives_each_line_its_codes_alone() {
    let dir =
        std::env::var_os("QWEN3_TTS_DIR").expect("set QWEN3_TTS_DIR to run this #[ignore] test");
    let mut tts = Qwen3Tts::from_dir_as(Path::new(&dir), Dtype::Float32).expect("load");
    let options = SynthesisOptions {
        sampling: SpeechSampling {
            max_frames: 60,
            ..SpeechSampling::greedy()
        },
        ..SynthesisOptions::default()
    };
    let requests: Vec<SpeechRequest<'_>> = [
        "Hello from PMetal.",
        "This sentence is long enough to measure how quickly speech starts on Apple silicon.",
        "Short one.",
    ]
    .iter()
    .map(|text| SpeechRequest {
        text,
        voice: Voice::Speaker("ryan"),
        language: "english",
        delivery: None,
    })
    .collect();
    let alone: Vec<_> = requests
        .iter()
        .map(|r| {
            tts.generate_codes(r, &options, |_| ControlFlow::Continue(()))
                .expect("alone")
        })
        .collect();
    let lines: Vec<_> = requests.iter().map(|r| (*r, &options)).collect();
    let together = tts
        .generate_codes_batch(&lines, |_, _| ControlFlow::Continue(()))
        .expect("batched");
    assert_eq!(together, alone);
}

#[test]
#[ignore = "needs a released model"]
fn streamed_audio_is_the_clip_decoded_whole_and_a_seed_repeats_it() {
    let dir =
        std::env::var_os("QWEN3_TTS_DIR").expect("set QWEN3_TTS_DIR to run this #[ignore] test");
    let mut tts = Qwen3Tts::from_dir(Path::new(&dir)).expect("load");
    let request = SpeechRequest {
        text: "Streaming should not change a single sample.",
        voice: Voice::Speaker("ryan"),
        language: "english",
        delivery: Some("bright and quick"),
    };
    let options = SynthesisOptions {
        seed: 42,
        chunking: AudioChunking { first: 1, rest: 3 },
        ..SynthesisOptions::default()
    };
    let mut pieces = Vec::new();
    let report = tts
        .synthesize(&request, &options, |piece| {
            pieces.push(piece.to_vec());
            ControlFlow::Continue(())
        })
        .expect("synthesize");
    assert!(pieces.len() > 2, "the clip came in {} pieces", pieces.len());
    assert_eq!(pieces[0].len(), 1920, "the first piece is one frame");
    let streamed: Vec<f32> = pieces.concat();
    assert_eq!(report.samples, streamed.len());

    // The same seed: the same codes, decoded whole, are the same audio.
    let codes = tts
        .generate_codes(&request, &options, |_| ControlFlow::Continue(()))
        .expect("codes");
    let (frames, groups) = (codes.len() as i32, codes[0].len() as i32);
    let flat: Vec<i32> = codes.concat().iter().map(|&c| c as i32).collect();
    let codes = Array::from_i32_slice(&flat)
        .reshape(&[frames, groups])
        .transpose_axes(&[1, 0])
        .reshape(&[1, groups, frames]);
    let whole = tts.codec().decode(&codes).expect("decode");
    let whole = whole.as_slice::<f32>();
    assert_eq!(whole.len(), streamed.len());
    let diff = whole
        .iter()
        .zip(&streamed)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        diff < 1e-3,
        "streamed audio differs from the whole decode by {diff}"
    );

    // Another seed is another take.
    let other = tts
        .speak(
            &request,
            &SynthesisOptions {
                seed: 43,
                ..options.clone()
            },
        )
        .expect("another take");
    assert_ne!(
        other, streamed,
        "seed 43 read the line exactly as seed 42 did"
    );
}

/// Skipped unless `QWEN3_TTS_BASE_DIR` names a Base release and
/// `QWEN3_TTS_SPEAKER_REF` the reference speaker encoder's embedding of a
/// 24 kHz clip (float32), the clip's samples beside it.
#[test]
#[ignore = "needs a released Base model and the reference's speaker vector"]
fn release_clones_the_reference_speaker_vector() {
    let dir = std::env::var_os("QWEN3_TTS_BASE_DIR")
        .expect("set QWEN3_TTS_BASE_DIR and QWEN3_TTS_SPEAKER_REF to run this #[ignore] test");
    let reference = std::env::var_os("QWEN3_TTS_SPEAKER_REF")
        .expect("set QWEN3_TTS_BASE_DIR and QWEN3_TTS_SPEAKER_REF to run this #[ignore] test");
    let bytes = std::fs::read(&reference).expect("reference");
    let st = safetensors::SafeTensors::deserialize(&bytes).expect("safetensors");
    let read = |key: &str| -> Vec<f32> {
        st.tensor(key)
            .expect(key)
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    };
    let tts = Qwen3Tts::from_dir_as(Path::new(&dir), Dtype::Float32).expect("load");
    let voice = tts.clone_voice(&read("audio"), 24_000).expect("clone");
    let got = voice.embedding().as_dtype(Dtype::Float32);
    let got = got.as_slice::<f32>();
    let expected = read("embedding");
    assert_eq!(got.len(), expected.len());
    let diff = got
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let scale = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    eprintln!("speaker vector: max difference {diff} against a largest value of {scale}");
    assert!(
        diff < 1e-3 * scale,
        "the speaker vector differs from the reference by {diff}"
    );
}

/// The other prompt layouts against the reference's greedy codes, on float32
/// weights: a CustomVoice model with the text a token a frame, a VoiceDesign
/// model's described voice, and a Base model's clone of the voice in
/// `QWEN3_TTS_SPEAKER_REF`. Skipped unless `QWEN3_TTS_DIR`,
/// `QWEN3_TTS_DESIGN_DIR`, `QWEN3_TTS_BASE_DIR`, `QWEN3_TTS_SPEAKER_REF` and
/// `QWEN3_TTS_VARIANTS_REF` are set.
#[test]
#[ignore = "needs three released models and the reference's codes"]
fn release_variants_generate_the_reference_codes() {
    let vars = [
        "QWEN3_TTS_DIR",
        "QWEN3_TTS_DESIGN_DIR",
        "QWEN3_TTS_BASE_DIR",
        "QWEN3_TTS_SPEAKER_REF",
        "QWEN3_TTS_VARIANTS_REF",
    ];
    let values = vars
        .iter()
        .map(std::env::var)
        .collect::<Result<Vec<_>, _>>()
        .unwrap_or_else(|e| {
            panic!(
                "set all of {} to run this #[ignore] test: {e}",
                vars.join(", ")
            )
        });
    let [custom, design, base, speaker_ref, variants_ref] = &values[..] else {
        unreachable!()
    };
    let read = |path: &str, key: &str| -> Vec<f32> {
        let bytes = std::fs::read(path).expect("reference");
        let st = safetensors::SafeTensors::deserialize(&bytes).expect("safetensors");
        st.tensor(key)
            .expect(key)
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    };
    let text = "Hello from pmetal, speaking natively on Apple silicon.";
    // The reference drew 60 talker tokens: up to 59 complete frames.
    let greedy = |text_input| SynthesisOptions {
        sampling: SpeechSampling {
            max_frames: 59,
            ..SpeechSampling::greedy()
        },
        seed: 0,
        text_input,
        ..SynthesisOptions::default()
    };
    let check = |name: &str, tts: &mut Qwen3Tts, request: SpeechRequest<'_>, options| {
        let expected: Vec<u32> = read(variants_ref, &format!("{name}.codes"))
            .iter()
            .map(|&c| c as u32)
            .collect();
        let got = tts
            .generate_codes(&request, &options, |_| ControlFlow::Continue(()))
            .expect("generate")
            .concat();
        let groups = 16;
        let first_difference = got
            .chunks(groups)
            .zip(expected.chunks(groups))
            .position(|(a, b)| a != b);
        assert_eq!(first_difference, None, "{name}: the first differing frame");
        assert_eq!(got.len(), expected.len(), "{name}: frames");
        eprintln!("{name}: {} frames, all the reference's", got.len() / groups);
    };

    let mut tts = Qwen3Tts::from_dir_as(Path::new(custom), Dtype::Float32).expect("load");
    let request = SpeechRequest {
        text,
        voice: Voice::Speaker("ryan"),
        language: "english",
        delivery: None,
    };
    check(
        "custom_interleaved",
        &mut tts,
        request,
        greedy(Some(TextInput::Interleaved)),
    );
    drop(tts);

    let mut tts = Qwen3Tts::from_dir_as(Path::new(design), Dtype::Float32).expect("load");
    let request = SpeechRequest {
        text,
        voice: Voice::Designed,
        language: "english",
        delivery: Some("A warm, low male voice, speaking slowly and calmly."),
    };
    check("design", &mut tts, request, greedy(None));
    drop(tts);

    let mut tts = Qwen3Tts::from_dir_as(Path::new(base), Dtype::Float32).expect("load");
    let audio = read(speaker_ref, "audio");
    let voice = tts.clone_voice(&audio, 24_000).expect("clone");
    let request = SpeechRequest {
        text,
        voice: Voice::Cloned(&voice),
        language: "english",
        delivery: None,
    };
    check("clone", &mut tts, request, greedy(None));

    // The codec encoder's codes of the recording are the reference's.
    let encoder = Qwen3TtsCodecEncoder::from_dir(&Path::new(base).join("speech_tokenizer"))
        .expect("load the encoder")
        .expect("a Base model ships an encoder");
    let codes = encoder.encode(&audio, 16).expect("encode").concat();
    let expected: Vec<u32> = read(variants_ref, "reference.codes")
        .iter()
        .map(|&c| c as u32)
        .collect();
    let first_difference = codes
        .chunks(16)
        .zip(expected.chunks(16))
        .position(|(a, b)| a != b);
    assert_eq!(
        first_difference, None,
        "the recording's codes: the first differing frame"
    );
    assert_eq!(codes.len(), expected.len(), "the recording's frames");

    // Cloned with the recording's transcript: the talker reads the recording.
    let voice = tts
        .clone_voice_with_transcript(
            &audio,
            24_000,
            "Open TurboClipboard and paste the last thing I copied.",
        )
        .expect("clone");
    let request = SpeechRequest {
        text,
        voice: Voice::Cloned(&voice),
        language: "english",
        delivery: None,
    };
    check("clone_icl", &mut tts, request, greedy(None));
}

/// A Base model fine-tuned on a speaker's lines becomes a CustomVoice model
/// that speaks as them by name. The lines are read by `QWEN3_TTS_DIR`'s
/// speaker `ryan`; `QWEN3_TTS_BASE_DIR` is fine-tuned on them, its loss
/// falling, then saved, loaded back as a CustomVoice model with one speaker,
/// and made to read a new line. Skipped unless both are set.
#[test]
#[ignore = "needs a released CustomVoice model and a Base model"]
fn a_base_model_fine_tuned_on_a_speaker_speaks_as_them_by_name() {
    use pmetal_speech::tts::{FinetuneOptions, SpeakerSample};
    let voice_dir = std::env::var_os("QWEN3_TTS_DIR")
        .expect("set QWEN3_TTS_DIR and QWEN3_TTS_BASE_DIR to run this #[ignore] test");
    let base_dir = std::env::var_os("QWEN3_TTS_BASE_DIR")
        .expect("set QWEN3_TTS_DIR and QWEN3_TTS_BASE_DIR to run this #[ignore] test");
    let lines = [
        "The library opens at nine on weekdays.",
        "Please leave your umbrella by the door.",
        "We will meet again after the long winter.",
        "A quiet street can still hold a lot of noise.",
    ];
    let samples: Vec<SpeakerSample> = {
        let mut speaker = Qwen3Tts::from_dir(Path::new(&voice_dir)).expect("load the speaker");
        lines
            .iter()
            .enumerate()
            .map(|(i, text)| {
                let request = SpeechRequest {
                    text,
                    voice: Voice::Speaker("ryan"),
                    language: "english",
                    delivery: None,
                };
                let options = SynthesisOptions {
                    seed: i as u64,
                    ..SynthesisOptions::default()
                };
                SpeakerSample {
                    audio: speaker.speak(&request, &options).expect("speak"),
                    sample_rate: 24_000,
                    text: (*text).to_owned(),
                    language: "english".into(),
                }
            })
            .collect()
    };

    let mut base = Qwen3Tts::from_dir_as(Path::new(&base_dir), Dtype::Float32).expect("load");
    let data = base
        .prepare_speaker(&samples, &samples[0].audio, 24_000)
        .expect("prepare");
    assert_eq!(data.len(), lines.len());
    struct Quiet;
    impl pmetal_core::TrainingCallback for Quiet {}
    // One batch of all four lines, five times: each step sees the same lines.
    let options = FinetuneOptions {
        epochs: 5,
        batch_size: lines.len(),
        learning_rate: 1e-5,
        ..FinetuneOptions::speaker()
    };
    let report = base
        .finetune_speaker(&data, &options, &mut Quiet)
        .expect("fine-tune");
    eprintln!("losses: {:?}", report.losses);
    assert_eq!(report.losses.len(), 5);
    assert!(
        report.losses[4] < report.losses[0],
        "the loss did not fall: {:?}",
        report.losses
    );

    let out = std::env::temp_dir().join(format!("pmetal-tts-finetune-{}", std::process::id()));
    base.save_custom_voice(Path::new(&base_dir), &out, "Trained", &data)
        .expect("save");
    drop(base);
    let mut tuned = Qwen3Tts::from_dir(&out).expect("load the fine-tuned model");
    assert_eq!(tuned.kind(), pmetal_speech::TtsModelKind::CustomVoice);
    assert_eq!(tuned.speakers(), ["trained"]);
    let audio = tuned
        .speak(
            &SpeechRequest {
                text: "This is a new line, in a voice learned from four.",
                voice: Voice::Speaker("trained"),
                language: "english",
                delivery: None,
            },
            &SynthesisOptions::default(),
        )
        .expect("speak as the trained speaker");
    let seconds = audio.len() as f32 / 24_000.0;
    eprintln!("the fine-tuned speaker read the line in {seconds:.2} s");
    assert!(
        (1.0..15.0).contains(&seconds),
        "a short line took {seconds} s"
    );
    std::fs::remove_dir_all(&out).expect("clean up");
}

/// Lines of every length, as a server speaks them all day, leave MLX's
/// buffer cache within `pmetal serve`'s default limit of 256 MB.
#[test]
#[ignore = "needs a released model"]
fn lines_of_every_length_leave_the_buffer_cache_bounded() {
    struct RestoreLimit(usize);
    impl Drop for RestoreLimit {
        fn drop(&mut self) {
            pmetal_runtime::memory::set_buffer_cache_limit(self.0);
        }
    }
    let dir =
        std::env::var_os("QWEN3_TTS_DIR").expect("set QWEN3_TTS_DIR to run this #[ignore] test");
    let limit = 256 << 20;
    let _restore = RestoreLimit(pmetal_runtime::memory::set_buffer_cache_limit(limit));
    let mut tts = Qwen3Tts::from_dir(Path::new(&dir)).expect("load");
    let words = "Every line here runs a little longer than the one before it, so the buffers each frees fit nothing that follows";
    let words: Vec<&str> = words.split(' ').collect();
    for n in (2..=words.len()).step_by(3) {
        let text = words[..n].join(" ");
        let request = SpeechRequest {
            text: &text,
            voice: Voice::Speaker("ryan"),
            language: "english",
            delivery: None,
        };
        tts.speak(&request, &SynthesisOptions::default())
            .expect("speak");
    }
    let held = pmetal_runtime::inline_array::get_cache_memory();
    eprintln!(
        "cache after {} lines: {} MB",
        words.len().div_ceil(3),
        held >> 20
    );
    assert!(
        held <= limit + (64 << 20),
        "the cache holds {} MB against a limit of 256 MB",
        held >> 20
    );
}
