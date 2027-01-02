# pmetal-speech

Integrate speech recognition, word alignment, synthesis, and speech model fine-tuning into [PMetal](https://github.com/epistates/pmetal) workflows on Apple Silicon.

- **Text to speech**: **Qwen3-TTS** (CustomVoice, VoiceDesign, Base voice cloning via `clone_voice_with_transcript`, `synthesize_batch`, 12 Hz codec streaming) and **Kokoro-82M** (`KokoroTts`, StyleTTS2 + iSTFTNet with named voice packs).
- **Speech to text & alignment**: unified `SpeechRecognizer` / `detect_asr_kind` dispatcher across **Qwen3-ASR** (streaming, batched, Qwen3-ForcedAligner word timings), **Cohere Transcribe 2.0** (`CohereAsr`, 14 languages, verbatim/clean, 80 ms CTC / 10 ms boundary alignment heads, `tokenizers 1.0`), **OpenAI Whisper** (`WhisperAsr`, 30 s windowing, DTW word timestamps), and **Fish Audio Realtime1-Mini-Thinker** (`FishOmniThinker`, causal audio encoder + Qwen3.5 thinker + tool calls).
- **Multimodal Omni (`omni`)**: `Qwen3OmniPipeline` (`Qwen3OmniConfig`, `OmniThinker` for `qwen3_omni_moe`/`qwen2_5_omni`/`qwen2_audio`, dense/MoE `OmniTalker` + `CodePredictor`, `Qwen3_5VisionModel` DeepStack + 3D audio M-RoPE `rope_index_with_audio`, and `Code2WavBackend` with `Qwen3TtsCodec` + `BigVganMelFallback`), and `MiniCpmOPipeline` (`MiniCpmOAudioEncoder` Whisper-medium encoder + ReLU projector + `AvgPool1d(5, 5)`, `MiniCpmOTtsDecoder` emitting 25 Hz S3 speech tokens with `weight_norm` reconstruction; final waveform vocoding uses the checkpoint's external `assets/token2wav_causal_vocoder`).
- **Speech fine-tuning**: `Qwen3Tts::finetune_speaker` (Base -> CustomVoice) and `Qwen3Asr::finetune` (optional LoRA, replay anti-forgetting, early stopping).

| Kind | Model / API | Formats / Notes |
|------|-------------|-----------------|
| TTS | `Qwen3Tts`, `KokoroTts` | Official & packed MLX checkpoints; 24 kHz PCM |
| STT | `Qwen3Asr`, `CohereAsr`, `WhisperAsr`, `FishOmniThinker` | Auto-dispatched via `SpeechRecognizer` |
| Omni | `Qwen3OmniPipeline`, `MiniCpmOPipeline` | Audio + vision + text Thinker + Talker + Code2Wav; MiniCPM-o 5.5 audio encoder & 25 Hz S3 TTS decoder (external `token2wav_causal_vocoder`) |

## Installation

```toml
[dependencies]
pmetal-speech = "0.14"

# Optional word-timing dictionaries for Japanese (~190 MB) and Korean (~80 MB):
# pmetal-speech = { version = "0.14", features = ["japanese-word-timings", "korean-word-timings"] }
```

The decoders are pmetal's own Qwen3 layers, checked against the reference
implementations: the same prompt embeddings and logits, the same codes and
transcripts when decoding greedily, and the same word timings.

```rust,no_run
use pmetal_speech::{Qwen3Tts, SpeechRequest, SynthesisOptions, Voice};
use std::ops::ControlFlow;

fn main() -> pmetal_speech::Result<()> {
    let mut tts = Qwen3Tts::from_dir("Qwen3-TTS-12Hz-1.7B-CustomVoice".as_ref())?;
    let request = SpeechRequest {
        text: "The training checkpoint is ready for evaluation.",
        voice: Voice::Speaker("ryan"),
        language: "english",
        delivery: Some("warm and unhurried"),
    };
    // Stream 24 kHz PCM audio chunks as the codec decodes them:
    let mut pcm = Vec::new();
    let _report = tts.synthesize(&request, &SynthesisOptions::default(), |chunk| {
        pcm.extend_from_slice(chunk);
        ControlFlow::Continue(())
    })?;
    Ok(())
}
```

Voice cloning with a Base model (`Voice::Cloned`) and voice design (`Voice::Designed`):

```rust,no_run
use pmetal_speech::{Qwen3Tts, SpeechRequest, SynthesisOptions, Voice};

fn clone_and_speak(reference_pcm_24khz: &[f32]) -> pmetal_speech::Result<Vec<f32>> {
    let mut tts = Qwen3Tts::from_dir("Qwen3-TTS-12Hz-1.7B-Base".as_ref())?;
    let cloned = tts.clone_voice(reference_pcm_24khz, 24_000)?;
    let request = SpeechRequest {
        text: "Cloning a voice from a short reference clip.",
        voice: Voice::Cloned(&cloned),
        language: "english",
        delivery: None,
    };
    tts.speak(&request, &SynthesisOptions::default())
}
```

Speech-to-text, streaming ASR, and forced word alignment:

```rust,no_run
use pmetal_speech::{Qwen3Asr, Qwen3ForcedAligner, StreamOptions, TranscribeOptions};

fn main() -> pmetal_speech::Result<()> {
    let mut asr = Qwen3Asr::from_dir("Qwen3-ASR-1.7B".as_ref())?;
    let mut aligner = Qwen3ForcedAligner::from_dir("Qwen3-ForcedAligner-0.6B".as_ref())?;
    let audio = vec![0.0f32; 16_000]; // mono, 16 kHz
    let options = TranscribeOptions {
        language: Some("English".into()),
        context: Some("TurboClipboard mcpotion pmetal".into()),
        ..Default::default()
    };
    let transcript = asr.transcribe(&audio, &options)?;
    for word in aligner.align(&audio, &transcript.text, transcript.language.as_deref())? {
        println!("{:.2} {:.2} {}", word.start, word.end, word.word);
    }

    // Streaming ASR:
    let mut stream = asr.stream(StreamOptions::default())?;
    stream.push(&mut asr, &audio[..8_000])?;
    stream.push(&mut asr, &audio[8_000..])?;
    let final_transcript = stream.finish(&mut asr)?;
    println!("{}", final_transcript.text);
    Ok(())
}
```

## Modules

| Module | Description |
|--------|-------------|
| `tts` | `Qwen3Tts`, `KokoroTts`, `KokoroConfig`, `is_kokoro_dir`, `SpeechRequest`, `Voice`, `SynthesisOptions`, `ClonedVoice` |
| `stt` | `SpeechRecognizer`, `AsrModelKind`, `detect_asr_kind`, `Qwen3Asr`, `Qwen3ForcedAligner`, `CohereAsr`, `TranscriptMode`, `WhisperAsr`, `FishOmniThinker`, `FishOmniAudioSession`, `FishAudioEncoder`, `FishOmniResponse` |
| `omni` | `Qwen3OmniPipeline`, `Qwen3OmniConfig`, `OmniThinker`, `OmniTalker`, `CodePredictor`, `Code2WavBackend`, `BigVganMelFallback`, `MiniCpmOPipeline`, `MiniCpmOAudioEncoder`, `MiniCpmOTtsDecoder` |
| `finetune` | `FinetuneOptions` / `FinetuneReport`, `Qwen3Tts::finetune_speaker`, `Qwen3Asr::finetune` |
| `error` | `SpeechError` and `Result` |

## Feature flags

| Feature | Default | Description |
|---------|---------|-------------|
| `japanese-word-timings` | no | Embeds the UniDic dictionary (~190 MB) so `Qwen3ForcedAligner` can split Japanese words |
| `korean-word-timings` | no | Embeds the mecab-ko-dic dictionary (~80 MB) so `Qwen3ForcedAligner` can split Korean words |

Japanese and Korean word alignment fail with a clear feature error unless the matching flag is enabled.

## Examples

Runnable binaries in `crates/pmetal-speech/examples/`:

- `speak`: Synthesize speech with CustomVoice, VoiceDesign, or Base voice cloning
- `transcribe`: Transcribe audio with Qwen3-ASR (and streaming mode)
- `align`: Force-align transcripts to word timings with Qwen3-ForcedAligner
- `voice_similarity`: Compare speaker embeddings across cloned/synthesized clips

Licensed under MIT or Apache-2.0, at your option. Model weights (Qwen3-TTS/ASR/ForcedAligner/Omni,
Kokoro-82M, Whisper, Cohere Transcribe 2.0, Fish Audio) carry their respective upstream licenses;
see `THIRD_PARTY_NOTICES` in the repository.
