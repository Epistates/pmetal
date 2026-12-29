# pmetal-speech

Speech for [PMetal](https://github.com/epistates/pmetal) on Apple Silicon.

- **Text to speech** with Qwen3-TTS: a CustomVoice model's named speakers,
  directed in plain words ("quietly, almost a whisper"); a VoiceDesign
  model's voice described in plain words; or a Base model's voice cloned from
  a few seconds of a recording. Reproducible by seed, its audio streamed as
  it is generated through the 12 Hz codec decoder of `pmetal-vocoder`.
- **Speech to text** with Qwen3-ASR, steered toward the names a clip is likely
  to hold ("TurboClipboard mcpotion pmetal"), streaming transcription
  (`Qwen3Asr::stream`), batched transcription (`transcribe_batch`), and word
  timings by Qwen3-ForcedAligner. The official releases load, and so do MLX
  conversions, whose quantized weights stay packed.
- **Speech fine-tuning**: `Qwen3Tts::finetune_speaker` adapts a Qwen3-TTS Base
  model on a single speaker's recordings into a CustomVoice model;
  `Qwen3Asr::finetune` adapts Qwen3-ASR with optional LoRA, replay anti-forgetting,
  and held-out early stopping.

## Installation

```toml
[dependencies]
pmetal-speech = "0.11"

# Optional word-timing dictionaries for Japanese (~190 MB) and Korean (~80 MB):
# pmetal-speech = { version = "0.11", features = ["japanese-word-timings", "korean-word-timings"] }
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
        text: "Hello from PMetal.",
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
| `tts` | `Qwen3Tts`, `SpeechRequest`, `Voice` (`Speaker`, `Designed`, `Cloned`), `SynthesisOptions`, `ClonedVoice` |
| `stt` | `Qwen3Asr`, `Qwen3ForcedAligner`, `TranscribeOptions`, `TranscriptStream`, `WordTiming` |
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

Licensed under MIT or Apache-2.0, at your option. The Qwen3-TTS, Qwen3-ASR
and Qwen3-ForcedAligner weights are Apache-2.0 (Alibaba Cloud); see
THIRD_PARTY_NOTICES in the repository.
