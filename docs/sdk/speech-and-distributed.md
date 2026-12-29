# Speech, Distributed & Merging SDK

Programmatic text-to-speech, speech-to-text, forced alignment, speech fine-tuning, Thunderbolt 5 RDMA / cluster placement, disaggregated serving, and model merging.

## 1. Speech Synthesis, Transcription & Fine-Tuning (`pmetal-speech`)

`pmetal-speech` runs **Qwen3-TTS**, **Kokoro-82M** (`KokoroTts`), **Qwen3-ASR** (with **Qwen3-ForcedAligner**), **OpenAI Whisper** (`WhisperAsr`), **Cohere Transcribe 2.0** (`CohereAsr`), **Fish Audio Realtime1-Mini-Thinker** (`FishOmniThinker`), and **Qwen3-Omni** (`Qwen3OmniPipeline`: `OmniThinker`, `OmniTalker`, `Code2WavBackend`) natively on Apple Silicon, backed by `pmetal-vocoder`'s 12 Hz codec, fused Metal ISTFT, and AudioToolbox decoder.

### Streaming Text-to-Speech (CustomVoice, VoiceDesign, and Voice Cloning)

```rust,no_run
use std::ops::ControlFlow;
use std::path::Path;
use pmetal_speech::{AudioChunking, Qwen3Tts, SpeechRequest, SynthesisOptions, Voice};

fn speak_streaming(model_dir: &Path) -> pmetal_speech::Result<()> {
    let mut tts = Qwen3Tts::from_dir(model_dir)?;
    let request = SpeechRequest {
        text: "Build complete. All checks passed.",
        voice: Voice::Speaker("aiden"), // or Voice::Designed, or Voice::Cloned(&speaker_vec)
        language: "english",
        delivery: Some("warm and unhurried"),
    };
    let opts = SynthesisOptions {
        chunking: AudioChunking::default(),
        ..SynthesisOptions::default()
    };

    // Stream 24 kHz mono f32 PCM chunks as soon as frames are synthesized:
    tts.synthesize(&request, &opts, |pcm_chunk| {
        let _samples: &[f32] = pcm_chunk;
        ControlFlow::Continue(())
    })?;
    Ok(())
}
```

For Base models, clone a voice from any audio format macOS decodes (WAV, FLAC, MP3, M4A, Opus, AIFF, CAF) via `tts.clone_voice(&samples, sample_rate)` or `tts.clone_voice_with_transcript(...)`. Batch multiple lines concurrently with `tts.synthesize_batch(...)`.

### Speech-to-Text, Streaming ASR & Forced Word Alignment

```rust,no_run
use std::path::Path;
use pmetal_speech::{Qwen3Asr, Qwen3ForcedAligner, TranscribeOptions};

fn transcribe_and_align(
    asr_dir: &Path,
    aligner_dir: &Path,
    audio_16k_mono: &[f32],
) -> pmetal_speech::Result<()> {
    let mut asr = Qwen3Asr::from_dir(asr_dir)?;
    let mut aligner = Qwen3ForcedAligner::from_dir(aligner_dir)?;

    let opts = TranscribeOptions {
        language: Some("English".into()),
        context: Some("PMetal Apple Silicon Metal 4".into()),
    };
    let transcript = asr.transcribe(audio_16k_mono, &opts)?;
    let words = aligner.align(audio_16k_mono, &transcript.text, transcript.language.as_deref())?;
    for w in words {
        println!("[{:.2}s - {:.2}s] {}", w.start, w.end, w.word);
    }
    Ok(())
}
```

For real-time microphone/socket ingestion, use `asr.stream(StreamOptions::default())` (`TranscriptStream::push` + `finish`). For batch throughput, use `asr.transcribe_batch`.

### Fine-Tuning TTS Speakers & ASR Models

- **TTS speaker adaptation**: `Qwen3Tts::prepare_speaker` + `Qwen3Tts::finetune_speaker` + `save_custom_voice` turns a Base model + speaker recordings into a deployable CustomVoice checkpoint.
- **ASR adaptation with anti-forgetting**: `Qwen3Asr::prepare_transcripts` + `Qwen3Asr::finetune` supports `FinetuneOptions::transcription()` (LoRA rank-16, replay mixing via `replay_share`, held-out early stopping via `eval_every`/`patience`, and automatic adapter folding on save).

## 2. Multi-Mac Cluster, TB5 RDMA & Placement Planning (`pmetal-distributed`)

`pmetal-distributed` is pure Rust by default (no MLX dependency until you opt into `mlx-collectives`) and provides:

### Probing Local Thunderbolt 5 RDMA / JACCL Capabilities

```rust,no_run
use pmetal_distributed::LocalRdmaCapabilities;

fn inspect_rdma() {
    let caps = LocalRdmaCapabilities::probe();
    println!(
        "RDMA ready: {}, interfaces: {:?}, rdma_ctl: {:?}",
        caps.is_ready(),
        caps.rdma_interfaces,
        caps.rdma_ctl,
    );
}
```

### Ranked Placement Planning, Tensor Parallelism & Hybrid PP+TP

- **`pmetal_distributed::shard_plan`**: Plans memory- and bandwidth-weighted heterogeneous layer placements across mixed Apple Silicon Macs (`LocalMetal`, `MlxJacclRdma`, `HybridJacclPp`, `MlxRing`, `DisaggregatedPd`, and zero-copy `SsdStreamed`).
- **`pmetal_distributed::tensor_parallel::plan::build_plan` & `pmetal::distributed_stage`**: Generates shard plans (incl. DeepSeekV4, KimiLinear `plan_kda`, Mistral4) applied via `DynamicModel::apply_sharding_plan`, and executes real layer-sharded pipeline-parallel and hybrid JACCL-TP inference (`HybridJacclPpOrchestrator`, `DynamicModelStageExecutor`, `DtypeTag::Uint32`, backing `pmetal cluster infer`).
- **`pmetal_distributed::disaggregated`**: Streams KV-cache layer chunks and recurrent Mamba/GDN states over TCP between prefill and decode workers (`DisaggregatedPrefillServer`, `DisaggregatedDecodeClient`, `KvWireCodec::Raw` or `KvWireCodec::SymmetricInt8 { group_size }`).
- **`pmetal_distributed::election` & `namespace`**: Session-epoch leader election with macOS sleep/wake holdback, Noise/AEAD auth (`cluster keygen` / `init` / `join`), and wire-schema / ABI compatibility validation across cluster peers.

## 3. Programmatic Model Merging & LoRA Fusing (`pmetal-merge`)

`pmetal-merge` supports **19 merging strategies** (17 CLI/spec + library/YAML-only `Fisher` and `RegMean`, including `breadcrumbs_ties`) with tensor-by-tensor memory-mapped streaming and Hungarian MoE expert alignment (`pmetal_merge::moe_align::align_experts`):

```rust,no_run
use pmetal_merge::{MergeConfig, MergeMethodConfig, MergeParameters, ModelConfig, run_merge};

fn merge_models() -> pmetal_merge::Result<()> {
    let config = MergeConfig::builder()
        .merge_method(MergeMethodConfig::Slerp)
        .models(vec![
            ModelConfig {
                model: "./model-a".into(),
                parameters: MergeParameters::default(),
            },
            ModelConfig {
                model: "./model-b".into(),
                parameters: MergeParameters::default(),
            },
        ])
        .parameters(MergeParameters::builder().t(0.5.into()).build())
        .output_path("./merged")
        .build();
    let output_dir = run_merge(&config)?;
    println!("Merged model written to {}", output_dir.display());
    Ok(())
}
```

You can also load YAML merge recipes directly with `MergeConfig::from_yaml_file` (matching `pmetal merge --config recipe.yaml`).
