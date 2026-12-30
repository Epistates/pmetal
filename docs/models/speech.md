# Speech Models

PMetal runs **Qwen3-TTS**, **Kokoro-82M**, **Qwen3-ASR** (with **Qwen3-ForcedAligner**), **OpenAI Whisper**, **Cohere Transcribe 2.0**, **Fish Audio Realtime1-Mini-Thinker**, **Qwen3-Omni**, and **MiniCPM-o 5.5** natively on Apple Silicon via [`pmetal speak`](/cli/speak/), [`pmetal transcribe`](/cli/transcribe/), [`pmetal serve`](/cli/serve/#text-to-speech) (`/v1/audio/speech`, `/v1/audio/transcriptions`), the TUI, desktop app, MCP server, Python, and `pmetal-speech`.

| Model | Releases | What it does |
|-------|----------|--------------|
| Qwen3-TTS CustomVoice | `Qwen3-TTS-12Hz-1.7B-CustomVoice`, `-0.6B-CustomVoice` | speaks in its named speakers; the 1.7B model also takes a delivery instruction |
| Qwen3-TTS VoiceDesign | `Qwen3-TTS-12Hz-1.7B-VoiceDesign` | speaks in a voice described in plain words |
| Qwen3-TTS Base | `Qwen3-TTS-12Hz-1.7B-Base`, `-0.6B-Base` | clones a voice from a few seconds of a recording |
| Kokoro-82M | `hexgrad/Kokoro-82M` (`KokoroTts`) | native StyleTTS2 + iSTFTNet TTS with named voice packs (also available via `--epichord`) |
| Qwen3-ASR | `Qwen3-ASR-1.7B`, `Qwen3-ASR-0.6B` | transcribes 30 languages and tells which is spoken |
| Qwen3-ForcedAligner | `Qwen3-ForcedAligner-0.6B` | times each word of a transcript |
| OpenAI Whisper | `WhisperAsr` | native safetensors + `tokenizer.json` (`tokenizers 1.0`), 30 s windowing, DTW word timestamps |
| Cohere Transcribe 2.0 | `CohereLabs/cohere-transcribe-2.0`, `cohere-transcribe-2.0-nano` (`cohere_asr_v2`) | FastConformer + Transformer decoder; 14 languages, verbatim/clean mode, built-in alignment heads |
| Fish Audio Realtime1-Mini-Thinker | `fish_omni`, `fish_qwen3_omni` (`FishOmniThinker`) | causal audio encoder + Qwen3.5 hybrid GDN/MoE thinker + tool calls |
| Qwen3-Omni / Qwen2.5-Omni | `qwen3_omni_moe`, `qwen2_5_omni`, `qwen2_audio` (`Qwen3OmniPipeline`) | `LogMel` + `AudioEncoder` + `Qwen3_5VisionModel` DeepStack + 3D audio M-RoPE Thinker + dense/MoE `OmniTalker` + `Code2WavBackend` *(synthetic-fixture aligned pending local weights)* |
| MiniCPM-o 5.5 | `openbmb/MiniCPM-o-5_5` (`minicpmo`, `MiniCpmOPipeline`) | Whisper-medium causal audio encoder + Qwen3.5 MoE backbone + 25 Hz S3 discrete speech token decoder (`MiniCpmOTtsDecoder`) |

The releases load from the Hub or a local directory, in their own precision or as MLX-quantized checkpoints, which run packed (`mlx-community/Qwen3-ASR-1.7B-8bit`).

## Epichord local inference

In **Run → Speak** or **Run → Transcribe**, enable **Use Epichord** in the Model group.
Select an installed model folder or enter its cached Hugging Face ID. The desktop
bundle includes [Epichord 0.2.0](https://crates.io/crates/epichord-cli) with MLX 0.33.0.
Weights are separate. The speech worker reads local snapshots and does not download missing files.

For the standalone CLI, run the following from a PMetal checkout on Apple silicon.
The staging script builds the published worker and its matching Metal library together.

```sh
scripts/epichord/stage.sh
export PMETAL_EPICHORD_BIN="$PWD/crates/pmetal-gui/src-tauri/binaries/epichord/epichord"

pmetal speak --epichord --model hexgrad/Kokoro-82M --voice af_heart \
  --speed 1.0 --text "Please open my notes." --output notes.wav
pmetal transcribe --epichord --model CohereLabs/cohere-transcribe-2.0-nano \
  --language en --input notes.wav --format json
```

An existing `epichord` on PATH also works. Use `epichord models` and
`epichord voices` to inspect a local installation. The MLX community Kokoro BF16
and Cohere Nano 8-bit snapshots are supported too.

Kokoro accepts voice and speed from 0.5 to 2.0. Cohere accepts ISO language codes and
`--mode clean` for dictation. JSON requires the alignment tokenizer for word times.
The language field is null when no language code was supplied. PMetal decodes
the input recording before handing a temporary 16 kHz WAV to Epichord.
The switch applies to individual speech jobs. The HTTP server keeps its native models.

## Parity with the reference

The reference is Qwen's own `qwen-tts` and `qwen-asr` packages. On real weights in float32, PMetal draws the same speech codes frame for frame for every kind of voice (named speaker, designed voice, cloned voice with and without its transcript), encodes a recording into the same codec codes, gives the same speaker vector to within 1.1e-5, and gives the same transcript and the same word timings.

Each feature of the reference below is marked **Matched**, **Missing** (not yet in PMetal) or **Different**: PMetal does it otherwise on purpose, for the reason given.

### Text to speech

| Feature | Status | Notes |
|---------|--------|-------|
| The five releases above, and the 12 Hz speech tokenizer | Matched | |
| Named speakers, and the dialect a speaker speaks | Matched | |
| A delivery instruction on the 1.7B CustomVoice model | Matched | |
| A delivery instruction on the 0.6B and Base models | Different | The reference drops it without a word; PMetal refuses it by name, since those models were not trained to follow one |
| A voice described in plain words (VoiceDesign) | Matched | |
| A voice cloned from a recording alone | Matched | The recording's speaker vector stands in for a named speaker |
| A voice cloned from a recording and its transcript | Matched | The model reads the recording's codes too, and continues the voice more closely |
| A cloned voice kept and reused across requests | Matched | `Qwen3Tts::clone_voice` returns it; `pmetal serve --tts-voice` clones at load |
| The text read whole or one token per frame, with each model kind's default | Matched | `SynthesisOptions::text_input` |
| Languages, or `auto`; an unknown language refused | Matched | |
| Sampling: the talker's temperature, top-k, top-p and repetition penalty, the code predictor's own, defaults from `generation_config.json` | Matched | |
| At most 8192 frames, at least 2 | Matched | |
| The speech tokenizer on its own: audio to codes and back | Matched | `pmetal_vocoder::codec` |
| Many texts in one batch | Matched | `Qwen3Tts::synthesize_batch`, each line streamed as it is synthesized and drawn from its own seed. In float32 each line's codes are exactly its codes alone (checked on the released 1.7B model, lines of different lengths); in bfloat16 a matrix product over several rows sums in a different order from one over a single row, so a reading can come out as a different, equally valid take, while a batch of one is exactly alone |
| Audio returned when the whole clip is done | Different | PMetal streams the audio as it is synthesized; the first piece comes after two 80 ms frames |
| Randomness from the process's global generator | Different | Each request carries its own seed: the same seed reads the line the same way, whatever ran before |
| A reference recording as samples or a WAV file | Matched | |
| A reference recording in a compressed format (FLAC, MP3, M4A, Opus in Ogg, AIFF, CAF) | Matched | Decoded by macOS; WebM and Vorbis, which it does not decode, are refused |
| A reference recording fetched from a URL, or sent as base64 | Different | The caller fetches it; a server that fetched URLs it was handed could be pointed at the network behind it |
| Memory held between requests | Different | The GPU buffers freed by one line and kept for the next are bounded: `pmetal serve` keeps 256 MB, everything else a tenth of the device's recommended working set. Unbounded, MLX's cache keeps what lines of every length free; under the limit, seven lines of different lengths left 256 MB |
| Fine-tuning a Base model on one speaker | Different | `Qwen3Tts::finetune_speaker`, saved as a CustomVoice model whose speaker is called by name, as the reference saves it. The reference's script trains an objective its own inference does not run: it leaves out the text projection, so the 0.6B models fail ([#39](https://github.com/QwenLM/Qwen3-TTS/issues/39)); it shifts the talker's labels twice, so each frame learns the code after next and speech speeds up with each epoch ([#179](https://github.com/QwenLM/Qwen3-TTS/issues/179), [#178](https://github.com/QwenLM/Qwen3-TTS/pull/178)); it gives the code predictor the state of the frame itself, which has already read the frame's codes, rather than the state before it; and it shifts the code predictor's labels twice too ([#278](https://github.com/QwenLM/Qwen3-TTS/pull/278)). PMetal trains what inference runs: the loss on a recording is the negative log-likelihood generation gives it. Full fine-tuning (`lora_rank == 0`, the default for `FinetuneOptions::speaker()`) trains in float32 and refuses a bfloat16 model since at these learning rates most steps would round away; setting `lora_rank > 0` allows f32 LoRA adapters over a bfloat16 base. On the 0.6B model and 10 minutes of a speaker, the fine-tuned model reads at close to the speaker's pace, where a clone of them reads a fifth faster ([`pmetal train-tts`](/cli/train-tts/#what-to-expect)) |

### Speech to text

| Feature | Status | Notes |
|---------|--------|-------|
| Qwen3-ASR 1.7B and 0.6B | Matched | |
| The language detected, or forced | Matched | |
| A context of likely words (product names, people, jargon) | Matched | `prompt` on the server |
| Silence transcribed as empty text | Matched | |
| A transcript that falls into a loop has the loop collapsed | Matched | |
| Channels averaged, a peak above full scale scaled down | Matched | |
| Resampling to 16 kHz | Different | Band-limited windowed-sinc interpolation, as `torchaudio` resamples, where the reference uses `soxr`, which is LGPL; a 16 kHz recording reads the same |
| A long recording cut at its quietest moment near every 20 minutes (3 with word timings) | Matched | |
| The chunks' transcripts joined | Different | With a space, except between Chinese or Japanese text; the reference joins with nothing, which runs English sentences together |
| The transcript's length capped | Different | At 20 tokens for each second of audio, so a loop ends early; the reference caps every recording at 512 tokens (4096 with vLLM), which cuts a long chunk short |
| Word timings (ForcedAligner) for languages written with spaces, and Chinese | Matched | |
| Two words joined by an en or em dash | Different | Timed as two words; the reference times `right—quite` as one, `rightquite` |
| Word timings for Japanese | Matched | With the `japanese-word-timings` feature, words split by the UniDic dictionary where the reference uses `nagisa`; on 20 FLEURS recordings 99% of the reference's word edges fall in the same places and 99% of those are timed identically. A number is one word, where the reference times each digit |
| Word timings for Korean | Different | With the `korean-word-timings` feature, the words are Korean's spaced words (`졸업했다`), each timed by its morphemes (mecab-ko-dic); the reference returns a word's stem and ending apart (`졸업` `했다`), split by `soynlp`, which is GPL-3.0. On 20 FLEURS recordings 98% of the edges both give are within 80 ms |
| A given transcript aligned on its own | Matched | `Qwen3ForcedAligner::align` |
| The encoder attending within 8 s windows | Different | As the reference's vLLM backend does; its transformers encoder builds that window but never applies it |
| The tokenizer's word splitting | Different | The release's own; the reference passes `fix_mistral_regex=True`, which with recent `transformers` swaps in a pattern that splits CamelCase words such as product names |
| Many recordings in one batch | Matched | `Qwen3Asr::transcribe_batch`, up to 32 chunks at once as the reference batches them; on eight LibriSpeech clips each transcript was the one it gets alone |
| Streaming transcription (vLLM backend) | Matched | `Qwen3Asr::stream`, as the reference streams: every 2 s of new audio, everything heard so far is transcribed again, continuing from the last transcript minus its last 5 tokens (from scratch for the first two). The last transcript's tokens are kept as the model drew them, where the reference decodes them to text and tokenizes that again |
| Streaming's cost | Different | The reference encodes and reads everything heard again at each update, so an update grows with the stream (1.7 s three and a half minutes in). pmetal keeps the encoder windows heard in full and the decoder's cache through them, and closes a segment at a pause after a minute, so an update stays near 0.2 s however long the stream runs |
| Audio as samples or a WAV file | Matched | |
| Audio in a compressed format (FLAC, MP3, M4A, Opus in Ogg, AIFF, CAF) | Matched | Decoded by macOS; WebM and Vorbis, which it does not decode, are refused |
| Audio fetched from a URL, or sent as base64 | Different | The caller fetches it; a server that fetched URLs it was handed could be pointed at the network behind it |
| Memory held between requests | Different | The GPU buffers freed by one recording and kept for the next are bounded, as for speech: 256 MB in `pmetal serve`; twenty recordings of different lengths left 197 MB |
| Fine-tuning | Different | `Qwen3Asr::finetune`, [`pmetal train-asr`](/cli/train-asr/): the reference script's data format and objective (the transcript's tokens after the prompt). Different on purpose: the defaults resist forgetting. At the reference's settings (every weight at 2e-5), a model taught a few hundred sentences of new names tripled its word error rate on general speech; `train-asr` trains low-rank adapters at 1e-4 by default, draws half of each batch from general recordings given `--replay-dataset`, and can stop on a held-out set (`--eval-dataset`, `--patience`), which the reference's `eval_file` only reports. With replay the word error rate stayed at the release's, the new names learned as well. The weights train in float32 |

### Cohere Transcribe 2.0 (`cohere_asr_v2`)

PMetal runs `CohereLabs/cohere-transcribe-2.0` and `CohereLabs/cohere-transcribe-2.0-nano` natively via `pmetal-speech::stt::cohere_asr::CohereAsr`, the CLI (`pmetal transcribe`), and `pmetal serve --stt-model`:

- **Architecture**: FastConformer acoustic encoder (8x Conv2d subsampling, RoPE + QK RMSNorm, Macaron SwiGLU FFNs, depthwise Conv1d + BatchNorm1d), Transformer decoder (GQA self-attention with RoPE + QK RMSNorm, MHA cross-attention with QK RMSNorm, tied output projection), and built-in Float32 dual alignment heads (80 ms CTC word-timestamp head and 10 ms dilated-Conv1d word-boundary head).
- **Languages (14)**: Arabic (`ar`), German (`de`), Greek (`el`), English (`en`), Spanish (`es`), French (`fr`), Italian (`it`), Japanese (`ja`), Korean (`ko`), Dutch (`nl`), Polish (`pl`), Portuguese (`pt`), Vietnamese (`vi`), and Chinese (`zh`), plus automatic language detection (`language = None`).
- **Modes**: `TranscriptMode::Verbatim` (keeps fillers/repetitions; `<|verbatim|>`, default) and `TranscriptMode::Clean` (dictation mode; `<|clean|>`), with punctuation/capitalization control (`<|pnc|>` / `<|nopnc|>`).
- **CLI & server**: auto-detected from `model_type = "cohere_asr_v2"` in `pmetal transcribe -m CohereLabs/cohere-transcribe-2.0 -i audio.wav` and `pmetal serve --stt-model CohereLabs/cohere-transcribe-2.0`.

## See Also

- [`pmetal serve`](/cli/serve/): the speech routes and their fields
- [Supported Models](/models/supported/): the language models
