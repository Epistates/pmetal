# pmetal speak

Speak a line with a Qwen3-TTS or Kokoro-82M model and write it as a WAV file. Add `--epichord` to run supported models through the local Epichord runtime.

The voice depends on the kind of model:

- **CustomVoice** (`Qwen3-TTS-12Hz-1.7B-CustomVoice`, `-0.6B-CustomVoice`): one of its named speakers, `--voice`.
- **VoiceDesign** (`Qwen3-TTS-12Hz-1.7B-VoiceDesign`): a voice described in plain words, `--instructions`.
- **Base** (`Qwen3-TTS-12Hz-1.7B-Base`, `-0.6B-Base`): a voice cloned from a few seconds of a recording, `--reference`. With what the recording says, `--reference-text`, the model reads the recording too and continues the voice more closely.

Models load from the Hub or a directory, with the same cache, token, mirror and offline settings as every other command (`HF_HOME`, `HF_TOKEN`, `HF_ENDPOINT`, `HF_HUB_OFFLINE`). To keep a model loaded between lines, run [`pmetal serve --tts-model`](/cli/serve/#text-to-speech) instead.

## Usage

```bash
pmetal speak --model <MODEL> --text <TEXT> --output <OUT.wav> \
  [--voice <SPEAKER>] [--instructions <TEXT>] \
  [--reference <RECORDING> [--reference-text <TEXT>]] \
  [--language <LANGUAGE>] [--seed <N>] \
  [--temperature <T>] [--top-k <K>] [--top-p <P>] [--repetition-penalty <R>] \
  [--max-frames <N>] [--text-input prompt|interleaved] [--speed <MULT>] [--epichord]
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `-m`, `--model` | required | A Qwen3-TTS model: a Hub id or a directory |
| `-t`, `--text` | required | The words to speak |
| `-o`, `--output` | required | The 16-bit mono WAV file to write, at 24 kHz |
| `--voice` | none | A CustomVoice model's speaker: `aiden`, `dylan`, `eric`, `ono_anna`, `ryan`, `serena`, `sohee`, `uncle_fu`, `vivian` (Aiden and Ryan are English speakers) |
| `--instructions` | none | How to say it, in plain words (`"quietly, almost a whisper"`); for a VoiceDesign model, the voice itself. The 0.6B and Base models read none, and refuse them by name |
| `--reference` | none | For a Base model: the recording to clone (WAV, FLAC, MP3, AAC or ALAC in M4A, Opus in Ogg, AIFF, CAF), a few seconds of one speaker |
| `--reference-text` | none | What the recording says |
| `--language` | `auto` | A language name (`english`, `chinese`, `japanese`, ...), or `auto` to let the model tell |
| `--seed` | `1` | The take: the same seed reads the line the same way, another reads it anew |
| `--temperature` | the model's (`0.9`) | How freely the codes are drawn; `0` draws greedily |
| `--top-k` | the model's (`50`) | |
| `--top-p` | the model's (`1`) | |
| `--repetition-penalty` | the model's (`1.05`) | |
| `--max-frames` | `8192` | Maximum 12.5 Hz speech frames to synthesize |
| `--text-input` | none | How text tokens are fed to the talker: `prompt` or `interleaved` |
| `--speed` | `1.0` | Speech speed multiplier for Kokoro-82M (`0.25..=4.0`) |
| `--epichord` | `false` | Route synthesis through local Epichord inference when available |

## Examples

```bash
# A named speaker, directed
pmetal speak --model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --voice aiden --instructions "warm and unhurried" \
  --text "Your build finished." --output done.wav

# A voice described in plain words
pmetal speak --model Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign \
  --instructions "a calm, low voice, a little gravelly" \
  --text "Three new messages." --output messages.wav

# A cloned voice
pmetal speak --model Qwen/Qwen3-TTS-12Hz-0.6B-Base \
  --reference me.m4a --reference-text "This is what my voice sounds like." \
  --text "Reminder: stand-up in five minutes." --output reminder.wav
```

See [Speech Models](/models/speech/) for what each release does and how pmetal compares with the reference.
