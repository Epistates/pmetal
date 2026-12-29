# pmetal transcribe

Transcribe a recording with a Qwen3-ASR, Cohere Transcribe 2.0, or Whisper model, and time each word with a Qwen3-ForcedAligner model (or Cohere Transcribe 2.0's built-in alignment heads). Add `--epichord` to run supported models through local Epichord inference.

The recording may be WAV, FLAC, MP3, AAC or ALAC in M4A or MP4, Opus in Ogg, AIFF or CAF, at any rate and with any number of channels: the channels are averaged and the audio resampled to the model's 16 kHz. A recording longer than 20 minutes (3 minutes when its words are timed) is transcribed in chunks cut at its quietest moment near each limit. Models load from the Hub or a directory, with the same cache, token, mirror and offline settings as every other command. To keep a model loaded between recordings, run [`pmetal serve --stt-model`](/cli/serve/#speech-to-text) instead.

## Usage

```bash
pmetal transcribe --model <MODEL> --input <RECORDING> \
  [--language <LANGUAGE>] [--prompt <WORDS>] [--aligner <ALIGNER>] \
  [--mode verbatim|clean] [--no-punctuation] [--epichord] \
  [--format text|json] [--output <FILE>]
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `-m`, `--model` | required | A Qwen3-ASR model: a Hub id or a directory |
| `-i`, `--input` | required | The recording |
| `--language` | none | The language spoken, as an ISO 639 code (`en`) or by name (`English`); left out, the model tells |
| `--prompt` | none | Words the recording is likely to hold, as plain words (`"TurboClipboard mcpotion pmetal"`): product names, people and jargon come out spelled as given more often |
| `--aligner` | none | A Qwen3-ForcedAligner model (`Qwen/Qwen3-ForcedAligner-0.6B`), to time each word. Japanese and Korean words need pmetal built with the `japanese-word-timings` or `korean-word-timings` feature |
| `--mode` | none | Cohere Transcribe 2.0 mode: `verbatim` or `clean` (dictation) |
| `--no-punctuation` | `false` | Omit punctuation in Cohere Transcribe 2.0 output |
| `--epichord` | `false` | Route transcription through local Epichord inference when available |
| `--format` | `text` | `text`: the transcript alone; `json`: the `text`, the `language`, the `duration` in seconds and, with an aligner, each word's `start` and `end` in seconds |
| `-o`, `--output` | none | Where to write the transcript; left out, it is printed |

## Examples

```bash
# The transcript alone
pmetal transcribe --model mlx-community/Qwen3-ASR-1.7B-8bit --input note.m4a

# With likely words, and each word timed
pmetal transcribe --model mlx-community/Qwen3-ASR-1.7B-8bit --input meeting.wav \
  --prompt "TurboClipboard mcpotion pmetal" \
  --aligner Qwen/Qwen3-ForcedAligner-0.6B --format json --output meeting.json
```

The 8-bit 1.7B model is the one to start with; see [Speech Models](/models/speech/) for word error rates, speed and how pmetal compares with the reference.
