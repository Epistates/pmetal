# pmetal train-asr

Fine-tune a Qwen3-ASR model on recordings and their transcripts.

Fine-tuning teaches the recognizer what your recordings hold: the names and jargon of a field, an accent, a microphone, a language it reads less well. The fine-tuned model transcribes with [`pmetal transcribe`](/cli/transcribe/) and [`pmetal serve --stt-model`](/cli/serve/#speech-to-text) like the release it started from. For a handful of words, a context (`transcribe --prompt`) may be enough, with no training.

Each recording is laid out as transcription reads it, with the transcript after it, and the model learns the transcript's tokens alone, as the reference fine-tuning script trains it. The audio encoder trains with the language model.

## Usage

```bash
pmetal train-asr --model <MODEL> --dataset <LINES.jsonl> \
  [--language <LANGUAGE>] [--output <DIR>] \
  [--epochs <N>] [--batch-size <N>] [--learning-rate <LR>] [--warmup-steps <N>] \
  [--weight-decay <W>] [--max-grad-norm <N>] [--seed <N>]
```

## The dataset

JSONL, one recording a line, in the reference script's format:

```json
{"audio": "clips/0001.wav", "text": "language English<asr_text>Open TurboClipboard and paste."}
{"audio": "clips/0002.m4a", "text": "Ship it to csuite tonight.", "language": "English"}
{"audio": "clips/0003.flac", "text": "Run pmetal on the new Mac.", "prompt": "pmetal"}
```

| Key | Description |
|-----|-------------|
| `audio` | The recording: WAV, FLAC, MP3, AAC or ALAC in M4A, Opus in Ogg, AIFF or CAF, at any rate, up to 20 minutes; a path relative to the file |
| `text` | What it says, as written; or the model's whole output, `language English<asr_text>...`, as the reference's data gives it |
| `language` | The language spoken (`English`, `en`), for a plain `text`; default `--language`. Left out, the line teaches no language (`language None`), as the reference's does |
| `prompt` | Words the recording is likely to hold, read as `transcribe --prompt` reads them |

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `-m`, `--model` | required | A Qwen3-ASR release, not quantized: a Hub id (`Qwen/Qwen3-ASR-1.7B`, `Qwen/Qwen3-ASR-0.6B`) or a directory |
| `-d`, `--dataset` | required | The recordings, as above |
| `--language` | none | The language of the recordings that name none |
| `-o`, `--output` | `./asr-finetuned` | Where to write the fine-tuned model |
| `--epochs` | `1` | Passes over the recordings |
| `--batch-size` | `32` | Recordings a step |
| `--learning-rate` | `2e-5` | The peak learning rate, falling linearly to 0 |
| `--warmup-steps` | `0` | Steps the learning rate rises over at the start |
| `--weight-decay` | `0` | AdamW's weight decay |
| `--max-grad-norm` | `1.0` | The longest gradient norm a step takes; `0` disables clipping |
| `--seed` | `42` | The order the recordings come in |

The weights train in float32 and are saved in bfloat16, in the official release's layout. A step computes its recordings' gradients one at a time and sums them, so memory follows the longest recording, not the batch. A quantized model cannot be fine-tuned; start from the release.

Ctrl-C ends the run after the step in flight and saves the model as it stands. With `--log-events`, every step's loss, learning rate and gradient norm is written as a JSON line, as the other training commands write them.

## Example

```bash
pmetal train-asr --model Qwen/Qwen3-ASR-1.7B \
  --dataset meetings/lines.jsonl --language English --output ./meetings-asr

pmetal transcribe --model ./meetings-asr --input standup.m4a
```
