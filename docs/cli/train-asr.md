# pmetal train-asr

Fine-tune a Qwen3-ASR model on recordings and their transcripts.

Fine-tuning teaches the recognizer what your recordings hold: the names and jargon of a field, an accent, a microphone, a language it reads less well. The fine-tuned model transcribes with [`pmetal transcribe`](/cli/transcribe/) and [`pmetal serve --stt-model`](/cli/serve/#speech-to-text) like the release it started from. For a handful of words, a context (`transcribe --prompt`) may be enough, with no training.

Each recording is laid out as transcription reads it, with the transcript after it, and the model learns the transcript's tokens alone, as the reference fine-tuning script trains it.

A fine-tune on a little data forgets what the model knew. Taught a few hundred sentences of new names alone, at the reference script's settings, the recognizer learned the names and tripled its word error rate on general speech. So by default `train-asr` trains low-rank adapters in the language model (the audio encoder is left as it is), and with `--replay-dataset` draws half of every batch from general recordings, which keeps it as it was (see [What to expect](#what-to-expect)).

## Usage

```bash
pmetal train-asr --model <MODEL> --dataset <LINES.jsonl> \
  [--replay-dataset <GENERAL.jsonl>] [--replay-share <S>] \
  [--eval-dataset <HELD-OUT.jsonl>] [--eval-every <N>] [--patience <N>] \
  [--language <LANGUAGE>] [--output <DIR>] [--lora-r <R>] \
  [--epochs <N>] [--batch-size <N>] [--learning-rate <LR>] [--lr-schedule <SCHED>] \
  [--warmup-steps <N>] [--weight-decay <W>] [--max-grad-norm <N>] [--seed <N>]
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

The general recordings for `--replay-dataset` (and a held-out set for `--eval-dataset`) take the same form. The simplest way to make them: a few hundred recordings of ordinary speech, labeled with the release's own transcripts (`pmetal transcribe --format json`), so that replaying them teaches the model to keep saying what it said.

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `-m`, `--model` | required | A Qwen3-ASR release, not quantized: a Hub id (`Qwen/Qwen3-ASR-1.7B`, `Qwen/Qwen3-ASR-0.6B`) or a directory |
| `-d`, `--dataset` | required | The recordings, as above |
| `--replay-dataset` | none | General recordings, as `--dataset`; a share of every batch is drawn from them, so the model keeps transcribing what it did |
| `--replay-share` | `0.5` | The share of each batch drawn from `--replay-dataset` |
| `--eval-dataset` | none | Recordings held out, as `--dataset`, evaluated before training and as it goes |
| `--eval-every` | `0` | Steps between evaluations; `0` for once an epoch |
| `--patience` | `0` | Stop once this many evaluations in a row find no lower held-out loss, keeping the weights of the best; `0` runs every step. Needs `--eval-dataset` |
| `--language` | none | The language of the recordings that name none |
| `-o`, `--output` | `./asr-finetuned` | Where to write the fine-tuned model |
| `--lora-r` | `16` | Train low-rank adapters of this rank in the language model, folded into the weights at the end; `0` trains every weight, the encoder's included |
| `--epochs` | `2` | Passes over the recordings |
| `--batch-size` | `8` | Recordings a step, replayed ones included |
| `--learning-rate` | `1e-4` with LoRA, `5e-6` for every weight | The peak learning rate |
| `--lr-schedule` | `linear` | Learning rate schedule after warmup: `constant`, `linear`, `cosine`, `cosine_with_restarts`, `polynomial` or `wsd` |
| `--warmup-steps` | `0` | Steps the learning rate rises over at the start |
| `--weight-decay` | `0` | AdamW's weight decay |
| `--max-grad-norm` | `1.0` | The longest gradient norm a step takes; `0` disables clipping |
| `--seed` | `42` | The order the recordings come in |

The weights train in float32 and are saved in bfloat16, in the official release's layout, the adapters folded in. A step computes its recordings' gradients one at a time and sums them, so memory follows the longest recording, not the batch. A quantized model cannot be fine-tuned; start from the release.

With `--patience`, the held-out set decides when to stop, so it should measure both what is learned and what is forgotten: some held-out recordings like the training ones, beside general ones. Held-out general speech alone would stop at once, since its loss rises from the first step.

Ctrl-C ends the run after the step in flight and saves the model as it stands. With `--log-events`, every step's loss, learning rate and gradient norm is written as a JSON line, as the other training commands write them.

## What to expect

On an M4 Max, Qwen3-ASR-1.7B was taught six product names (TurboClipboard, mcpotion, pmetal, simmach, csuite, Epistates) from 496 sentences a local language model wrote, read by nine voices, and measured on 12 recordings of other sentences with the names and on 203 LibriSpeech test recordings; replay drew from 391 LibriSpeech training recordings of other speakers, labeled with the release's own transcripts.

| | Names right | Word errors, test-clean | Word errors, test-other | Time | Memory |
|---|---|---|---|---|---|
| The release | 4 of 14 | 2.15% | 5.11% | | |
| Every weight at 2e-5 (the reference script's rate) | 10 of 14 | 6.48% | 14.41% | 9 min | 36 GB |
| Every weight at 5e-6 | 10 of 14 | 3.22% | 6.66% | 8 min | 36 GB |
| Every weight at 5e-6, with replay | 10 of 14 | 2.05% | 5.45% | 17 min | 38 GB |
| Every weight at 5e-6, with replay, stopped early | 10 of 14 | 2.05% | 4.71% | 5 min | 46 GB |
| LoRA, rank 16, at 1e-4 (the defaults) | 10 of 14 | 3.73% | 7.46% | 3 min | 14 GB |
| LoRA, rank 16, at 1e-4, with replay | 10 of 14 | 2.19% | 4.82% | 10 min | 14 GB |

Every fine-tune learned the names to the same degree here; what set them apart was what they forgot. Replay held the word error rate on general speech where the release had it; without it, a lower learning rate or LoRA forgot less than the reference's rate but still forgot. LoRA took a third of the memory of training every weight.

## Example

```bash
pmetal train-asr --model Qwen/Qwen3-ASR-1.7B \
  --dataset meetings/lines.jsonl --replay-dataset general/lines.jsonl \
  --language English --output ./meetings-asr

pmetal transcribe --model ./meetings-asr --input standup.m4a
```
