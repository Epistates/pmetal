# pmetal train-tts

Fine-tune a Qwen3-TTS Base model on one speaker's recordings, and save it as a CustomVoice model that speaks as them by name.

A Base model already clones a voice from a few seconds of it ([`pmetal speak --reference`](/cli/speak/)). Fine-tuning on more of the speaker, from a few minutes to an hour, teaches the model how they speak: their pace, their pauses, their accent. The result is a CustomVoice model with one speaker, which [`pmetal speak --voice`](/cli/speak/) and [`pmetal serve --tts-model`](/cli/serve/#text-to-speech) use like any other.

Each recording is laid out as inference reads a CustomVoice request, so training scores a recording exactly as generation would draw it. The reference fine-tuning script trains a different objective from the one its inference runs; [Speech Models](/models/speech/) lists the differences.

## Usage

```bash
pmetal train-tts --model <BASE MODEL> --dataset <LINES.jsonl> --speaker <NAME> \
  [--reference <RECORDING>] [--language <LANGUAGE>] [--output <DIR>] \
  [--lora-r <R>] [--epochs <N>] [--batch-size <N>] [--learning-rate <LR>] \
  [--lr-schedule <SCHED>] [--warmup-steps <N>] [--weight-decay <W>] \
  [--max-grad-norm <N>] [--seed <N>]
```

## The dataset

JSONL, one recording a line, in the reference script's format:

```json
{"audio": "clips/0001.wav", "text": "The library opens at nine on weekdays."}
{"audio": "clips/0002.m4a", "text": "Please leave your umbrella by the door.", "language": "english"}
```

| Key | Description |
|-----|-------------|
| `audio` | The recording: WAV, FLAC, MP3, AAC or ALAC in M4A, Opus in Ogg, AIFF or CAF, at any rate; a path relative to the file |
| `text` | What it says, as written |
| `language` | The language spoken; default `--language` |
| `ref_audio` | A few seconds of the speaker, for their voice; the first line that has one is used, unless `--reference` is given |

Clean recordings of one speaker, a sentence or two each, work best.

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `-m`, `--model` | required | A Qwen3-TTS Base model: a Hub id (`Qwen/Qwen3-TTS-12Hz-0.6B-Base`, `Qwen/Qwen3-TTS-12Hz-1.7B-Base`) or a directory |
| `-d`, `--dataset` | required | The recordings, as above |
| `--speaker` | required | One word: the name the fine-tuned model speaks as |
| `--reference` | the dataset's `ref_audio`, else its first recording | A few seconds of the speaker, for their voice |
| `--language` | `auto` | The language of the recordings that name none, or `auto`, which trains the prompt `pmetal speak` builds by default |
| `-o`, `--output` | `./tts-speaker` | Where to write the CustomVoice model |
| `--epochs` | `3` | Passes over the recordings |
| `--batch-size` | `2` | Recordings a step |
| `--learning-rate` | `2e-6` | The peak learning rate |
| `--lr-schedule` | `constant` | Learning rate schedule after warmup: `constant`, `linear`, `cosine`, `cosine_with_restarts`, `polynomial` or `wsd` |
| `--warmup-steps` | `0` | Steps the learning rate rises over at the start |
| `--weight-decay` | `0.01` | AdamW's weight decay |
| `--max-grad-norm` | `1.0` | The longest gradient norm a step takes; `0` disables clipping |
| `--lora-r` | `0` | Train low-rank adapters of this rank in the talker and fold them in on save; `0` trains every weight |
| `--seed` | `42` | The order the recordings come in |

The weights train in float32 and are saved in bfloat16: at these learning rates most steps are smaller than bfloat16 resolves beside a weight.

Ctrl-C ends the run after the step in flight and saves the model as it stands. With `--log-events`, every step's loss, learning rate and gradient norm is written as a JSON line, as the other training commands write them.

## What to expect

On an M4 Max, the 0.6B Base model fine-tuned on 100 lines of one speaker (10 minutes of speech, read by a CustomVoice speaker so that there is a voice to compare against) took under 2 minutes at the defaults, with about 20 GB of memory at its peak. On 20 lines it had not seen, against the same model cloning the speaker from one of the recordings:

| | Pace (characters a second) | Word error rate | Speaker similarity |
|---|---|---|---|
| The speaker | 14.5 | 5.4% | 0.990 |
| Fine-tuned | 13.8 | 3.5% | 0.992 |
| Cloned from a recording | 16.8 | 4.1% | 0.990 |
| Cloned, with its transcript | 17.6 | 3.5% | 0.991 |

Cloning catches the voice but not how the speaker speaks: both clones read about a fifth faster. The fine-tuned model reads close to the speaker's pace. Speaker similarity (the cosine of the speaker encoder's vectors, [`examples/voice_similarity.rs`](https://github.com/Epistates/pmetal/blob/main/crates/pmetal-speech/examples/voice_similarity.rs)) is near its ceiling for every one of them here; word error rates on 20 lines differ by a few words. At a learning rate of `1e-5` the model overshot: 12.5 characters a second, with pauses twice as long.

## Example

```bash
pmetal train-tts --model Qwen/Qwen3-TTS-12Hz-0.6B-Base \
  --dataset ada/lines.jsonl --speaker ada --output ./ada-voice

pmetal speak --model ./ada-voice --voice ada \
  --text "Your build finished." --output done.wav
```
