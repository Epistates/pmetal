# pmetal-speech

Speech for [PMetal](https://github.com/epistates/pmetal) on Apple Silicon.

- **Text to speech** with Qwen3-TTS CustomVoice: named speakers, directed in
  plain words ("quietly, almost a whisper"), reproducible by seed, its audio
  streamed as it is generated through the 12 Hz codec decoder of
  `pmetal-vocoder`.

The talker and code predictor are pmetal's own Qwen3 decoder layers, checked
against the reference `qwen_tts` implementation: the same prompt embeddings
and logits, and the same codes when decoding greedily.

```rust,no_run
use pmetal_speech::{Qwen3Tts, SpeechRequest, SpeechSampling};
use std::ops::ControlFlow;

# fn main() -> pmetal_speech::Result<()> {
let mut tts = Qwen3Tts::from_dir("Qwen3-TTS-12Hz-1.7B-CustomVoice".as_ref())?;
let request = SpeechRequest {
    text: "Hello from PMetal.",
    speaker: "ryan",
    language: "english",
    delivery: Some("warm and unhurried"),
};
let frames = tts.generate_codes(&request, &SpeechSampling::default(), 1, |_frame| {
    ControlFlow::Continue(())
})?;
# let _ = frames;
# Ok(())
# }
```

Licensed under MIT or Apache-2.0, at your option. The Qwen3-TTS weights are
Apache-2.0 (Alibaba Cloud); see THIRD_PARTY_NOTICES in the repository.
