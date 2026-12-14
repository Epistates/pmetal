//! Fish Audio Realtime1-Mini-Thinker (`fish_omni` / `FishOmniModel`).
//!
//! Speech-in, reasoning + text/tool-call-out audio language model combining:
//! - Non-centered 16 kHz / 128-bin log-mel front end (`FishAudioFrontend`),
//! - 32-layer RoPE causal sliding-window `[255, 0]` audio encoder (`FishAudioEncoder`),
//! - Qwen3.5-35B-A3B hybrid Gated DeltaNet + MoE language backbone (`Qwen3NextForCausalLM`),
//! - Optional bundled 1-layer Multi-Token Prediction (MTP) 3-token drafter (`Qwen3NextMtpForCausalLM`).

mod config;
mod encoder;
mod frontend;
mod model;

pub use config::{FishAudioEncoderConfig, FishFrontendConfig, FishOmniConfig, fish_audio_tokens};
pub use encoder::{FishAudioEncoder, FishAudioEncoderStream};
pub use frontend::FishAudioFrontend;
pub use model::{
    FishOmniAudioSession, FishOmniMessage, FishOmniOptions, FishOmniResponse, FishOmniThinker,
    FishToolCall, format_chat_prompt, parse_omni_response,
};
